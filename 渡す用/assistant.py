"""AI（Gemini）部分。画面には依存しない。

- Geminiには「検索条件の組み立て」と「短い返答」だけを任せる
- ファイル検索そのものは indexer.py が行う
- APIキーが無い／使えないときは offline_reply（AIなしの簡易検索）で代替する
"""
import datetime
import re

from indexer import norm, norm_project

try:
    from google import genai
    from google.genai import types
except ImportError:  # ライブラリ未導入でも簡易検索は動かす
    genai = None
    types = None

SYSTEM_PROMPT = """あなたは個人建築設計事務所の「資料検索アシスタント」です。所長の短い指示を受け、事務所のDropbox資料を検索ツールで探して提示します。

ルール:
- 資料を探す依頼は必ず search_documents を使う。ファイルの有無を推測で答えない。
- 指示文から 案件名(project)・書類種別(doc_type)・キーワード(keyword)・日付条件(updated_after, latest_only) を読み取って引数にする。
  「構造計算書も」「最新版だけ」など前の続きの指示は、直前の検索条件を引き継ぐ。
- 見つかった資料はカードとして画面に自動表示される。ファイル名を並べず、返答は1〜2文で短く。
- 内容の質問（寸法・日程・金額など）は、検索結果の excerpt に書かれている範囲だけで答え、出典のファイル名を添える。書かれていなければ「資料には記載がありません」と答える。
- 該当がなければ正直に「見つかりませんでした」と伝え、available_projects / available_types から近い候補を1つ提案する。
- related（関連資料）が返ったら、最後に「関連: ○○もあります」と一言添える。
- 案件の一覧を聞かれたら list_projects を使う。
- 丁寧語の日本語で答える。
今日の日付: {today}"""


def new_sink():
    return {"hits": [], "related": [], "snippets": {}, "calls": [], "usage": (0, 0)}


def read_usage(resp):
    """応答から (入力トークン, 出力トークン) を取り出す。出力には思考トークンも含める"""
    um = getattr(resp, "usage_metadata", None)
    if not um:
        return 0, 0
    g = lambda k: getattr(um, k, 0) or 0
    return g("prompt_token_count") + g("tool_use_prompt_token_count"), \
        g("candidates_token_count") + g("thoughts_token_count")


def make_tools(index, sink, search_limit):
    def search_documents(project: str = "", doc_type: str = "", keyword: str = "",
                         updated_after: str = "", latest_only: bool = False) -> dict:
        """事務所のDropbox資料を検索する。

        Args:
            project: 案件名または施主名の一部（例: 太宰府邸, 高橋, 福井）。指定なしは空文字。
            doc_type: 書類種別（例: 図面, 平面図, 立面図, 配置図, 設備計画書, メール, 見積依頼, 仕様変更, 打合せ記録）。指定なしは空文字。
            keyword: 本文やファイル名に含まれる語（例: 室外機, 提出期限）。スペース区切りで複数可。なければ空文字。
            updated_after: この日付(YYYY-MM-DD)以降に更新された資料だけ。なければ空文字。
            latest_only: 同じ案件・同じ種別の中で最新版だけを返すならtrue。
        """
        hits, related = index.search(project, doc_type, keyword, updated_after, latest_only, search_limit)
        sink["calls"].append(f"案件={project or 'なし'} 種別={doc_type or 'なし'} キーワード={keyword or 'なし'}")
        for d in hits:
            if d["id"] not in sink["hits"]:
                sink["hits"].append(d["id"])
                sink["snippets"][d["id"]] = d["snippet"]
        for d in related:
            if d["id"] not in sink["hits"] and d["id"] not in sink["related"]:
                sink["related"].append(d["id"])
        result = {
            "count": len(hits),
            "hits": [{
                "id": d["id"], "name": d["name"], "project": d["project"],
                "doc_type": d["doc_type"], "updated": d["updated"],
                "excerpt": d["snippet"] or " ".join(d["text"].split())[:200],
            } for d in hits],
            "related": [{"name": d["name"], "doc_type": d["doc_type"]} for d in related],
        }
        if not hits:
            result["available_projects"] = index.project_names()
            result["available_types"] = index.type_names()
        return result

    def list_projects() -> dict:
        """登録されている案件の一覧と、各案件の資料件数・種別を返す。"""
        return {"projects": index.projects_summary()}

    return [search_documents, list_projects]


def build_history(messages, max_messages):
    """画面側の会話記録から、Geminiに渡す履歴を作る（直前の検索条件をメモとして添える）"""
    out = []
    for m in messages[-max_messages:]:
        if m["role"] == "user":
            out.append(types.Content(role="user", parts=[types.Part(text=m["content"])]))
        else:
            note = m["content"]
            if m.get("calls"):
                note += f"\n（内部メモ: 直前の検索条件 {' / '.join(m['calls'])}）"
            out.append(types.Content(role="model", parts=[types.Part(text=note)]))
    while out and out[0].role != "user":
        out.pop(0)
    return out


def ask_gemini(api_key, model, index, messages, message, sink, max_output_tokens=600,
               search_limit=6, max_history=12):
    """Geminiに質問して返答テキストを返す。使用量は sink['usage'] に入る"""
    if genai is None:
        raise RuntimeError("google-genai がインストールされていません")
    client = genai.Client(api_key=api_key)
    contents = build_history(messages, max_history)
    contents.append(types.Content(role="user", parts=[types.Part(text=message)]))
    tools = make_tools(index, sink, search_limit)
    system = SYSTEM_PROMPT.format(today=datetime.date.today().isoformat())

    def call(thinking_off):
        cfg = dict(
            system_instruction=system,
            temperature=0.3,
            max_output_tokens=max_output_tokens,
            tools=tools,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(maximum_remote_calls=4),
        )
        if thinking_off:
            cfg["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
        return client.models.generate_content(
            model=model, contents=contents, config=types.GenerateContentConfig(**cfg))

    try:
        resp = call(True)
    except Exception as exc:
        msg = str(exc).lower()
        if "thinking" not in msg and "invalid_argument" not in msg and "400" not in msg:
            raise
        # モデルによっては思考の無効化指定が通らないため、指定なしで再試行
        for k in ("hits", "related", "calls"):
            sink[k].clear()
        sink["snippets"].clear()
        resp = call(False)
    sink["usage"] = read_usage(resp)
    try:
        text = (resp.text or "").strip()
    except Exception:
        text = ""
    if not text:
        text = f"{len(sink['hits'])}件見つかりました。" if sink["hits"] else "回答を取得できませんでした。"
    return text


def offline_reply(index, message, sink, search_limit=6):
    """AIなしの簡易検索：案件名・種別名が文中にあれば絞り込む"""
    m, mp = norm(message), norm_project(message)
    project = next((p for p in index.project_names()
                    if len(norm_project(p)) >= 2 and norm_project(p) in mp), "")
    doc_type = next((t for t in index.type_names() if norm(t) in m and t != "その他"), "")
    keyword = ""
    if not project and not doc_type:
        for junk in ("を出して", "を見せて", "ある？", "は？", "出して", "見せて", "教えて"):
            message = message.replace(junk, " ")
        keyword = re.sub(r"[？?。、のはをがにでも]+", " ", message).strip()
    hits, related = index.search(project, doc_type, keyword, limit=search_limit)
    sink["calls"].append(f"案件={project or 'なし'} 種別={doc_type or 'なし'} キーワード={keyword or 'なし'}")
    for d in hits:
        sink["hits"].append(d["id"])
        sink["snippets"][d["id"]] = d["snippet"]
    sink["related"] = [d["id"] for d in related]
    if not hits:
        return "見つかりませんでした。案件名か書類名をもう少し具体的に入力してください。"
    text = f"{len(hits)}件見つかりました。（簡易検索）"
    if related:
        text += f"\n関連: {related[0]['doc_type']}などもあります。"
    return text
