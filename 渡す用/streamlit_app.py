"""建築資料アシスタント（デモ）— Web版（Streamlit）

ブラウザで開くだけで体験できるデモ。インストール不要。
  画面  : Streamlit（チャット＋資料カード）
  AI    : Gemini（assistant.py）
  検索  : indexer.py（同梱の Dropbox_見本 を読み込む）
設定は Streamlit の Secrets（またはローカルの .streamlit/secrets.toml）で行う。README.txt 参照。
"""
import hmac
import mimetypes
import os
import threading
import datetime

import streamlit as st

import assistant
from indexer import DocIndex, BASE_DIR

st.set_page_config(page_title="建築資料アシスタント（デモ）", page_icon="🗂️", layout="centered")


def secret(name, default=""):
    """Secrets → 環境変数 → 既定値 の順で設定値を取る"""
    try:
        value = st.secrets[name]
    except Exception:
        value = os.getenv(name, "")
    return value if value not in (None, "") else default


API_KEY = str(secret("GEMINI_API_KEY")).strip()
MODEL = str(secret("GEMINI_MODEL", "gemini-2.5-flash")).strip()
PASSWORD = str(secret("DEMO_PASSWORD")).strip()
DAILY_LIMIT = int(secret("DAILY_LIMIT", 100))        # このデモ全体の1日のAI利用回数
SESSION_LIMIT = int(secret("SESSION_LIMIT", 20))     # 1人（1ブラウザ）あたりのAI利用回数
MAX_INPUT_CHARS = int(secret("MAX_INPUT_CHARS", 200))
MAX_OUTPUT_TOKENS = int(secret("MAX_OUTPUT_TOKENS", 600))
SEARCH_LIMIT = int(secret("SEARCH_LIMIT", 6))
MAX_HISTORY = int(secret("MAX_HISTORY", 12))

SUGGESTIONS = [
    "太宰府邸の図面を出して",
    "高橋様邸のメールを見せて",
    "立面図ある？",
    "室外機の離隔は？",
    "高橋様邸の見積依頼の提出期限は？",
    "確認申請書を出して",
]


# ---------- 共有リソース ----------
@st.cache_resource
def get_index():
    index = DocIndex(os.path.join(BASE_DIR, "Dropbox_見本"))
    index.scan()
    return index


@st.cache_resource
def get_docs():
    return {d["id"]: d for d in get_index().all_docs()}


@st.cache_resource
def global_usage():
    return {"lock": threading.Lock(), "date": "", "requests": 0, "input": 0, "output": 0}


def usage_today():
    """このデモ全体の今日の利用状況（サーバーの日付で日替わりリセット）"""
    u = global_usage()
    today = datetime.date.today().isoformat()
    with u["lock"]:
        if u["date"] != today:
            u.update(date=today, requests=0, input=0, output=0)
    return u


# ---------- パスワード ----------
if PASSWORD and not st.session_state.get("authed"):
    st.title("建築資料アシスタント（デモ）")
    pw = st.text_input("パスワード", type="password")
    if pw:
        if hmac.compare_digest(pw, PASSWORD):
            st.session_state["authed"] = True
            st.rerun()
        else:
            st.error("パスワードが違います。")
    st.stop()

# ---------- セッション ----------
ss = st.session_state
ss.setdefault("messages", [])
ss.setdefault("s_req", 0)
ss.setdefault("s_in", 0)
ss.setdefault("s_out", 0)
index = get_index()
docs = get_docs()


# ---------- 回答生成 ----------
def answer(prompt):
    sink = assistant.new_sink()
    history = ss["messages"][:-1]  # 今回の質問は含めない
    u = usage_today()
    use_api = bool(API_KEY)
    note = ""
    if use_api and u["requests"] >= DAILY_LIMIT:
        use_api, note = False, "\n（このデモの本日のAI利用上限に達したため、簡易検索で答えています）"
    elif use_api and ss["s_req"] >= SESSION_LIMIT:
        use_api, note = False, "\n（あなたのAI利用上限に達したため、簡易検索で答えています）"

    error = ""
    if use_api:
        try:
            text = assistant.ask_gemini(API_KEY, MODEL, index, history, prompt, sink,
                                        MAX_OUTPUT_TOKENS, SEARCH_LIMIT, MAX_HISTORY)
            inp, out = sink["usage"]
            with u["lock"]:
                u["requests"] += 1
                u["input"] += inp
                u["output"] += out
            ss["s_req"] += 1
            ss["s_in"] += inp
            ss["s_out"] += out
        except Exception as exc:
            error = f"モデル: {MODEL}\n{type(exc).__name__}: {exc}"
            sink = assistant.new_sink()
            text = assistant.offline_reply(index, prompt, sink, SEARCH_LIMIT)
            text += "\n（AIが一時的に使えないため、簡易検索で答えています）"
    else:
        text = assistant.offline_reply(index, prompt, sink, SEARCH_LIMIT) + note
    return {"role": "assistant", "content": text, "hits": sink["hits"], "related": sink["related"],
            "snippets": sink["snippets"], "calls": sink["calls"], "error": error}


# ---------- 表示 ----------
def render_card(doc, snippet, related, key):
    with st.container(border=True):
        c1, c2 = st.columns([1, 3])
        thumb = index.thumbnail(doc, 260)
        if thumb:
            c1.image(thumb, width=110 if related else 130)
        c2.markdown(f"**{doc['name']}**")
        meta = f"{doc['project']}　|　{doc['doc_type']}　|　更新 {doc['updated']}"
        if doc.get("drawing_no"):
            meta += f"　|　{doc['drawing_no']}"
        c2.caption(meta)
        if snippet and not related:
            c2.caption(snippet[:110])
        with open(doc["path"], "rb") as f:
            data = f.read()
        mime = mimetypes.guess_type(doc["name"])[0] or "application/octet-stream"
        c2.download_button("PDFをダウンロード", data=data, file_name=doc["name"], mime=mime,
                           key=f"dl_{key}_{doc['id']}")
        if doc["path"].lower().endswith(".pdf"):
            with c2.popover("プレビュー"):
                big = index.thumbnail(doc, 900)
                if big:
                    st.image(big, width=700)


def render_message(msg, i):
    if msg["role"] == "user":
        with st.chat_message("user"):
            st.write(msg["content"])
        return
    with st.chat_message("assistant"):
        st.write(msg["content"])
        hits = [docs[x] for x in msg.get("hits", []) if x in docs]
        related = [docs[x] for x in msg.get("related", []) if x in docs]
        if hits:
            st.caption(f"見つかった資料（{len(hits)}件）")
            for d in hits:
                render_card(d, msg.get("snippets", {}).get(d["id"], ""), False, f"{i}h")
        if related:
            st.caption("関連資料")
            for d in related:
                render_card(d, "", True, f"{i}r")
        if msg.get("error"):
            with st.expander("AIのエラー内容（管理者向け）"):
                st.code(msg["error"])


# ---------- サイドバー ----------
u = usage_today()
with st.sidebar:
    st.subheader("利用状況")
    if API_KEY:
        st.caption(f"AIモード（{MODEL}）")
        st.write(f"このデモ全体（今日）：{u['requests']} / {DAILY_LIMIT} 回")
        st.write(f"あなたの利用：{ss['s_req']} / {SESSION_LIMIT} 回")
        st.write(f"トークン（あなた）：入力 {ss['s_in']:,} + 出力 {ss['s_out']:,} = {ss['s_in'] + ss['s_out']:,}")
        st.caption(f"このデモ全体の今日の合計：{u['input'] + u['output']:,} トークン")
    else:
        st.caption("簡易検索モード（APIキー未設定。AIは使っていません）")
    if st.button("会話をクリア"):
        ss["messages"] = []
        st.rerun()

# ---------- 本体 ----------
st.title("建築資料アシスタント")
st.caption("DEMO ｜ 事務所の資料を、短い言葉で呼び出します（見本データを使用）")

with st.expander("質問の例", expanded=not ss["messages"]):
    cols = st.columns(2)
    for n, text in enumerate(SUGGESTIONS):
        if cols[n % 2].button(text, key=f"sg_{n}"):
            ss["pending"] = text

if not ss["messages"]:
    st.info("案件名や書類名を短く入力してください。例：「太宰府邸の図面を出して」")

for i, m in enumerate(ss["messages"]):
    render_message(m, i)

prompt = st.chat_input("例：太宰府邸の図面を出して", max_chars=MAX_INPUT_CHARS)
prompt = prompt or ss.pop("pending", None)
if prompt and prompt.strip():
    ss["messages"].append({"role": "user", "content": prompt.strip()})
    render_message(ss["messages"][-1], len(ss["messages"]) - 1)
    with st.spinner("検索中..."):
        reply = answer(prompt.strip())
    ss["messages"].append(reply)
    st.rerun()
