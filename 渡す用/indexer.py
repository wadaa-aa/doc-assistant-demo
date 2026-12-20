"""資料インデックス＆検索（AIを使わない普通のプログラム部分）

- Dropbox同期フォルダを走査し、案件・書類種別・更新日・本文テキストをSQLiteに登録
- 検索は「案件 / 種別 / キーワード / 日付」で絞り込み
- AI（Gemini）は条件の組み立てだけを担当し、ファイル探しはここが行う
"""
import datetime
import hashlib
import os
import re
import sqlite3
import unicodedata

try:
    import pymupdf as fitz  # 新しいPyMuPDF
except ImportError:
    try:
        import fitz
    except ImportError:
        fitz = None

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.join(BASE_DIR, "_cache")
DB_PATH = os.path.join(CACHE_DIR, "index.db")
THUMB_DIR = os.path.join(CACHE_DIR, "thumbs")
SUPPORTED = {".pdf", ".txt"}

# --- 書類種別の判定ルール（先に書いたものが優先）---
MAIL_RULES = [
    ("見積依頼", ["見積依頼"]),
    ("仕様変更", ["仕様変更"]),
    ("面談依頼", ["初回面談"]),
    ("打合せ記録", ["打ち合わせ内容", "打合せ内容", "お打ち合わせ"]),
    ("会議案内", ["web会議"]),
]
DRAWING_RULES = [
    ("立面図", ["立面図"]),
    ("配置図", ["配置図"]),
    ("平面詳細図", ["平面詳細図"]),
    ("平面図", ["平面図"]),
    ("断面図", ["断面図"]),
    ("展開図", ["展開図"]),
]
# 「平面図」と聞かれたら平面詳細図も出す、など
TYPE_SYNONYMS = {"平面図": ["平面詳細図"], "打ち合わせ": ["打合せ記録"], "議事録": ["打合せ記録"]}
GENERIC_TYPES = {"", "資料", "書類", "全部", "すべて", "全て", "ファイル"}


def norm(s):
    """全角半角・大文字小文字・空白を揃える"""
    s = unicodedata.normalize("NFKC", s or "").lower()
    return re.sub(r"\s+", "", s)


def norm_project(s):
    s = norm(s)
    for w in ("様邸", "新築工事", "邸", "様", "_", "-"):
        s = s.replace(w, "")
    return s


def classify(name, text):
    """(カテゴリ, 書類種別) を返す"""
    head = norm(name) + norm(text)[:300]
    full = norm(text)
    lines = [l for l in unicodedata.normalize("NFKC", text).splitlines() if l.strip()]
    is_mail = "gmail" in full[:200] or name.startswith("メール") or "@" in "".join(lines[:1])
    if is_mail:
        subject = norm("".join(lines[1:3]))
        for label, keys in MAIL_RULES:
            if any(k in subject for k in keys):
                return "メール", label
        for label, keys in MAIL_RULES:
            if any(k in full for k in keys):
                return "メール", label
        return "メール", "メール"
    if "設備" in norm(name) or "設備" in head[:120]:
        return "設備", "設備計画書" if "計画書" in head else "設備図書"
    for label, keys in DRAWING_RULES:
        if any(k in norm(name) for k in keys):
            return "図面", label
    for label, keys in DRAWING_RULES:
        if any(k in head for k in keys):
            return "図面", label
    return "図面", "その他"


def extract_text(path):
    ext = os.path.splitext(path)[1].lower()
    try:
        if ext == ".txt":
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                return f.read()
        if ext == ".pdf" and fitz is not None:
            with fitz.open(path) as doc:
                return "\n".join(page.get_text() for page in doc)
    except Exception:
        pass
    return ""


def guess_date(text, mtime):
    m = re.search(r"(20\d\d)年\s*(\d{1,2})月\s*(\d{1,2})日\s*\d{1,2}:\d{2}", unicodedata.normalize("NFKC", text))
    if m:
        try:
            return datetime.date(int(m[1]), int(m[2]), int(m[3])).isoformat()
        except ValueError:
            pass
    return datetime.date.fromtimestamp(mtime).isoformat()


def make_snippet(text, terms, width=110):
    """キーワード周辺の文章を切り出す。見つからなければ ''"""
    flat = re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text))
    low = flat.lower()
    for t in terms:
        i = low.find(t)
        if i >= 0:
            a, b = max(0, i - width // 3), min(len(flat), i + width * 2)
            return ("…" if a else "") + flat[a:b] + ("…" if b < len(flat) else "")
    return ""


class DocIndex:
    def __init__(self, root):
        self.root = root
        os.makedirs(CACHE_DIR, exist_ok=True)
        os.makedirs(THUMB_DIR, exist_ok=True)
        with self._db() as db:
            db.execute(
                """CREATE TABLE IF NOT EXISTS docs(
                    id TEXT PRIMARY KEY, path TEXT, rel TEXT, project TEXT, code TEXT,
                    category TEXT, doc_type TEXT, drawing_no TEXT, name TEXT,
                    updated TEXT, mtime REAL, text TEXT)"""
            )

    def _db(self):
        db = sqlite3.connect(DB_PATH)
        db.row_factory = sqlite3.Row
        return db

    # ---------- 走査 ----------
    def scan(self):
        """フォルダを走査してインデックスを更新。件数を返す"""
        seen, added = set(), 0
        with self._db() as db:
            old = {r["path"]: r["mtime"] for r in db.execute("SELECT path, mtime FROM docs")}
            for dirpath, dirnames, filenames in os.walk(self.root):
                dirnames[:] = [d for d in dirnames if not d.startswith((".", "_"))]
                for fn in filenames:
                    if fn.startswith((".", "~$")) or os.path.splitext(fn)[1].lower() not in SUPPORTED:
                        continue
                    path = os.path.join(dirpath, fn)
                    seen.add(path)
                    mtime = os.path.getmtime(path)
                    if old.get(path) == mtime:
                        continue
                    added += 1
                    self._index_file(db, path, mtime)
            for p in set(old) - seen:
                db.execute("DELETE FROM docs WHERE path=?", (p,))
        return {"total": len(seen), "updated": added}

    def _index_file(self, db, path, mtime):
        rel = os.path.relpath(path, self.root)
        parts = rel.split(os.sep)
        name = parts[-1]
        stem = os.path.splitext(name)[0]
        if len(parts) > 1:
            project = re.sub(r"^\d+[_\-\s]*", "", parts[0]).replace("_", " ").strip() or parts[0]
        else:
            project = "未分類"
        text = extract_text(path)
        category, doc_type = classify(stem, text)
        t = unicodedata.normalize("NFKC", text)
        m = re.search(r"PRJ-\d{4}-\d{3}", t)
        code = m.group(0) if m else ""
        m = re.search(r"図面番号:\s*([A-Z]{1,2}-\d+)", t) or re.match(r"^([A-Z]{1,2}-\d+)", stem)
        dno = m.group(1) if m else ""
        doc_id = hashlib.md5(rel.encode("utf-8")).hexdigest()[:8]
        db.execute(
            "REPLACE INTO docs VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
            (doc_id, path, rel, project, code, category, doc_type, dno, name,
             guess_date(text, mtime), mtime, t),
        )

    # ---------- 取得 ----------
    def _rows(self):
        with self._db() as db:
            return [dict(r) for r in db.execute("SELECT * FROM docs")]

    def all_docs(self):
        return self._rows()

    def get(self, doc_id):
        for d in self._rows():
            if d["id"] == doc_id:
                return d
        return None

    def project_names(self):
        return sorted({d["project"] for d in self._rows()})

    def type_names(self):
        return sorted({d["doc_type"] for d in self._rows()} | {d["category"] for d in self._rows()})

    def stats(self):
        rows = self._rows()
        return len(rows), len({d["project"] for d in rows})

    def projects_summary(self):
        out = {}
        for d in self._rows():
            out.setdefault(d["project"], []).append(d["doc_type"])
        return [{"project": p, "count": len(v), "types": sorted(set(v))} for p, v in sorted(out.items())]

    # ---------- 検索 ----------
    @staticmethod
    def _project_ok(q, d):
        qn = norm_project(q)
        if not qn:
            return True
        pn = norm_project(d["project"])
        return qn in pn or (len(pn) >= 2 and pn in qn) or norm(q) in norm(d["code"])

    @staticmethod
    def _type_ok(q, d):
        qn = norm(q)
        if qn in {norm(x) for x in GENERIC_TYPES}:
            return True
        variants = [qn] + [norm(v) for v in TYPE_SYNONYMS.get(q, [])]
        hay = norm(d["doc_type"] + d["category"] + d["name"])
        return any(v in hay for v in variants) or norm(d["doc_type"]) in qn and d["doc_type"] != "その他"

    def search(self, project="", doc_type="", keyword="", updated_after="", latest_only=False, limit=6):
        rows = self._rows()
        terms = [t for t in re.split(r"[\s,、，　]+", norm_kw(keyword)) if t]
        hits = []
        for d in rows:
            if not self._project_ok(project, d) or not self._type_ok(doc_type, d):
                continue
            if updated_after and d["updated"] < updated_after:
                continue
            score, text_n = 0, norm_text(d["text"])
            if terms:
                for t in terms:
                    score += min(text_n.count(t), 5) + (5 if t in norm(d["name"]) else 0)
                if score == 0:
                    continue
            d = dict(d)
            d["score"] = score
            d["snippet"] = make_snippet(d["text"], terms) if terms else ""
            hits.append(d)
        hits.sort(key=lambda d: (d["score"], d["updated"], d["name"]), reverse=True)
        if latest_only:
            best = {}
            for d in hits:
                k = (d["project"], d["doc_type"])
                if k not in best or d["updated"] > best[k]["updated"]:
                    best[k] = d
            hits = [d for d in hits if best[(d["project"], d["doc_type"])] is d]
        hits = hits[: max(1, min(int(limit), 10))]
        return hits, self._related(hits, rows)

    @staticmethod
    def _related(hits, rows):
        """ヒットした案件の、別種別の資料を関連資料として最大3件返す"""
        if not hits:
            return []
        projects = {d["project"] for d in hits}
        if len(projects) != 1:
            return []
        proj = projects.pop()
        ids = {d["id"] for d in hits}
        types = {d["doc_type"] for d in hits}
        cand = [d for d in rows if d["project"] == proj and d["id"] not in ids]
        cand.sort(key=lambda d: (d["doc_type"] in types, d["updated"]))
        return cand[:3]

    # ---------- サムネイル ----------
    def thumbnail(self, doc, width=150):
        if fitz is None or not doc["path"].lower().endswith(".pdf"):
            return None
        out = os.path.join(THUMB_DIR, f"{doc['id']}_{int(doc['mtime'])}_{width}.png")
        if os.path.exists(out):
            return out
        try:
            with fitz.open(doc["path"]) as pdf:
                page = pdf[0]
                zoom = width / page.rect.width
                page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False).save(out)
            return out
        except Exception:
            return None


def norm_kw(s):
    return unicodedata.normalize("NFKC", s or "").lower()


def norm_text(s):
    return unicodedata.normalize("NFKC", s or "").lower()
