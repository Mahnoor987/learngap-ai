"""Read course files (PDF, PowerPoint, Word, text, images) into small cited chunks."""
from __future__ import annotations

import io
import re
from pathlib import Path

from .llm import safe_generate

SLIDE_HINTS = ("lecture", "slide", "lec", "chapter", "week", "notes", "unit", "module")
ASSESS_HINTS = ("quiz", "assignment", "midterm", "mid-term", "final", "exam", "homework", "hw", "test", "lab", "project")
OUTLINE_HINTS = ("outline", "syllabus", "course plan", "grading")
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp"}


def guess_kind(filename: str) -> str:
    n = filename.lower()
    if any(h in n for h in OUTLINE_HINTS):
        return "outline"
    if any(h in n for h in ASSESS_HINTS):
        return "assessment"
    return "slides"


def _split_long(text: str, limit: int = 900):
    if len(text) <= limit:
        return [text]
    paras = [p.strip() for p in re.split(r"\n\s*\n|\n(?=[A-Z0-9•\-])", text) if p.strip()]
    out, cur = [], ""
    for p in paras:
        if cur and len(cur) + len(p) > limit:
            out.append(cur)
            cur = p
        else:
            cur = f"{cur}\n{p}".strip()
    if cur:
        out.append(cur)
    return out or [text[:limit]]


def _pdf_units(path, llm):
    import pdfplumber

    units, scanned = [], 0
    with pdfplumber.open(path) as pdf:
        for i, page in enumerate(pdf.pages, 1):
            text = (page.extract_text() or "").strip()
            if len(text) < 20 and llm is not None and getattr(llm, "online", False):
                try:
                    buf = io.BytesIO()
                    page.to_image(resolution=150).original.save(buf, format="PNG")
                    text = (safe_generate(llm, "Transcribe all text on this page exactly. Keep question numbers and marks.",
                                          images=[(buf.getvalue(), "image/png")]) or "").strip()
                except Exception:
                    text = ""
            if len(text) < 20:
                scanned += 1
            units.append((f"page {i}", text))
    return units, scanned


def _pptx_units(path):
    from pptx import Presentation

    units = []
    for i, slide in enumerate(Presentation(path).slides, 1):
        parts = []
        for shp in slide.shapes:
            if getattr(shp, "has_text_frame", False) and shp.has_text_frame:
                parts.append("\n".join(p.text for p in shp.text_frame.paragraphs if p.text.strip()))
            if getattr(shp, "has_table", False) and shp.has_table:
                for row in shp.table.rows:
                    parts.append(" | ".join(c.text for c in row.cells))
        if slide.has_notes_slide:
            parts.append(slide.notes_slide.notes_text_frame.text)
        units.append((f"slide {i}", "\n".join(p for p in parts if p.strip()).strip()))
    return units


def _docx_units(path):
    import docx

    paras = [p.text.strip() for p in docx.Document(path).paragraphs if p.text.strip()]
    text = "\n".join(paras)
    return [(f"section {i}", t) for i, t in enumerate(_split_long(text, 900), 1)]


def _html_units(path):
    """Visible text of an HTML page, split by headings so each part can be cited."""
    from html.parser import HTMLParser

    class P(HTMLParser):
        def __init__(self):
            super().__init__(convert_charrefs=True)
            self.skip, self.parts, self.cur, self.title = 0, [], [], "page"

        def handle_starttag(self, tag, attrs):
            if tag in ("script", "style", "noscript", "svg"):
                self.skip += 1
            elif tag in ("h1", "h2", "h3") and self.cur:
                self.flush()
            elif tag in ("p", "div", "br", "li", "tr", "pre", "h1", "h2", "h3", "h4"):
                self.cur.append("\n")

        def handle_endtag(self, tag):
            if tag in ("script", "style", "noscript", "svg") and self.skip:
                self.skip -= 1

        def handle_data(self, data):
            if not self.skip and data.strip():
                self.cur.append(data)

        def flush(self):
            t = re.sub(r"\n\s*\n+", "\n", "".join(self.cur)).strip()
            if t:
                self.parts.append(t)
            self.cur = []

    raw = Path(path).read_text(encoding="utf-8", errors="ignore")
    pr = P()
    pr.feed(raw)
    pr.flush()
    units = []
    for part in pr.parts:   # one unit per heading section, so a citation can point at the right section
        units.extend(_split_long(part, 900))
    return [(f"section {i}", t) for i, t in enumerate(units, 1)]


def _ipynb_units(path):
    """A Jupyter notebook read locally (no AI): markdown cells and code cells, split at each heading."""
    import json

    nb = json.loads(Path(path).read_text(encoding="utf-8", errors="ignore"))
    cells = nb.get("cells") or [c for ws in nb.get("worksheets", []) for c in ws.get("cells", [])]
    parts, cur, title = [], [], ""

    def flush():
        t = "\n".join(cur).strip()
        if t:
            parts.append((title, t))

    for c in cells:
        src = c.get("source", "")
        src = "".join(src) if isinstance(src, list) else str(src)
        if not src.strip():
            continue
        if c.get("cell_type") == "markdown":
            m = re.match(r"\s*#{1,3}\s+(.+)", src)
            if m and cur:
                flush()
                cur = []
            if m:
                title = m.group(1).strip()
            cur.append(src.strip())
        elif c.get("cell_type") == "code":
            cur.append("Code example:\n" + src.strip())
    flush()
    units = []
    for i, (t, text) in enumerate(parts, 1):
        for j, piece in enumerate(_split_long(text, 900), 1):
            units.append((f"{t or 'cell group ' + str(i)}" + (f" (part {j})" if j > 1 else ""), piece))
    return units


TEXT_EXT = {".txt", ".md", ".markdown", ".rst", ".tex", ".log", ".sql", ".py", ".r", ".rmd", ".js", ".ts", ".java",
            ".c", ".cpp", ".h", ".cs", ".go", ".sh", ".yaml", ".yml", ".xml", ".ini", ".cfg", ".toml", ".cypher"}
TABLE_EXT = {".csv", ".tsv"}
SHEET_EXT = {".xlsx", ".xlsm"}
OFFICE_EXT = {".odt", ".odp", ".ods"}
LOCAL_EXT = ({".pdf", ".pptx", ".docx", ".html", ".htm", ".ipynb", ".json", ".rtf", ".epub"}
             | TEXT_EXT | TABLE_EXT | SHEET_EXT | OFFICE_EXT)
ALL_EXT = LOCAL_EXT | IMAGE_EXT


def _text_units(p, label="section"):
    raw = p.read_bytes()
    for enc in ("utf-8-sig", "utf-16", "cp1252", "latin-1"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeError:
            continue
    if p.suffix.lower() in {".py", ".r", ".js", ".ts", ".java", ".c", ".cpp", ".h", ".cs", ".go", ".sh", ".sql", ".cypher"}:
        text = "Code example:\n" + text
    return [(f"{label} {i}", t) for i, t in enumerate(_split_long(text), 1)]


def _table_units(p):
    """CSV/TSV/Excel: describe the columns and show the first rows. Never sent to AI."""
    import csv
    import itertools

    def block(name, rows):
        rows = [r for r in rows if any(str(c).strip() for c in r)]
        if not rows:
            return None
        head = [str(c).strip() for c in rows[0]]
        body = rows[1:6]
        lines = [f"Table {name}: {len(rows) - 1} rows, columns: " + ", ".join(h for h in head if h)]
        lines += [" | ".join(str(c).strip() for c in r) for r in body]
        return (name, "\n".join(lines))

    ext = p.suffix.lower()
    out = []
    if ext in TABLE_EXT:
        with open(p, newline="", encoding="utf-8-sig", errors="ignore") as f:
            rows = list(itertools.islice(csv.reader(f, delimiter="\t" if ext == ".tsv" else ","), 200))
        b = block(p.stem, rows)
        out = [b] if b else []
    else:
        import openpyxl
        wb = openpyxl.load_workbook(p, read_only=True, data_only=True)
        for ws in wb.worksheets:
            rows = [list(r) for r in itertools.islice(ws.iter_rows(values_only=True), 200)]
            rows = [["" if c is None else c for c in r] for r in rows]
            b = block(f"sheet {ws.title}", rows)
            if b:
                out.append(b)
    return out


def _json_units(p):
    import json
    try:
        data = json.loads(p.read_text(encoding="utf-8-sig", errors="ignore"))
        text = json.dumps(data, indent=1, ensure_ascii=False)
    except ValueError:
        text = p.read_text(encoding="utf-8", errors="ignore")
    return [(f"section {i}", t) for i, t in enumerate(_split_long(text), 1)]


def _rtf_units(p):
    raw = p.read_text(encoding="latin-1", errors="ignore")
    raw = re.sub(r"\\'([0-9a-f]{2})", lambda m: bytes.fromhex(m.group(1)).decode("cp1252", "ignore"), raw)
    raw = re.sub(r"\\(par|line)\b", "\n", raw)
    raw = re.sub(r"\\[a-z]+-?\d* ?|[{}]", "", raw)
    return [(f"section {i}", t) for i, t in enumerate(_split_long(raw), 1)]


def _zip_xml_units(p, names, label):
    """ODT/ODP/EPUB: Office and e-book files are zipped XML, so read the text from them directly."""
    import zipfile
    from xml.etree import ElementTree as ET
    units = []
    with zipfile.ZipFile(p) as z:
        files = [n for n in z.namelist() if names(n)]
        for i, n in enumerate(sorted(files), 1):
            raw = z.read(n).decode("utf-8", "ignore")
            raw = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", raw, flags=re.S | re.I)
            raw = re.sub(r"</(p|h\d|div|li|text:p|text:h|table:table-row)>", "\n", raw, flags=re.I)
            text = re.sub(r"<[^>]+>", " ", raw)
            text = re.sub(r"&nbsp;", " ", text)
            text = re.sub(r"[ \t]+", " ", text)
            text = "\n".join(l.strip() for l in text.splitlines() if l.strip())
            if len(text) > 15:
                units.append((f"{label} {i}", text))
    return units


def read_file(path, llm=None) -> dict:
    """Return {name, kind, units: [(locator, text)], scanned_pages}."""
    p = Path(path)
    ext = p.suffix.lower()
    scanned = 0
    if ext == ".pdf":
        units, scanned = _pdf_units(p, llm)
    elif ext == ".pptx":
        units = _pptx_units(p)
    elif ext == ".docx":
        units = _docx_units(p)
    elif ext in (".html", ".htm"):
        units = _html_units(p)
    elif ext == ".ipynb":
        units = _ipynb_units(p)
    elif ext in TEXT_EXT:
        units = _text_units(p)
    elif ext in TABLE_EXT | SHEET_EXT:
        units = _table_units(p)
    elif ext == ".json":
        units = _json_units(p)
    elif ext == ".rtf":
        units = _rtf_units(p)
    elif ext in OFFICE_EXT:
        units = _zip_xml_units(p, lambda n: n == "content.xml", "section")
    elif ext == ".epub":
        units = _zip_xml_units(p, lambda n: n.lower().endswith((".xhtml", ".html", ".htm")), "chapter")
    elif ext in IMAGE_EXT:
        text = safe_generate(llm, "Transcribe all text in this image exactly. Keep question numbers and marks.",
                             images=[(p.read_bytes(), f"image/{'jpeg' if ext in ('.jpg', '.jpeg') else ext[1:]}")]) or ""
        units, scanned = [("image", text.strip())], int(len(text.strip()) < 20)
    else:
        # Unknown type: if it is plain text, read it locally; otherwise say so.
        try:
            head = p.read_bytes()[:4000]
            if b"\0" in head:
                raise ValueError
            units = _text_units(p)
        except ValueError:
            raise ValueError(f"Unsupported file type: {ext}")
    return {"name": p.name, "kind": guess_kind(p.name), "units": units, "scanned_pages": scanned, "path": str(p)}


def to_chunks(doc: dict, start_order: int, first_id: int):
    """Turn a read file into chunks for the course. Long pages are split."""
    chunks, order, cid = [], start_order, first_id
    for locator, text in doc["units"]:
        if len(text.strip()) < 15:
            continue
        pieces = _split_long(text, 900)
        for j, piece in enumerate(pieces):
            loc = locator if len(pieces) == 1 else f"{locator} (part {j + 1})"
            chunks.append({"id": f"k{cid}", "doc": doc["name"], "kind": doc["kind"], "locator": loc,
                           "order": order, "text": piece.strip()})
            cid += 1
            order += 1
    return chunks


_Q_START = re.compile(r"^\s*(?:Q(?:uestion)?\s*)?(\d{1,2})\s*[\.\):]\s+(.*)", re.I)
_MARKS = re.compile(r"[\[\(]\s*(\d+(?:\.\d+)?)\s*(?:marks?|pts?|points?)?\s*[\]\)]", re.I)


def parse_questions(doc: dict):
    """Split an assessment into numbered questions. Returns [{label, text, max_marks}]."""
    lines = []
    for _, t in doc["units"]:
        lines.extend(t.splitlines())
    qs, cur = [], None
    for ln in lines:
        m = _Q_START.match(ln)
        if m:
            if cur:
                qs.append(cur)
            cur = {"label": f"Q{m.group(1)}", "text": m.group(2).strip()}
        elif cur is not None and ln.strip():
            cur["text"] += " " + ln.strip()
    if cur:
        qs.append(cur)
    for q in qs:
        marks = _MARKS.findall(q["text"])
        q["max_marks"] = float(marks[-1]) if marks else 1.0
        q["text"] = _MARKS.sub("", q["text"]).strip()
    return qs


def suggest_marks(path, llm) -> dict:
    """Ask Gemini to read the marks a teacher wrote on a scanned or photographed quiz.

    Returns {"Q1": 3.0, ...} for the questions where a mark is clearly visible. The student must check these;
    handwriting is easy to misread, so nothing is saved until they confirm.
    """
    from .llm import parse_json

    p = Path(path)
    if llm is None or not getattr(llm, "online", False) or not p.exists():
        return {}
    images = []
    if p.suffix.lower() in IMAGE_EXT:
        images.append((p.read_bytes(), f"image/{'jpeg' if p.suffix.lower() in ('.jpg', '.jpeg') else p.suffix.lower()[1:]}"))
    elif p.suffix.lower() == ".pdf":
        import pdfplumber

        with pdfplumber.open(p) as pdf:
            for page in pdf.pages[:8]:
                buf = io.BytesIO()
                page.to_image(resolution=150).original.save(buf, format="PNG")
                images.append((buf.getvalue(), "image/png"))
    if not images:
        return {}
    raw = safe_generate(llm, 'This is a marked student quiz or exam. For each numbered question, give the marks the teacher awarded '
                             '(the written score next to it). Reply as JSON: {"Q1": 3, "Q2": 1.5}. Skip any question where no mark is clearly visible. '
                             'Do not guess.', images=images, json_mode=True)
    try:
        data = parse_json(raw) if raw else {}
        return {str(k).upper() if str(k).upper().startswith("Q") else f"Q{k}": float(v) for k, v in data.items()}
    except Exception:
        return {}
