"""Clean text extracted from slides and PDFs before it is grouped into topics.

Problems this fixes (all seen in real course PDFs):
  * "(cid:123)" markers left by fonts the PDF reader could not decode
  * running headers/footers repeated on every slide (course name, date, page number)
  * math letters in odd Unicode forms (fancy italic letters) -> plain letters
  * reference lists with scrambled letters (broken font encoding) -> marked as junk
Chunks that are junk stay searchable by file and page, but are left out of topic discovery.
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

_CID = re.compile(r"\(?\bcid\s*:\s*\d+\)?", re.I)
_URL = re.compile(r"(?:https?://|www\.)\S+", re.I)
_WORD = re.compile(r"[A-Za-z]{3,}")
_DIGITS = re.compile(r"\d+")


def clean_text(t: str) -> str:
    t = unicodedata.normalize("NFKC", t)
    t = _CID.sub(" ", t)
    t = _URL.sub(" ", t)
    return re.sub(r"[ \t]+", " ", t).strip()


def _shape(line: str) -> str:
    return _DIGITS.sub("#", re.sub(r"\s+", " ", line.strip().lower()))


def strip_running_lines(chunks: list[dict]) -> int:
    """Remove lines that repeat across many chunks of one file (headers, footers). Returns lines removed."""
    removed = 0
    by_doc: dict[str, list[dict]] = {}
    for c in chunks:
        by_doc.setdefault(c["doc"], []).append(c)
    for doc_chunks in by_doc.values():
        n = len(doc_chunks)
        if n < 6:
            continue
        seen = Counter()
        for c in doc_chunks:
            for s in {_shape(l) for l in c["text"].splitlines() if l.strip()}:
                seen[s] += 1
        common = {s for s, k in seen.items() if k >= max(4, 0.25 * n) and len(s) >= 3}
        for c in doc_chunks:
            lines = c["text"].splitlines()
            keep = [l for l in lines if _shape(l) not in common]
            if len(keep) != len(lines):
                removed += len(lines) - len(keep)
                c["text"] = "\n".join(keep).strip()
    return removed


def mark_garbled(chunks: list[dict], min_known: float = 0.45) -> int:
    """Flag chunks whose words are mostly unique nonsense (broken font encoding).

    A word is 'known' if it is an English stop word or appears in at least 3 other chunks of the course.
    Real prose and slides score high; scrambled text scores near zero.
    """
    df = Counter()
    toks = []
    for c in chunks:
        ws = {w.lower() for w in _WORD.findall(c["text"])}
        toks.append(ws)
        df.update(ws)
    flagged = 0
    enough = len(chunks) >= 100  # word statistics mean nothing on a tiny course
    for c, ws in zip(chunks, toks):
        listy = _WORD.findall(c["text"])
        if len(listy) < 4:
            c["junk"] = len(c["text"].strip()) < 15 and len(listy) < 2
            flagged += bool(c["junk"])
            continue
        known = sum(1 for w in ws if w in ENGLISH_STOP_WORDS or df[w] >= 3)
        odd_caps = sum(1 for w in re.findall(r"\S+", c["text"]) if re.search(r"[a-z][A-Z]", w))
        c["junk"] = bool((enough and len(listy) >= 6 and known / max(1, len(ws)) < min_known)
                         or odd_caps / max(1, len(listy)) > 0.3)
        flagged += c["junk"]
    return flagged


def prepare(course: dict) -> dict:
    """Idempotent: clean every chunk's text and flag junk chunks. Safe to run on every rebuild."""
    for c in course["chunks"]:
        c["text"] = clean_text(c["text"])
    removed = strip_running_lines(course["chunks"])
    for c in course["chunks"]:
        c["text"] = clean_text(c["text"])
    flagged = mark_garbled(course["chunks"])
    return {"header_lines_removed": removed, "junk_chunks": flagged}
