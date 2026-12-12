"""Import graded marks from a CSV file (course, quiz, question, topic, marks, out of)."""
from __future__ import annotations

import csv
import io
import re

from . import pipeline

REQUIRED = ("course", "quiz", "question", "marks", "out of")


def _num(v):
    """'4', '1.5', '20?' -> float, '' -> None."""
    m = re.search(r"-?\d+(?:\.\d+)?", str(v or ""))
    return float(m.group()) if m else None


def _same_course(csv_course: str, course_name: str) -> bool:
    """A CSV course matches when its first word appears in the course name (tools, cs587, machine)."""
    words = re.findall(r"[a-z0-9]+", (csv_course or "").lower())
    return bool(words) and words[0] in course_name.lower()


def read_rows(data: bytes) -> list[dict]:
    text = data.decode("utf-8-sig", errors="replace")
    rows = list(csv.DictReader(io.StringIO(text)))
    rows = [{(k or "").strip().lower(): (v or "").strip() for k, v in r.items()} for r in rows]
    if not rows or any(c not in rows[0] for c in REQUIRED):
        raise ValueError("The file needs these columns: Course, Quiz, Question, Topic tested, Marks, Out of.")
    return rows


def import_marks(course: dict, rows: list[dict], component: str | None = None) -> dict:
    """Add the rows that belong to this course as graded items. Running it twice does not duplicate anything."""
    added = updated = other = bad = 0
    for r in rows:
        if not _same_course(r["course"], course["name"]):
            other += 1
            continue
        earned, mx = _num(r["marks"]), _num(r["out of"])
        if earned is None or not mx or mx <= 0 or earned < 0 or earned > mx:
            bad += 1
            continue
        title = f"{r['quiz']} {r['question']}".strip()
        key = f"csv:{r['course']}|{r['quiz']}|{r['question']}".lower()
        topic = r.get("topic tested") or r.get("topic") or title
        comp = component or pipeline.component_for(course, r["quiz"])
        if pipeline.add_graded_item(course, key, title, earned, mx, topic, comp, group=r["quiz"], question=r["question"]):
            added += 1
        else:
            updated += 1
    replaced = _supersede_totals(course, rows)
    return {"added": added, "updated": updated, "other_course": other, "skipped": bad, "replaced": replaced}


def _quiz_name(q: str) -> str:
    return re.sub(r"\s+Part\s+[A-Z]\b", "", q).strip()


def _supersede_totals(course: dict, rows: list[dict]) -> int:
    """A Classroom total (for example 'Quiz 3 and solution', 32.5/40) is replaced by the question-level marks of the same paper.

    Matches by quiz name at the start of the title and by the same maximum, so a different paper is never touched.
    The Classroom item stays in the file (flagged), so a later sync does not add it back.
    """
    totals: dict[str, float] = {}
    for r in rows:
        if _same_course(r["course"], course["name"]) and _num(r["out of"]) and _num(r["marks"]) is not None:
            totals[_quiz_name(r["quiz"])] = totals.get(_quiz_name(r["quiz"]), 0.0) + _num(r["out of"])
    n = 0
    for it in course["items"]:
        if it.get("source_id", "").startswith(("csv:", "manual:")) or it.get("superseded") or it.get("edited"):
            continue
        for quiz, mx in totals.items():
            if re.match(r"^\s*" + re.escape(quiz) + r"(?!\d)", it["title"], re.I) and abs(float(it["max"]) - mx) < 1e-6:
                it["superseded"] = True
                n += 1
                break
    return n
