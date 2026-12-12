"""Read a scanned or photographed graded paper: which course, which quiz, and the marks on each question.

The result is only a draft. The student reviews and corrects it before anything is saved.
"""
from __future__ import annotations

import io
import re
from pathlib import Path

from . import marks_import
from .ingest import IMAGE_EXT
from .llm import parse_json, safe_generate

PROMPT = """This is a graded paper (a quiz, assignment or exam) of a university student. Read it and reply as JSON only:
{{"course": <one of the names below, exactly as written, or null if you cannot tell>,
 "assessment": <for example "Quiz 2", "Midterm", "Assignment 1">,
 "kind": <"quiz", "assignment", "midterm", "final" or "other">,
 "questions": [{{"label": "Q1", "earned": <marks the teacher gave>, "max": <marks the question is worth>, "topic": <a few words on what it tests>}}],
 "total_earned": <total written on the paper or null>, "total_max": <total possible or null>,
 "unsure": [<anything you could not read clearly>]}}
Courses: {courses}
Use only what is written on the paper. If a mark is unclear, use null for it and mention it in "unsure". Do not guess."""


def _small(img) -> tuple[bytes, str]:
    """Shrink a page to about 1400 px and JPEG it: the AI reads handwriting fine at that size and the upload is about 10x smaller."""
    img = img.convert("RGB")
    img.thumbnail((1400, 1400))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=75)
    return buf.getvalue(), "image/jpeg"


def _images(path: Path) -> list[tuple[bytes, str]]:
    from PIL import Image

    if path.suffix.lower() in IMAGE_EXT:
        return [_small(Image.open(path))]
    if path.suffix.lower() == ".pdf":
        import pdfplumber

        with pdfplumber.open(path) as pdf:
            return [_small(page.to_image(resolution=110).original) for page in pdf.pages[:6]]
    return []


def _num(v):
    m = re.search(r"-?\d+(?:\.\d+)?", str(v if v is not None else ""))
    return float(m.group()) if m else None


def _course_from(value, course_names: list[str]) -> str | None:
    if not value:
        return None
    v = str(value).strip().lower()
    for n in course_names:
        if n.lower() == v:
            return n
    hits = [n for n in course_names if marks_import._same_course(str(value), n)]
    return hits[0] if len(hits) == 1 else None


def read_paper(path, llm, course_names: list[str]) -> dict:
    """Draft = {course, assessment, kind, questions[{label, earned, max, topic}], unsure[], read_by_ai}."""
    p = Path(path)
    draft = {"file": p.name, "course": None, "assessment": re.sub(r"[_\-]+", " ", p.stem).strip(), "kind": "quiz",
             "questions": [], "unsure": [], "read_by_ai": False}
    images = _images(p) if p.exists() else []
    raw = safe_generate(llm, PROMPT.format(courses="; ".join(course_names)), images=images, json_mode=True) if images else None
    if not raw:
        why = getattr(llm, "last_error", None)
        draft["unsure"].append("The AI could not read this paper" + (f" ({why})" if why else "") + ". Please fill in the details yourself"
                               + (", or try again after the free quota resets." if why and ("quota" in why.lower() or "exhaust" in why.lower()) else "."))
        return draft
    try:
        data = parse_json(raw)
    except Exception:
        draft["unsure"].append("The AI reply could not be understood, so please fill in the details yourself.")
        return draft
    draft["read_by_ai"] = True
    draft["course"] = _course_from(data.get("course"), course_names)
    draft["assessment"] = str(data.get("assessment") or draft["assessment"]).strip()
    draft["kind"] = str(data.get("kind") or "quiz").lower()
    qs = []
    for i, q in enumerate(data.get("questions") or [], 1):
        label = str(q.get("label") or f"Q{i}").strip()
        qs.append({"label": label, "earned": _num(q.get("earned")), "max": _num(q.get("max")), "topic": str(q.get("topic") or "").strip()})
    if not qs and _num(data.get("total_max")):
        qs = [{"label": "Total", "earned": _num(data.get("total_earned")), "max": _num(data.get("total_max")), "topic": ""}]
    draft["questions"] = qs
    draft["unsure"] += [str(u) for u in (data.get("unsure") or [])]
    if not draft["course"]:
        draft["unsure"].append("I could not tell which course this belongs to. Please choose it.")
    s_e, t_e = sum(q["earned"] or 0 for q in qs), _num(data.get("total_earned"))
    if qs and t_e is not None and abs(s_e - t_e) > 0.01 and all(q["earned"] is not None for q in qs):
        draft["unsure"].append(f"The question marks add up to {s_e:g}, but the paper's total says {t_e:g}. Please check.")
    return draft


def problems(questions: list[dict]) -> list[str]:
    """What stops a draft from being saved."""
    out = []
    for q in questions:
        if q.get("earned") is None or not q.get("max"):
            continue
        if q["earned"] < 0 or q["earned"] > q["max"]:
            out.append(f"{q['label']}: marks must be between 0 and {q['max']:g}.")
    if not any(q.get("earned") is not None and q.get("max") for q in questions):
        out.append("Enter at least one question with its marks and maximum.")
    return out


def save_paper(course: dict, assessment: str, component: str, questions: list[dict]) -> dict:
    """Save the reviewed marks into one course. Saving the same paper again updates it instead of duplicating it."""
    errs = problems(questions)
    if errs or not assessment.strip():
        raise ValueError(" ".join(errs) or "Give the paper a name, for example Quiz 2.")
    rows = [{"course": course["name"], "quiz": assessment.strip(), "question": q["label"], "topic tested": q.get("topic") or assessment,
             "marks": q["earned"], "out of": q["max"]} for q in questions if q.get("earned") is not None and q.get("max")]
    return marks_import.import_marks(course, rows, component=component)
