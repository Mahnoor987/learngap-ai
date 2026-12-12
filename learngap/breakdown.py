"""Marks breakdown: every quiz, assignment and exam with the marks secured, grouped by grading component."""
from __future__ import annotations

import re

_Q_END = re.compile(r"^(.*?)[\s\-]+((?:Q|Question)\s*\d+[A-Za-z]?)$", re.I)


def _group_and_question(item: dict) -> tuple[str, str]:
    if item.get("group"):
        return item["group"], item.get("question") or item["title"]
    m = _Q_END.match(item["title"])
    return (m.group(1), m.group(2)) if m else (item["title"], "Total")


def _natural(s: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def assessments(course: dict) -> list[dict]:
    """One entry per assessment: {component, name, earned, max, percent, graded, n_questions, questions[]}.

    Parts of one paper ('Quiz 3 Part A' and 'Quiz 3 Part B') are shown together as 'Quiz 3'.
    Questions that have no mark yet are listed but not counted.
    """
    groups: dict[tuple[str, str], dict] = {}
    for it in course["items"]:
        if it.get("superseded"):
            continue
        group, question = _group_and_question(it)
        name = re.sub(r"\s+Part\s+[A-Z]\b", "", group).strip()
        g = groups.setdefault((it.get("component") or "Other", name),
                              {"component": it.get("component") or "Other", "name": name, "earned": 0.0, "max": 0.0,
                               "graded": 0, "questions": []})
        done = it.get("earned") is not None
        if done:
            g["earned"] += float(it["earned"])
            g["max"] += float(it["max"])
            g["graded"] += 1
        g["questions"].append({"id": it.get("id"), "question": (group + " " + question).strip() if group != name else question,
                               "earned": it.get("earned"), "max": it["max"]})
    out = []
    for g in groups.values():
        g["n_questions"] = len(g["questions"])
        g["percent"] = g["earned"] / g["max"] if g["max"] else None
        out.append(g)
    return sorted(out, key=lambda g: (_natural(g["component"]), _natural(g["name"])))


def update_marks(course: dict, edits: list[dict]) -> int:
    """edits: [{'id', 'earned', 'max'}]. Marks changed by hand are protected from later Classroom syncs."""
    by_id = {i["id"]: i for i in course["items"]}
    n = 0
    for e in edits:
        it = by_id.get(e["id"])
        if not it:
            continue
        earned = None if e.get("earned") is None else float(e["earned"])
        mx = float(e["max"]) if e.get("max") else it["max"]
        if earned is not None and (earned < 0 or earned > mx):
            raise ValueError(f"{it['title']}: marks must be between 0 and {mx:g}.")
        if earned != it.get("earned") or mx != it["max"]:
            it["earned"], it["max"], it["edited"] = earned, mx, True
            n += 1
    return n


def add_manual(course: dict, component: str, name: str, earned: float, max_marks: float, topics: str = "") -> bool:
    """Add one mark typed in by the student (for example a midterm seen at the paper review)."""
    from . import pipeline
    name = name.strip()
    if not name or max_marks <= 0 or not 0 <= earned <= max_marks:
        raise ValueError("Give the assessment a name, and marks between 0 and the maximum.")
    new = pipeline.add_graded_item(course, f"manual:{component}|{name}".lower(), name, earned, max_marks,
                                   (topics or name).strip(), component, group=name, question="Total")
    for it in course["items"]:
        if it.get("source_id") == f"manual:{component}|{name}".lower():
            it["edited"] = True
    return new


def remove_assessment(course: dict, component: str, name: str) -> int:
    """Remove every question of one assessment. A Classroom item that is removed comes back at the next sync."""
    ids = {q["id"] for a in assessments(course) if a["component"] == component and a["name"] == name for q in a["questions"]}
    before = len(course["items"])
    course["items"] = [i for i in course["items"] if i["id"] not in ids]
    return before - len(course["items"])
