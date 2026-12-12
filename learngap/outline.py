"""Read the grading breakdown (weights and counts) from a course outline that is already in the course."""
from __future__ import annotations

import re

_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
# (pattern in the outline, name shown in the app, default count when the outline gives none, is final exam)
_KINDS = [
    (r"quizz?es|quiz", "Quizzes", 4, False),
    (r"assignments?|homeworks?", "Assignments", 4, False),
    (r"labs?", "Labs", 1, False),
    (r"projects?", "Project", 1, False),
    (r"pre-?test", "Pretest", 1, False),
    (r"mid-?term(?: exam)?s?", "Midterm", 1, False),
    (r"final(?: exam)?", "Final exam", 1, True),
    (r"participation", "Participation", 1, False),
]


def _count(segment: str, default: int) -> int:
    m = re.search(r"there (?:will|are) (?:be )?(\d+|" + "|".join(_WORDS) + r")(?:\s*(?:to|-)\s*(\d+|" + "|".join(_WORDS) + r"))?", segment, re.I)
    if not m:
        return default
    vals = [(_WORDS.get(g.lower()) or int(g)) for g in m.groups() if g]
    return max(vals)


def parse_grading(course: dict) -> list[dict]:
    """Return [{name, weight, n_total, is_final}] found under 'Grading Breakup', or [] when no outline is present."""
    for ch in course.get("chunks", []):
        t = re.sub(r"\s+", " ", ch.get("text", ""))
        m = re.search(r"Grading Breakup", t, re.I)
        if not m:
            continue
        body = t[m.end():]
        cut = re.search(r"Examination Detail|Late Assignment|Add anything else", body, re.I)
        body = body[:cut.start()] if cut else body
        hits = []
        for pat, name, default, final in _KINDS:
            h = re.search(r"(?<![A-Za-z])(?:" + pat + r")(?![A-Za-z])", body, re.I)
            if h:
                hits.append((h.start(), name, default, final))
        hits.sort()
        out = []
        for i, (pos, name, default, final) in enumerate(hits):
            seg = body[pos:(hits[i + 1][0] if i + 1 < len(hits) else len(body))]
            w = re.search(r"(\d+(?:\.\d+)?)\s*%", seg)
            if not w or float(w.group(1)) <= 0:
                continue
            out.append({"name": name, "weight": float(w.group(1)), "n_total": _count(seg, default), "is_final": final})
        if out:
            return out
    return []
