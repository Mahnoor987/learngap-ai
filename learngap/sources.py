"""Tell the student exactly where a topic is taught: file name plus slide or page numbers."""
from __future__ import annotations

import re
from collections import defaultdict

_LOC = re.compile(r"(slide|page)\s+(\d+)", re.I)


def _ranges(nums: list[int]) -> str:
    nums = sorted(set(nums))
    out, start, prev = [], None, None
    for n in nums + [None]:
        if start is None:
            start = prev = n
        elif n is not None and n == prev + 1:
            prev = n
        else:
            out.append(f"{start}" if start == prev else f"{start}–{prev}")
            start = prev = n
    return ", ".join(out)


def locations(course: dict, cid: str) -> list[tuple[str, str]]:
    """[(file name, 'slides 4-8, 10'), ...] for one topic, biggest source first."""
    concept = next((c for c in course["concepts"] if c["id"] == cid), None)
    if not concept:
        return []
    by_id = {c["id"]: c for c in course["chunks"]}
    found: dict[tuple[str, str], list[int]] = defaultdict(list)
    for i in concept["chunk_ids"]:
        ch = by_id.get(i)
        m = _LOC.search(ch["locator"]) if ch else None
        if m:
            found[(ch["doc"], m.group(1).lower())].append(int(m.group(2)))
    ranked = sorted(found.items(), key=lambda kv: -len(kv[1]))
    return [(doc, f"{'slide' if unit == 'slide' else 'page'}{'s' if len(set(n)) > 1 else ''} {_ranges(n)}")
            for (doc, unit), n in ranked]


def where_text(course: dict, cid: str, max_files: int = 3) -> str:
    locs = locations(course, cid)
    shown = [f"{doc}: {pages}" for doc, pages in locs[:max_files]]
    if len(locs) > max_files:
        shown.append(f"+{len(locs) - max_files} more file(s)")
    return "; ".join(shown)
