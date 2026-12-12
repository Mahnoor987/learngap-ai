"""Find the student's original files on disk, so they can be downloaded again."""
from __future__ import annotations

import glob
import io
import zipfile
from pathlib import Path

from .store import slug


def find_file(course: dict, doc: dict, root: Path) -> Path | None:
    """Locate the original of a course file: stored path, then the course folder, then anywhere under materials."""
    p = doc.get("path")
    if p and Path(p).is_file():
        return Path(p)
    own = root / slug(course["name"]) / doc["name"]
    if own.is_file():
        return own
    if root.exists():
        for f in root.rglob(glob.escape(doc["name"])):
            if f.is_file():
                return f
    return None


def zip_course_files(course: dict, root: Path) -> tuple[bytes, int, list[str]]:
    """All original files of a course in one zip. Returns (zip bytes, files included, names not found)."""
    buf, missing, n = io.BytesIO(), [], 0
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for d in course["docs"]:
            f = find_file(course, d, root)
            if f is None:
                missing.append(d["name"])
                continue
            z.write(f, arcname=f.name)
            n += 1
    return buf.getvalue(), n, missing
