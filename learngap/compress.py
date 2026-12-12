"""Shrink heavy files before they are read.

Scanned notes are often 10-20 MB because every page is a full-size photo. Reading them (and sending them to
Gemini) is slow and eats the free quota, so big PDFs and photos are recompressed once, in place, before reading.
Text stays sharp: pages are kept at about 1500 px on the long side, which is still easy to read.
Nothing here may ever stop a file from being read: on any problem the original file is left untouched.
"""
from __future__ import annotations

import io
import os
from pathlib import Path

PDF_MIN_BYTES = 2_000_000   # smaller PDFs are left alone
IMG_MIN_BYTES = 1_500_000
MAX_SIDE_PDF = 1500
MAX_SIDE_IMG = 2000
JPEG_QUALITY = 60
MIN_GAIN = 0.8  # keep the new file only if it is at most 80% of the old size


def _shrink_pdf(src: Path, dst: Path) -> bool:
    from pypdf import PdfReader, PdfWriter

    w = PdfWriter(clone_from=PdfReader(str(src)))
    changed = False
    for page in w.pages:
        for im in list(page.images):
            try:
                img = im.image
                if img.mode not in ("RGB", "L"):
                    img = img.convert("RGB")
                if max(img.size) > MAX_SIDE_PDF:
                    img.thumbnail((MAX_SIDE_PDF, MAX_SIDE_PDF))
                im.replace(img, quality=JPEG_QUALITY)
                changed = True
            except Exception:
                continue  # an odd image type: keep it as it is
        page.compress_content_streams()
    if not changed:
        return False
    w.compress_identical_objects()
    with open(dst, "wb") as fh:
        w.write(fh)
    return True


def _shrink_image(src: Path, dst: Path) -> bool:
    from PIL import Image, ImageOps

    img = ImageOps.exif_transpose(Image.open(src))
    if max(img.size) > MAX_SIDE_IMG:
        img.thumbnail((MAX_SIDE_IMG, MAX_SIDE_IMG))
    if src.suffix.lower() == ".png":
        img.save(dst, "PNG")
    else:
        img.convert("RGB").save(dst, "JPEG", quality=75)
    return True


def compress_file(path) -> int:
    """Recompress one heavy PDF or photo in place. Returns the bytes saved (0 if left alone)."""
    p = Path(path)
    try:
        ext = p.suffix.lower()
        size = p.stat().st_size
        if ext == ".pdf" and size >= PDF_MIN_BYTES:
            fn = _shrink_pdf
        elif ext in (".jpg", ".jpeg", ".png") and size >= IMG_MIN_BYTES:
            fn = _shrink_image
        else:
            return 0
        tmp = p.with_name(p.name + ".tmp")
        try:
            ok = fn(p, tmp)
            if ok and tmp.exists() and 0 < tmp.stat().st_size <= size * MIN_GAIN:
                saved = size - tmp.stat().st_size
                os.replace(tmp, p)
                return saved
            return 0
        finally:
            tmp.unlink(missing_ok=True)
    except Exception:
        return 0
