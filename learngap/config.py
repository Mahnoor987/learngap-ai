"""Settings read at call time so tests and the app can change them."""
import os
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv()
except Exception:  # python-dotenv is optional
    pass

ROOT = Path(__file__).resolve().parent.parent

# Mastery bands (fractions). Strong is 85% and above, as chosen by the student.
BANDS = [("Strong", 0.85), ("Proficient", 0.70), ("Developing", 0.50), ("Weak", 0.0)]


def data_dir() -> Path:
    p = Path(os.getenv("LEARNGAP_DATA", ROOT / "data"))
    p.mkdir(parents=True, exist_ok=True)
    return p


def gemini_key() -> str:
    return os.getenv("GEMINI_API_KEY", "").strip()


def gemini_model() -> str:
    return os.getenv("GEMINI_MODEL", "gemini-flash-latest").strip()


def gemini_embed_model() -> str:
    return os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001").strip()
