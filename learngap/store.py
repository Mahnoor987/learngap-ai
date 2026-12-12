"""Simple JSON storage: one file per course, everything stays on the student's machine."""
from __future__ import annotations

import json
import re
import time

from . import config


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "course"


def new_course(name: str) -> dict:
    return {
        "name": name,
        "docs": [],        # {name, kind, n_chunks}
        "chunks": [],      # {id, doc, kind, locator, order, text}
        "concepts": [],    # {id, name, keywords, chunk_ids, position}
        "edges": [],       # {src, dst, score, source}
        "items": [],       # graded work: {id, component, title, earned, max, text, concepts, date}
        "components": [],  # {name, weight, n_total, is_final}
        "answers": [],     # diagnostic answers: {concept, score, weight, ts, source}
        "settings": {"target": 0.80, "priority": 1.0, "exam_date": None},
    }


class Store:
    def __init__(self, root=None):
        self.root = root or config.data_dir()

    def path(self, name: str):
        return self.root / f"{slug(name)}.json"

    def list_courses(self) -> list[str]:
        out = []
        for p in sorted(self.root.glob("*.json")):
            if p.name == "llm_cache.json":
                continue
            try:
                out.append(json.loads(p.read_text(encoding="utf-8"))["name"])
            except Exception:
                continue
        return out

    def load(self, name: str) -> dict:
        p = self.path(name)
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
        return new_course(name)

    def save(self, course: dict):
        self.path(course["name"]).write_text(json.dumps(course, ensure_ascii=False), encoding="utf-8")

    def delete(self, name: str):
        p = self.path(name)
        if p.exists():
            p.unlink()


def add_answer(course: dict, concept_id: str, score: float, weight: float = 1.0, source: str = "diagnostic"):
    course["answers"].append({"concept": concept_id, "score": float(score), "weight": float(weight),
                              "ts": time.time(), "source": source})


# ---- plan settings (shared by all courses): study hours per day and days the student cannot study ----
def _plan_path():
    return config.data_dir() / "plan_settings.json"


def load_plan_settings() -> dict:
    try:
        d = json.loads(_plan_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        d = {}
    return {"hours_per_day": float(d.get("hours_per_day", 3.0)), "off_days": sorted(set(d.get("off_days", []))),
            "log": d.get("log", {}), "snapshots": d.get("snapshots", {})}


def save_plan_settings(settings: dict):
    keep = sorted(settings.get("snapshots", {}))[-21:]
    _plan_path().write_text(json.dumps({
        "hours_per_day": settings["hours_per_day"], "off_days": sorted(set(settings["off_days"])),
        "log": settings.get("log", {}), "snapshots": {k: settings["snapshots"][k] for k in keep}}), encoding="utf-8")
