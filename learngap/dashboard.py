"""Numbers behind the dashboard: grade outlook, what to fix first, exam readiness, topic map and study habits."""
from __future__ import annotations

import datetime as dt

from . import diagnose, mastery, planner

LEVEL_COLOR = {"strong": "#14A37F", "prof": "#8FD0B5", "dev": "#F3C969", "weak": "#E8837A", "none": "#E3E6F0"}


def grade_outlook(course: dict, est: dict, target: float | None = None) -> dict:
    """Plain outlook for one course. 'known' is False until marks or answers are linked to topics."""
    o = planner.outlook(course, est, target)
    known = o["mastery"]["level"] != "none"
    out = {"target": o["target"], "remaining": o["remaining_weight"], "known": known,
           "earned": o["standing"]["earned"], "total": o["standing"]["total_weight"]}
    if o["remaining_weight"] > 0:
        out["needed"] = o["needed_on_remaining"]
    if known and "projected_overall" in o:
        out["projected"] = o["projected_overall"]
        out["range"] = o["projected_range"]
        lo, hi = o["projected_range"]
        t = o["target"]
        out["verdict"] = ("On track" if lo >= t else "Within reach" if hi >= t else "Behind")
        if out["verdict"] == "Within reach" and o["projected_overall"] >= t:
            out["verdict"] = "On track"
    else:
        out["verdict"] = "Not enough data"
    if "needed" in out:
        out["achievable"] = out["needed"] <= 1.0
    return out


def fix_first(courses: dict, ests: dict, limit: int = 8) -> list[dict]:
    """Weak topics that hold back the most other weak topics, across all courses (never merged between courses)."""
    rows = []
    for n, c in courses.items():
        est = ests[n]
        name = {k["id"]: k["name"] for k in c["concepts"]}
        for rc in diagnose.root_causes(diagnose.build_graph(c), est):
            e = est[rc["concept"]]
            rows.append({"course": n, "cid": rc["concept"], "topic": name[rc["concept"]], "mean": e["mean"],
                         "confidence": e["confidence"], "unlocks": len(rc["affected"]), "impact": rc["impact"],
                         "affected": [name[d] for d, _ in rc["affected"]][:4]})
    rows.sort(key=lambda r: (r["unlocks"], r["impact"]), reverse=True)
    return rows[:limit]


def exam_cards(courses: dict, ests: dict, exam_dates: dict, today: dt.date | None = None) -> list[dict]:
    """One card per course with an exam date: days left, mastery of the course and a plain verdict."""
    today = today or dt.date.today()
    out = []
    for n, d in exam_dates.items():
        if not d or n not in courses:
            continue
        cm = mastery.course_mastery(courses[n], ests[n])
        known = cm["level"] != "none"
        weak = sum(1 for e in ests[n].values() if e["level"] != "none" and e["mean"] < 0.70)
        unknown = sum(1 for e in ests[n].values() if e["level"] == "none")
        verdict = ("Not enough data" if not known else "On track" if cm["mean"] >= 0.70 else "Needs work" if cm["mean"] >= 0.50 else "Behind")
        out.append({"course": n, "date": d, "days": (d - today).days, "mean": cm["mean"] if known else None,
                    "weak": weak, "unknown": unknown, "verdict": verdict})
    return sorted(out, key=lambda x: (x["days"] < 0, abs(x["days"])))


def topic_map(course: dict, est: dict) -> list[dict]:
    return [{"cid": k["id"], "name": k["name"], "level": est[k["id"]]["level"], "mean": est[k["id"]]["mean"]}
            for k in course["concepts"] if k["id"] in est]


def habits(ps: dict, today: dt.date | None = None, days: int = 7) -> dict:
    """Last `days` days of check-ins: minutes planned vs studied, how much of the plan was followed, extra topics."""
    today = today or dt.date.today()
    rows, planned, studied, done_n, skipped_n, other_n = [], 0, 0, 0, 0, 0
    streak = 0
    for i in range(days):
        iso = (today - dt.timedelta(days=i)).isoformat()
        snap = ps.get("snapshots", {}).get(iso) or []
        lg = ps.get("log", {}).get(iso)
        p = sum(r["minutes"] for r in snap)
        row = {"date": iso, "planned": p, "studied": lg["minutes"] if lg else None,
               "done": len(lg.get("done", [])) if lg else 0, "skipped": len(lg.get("skipped", [])) if lg else 0,
               "other": len(lg.get("other", [])) if lg else 0, "note": (lg or {}).get("other_note", "") if lg else "",
               "checked": bool(lg)}
        rows.append(row)
        if lg:
            planned += p
            studied += lg["minutes"]
            done_n += row["done"]
            skipped_n += row["skipped"]
            other_n += row["other"] + (1 if row["note"] else 0)
    for r in rows:   # streak: consecutive days with a check-in, counting back from today (today may still be open)
        if r["checked"]:
            streak += 1
        elif r["date"] != today.isoformat():
            break
    n_checked = sum(1 for r in rows if r["checked"])
    return {"rows": list(reversed(rows)), "planned": planned, "studied": studied, "days_checked": n_checked,
            "followed": done_n / (done_n + skipped_n) if (done_n + skipped_n) else None, "other": other_n, "streak": streak}
