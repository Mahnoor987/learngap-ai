"""Grade standing, final-exam outlook, marks at risk and the day-by-day study plan."""
from __future__ import annotations

import datetime as dt
import re
from collections import defaultdict

from . import breakdown, diagnose, mastery


def assessment_scores(course: dict) -> dict:
    """{component: [fraction per graded assessment]}. An assessment is one paper with all its questions."""
    out: dict[str, list] = defaultdict(list)
    for a in breakdown.assessments(course):
        if a["graded"] and a["max"]:
            out[a["component"]].append(a["earned"] / a["max"])
    return out


def standing(course: dict) -> dict:
    """Weighted marks earned so far, weight graded so far, and per-component rows."""
    scores = assessment_scores(course)
    rows, earned, graded_w = [], 0.0, 0.0
    for c in course["components"]:
        got = scores.get(c["name"], [])
        n_graded = min(len(got), c["n_total"])
        frac_done = n_graded / c["n_total"] if c["n_total"] else 0.0
        avg = sum(got) / len(got) if got else None
        e = c["weight"] * (avg or 0.0) * frac_done
        earned += e
        graded_w += c["weight"] * frac_done
        rows.append({"name": c["name"], "weight": c["weight"], "n_total": c["n_total"], "n_graded": n_graded,
                     "avg": avg, "earned": e, "is_final": c.get("is_final", False)})
    total_w = sum(c["weight"] for c in course["components"]) or 100.0
    return {"rows": rows, "earned": earned, "graded_weight": graded_w, "total_weight": total_w,
            "percent_so_far": (earned / graded_w) if graded_w else None, "remaining_weight": total_w - graded_w}


def outlook(course: dict, est: dict | None = None, target: float | None = None) -> dict:
    """Projected overall grade and what the final must score to hit the target."""
    est = est or mastery.estimate(course)
    st = standing(course)
    cm = mastery.course_mastery(course, est)
    target = target if target is not None else course["settings"].get("target", 0.8)
    rem = st["remaining_weight"]
    final_w = sum(r["weight"] for r in st["rows"] if r["is_final"] and r["n_graded"] == 0)
    res = {"standing": st, "mastery": cm, "target": target, "final_weight": final_w, "remaining_weight": rem}
    if rem > 0:
        # needed average score on ALL work still to be graded (final plus unmarked quizzes and assignments)
        res["needed_on_remaining"] = (target * st["total_weight"] - st["earned"]) / rem
        res["projected_overall"] = (st["earned"] + rem * cm["mean"]) / st["total_weight"]
        res["projected_range"] = ((st["earned"] + rem * cm["lo"]) / st["total_weight"],
                                  (st["earned"] + rem * cm["hi"]) / st["total_weight"])
    return res


def marks_at_risk(course: dict, est: dict | None = None) -> float:
    """Remaining weight x expected shortfall, in grade percentage points."""
    est = est or mastery.estimate(course)
    st = standing(course)
    return st["remaining_weight"] * (1 - mastery.course_mastery(course, est)["mean"])


def allocate_hours(risks: dict, total_hours: float, priority: dict | None = None) -> dict:
    priority = priority or {}
    w = {k: max(v, 0.01) * priority.get(k, 1.0) for k, v in risks.items()}
    tot = sum(w.values())
    return {k: total_hours * v / tot for k, v in w.items()}


def _minutes_for(mean: float) -> int:
    return int(round((30 + 60 * (1 - mean)) / 15.0) * 15)


def course_queue(course: dict, est: dict) -> list[dict]:
    """Ordered study items for one course: root causes first, then dependents, then checks."""
    g = diagnose.build_graph(course)
    name = {c["id"]: c["name"] for c in course["concepts"]}
    roots = {r["concept"]: r for r in diagnose.root_causes(g, est)}
    queue = []
    for cid in diagnose.rank_study_targets(g, est):
        e = est[cid]
        why = "Root cause behind other weak topics" if cid in roots else (
            "Depends on a weak prerequisite" if any(p in roots or est[p]["mean"] < 0.65 for p in g.predecessors(cid))
            else "Below the proficient level")
        queue.append({"course": course["name"], "concept": cid, "name": name[cid], "minutes": _minutes_for(e["mean"]),
                      "kind": "study", "reason": why})
    studied = {q["concept"] for q in queue}
    for cid, e in est.items():
        if cid not in studied and (e["level"] == "none" or e["confidence"] == "low"):
            queue.append({"course": course["name"], "concept": cid, "name": name[cid], "minutes": 30,
                          "kind": "check", "reason": "Estimate is uncertain: take a quick check"})
    return queue


def _practice_queue(course: dict, est: dict) -> list[dict]:
    """Spaced practice once the first pass is done: weakest topics again, then the rest."""
    name = {c["id"]: c["name"] for c in course["concepts"]}
    order = sorted(est, key=lambda c: est[c]["mean"])
    return [{"course": course["name"], "concept": c, "name": name[c], "minutes": 30, "kind": "practice",
             "reason": "Spaced practice to lock it in"} for c in order if est[c]["mean"] < 0.95]


def make_plan(courses: dict, days: int = 14, hours_per_day: float = 3.0, start: dt.date | None = None,
              priority: dict | None = None) -> dict:
    """courses: {name: course}. Returns {'days': [...], 'hours': {course: h}, 'risk': {course: points}}."""
    start = start or dt.date.today()
    ests = {n: mastery.estimate(c) for n, c in courses.items()}
    risk = {n: marks_at_risk(c, ests[n]) for n, c in courses.items()}
    alloc = allocate_hours(risk, days * hours_per_day, priority)
    queues = {n: course_queue(c, ests[n]) for n, c in courses.items()}
    budget = {n: alloc[n] * 60 for n in courses}
    out = []
    for d in range(days):
        left, sessions = hours_per_day * 60, []
        if d and d % 4 == 0 and risk:  # periodic re-check of the weakest topics
            n = max(risk, key=risk.get)
            weak = [q for q in queues[n] if q["kind"] == "study"][:2]
            if weak:
                sessions.append({"course": n, "name": " and ".join(w["name"] for w in weak), "minutes": 30,
                                 "kind": "recheck", "reason": "Re-check: confirm the earlier work stuck"})
                left -= 30
        while left >= 15:
            for n in courses:
                if not queues[n] and budget[n] > 0:
                    queues[n] = _practice_queue(courses[n], ests[n])
            cands = [n for n in courses if queues[n] and budget[n] > 0]
            if not cands:
                break
            n = max(cands, key=lambda k: budget[k])
            item = queues[n].pop(0)
            mins = int(min(item["minutes"], left, budget[n] if budget[n] >= 15 else item["minutes"]))
            mins = max(15, mins - mins % 15)
            sessions.append({**item, "minutes": mins})
            budget[n] -= mins
            left -= mins
        out.append({"day": d + 1, "date": start + dt.timedelta(days=d), "sessions": sessions,
                    "minutes": sum(s["minutes"] for s in sessions)})
    return {"days": out, "hours": alloc, "risk": risk}


# ---------------------------------------------------------------------------------------------
# Datesheet-aware planning
# ---------------------------------------------------------------------------------------------
def _as_date(x):
    if not x:
        return None
    return x if isinstance(x, dt.date) else dt.date.fromisoformat(str(x)[:10])


def _split_need(total: float, weights: dict, cap: dict) -> dict:
    """Split `total` minutes by weight, but never give a course more than it has time for; pass the excess on."""
    need, free, remaining = {}, set(weights), total
    while free:
        tw = sum(weights[n] for n in free)
        shares = {n: remaining * weights[n] / tw for n in free}
        capped = [n for n in free if shares[n] >= cap[n]]
        if not capped:
            need.update(shares)
            break
        for n in capped:
            need[n] = cap[n]
            remaining -= cap[n]
            free.discard(n)
    return need


def session_key(s: dict) -> str:
    """Identifies a planned topic across days, for check-ins."""
    return f"{s['course']}|{s.get('concept') or s['name']}"


def progress_from_log(log: dict) -> dict:
    """Turn daily check-ins into {'studied': {key: iso}, 'skipped': {key: iso}} (the latest day wins)."""
    studied, skipped = {}, {}
    for iso in sorted(log):
        entry = log[iso]
        for k in entry.get("skipped", []):
            if k not in studied:
                skipped[k] = iso
        for k in entry.get("done", []):
            studied[k] = iso
            skipped.pop(k, None)
        for k in entry.get("other", []):   # topics the student chose to study instead of, or besides, the plan
            studied[k] = iso
            skipped.pop(k, None)
    return {"studied": studied, "skipped": skipped}


def _apply_progress(queue: list, progress: dict) -> list:
    """Skipped topics come back first, untouched ones next, and topics already studied last (as revision)."""
    sk, done = progress.get("skipped", {}), progress.get("studied", {})
    first, fresh, last = [], [], []
    for q in queue:
        k = session_key(q)
        if k in sk:
            first.append({**q, "minutes": max(q["minutes"], 30),
                          "reason": f"You skipped this on {_as_date(sk[k]):%a %d %b}"})
        elif k in done:
            last.append({**q, "kind": "practice", "minutes": 30,
                         "reason": f"Studied on {_as_date(done[k]):%a %d %b}: revisit to lock it in"})
        else:
            fresh.append(q)
    return first + fresh + last


def make_exam_plan(courses: dict, exam_dates: dict | None = None, start: dt.date | None = None,
                   hours_per_day: float = 3.0, off_days=(), priority: dict | None = None,
                   default_days: int = 14, exam_day_factor: float = 0.5,
                   progress: dict | None = None, logged_days=()) -> dict:
    """Plan from today to the last exam, using each course's own exam date.

    - A course is only studied on days BEFORE its own exam. Once it is written, its time goes to the others.
    - Time is split by marks at risk x priority, capped by the days each course actually has before its exam.
    - Each day goes to the course that needs the most time per remaining day (closest and biggest need first).
    - The last study day before an exam is a final review of that course's weakest topics.
    - Days in `off_days` get no sessions; the time is re-planned onto the other days automatically.
    - On a day with an exam, study time for the other courses is cut to `exam_day_factor` (default half).
    - Courses without an exam date are planned up to the last dated exam (or `default_days` if there is none).
    - `progress` (from check-ins) brings skipped topics back first and moves already-studied topics to the end.
    - `logged_days` are days the student has already checked in on; they are closed and get no new sessions.
    """
    start = start or dt.date.today()
    off = {_as_date(d) for d in off_days}
    closed = {_as_date(d) for d in logged_days}
    progress = progress or {}
    exam = {n: _as_date((exam_dates or {}).get(n)) for n in courses}
    passed = [n for n in courses if exam[n] and exam[n] < start]
    active = {n: c for n, c in courses.items() if n not in passed}
    dated = {n: d for n, d in exam.items() if d and n in active}
    horizon = max(dated.values()) if dated else start + dt.timedelta(days=default_days - 1)
    if not active or horizon < start:
        return {"days": [], "hours": {}, "risk": {}, "exam_dates": dated, "passed": passed, "scheduled_hours": {}}
    deadline = {n: dated.get(n, horizon + dt.timedelta(days=1)) for n in active}  # last study day = deadline - 1

    ests = {n: mastery.estimate(c) for n, c in active.items()}
    risk = {n: marks_at_risk(c, ests[n]) for n, c in active.items()}
    dates = [start + dt.timedelta(days=i) for i in range((horizon - start).days + 1)]
    exam_today = {d: [n for n, e in dated.items() if e == d] for d in dates}
    minutes = {d: 0.0 if (d in off or d in closed) else hours_per_day * 60 * (exam_day_factor if exam_today[d] else 1.0) for d in dates}

    def avail(n, d):
        return d < deadline[n] and minutes[d] > 0

    cap = {n: sum(minutes[d] for d in dates if avail(n, d)) for n in active}
    usable = sum(minutes[d] for d in dates if any(avail(n, d) for n in active))
    prio = priority or {}
    weights = {n: max(risk[n], 0.01) * prio.get(n, 1.0) for n in active}
    need = _split_need(usable, weights, cap)
    planned = dict(need)

    queues = {n: _apply_progress(course_queue(c, ests[n]), progress) for n, c in active.items()}
    last_study = {n: max([d for d in dates if avail(n, d)], default=None) for n in active}
    study_days = [d for d in dates if minutes[d] > 0 and any(avail(n, d) for n in active)]
    out, scheduled = [], {n: 0 for n in active}

    def add(sessions, item, mins, kind=None, reason=None):
        n = item["course"]
        s = {**item, "minutes": mins}
        if kind:
            s["kind"] = kind
        if reason:
            s["reason"] = reason
        sessions.append(s)
        scheduled[n] += mins
        if n in need:
            need[n] -= mins

    for i, d in enumerate(dates):
        sessions, left = [], minutes[d]
        if d in off or d in closed:
            out.append({"day": i + 1, "date": d, "sessions": [], "minutes": 0, "off": d in off and d not in closed,
                        "logged": d in closed, "exams": exam_today[d]})
            continue
        here = [n for n in active if avail(n, d)]
        # final review on the last study day before each exam
        for n in here:
            if last_study[n] == d and dated.get(n):
                weakest = sorted(ests[n], key=lambda c: ests[n][c]["mean"])[:2]
                nm = {c["id"]: c["name"] for c in active[n]["concepts"]}
                for cid in weakest:
                    if left >= 30:
                        add(sessions, {"course": n, "concept": cid, "name": nm[cid], "minutes": 30, "kind": "review", "reason": ""},
                            30, "review", f"Final review before your {n} exam on {dated[n]:%a %d %b}")
                        left -= 30
        k = study_days.index(d) if d in study_days else 0
        if k and k % 4 == 0 and here:  # periodic re-check of the biggest risk still in play
            n = max(here, key=lambda x: risk[x])
            weak = [q for q in queues[n] if q["kind"] == "study"][:2]
            if weak and left >= 30:
                sessions.append({"course": n, "name": " and ".join(w["name"] for w in weak), "minutes": 30,
                                 "kind": "recheck", "reason": "Re-check: confirm the earlier work stuck"})
                scheduled[n] += 30
                need[n] -= 30
                left -= 30
        while left >= 15 and here:
            for n in here:
                if not queues[n]:
                    queues[n] = _practice_queue(active[n], ests[n])
            pool = [n for n in here if queues[n]]
            if not pool:
                break
            def days_left(n):
                return max(1, sum(1 for x in dates if x >= d and avail(n, x)))
            hungry = [n for n in pool if need[n] > 0]
            if hungry:
                n = max(hungry, key=lambda x: need[x] / days_left(x))
            else:  # everything planned is done: keep using the time on the nearest exam
                n = min(pool, key=lambda x: deadline[x])
            item = queues[n].pop(0)
            mins = int(min(item["minutes"], left, need[n] if need[n] >= 15 else item["minutes"]))
            mins = max(15, mins - mins % 15)
            add(sessions, item, mins)
            left -= mins
        out.append({"day": i + 1, "date": d, "sessions": sessions, "minutes": sum(s["minutes"] for s in sessions),
                    "off": False, "logged": False, "exams": exam_today[d]})
    return {"days": out, "hours": {n: planned.get(n, 0) / 60 for n in active}, "risk": risk, "exam_dates": dated,
            "passed": passed, "scheduled_hours": {n: m / 60 for n, m in scheduled.items()}}
