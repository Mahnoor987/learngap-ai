import copy
import datetime as dt
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest  # noqa: E402

from learngap import pipeline, planner  # noqa: E402
from learngap.store import Store, load_plan_settings, save_plan_settings  # noqa: E402

D = dt.date


@pytest.fixture(scope="module")
def two_courses():
    tmp = Path(tempfile.mkdtemp())
    a = pipeline.load_sample(Store(tmp), tmp / "files", name="Course A")
    b = copy.deepcopy(a)
    b["name"] = "Course B"
    return {"Course A": a, "Course B": b}


START = D(2026, 12, 14)
EXAMS = {"Course A": D(2026, 12, 18), "Course B": D(2026, 12, 23)}


def _plan(c, **kw):
    return planner.make_exam_plan(c, EXAMS, START, kw.pop("hours", 3.0), **kw)


def test_course_is_only_studied_before_its_own_exam(two_courses):
    plan = _plan(two_courses)
    for d in plan["days"]:
        for s in d["sessions"]:
            assert d["date"] < EXAMS[s["course"]]


def test_gap_days_after_first_exam_go_to_the_other_course(two_courses):
    plan = _plan(two_courses)
    after = [d for d in plan["days"] if D(2026, 12, 18) < d["date"] < D(2026, 12, 23)]
    assert after and all(s["course"] == "Course B" for d in after for s in d["sessions"])
    assert all(d["minutes"] > 0 for d in after)


def test_planned_horizon_ends_at_the_last_exam(two_courses):
    plan = _plan(two_courses)
    assert plan["days"][0]["date"] == START and plan["days"][-1]["date"] == D(2026, 12, 23)
    assert plan["days"][-1]["exams"] == ["Course B"] and plan["days"][-1]["minutes"] == 0


def test_final_review_is_on_the_last_study_day_before_the_exam(two_courses):
    plan = _plan(two_courses)
    day = next(d for d in plan["days"] if d["date"] == D(2026, 12, 17))
    assert any(s["kind"] == "review" and s["course"] == "Course A" for s in day["sessions"])


def test_exam_day_has_reduced_study_time(two_courses):
    plan = _plan(two_courses)
    day = next(d for d in plan["days"] if d["date"] == D(2026, 12, 18))
    assert day["minutes"] <= 90 and day["exams"] == ["Course A"]


def test_day_off_has_no_sessions_and_time_moves_to_other_days(two_courses):
    base = _plan(two_courses)
    off = _plan(two_courses, off_days=[D(2026, 12, 15), D(2026, 12, 16)])
    for d in off["days"]:
        if d["date"] in (D(2026, 12, 15), D(2026, 12, 16)):
            assert d["off"] and d["sessions"] == []
    # Course A loses two of its four study days, so it has less time in total, but it still gets a plan
    assert 0 < off["scheduled_hours"]["Course A"] < base["scheduled_hours"]["Course A"]
    for d in off["days"]:
        for s in d["sessions"]:
            assert d["date"] < EXAMS[s["course"]]


def test_course_with_no_days_before_exam_is_handled(two_courses):
    plan = planner.make_exam_plan(two_courses, {"Course A": START, "Course B": D(2026, 12, 20)}, START, 3.0)
    assert not any(s["course"] == "Course A" for d in plan["days"] for s in d["sessions"])


def test_finished_exam_is_dropped(two_courses):
    plan = planner.make_exam_plan(two_courses, {"Course A": D(2026, 12, 1), "Course B": D(2026, 12, 20)}, START, 3.0)
    assert plan["passed"] == ["Course A"] and "Course A" not in plan["hours"]


def test_no_dates_falls_back_to_a_default_horizon(two_courses):
    plan = planner.make_exam_plan(two_courses, {}, START, 2.0, default_days=7)
    assert len(plan["days"]) == 7 and all(d["minutes"] <= 120 for d in plan["days"])


def test_daily_budget_is_respected(two_courses):
    plan = _plan(two_courses, hours=2.0)
    assert all(d["minutes"] <= 120 for d in plan["days"])


def test_earlier_exam_gets_more_time_per_day(two_courses):
    plan = _plan(two_courses)
    first_days = [d for d in plan["days"] if d["date"] < D(2026, 12, 18)]
    a = sum(s["minutes"] for d in first_days for s in d["sessions"] if s["course"] == "Course A")
    b = sum(s["minutes"] for d in first_days for s in d["sessions"] if s["course"] == "Course B")
    assert a > b


def test_plan_settings_roundtrip(monkeypatch, tmp_path):
    monkeypatch.setenv("LEARNGAP_DATA", str(tmp_path))
    assert load_plan_settings() == {"hours_per_day": 3.0, "off_days": [], "log": {}, "snapshots": {}}
    save_plan_settings({"hours_per_day": 4.5, "off_days": ["2026-12-15", "2026-12-15"], "log": {"2026-12-14": {"minutes": 60}},
                        "snapshots": {"2026-12-14": []}})
    got = load_plan_settings()
    assert got["hours_per_day"] == 4.5 and got["off_days"] == ["2026-12-15"] and got["log"]["2026-12-14"]["minutes"] == 60


def _first_study(plan, course):
    return next(s for d in plan["days"] for s in d["sessions"] if s["course"] == course and s["kind"] == "study")


def test_skipped_topic_comes_back_first_and_studied_topic_goes_last(two_courses):
    base = _plan(two_courses)
    second = [s for d in base["days"] for s in d["sessions"] if s["course"] == "Course A" and s["kind"] == "study"][2]
    first = _first_study(base, "Course A")
    log = {"2026-12-14": {"minutes": 60, "done": [planner.session_key(first)], "skipped": [planner.session_key(second)]}}
    plan = planner.make_exam_plan(two_courses, EXAMS, D(2026, 12, 15), 3.0, progress=planner.progress_from_log(log))
    nxt = _first_study(plan, "Course A")
    assert nxt["concept"] == second["concept"] and "skipped" in nxt["reason"]
    again = [s for d in plan["days"] for s in d["sessions"] if s["course"] == "Course A" and s["concept"] == first["concept"]]
    assert all(s["kind"] != "study" for s in again)  # only revisited as practice


def test_later_study_clears_an_earlier_skip():
    log = {"2026-12-14": {"done": [], "skipped": ["A|x"]}, "2026-12-15": {"done": ["A|x"], "skipped": []}}
    p = planner.progress_from_log(log)
    assert "A|x" in p["studied"] and "A|x" not in p["skipped"]


def test_logged_day_is_closed(two_courses):
    plan = planner.make_exam_plan(two_courses, EXAMS, START, 3.0, logged_days=[START])
    assert plan["days"][0]["logged"] and plan["days"][0]["sessions"] == [] and not plan["days"][0]["off"]
    assert plan["days"][1]["minutes"] > 0
