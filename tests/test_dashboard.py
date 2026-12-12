import datetime as dt
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from learngap import dashboard, mastery, planner  # noqa: E402
import tempfile  # noqa: E402

from learngap import pipeline  # noqa: E402
from learngap.store import Store  # noqa: E402


def build_sample():
    tmp = Path(tempfile.mkdtemp())
    return pipeline.load_sample(Store(tmp), tmp / "files")


def test_habits_count_planned_studied_followed_and_other():
    today = dt.date(2026, 12, 13)
    iso = lambda n: (today - dt.timedelta(days=n)).isoformat()  # noqa: E731
    ps = {"snapshots": {iso(0): [{"minutes": 60}, {"minutes": 30}], iso(1): [{"minutes": 90}]},
          "log": {iso(0): {"minutes": 45, "done": ["a|1"], "skipped": ["a|2"], "other": ["a|9"], "other_note": "did the assignment"},
                  iso(1): {"minutes": 90, "done": ["a|3"], "skipped": []}}}
    h = dashboard.habits(ps, today)
    assert h["days_checked"] == 2 and h["streak"] == 2
    assert h["planned"] == 180 and h["studied"] == 135
    assert abs(h["followed"] - 2 / 3) < 1e-9
    assert h["other"] == 2


def test_streak_stops_at_a_missed_day_but_today_may_still_be_open():
    today = dt.date(2026, 12, 13)
    y = (today - dt.timedelta(days=1)).isoformat()
    h = dashboard.habits({"snapshots": {}, "log": {y: {"minutes": 30, "done": [], "skipped": []}}}, today)
    assert h["streak"] == 1
    h2 = dashboard.habits({"snapshots": {}, "log": {(today - dt.timedelta(days=3)).isoformat(): {"minutes": 30}}}, today)
    assert h2["streak"] == 0


def test_other_topics_count_as_studied_in_the_plan():
    log = {"2026-12-12": {"minutes": 30, "done": [], "skipped": ["Math|c1"], "other": ["Math|c1", "Math|c2"]}}
    prog = planner.progress_from_log(log)
    assert "Math|c1" in prog["studied"] and "Math|c2" in prog["studied"] and "Math|c1" not in prog["skipped"]


def test_dashboard_numbers_on_the_sample_course():
    course = build_sample()
    name = course["name"]
    est = {name: mastery.estimate(course)}
    o = dashboard.grade_outlook(course, est[name])
    assert o["verdict"] in {"On track", "Within reach", "Behind", "Not enough data"}
    assert 0 < o["remaining"] <= 100
    hi = dashboard.grade_outlook(course, est[name], 1.0)
    lo = dashboard.grade_outlook(course, est[name], 0.5)
    assert hi["needed"] >= lo["needed"]
    ff = dashboard.fix_first({name: course}, est)
    assert all(r["course"] == name for r in ff)
    assert [r["unlocks"] for r in ff] == sorted((r["unlocks"] for r in ff), reverse=True)
    cards = dashboard.exam_cards({name: course}, est, {name: dt.date.today() + dt.timedelta(days=5)})
    assert cards[0]["days"] == 5 and cards[0]["verdict"] in {"On track", "Needs work", "Behind", "Not enough data"}
    assert dashboard.exam_cards({name: course}, est, {name: None}) == []
    assert len(dashboard.topic_map(course, est[name])) == len(course["concepts"])


def test_marks_stuck_as_no_topic_are_linked_once_slides_exist():
    course = build_sample()
    for it in course["items"]:
        it["no_topic"], it["concepts"] = True, []
    assert pipeline.relink_if_stuck(course) > 0
    assert not any(i.get("no_topic") for i in course["items"])
    assert any(i["concepts"] for i in course["items"])
    # one deliberate 'no topic' mark among linked ones is left alone
    course["items"][0]["no_topic"], course["items"][0]["concepts"] = True, []
    assert pipeline.relink_if_stuck(course) == 0 and course["items"][0]["no_topic"]
