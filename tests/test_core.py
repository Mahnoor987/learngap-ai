import datetime as dt
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import networkx as nx  # noqa: E402
import pytest  # noqa: E402

from learngap import assistant, diagnose, ingest, mastery, pipeline, planner, quiz, sample  # noqa: E402
from learngap.store import Store, new_course  # noqa: E402


@pytest.fixture(scope="module")
def sample_course():
    tmp = Path(tempfile.mkdtemp())
    return pipeline.load_sample(Store(tmp), tmp / "files")


def test_ingest_reads_slides_and_questions(sample_course):
    kinds = {d["name"]: d["kind"] for d in sample_course["docs"]}
    assert kinds["Lectures 1-11.pptx"] == "slides"
    assert kinds["Quiz 1.pdf"] == "assessment"
    assert kinds["Course outline.docx"] == "outline"
    assert len(sample_course["items"]) == 15


def test_parse_questions_reads_marks():
    doc = {"units": [("page 1", "1. What is a derivative? [4 marks]\n2. Define the dot product. [3]")]}
    qs = ingest.parse_questions(doc)
    assert [q["label"] for q in qs] == ["Q1", "Q2"]
    assert [q["max_marks"] for q in qs] == [4.0, 3.0]


def test_concepts_and_edges_found(sample_course):
    assert 9 <= len(sample_course["concepts"]) <= 14
    assert len(sample_course["edges"]) >= 8
    ids = {c["id"] for c in sample_course["concepts"]}
    assert all(e["src"] in ids and e["dst"] in ids for e in sample_course["edges"])


def test_every_item_is_linked_to_a_concept(sample_course):
    assert all(it["concepts"] for it in sample_course["items"])
    assert all(abs(sum(w for _, w in it["concepts"]) - 1) < 1e-6 for it in sample_course["items"])


def _toy(items):
    return {"concepts": [{"id": "a", "name": "A", "chunk_ids": []}], "items": items, "answers": []}


def test_mastery_moves_with_evidence_and_interval_shrinks():
    low = mastery.estimate(_toy([{"earned": 1, "max": 10, "concepts": [["a", 1.0]]}]))["a"]
    high = mastery.estimate(_toy([{"earned": 9, "max": 10, "concepts": [["a", 1.0]]}]))["a"]
    assert low["mean"] < 0.5 < high["mean"]
    many = mastery.estimate(_toy([{"earned": 9, "max": 10, "concepts": [["a", 1.0]]}] * 6))["a"]
    assert (many["hi"] - many["lo"]) < (high["hi"] - high["lo"])


def test_not_enough_evidence_without_data():
    assert mastery.estimate(_toy([]))["a"]["level"] == "none"


def test_level_bands_match_student_choice():
    assert mastery.level_key(0.86, 0.8, 0.9, 5) == "strong"
    assert mastery.level_key(0.84, 0.8, 0.9, 5) == "prof"
    assert mastery.level_key(0.49, 0.4, 0.6, 5) == "weak"


def test_root_cause_prefers_prerequisite_over_symptoms():
    g = nx.DiGraph([("deriv", "gd"), ("gd", "backprop")])
    est = {"deriv": {"mean": 0.5, "level": "dev"}, "gd": {"mean": 0.4, "level": "weak"},
           "backprop": {"mean": 0.35, "level": "weak"}}
    rc = diagnose.root_causes(g, est)
    assert rc[0]["concept"] == "deriv"
    assert {a for a, _ in rc[0]["affected"]} == {"gd", "backprop"}
    assert diagnose.naive_weakest(est, 1) == ["backprop"]  # the baseline picks a symptom


def test_sample_student_root_cause_is_derivatives(sample_course):
    est = mastery.estimate(sample_course)
    rc = diagnose.root_causes(diagnose.build_graph(sample_course), est)
    names = {c["id"]: c["name"] for c in sample_course["concepts"]}
    assert rc and names[rc[0]["concept"]] == "Derivatives and the chain rule"


def test_cycles_in_user_edges_are_removed():
    c = new_course("x")
    c["concepts"] = [{"id": i, "name": i, "chunk_ids": []} for i in "ab"]
    c["edges"] = [{"src": "a", "dst": "b", "score": 1}, {"src": "b", "dst": "a", "score": 0.5}]
    assert nx.is_directed_acyclic_graph(diagnose.build_graph(c))


def test_standing_and_needed_score(sample_course):
    o = planner.outlook(sample_course)
    s = o["standing"]
    assert 0 < s["percent_so_far"] < 1
    assert abs(s["graded_weight"] + s["remaining_weight"] - 100) < 1e-6
    # needed score on the remaining work reaches the target exactly
    reach = s["earned"] + o["remaining_weight"] * o["needed_on_remaining"]
    assert abs(reach - o["target"] * 100) < 1e-6


def test_plan_respects_daily_budget_and_starts_with_root_cause(sample_course):
    plan = planner.make_plan({sample_course["name"]: sample_course}, days=5, hours_per_day=2.0, start=dt.date(2026, 12, 11))
    assert all(d["minutes"] <= 120 for d in plan["days"])
    first = plan["days"][0]["sessions"][0]
    assert first["name"] == "Derivatives and the chain rule"


def test_allocation_follows_risk():
    a = planner.allocate_hours({"x": 4.0, "y": 1.0}, 10)
    assert a["x"] > a["y"] and abs(sum(a.values()) - 10) < 1e-9


def test_bkt_learns_from_correct_answers():
    t = mastery.BKT().trace([1, 1, 1, 1])
    assert t[-1] > t[0]


def test_quiz_questions_and_grading(sample_course):
    cid = next(c["id"] for c in sample_course["concepts"] if c["name"] == "Gradient descent")
    qs = quiz.generate_questions(sample_course, cid, 3)
    assert qs and all(len(q["options"]) == 4 and 0 <= q["answer"] < 4 for q in qs)
    assert quiz.grade_mcq(qs[0], qs[0]["answer"]) == (1.0, 1.0)
    assert quiz.grade_mcq(qs[0], None) == (0.0, quiz.NOT_SURE_WEIGHT)


def test_assistant_offline_routes_and_cites(sample_course):
    bot = assistant.Assistant({sample_course["name"]: sample_course}, None, [])
    r = bot.ask("Where did we cover regularization?")
    assert r["tools"] == ["search_material"] and r["sources"] and "slide" in r["sources"][0]["label"]
    r = bot.ask("What are my weakest topics?")
    assert "Derivatives" in r["text"]
    r = bot.ask("Quiz me on gradient descent")
    assert r["action"]["type"] == "quiz" and r["action"]["concept"]


def test_store_roundtrip():
    tmp = Path(tempfile.mkdtemp())
    s = Store(tmp)
    c = new_course("Stats 101")
    s.save(c)
    assert s.list_courses() == ["Stats 101"] and s.load("Stats 101")["name"] == "Stats 101"


# ---- the three sample courses -------------------------------------------------------------------------------------
def _all_samples():
    import tempfile
    from pathlib import Path
    tmp = Path(tempfile.mkdtemp())
    store = Store(tmp)
    names = pipeline.load_all_samples(store, tmp / "files")
    return {n: store.load(n) for n in names}


def test_three_sample_courses_in_mixed_file_types():
    courses = _all_samples()
    assert len(courses) == 3
    for n, c in courses.items():
        assert 9 <= len(c["concepts"]) <= 13, n
        assert all(it["concepts"] for it in c["items"]), n
        assert c["settings"]["exam_date"], n
    for n in ("Tools and Techniques (sample)", "Statistical and Mathematical Methods (sample)"):
        exts = {d["name"].rsplit(".", 1)[1] for d in courses[n]["docs"]}
        assert {"pptx", "pdf", "html", "ipynb", "docx"} <= exts, n
        assert len(courses[n]["edges"]) >= 6, n


def test_sample_stories_root_causes():
    courses = _all_samples()
    for name, expected in (("Tools and Techniques (sample)", "SQL queries and joins"),
                           ("Statistical and Mathematical Methods (sample)", "Probability and random variables")):
        c = courses[name]
        est = mastery.estimate(c)
        names = {k["id"]: k["name"] for k in c["concepts"]}
        rc = diagnose.root_causes(diagnose.build_graph(c), est)
        assert expected in {names[r["concept"]] for r in rc[:2]}, name


def test_ask_works_offline_and_quotes_slides():
    from learngap.assistant import Assistant
    courses = _all_samples()
    bot = Assistant(courses, None, [])
    r = bot.ask("what is a left join")
    assert "LEFT JOIN" in r["text"] and "Week 5 page.html" in r["text"]
    assert r["sources"]
    empty = bot.ask("zzzz qqqq")
    assert "could not find" in empty["text"].lower()


def test_remove_samples_keeps_real_courses():
    import tempfile
    from pathlib import Path
    tmp = Path(tempfile.mkdtemp())
    store = Store(tmp)
    pipeline.load_all_samples(store, tmp / "files")
    store.save(pipeline.new_course("My own course"))
    gone = pipeline.remove_samples(store)
    assert len(gone) == 3 and all(pipeline.is_sample(n) for n in gone)
    assert store.list_courses() == ["My own course"]
