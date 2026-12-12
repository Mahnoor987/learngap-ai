import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from learngap import concepts as cn  # noqa: E402
from learngap import pipeline, textclean  # noqa: E402
from learngap.llm import OfflineLLM  # noqa: E402
from learngap.store import Store  # noqa: E402


def test_cleaner_removes_cid_markers_and_math_letters():
    assert "cid" not in textclean.clean_text("Loss (cid:123) = 𝑎𝑡 + x (cid:7)")
    assert "at" in textclean.clean_text("𝑎𝑡")


def test_running_header_lines_are_removed():
    words = "alpha bravo charlie delta echo foxtrot golf hotel india juliet".split()
    chunks = [{"doc": "d.pdf", "kind": "slides", "text": f"Probabilistic Estimation October 2025\nPage {i}\nUnique content about {words[i]} here"}
              for i in range(10)]
    textclean.strip_running_lines(chunks)
    assert all("October" not in c["text"] and "Unique content" in c["text"] for c in chunks)


def test_scrambled_text_is_flagged_but_normal_text_is_not():
    normal = [{"text": "Gradient descent updates the weights using the learning rate and the loss gradient"} for _ in range(120)]
    bad = {"text": "Karsizeh Setvusdkyy: eAtl eaxl.N 2e0t12 Saismeo Sntyuadny VnGd GZNisesetrman"}
    chunks = normal + [bad]
    textclean.mark_garbled(chunks)
    assert bad["junk"] and not any(c["junk"] for c in normal)


def test_scrambled_titles_and_number_topics_are_rejected():
    assert not cn._good_title("C[Karsizeh Setvusdkyy: eAtl eaxl.N 2e0t12]")
    assert cn._good_title("Gini impurity")
    assert not cn._usable_term("25") and not cn._usable_term("https com") and cn._usable_term("gradient descent")
    assert cn._name_from_keywords(["10", "30", "cid"]) == "Miscellaneous"


class FakeNamer:
    online = True
    can_embed = False

    def __init__(self, drop_ids=(), reply_all=True):
        self.drop_ids = set(drop_ids)

    def generate(self, prompt, system=None, images=None, json_mode=False):
        import re
        ids = re.findall(r"'id': '(c\d+)'", prompt)
        return json.dumps({i: {"name": f"Topic {i}", "topic": i not in self.drop_ids} for i in ids})


def _course():
    tmp = Path(tempfile.mkdtemp())
    return pipeline.load_sample(Store(tmp), tmp / "files")


def test_llm_names_replace_keyword_names_and_admin_topics_are_dropped():
    c = _course()
    n = len(c["concepts"])
    pipeline.rebuild_structure(c, FakeNamer(drop_ids=["c1"]))
    assert len(c["concepts"]) == n - 1
    assert all(k["name"].startswith("Topic ") for k in c["concepts"])
    assert [k["id"] for k in c["concepts"]] == [f"c{i}" for i in range(1, n)]  # ids tidy again
    assert all(e["src"] in {k["id"] for k in c["concepts"]} and e["dst"] in {k["id"] for k in c["concepts"]} for e in c["edges"])


def test_model_that_drops_most_topics_is_ignored():
    c = _course()
    n = len(c["concepts"])
    pipeline.rebuild_structure(c, FakeNamer(drop_ids=[f"c{i}" for i in range(1, n)]))
    assert len(c["concepts"]) >= n - 1 or len(c["concepts"]) > 0.6 * n


def test_offline_names_have_no_digits_only_names():
    c = _course()
    pipeline.rebuild_structure(c, OfflineLLM())
    assert all(not k["name"].strip().isdigit() for k in c["concepts"])


def test_student_can_rename_and_remove_topics():
    c = _course()
    ids = [k["id"] for k in c["concepts"]]
    pipeline.apply_concept_edits(c, {ids[0]: "My Renamed Topic"}, {ids[1]})
    assert c["concepts"][0]["name"] == "My Renamed Topic" and ids[1] not in [k["id"] for k in c["concepts"]]
    assert all(e["src"] != ids[1] and e["dst"] != ids[1] for e in c["edges"])


def test_rebuild_reports_when_ai_naming_failed():
    from learngap.llm import LLMError

    class Failing(FakeNamer):
        last_error = "403 PERMISSION_DENIED"

        def generate(self, *a, **k):
            raise LLMError("403")

    c = _course()
    res = pipeline.rebuild_structure(c, Failing())
    assert res["named"] == 0 and res["ai_error"] == "403 PERMISSION_DENIED"
    ok = pipeline.rebuild_structure(_course(), FakeNamer())
    assert ok["named"] > 0 and ok["ai_error"] is None


def test_health_check_reports_the_real_reason():
    from learngap.llm import LLMError, health

    class Bad:
        online = True
        can_embed = True

        def generate(self, *a, **k):
            raise LLMError("{'error': {'code': 403, 'message': 'free tier not available'}}")

        def embed(self, *a, **k):
            raise LLMError("quota")
    ok, msg = health(Bad())
    assert not ok and "free tier not available" in msg and "embedding model" in msg
    assert health(OfflineLLM())[0] is False


def test_wrong_model_name_is_replaced_by_one_the_key_can_use():
    from types import SimpleNamespace

    from learngap.llm import GeminiLLM

    class FakeModels:
        def list(self):
            return [SimpleNamespace(name="models/gemini-2.5-flash", supported_actions=["generateContent"]),
                    SimpleNamespace(name="models/gemini-3-flash-preview", supported_actions=["generateContent"]),
                    SimpleNamespace(name="models/gemini-3-flash", supported_actions=["generateContent"]),
                    SimpleNamespace(name="models/gemini-3-flash-lite", supported_actions=["generateContent"]),
                    SimpleNamespace(name="models/gemini-embedding-001", supported_actions=["embedContent"]),
                    SimpleNamespace(name="models/gemini-3-pro", supported_actions=["generateContent"])]

        def generate_content(self, model, contents, config):
            if model == "gemini-flash-latest":
                raise RuntimeError("404 NOT_FOUND. models/gemini-flash-latest is not found")
            return SimpleNamespace(text="OK")

    llm = GeminiLLM.__new__(GeminiLLM)
    llm.model, llm.name, llm.last_error = "gemini-flash-latest", "gemini:gemini-flash-latest", None
    llm._client = SimpleNamespace(models=FakeModels())
    llm._cache, llm._cache_path = {}, Path(tempfile.mkdtemp()) / "c.json"
    assert llm.generate("hello") == "OK"
    assert llm.model == "gemini-3-flash" and llm.name == "gemini:gemini-3-flash"  # stable, newest, not lite or preview


def test_topic_sources_name_the_file_and_slide_numbers():
    from learngap import sources
    c = _course()
    cid = c["concepts"][0]["id"]
    locs = sources.locations(c, cid)
    assert locs and locs[0][0].endswith(".pptx") and any(ch.isdigit() for ch in locs[0][1])
    assert sources._ranges([4, 5, 6, 9, 10, 12]) == "4–6, 9–10, 12"
    assert "slide" in sources.where_text(c, cid)


def test_original_files_can_be_found_and_zipped():
    import zipfile
    from io import BytesIO

    from learngap import files
    tmp = Path(tempfile.mkdtemp())
    c = {"name": "My Course", "docs": [{"name": "a [1].pdf"}, {"name": "b.txt", "path": str(tmp / "elsewhere.txt")}, {"name": "gone.pdf"}]}
    (tmp / "my-course").mkdir()
    (tmp / "my-course" / "a [1].pdf").write_bytes(b"A")   # brackets in the name must not break the search
    (tmp / "elsewhere.txt").write_bytes(b"B")
    assert files.find_file(c, c["docs"][0], tmp).name == "a [1].pdf"
    assert files.find_file(c, c["docs"][1], tmp).name == "elsewhere.txt"
    assert files.find_file(c, c["docs"][2], tmp) is None
    data, n, missing = files.zip_course_files(c, tmp)
    assert n == 2 and missing == ["gone.pdf"] and sorted(zipfile.ZipFile(BytesIO(data)).namelist()) == ["a [1].pdf", "elsewhere.txt"]


def test_files_with_no_text_can_be_read_again():
    tmp = Path(tempfile.mkdtemp())
    c = _course()
    note = tmp / "late_notes.txt"
    note.write_text("Support vector machines maximise the margin between classes using support vectors and kernels. " * 3)
    c["docs"].append({"name": "late_notes.txt", "kind": "slides", "n_chunks": 0})
    n_before = len(c["chunks"])
    res = pipeline.reread_empty(c, lambda d: note if d["name"] == "late_notes.txt" else None, OfflineLLM())
    assert res["fixed"] == ["late_notes.txt"] and len(c["chunks"]) > n_before and c["docs"][-1]["n_chunks"] > 0
    assert pipeline.reread_empty(c, lambda d: None, OfflineLLM()) == {"fixed": [], "still_empty": [], "missing": []}


def test_marks_import_adds_matching_rows_once():
    from learngap import marks_import
    c = _course()
    c["name"] = "Machine Learning- MSDS 2026 (MSDS)"
    csv_bytes = ("Course,Quiz,Question,Topic tested,Marks,Out of,Note\n"
                 "Machine Learning,Quiz 22,Q1,support vector machines margin,5,5,\n"
                 "Machine Learning,Quiz 22,Q2,support vector machines kernels,1,5,\n"
                 "Machine Learning,Quiz 1,Whole quiz,gradient descent,20,20?,\n"
                 "Tools and Techniques,Quiz 1,Q1,SQL HAVING,4,4,\n"
                 "Machine Learning,Quiz 3,Q9,bad row,9,5,\n").encode("utf-8-sig")
    rows = marks_import.read_rows(csv_bytes)
    n_before = len(c["items"])
    r1 = marks_import.import_marks(c, rows)
    assert r1 == {"added": 3, "updated": 0, "other_course": 1, "skipped": 1, "replaced": 0}
    assert len(c["items"]) == n_before + 3
    r2 = marks_import.import_marks(c, rows)          # the same file again changes nothing
    assert r2["added"] == 0 and r2["updated"] == 3 and len(c["items"]) == n_before + 3
    q2 = next(i for i in c["items"] if i["title"] == "Quiz 22 Q2")
    assert q2["earned"] == 1 and q2["max"] == 5
    import pytest
    with pytest.raises(ValueError):
        marks_import.read_rows(b"a,b\n1,2\n")


def test_grading_weights_are_read_from_the_outline():
    from learngap import outline
    text = ("Grading Breakup and Policy\nAssessement Description Weight(%) CLO\n"
            "Quizzes There will be 6 Quiz. One will be dropped 25% CLO 1,2,3\n"
            "Assignment There will be five Assignments 5% CLO 1,2,3\nLabs 0%\n"
            "Projects The project is in a group of 2 people 15% CLO-3\n"
            "Mid-term Exam 25% CLO-1,2\nFinal Exam 30% CLO-1,2\nAdd anything else\nExamination Detail")
    c = {"chunks": [{"text": "intro slide"}, {"text": text}]}
    got = {x["name"]: x for x in outline.parse_grading(c)}
    assert sum(x["weight"] for x in got.values()) == 100
    assert got["Quizzes"]["n_total"] == 6 and got["Assignments"]["n_total"] == 5
    assert got["Final exam"]["is_final"] and "Labs" not in got
    assert outline.parse_grading({"chunks": [{"text": "no table here"}]}) == []


def test_marks_breakdown_groups_questions_by_assessment():
    from learngap import breakdown
    c = {"items": [
        {"title": "Quiz 3 Part A Q1-Q5", "group": "Quiz 3 Part A", "question": "Q1-Q5", "component": "Quizzes", "earned": 3, "max": 5},
        {"title": "Quiz 3 Part B Q1", "group": "Quiz 3 Part B", "question": "Q1", "component": "Quizzes", "earned": 2.5, "max": 2.5},
        {"title": "Quiz 10 Q1", "component": "Quizzes", "earned": 4, "max": 4},      # old item without a stored group
        {"title": "Quiz 10 Q2", "component": "Quizzes", "earned": None, "max": 6},  # not graded yet
        {"title": "Homework 1", "component": "Assignments", "earned": 8, "max": 10},
    ]}
    a = {x["name"]: x for x in breakdown.assessments(c)}
    assert a["Quiz 3"]["earned"] == 5.5 and a["Quiz 3"]["max"] == 7.5 and a["Quiz 3"]["n_questions"] == 2
    assert a["Quiz 10"]["earned"] == 4 and a["Quiz 10"]["max"] == 4 and a["Quiz 10"]["n_questions"] == 2   # the ungraded one is not counted
    assert a["Homework 1"]["percent"] == 0.8
    assert [x["name"] for x in breakdown.assessments(c)][:2] == ["Homework 1", "Quiz 3"]   # components sorted, natural order


def test_marks_can_be_edited_added_and_survive_a_sync():
    from learngap import breakdown, pipeline
    c = {"items": [{"id": "i1", "source_id": "cr:1", "title": "Midterm", "component": "Midterm", "earned": None, "max": 50, "concepts": []}],
         "components": [], "concepts": [], "answers": [], "chunks": [], "docs": []}
    assert breakdown.update_marks(c, [{"id": "i1", "earned": 41, "max": 50}]) == 1
    assert not pipeline.add_graded_item(c, "cr:1", "Midterm", 10, 50, "x", "Midterm")     # a later sync must not undo the correction
    assert c["items"][0]["earned"] == 41
    try:
        breakdown.update_marks(c, [{"id": "i1", "earned": 60, "max": 50}]); assert False
    except ValueError:
        pass
    breakdown.add_manual(c, "Midterm", "Midterm 2", 30, 45, "regression")
    a = {x["name"]: x for x in breakdown.assessments(c)}
    assert a["Midterm 2"]["earned"] == 30 and a["Midterm"]["earned"] == 41
    assert breakdown.remove_assessment(c, "Midterm", "Midterm 2") == 1


def test_question_level_marks_replace_the_classroom_total():
    from learngap import breakdown, marks_import
    c = {"name": "CS587 Stats", "items": [{"id": "i1", "source_id": "cr:9", "title": "Quiz 3 and solution", "component": "Quizzes", "earned": 32.5, "max": 40, "concepts": []}],
         "components": [{"name": "Quizzes", "weight": 25, "n_total": 6, "is_final": False}], "concepts": [], "answers": [], "chunks": [], "docs": []}
    rows = [{"course": "CS587", "quiz": "Quiz 3 Part A", "question": "Q1", "topic tested": "x", "marks": "13", "out of": "20"},
            {"course": "CS587", "quiz": "Quiz 3 Part B", "question": "Q1", "topic tested": "y", "marks": "19.5", "out of": "20"}]
    r = marks_import.import_marks(c, rows)
    assert r["replaced"] == 1
    a = breakdown.assessments(c)
    assert len(a) == 1 and a[0]["earned"] == 32.5 and a[0]["max"] == 40


def test_scanned_paper_is_read_reviewed_and_saved(tmp_path):
    import json
    from learngap import breakdown, scan_marks

    class FakeVision:
        online = True
        def generate(self, prompt, system=None, images=None, json_mode=False):
            return json.dumps({"course": "Machine Learning- MSDS 2026", "assessment": "Quiz 2", "kind": "quiz",
                               "questions": [{"label": "Q1", "earned": 5, "max": 5, "topic": "gradient descent"},
                                             {"label": "Q2", "earned": 1, "max": 5, "topic": "regularisation"}],
                               "total_earned": 6, "total_max": 10, "unsure": []})
    img = tmp_path / "scan.png"
    from PIL import Image
    Image.new("RGB", (40, 40), "white").save(img)
    d = scan_marks.read_paper(img, FakeVision(), ["CS587 Stats", "Machine Learning- MSDS 2026"])
    assert d["course"] == "Machine Learning- MSDS 2026" and d["assessment"] == "Quiz 2" and len(d["questions"]) == 2 and not d["unsure"]
    # not sure which course: the student must choose
    class Vague(FakeVision):
        def generate(self, *a, **k):
            return json.dumps({"course": None, "assessment": "Quiz 1", "questions": [{"label": "Q1", "earned": 2, "max": 4}]})
    assert "which course" in " ".join(scan_marks.read_paper(img, Vague(), ["A", "B"])["unsure"])
    # offline: an empty draft to fill in by hand
    off = scan_marks.read_paper(img, None, ["A"])
    assert not off["read_by_ai"] and off["unsure"]
    # the review step rejects impossible marks, and saving twice does not duplicate
    assert scan_marks.problems([{"label": "Q1", "earned": 9, "max": 5}])
    c = {"name": "Machine Learning- MSDS 2026", "items": [], "components": [{"name": "Quizzes", "weight": 15, "n_total": 8, "is_final": False}],
         "concepts": [], "answers": [], "chunks": [], "docs": []}
    scan_marks.save_paper(c, "Quiz 2", "Quizzes", d["questions"])
    scan_marks.save_paper(c, "Quiz 2", "Quizzes", d["questions"])
    a = breakdown.assessments(c)
    assert len(a) == 1 and a[0]["earned"] == 6 and a[0]["max"] == 10 and a[0]["component"] == "Quizzes"


def test_no_topic_items_stay_unlinked(tmp_path, monkeypatch):
    monkeypatch.setenv("LEARNGAP_DATA", str(tmp_path))
    from learngap import pipeline as pl
    course = {"name": "X", "concepts": [], "chunks": [], "docs": [], "items": [
        {"id": "i1", "source_id": "k", "component": "Quizzes", "title": "Q1", "earned": 1, "max": 2, "text": "SQL: UPDATE",
         "concepts": [["c1", 1.0]], "no_topic": True}], "answers": []}
    pl.relink_items(course)
    assert course["items"][0]["concepts"] == []
    pl.add_graded_item(course, "k", "Q1", 2, 2, "SQL: UPDATE", "Quizzes")
    assert course["items"][0]["concepts"] == [] and course["items"][0]["no_topic"]


def test_reading_new_files_lets_unlinked_marks_relink(tmp_path, monkeypatch):
    monkeypatch.setenv("LEARNGAP_DATA", str(tmp_path))
    from learngap import pipeline as pl
    course = {"name": "X", "concepts": [], "chunks": [], "docs": [], "edges": [], "answers": [], "items": [
        {"id": "i1", "component": "Quizzes", "title": "Q1", "earned": 1, "max": 2, "text": "SQL: UPDATE", "concepts": [], "no_topic": True}]}
    pl.reread_empty(course, lambda d: None, None)           # nothing readable: flag stays
    assert course["items"][0]["no_topic"]


class _FakeLLM:
    online = True
    last_error = None

    def __init__(self, reply):
        self.reply = reply

    def generate(self, prompt, system=None, images=None, json_mode=False):
        return self.reply


def _qcourse():
    return {"name": "X", "concepts": [{"id": "c1", "name": "Bayes rule", "keywords": ["bayes", "prior", "posterior"], "chunk_ids": ["k1"]}],
            "chunks": [{"id": "k1", "doc": "d.pdf", "locator": "page 1", "kind": "slides", "order": 0,
                        "text": "Bayes rule updates a prior belief into a posterior belief after seeing evidence from data."}],
            "docs": [], "items": [], "answers": [], "edges": []}


def test_quiz_filters_questions_that_need_the_slides():
    import json
    from learngap import quiz
    good = {"question": "Why does a strong prior change the posterior less when you collect lots of data?",
            "options": ["Data outweighs it", "Priors never matter", "Posterior ignores data", "Data is discarded"], "answer": 0, "explanation": "x"}
    bad = {"question": "According to the slide, what does Bayes rule update?",
           "options": ["a", "b", "c", "d"], "answer": 1, "explanation": "x"}
    dup = {"question": "Which option says what a posterior is?", "options": ["same", "same", "c", "d"], "answer": 0}
    qs = quiz.generate_questions(_qcourse(), "c1", 3, _FakeLLM(json.dumps([bad, good, dup])), seed=1)
    assert len(qs) == 1 and qs[0]["question"] == good["question"]
    assert qs[0]["options"][qs[0]["answer"]] == "Data outweighs it" and not qs[0].get("offline")


def test_quiz_falls_back_and_says_so():
    from learngap import quiz
    qs = quiz.generate_questions(_qcourse(), "c1", 3, _FakeLLM("not json"), seed=1)
    assert all(q.get("offline") for q in qs)


def test_html_files_are_read(tmp_path):
    from learngap import ingest
    f = tmp_path / "Lab Notes.html"
    f.write_text("<html><head><style>p{}</style><script>var x=1</script></head><body><h1>ETL basics</h1>"
                 "<p>Extract, transform and load moves data between systems reliably.</p>"
                 "<h2>Airflow</h2><p>Airflow schedules workflows as directed acyclic graphs of tasks.</p></body></html>")
    doc = ingest.read_file(f)
    text = " ".join(t for _, t in doc["units"])
    assert "Extract, transform" in text and "Airflow schedules" in text and "var x" not in text


def test_heavy_pdf_and_photo_are_compressed(tmp_path):
    import os
    from PIL import Image
    from learngap import compress
    img = Image.frombytes("RGB", (2400, 3000), os.urandom(2400 * 3000 * 3))
    pdf = tmp_path / "scan.pdf"
    img.save(pdf, "PDF", resolution=150)
    before = pdf.stat().st_size
    assert before > compress.PDF_MIN_BYTES
    saved = compress.compress_file(pdf)
    assert saved > 0 and pdf.stat().st_size < before * 0.8
    from pypdf import PdfReader
    assert len(PdfReader(str(pdf)).pages) == 1
    small = tmp_path / "small.pdf"
    Image.new("RGB", (100, 100)).save(small, "PDF")
    assert compress.compress_file(small) == 0
    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"x" * 3_000_000)
    assert compress.compress_file(bad) == 0 and bad.stat().st_size == 3_000_000


def test_remove_doc_keeps_marks_and_drops_pieces():
    from learngap import pipeline
    c = _qcourse()
    c["docs"].append({"name": "Gone.pdf", "kind": "slides", "n_chunks": 0})
    c.setdefault("items", [])
    n_items, n_chunks = len(c["items"]), len(c["chunks"])
    res = pipeline.remove_doc(c, "Gone.pdf")
    assert res["removed_pieces"] == 0 and all(d["name"] != "Gone.pdf" for d in c["docs"])
    assert len(c["items"]) == n_items and len(c["chunks"]) == n_chunks


def test_ignored_files_are_not_read_again():
    from learngap import pipeline
    c = _qcourse()
    c["docs"].append({"name": "Skip.pdf", "kind": "slides", "n_chunks": 0, "ignored": True})
    seen = []
    res = pipeline.reread_empty(c, lambda d: seen.append(d["name"]))
    assert "Skip.pdf" not in seen and "Skip.pdf" not in res["missing"]


class _WLLM:
    online = True
    last_error = None

    def __init__(self, replies):
        self.replies = list(replies)
        self.prompts = []

    def generate(self, prompt, system=None, images=None, json_mode=False):
        self.prompts.append(prompt)
        return self.replies.pop(0)


def test_written_questions_use_past_exam_style_and_are_marked():
    import json
    from learngap import quiz
    c = _qcourse()
    cid = c["concepts"][0]["id"]
    c["items"] = [{"id": "i1", "title": "Q1", "earned": 3, "max": 5, "ts": 1.0, "concepts": [[cid, 1.0]],
                   "text": "Explain how backpropagation updates the weights of a two layer network."}]
    good = [{"question": "Compute the forward pass and then the gradient of the loss for this one-neuron network.", "marks": 4,
             "rubric": [{"point": "Computes the output correctly", "skill": "forward pass"},
                        {"point": "Applies the chain rule to get the gradient", "skill": "gradient of the loss"}],
             "model_answer": "Multiply input by weight, add bias, apply the activation; then use the chain rule backwards.",
             "source": "[s · slide 1]"},
            {"question": "According to the slide, what is a neuron?", "marks": 2,
             "rubric": [{"point": "a", "skill": ""}, {"point": "b", "skill": ""}],
             "model_answer": "A unit that sums inputs and applies a function.", "source": "x"}]
    llm = _WLLM([json.dumps(good)])
    qs = quiz.generate_written(c, cid, 2, llm, focus=["Applies the chain rule"])
    assert len(qs) == 1 and "backpropagation updates" in llm.prompts[0] and "Applies the chain rule" in llm.prompts[0]
    llm2 = _WLLM([json.dumps({"score": 0.5, "got": [1], "missed": [2], "feedback": "Mention the chain rule."})])
    g = quiz.grade_written(llm2, qs[0], "out = w*x+b")
    assert g["graded"] and g["score"] == 0.5 and g["got"][0]["skill"] == "forward pass"
    dx = quiz.diagnose_skills([g])
    assert dx["solid"] == ["forward pass"] and dx["stuck"] == ["gradient of the loss"]
    assert quiz.grade_written(None, qs[0], "some answer")["graded"] is False
    assert quiz.grade_written(None, qs[0], "")["score"] == 0.0
    assert quiz.generate_written(c, cid, 2, None) == []
    assert quiz.transcribe_answer(_WLLM(["x = 3"]), [(b"img", "image/jpeg")]) == "x = 3"
    assert quiz.transcribe_answer(None, [(b"img", "image/jpeg")]) == ""


def test_jupyter_notebooks_are_read_locally(tmp_path):
    import json
    from learngap import ingest
    nb = {"cells": [
        {"cell_type": "markdown", "source": ["# Python basics\n", "Variables store values."]},
        {"cell_type": "code", "source": ["x = 5\n", "print(x)"], "outputs": [{"text": "SHOULD NOT APPEAR"}]},
        {"cell_type": "markdown", "source": "## Loops\nA for loop repeats a block of code for each item."},
        {"cell_type": "code", "source": "for i in range(3):\n    print(i)"}]}
    f = tmp_path / "Python Basics.ipynb"
    f.write_text(json.dumps(nb))
    doc = ingest.read_file(f)
    assert [u[0] for u in doc["units"]] == ["Python basics", "Loops"]
    text = " ".join(t for _, t in doc["units"])
    assert "print(x)" in text and "for i in range(3)" in text and "SHOULD NOT" not in text


def test_common_file_types_are_read_without_ai(tmp_path):
    import json, zipfile, openpyxl
    from learngap import ingest
    (tmp_path / "a.csv").write_text("name,score\nAli,5\nSara,7\n")
    wb = openpyxl.Workbook(); wb.active.append(["topic", "marks"]); wb.active.append(["SQL", 9]); wb.save(tmp_path / "b.xlsx")
    (tmp_path / "c.json").write_text(json.dumps({"lesson": "joins combine tables"}))
    (tmp_path / "d.py").write_text("def add(a, b):\n    return a + b\n")
    (tmp_path / "e.rtf").write_text(r"{\rtf1\ansi Hello {\b bold} world\par Second line about indexes}")
    with zipfile.ZipFile(tmp_path / "f.odt", "w") as z:
        z.writestr("content.xml", "<office><text:p>Normalisation removes redundancy in tables.</text:p></office>")
    with zipfile.ZipFile(tmp_path / "g.epub", "w") as z:
        z.writestr("ch1.xhtml", "<html><body><h1>Intro</h1><p>Graphs store nodes and relationships.</p></body></html>")
    (tmp_path / "h.weird").write_text("plain text in an odd extension, about recursion and base cases")
    want = {"a.csv": "score", "b.xlsx": "SQL", "c.json": "joins", "d.py": "return a + b", "e.rtf": "Second line",
            "f.odt": "Normalisation", "g.epub": "relationships", "h.weird": "recursion"}
    for name, word in want.items():
        doc = ingest.read_file(tmp_path / name, llm=None)
        assert word in " ".join(t for _, t in doc["units"]), name
    (tmp_path / "bin.xyz").write_bytes(b"\x00\x01\x02binary")
    import pytest
    with pytest.raises(ValueError):
        ingest.read_file(tmp_path / "bin.xyz")
