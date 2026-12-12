import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest  # noqa: E402

from learngap import classroom, pipeline, sample  # noqa: E402
from learngap.store import Store, new_course  # noqa: E402


class Req:
    def __init__(self, data):
        self.data = data

    def execute(self):
        return self.data


class Pager:
    """Mimics a Google list endpoint that returns two pages."""
    def __init__(self, key, items):
        self.key, self.items = key, items

    def list(self, pageToken=None, **kw):
        half = max(1, len(self.items) // 2)
        if pageToken is None:
            return Req({self.key: self.items[:half], "nextPageToken": "p2"} if len(self.items) > 1 else {self.key: self.items})
        return Req({self.key: self.items[half:]})


class FakeClassroom:
    def __init__(self, data):
        self.d = data

    def courses(self):
        return self

    def list(self, pageToken=None, **kw):
        return Req({"courses": self.d["courses"]})

    def courseWorkMaterials(self):
        return Pager("courseWorkMaterial", self.d["materials"])

    def announcements(self):
        return Pager("announcements", [])

    def courseWork(self):
        outer = self

        class CW(Pager):
            def studentSubmissions(self_):
                return Pager("studentSubmissions", outer.d["subs"])
        return CW("courseWork", self.d["work"])


DATA = {
    "courses": [{"id": "c1", "name": "Machine Learning", "section": "A"}, {"id": "c2", "name": "Statistics"}],
    "materials": [
        {"id": "m1", "title": "Lecture 1", "updateTime": "2026-09-01T10:00:00Z",
         "materials": [{"driveFile": {"driveFile": {"id": "f1", "title": "Lecture 1.pdf"}}},
                       {"link": {"title": "Reading", "url": "http://x"}}]},
        {"id": "m2", "title": "Lecture 2", "updateTime": "2026-09-08T10:00:00Z",
         "materials": [{"driveFile": {"driveFile": {"id": "f2", "title": "Lecture 2"}}}]},
    ],
    "work": [
        {"id": "w1", "title": "Quiz 1", "maxPoints": 10, "workType": "ASSIGNMENT", "description": "Gradient descent",
         "updateTime": "2026-09-10T00:00:00Z", "materials": [{"driveFile": {"driveFile": {"id": "f3", "title": "Quiz 1 sheet.pdf"}}}]},
        {"id": "w2", "title": "Assignment 1", "maxPoints": 20, "workType": "ASSIGNMENT", "updateTime": "2026-09-12T00:00:00Z"},
        {"id": "w3", "title": "Ungraded task", "workType": "ASSIGNMENT", "updateTime": "2026-09-12T00:00:00Z"},
    ],
    "subs": [
        {"courseWorkId": "w1", "assignedGrade": 7, "updateTime": "2026-09-15T00:00:00Z"},
        {"courseWorkId": "w2", "state": "TURNED_IN", "updateTime": "2026-09-16T00:00:00Z"},  # no grade yet
        {"courseWorkId": "w3", "assignedGrade": 5},
    ],
}


def test_list_courses():
    cs = classroom.list_courses(FakeClassroom(DATA))
    assert [c["id"] for c in cs] == ["c1", "c2"]


def test_sync_collects_files_grades_and_skips(monkeypatch, tmp_path):
    calls = []

    def fake_dl(drive, fid, title, dest):
        calls.append(fid)
        if fid == "f2":
            return None, "no permission to download (owner disabled it?)"
        dest.mkdir(parents=True, exist_ok=True)
        p = dest / f"{title}"
        p.write_text("x")
        return p, None

    monkeypatch.setattr(classroom, "download_drive_file", fake_dl)
    res = classroom.sync_course(FakeClassroom(DATA), None, "c1", tmp_path)
    assert [p.name for p in res["materials"]] == ["Lecture 1.pdf"]
    assert [p.name for p in res["assignments"]] == ["Quiz 1 sheet.pdf"]
    reasons = {s["title"]: s["reason"] for s in res["skipped"]}
    assert reasons["Reading"] == "web link" and "no permission" in reasons["Lecture 2"]
    # only graded work with a max score is imported
    assert [(g["title"], g["earned"], g["max"]) for g in res["grades"]] == [("Quiz 1", 7.0, 10.0)]
    # a second sync downloads only what has not been downloaded yet
    calls.clear()
    classroom.sync_course(FakeClassroom(DATA), None, "c1", tmp_path, seen=res["seen"])
    assert calls == ["f2"]  # the one that failed is retried


def test_download_exports_google_slides_as_pdf(monkeypatch, tmp_path):
    import googleapiclient.http as gh

    class FakeDL:
        def __init__(self, buf, req):
            buf.write(b"%PDF-fake")

        def next_chunk(self):
            return None, True

    monkeypatch.setattr(gh, "MediaIoBaseDownload", FakeDL)

    class Files:
        def get(self, **kw):
            return Req({"id": "g", "name": "Week 3: Trees/Forests", "mimeType": "application/vnd.google-apps.presentation"})

        def export_media(self, fileId, mimeType):
            assert mimeType == "application/pdf"
            return object()

    class Drive:
        def files(self):
            return Files()

    path, why = classroom.download_drive_file(Drive(), "g", "t", tmp_path)
    assert why is None and path.suffix == ".pdf" and "/" not in path.name and path.read_bytes().startswith(b"%PDF")


def test_unsupported_and_forms_are_skipped(tmp_path):
    class Files:
        def __init__(self, mime, name):
            self.m = (mime, name)

        def get(self, **kw):
            return Req({"id": "g", "name": self.m[1], "mimeType": self.m[0]})

    class Drive:
        def __init__(self, mime, name):
            self.f = Files(mime, name)

        def files(self):
            return self.f

    assert classroom.download_drive_file(Drive("application/vnd.google-apps.form", "Survey"), "g", "t", tmp_path)[0] is None
    path, why = classroom.download_drive_file(Drive("video/mp4", "clip.mp4"), "g", "t", tmp_path)
    assert path is None and "unsupported" in why


def test_apply_sync_keeps_courses_separate_and_is_repeatable(tmp_path):
    store = Store(tmp_path)
    files = sample.write_sample_files(tmp_path / "f")
    a, b = new_course("Course A"), new_course("Course B")
    pipeline.set_components(a, sample.COMPONENTS)
    res = {"materials": [files["slides"]], "assignments": [], "skipped": [], "seen": {"f1": "t"},
           "grades": [{"id": "gc:w1", "title": "Quiz 1", "earned": 7.0, "max": 10.0, "text": "Quiz 1 gradient descent", "ts": 1.0, "type": "ASSIGNMENT"}]}
    out = pipeline.apply_classroom_sync(a, {"course_id": "c1", "name": "Course A"}, res, None)
    assert out["new_grades"] == 1 and a["items"][0]["component"] == "Quizzes" and a["items"][0]["concepts"]
    assert b["chunks"] == [] and b["items"] == []  # the other course is untouched
    # syncing again updates the item instead of duplicating it
    res["grades"][0]["earned"] = 9.0
    pipeline.apply_classroom_sync(a, {"course_id": "c1", "name": "Course A"}, {**res, "materials": []}, None)
    assert len(a["items"]) == 1 and a["items"][0]["earned"] == 9.0
    # a different Classroom course can't be written into this one
    with pytest.raises(ValueError):
        pipeline.apply_classroom_sync(a, {"course_id": "c2", "name": "x"}, res, None)
    store.save(a)
    assert store.load("Course A")["classroom"]["course_id"] == "c1"


def test_reassign_components_after_weights_are_set():
    c = new_course("x")
    c["items"] = [{"source_id": "gc:1", "component": "Other", "title": "Quiz 2", "earned": 1, "max": 2}]
    pipeline.set_components(c, sample.COMPONENTS)
    assert pipeline.reassign_components(c) == 1 and c["items"][0]["component"] == "Quizzes"
