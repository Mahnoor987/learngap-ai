"""Glue: turn uploaded files into a processed course, link graded work to concepts."""
from __future__ import annotations

import time
from pathlib import Path

from . import concepts as cn
from . import compress, ingest, textclean
from .store import new_course


def _next_chunk_id(course) -> int:
    return len(course["chunks"]) + 1


def rebuild_structure(course: dict, llm=None, k: int | None = None) -> dict:
    """(Re)discover concepts and prerequisites, then relink graded items and answers."""
    old_answers = course["answers"]
    textclean.prepare(course)
    found, model = cn.discover_concepts(course["chunks"], k=k)
    course["concepts"], course["edges"] = found, []
    naming = {"named": 0, "dropped": 0}
    if found and model is not None:
        by_id = {c["id"]: c for c in course["chunks"]}
        naming = cn.name_concepts_with_llm(llm, found, by_id)
        cn._unique_names(found)
        for i, c in enumerate(found, 1):
            c["id"] = f"c{i}"
        course["edges"] = cn.infer_prerequisites(model, course["chunks"], found)
        relink_items(course)
        # diagnostic answers keep their question text so they can be relinked
        _, cents = cn.build_course_model(course)
        remapped = []
        for a in old_answers:
            if a.get("text"):
                cid = cn.map_text(model, cents, found, a["text"], top=1)[0][0]
                remapped.append({**a, "concept": cid})
        course["answers"] = remapped
    return {"concepts": len(found), "edges": len(course["edges"]), **naming,
            "ai_error": getattr(llm, "last_error", None) if llm is not None and not naming["named"] else None}


def apply_concept_edits(course: dict, names: dict, remove: set) -> dict:
    """Student edits: rename topics and/or remove ones that are not real topics. Keeps ids stable, relinks marks."""
    for c in course["concepts"]:
        n = (names.get(c["id"]) or "").strip()
        if n:
            c["name"] = n
    if remove:
        course["concepts"] = [c for c in course["concepts"] if c["id"] not in remove]
        course["edges"] = [e for e in course["edges"] if e["src"] not in remove and e["dst"] not in remove]
        course["answers"] = [a for a in course["answers"] if a.get("concept") not in remove]
        relink_items(course)
    return {"concepts": len(course["concepts"])}


def relink_items(course: dict):
    model, cents = cn.build_course_model(course)
    if model is None:
        for it in course["items"]:
            it["concepts"] = []
        return
    for it in course["items"]:
        if it.get("no_topic"):
            it["concepts"] = []  # the student (or a check) said no topic in this course covers it: never force a link
            continue
        it["concepts"] = [[cid, w] for cid, w in cn.map_text(model, cents, course["concepts"], it["text"])]


def relink_if_stuck(course: dict) -> int:
    """Repair for marks left unlinked: if there are topics and graded marks but every mark is flagged 'no topic',
    that flag was set before the slides were read, so clear it and link them. Returns how many marks got a topic."""
    items = [i for i in course["items"] if i.get("earned") is not None]
    if not items or not course["concepts"] or not all(i.get("no_topic") for i in items):
        return 0
    for it in course["items"]:
        it.pop("no_topic", None)
    relink_items(course)
    return sum(1 for i in course["items"] if i.get("concepts"))


def add_files(course: dict, paths, llm=None, kind: str | None = None) -> dict:
    """Read files into the course. Assessments are returned (not graded yet) for mark entry."""
    report = {"slides": 0, "assessments": [], "outline": [], "scanned": [], "saved_bytes": 0}
    new_slides = False
    for p in paths:
        if any(d["name"] == Path(p).name for d in course["docs"]):
            continue  # already uploaded
        report["saved_bytes"] += compress.compress_file(p)  # heavy scans are shrunk before they are read
        doc = ingest.read_file(p, llm)
        if kind:
            doc["kind"] = kind
        order = max((c["order"] for c in course["chunks"]), default=-1) + 1
        chunks = ingest.to_chunks(doc, order, _next_chunk_id(course))
        course["chunks"].extend(chunks)
        course["docs"].append({"name": doc["name"], "kind": doc["kind"], "n_chunks": len(chunks), "path": doc.get("path")})
        if doc["scanned_pages"]:
            report["scanned"].append(doc["name"])
        if doc["kind"] == "slides":
            report["slides"] += len(chunks)
            new_slides = True
        elif doc["kind"] == "assessment":
            report["assessments"].append(doc)
        else:
            report["outline"].append(doc)
    if new_slides:
        for it in course["items"]:
            it.pop("no_topic", None)   # new slides were read: marks that had no topic may find one now
        report["structure"] = rebuild_structure(course, llm)
    return report


def remove_doc(course: dict, name: str, llm=None) -> dict:
    """Take one file out of the course. Its pieces go too; topics are rebuilt only if it had readable text.

    Marks and quiz answers are kept. Returns {"removed_pieces": n}.
    """
    n = sum(1 for c in course["chunks"] if c["doc"] == name)
    course["docs"] = [d for d in course["docs"] if d["name"] != name]
    course["chunks"] = [c for c in course["chunks"] if c["doc"] != name]
    course["pending"] = [q for q in course.get("pending", []) if q.get("name") != name]
    if n and course["chunks"]:
        rebuild_structure(course, llm)
    return {"removed_pieces": n}


def reread_empty(course: dict, find, llm=None) -> dict:
    """Read again every file that produced no text (for example scans read while the AI was unavailable).

    `find(doc)` returns the file's path or None. Returns {"fixed": [...], "still_empty": [...], "missing": [...]}.
    """
    out = {"fixed": [], "still_empty": [], "missing": []}
    new_slides = False
    for d in course["docs"]:
        if d.get("n_chunks", 0) > 0 or d.get("ignored"):
            continue
        path = find(d)
        if path is None:
            out["missing"].append(d["name"])
            continue
        doc = ingest.read_file(path, llm)
        order = max((c["order"] for c in course["chunks"]), default=-1) + 1
        chunks = ingest.to_chunks(doc, order, _next_chunk_id(course))
        if not chunks:
            out["still_empty"].append(d["name"])
            continue
        course["chunks"].extend(chunks)
        d["n_chunks"], d["path"] = len(chunks), str(path)
        out["fixed"].append(d["name"])
        new_slides = new_slides or d.get("kind") == "slides"
    if new_slides:
        for it in course["items"]:
            it.pop("no_topic", None)   # new material was read: marks that had no topic may find one now
        out["structure"] = rebuild_structure(course, llm)
    return out


def component_for(course: dict, filename: str) -> str:
    """Guess which grading component a file belongs to from its name."""
    n = filename.lower()
    names = [c["name"] for c in course["components"]]
    for key, words in (("quiz", ("quiz",)), ("assign", ("assign", "homework", "hw", "lab")),
                       ("mid", ("midterm", "mid-term")), ("final", ("final",))):
        if any(w in n for w in words):
            for nm in names:
                if key in nm.lower():
                    return nm
    return names[0] if names else "Other"


def add_assessment(course: dict, doc: dict, component: str, marks: dict, ts: float | None = None) -> int:
    """Create graded items from a parsed assessment. marks: {'Q1': earned, ...} (None = ungraded)."""
    model, cents = cn.build_course_model(course)
    n = 0
    for q in ingest.parse_questions(doc):
        links = []
        if model is not None:
            links = [[cid, w] for cid, w in cn.map_text(model, cents, course["concepts"], q["text"])]
        title = f"{doc['name'].rsplit('.', 1)[0]} {q['label']}"
        course["items"] = [i for i in course["items"] if i["title"] != title]
        course["items"].append({"id": f"i{len(course['items']) + 1}", "component": component, "title": title,
                                "earned": marks.get(q["label"]), "max": q["max_marks"], "text": q["text"],
                                "concepts": links, "ts": ts or time.time(),
                                "group": doc["name"].rsplit(".", 1)[0], "question": q["label"]})
        n += 1
    return n


def set_components(course: dict, comps: list[tuple]):
    """comps: [(name, weight_percent, n_total)] ; last 'final' flagged automatically."""
    course["components"] = [{"name": n, "weight": float(w), "n_total": int(t), "is_final": "final" in n.lower()}
                            for n, w, t in comps]


def load_sample(store, folder, llm=None, name: str = "Machine Learning (sample)") -> dict:
    """Build the demo course from generated files and the sample student's marks."""
    from . import sample

    files = sample.write_sample_files(folder)
    course = new_course(name)
    rep = add_files(course, [files["slides"], files["outline"]] + files["assessments"], llm)
    comp_of = {f: c for f, (c, _) in sample.ASSESSMENTS.items()}
    day = 86400.0
    for i, doc in enumerate(rep["assessments"]):
        add_assessment(course, doc, comp_of[doc["name"]], sample.SAMPLE_MARKS[doc["name"]],
                       ts=time.time() - (len(rep["assessments"]) - i) * 14 * day)
    set_components(course, sample.COMPONENTS)
    store.save(course)
    return course


ML_SAMPLE_NAME = "Machine Learning (sample)"
ML_EXAM_IN_DAYS = 16


def is_sample(name: str) -> bool:
    return name.endswith("(sample)")


def remove_samples(store) -> list[str]:
    """Delete the demo courses, so the student's own courses are never mixed with them. Returns the names removed."""
    gone = [n for n in store.list_courses() if is_sample(n)]
    for n in gone:
        store.delete(n)
    return gone


def load_sample_course(store, name: str, folder, llm=None, today=None) -> dict:
    """Build one of the extra sample courses (Tools and Techniques, Statistical and Mathematical Methods)."""
    import datetime as dt
    from . import sample_courses as sc

    spec = sc.SAMPLE_COURSES[name]
    files = sc.write_course_files(name, Path(folder) / spec["folder"])
    course = new_course(name)
    rep = add_files(course, files["lectures"] + [files["outline"]] + files["assessments"], llm)
    comp_of = {f: c for f, (c, _) in spec["assessments"].items()}
    day = 86400.0
    for i, doc in enumerate(rep["assessments"]):
        add_assessment(course, doc, comp_of[doc["name"]], spec["marks"][doc["name"]],
                       ts=time.time() - (len(rep["assessments"]) - i) * 14 * day)
    set_components(course, spec["components"])
    course["settings"]["exam_date"] = ((today or dt.date.today()) + dt.timedelta(days=spec["exam_in_days"])).isoformat()
    store.save(course)
    return course


def load_all_samples(store, folder, llm=None, today=None) -> list[str]:
    """Load the three sample courses, each with its own files, marks and exam date. Returns their names."""
    import datetime as dt
    from . import sample_courses as sc

    folder = Path(folder)
    ml = load_sample(store, folder, llm)
    ml["settings"]["exam_date"] = ((today or dt.date.today()) + dt.timedelta(days=ML_EXAM_IN_DAYS)).isoformat()
    store.save(ml)
    names = [ml["name"]]
    for name in sc.SAMPLE_COURSES:
        names.append(load_sample_course(store, name, folder, llm, today)["name"])
    return names


def add_graded_item(course: dict, key: str, title: str, earned: float | None, max_marks: float, text: str,
                    component: str, ts: float | None = None, group: str | None = None, question: str | None = None) -> bool:
    """Add or update ONE graded item (e.g. imported from Classroom). Returns True if it was new."""
    model, cents = cn.build_course_model(course)
    links = [[cid, w] for cid, w in cn.map_text(model, cents, course["concepts"], text or title)] if model is not None else []
    old = next((i for i in course["items"] if i.get("source_id") == key), None)
    if old and (old.get("edited") or old.get("superseded")):
        return False   # the student corrected this mark by hand (or a finer-grained copy exists): a later sync must not overwrite it
    ids = [int(i["id"][1:]) for i in course["items"] if str(i.get("id", ""))[1:].isdigit()]
    item = {"id": old["id"] if old else f"i{max(ids, default=0) + 1}", "source_id": key, "component": component,
            "title": title, "earned": earned, "max": max_marks, "text": text or title, "concepts": links,
            "ts": ts or time.time()}
    if group:
        item["group"], item["question"] = group, question or title
    if old and old.get("no_topic"):
        item["no_topic"], item["concepts"] = True, []   # a later import must not link it again
    if old:
        course["items"][course["items"].index(old)] = item
    else:
        course["items"].append(item)
    return old is None


def apply_classroom_sync(course: dict, info: dict, res: dict, llm=None) -> dict:
    """Put the result of classroom.sync_course into ONE LearnGap course. info = {course_id, name}."""
    cr = course.setdefault("classroom", {})
    if cr.get("course_id") not in (None, info["course_id"]):
        raise ValueError("This LearnGap course is linked to a different Classroom course.")
    rep = add_files(course, res["materials"], llm)
    ref = add_files(course, res["assignments"], llm, kind="reference")
    new = 0
    for g in res["grades"]:
        new += add_graded_item(course, g["id"], g["title"], g["earned"], g["max"], g["text"],
                               component_for(course, g["title"]), g["ts"])
    cr.update({"course_id": info["course_id"], "name": info["name"], "seen": res["seen"], "last_sync": time.time()})
    return {"slides": rep["slides"], "assignment_files": len(res["assignments"]), "grades": len(res["grades"]),
            "new_grades": new, "skipped": res["skipped"], "pending_assessments": rep["assessments"]}


def reassign_components(course: dict) -> int:
    """After grading setup changes, re-file imported items whose component no longer exists."""
    names = {c["name"] for c in course["components"]}
    n = 0
    for it in course["items"]:
        if it.get("source_id") and it["component"] not in names:
            it["component"] = component_for(course, it["title"])
            n += 1
    return n
