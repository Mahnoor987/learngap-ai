"""LearnGap AI: Streamlit app. Run with:  streamlit run app.py"""
from __future__ import annotations

import datetime as dt
import html
import re
import shutil
import time
from pathlib import Path
from urllib.parse import quote

import pandas as pd
import streamlit as st

from learngap import breakdown, classroom, config, dashboard, diagnose, files, ingest, marks_import, outline, mastery, pipeline, planner, quiz, scan_marks, sources, theme
from learngap.assistant import LEVEL_LABEL, Assistant
from learngap.llm import get_llm, health
from learngap.store import Store, load_plan_settings, new_course, save_plan_settings, slug

ROOT = Path(__file__).resolve().parent
MATERIALS = ROOT / "materials"
STATIC = ROOT / "static"


def file_link(course: dict, doc_name: str, locator: str = "") -> str | None:
    """A browser link to the original file, jumping to the right page for PDFs. None if the original can't be found."""
    doc = next((d for d in course["docs"] if d["name"] == doc_name), {"name": doc_name})
    src = files.find_file(course, doc, MATERIALS)
    if not src:
        return None
    dest = STATIC / slug(course["name"]) / src.name
    try:
        if not dest.exists() or dest.stat().st_mtime < src.stat().st_mtime:
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest)
    except OSError:
        return None
    url = f"/app/static/{quote(slug(course['name']))}/{quote(src.name)}"
    m = re.search(r"\d+", locator or "")
    if m and src.suffix.lower() == ".pdf":
        url += f"#page={m.group(0)}"
    return url


def scan_link(course: dict, fname: str) -> str | None:
    """Link to a saved scan of a graded paper (kept in the data folder, served from static)."""
    src = config.data_dir() / "scans" / fname
    if not src.exists():
        return None
    dest = STATIC / slug(course["name"]) / "scans" / fname
    try:
        if not dest.exists() or dest.stat().st_mtime < src.stat().st_mtime:
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest)
    except OSError:
        return None
    return f"/app/static/{quote(slug(course['name']))}/scans/{quote(fname)}"


def where_line(course: dict, doc: str, pages: str) -> str:
    url = file_link(course, doc, pages)
    return f"- [{doc} · {pages}]({url})" if url else f"- {doc} · {pages}"


PAGES = ["Dashboard", "My Courses", "Assessments", "Learning Analysis", "My Learning Path", "Ask LearnGap"]

st.set_page_config(page_title="LearnGap AI", page_icon=theme.icon(), layout="wide")
theme.apply()
store = Store()
llm = get_llm()


# ------------------------------------------------------------------ helpers
def courses() -> dict:
    return {n: store.load(n) for n in store.list_courses()}


TRUST = {"high": "reliable", "medium": "rough estimate", "low": "just a guess"}


def plain_status(e: dict) -> str:
    """Plain words for a topic's state: no jargon, and never a 50% that was never measured."""
    if e["level"] == "none":
        return "no marks or answers yet"
    return f"about {e['mean']:.0%}, {TRUST[e['confidence']]}"


def pct(x) -> str:
    return "–" if x is None else f"{x:.0%}"


def leave_topic():
    """Close an open topic page. The topic is also in the address bar when it was opened from a link, so that has to go too,
    otherwise the next rerun reads it from there and opens the topic again."""
    st.session_state.pop("open_topic", None)
    if "topic" in st.query_params:
        st.query_params.clear()


def goto(page, **kw):
    leave_topic()
    st.session_state["page"] = page
    st.session_state.update(kw)


def pick_course(key="course_pick"):
    names = store.list_courses()
    if not names:
        st.info("No courses yet. Open My Courses to add one, or load the three sample courses.")
        return None
    default = st.session_state.get("focus_course")
    idx = names.index(default) if default in names else 0
    name = st.selectbox("Course", names, index=idx, key=key)
    st.session_state["focus_course"] = name
    return store.load(name)


def level_table(course, est):
    nm = {c["id"]: c for c in course["concepts"]}
    rows = []
    for cid, e in est.items():
        rows.append({"Topic": nm[cid]["name"], "Mastery": round(e["mean"] * 100), "Likely range": f"{e['lo']:.0%}–{e['hi']:.0%}",
                     "Level": LEVEL_LABEL[e["level"]], "Confidence": TRUST[e["confidence"]].capitalize() if e["level"] != "none" else "No data", "Evidence": e["n_items"], "_id": cid})
    return pd.DataFrame(rows)


def mastery_df_style(df, select_key=None):
    """Show the topic table. With select_key, clicking a row returns that topic's id (the table must be in the order shown)."""
    kw = {"on_select": "rerun", "selection_mode": "single-row", "key": select_key} if select_key else {}
    ev = st.dataframe(
        df.drop(columns=["_id"]), hide_index=True, width="stretch",
        column_config={"Mastery": st.column_config.ProgressColumn("Mastery", min_value=0, max_value=100, format="%d%%")}, **kw)
    if select_key and ev.selection.rows:
        return df.iloc[ev.selection.rows[0]]["_id"]
    return None


def exam_dates_of(all_courses) -> dict:
    out = {}
    for n, c in all_courses.items():
        v = c.get("settings", {}).get("exam_date")
        out[n] = dt.date.fromisoformat(v) if v else None
    return out


def plan_for(all_courses, start=None, hours=None, days=14):
    """The study plan using the saved datesheet, days off and hours per day."""
    ps = load_plan_settings()
    return planner.make_exam_plan(all_courses, exam_dates_of(all_courses), start or dt.date.today(),
                                  hours or ps["hours_per_day"], ps["off_days"], st.session_state.get("priority", {}), days,
                                  progress=planner.progress_from_log(ps["log"]), logged_days=list(ps["log"]))


def toggle_off_day(iso: str):
    ps = load_plan_settings()
    days = set(ps["off_days"])
    days.symmetric_difference_update({iso})
    ps["off_days"] = sorted(days)
    save_plan_settings(ps)


def build_today_plan(all_courses, hours=None):
    if not all_courses:
        return []
    plan = plan_for(all_courses, hours=hours)
    return plan["days"][0]["sessions"] if plan["days"] else []


# ------------------------------------------------------------------ sidebar
if st.query_params.get("page") in PAGES and not st.session_state.get("_qp_page_done"):
    st.session_state["page"] = st.query_params["page"]   # a topic link opened in a new tab lands on the page it came from
    st.session_state["_qp_page_done"] = True

with st.sidebar:
    st.markdown(theme.brand_html(), unsafe_allow_html=True)
    st.caption("Your course-grounded study companion")
    st.radio("Navigate", PAGES, key="page", label_visibility="collapsed", on_change=leave_topic)
    st.divider()
    if not llm.online:
        st.warning("Offline mode. Add GEMINI_API_KEY to the .env file for explanations, smarter quizzes and chat.")
    else:
        with st.expander("AI connection"):  # tucked away: only needed when something seems wrong
            st.caption(f"Using {llm.name}")
            if st.button("Test the AI connection", key="ai_test"):
                with st.spinner("Asking Gemini…"):
                    ok, msg = health(llm)
                (st.success if ok else st.error)(msg)
page = st.session_state.get("page", PAGES[0])
ALL = courses()

def open_line(sess: dict) -> str:
    """'Open: file, slides 4-8' line for a study session, or '' if the topic has no recorded source."""
    course = ALL.get(sess["course"])
    if not course or not sess.get("concept"):
        return ""
    txt = sources.where_text(course, sess["concept"], max_files=2)
    return f"  \n:blue[Open:] {txt}" if txt else ""



def evidence_rows(course: dict, cid: str) -> list[dict]:
    """Everything that counts as evidence for one topic: graded questions linked to it, and answers given in the app's checks."""
    rows = []
    for it in course["items"]:
        if it.get("superseded"):
            continue
        for c, w in it.get("concepts", []):
            if c == cid:
                rows.append({"Kind": it["component"], "Paper": it.get("group") or it["title"], "Question": it.get("question") or "",
                             "Result": "not graded yet" if it.get("earned") is None else f"{it['earned']:g} / {it['max']:g}",
                             "Share for this topic": f"{w:.0%}"})
    for a in course["answers"]:
        if a["concept"] == cid:
            rows.append({"Kind": "Check in this app", "Paper": a.get("text", "")[:80], "Question": "",
                         "Result": "right" if a["score"] >= 1 else ("not sure" if a["score"] == 0.0 and a.get("weight", 1) < 1 else "wrong"),
                         "Share for this topic": "100%"})
    return rows


def written_check(course, cid, nm):
    """Written (subjective) diagnostic: typed or photographed answers, marked against a rubric with named sub-skills."""
    n_w = st.slider("Number of questions", 1, 4, 2, key="chk_nw")
    key = f"wq_{course['name']}_{cid}"
    if st.button("Start written check", type="primary", key="chk_wstart"):
        with st.spinner("Writing questions from your slides and past papers…"):
            st.session_state[key] = quiz.generate_written(course, cid, n_w, llm)
        st.session_state.pop(key + "_rev", None)
        if not st.session_state[key]:
            st.warning("No written questions could be made right now" + (f" ({llm.last_error})" if getattr(llm, "last_error", None) else "")
                       + ". Written questions need the AI. Try again in a little while, or use multiple choice.")
    qs = st.session_state.get(key)
    rev = st.session_state.get(key + "_rev")
    if rev and not qs:
        st.success(rev["msg"])
        dx = quiz.diagnose_skills(rev["grades"])
        if dx["solid"] or dx["stuck"]:
            if dx["solid"]:
                st.markdown("**Solid:** " + ", ".join(dx["solid"]))
            if dx["stuck"]:
                st.markdown(":orange[**Stuck on:** " + ", ".join(dx["stuck"]) + "]")
                st.caption("Your score for the whole topic moves only a little. This tells you which part to fix.")
        if dx["missed_points"] and st.button("Practise only what I missed", key=key + "_focus"):
            with st.spinner("Writing practice questions on the missed parts…"):
                st.session_state[key] = quiz.generate_written(course, cid, min(2, n_w), llm, focus=dx["missed_points"])
            st.session_state.pop(key + "_rev", None)
            st.rerun()
        for i, (q, a, g) in enumerate(zip(rev["qs"], rev["answers"], rev["grades"]), 1):
            st.markdown(f"**Question {i}.** {q['question']}  _({q['marks']} marks)_")
            if rev["photo"][i - 1]:
                st.caption("What I read from your handwriting (if this is wrong, the mark may be too):")
            st.markdown("Your answer: " + (a.strip() or "_no answer_"))
            if g["graded"]:
                st.markdown(f"**Score: {g['score'] * q['marks']:.1f} / {q['marks']}**  {g['feedback']}")
                for r in g["got"]:
                    st.markdown(f"- ✓ {r['point']}" + (f"  _({r['skill']})_" if r["skill"] else ""))
                for r in g["missed"]:
                    st.markdown(f"- :orange[✗ {r['point']}" + (f"  ({r['skill']})" if r["skill"] else "") + "]")
            else:
                st.warning("The AI could not mark this one, so it is not counted. Compare your answer with the model answer below.")
            with st.expander("Model answer"):
                st.markdown(q["model_answer"])
                st.caption(f"Source: {q['source']}")
    elif qs:
        st.caption("Write your answer here, or work it out on paper and upload a clear photo of each page. "
                   "Marking is by a rubric and is a guide, not a grade.")
        with st.form(key + "_form"):
            texts, photos = [], []
            for i, q in enumerate(qs, 1):
                st.markdown(f"**Question {i}.** {q['question']}  _({q['marks']} marks)_")
                texts.append(st.text_area("Type your answer", key=f"{key}_a{i}", height=120))
                photos.append(st.file_uploader("…or upload photos of your handwritten working", type=["png", "jpg", "jpeg"],
                                               accept_multiple_files=True, key=f"{key}_p{i}"))
            submitted = st.form_submit_button("Submit for marking")
        if submitted:
            answers, used_photo = [], []
            with st.spinner("Reading and marking your answers…"):
                for t, fs in zip(texts, photos):
                    read = quiz.transcribe_answer(llm, [(f.getvalue(), "image/png" if f.name.lower().endswith(".png") else "image/jpeg")
                                                        for f in fs]) if fs else ""
                    answers.append((t.strip() + "\n" + read).strip())
                    used_photo.append(bool(fs))
                grades = [quiz.grade_written(llm, q, a) for q, a in zip(qs, answers)]
            for q, a, g in zip(qs, answers, grades):
                if g["graded"] and a.strip():
                    course["answers"].append({"concept": cid, "score": g["score"], "weight": 1.0, "ts": time.time(),
                                              "source": "diagnostic_written", "text": q["question"]})
            store.save(course)
            new = mastery.estimate(course)[cid]
            st.session_state[key + "_rev"] = {"qs": qs, "answers": answers, "grades": grades, "photo": used_photo,
                "msg": f"{nm[cid]} is now estimated at {new['mean']:.0%} (likely {new['lo']:.0%}–{new['hi']:.0%})."}
            st.session_state.pop(key, None)
            st.rerun()


def quiz_review(rev: dict) -> None:
    """Show a finished check: every question with your answer and the right/wrong verdict directly beneath it."""
    for i, (q, a) in enumerate(zip(rev["qs"], rev["answers"])):
        st.markdown(f"**Question {i + 1}.** {q['question']}")
        right = q["options"][q["answer"]]
        if a is None:
            st.markdown(f":orange[You skipped this one.] The answer is **{right}**. {q.get('explanation', '')}")
        elif a == "I'm not sure":
            st.markdown(f":orange[You were not sure.] The answer is **{right}**. {q.get('explanation', '')}")
        elif q["options"].index(a) == q["answer"]:
            st.markdown(f":green[✓ Correct.] You chose **{a}**. {q.get('explanation', '')}")
        else:
            st.markdown(f":red[✗ Not quite.] You chose **{a}**. The answer is **{right}**. {q.get('explanation', '')}")
        st.caption(f"Source: {q.get('source', 'your slides')}")
    st.success(rev["msg"])


def topic_page(course: dict, cid: str):
    """One page for one topic: where the student stands, why, what to study, a quiz, their marks, and a question box."""
    est = mastery.estimate(course)
    nm = {c["id"]: c["name"] for c in course["concepts"]}
    g = diagnose.build_graph(course)
    e = est.get(cid)
    if st.button("← Back to the topics", key="topic_back"):
        leave_topic()
        st.rerun()
    st.title(nm[cid].replace("[", "\\[").replace("]", "\\]"))
    st.caption(course["name"])
    if e:
        c1, c2, c3, c4 = st.columns(4)
        known = e["level"] != "none"
        c1.metric("Mastery", pct(e["mean"]) if known else "–", help=None if known else "No marks or answers link to this topic yet.")
        c2.metric("Likely range", f"{e['lo']:.0%}–{e['hi']:.0%}" if known else "–")
        c3.metric("Level", LEVEL_LABEL[e["level"]] if known else "No data")
        c4.metric("Evidence", f"{e['n_items']} item(s)", help="How many graded questions and quiz answers this score rests on. The more there are, the more you can trust it.")
    roots = {r["concept"]: r for r in diagnose.root_causes(g, est)}
    pre = [(p, est.get(p)) for p in g.predecessors(cid)]
    after = list(g.successors(cid))
    if cid in roots:
        st.error(f"This is a root cause. It sits underneath {len(roots[cid]['affected'])} other weak topic(s): "
                 + ", ".join(nm[a] for a, _ in roots[cid]["affected"]) + ". Fix it first.")
    weak_pre = [(p, pe) for p, pe in pre if pe and pe["level"] != "none" and pe["mean"] < 0.70]
    if weak_pre:
        st.warning("You may be struggling here because of a weak earlier topic: "
                   + ", ".join(f"{nm[p]} ({pct(pe['mean'])})" for p, pe in weak_pre) + ". Start with that one.")
    if e and e["level"] == "none":
        st.info("There is no evidence about this topic yet, so the tool does not know how you are doing. A quick check below would tell it.")
    if st.query_params.get("view") == "evidence":
        st.markdown("#### The evidence behind this score")
        st.caption("Each row is one graded question linked to this topic, or one answer from a check in this app. "
                   "The mastery score is worked out from these, so more rows mean a more trustworthy score.")
        ev_rows = evidence_rows(course, cid)
        if ev_rows:
            st.dataframe(pd.DataFrame(ev_rows), hide_index=True, width="stretch")
        else:
            st.info("No evidence yet. Take the quiz below, or enter marks for a paper that covers this topic.")
    t_study, t_quiz, t_marks, t_ask = st.tabs(["Study it", "Quiz me", "My marks", "Ask about it"])

    with t_study:
        if pre:
            st.markdown("**Learn these first**")
            st.dataframe(pd.DataFrame([{"Topic": nm[p], "Mastery": None if not pe or pe["level"] == "none" else round(pe["mean"] * 100),
                                        "Status": "no evidence" if not pe or pe["level"] == "none" else LEVEL_LABEL[pe["level"]]} for p, pe in pre]),
                         hide_index=True, width="stretch",
                         column_config={"Mastery": st.column_config.ProgressColumn("Mastery", min_value=0, max_value=100, format="%d%%")})
        where = sources.locations(course, cid)
        st.markdown("**Where to study this**")
        if where:
            for doc, pages in where[:6]:
                st.markdown(where_line(course, doc, pages))
            st.caption("Click a file to open it in a new tab at the first page listed (PDFs). Other file types open or download as they are.")
        else:
            st.caption("No source recorded for this topic.")
        by_id = {c["id"]: c for c in course["chunks"]}
        concept = next(c for c in course["concepts"] if c["id"] == cid)
        excerpts = sorted((by_id[i] for i in concept["chunk_ids"] if i in by_id), key=lambda c: c.get("order", 0))[:5]
        if excerpts:
            with st.expander("A look at the material"):
                for ch in excerpts:
                    _u = file_link(course, ch["doc"], ch["locator"])
                    st.markdown(f"**[{ch['doc']} · {ch['locator']}]({_u})**" if _u else f"**{ch['doc']} · {ch['locator']}**")
                    st.caption(ch["text"][:500] + ("…" if len(ch["text"]) > 500 else ""))
        if after:
            st.markdown("**This topic leads to:** " + ", ".join(nm[a] for a in after))

    with t_quiz:
        target = cid
        if weak_pre:
            if st.toggle(f"Check the weak earlier topic first ({nm[weak_pre[0][0]]})", value=True, key=f"tq_pre_{cid}"):
                target = weak_pre[0][0]
        n_q = st.slider("Number of questions", 3, 8, 5, key=f"tq_n_{cid}")
        qkey = f"tquiz_{course['name']}_{target}"
        if st.button(f"Start a check on {nm[target]}", type="primary", key=f"tq_go_{cid}"):
            st.session_state[qkey] = quiz.generate_questions(course, target, n_q, llm, seed=int(time.time()) % 1000)
            st.session_state.pop(qkey + "_rev", None)
            if not st.session_state[qkey]:
                st.warning("No good questions could be written right now" + (f" ({llm.last_error})" if getattr(llm, "last_error", None) else "") +
                           ". The AI is needed for proper questions. Try again in a little while.")
        qs = st.session_state.get(qkey)
        rev = st.session_state.get(qkey + "_rev")
        if rev and not qs:
            quiz_review(rev)
        elif qs:
            st.caption("Written from your own slides. Choosing “I'm not sure” counts as weak evidence, not as a wrong answer.")
            if any(q.get("offline") for q in qs):
                st.warning("The AI could not write these questions" + (f" ({llm.last_error})" if getattr(llm, "last_error", None) else "") +
                           ", so they are simple fill-in-the-blank checks cut from your slides and may read awkwardly. Try again later for proper questions.")
            with st.form(qkey + "_form"):
                answers = []
                for i, q in enumerate(qs):
                    st.markdown(f"**Question {i + 1}.** {q['question']}")
                    answers.append(st.radio("Answer", q["options"] + ["I'm not sure"], index=None, key=f"{qkey}_{i}", label_visibility="collapsed"))
                    st.caption(f"Source: {q.get('source', 'your slides')}")
                submitted = st.form_submit_button("Submit answers")
            if submitted:
                for q, a in zip(qs, answers):
                    if a is None:
                        continue
                    sel = None if a == "I'm not sure" else q["options"].index(a)
                    score, weight = quiz.grade_mcq(q, sel)
                    course["answers"].append({"concept": target, "score": score, "weight": weight, "ts": time.time(),
                                              "source": "diagnostic", "text": q["question"]})
                store.save(course)
                new = mastery.estimate(course)[target]
                st.session_state[qkey + "_rev"] = {"qs": qs, "answers": answers,
                    "msg": f"{nm[target]} is now estimated at {new['mean']:.0%} (likely {new['lo']:.0%}–{new['hi']:.0%})."}
                st.session_state.pop(qkey, None)
                st.rerun()

    with t_marks:
        rows = evidence_rows(course, cid)
        if rows:
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        else:
            st.caption("No graded quiz, assignment or exam question is linked to this topic yet, and no check has been taken in this app.")

    with t_ask:
        q_text = st.text_input("Ask something about this topic", placeholder=f"Explain {nm[cid]} simply", key=f"task_{cid}")
        if st.button("Ask", key=f"task_go_{cid}") and q_text.strip():
            t0 = time.time()
            with st.spinner("Looking in your slides…"):
                bot = Assistant({course["name"]: course}, llm, [])
                cache = st.session_state.setdefault("ret_cache", {})  # the search index is built once, not on every click
                hit = cache.get(course["name"])
                if hit and hit[0] == len(course["chunks"]):
                    bot._ret[course["name"]] = hit[1]
                r = bot.ask(f"{q_text.strip()} (about the topic: {nm[cid]})", course["name"], route=False)
                if course["name"] in bot._ret:
                    cache[course["name"]] = (len(course["chunks"]), bot._ret[course["name"]])
            st.markdown(r["text"])
            st.caption(f"Answered in {time.time() - t0:.0f} s" + ("" if getattr(llm, "last_error", None) is None else f" · the AI reported: {llm.last_error}"))
            if r.get("sources"):
                with st.expander("Sources"):
                    for src in r["sources"]:
                        st.markdown(f"**{src['label']}**  \n{src['snippet']}…")


def _rename_topic(course_name: str, cid: str, widget_key: str):
    """Saves a topic's new name the moment it is changed."""
    new = (st.session_state.get(widget_key) or "").strip()
    c = store.load(course_name)
    if new and any(k["id"] == cid and k["name"] != new for k in c["concepts"]):
        pipeline.apply_concept_edits(c, {cid: new}, set())
        store.save(c)
        st.toast(f"Renamed to {new}.")


def _delete_topics(course: dict, ids: list[str]):
    """Removes topics, and keeps a copy of the course so the deletion can be undone."""
    import copy
    names = [k["name"] for k in course["concepts"] if k["id"] in ids]
    st.session_state["topic_undo"] = {"course": course["name"], "data": copy.deepcopy(course), "names": names}
    pipeline.apply_concept_edits(course, {}, set(ids))
    store.save(course)


def _delete_many(course_name: str):
    """Button callback: delete the topics chosen in the advanced box, then clear the box."""
    ids = st.session_state.get(f"many_{course_name}", [])
    if ids:
        _delete_topics(store.load(course_name), list(ids))
    st.session_state[f"many_{course_name}"] = []
    st.session_state[f"manysure_{course_name}"] = False


def _delete_one(course_name: str):
    """Button callback: delete the topic chosen under the table, then clear the choice."""
    cid = st.session_state.get(f"one_{course_name}")
    if cid:
        _delete_topics(store.load(course_name), [cid])
    st.session_state[f"one_{course_name}"] = None


def _undo_delete():
    u = st.session_state.pop("topic_undo", None)
    if u:
        store.save(u["data"])
        st.toast("Brought the topic(s) back.")


def topic_table(course: dict, est: dict, order: list[str], show_where: bool = False):
    """The topic table. The topic name is a link: clicking it opens that topic's page (in a new browser tab)."""
    from urllib.parse import quote

    nm = {c["id"]: c["name"] for c in course["concepts"]}
    page_now = st.session_state.get("page", PAGES[0])
    rows = []
    for cid in order:
        e = est.get(cid)
        known = bool(e) and e["level"] != "none"
        base = f"?topic={cid}&course={quote(slug(course['name']))}&page={quote(page_now)}"
        row = {"Topic": f"{base}&n={nm[cid]}",
               "Mastery": round(e["mean"] * 100) if known else None,
               "Level": LEVEL_LABEL[e["level"]] if known else "No evidence yet",
               "Evidence": f"{base}&view=evidence&e={e['n_items'] if e else 0}"}
        if show_where:
            row["Where to study"] = sources.where_text(course, cid)
        rows.append(row)
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                 column_config={"Topic": st.column_config.LinkColumn("Topic", display_text=r"&n=(.*)$", width="large"),
                                "Evidence": st.column_config.LinkColumn("Evidence", display_text=r"&e=(.*)$", width="small",
                                                                        help="How many graded questions and quiz answers this score rests on. Click to see them."),
                                "Mastery": st.column_config.ProgressColumn("Mastery", min_value=0, max_value=100, format="%d%%")})


def open_topic_button(course_name: str, cid: str, label: str, key: str):
    if st.button(label, key=key):
        st.session_state["topic_ver"] = st.session_state.get("topic_ver", 0) + 1
        st.session_state["open_topic"] = {"course": course_name, "cid": cid, "page": st.session_state.get("page")}
        st.rerun()


_qp = st.query_params
if _qp.get("topic") and "open_topic" not in st.session_state:
    _c = next((n for n in ALL if slug(n) == _qp.get("course")), None)
    if _c and any(k["id"] == _qp["topic"] for k in ALL[_c]["concepts"]):
        st.session_state["open_topic"] = {"course": _c, "cid": _qp["topic"], "page": st.session_state.get("page")}

_ot = st.session_state.get("open_topic")
if _ot and _ot.get("page", page) == page and _ot["course"] in ALL and any(c["id"] == _ot["cid"] for c in ALL[_ot["course"]]["concepts"]):
    topic_page(ALL[_ot["course"]], _ot["cid"])
    st.stop()


def ask_from_dashboard(question: str):
    """Open the assistant with a question typed on the dashboard. The AI is only called once the Ask page opens."""
    st.session_state.pop("dash_search", None)
    goto("Ask LearnGap", pending_ask=question)


def snapshot_today(plan, ps):
    """Remember what was planned for today, so it can be checked in on later (today or any day after)."""
    today_iso = dt.date.today().isoformat()
    row = plan["days"][0] if plan["days"] else None
    if row and row["date"] == dt.date.today() and today_iso not in ps["log"] and not row["off"]:
        snap = [{"key": planner.session_key(x), "course": x["course"], "name": x["name"], "minutes": x["minutes"], "kind": x["kind"]}
                for x in row["sessions"]]
        if ps["snapshots"].get(today_iso) != snap:
            ps["snapshots"][today_iso] = snap
            save_plan_settings(ps)


def topic_label(key: str) -> str:
    """'Course|topic id' -> 'Topic · Course'."""
    course, _, cid = key.partition("|")
    c = ALL.get(course)
    nm = next((k["name"] for k in c["concepts"] if k["id"] == cid), cid) if c else cid
    return f"{nm} · {course}"


def daily_checkin(ps, msg_saved=None):
    """Hours studied, which planned topics were done, and anything else studied instead."""
    if msg_saved:
        st.success(msg_saved)
        st.toast("Check-in saved", icon="✅")
    st.caption("Tell the tool what really happened today. Tick what you did from the plan, set the minutes you really studied, "
               "and add anything else you worked on. Topics you didn't tick come back at the top of your plan, "
               "and what you did is moved to revision.")
    _cur = {f"{n}|{k['id']}" for n, c in ALL.items() for k in c["concepts"]}
    opts = [d for d in sorted(ps["snapshots"], reverse=True) if any(r["key"] in _cur for r in ps["snapshots"][d])]
    if not opts:
        st.caption("Check-ins open once a day has a plan. Come back after you've studied.")
        return
    day = st.selectbox("Day", opts, key="ci_day", format_func=lambda x: f"{dt.date.fromisoformat(x):%a %d %b}" + ("  (checked in)" if x in ps["log"] else ""))
    # Saved plans keep the topic names from the day they were made. Show today's (corrected) names, and skip topics that no longer exist.
    cur = {f"{n}|{k['id']}": k["name"] for n, c in ALL.items() for k in c["concepts"]}
    rows = [dict(r, name=cur[r["key"]]) for r in ps["snapshots"][day] if r["key"] in cur]
    prev = ps["log"].get(day)
    if not rows:
        st.caption("That day's plan used topics that have since been rebuilt. Pick another day.")
        return
    planned_total = sum(r["minutes"] for r in rows)
    all_keys = [f"{n}|{k['id']}" for n, c in ALL.items() for k in c["concepts"]]
    planned_keys = {r["key"] for r in rows}
    other_opts = [k for k in all_keys if k not in planned_keys]
    with st.form(f"checkin_{day}"):
        st.markdown("**From today's plan**")
        ticks = {}
        for i, r in enumerate(rows):
            ticks[r["key"] + str(i)] = (r, st.checkbox(f"{r['name']} · {r['course']} · {r['minutes']} min",
                                                       value=bool(prev and r["key"] in prev.get("done", []))))
        mins = st.number_input(f"Minutes you actually studied in total (planned {planned_total})", 0, 720,
                               int(prev["minutes"]) if prev else int(planned_total), step=15)
        st.markdown("**Something else you studied?**")
        other = st.multiselect("Topics that were not in the plan", other_opts, key=f"ci_other_{day}",
                               default=[k for k in (prev or {}).get("other", []) if k in other_opts],
                               format_func=topic_label, placeholder="Pick any topics you worked on instead")
        note = st.text_input("Or describe other work (assignment, project, revision…)", value=(prev or {}).get("other_note", ""),
                             key=f"ci_note_{day}", placeholder="e.g. finished the SQL assignment")
        c_a, c_b = st.columns(2)
        go = c_a.form_submit_button("Save check-in", type="primary")
        undo = c_b.form_submit_button("Remove this check-in") if prev else False
    if go:
        done = [r["key"] for r, ok in ticks.values() if ok]
        skipped = [r["key"] for r, ok in ticks.values() if not ok]
        entry = {"minutes": int(mins), "done": done, "skipped": skipped}
        if other:
            entry["other"] = other
        if note.strip():
            entry["other_note"] = note.strip()[:200]
        ps["log"][day] = entry
        save_plan_settings(ps)
        extra = f", plus {len(other)} other topic(s)" if other else ""
        st.session_state["checkin_msg"] = (f"Check-in saved for {dt.date.fromisoformat(day):%a %d %b}: {int(mins)} min studied, "
                                           f"{len(done)} planned topic(s) done{extra}, {len(skipped)} moved back into your plan.")
        st.rerun()
    if undo:
        ps["log"].pop(day, None)
        save_plan_settings(ps)
        st.session_state["checkin_msg"] = "Check-in removed."
        st.rerun()


def short_name(n: str) -> str:
    """A course name short enough for a card: drops a leading year, and trailing section codes."""
    n = re.sub(r"^\s*\d{4}\s*[-–:]\s*", "", n)
    n = re.sub(r"\s*\(.*?\)\s*$", "", n)
    n = re.sub(r"\s+MSDS.*$", "", n).strip(" -–:")
    return n if len(n) <= 46 else n[:44].rstrip() + "…"


def initials(n: str) -> str:
    words = [w for w in re.findall(r"[A-Za-z0-9]+", short_name(n)) if w.lower() not in {"and", "for", "of", "the"}]
    return "".join(w[0] for w in words[:2]).upper() or "C"


def ring_svg(frac, size=84, caption=""):
    """A progress ring. frac None = no data yet."""
    r, w = 34, 9
    circ = 2 * 3.14159 * r
    arc = "" if frac is None else (f'<circle cx="50" cy="50" r="{r}" fill="none" stroke="#007A5A" stroke-width="{w}" stroke-linecap="round" '
                                   f'stroke-dasharray="{circ * max(0.0, min(frac, 1.0)):.1f} {circ:.1f}" transform="rotate(-90 50 50)"/>')
    label = "–" if frac is None else f"{frac:.0%}"
    big = size > 100
    svg = (f'<svg width="{size}" height="{size}" viewBox="0 0 100 100" role="img" aria-label="{caption or "Progress"} {label}">'
           f'<circle cx="50" cy="50" r="{r}" fill="none" stroke="#DDE1EA" stroke-width="{w}"/>{arc}'
           f'<text x="50" y="{54 if not caption or not big else 50}" text-anchor="middle" font-size="{18 if big else 20}" font-weight="700" fill="#1D1C1D">{label}</text>'
           + (f'<text x="50" y="64" text-anchor="middle" font-size="7.5" fill="#5E5D60">{caption}</text>' if caption and big else "")
           + '</svg>')
    return f'<div class="ring">{svg}</div>'


def topic_chip(course_name: str, t: dict, page_now: str = "Dashboard") -> str:
    base = f"?topic={t['cid']}&course={quote(slug(course_name))}&page={quote(page_now)}"
    tip = "no marks or answers yet" if t["level"] == "none" else f"about {t['mean']:.0%}"
    fg = "#172033"
    return (f'<a href="{base}" target="_blank" title="{tip}" style="display:inline-block;margin:3px 4px 3px 0;padding:4px 10px;'
            f'border-radius:999px;background:{dashboard.LEVEL_COLOR[t["level"]]};color:{fg};font-size:.82rem;text-decoration:none">'
            f'{html.escape(t["name"])}</a>')


# ------------------------------------------------------------------ Dashboard
def auto_sync_classroom():
    """Once per session, pull anything new from the Classroom courses that are already linked. Never blocks the app."""
    if st.session_state.get("auto_sync_done") or not (classroom.is_configured() and classroom.is_connected()):
        return
    st.session_state["auto_sync_done"] = True
    linked = [(n, store.load(n)) for n in store.list_courses()]
    linked = [(n, c) for n, c in linked if c.get("classroom", {}).get("course_id")]
    if not linked:
        return
    try:
        cr_api, drive_api = classroom.services()
        new_files, new_marks, problems, skipped = 0, 0, [], []
        with st.spinner("Checking Google Classroom for new material…"):
            for n, c in linked:
                try:
                    res = classroom.sync_course(cr_api, drive_api, c["classroom"]["course_id"], MATERIALS / slug(n),
                                                c.get("classroom", {}).get("seen"))
                    out = pipeline.apply_classroom_sync(c, {"course_id": c["classroom"]["course_id"], "name": c["classroom"].get("name", n)}, res, llm)
                    store.save(c)
                    new_files += len(res["materials"]) + len(res["assignments"])
                    new_marks += out.get("new_grades", 0)
                    skipped += [f"{x['title']} ({x['reason']})" for x in out.get("skipped", [])]
                except Exception as e:  # one course failing must not stop the others
                    problems.append(f"{n}: {e}")
        msg = f"Classroom: {new_files} new file(s), {new_marks} new mark(s)." if (new_files or new_marks) else "Classroom: nothing new."
        if skipped:
            msg += f" {len(skipped)} item(s) could not be imported, e.g. " + "; ".join(skipped[:2])[:160] + "."
        if problems:
            msg += " Could not check: " + "; ".join(problems)[:200]
        if new_files or new_marks:
            st.session_state["sync_msg"] = msg
            st.rerun()   # show the new material right away
        st.toast(msg)
    except Exception as e:
        if type(e).__name__ in {"RerunException", "StopException"}:
            raise
        st.toast(f"Could not check Google Classroom: {str(e)[:150]}")


if st.session_state.get("sync_msg"):
    st.toast(st.session_state.pop("sync_msg"))

if page == "Dashboard":
    st.markdown("<span id=\"top\"></span>", unsafe_allow_html=True)
    if not ALL:
        with st.container(key="welcome"):
            st.markdown("<div class='hero-hi'>Welcome to LearnGap AI</div>"
                        "<div class='hero-h'>Let's set up your first course</div>"
                        "<div class='hero-s'>LearnGap reads your course material, finds what you have not mastered yet, "
                        "and builds a study plan around your exam dates. Three quick steps. No account is needed: everything stays on this computer.</div>",
                        unsafe_allow_html=True)
        has_key = llm.online
        gc_ok = classroom.is_connected()
        steps = [
            ("1", "Add a course", "Create one, import folders from the materials folder, or try the three sample courses.", "Open My Courses", "wl_courses", False),
            ("2", "Bring in your material", "Upload slides and quiz marks, or connect Google Classroom (Google's own sign-in, read-only).", "Connect or upload", "wl_material", gc_ok),
            ("3", "Switch on the AI helper", "Optional: put a free Gemini key in the .env file (see README) for quizzes, explanations and chat." if not has_key else "Gemini is connected.", "Setup help", "wl_ai", has_key),
        ]
        cols = st.columns(3, gap="medium")
        for col, (num, ttl, txt, btn, key, done) in zip(cols, steps):
            with col.container(key=f"wcard_{num}"):
                st.markdown(f"<div class='w-num{' done' if done else ''}'>{'✓' if done else num}</div>"
                            f"<div class='w-t'>{ttl}</div><div class='w-s'>{txt}</div>", unsafe_allow_html=True)
                if key != "wl_ai":
                    st.button(btn, key=key, type="primary" if num == "1" else "secondary", on_click=goto, args=("My Courses",))
        if not has_key:
            st.caption("No Gemini key yet? LearnGap still works offline: it reads your files, tracks mastery and plans your study. The AI only adds explanations, smarter quizzes and reading of scans.")
    else:
        rows, ests = [], {}
        for n, c in ALL.items():
            fixed = pipeline.relink_if_stuck(c)
            if fixed:
                store.save(c)
                st.toast(f"{n}: {fixed} mark(s) are now linked to topics.")
            est = mastery.estimate(c)
            ests[n] = est
            cm = mastery.course_mastery(c, est)
            st_ = planner.standing(c)
            n_weak = sum(1 for e in est.values() if e["mean"] < 0.70)
            known = cm["level"] != "none"   # no topic-linked marks or answers yet: do not show the 50% placeholder as a result
            rows.append({"Course": n, "Mastery": round(cm["mean"] * 100) if known else None,
                         "Likely range": f"{cm['lo']:.0%}–{cm['hi']:.0%}" if known else "–",
                         "Level": LEVEL_LABEL[cm["level"]] if known else "No data yet", "Weight still to be graded": f"{st_['remaining_weight']:.0f}%",
                         "Marks at risk": round(planner.marks_at_risk(c, est), 1), "Topics to work on": n_weak})
        df = pd.DataFrame(rows).sort_values("Marks at risk", ascending=False)
        full = plan_for(ALL)
        today_row = full["days"][0] if full["days"] else None
        sessions = today_row["sessions"] if today_row else []
        ps_ = load_plan_settings()
        snapshot_today(full, ps_)
        cards = [x for x in dashboard.exam_cards(ALL, ests, exam_dates_of(ALL)) if x["days"] >= 0]
        known_means = [mastery.course_mastery(c, ests[n])["mean"] for n, c in ALL.items() if mastery.course_mastery(c, ests[n])["level"] != "none"]
        overall = sum(known_means) / len(known_means) if known_means else None
        weak_total = sum(1 for n in ALL for e in ests[n].values() if e["level"] != "none" and e["mean"] < 0.70)
        main_col, side_col = st.columns([7, 3], gap="large")

        with main_col:
            # ---- topic search
            q_ = st.text_input("Search topics", key="dash_search", placeholder="Search a topic by name…", label_visibility="collapsed")
            if q_.strip():
                hits = [(n, t) for n, c in ALL.items() for t in dashboard.topic_map(c, ests[n]) if q_.strip().lower() in t["name"].lower()]
                if hits:
                    st.markdown("".join(topic_chip(n, t) for n, t in hits[:14]), unsafe_allow_html=True)
                else:
                    st.caption("No topic matches that.")
                if llm.online:
                    st.button(f"Ask LearnGap about \u201c{q_.strip()[:60]}\u201d", key="dash_ask", on_click=ask_from_dashboard, args=(q_.strip(),))

            # ---- hero
            hr = dt.datetime.now().hour
            greet = "Good morning" if hr < 12 else "Good afternoon" if hr < 18 else "Good evening"
            if cards:
                x = cards[0]
                head = f"{short_name(x['course'])}: exam {'today' if x['days'] == 0 else 'in ' + str(x['days']) + (' day' if x['days'] == 1 else ' days')}"
            else:
                head = "Where you stand today"
            mins = sum(s["minutes"] for s in sessions)
            sub = (f"{weak_total} topic(s) to work on across {len(ALL)} course(s). " if weak_total else "No weak topics found so far. ")
            if sessions:
                sub += f"Today's plan: {len(sessions)} session(s), about {mins} min."
            elif today_row and today_row["off"]:
                sub += "Today is a day off."
            else:
                sub += "Nothing is planned for today." if cards else "Enter your exam dates to get a daily plan."
            with st.container(key="hero"):
                h_l, h_r = st.columns([3, 2])
                with h_l:
                    st.markdown(f'<div class="hero-hi">{greet}</div><div class="hero-h">{html.escape(head)}</div><div class="hero-s">{html.escape(sub)}</div>', unsafe_allow_html=True)
                    st.button("Open today's plan", type="primary", on_click=goto, args=("My Learning Path",), key="hero_plan")
                with h_r:
                    st.markdown(ring_svg(overall, 150, "Overall mastery"), unsafe_allow_html=True)

            # ---- per-course cards
            st.markdown('<div class="sec-h">Your courses</div>', unsafe_allow_html=True)
            tints = [("#E3F4EA", "#0F6B3F"), ("#E1EEF8", "#1264A3"), ("#ECE6FA", "#5B3FD1")]
            kcols = st.columns(3)
            for i, (n, c) in enumerate(ALL.items()):
                e_ = ests[n]
                cm_ = mastery.course_mastery(c, e_)
                weak_n = sum(1 for e in e_.values() if e["level"] != "none" and e["mean"] < 0.70)
                unchecked = sum(1 for e in e_.values() if e["level"] == "none")
                papers = sum(1 for a_ in breakdown.assessments(c) if a_["graded"])
                bg, fg = tints[i % 3]
                with kcols[i % 3]:
                    with st.container(key=f"kpi_card_{i}"):
                        st.markdown(
                            f'<div class="kpi-top"><div class="tile" style="background:{bg};color:{fg}">{html.escape(initials(n))}</div>'
                            f'{ring_svg(cm_["mean"] if cm_["level"] != "none" else None, 64)}</div>'
                            f'<div class="kpi-name">{html.escape(short_name(n))}</div>'
                            f'<div class="kpi-num">{weak_n}<span> to work on</span></div>'
                            f'<div class="kpi-sub">{len(c["concepts"])} topics · {unchecked} not checked · {papers} graded</div>',
                            unsafe_allow_html=True)
                        st.button("Open", key=f"kpi_{n}", on_click=goto, args=("Learning Analysis",), kwargs={"focus_course": n}, width="stretch")

            # ---- continue studying
            st.markdown('<div class="sec-h">Continue studying</div>', unsafe_allow_html=True)
            if today_row and today_row["off"]:
                st.info("Today is marked as a day off. Your plan has moved to the other days.")
            elif not sessions:
                st.caption("Nothing planned for today." if cards else "Nothing planned yet. Enter your exam dates on My Learning Path.")
            else:
                fcols = st.columns(3)
                for i, s_ in enumerate(sessions[:6]):
                    with fcols[i % 3]:
                        with st.container(key=f"focus_{i}"):
                            st.markdown(f'<div class="f-min">{s_["minutes"]} min</div><div class="f-name">{html.escape(s_["name"])}</div>'
                                        f'<div class="f-course">{html.escape(short_name(s_["course"]))}</div>', unsafe_allow_html=True)
                            st.caption(s_["reason"])
                            ol = open_line(s_)
                            if ol:
                                st.markdown(ol.replace("  \n", ""))

            # ---- daily check-in (wide card under the plan)
            hb = dashboard.habits(ps_)
            st.markdown('<div class="sec-h">Daily check-in</div>', unsafe_allow_html=True)
            with st.container(key="quest"):
                qa, qb = st.columns([2, 5], gap="large")
                with qa:
                    lg_ = ps_["log"].get(dt.date.today().isoformat())
                    st.markdown(f'<div class="q-big">{hb["streak"]}<span> day streak</span></div>', unsafe_allow_html=True)
                    if lg_:
                        st.success(f"Today: {lg_.get('minutes', 0)} min studied.")
                    else:
                        st.caption("You haven't checked in today.")
                    st.progress(min(hb["days_checked"] / 7, 1.0), text=f"{hb['days_checked']} of the last 7 days checked in")
                with qb:
                    msg_ = st.session_state.pop("checkin_msg", None)
                    daily_checkin(ps_, msg_)

        with side_col:
            # ---- exams as events
            with st.container(key="events"):
                st.markdown('<div class="card-h">Exams</div>', unsafe_allow_html=True)
                today_ = dt.date.today()
                exam_days = {x["date"]: x for x in cards}
                import calendar as _cal
                first = today_.replace(day=1)
                cells = "".join(f"<i>{w}</i>" for w in "MTWTFSS")
                cells += "<span></span>" * first.weekday()
                for dn in range(1, _cal.monthrange(today_.year, today_.month)[1] + 1):
                    d_ = first.replace(day=dn)
                    cls = ("exam " if d_ in exam_days else "") + ("today" if d_ == today_ else "") + (" past" if d_ < today_ else "")
                    cells += f'<span class="{cls.strip()}">{dn}</span>'
                st.markdown(f'<div class="cal-m">{today_:%B %Y}</div><div class="cal">{cells}</div>', unsafe_allow_html=True)
                if not cards:
                    st.caption("No exam dates set. Add them on My Learning Path.")
                for x in cards[:5]:
                    col = {"On track": "#0F6B3F", "Needs work": "#9A4A00", "Behind": "#B4173F"}.get(x["verdict"], "#5E5D60")
                    when = "Today" if x["days"] == 0 else f"{x['days']} day" + ("" if x["days"] == 1 else "s")
                    st.markdown(f'<div class="ev"><div class="ev-d">{when}</div><div><div class="ev-n">{html.escape(short_name(x["course"]))}</div>'
                                f'<div class="ev-s" style="color:{col}">{x["verdict"]} · {x["date"]:%a %d %b}</div></div></div>', unsafe_allow_html=True)

        st.markdown('<div class="sec-h" style="margin-top:28px">Details</div>', unsafe_allow_html=True)
        # ---- grade outlook
        st.subheader("Grade outlook")
        st.caption("Where each course's final grade is heading, from the marks you already have and how well you know the topics. "
                   "The range shows how unsure that guess is.")
        for n, c in ALL.items():
            o = dashboard.grade_outlook(c, ests[n])
            with st.container(border=True):
                l_, m_, r_ = st.columns([2, 2, 4])
                l_.markdown(f"**{n}**")
                l_.caption(f"Your target: {o['target']:.0%}")
                if "projected" in o:
                    m_.metric("Likely final grade", f"{o['projected']:.0%}")
                    m_.caption(f"could be {o['range'][0]:.0%} to {o['range'][1]:.0%}")
                else:
                    m_.caption("Not enough data yet. Link some marks or take a check on a topic.")
                col = {"On track": "green", "Within reach": "orange", "Behind": "red"}.get(o["verdict"], "gray")
                r_.markdown(f":{col}[**{o['verdict']}**]")
                if "needed" in o:
                    if o["needed"] <= 0:
                        r_.caption("You have already secured your target.")
                    elif o["needed"] > 1:
                        r_.caption(f"Your target needs more than 100% on the remaining {o['remaining']:.0f}% of marks, so it is out of reach. Try a lower target.")
                    else:
                        r_.caption(f"To reach it you need about {o['needed']:.0%} on the remaining {o['remaining']:.0f}% of marks "
                                   f"(quizzes, assignments and exams still to be graded).")
                else:
                    r_.caption("Everything is graded, so this is your final result.")
        with st.expander("What if I aim for a different grade?"):
            cn = st.selectbox("Course", list(ALL), key="whatif_course")
            tg = st.slider("Target grade (%)", 50, 100, int(round(ALL[cn]["settings"].get("target", 0.8) * 100)), step=1, key="whatif_target")
            w = dashboard.grade_outlook(ALL[cn], ests[cn], tg / 100)
            if "needed" not in w:
                st.write("Everything is graded already.")
            elif w["needed"] <= 0:
                st.success(f"{tg}% is already secured.")
            elif w["needed"] > 1:
                st.error(f"{tg}% is out of reach: it needs more than 100% on the remaining marks.")
            else:
                st.info(f"For {tg}% you need about **{w['needed']:.0%}** on the remaining {w['remaining']:.0f}% of marks.")

        # ---- what to fix first
        st.subheader("Fix these first")
        st.caption("Weak topics that hold back other weak topics. Fixing one of these helps the topics that depend on it.")
        ff = dashboard.fix_first(ALL, ests)
        if not ff:
            st.caption("No weak topics found yet. This list fills in as marks and check answers come in.")
        else:
            lines = ["| Topic | Course | Now | Helps |", "|---|---|---|---|"]
            for r in ff:
                link = f"?topic={r['cid']}&course={quote(slug(r['course']))}&page=Dashboard"
                helps = (f"{r['unlocks']} other topic(s): " + ", ".join(r["affected"])) if r["unlocks"] else "stands alone"
                lines.append(f"| [{r['topic']}]({link}) | {r['course']} | {r['mean']:.0%} ({TRUST[r['confidence']]}) | {helps} |")
            st.markdown("\n".join(lines))

        # ---- topic map
        st.subheader("Topic map")
        st.caption("Every topic, coloured by how well you know it. Click one to open it.")
        st.markdown('<span style="font-size:.82rem">' + " ".join(
            f'<span style="display:inline-block;padding:2px 9px;border-radius:999px;background:{dashboard.LEVEL_COLOR[k]}">{lab}</span>'
            for k, lab in [("strong", "Strong"), ("prof", "Proficient"), ("dev", "Developing"), ("weak", "Weak"), ("none", "No data yet")])
            + "</span>", unsafe_allow_html=True)
        for n, c in ALL.items():
            tm = dashboard.topic_map(c, ests[n])
            if tm:
                order = {"weak": 0, "dev": 1, "prof": 2, "strong": 3, "none": 4}
                st.markdown(f"**{n}**", help="Sorted from weakest to strongest.")
                st.markdown("".join(topic_chip(n, t) for t in sorted(tm, key=lambda t: (order[t["level"]], t["mean"]))), unsafe_allow_html=True)

        st.subheader("Your courses, highest risk first")
        st.caption("Marks at risk = weight still to be graded × (1 − mastery), in grade percentage points.")
        st.dataframe(df, hide_index=True, width="stretch",
                     column_config={"Mastery": st.column_config.ProgressColumn("Mastery", min_value=0, max_value=100, format="%d%%")})
        st.subheader("Mastery over time")
        series, left_out = {}, []
        for n, c in ALL.items():
            if mastery.course_mastery(c, ests[n])["level"] == "none":
                left_out.append(n)
                continue
            for t, m in mastery.history(c):
                series.setdefault(n, {})[dt.date.fromtimestamp(t)] = m * 100
        if series:
            st.line_chart(pd.DataFrame(series).sort_index().ffill(), y_label="Mastery %")
        else:
            st.caption("The chart appears once you have graded work or diagnostic answers.")
        if left_out:
            st.caption("Not shown, because none of its marks or quiz answers is linked to a topic yet: " + "; ".join(left_out) + ". "
                       "Take a check on one of its topics, or add slides that cover its quizzes.")

        # ---- study habits
        ps_ = load_plan_settings()
        hb = dashboard.habits(ps_)
        st.subheader("Your study habits, last 7 days")
        if not hb["days_checked"]:
            st.caption("Check in after you study (the box under Today's focus) and your hours, how closely you followed the plan, and anything extra show up here.")
        else:
            h1, h2, h3, h4 = st.columns(4)
            h1.metric("Days checked in", f"{hb['days_checked']} of 7")
            h2.metric("Hours studied", f"{hb['studied'] / 60:.1f} h", f"{(hb['studied'] - hb['planned']) / 60:+.1f} h vs plan" if hb["planned"] else None)
            h3.metric("Plan followed", f"{hb['followed']:.0%}" if hb["followed"] is not None else "–")
            h4.metric("Day streak", hb["streak"])
            chart = pd.DataFrame({"Planned (h)": [r["planned"] / 60 for r in hb["rows"]],
                                  "Studied (h)": [(r["studied"] or 0) / 60 for r in hb["rows"]]},
                                 index=[dt.date.fromisoformat(r["date"]).strftime("%a %d") for r in hb["rows"]])
            st.bar_chart(chart)
            extras = []
            for r in hb["rows"]:
                lg = ps_["log"].get(r["date"], {})
                if lg.get("other") or lg.get("other_note"):
                    what = [topic_label(k) for k in lg.get("other", [])] + ([lg["other_note"]] if lg.get("other_note") else [])
                    extras.append(f"**{dt.date.fromisoformat(r['date']):%a %d %b}:** " + "; ".join(what))
            if extras:
                st.markdown("**Beyond the plan**  \n" + "  \n".join(extras))

# ------------------------------------------------------------------ My Courses
elif page == "My Courses":
    st.title("My courses and materials")
    top = st.columns([2, 2, 3])
    with top[0]:
        new = st.text_input("Add a course", placeholder="e.g. Machine Learning")
        if st.button("Create course") and new.strip():
            gone = pipeline.remove_samples(store)   # your own course replaces the demo courses
            store.save(new_course(new.strip()))
            st.session_state["focus_course"] = new.strip()
            if gone:
                st.session_state["sync_msg"] = "The sample courses were removed, so they do not mix with your own."
            st.rerun()
    with top[1]:
        st.write("")
        st.write("")
        names_now = store.list_courses()
        has_real = any(not pipeline.is_sample(n) for n in names_now)
        has_sample = any(pipeline.is_sample(n) for n in names_now)
        if has_sample:
            if has_real:
                st.caption("Your own courses are mixed with the sample courses.")
            if st.button("Remove the sample courses"):
                pipeline.remove_samples(store)
                st.session_state.pop("focus_course", None)
                st.rerun()
        elif has_real:
            st.caption("The sample courses are only for trying the app. They are not offered while you have your own courses.")
        elif st.button("Load the 3 sample courses"):
            with st.spinner("Building the sample courses (slides, PDFs, HTML pages, a notebook and graded work)…"):
                pipeline.load_all_samples(store, MATERIALS / "_sample_files", llm)
            st.session_state["focus_course"] = "Machine Learning (sample)"
            st.rerun()
    with top[2]:
        st.write("")
        st.write("")
        st.caption(f"Tip: put each course in its own folder under `{MATERIALS}` and press the button below to import them all.")
        if st.button("Import course folders from the materials folder"):
            made = 0
            for sub in sorted(p for p in MATERIALS.iterdir() if p.is_dir() and not p.name.startswith("_")) if MATERIALS.exists() else []:
                c = store.load(sub.name)
                files = [f for f in sorted(sub.rglob("*")) if f.suffix.lower() in ingest.ALL_EXT]
                rep = pipeline.add_files(c, files, llm)
                c.setdefault("pending", []).extend({"name": d["name"], "units": d["units"]} for d in rep["assessments"])
                store.save(c)
                made += 1
            st.success(f"Imported {made} course folder(s).") if made else st.warning("No course folders found.")
            st.rerun()

    with st.expander("Connect Google Classroom", expanded=not store.list_courses()):
        if not classroom.is_configured():
            st.info("One-time setup needed: follow SETUP_GOOGLE.md (about 10 minutes) and save the file it tells you to create as `credentials.json` in the LearnGap folder.")
        elif not classroom.is_connected():
            st.caption("This opens Google's own sign-in page in your browser. LearnGap only gets read-only access, and the sign-in token stays on this computer.")
            if st.button("Connect Google Classroom", type="primary"):
                try:
                    with st.spinner("Waiting for you to finish signing in in the browser window…"):
                        classroom.connect()
                    st.rerun()
                except Exception as e:
                    st.error(f"Could not connect: {e}")
        else:
            try:
                cr_api, drive_api = classroom.services()
                if "gc_courses" not in st.session_state:
                    st.session_state["gc_courses"] = classroom.list_courses(cr_api)
                gc = st.session_state["gc_courses"]
                label = lambda c: c["name"] + (f" ({c['section']})" if c["section"] else "")
                chosen = st.multiselect("Classroom courses to sync (each becomes its own separate course here)", gc, format_func=label)
                c1, c2 = st.columns(2)
                if c1.button("Sync selected courses", disabled=not chosen, type="primary"):
                    for g in chosen:
                        linked = next((n for n in store.list_courses() if store.load(n).get("classroom", {}).get("course_id") == g["id"]), None)
                        nm = linked or label(g)
                        if not linked and nm in store.list_courses():
                            nm = f"{nm} [{g['id'][-4:]}]"
                        c = store.load(nm) if linked else new_course(nm)
                        with st.spinner(f"Syncing {nm}…"):
                            res = classroom.sync_course(cr_api, drive_api, g["id"], MATERIALS / slug(nm),
                                                        c.get("classroom", {}).get("seen"))
                            out = pipeline.apply_classroom_sync(c, {"course_id": g["id"], "name": g["name"]}, res, llm)
                        store.save(c)
                        st.success(f"{nm}: {out['slides']} slides/pages, {out['grades']} graded items ({out['new_grades']} new).")
                        if out["skipped"]:
                            with st.expander(f"{len(out['skipped'])} item(s) in {nm} could not be imported"):
                                st.dataframe(pd.DataFrame(out["skipped"]), hide_index=True, width="stretch")
                        if not c["components"]:
                            st.info(f"Set the grading weights for {nm} in its Grading setup tab so imported marks count.")
                    if pipeline.remove_samples(store):
                        st.info("The sample courses were removed, so they do not mix with your synced courses. The lists update on your next click.")
                        st.session_state.pop("focus_course", None)
                if c2.button("Disconnect Google"):
                    classroom.disconnect()
                    st.session_state.pop("gc_courses", None)
                    st.rerun()
            except Exception as e:
                st.error(f"Google Classroom problem: {e}")
                if st.button("Reset Google connection"):
                    classroom.disconnect()
                    st.session_state.pop("gc_courses", None)
                    st.rerun()

    course = pick_course()
    if course:
        name = course["name"]
        tabs = st.tabs(["Files", "Grading setup", "Enter marks", "Concepts"])

        with tabs[0]:
            with st.expander("Course files", expanded=True):
                ups = st.file_uploader("Drop slides, notes, quizzes and assignments (PDF, PowerPoint, Word, text, scans)",
                                       accept_multiple_files=True, type=sorted(e.lstrip(".") for e in ingest.ALL_EXT))
                if ups and st.button("Process these files", type="primary"):
                    folder = MATERIALS / slug(name)
                    folder.mkdir(parents=True, exist_ok=True)
                    paths = []
                    for u in ups:
                        p = folder / u.name
                        p.write_bytes(u.getbuffer())
                        paths.append(p)
                    with st.spinner("Reading files and finding concepts…"):
                        rep = pipeline.add_files(course, paths, llm)
                    course.setdefault("pending", []).extend({"name": d["name"], "units": d["units"], "path": d.get("path")} for d in rep["assessments"])
                    store.save(course)
                    st.success(f"Added {rep['slides']} slides/pages. " + (f"Found {rep['structure']['concepts']} concepts. " if "structure" in rep else "")
                               + (f"{len(rep['assessments'])} assessment(s) are waiting for marks." if rep["assessments"] else ""))
                    if rep.get("saved_bytes", 0) > 100_000:
                        st.info(f"Heavy files were compressed first, saving {rep['saved_bytes'] / 1e6:.1f} MB.")
                    if rep["scanned"]:
                        st.warning("Some pages looked scanned: " + ", ".join(rep["scanned"]) +
                                   ". Connect Gemini (GEMINI_API_KEY) so scans can be read, then review the extracted text.")
                if course["docs"]:
                    rows = ["| File | Type | Status |", "| --- | --- | --- |"]
                    for d in course["docs"]:
                        label = d["name"].replace("|", "\\|").replace("[", "(").replace("]", ")")
                        url = file_link(course, d["name"])
                        cell = f"[{label}]({url})" if url else label  # a link opens the original file in a new tab
                        status = "Ignored" if d.get("ignored") else ("Read" if d.get("n_chunks", 0) > 0 else "Needs reading")
                        rows.append(f"| {cell} | {d['kind']} | {status} |")
                    st.markdown("\n".join(rows))
                    st.caption("Click a file name to open the original in a new tab.")
                    with st.expander("Advanced: pieces per file"):
                        st.caption("A piece is a short passage cut from a file so it can be searched. A file with 0 pieces has no readable text yet.")
                        st.dataframe(pd.DataFrame([{"File": d["name"], "Pieces": d.get("n_chunks", 0)} for d in course["docs"]]),
                                     hide_index=True, width="stretch")
                    empty = [d["name"] for d in course["docs"] if d.get("n_chunks", 0) == 0 and not d.get("ignored")]
                    skipped_docs = [d["name"] for d in course["docs"] if d.get("ignored")]
                    if empty:
                        st.warning(f"{len(empty)} file(s) have no readable text yet: " + ", ".join(empty)
                                   + ". They are probably scans or images. If the AI is connected, read them again.")
                        def _ignore_now(course=course, key=f"ign_{name}"):
                            for d in course["docs"]:
                                if d["name"] in st.session_state.get(key, []):
                                    d["ignored"] = True
                            store.save(course)
                            st.session_state[key] = []
                        st.multiselect("Ignore these files for now (saved as soon as you pick them; they stay in the list but are not read)",
                                       empty, key=f"ign_{name}", placeholder="Choose files to skip", on_change=_ignore_now)
                        if st.button("Read these files again", disabled=not llm.online):
                            with st.spinner("Reading scans with Gemini…"):
                                res = pipeline.reread_empty(course, lambda d: files.find_file(course, d, MATERIALS), llm)
                            store.save(course)
                            msg = []
                            if res["fixed"]:
                                msg.append("Now readable: " + ", ".join(res["fixed"]))
                            if res["still_empty"]:
                                msg.append("Still no text: " + ", ".join(res["still_empty"]))
                            if res["missing"]:
                                msg.append("Original not found on this computer: " + ", ".join(res["missing"]))
                            st.session_state["reread_msg"] = " | ".join(msg) or "Nothing to do."
                            st.rerun()
                    if st.session_state.get("reread_msg"):
                        st.info(st.session_state.pop("reread_msg"))
                    if skipped_docs:
                        def _unignore_now(course=course, key=f"unign_{name}"):
                            for d in course["docs"]:
                                if d["name"] in st.session_state.get(key, []):
                                    d.pop("ignored", None)
                            store.save(course)
                            st.session_state[key] = []
                        st.multiselect(f"Ignored files ({len(skipped_docs)}): pick any to read again", skipped_docs,
                                       key=f"unign_{name}", placeholder="Ignored, not read", on_change=_unignore_now)
                    with st.expander("Remove a file from this course"):
                        st.caption("Use this for a file you deleted or do not want here. Your marks and quiz answers are kept. "
                                   "If the file had readable text, the topics are rebuilt without it, so topic renames are lost.")
                        rm_pick = st.selectbox("File to remove", [d["name"] for d in course["docs"]], index=None,
                                               key=f"rmdoc_{name}", placeholder="Choose a file")
                        if rm_pick and st.button(f"Remove {rm_pick}", key=f"rmdoc_go_{name}"):
                            res = pipeline.remove_doc(course, rm_pick, llm)
                            store.save(course)
                            st.session_state["reread_msg"] = f"Removed {rm_pick}" + (f" and its {res['removed_pieces']} pieces." if res["removed_pieces"] else ".")
                            st.rerun()
                    st.markdown("**Download your files**")
                    dl1, dl2 = st.columns([3, 2])
                    pick = dl1.selectbox("File", [d["name"] for d in course["docs"]], key=f"dl_pick_{name}", label_visibility="collapsed")
                    found = files.find_file(course, next(d for d in course["docs"] if d["name"] == pick), MATERIALS)
                    if found:
                        dl1.download_button(f"Download {pick}", data=found.read_bytes(), file_name=found.name, key=f"dl_one_{name}")
                    else:
                        dl1.caption("The original of this file is not stored on this computer.")
                    if dl2.button("Prepare a zip of all files", key=f"zip_{name}"):
                        st.session_state[f"zipdata_{name}"] = files.zip_course_files(course, MATERIALS)
                    if f"zipdata_{name}" in st.session_state:
                        data, n_in, missing = st.session_state[f"zipdata_{name}"]
                        dl2.download_button(f"Download zip ({n_in} files)", data=data, file_name=f"{slug(name)}-files.zip", key=f"dl_zip_{name}")
                        if missing:
                            dl2.caption(f"Not found on this computer: {len(missing)} file(s).")
                else:
                    st.caption("No files yet.")

        with tabs[1]:
            st.caption("From your course outline: components, their weight in the final grade, and how many there are in total.")
            comp_df = pd.DataFrame(course["components"] or [{"name": "Quizzes", "weight": 10.0, "n_total": 4, "is_final": False},
                                                              {"name": "Assignments", "weight": 20.0, "n_total": 3, "is_final": False},
                                                              {"name": "Midterm", "weight": 30.0, "n_total": 1, "is_final": False},
                                                              {"name": "Final exam", "weight": 40.0, "n_total": 1, "is_final": True}])
            if st.button("Fill from my course outline", key=f"fillout_{name}",
                         help="Reads the 'Grading Breakup' table from the course outline you uploaded."):
                found = outline.parse_grading(course)
                if found:
                    course["components"] = found
                    pipeline.reassign_components(course)
                    store.save(course)
                    st.session_state[f"comp_ver_{name}"] = st.session_state.get(f"comp_ver_{name}", 0) + 1
                    st.session_state["outline_msg"] = ("Filled from your course outline: "
                        + ", ".join(f"{c['name']} {c['weight']:g}%" for c in found)
                        + ". Please check the counts (n_total), because outlines do not always state them.")
                else:
                    st.session_state["outline_msg"] = "No 'Grading Breakup' table found. Upload the course outline in the Files tab, or fill the table by hand."
                st.rerun()
            if st.session_state.get("outline_msg"):
                st.info(st.session_state.pop("outline_msg"))
            edited = st.data_editor(comp_df, num_rows="dynamic", hide_index=True, width="stretch",
                                    key=f"comp_{name}_{st.session_state.get(f'comp_ver_{name}', 0)}")
            new_comps = []
            for _, r in edited.dropna(subset=["name"]).iterrows():
                try:
                    new_comps.append({"name": str(r["name"]).strip(), "weight": float(r["weight"]), "n_total": max(1, int(r["n_total"])),
                                      "is_final": bool(r.get("is_final", "final" in str(r["name"]).lower()))})
                except (TypeError, ValueError):
                    pass   # a half-typed row is ignored until it is complete
            new_comps = [c for c in new_comps if c["name"]]
            new_target = st.session_state.get(f"tgt_{name}", int(course["settings"].get("target", 0.8) * 100)) / 100
            shown = course["components"] or [{"name": str(r["name"]), "weight": float(r["weight"]), "n_total": int(r["n_total"]), "is_final": bool(r["is_final"])}
                                             for _, r in comp_df.iterrows()]   # the starter table is not saved until the student changes it
            if new_comps and (new_comps != shown or abs(new_target - course["settings"].get("target", 0.8)) > 1e-9):
                course["components"] = new_comps
                course["settings"]["target"] = new_target
                pipeline.reassign_components(course)
                store.save(course)   # saved as soon as something changes, so nobody has to remember a Save button
                st.toast("Grading setup saved.")
            st.caption("Changes here are saved automatically.")
            tot_w = sum(c["weight"] for c in course["components"])
            if course["components"] and abs(tot_w - 100) > 0.01:
                st.warning(f"The weights add up to {tot_w:g}%, not 100%. The grade outlook will be off until they do.")
            if course["components"]:
                o = planner.outlook(course)
                s = o["standing"]
                tgt = st.slider("The grade I am aiming for in this course", 50, 100, int(course["settings"].get("target", 0.8) * 100), key=f"tgt_{name}",
                                help="Only used for the 'Needed on the rest' number below, which says what average you need on the remaining work to reach it. "
                                     "It does not change your marks, your weak areas or your study plan.")
                c1, c2, c3 = st.columns(3)
                c1.metric("Standing on graded work", pct(s["percent_so_far"]))
                if "needed_on_remaining" in o:
                    need = o["needed_on_remaining"]
                    c2.metric(f"Needed on the rest for {tgt}%", "Not reachable" if need > 1 else pct(max(need, 0)))
                    c3.metric("Projected overall (from mastery)", pct(o["projected_overall"]),
                              help=f"Likely {pct(o['projected_range'][0])} to {pct(o['projected_range'][1])}")
                st.dataframe(pd.DataFrame([{"Component": r["name"], "Weight %": r["weight"], "Graded": f"{r['n_graded']} of {r['n_total']}",
                                            "Average": pct(r["avg"]), "Weighted so far": round(r["earned"], 1)} for r in s["rows"]]),
                             hide_index=True, width="stretch")
            rows_b = breakdown.assessments(course)
            st.markdown("**Marks breakdown**")
            if not rows_b:
                st.caption("No marks yet. Add one below, import a CSV, or sync Classroom.")
            if rows_b:
                st.caption("Each quiz, assignment and exam with the marks you secured. Questions without a mark yet are not counted.")
                st.dataframe(pd.DataFrame([{"Component": a["component"], "Assessment": a["name"],
                                            "Marks secured": round(a["earned"], 2) if a["graded"] else None,
                                            "Out of": round(a["max"], 2) if a["graded"] else None,
                                            "Percent": pct(a["percent"]) if a["percent"] is not None else "Not graded",
                                            "Questions": a["n_questions"]} for a in rows_b]),
                             hide_index=True, width="stretch")
                pick_a = st.selectbox("See and edit the questions of", [f"{a['component']}: {a['name']}" for a in rows_b], key=f"bd_{name}")
                chosen = next(a for a in rows_b if f"{a['component']}: {a['name']}" == pick_a)
                st.caption("Click a mark to change it, then press Save. Leave it empty if the paper is not returned yet.")
                qdf = pd.DataFrame([{"id": q["id"], "Question": q["question"], "Marks secured": q["earned"], "Out of": q["max"]}
                                    for q in chosen["questions"]])
                edited = st.data_editor(qdf, hide_index=True, width="stretch", disabled=["Question"], column_config={"id": None},
                                        key=f"bded_{name}_{pick_a}")
                cs, cr = st.columns(2)
                if cs.button("Save these marks", key=f"bdsave_{name}", type="primary"):
                    try:
                        n = breakdown.update_marks(course, [{"id": r["id"], "earned": None if pd.isna(r["Marks secured"]) else r["Marks secured"],
                                                             "max": r["Out of"]} for _, r in edited.iterrows()])
                        store.save(course)
                        now = next((a for a in breakdown.assessments(course) if a["component"] == chosen["component"] and a["name"] == chosen["name"]), None)
                        tot = f"{now['earned']:g} out of {now['max']:g}" if now and now["graded"] else "not graded yet"
                        st.session_state["bd_msg"] = (f"Saved. {chosen['name']} is now {tot}." if n else
                                                      f"These marks were already saved, so there was nothing to change. {chosen['name']} is {tot}. "
                                                      "To change a mark, click it, type the new number and press Enter, then press Save.")
                        st.rerun()
                    except ValueError as e:
                        st.error(str(e))
                if cr.button("Remove this assessment", key=f"bdrm_{name}"):
                    n = breakdown.remove_assessment(course, chosen["component"], chosen["name"])
                    store.save(course)
                    st.session_state["bd_msg"] = f"Removed {n} entr{'y' if n == 1 else 'ies'}. A Classroom item comes back at the next sync."
                    st.rerun()
            with st.expander("Add a mark yourself (for example a midterm you saw at the paper review)"):
                comps_m = [c["name"] for c in course["components"]] or ["Other"]
                m1, m2 = st.columns(2)
                m_comp = m1.selectbox("Counts toward", comps_m, key=f"mcomp_{name}")
                m_name = m2.text_input("Name", placeholder="Midterm", key=f"mname_{name}")
                m3, m4 = st.columns(2)
                m_earn = m3.number_input("Marks secured", min_value=0.0, step=0.5, key=f"mearn_{name}")
                m_max = m4.number_input("Out of", min_value=0.0, value=100.0, step=0.5, key=f"mmax_{name}")
                m_topics = st.text_input("Topics it covered (optional, helps the weak-area analysis)", key=f"mtop_{name}")
                if st.button("Add this mark", key=f"madd_{name}", type="primary"):
                    try:
                        breakdown.add_manual(course, m_comp, m_name, m_earn, m_max, m_topics)
                        store.save(course)
                        st.session_state["bd_msg"] = f"Added {m_name.strip()}: {m_earn:g} out of {m_max:g}."
                        st.rerun()
                    except ValueError as e:
                        st.error(str(e))
            if st.session_state.get("bd_msg"):
                st.success(st.session_state.pop("bd_msg"))

        with tabs[2]:
            saved_scans = course.get("scans", {})
            if saved_scans:
                with st.expander(f"Scanned papers you saved ({len(saved_scans)})"):
                    for an, fn in saved_scans.items():
                        u_ = scan_link(course, fn)
                        st.markdown(f"- [{an}]({u_})" if u_ else f"- {an} (the scan file is no longer on this computer)")
            st.markdown("**Add a graded paper**")
            st.caption("Upload a photo or scan of a quiz, assignment or exam that was marked on campus. I read which course and quiz it is "
                       "and the marks on each question. Nothing is saved until you have checked it.")
            scans = st.file_uploader("Scanned papers (PDF, JPG or PNG)", type=["pdf", "jpg", "jpeg", "png"], accept_multiple_files=True,
                                     key=f"scanup_{name}_{st.session_state.get('scan_ver', 0)}")
            if scans and st.button("Read these papers", key=f"scanread_{name}", type="primary"):
                folder = config.data_dir() / "scans"
                folder.mkdir(exist_ok=True)
                names_all = list(ALL.keys())
                drafts = st.session_state.setdefault("scan_drafts", [])
                with st.spinner(f"Reading {len(scans)} paper(s)…"):
                    for f in scans:
                        dest = folder / f.name
                        dest.write_bytes(f.getvalue())
                        d = scan_marks.read_paper(dest, llm, names_all)
                        d["course"] = d["course"] or name
                        drafts.append(d)
                st.session_state["scan_ver"] = st.session_state.get("scan_ver", 0) + 1
                st.rerun()
            if not getattr(llm, "online", False):
                st.caption("Gemini is not connected, so I cannot read the paper for you. You can still type the marks in below.")
            drafts = st.session_state.get("scan_drafts", [])
            for di, d in enumerate(list(drafts)):
                with st.container(border=True):
                    st.markdown(f"**{d['file']}**")
                    for u in d["unsure"]:
                        st.warning(u)
                    if d["read_by_ai"] and not d["unsure"]:
                        st.caption("Read by the AI. Please check each mark against the paper before saving.")
                    c1, c2, c3 = st.columns(3)
                    all_names = list(ALL.keys())
                    d["course"] = c1.selectbox("Course", all_names, index=all_names.index(d["course"]) if d["course"] in all_names else (all_names.index(name) if name in all_names else 0), key=f"dc{di}")
                    d["assessment"] = c2.text_input("Which quiz or exam", d["assessment"], key=f"dn{di}")
                    target = ALL[d["course"]]
                    comps_d = [c["name"] for c in target["components"]] or ["Other"]
                    g = pipeline.component_for(target, d["assessment"])
                    comp_d = c3.selectbox("Counts toward", comps_d, index=comps_d.index(g) if g in comps_d else 0, key=f"dk{di}")
                    qdf = pd.DataFrame(d["questions"] or [{"label": "Total", "earned": None, "max": None, "topic": ""}])
                    qdf = qdf.rename(columns={"label": "Question", "earned": "Marks secured", "max": "Out of", "topic": "Topic tested"})
                    ed = st.data_editor(qdf, hide_index=True, width="stretch", num_rows="dynamic", key=f"dq{di}")
                    qs_d = [{"label": str(r["Question"] or f"Q{i + 1}"), "earned": None if pd.isna(r["Marks secured"]) else float(r["Marks secured"]),
                             "max": None if pd.isna(r["Out of"]) else float(r["Out of"]), "topic": "" if pd.isna(r["Topic tested"]) else str(r["Topic tested"])}
                            for i, (_, r) in enumerate(ed.iterrows())]
                    got = sum(q["earned"] or 0 for q in qs_d)
                    tot = sum(q["max"] or 0 for q in qs_d if q["earned"] is not None)
                    st.caption(f"Total: {got:g} out of {tot:g}")
                    b1, b2 = st.columns(2)
                    if b1.button(f"Save to {d['course'].split(' - ')[-1][:30]}", key=f"dsave{di}", type="primary"):
                        try:
                            res = scan_marks.save_paper(target, d["assessment"], comp_d, qs_d)
                            if d.get("file") and (config.data_dir() / "scans" / d["file"]).exists():
                                target.setdefault("scans", {})[d["assessment"].strip()] = d["file"]
                            store.save(target)
                            drafts.pop(di)
                            msg = f"Saved {d['assessment']} to {d['course']}: {got:g} out of {tot:g}."
                            st.session_state["scan_msg"] = msg + (" It replaces the total that Classroom had for it." if res["replaced"] else "")
                            st.rerun()
                        except ValueError as e:
                            st.error(str(e))
                    if b2.button("Discard", key=f"ddel{di}"):
                        drafts.pop(di)
                        st.rerun()
            if st.session_state.get("scan_msg"):
                st.success(st.session_state.pop("scan_msg"))
            pend = course.get("pending", [])
            if not pend:
                st.caption("Quizzes, assignments and exams you upload appear here so you can enter your marks.")
            for pi, doc in enumerate(list(pend)):
                qs = ingest.parse_questions(doc)
                st.markdown(f"**{doc['name']}**")
                if not qs:
                    st.caption("Could not find numbered questions in this file. Enter the total mark below instead.")
                comps = [c["name"] for c in course["components"]] or ["Other"]
                guess = pipeline.component_for(course, doc["name"])
                comp = st.selectbox("Counts toward", comps, index=comps.index(guess) if guess in comps else 0, key=f"cmp{pi}")
                if doc.get("path") and Path(doc["path"]).suffix.lower() in (".png", ".jpg", ".jpeg", ".pdf"):
                    if st.button("Read marks from the handwriting (Gemini)", key=f"hw{pi}"):
                        with st.spinner("Reading the marks written on the paper…"):
                            doc["suggested"] = ingest.suggest_marks(doc["path"], llm)
                        store.save(course)
                        st.rerun()
                    if doc.get("suggested"):
                        st.warning("These marks were read from handwriting. Check each one against the paper before saving.")
                    elif not getattr(llm, "online", False):
                        st.caption("Connect Gemini to read handwritten marks automatically, or type them below.")
                sug = doc.get("suggested", {})
                df = pd.DataFrame([{"Question": q["label"], "Max marks": q["max_marks"], "Marks earned": sug.get(q["label"])} for q in qs])
                ed = st.data_editor(df, hide_index=True, width="stretch", key=f"marks{pi}") if qs else df
                total = st.number_input("Or total marks earned for the whole file (optional)", min_value=0.0, value=0.0, key=f"tot{pi}")
                cols = st.columns(2)
                if cols[0].button("Save marks", key=f"save{pi}", type="primary"):
                    marks = {r["Question"]: (None if pd.isna(r["Marks earned"]) else float(r["Marks earned"])) for _, r in ed.iterrows()} if qs else {}
                    if total > 0 and qs:
                        frac = total / sum(q["max_marks"] for q in qs)
                        marks = {q["label"]: frac * q["max_marks"] for q in qs}
                    n = pipeline.add_assessment(course, doc, comp, marks)
                    course["pending"].pop(pi)
                    store.save(course)
                    st.success(f"Saved {n} graded items.")
                    st.rerun()
                if cols[1].button("Skip this file", key=f"skip{pi}"):
                    course["pending"].pop(pi)
                    store.save(course)
                    st.rerun()

            with st.expander("Advanced: import many marks from a CSV file"):
                st.caption("Columns: Course, Quiz, Question, Topic tested, Marks, Out of. Only rows for this course are added, "
                           "and importing the same file again does not create duplicates.")
                csv_up = st.file_uploader("CSV file", type=["csv"], key=f"csv_{name}")
                if csv_up and st.button("Import marks", key=f"csvgo_{name}", type="primary"):
                    try:
                        res = marks_import.import_marks(course, marks_import.read_rows(csv_up.getvalue()))
                        store.save(course)
                        st.session_state["csv_msg"] = (f"Added {res['added']} graded item(s), updated {res['updated']}. "
                                                       f"{res['other_course']} row(s) belong to other courses"
                                                       + (f"; {res['skipped']} row(s) skipped (marks missing or above the maximum)." if res["skipped"] else "."))
                    except ValueError as e:
                        st.session_state["csv_msg"] = str(e)
                    st.rerun()
                if st.session_state.get("csv_msg"):
                    st.info(st.session_state.pop("csv_msg"))

        with tabs[3]:
            if not course["concepts"]:
                st.caption("Upload lecture slides to discover concepts.")
            else:
                st.caption(f"{len(course['concepts'])} concepts discovered from your slides. If this looks too coarse or too fine, choose a number and rebuild.")
                k = st.number_input("Number of concepts (0 = choose automatically)", 0, 60, 0, key="kconc")
                if st.button("Rebuild concepts"):
                    with st.spinner("Rebuilding and naming topics…"):
                        res = pipeline.rebuild_structure(course, llm, k=int(k) or None)
                    store.save(course)
                    if res.get("named"):
                        st.session_state["concept_msg"] = (f"Rebuilt: {res['concepts']} topics named by Gemini"
                                                           + (f", {res['dropped']} non-topic group(s) removed." if res["dropped"] else "."))
                    else:
                        why = res.get("ai_error") or ("no API key found" if not llm.online else "the model returned nothing usable")
                        st.session_state["concept_warn"] = f"Gemini could not name the topics ({why}). Names below are keyword-based."
                    st.rerun()
                if st.session_state.get("concept_warn"):
                    st.warning(st.session_state.pop("concept_warn"))
                if st.session_state.get("concept_msg"):
                    st.success(st.session_state.pop("concept_msg"))
                st.markdown("**Topics**")
                st.caption("Click a topic's name to open its page (it opens in a new tab). To rename or delete a topic, use the box under the table.")
                u = st.session_state.get("topic_undo")
                if u and u["course"] == name:
                    st.warning(f"Deleted: {', '.join(u['names'])}. Their slides are still searchable.")
                    st.button("Undo the deletion", key=f"undo_{name}", on_click=_undo_delete, type="primary")
                topic_table(course, mastery.estimate(course), [c["id"] for c in course["concepts"]], show_where=True)
                with st.expander("Rename or delete a topic"):
                    names_one = {c["id"]: c["name"] for c in course["concepts"]}
                    one = st.selectbox("Topic", list(names_one), format_func=names_one.get, index=None, placeholder="Choose a topic…", key=f"one_{name}")
                    if one:
                        rk = f"rn_{name}_{one}"
                        st.text_input("Name (saved as you type)", value=names_one[one], key=rk, on_change=_rename_topic, args=(name, one, rk))
                        sure = st.checkbox("Yes, delete this topic", key=f"sure_{name}_{one}", help="Its slides stay searchable. You can undo right after.")
                        st.button("Delete this topic", key=f"del_{name}_{one}", disabled=not sure, on_click=_delete_one, args=(name,))
                with st.expander("Advanced: delete several topics at once"):
                    names_all = {c["id"]: c["name"] for c in course["concepts"]}
                    many = st.multiselect("Topics to delete", list(names_all), format_func=names_all.get, key=f"many_{name}")
                    ok = st.checkbox(f"Yes, delete these {len(many)} topic(s)" if many else "Yes, delete the chosen topics", key=f"manysure_{name}",
                                     help="Their slides stay searchable. You can undo right after.")
                    st.button("Delete the chosen topics", key=f"manydel_{name}", disabled=not (many and ok), on_click=_delete_many, args=(name,))

# ------------------------------------------------------------------ Assessments
elif page == "Assessments":
    st.title("Diagnostic checks")
    course = pick_course()
    if course and not course["concepts"]:
        st.info("Upload lecture slides first so checks can be written from them.")
    elif course:
        est = mastery.estimate(course)
        nm = {c["id"]: c["name"] for c in course["concepts"]}
        order = sorted(est, key=lambda c: -(est[c]["hi"] - est[c]["lo"]) * (1.2 - est[c]["mean"]))
        pre = st.session_state.pop("quiz_concept", None)
        if pre in order:
            st.session_state["chk_topic"] = pre
        elif st.session_state.get("chk_topic") not in order:
            st.session_state["chk_topic"] = order[0]  # a keyed box keeps the chosen topic even when answering re-sorts the list
        cid = st.selectbox("Topic", order, key="chk_topic", format_func=lambda c: f"{nm[c]}  ({plain_status(est[c])})")
        kind = st.radio("Question type", ["Multiple choice", "Written (explain or solve)"], horizontal=True, key="chk_kind",
                        help="Written questions are modelled on your own slides and past exam questions, and are marked against a rubric.")
        if kind.startswith("Written"):
            written_check(course, cid, nm)
        else:
            n_q = st.slider("Number of questions", 3, 8, 5)
            key = f"quiz_{course['name']}_{cid}"
            if st.button("Start check", type="primary"):
                st.session_state[key] = quiz.generate_questions(course, cid, n_q, llm, seed=int(time.time()) % 1000)
                st.session_state.pop(key + "_rev", None)
                if not st.session_state[key]:
                    st.warning("No good questions could be written right now" + (f" ({llm.last_error})" if getattr(llm, "last_error", None) else "") +
                               ". The AI is needed for proper questions. Try again in a little while.")
            qs = st.session_state.get(key)
            rev = st.session_state.get(key + "_rev")
            if rev and not qs:
                quiz_review(rev)
            elif qs:
                st.caption("Written from your own slides. Choosing “I'm not sure” counts as weak evidence, not as a wrong answer.")
                if any(q.get("offline") for q in qs):
                    st.warning("The AI could not write these questions" + (f" ({llm.last_error})" if getattr(llm, "last_error", None) else "") +
                               ", so they are simple fill-in-the-blank checks cut from your slides and may read awkwardly. Try again later for proper questions.")
                with st.form(key + "_form"):
                    answers = []
                    for i, q in enumerate(qs):
                        st.markdown(f"**Question {i + 1}.** {q['question']}")
                        choice = st.radio("Answer", q["options"] + ["I'm not sure"], index=None, key=f"{key}_{i}", label_visibility="collapsed")
                        st.caption(f"Source: {q.get('source', 'your slides')}")
                        answers.append(choice)
                    submitted = st.form_submit_button("Submit answers")
                if submitted:
                    for q, a in zip(qs, answers):
                        if a is None:
                            continue
                        sel = None if a == "I'm not sure" else q["options"].index(a)
                        score, weight = quiz.grade_mcq(q, sel)
                        course["answers"].append({"concept": cid, "score": score, "weight": weight, "ts": time.time(),
                                                  "source": "diagnostic", "text": q["question"]})
                    store.save(course)
                    new = mastery.estimate(course)[cid]
                    st.session_state[key + "_rev"] = {"qs": qs, "answers": answers,
                        "msg": f"{nm[cid]} is now estimated at {new['mean']:.0%} (likely {new['lo']:.0%}–{new['hi']:.0%})."}
                    st.session_state.pop(key, None)
                    st.rerun()


# ------------------------------------------------------------------ Learning Analysis
elif page == "Learning Analysis":
    st.title("Learning analysis")
    course = pick_course()
    if course and not course["concepts"]:
        st.info("Upload lecture slides first.")
    elif course:
        est = mastery.estimate(course)
        nm = {c["id"]: c["name"] for c in course["concepts"]}
        g = diagnose.build_graph(course)
        cm = mastery.course_mastery(course, est)
        st.subheader(f"{course['name']}: {pct(cm['mean'])} overall ({LEVEL_LABEL[cm['level']]}, likely {pct(cm['lo'])}–{pct(cm['hi'])})")
        roots = diagnose.root_causes(g, est)
        if roots:
            for r in roots[:3]:
                chain = " → ".join([nm[r["concept"]]] + [nm[a] for a, _ in r["affected"]])
                st.error(f"**Root cause: {nm[r['concept']]}** ({pct(est[r['concept']]['mean'])}). It sits underneath {len(r['affected'])} other weak topic(s): {chain}. Fix it first.")
                open_topic_button(course["name"], r["concept"], f"Open {nm[r['concept']]}", f"rc_{r['concept']}")
        else:
            st.success("No root cause found: nothing is weak right now, or there is not enough evidence yet.")
        df = level_table(course, est)
        left, right = st.columns([3, 2])
        with left:
            st.markdown("#### Topics")
            topic_table(course, est, list(df.sort_values("Mastery")["_id"]))
            st.caption("Click a topic's name to open its page in a new tab: study material, a quiz, your marks and questions. "
                       "“Likely range” is where your real level probably sits. A wide range means the score rests on very little evidence, so treat it as a guess. A quiz on that topic narrows it.")
        with right:
            st.markdown("#### Why this grade?")
            topic = st.selectbox("Topic", [nm[c] for c in est], key="why_topic")
            cid = next(c for c in nm if nm[c] == topic)
            rows = []
            for it in course["items"]:
                for c, w in it.get("concepts", []):
                    if c == cid and it.get("earned") is not None:
                        rows.append({"Item": it["title"], "Marks": f"{it['earned']:g} / {it['max']:g}", "Share for this topic": f"{w:.0%}"})
            for a in course["answers"]:
                if a["concept"] == cid:
                    rows.append({"Item": "Diagnostic answer", "Marks": "right" if a["score"] >= 1 else "not sure/wrong", "Share for this topic": "100%"})
            if rows:
                st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            else:
                st.caption("No evidence yet.")
            where = sources.locations(course, cid)
            if where:
                st.markdown("**Where to study this**")
                for doc, pages in where[:6]:
                    st.markdown(where_line(course, doc, pages))
            if st.button("Take a check on this topic"):
                goto("Assessments", quiz_concept=cid, focus_course=course["name"])
                st.rerun()
        st.markdown("#### Prerequisite map")
        colors = {"strong": "#007A5A", "prof": "#1264A3", "dev": "#E0A12B", "weak": "#D9573F", "none": "#9A9686"}
        dot = ["digraph G { rankdir=LR; node [shape=box, style=\"rounded,filled\", fontname=Helvetica, fontcolor=white];"]
        for cid_, e in est.items():
            lvl = "weak" if (e["mean"] < 0.5 and e["level"] != "none") else e["level"]
            dot.append(f'"{cid_}" [label="{nm[cid_]}\\n{e["mean"]:.0%}", fillcolor="{colors[lvl]}"];')
        for u, v in g.edges:
            dot.append(f'"{u}" -> "{v}";')
        dot.append("}")
        st.graphviz_chart("\n".join(dot), width="stretch")
        with st.expander("Edit prerequisites"):
            ids = list(nm)
            c1, c2, c3 = st.columns([2, 2, 1])
            src = c1.selectbox("Learn this first", ids, format_func=nm.get, key="e_src")
            dst = c2.selectbox("Before this", ids, format_func=nm.get, key="e_dst")
            if c3.button("Add") and src != dst:
                course["edges"].append({"src": src, "dst": dst, "score": 1.0, "source": "user"})
                store.save(course)
                st.rerun()
            if course["edges"]:
                rm = st.selectbox("Remove a link", range(len(course["edges"])), index=None,
                                  format_func=lambda i: f"{nm[course['edges'][i]['src']]} → {nm[course['edges'][i]['dst']]}")
                if rm is not None and st.button("Remove"):
                    course["edges"].pop(rm)
                    store.save(course)
                    st.rerun()

# ------------------------------------------------------------------ My Learning Path
elif page == "My Learning Path":
    st.title("Your study plan")
    if not ALL:
        st.info("Add a course first.")
    else:
        ps = load_plan_settings()
        saved_now = st.session_state.pop("datesheet_saved", False)
        with st.expander("Your datesheet: when is each exam?", expanded=saved_now or not any(exam_dates_of(ALL).values())):
            if saved_now:
                st.success("Datesheet saved. Your plan below has been updated.")
                st.toast("Datesheet saved", icon="✅")
            st.caption("Enter the date of each course's final exam. LearnGap plans each course only up to its own exam, "
                       "then moves that time to the courses still to come. Leave a date empty if you don't know it yet.")
            ds = pd.DataFrame({"Course": list(ALL), "Exam date": [exam_dates_of(ALL)[n] for n in ALL]})
            edited = st.data_editor(ds, hide_index=True, width="stretch", disabled=["Course"], key="datesheet",
                                    column_config={"Exam date": st.column_config.DateColumn("Exam date", format="ddd DD MMM YYYY")})
            if st.button("Save datesheet", type="primary"):
                for _, r in edited.iterrows():
                    c = store.load(r["Course"])
                    v = r["Exam date"]
                    c["settings"]["exam_date"] = None if pd.isna(v) else pd.Timestamp(v).date().isoformat()
                    store.save(c)
                st.session_state["datesheet_saved"] = True
                st.rerun()
        c1, c2, c3 = st.columns(3)
        hours = c1.number_input("Study hours per day", 1.0, 12.0, float(ps["hours_per_day"]), step=0.5)
        start = c2.date_input("Plan from", dt.date.today())
        has_dates = any(exam_dates_of(ALL).values())
        days = c3.number_input("Days to plan (only used when no exam dates are set)", 3, 60, 14, disabled=has_dates)
        if hours != ps["hours_per_day"]:
            ps["hours_per_day"] = float(hours)
            save_plan_settings(ps)
        with st.expander("Focus more on a course"):
            prio = {}
            for n in ALL:
                prio[n] = st.slider(n, 0.5, 2.0, st.session_state.get("priority", {}).get(n, 1.0), 0.1, key=f"prio_{n}")
            st.session_state["priority"] = prio
            st.caption("Time is split by marks at risk. This slider tilts it toward one course; courses at serious risk are still shown first.")
        plan = plan_for(ALL, start, float(hours), int(days))
        if not plan["days"]:
            st.warning("Every exam date you entered has already passed. Check the datesheet above.")
        else:
            st.session_state["today_plan"] = plan["days"][0]["sessions"]
            span = [d["date"] for d in plan["days"]]
            iso_span = {d.isoformat() for d in span}
            with st.expander("Days you can't study"):
                st.caption("Mark a day off and the plan is rebuilt around it. Nothing is lost: the time moves to your other days.")
                chosen = st.multiselect("Days off", span, default=[d for d in span if d.isoformat() in ps["off_days"]],
                                        format_func=lambda d: f"{d:%a %d %b}")
                new_off = sorted((set(ps["off_days"]) - iso_span) | {d.isoformat() for d in chosen})
                if new_off != sorted(ps["off_days"]):
                    ps["off_days"] = new_off
                    save_plan_settings(ps)
                    st.rerun()
            snapshot_today(plan, ps)
            msg_saved = st.session_state.pop("checkin_msg", None)
            with st.expander("Daily check-in: what did you actually do?", expanded=bool(msg_saved)):
                daily_checkin(ps, msg_saved)
            if plan["passed"]:
                st.caption("Exam already written, left out of the plan: " + ", ".join(plan["passed"]))
            total_h = sum(d["minutes"] for d in plan["days"]) / 60
            left, right = st.columns([2, 3])
            with left:
                st.subheader(f"Where your {total_h:.0f} hours go")
                st.bar_chart(pd.DataFrame({"Hours": plan["scheduled_hours"]}))
                tbl = []
                for n, c in ALL.items():
                    if n in plan["passed"]:
                        continue
                    o = planner.outlook(c)
                    ex = plan["exam_dates"].get(n)
                    row = {"Course": n, "Exam": f"{ex:%a %d %b}" if ex else "not set",
                           "Days left": (ex - start).days if ex else "–",
                           "Marks at risk": round(plan["risk"][n], 1), "Planned hours": round(plan["scheduled_hours"].get(n, 0), 1)}
                    if "needed_on_remaining" in o:
                        need = o["needed_on_remaining"]
                        row["Needed on rest for target"] = "Not reachable" if need > 1 else pct(max(need, 0))
                        row["Projected overall"] = pct(o["projected_overall"])
                    tbl.append(row)
                st.dataframe(pd.DataFrame(tbl), hide_index=True, width="stretch")
            with right:
                st.subheader("Day by day")
                tags = {"study": "Study", "check": "Check", "recheck": "Re-check", "practice": "Practice", "review": "Final review"}
                for d in plan["days"]:
                    iso = d["date"].isoformat()
                    head = f"{d['date']:%a %d %b}"
                    if d["off"]:
                        head += " · day off"
                    elif d.get("logged"):
                        head += " · checked in"
                    else:
                        head += f" · {d['minutes'] // 60} h {d['minutes'] % 60:02d} min"
                    if d["exams"]:
                        head += " · EXAM: " + ", ".join(d["exams"])
                    with st.expander(head, expanded=d["day"] == 1):
                        for s_ in d["sessions"]:
                            st.markdown(f"**{tags[s_['kind']]}: {s_['name']}** · {s_['course']} · {s_['minutes']} min  \n:gray[{s_['reason']}]" + open_line(s_))
                        if d["exams"]:
                            st.caption("Exam day: study time is cut in half so you can focus on the paper.")
                        if d.get("logged"):
                            lg = ps["log"].get(iso, {})
                            st.caption(f"You checked in for this day: {lg.get('minutes', 0)} min studied, "
                                       f"{len(lg.get('skipped', []))} topic(s) skipped and moved back into the plan.")
                        if d["off"]:
                            st.caption("You marked this day off. The plan has moved to your other days.")
                            st.button("Use this day again", key=f"on_{iso}", on_click=toggle_off_day, args=(iso,))
                        elif not d.get("logged") and (d["minutes"] or not d["exams"]):
                            st.button("I can't study this day: skip it", key=f"off_{iso}", on_click=toggle_off_day, args=(iso,))

# ------------------------------------------------------------------ Ask LearnGap
else:
    st.title("Ask LearnGap")
    st.caption("Answers come from your own slides, notes and graded work, with the source shown. Anything from outside your material is flagged.")
    if not ALL:
        st.info("Add a course first.")
    else:
        focus = st.selectbox("Focus on", ["All courses"] + list(ALL), key="chat_focus")
        pool = ALL if focus == "All courses" else {focus: ALL[focus]}
        today = st.session_state.get("today_plan") or build_today_plan(ALL)
        bot = Assistant(pool, llm, today)
        hist = st.session_state.setdefault("chat", [])
        for m in hist:
            with st.chat_message(m["role"]):
                st.markdown(m["text"])
                if m.get("sources"):
                    with st.expander("Sources"):
                        for s in m["sources"]:
                            st.markdown(f"**{s['label']}**  \n{s['snippet']}…")
                if m.get("action"):
                    a = m["action"]
                    if a.get("concept"):
                        st.button(f"Start the check on {a['name']}", key=f"act{id(m)}", on_click=goto,
                                  args=("Assessments",), kwargs={"quiz_concept": a["concept"], "focus_course": a["course"]})
        msg = st.chat_input("Find a topic, explain a concept, or ask what to study") or st.session_state.pop("pending_ask", None)
        if msg:
            hist.append({"role": "user", "text": msg})
            with st.spinner("Thinking…"):
                r = bot.ask(msg, None if focus == "All courses" else focus)
            label = {"hybrid_dense": "Gemini embeddings + keywords", "hybrid_lsa": "keywords + topic model (offline)",
                     "dense": "Gemini embeddings", "tfidf": "keywords", "lsa": "topic model"}
            how = ", ".join(label.get(m, m) for m in r.get("search_mode", []))
            hist.append({"role": "assistant", "text": r["text"] + f"\n\n:gray[Tools used: {', '.join(r['tools'])}"
                         + (f" · Search: {how}" if how else "") + "]",
                         "sources": r["sources"], "action": r["action"]})
            st.rerun()


# Runs last, so the page is already on screen while Classroom is checked (the page used to stay blank until the check finished).
auto_sync_classroom()
