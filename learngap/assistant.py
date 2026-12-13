"""The in-app study assistant: answers from the student's own material and analytics.

It is a small tool-using agent. A router (the language model, or simple rules when
offline) picks tools; the tools read the course files and the mastery model; the
answer cites its sources. Anything not grounded in the material is flagged.
"""
from __future__ import annotations

import re

from . import diagnose, mastery, planner
from .llm import parse_json, safe_generate
from .retrieval import Retriever

LEVEL_LABEL = {"strong": "Strong", "prof": "Proficient", "dev": "Developing", "weak": "Weak", "none": "Not enough evidence"}
TOOL_DOC = """Tools (reply with JSON {"tools": [{"name": ..., "args": {...}}]}, at most 3):
- search_material(query, course?): find passages in the student's own slides, assignments and notes
- get_mastery(course?, topic?): mastery estimates and weak topics for a course or topic
- get_ranking(): all courses ranked by marks at risk
- get_plan_today(): today's study sessions
- make_quiz(course, topic): start a short diagnostic check on a topic
- explain(topic, course?): explain a concept using the slides"""


class Assistant:
    def __init__(self, courses: dict, llm=None, today_plan=None):
        self.courses, self.llm = courses, llm
        self.today_plan = today_plan or []
        self._ret: dict[str, Retriever] = {}

    # ------------------------------------------------------------ helpers
    def _retriever(self, name):
        if name not in self._ret:
            self._ret[name] = Retriever(self.courses[name], self.llm)
        return self._ret[name]

    def _find_course(self, text, hint=None):
        if hint and hint in self.courses:
            return hint
        low = (text or "").lower()
        for n in self.courses:
            if n.lower() in low or n.lower().split(" (")[0] in low:
                return n
        return None

    def _find_concept(self, course_name, topic):
        c = self.courses[course_name]
        t = (topic or "").lower()
        best = None
        for cc in c["concepts"]:
            n = cc["name"].lower()
            if n in t or t in n or any(k in t for k in cc["keywords"][:3] if len(k) > 3):
                best = best or cc
        return best

    # ------------------------------------------------------------ tools
    def search_material(self, query, course=None, k=4):
        names = [course] if course in self.courses else list(self.courses)
        hits = []
        for n in names:
            hits += self._retriever(n).search(query, k=k)
        hits.sort(key=lambda h: h["score"], reverse=True)
        return {"hits": hits[:k], "query": query}

    def get_mastery(self, course=None, topic=None):
        names = [course] if course in self.courses else list(self.courses)
        out = []
        for n in names:
            c = self.courses[n]
            est = mastery.estimate(c)
            nm = {x["id"]: x["name"] for x in c["concepts"]}
            if topic:
                cc = self._find_concept(n, topic)
                if cc:
                    e = est[cc["id"]]
                    out.append({"course": n, "topic": cc["name"], **e})
                continue
            g = diagnose.build_graph(c)
            roots = diagnose.root_causes(g, est)
            weakest = sorted(((nm[i], e["mean"], e["level"], e["confidence"]) for i, e in est.items()), key=lambda x: x[1])[:5]
            out.append({"course": n, "mastery": mastery.course_mastery(c, est), "weakest": weakest,
                        "root_causes": [(nm[r["concept"]], [nm[a] for a, _ in r["affected"]]) for r in roots[:2]]})
        return {"rows": out}

    def get_ranking(self):
        rows = []
        for n, c in self.courses.items():
            est = mastery.estimate(c)
            cm = mastery.course_mastery(c, est)
            rows.append({"course": n, "risk": planner.marks_at_risk(c, est), "mean": cm["mean"], "level": cm["level"]})
        return {"rows": sorted(rows, key=lambda r: r["risk"], reverse=True)}

    def get_plan_today(self):
        return {"sessions": self.today_plan}

    def make_quiz(self, course=None, topic=None):
        course = course if course in self.courses else next(iter(self.courses), None)
        cc = self._find_concept(course, topic) if course else None
        return {"action": {"type": "quiz", "course": course, "concept": cc["id"] if cc else None,
                           "name": cc["name"] if cc else topic}}

    def explain(self, topic, course=None):
        return self.search_material(topic, course, k=3)

    # ------------------------------------------------------------ routing
    def _route_rules(self, msg, focus):
        m = msg.lower()
        course = self._find_course(msg, focus)
        if re.search(r"\b(quiz|test me|check me|practice questions?)\b", m):
            topic = re.sub(r".*\b(on|about|for)\b", "", m).strip(" ?.")
            return [("make_quiz", {"course": course, "topic": topic})]
        if re.search(r"(study today|today|plan|what should i (study|do|learn))", m):
            return [("get_plan_today", {})]
        if re.search(r"(rank|which (course|subject)|most attention|priorit)", m):
            return [("get_ranking", {})]
        if re.search(r"(weak|strong|struggl|gap|mastery|how am i|grade|level)", m):
            topic = None
            return [("get_mastery", {"course": course, "topic": topic})]
        if re.search(r"^(explain|what is|what are|how does|why)", m):
            return [("explain", {"topic": msg, "course": course})]
        return [("search_material", {"query": msg, "course": course})]

    def _route(self, msg, focus):
        reply = safe_generate(self.llm, f"{TOOL_DOC}\nCourses: {list(self.courses)}\nStudent: {msg}", json_mode=True)
        if reply:
            try:
                calls = parse_json(reply).get("tools", [])[:3]
                valid = {"search_material", "get_mastery", "get_ranking", "get_plan_today", "make_quiz", "explain"}
                out = [(c["name"], c.get("args", {})) for c in calls if c.get("name") in valid]
                if out:
                    return out
            except Exception:
                pass
        return self._route_rules(msg, focus)

    # ------------------------------------------------------------ answer
    def ask(self, message: str, focus_course: str | None = None, route: bool = True) -> dict:
        # route=False: the question is already known to be about the slides, so skip the extra model call that picks a tool
        calls = self._route(message, focus_course) if route else [("search_material", {"query": message, "course": focus_course})]
        results, used, sources, action = [], [], [], None
        for name, args in calls:
            try:
                res = getattr(self, name)(**{k: v for k, v in args.items() if v is not None})
            except Exception as e:
                res = {"error": str(e)}
            used.append(name)
            results.append((name, res))
            sources += [{"label": h["label"], "snippet": h["text"][:220]} for h in res.get("hits", [])]
            action = action or res.get("action")
        text = self._compose(message, results)
        modes = {r.mode_used for r in self._ret.values() if r.mode_used}
        return {"text": text, "sources": sources[:5], "tools": used, "action": action, "search_mode": sorted(modes)}

    def _compose(self, message, results):
        facts = self._facts(results)
        llm_text = safe_generate(
            self.llm,
            "You are a study assistant inside the student's own app. Answer ONLY from the facts below, which come "
            "from the student's slides and grades. Cite sources by their label in square brackets. If the facts do not "
            "answer the question, say so and, if you add general knowledge, start that part with 'Outside your material:'. "
            f"Be concise.\n\nFacts:\n{facts}\n\nQuestion: {message}")
        return llm_text or self._offline_text(results)

    _STOP = set("a an and are as at be by can do does for from how i in is it its me of on or that the this to was what when where which who why with you your explain tell about".split())

    def _extractive_answer(self, res):
        """The answer without a language model: the sentences of the student's own slides that best match the question,
        each with its source, then where the topic shows up in graded work. Nothing is invented, because every word is quoted."""
        hits = res.get("hits", [])
        query = res.get("query", "")
        if not hits:
            return ("I could not find that in your uploaded material. Try different words, or check that the course "
                    "has its slides or notes uploaded.")
        words = {w for w in re.findall(r"[a-z][a-z0-9\-]+", query.lower()) if w not in self._STOP and len(w) > 2}
        teach = [h for h in hits if h.get("kind") in ("slides", "notes", None)]
        graded = [h for h in hits if h.get("kind") not in ("slides", "notes", None)]
        picked = []
        for rank, h in enumerate(teach):
            text = re.sub(r"^\s*(?:#+\s*)?lecture\s+\d+\s*:[^\n]*\n?", "", h["text"].strip(), flags=re.I)  # drop the slide heading line
            for j, sent in enumerate(re.split(r"(?<=[.!?])\s+", " ".join(text.split()))):
                if len(sent) < 25:
                    continue
                low = sent.lower()
                overlap = sum(1 for w in words if w in low)
                picked.append((overlap * 2 - rank * 0.5 - j * 0.1 + h["score"], sent, h["label"]))
        picked.sort(key=lambda x: x[0], reverse=True)
        lines, seen = [], set()
        for _, sent, label in picked:
            if sent in seen:
                continue
            seen.add(sent)
            lines.append(f"- {sent} [{label}]")
            if len(lines) == 3:
                break
        out = []
        if lines:
            out.append("From your slides and notes:\n" + "\n".join(lines))
            more = [h["label"] for h in teach[:3]]
            out.append("Read more: " + "; ".join(dict.fromkeys(more)) + ".")
        else:
            out.append("Your slides and notes did not match this closely. These are the nearest passages from your graded work.")
        if graded:
            g = graded[0]
            first = " ".join(g["text"].split())
            out.append(f"It also shows up in your graded work: {g['label']} ({first[:140].rstrip()}…)")
        out.append(":gray[Offline answer: these are sentences quoted from your own material. Add a Gemini key to get a written explanation.]")
        return "\n\n".join(out)

    def _facts(self, results):
        lines = []
        for name, res in results:
            if "hits" in res:
                lines += [f"[{h['label']}] {h['text']}" for h in res["hits"]]
            else:
                lines.append(f"{name}: {res}")
        return "\n".join(lines)

    def _offline_text(self, results):
        parts = []
        for name, res in results:
            if "hits" in res:
                parts.append(self._extractive_answer(res))
            elif name == "get_ranking":
                parts.append("Courses by marks at risk:\n" + "\n".join(
                    f"- {r['course']}: mastery {r['mean']:.0%}, {r['risk']:.1f} grade points at risk" for r in res["rows"]))
            elif name == "get_mastery":
                for r in res["rows"]:
                    if "topic" in r:
                        parts.append(f"{r['course']} · {r['topic']}: {r['mean']:.0%} ({LEVEL_LABEL[r['level']]}, "
                                     f"likely {r['lo']:.0%}–{r['hi']:.0%}).")
                    else:
                        wk = ", ".join(f"{n} ({m:.0%})" for n, m, _, _ in r["weakest"][:3])
                        rc = "; ".join(f"{a} is holding back {', '.join(b) or 'nothing else'}" for a, b in r["root_causes"])
                        parts.append(f"{r['course']}: overall {r['mastery']['mean']:.0%}. Weakest: {wk}." + (f" Root cause: {rc}." if rc else ""))
            elif name == "get_plan_today":
                ss = res["sessions"]
                parts.append("Today's plan:\n" + "\n".join(f"- {s['course']}: {s['name']} ({s['minutes']} min)" for s in ss)
                             if ss else "There is no plan yet. Open My Learning Path to create one.")
            elif name == "make_quiz":
                a = res.get("action") or {}
                parts.append(f"Starting a short check on {a.get('name') or 'that topic'}." if a.get("concept")
                             else "Tell me which topic to quiz you on.")
            elif "error" in res:
                parts.append(f"Something went wrong: {res['error']}")
        return "\n\n".join(parts) or "I'm not sure how to help with that yet."
