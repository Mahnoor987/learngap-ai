"""Diagnostic checks written from the student's own slides."""
from __future__ import annotations

import random
import re

from .llm import parse_json, safe_generate

NOT_SURE_WEIGHT = 0.3  # "I'm not sure" is weak evidence, not a confident wrong answer


def _concept_chunks(course, concept_id):
    c = next(c for c in course["concepts"] if c["id"] == concept_id)
    ids = set(c["chunk_ids"])
    return c, [k for k in course["chunks"] if k["id"] in ids]


def _offline_questions(course, concept, chunks, n, rng):
    others = [k for c in course["concepts"] if c["id"] != concept["id"] for k in c["keywords"][:4]]
    qs = []
    for ch in chunks:
        for sent in re.split(r"(?<=[.!?])\s+|\n+", ch["text"]):
            words = sent.split()
            sent = re.sub(r"^\s*(?:[•\-\*▪●]|\(?[a-z0-9]{1,2}[\).])\s*", "", sent)   # drop bullet / "(b)" markers
            words = sent.split()
            if len(words) < 9 or len(words) > 40 or re.search(r"\b(?:lecture|slide|week|figure|fig\.|page)\s*\d+", sent, re.I):
                continue
            if re.search(r"(?i)copyright|©|credit|figure|http|www\.|@|et al|source:|^\s*(?:fig|table)\b", sent):
                continue
            if re.search(r"\w- \w|[^\x00-\x7f]|_{2,}|\s{2,}", sent) or not re.search(r"[.!?]$", sent.strip()):
                continue   # broken PDF line breaks, maths symbols or a cut-off sentence: unreadable as a question
            if not sent[:1].isupper() or re.match(r"(?i)(this|that|these|those|it|they|also|then|so|and|but)\b", sent):
                continue   # starts in the middle of a thought: makes no sense on its own
            keys = [k for k in concept["keywords"] if " " not in k and re.search(rf"\b{re.escape(k)}\b", sent, re.I)]
            if not keys:
                continue
            key = keys[0]
            stem = re.sub(rf"\b{re.escape(key)}\b", "_____", sent, count=1, flags=re.I)
            pool = [o for o in dict.fromkeys(others) if o.lower() != key.lower() and " " not in o]
            opts = rng.sample(pool, min(3, len(pool))) + [key]
            rng.shuffle(opts)
            qs.append({"question": f"Fill in the blank: {stem}", "options": opts, "answer": opts.index(key),
                       "source": f"{ch['doc']} · {ch['locator']}", "explanation": sent, "offline": True})
    rng.shuffle(qs)
    return qs[:n]


_BAD_REFS = re.compile(r"\b(according to|as (?:shown|stated|mentioned|described) in|in the (?:slide|slides|text|passage|lecture|material|figure|excerpt|notes)|"
                       r"the (?:slide|slides|passage|excerpt|author)|this (?:slide|page|lecture)|above|following (?:slide|text))\b", re.I)


def _clean(data, n, rng):
    """Keep only well-formed questions that make sense without the slides, and spread the right answer over A-D."""
    out, seen = [], set()
    for q in data:
        try:
            opts = [str(o).strip() for o in q["options"]]
            text = str(q["question"]).strip()
        except Exception:
            continue
        if len(opts) != 4 or len(set(o.lower() for o in opts)) != 4 or q.get("answer") not in (0, 1, 2, 3):
            continue
        if _BAD_REFS.search(text) or len(text) < 15 or text.lower() in seen:
            continue
        if any(re.fullmatch(r"(?i)(all|none) of the above|both [a-d] and [a-d]", o) for o in opts):
            continue
        seen.add(text.lower())
        right = opts[q["answer"]]
        rng.shuffle(opts)                       # models like to put the answer in the same slot
        out.append({"question": text, "options": opts, "answer": opts.index(right),
                    "source": q.get("source", "your slides"), "explanation": str(q.get("explanation", "")).strip()})
    return out[:n]


PROMPT = (
    "You are writing a short diagnostic check for a university student, to find out whether they truly UNDERSTAND the idea "
    "'{name}'. Use the course material below only as the source of facts; do not copy its wording.\n"
    "Write {n} multiple-choice questions. Rules:\n"
    "- Test understanding, not memory of a sentence: why something works, when to use it, what would happen if, which of two "
    "situations needs it, spotting a mistake, or a small worked example. Mix easy and harder ones.\n"
    "- Every question must make complete sense on its own for someone who has not seen the slides. Never write 'according to "
    "the slide/text', 'in the lecture', 'above', or fill-in-the-blank sentences.\n"
    "- Exactly 4 options. One is correct. The other three must be plausible, typical misconceptions or near-misses of similar "
    "length, never silly and never 'all/none of the above'.\n"
    "- Do not ask about slide numbers, examples' names, or trivia.\n"
    "- explanation: one or two sentences saying why the right answer is right and what the tempting wrong ones get wrong.\n"
    "- source: the '[doc · locator]' tag of the material the idea comes from.\n"
    'Return JSON only: [{{"question": str, "options": [4 strings], "answer": 0-3, "source": str, "explanation": str}}].\n\n'
    "Course material:\n{material}")


def generate_questions(course, concept_id, n=5, llm=None, seed=0):
    concept, chunks = _concept_chunks(course, concept_id)
    rng = random.Random(seed)
    material = "\n".join(f"[{k['doc']} · {k['locator']}] {k['text'][:900]}" for k in chunks[:8])
    reply = safe_generate(llm, PROMPT.format(name=concept["name"], n=n + 2, material=material), json_mode=True)  # ask for a few extra, keep the best
    if reply:
        try:
            data = _clean(parse_json(reply), n, rng)
            if data:
                return data
        except Exception:
            pass
    return _offline_questions(course, concept, chunks, n, rng)


def grade_mcq(q, choice):
    """Return (score, weight). choice=None means 'I'm not sure'."""
    if choice is None:
        return 0.0, NOT_SURE_WEIGHT
    return (1.0 if choice == q["answer"] else 0.0), 1.0


def grade_short(llm, question, answer, source_text):
    """Grade a typed answer against the slides. Returns (score 0-1, feedback, confident)."""
    reply = safe_generate(llm, "Grade the student's answer using ONLY the source material. "
                          'Return JSON {"score": 0..1, "feedback": str}.\n'
                          f"Question: {question}\nSource: {source_text}\nAnswer: {answer}", json_mode=True)
    if reply:
        try:
            d = parse_json(reply)
            return max(0.0, min(1.0, float(d["score"]))), str(d.get("feedback", "")), True
        except Exception:
            pass
    src = set(re.findall(r"[a-z]{4,}", source_text.lower()))
    ans = set(re.findall(r"[a-z]{4,}", answer.lower()))
    overlap = len(src & ans) / max(1, min(len(src), 12))
    return min(1.0, overlap), "Estimated from keyword overlap (no language model connected). Please self-check.", False


def next_concept(course, est):
    """The concept where a check would teach us most: uncertain and not already strong."""
    def value(cid):
        e = est[cid]
        return (e["hi"] - e["lo"]) * (1.2 - e["mean"])
    return max(est, key=value) if est else None


# ---------------------------------------------------------------- written (subjective) questions
WRITTEN_PROMPT = (
    "You are writing written exam questions for a university student on the idea '{name}'. Use the course material below "
    "as the source of facts.\n"
    "{examples}{focus}"
    "Write {n} written questions of the kind a lecturer would set: explain, derive, compare, work through a small example, "
    "or find the mistake. Mix short (2-3 marks) and longer (5 marks) ones. Rules:\n"
    "- If real exam or assignment questions are given above, write NEW questions in that style and difficulty, not copies.\n"
    "- Each question must make complete sense on its own for someone who has not seen the slides. Never write 'according to "
    "the slide' or 'in the lecture'. If a small example needs numbers or data, put them in the question.\n"
    "- rubric: 2 to 5 marking points. Each is one fact or step a good answer must contain, with a 'skill': a 2-4 word name "
    "of the specific sub-skill it tests (for example 'forward pass', 'chain rule', 'gradient of the loss'). Use the same "
    "skill name whenever points test the same sub-skill.\n"
    "- model_answer: a clear answer a student could learn from, at most 120 words.\n"
    "- source: the '[doc · locator]' tag of the material the idea comes from.\n"
    'Return JSON only: [{{"question": str, "marks": int, "rubric": [{{"point": str, "skill": str}}], '
    '"model_answer": str, "source": str}}].\n\n'
    "Course material:\n{material}")

GRADE_WRITTEN_PROMPT = (
    "You are marking a student's written answer fairly and kindly. Judge it ONLY against the numbered marking points and model "
    "answer below; a different wording of the same idea earns the point. Partial credit is allowed. The answer may be "
    "transcribed from handwriting, so ignore spelling slips and odd symbols.\n"
    "Question: {question}\nMarking points:\n{rubric}\nModel answer: {model}\nStudent answer: {answer}\n"
    'Return JSON only: {{"score": number from 0 to 1, "got": [numbers of the points the answer covers], '
    '"missed": [numbers of the points it misses or gets wrong], "feedback": "one or two sentences telling the student what to fix"}}.')

TRANSCRIBE_PROMPT = ("Transcribe this student's handwritten working exactly as written, including equations, numbers and "
                     "any crossed-out attempts marked as such. Do not correct mistakes and do not solve anything. "
                     "Return only the transcription.")

_BAD_WRITTEN = re.compile(r"according to (the )?(slide|text|lecture|notes)|in the (slide|lecture)|as shown above|the slide", re.I)


def _norm_point(r):
    if isinstance(r, dict):
        point, skill = str(r.get("point", "")).strip(), str(r.get("skill", "")).strip()
    else:
        point, skill = str(r).strip(), ""
    return {"point": point, "skill": skill} if point else None


def _clean_written(data, n):
    out, seen = [], set()
    for q in data if isinstance(data, list) else []:
        try:
            text = str(q["question"]).strip()
            rubric = [r for r in (_norm_point(x) for x in q["rubric"]) if r]
            model = str(q["model_answer"]).strip()
        except (KeyError, TypeError):
            continue
        if len(text) < 25 or len(rubric) < 2 or len(model) < 20 or _BAD_WRITTEN.search(text) or text.lower() in seen:
            continue
        seen.add(text.lower())
        try:
            marks = max(1, min(10, int(q.get("marks", 5))))
        except (TypeError, ValueError):
            marks = 5
        out.append({"question": text, "marks": marks, "rubric": rubric[:5], "model_answer": model,
                    "source": str(q.get("source", "your slides"))})
    return out[:n]


def generate_written(course, concept_id, n=2, llm=None, focus=None):
    """Written questions in the style of the course's own exam questions on this topic. Needs the AI: returns [] without it.

    focus: marking points the student missed; the new questions then practise exactly those.
    """
    concept, chunks = _concept_chunks(course, concept_id)
    material = "\n".join(f"[{k['doc']} · {k['locator']}] {k['text'][:900]}" for k in chunks[:8])
    past = [it for it in course.get("items", [])
            if not it.get("superseded") and not it.get("no_topic") and len(it.get("text", "")) > 30
            and any(cid == concept_id for cid, _ in it.get("concepts", []))]
    examples = ""
    if past:
        examples = "Real questions from this course on this topic (copy their style, not their content):\n" + \
                   "\n".join(f"- {it['text'][:300]}" for it in past[:3]) + "\n"
    fc = ""
    if focus:
        fc = ("The student already knows the rest of this topic but missed the following. Make every question practise these "
              "sub-skills, not the whole topic:\n" + "\n".join(f"- {f}" for f in focus[:6]) + "\n")
    reply = safe_generate(llm, WRITTEN_PROMPT.format(name=concept["name"], n=n + 1, examples=examples, focus=fc, material=material),
                          json_mode=True)
    if not reply:
        return []
    try:
        return _clean_written(parse_json(reply), n)
    except Exception:
        return []


def transcribe_answer(llm, images):
    """Read handwritten working from photos. images: [(bytes, mime)]. Returns '' if the AI is unavailable."""
    out = []
    for data, mime in images:
        t = safe_generate(llm, TRANSCRIBE_PROMPT, images=[(data, mime)])
        if t:
            out.append(t.strip())
    return "\n".join(out)


def grade_written(llm, q, answer):
    """Mark an answer against the rubric. Returns {score, got, missed, feedback, graded}; got/missed are rubric points
    ({point, skill}). graded is False if no AI answered."""
    rubric = [_norm_point(r) for r in q["rubric"]]
    if not answer or len(answer.strip()) < 3:
        return {"score": 0.0, "got": [], "missed": rubric, "feedback": "No answer given.", "graded": True}
    reply = safe_generate(llm, GRADE_WRITTEN_PROMPT.format(
        question=q["question"], rubric="\n".join(f"{i}. {r['point']}" for i, r in enumerate(rubric, 1)),
        model=q["model_answer"], answer=answer.strip()[:3000]), json_mode=True)
    if reply:
        try:
            d = parse_json(reply)
            got_i = {int(x) for x in d.get("got", []) if 1 <= int(x) <= len(rubric)}
            miss_i = {int(x) for x in d.get("missed", []) if 1 <= int(x) <= len(rubric)} - got_i
            return {"score": max(0.0, min(1.0, float(d["score"]))),
                    "got": [rubric[i - 1] for i in sorted(got_i)], "missed": [rubric[i - 1] for i in sorted(miss_i)],
                    "feedback": str(d.get("feedback", "")), "graded": True}
        except Exception:
            pass
    return {"score": None, "got": [], "missed": [], "feedback": "", "graded": False}


def diagnose_skills(grades):
    """Across marked answers: which named sub-skills were solid and which were missed. Returns {solid, stuck, missed_points}."""
    got, missed, pts = {}, {}, []
    for g in grades:
        if not g.get("graded"):
            continue
        for r in g["got"]:
            if r["skill"]:
                got[r["skill"]] = got.get(r["skill"], 0) + 1
        for r in g["missed"]:
            pts.append(r["point"])
            if r["skill"]:
                missed[r["skill"]] = missed.get(r["skill"], 0) + 1
    return {"solid": [k for k in got if k not in missed], "stuck": list(missed), "missed_points": pts}
