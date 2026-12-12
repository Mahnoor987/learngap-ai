"""Compare ways of searching the course material.

Run:  python -m learngap.evaluate_retrieval
Offline methods always run. The neural-embedding methods run only when GEMINI_API_KEY is set.
Queries are of two kinds, because that is where the methods differ:
  exact       questions copied from the sample quizzes (they share words with the slides)
  paraphrase  questions written WITHOUT the slides' wording, as a student would actually ask
Metrics: hit@1 / hit@3 (is a slide from the right lecture in the top 1 / 3?) and MRR.
Writes results/retrieval_eval.md.
"""
from __future__ import annotations

import tempfile
from pathlib import Path

from . import pipeline, sample
from .llm import get_llm
from .retrieval import MODES, Retriever
from .store import Store

PARAPHRASES = [
    ("How do I turn the rows of a table of numbers into columns?", "Linear algebra basics"),
    ("How can I tell whether two arrows point the same way, using numbers?", "Linear algebra basics"),
    ("How fast is something changing at one exact instant?", "Derivatives and the chain rule"),
    ("How do I find the rate of change of nested functions?", "Derivatives and the chain rule"),
    ("How likely is something on a scale from impossible to certain?", "Probability review"),
    ("How do I revise my belief about a cause after seeing evidence?", "Probability review"),
    ("Fit a straight line to predict a quantity from inputs", "Linear regression"),
    ("Closed-form way to get the best coefficients without iterating", "Linear regression"),
    ("How do I walk downhill to reach the lowest error?", "Gradient descent"),
    ("What goes wrong if my parameter updates are too big?", "Gradient descent"),
    ("Predict yes or no from inputs using an S-shaped curve", "Logistic regression"),
    ("Which loss do I use for a two-class model?", "Logistic regression"),
    ("My model is perfect on practice data but bad on new data. Why?", "Overfitting and cross-validation"),
    ("How do I rotate which part of the data I hold back for checking?", "Overfitting and cross-validation"),
    ("How do I stop the coefficients from growing too large?", "Regularization"),
    ("Which penalty can set some coefficients exactly to nothing?", "Regularization"),
    ("A model that asks a chain of yes or no questions about the data", "Decision trees"),
    ("How do I measure how mixed up the groups are after a split?", "Decision trees"),
    ("What is a stack of layers of simple units called?", "Neural networks"),
    ("What are the nonlinear functions applied after each unit's sum?", "Neural networks"),
    ("How are weight updates worked out layer by layer from the output back?", "Backpropagation"),
    ("Why do signals shrink to nothing in very deep networks?", "Backpropagation"),
]


def _gold_lecture(hit) -> str:
    n = int(hit["locator"].split()[1])
    return sample.LECTURES[min((n - 1) // 3, len(sample.LECTURES) - 1)][0]


def run(course, retriever: Retriever, modes) -> dict:
    exact = [(it["text"], next(t for f, (_, qs) in sample.ASSESSMENTS.items() for i, (q, _, t) in enumerate(qs, 1)
                               if f"{f.rsplit('.', 1)[0]} Q{i}" == it["title"])) for it in course["items"]]
    out = {}
    for mode in modes:
        for kind, queries in (("exact", exact), ("paraphrase", PARAPHRASES)):
            h1 = h3 = rr = 0.0
            used = set()
            for q, gold in queries:
                res = retriever.search(q, k=5, kinds={"slides"}, mode=mode)
                used.add(retriever.mode_used)
                ranks = [i for i, h in enumerate(res, 1) if _gold_lecture(h) == gold]
                if ranks:
                    h1 += ranks[0] == 1
                    h3 += ranks[0] <= 3
                    rr += 1 / ranks[0]
            n = len(queries)
            out[(mode, kind)] = {"hit1": h1 / n, "hit3": h3 / n, "mrr": rr / n, "used": sorted(used), "n": n}
    return out


def to_markdown(res: dict, modes, online: bool) -> str:
    L = ["# Retrieval comparison", "",
         "| Method | Exact quiz questions: hit@1 | hit@3 | MRR | Paraphrased questions: hit@1 | hit@3 | MRR |", "|---|---|---|---|---|---|---|"]
    for m in modes:
        e, p = res[(m, "exact")], res[(m, "paraphrase")]
        note = " (fell back)" if m in ("dense", "hybrid_dense") and "hybrid_lsa" in e["used"] else ""
        L.append(f"| {m}{note} | {e['hit1']:.0%} | {e['hit3']:.0%} | {e['mrr']:.2f} | {p['hit1']:.0%} | {p['hit3']:.0%} | {p['mrr']:.2f} |")
    L += ["", f"{res[(modes[0], 'exact')]['n']} exact and {res[(modes[0], 'paraphrase')]['n']} paraphrased queries on the 11-lecture sample course."]
    if not online:
        L.append("Neural-embedding methods were skipped (no GEMINI_API_KEY).")
    L.append("The sample course is small and its slides are short, so differences between methods are small here. Real courses are harder.")
    return "\n".join(L)


def main():
    llm = get_llm()
    tmp = Path(tempfile.mkdtemp())
    course = pipeline.load_sample(Store(tmp), tmp / "files")
    if llm.can_embed:
        try:
            v = llm.embed(["connection test"], "query")
            print(f"Embedding model OK ({v.shape[1]} dimensions)\n")
        except Exception as e:  # show the real reason instead of silently falling back
            print("EMBEDDING CALL FAILED:", type(e).__name__, str(e)[:600], "\n")
    modes = [m for m in MODES if llm.can_embed or m not in ("dense", "hybrid_dense")]
    ret = Retriever(course, llm)
    res = run(course, ret, modes)
    md = to_markdown(res, modes, llm.can_embed)
    out = Path(__file__).resolve().parent.parent / "results"
    out.mkdir(exist_ok=True)
    (out / "retrieval_eval.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
