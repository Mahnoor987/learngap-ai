"""Evaluation on the sample course and on simulated students.

Run:  python -m learngap.evaluate
Writes results/evaluation.json and results/evaluation.md.

What is measured
  1. Prerequisite inference: precision/recall against the known lecture dependencies.
  2. Question-to-concept linking and retrieval accuracy on the sample assessments.
  3. Root-cause diagnosis vs the naive "lowest scores" baseline on simulated students
     with planted gaps (with the true graph, and with the inferred graph).
  4. Mastery tracking: next-response prediction (AUC, log loss) for four estimators.
  5. Calibration: how often the 90% interval contains the true mastery.
All simulated results come from data the system could not see, but they are simulations:
they test the algorithms, not real learners.
"""
from __future__ import annotations

import json
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import log_loss, roc_auc_score

from . import concepts as cn
from . import diagnose, mastery, pipeline, sample
from .retrieval import Retriever
from .store import Store

LECTURE_NAMES = [t for t, _ in sample.LECTURES]


def _sample_course(tmp: Path):
    return pipeline.load_sample(Store(tmp), tmp / "files")


def _lecture_of_concepts(course):
    """Map each discovered concept to the lecture most of its slides came from."""
    cb = {k["id"]: k for k in course["chunks"]}
    out = {}
    for c in course["concepts"]:
        votes = Counter(sample.LECTURES[min(cb[i]["order"] // 3, len(sample.LECTURES) - 1)][0] for i in c["chunk_ids"])
        out[c["id"]] = votes.most_common(1)[0][0]
    return out


# ------------------------------------------------------------ 1 + 2
def eval_structure(course) -> dict:
    lec = _lecture_of_concepts(course)
    true = set(sample.TRUE_EDGES)
    pred = {(lec[e["src"]], lec[e["dst"]]) for e in course["edges"] if lec[e["src"]] != lec[e["dst"]]}
    tp = len(pred & true)
    p, r = tp / max(len(pred), 1), tp / len(true)
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    covered = len(set(lec.values()))

    model, cents = cn.build_course_model(course)
    gold = {}
    for fname, (_, qs) in sample.ASSESSMENTS.items():
        for i, (q, _, topic) in enumerate(qs, 1):
            gold[f"{fname.rsplit('.', 1)[0]} Q{i}"] = topic
    top1 = top2 = 0
    for it in course["items"]:
        ranked = sorted(it["concepts"], key=lambda x: -x[1])
        got = [lec[c] for c, _ in ranked]
        top1 += got[:1] == [gold[it["title"]]]
        top2 += gold[it["title"]] in got[:2]
    n = len(course["items"])

    ret = Retriever(course)
    hits = 0
    for it in course["items"]:
        res = ret.search(it["text"], k=3, kinds={"slides"})
        lecs = {sample.LECTURES[min(int(h["locator"].split()[1]) - 1, 32) // 3][0] for h in res}
        hits += gold[it["title"]] in lecs
    return {"concepts_found": len(course["concepts"]), "lectures": len(sample.LECTURES), "lectures_covered": covered,
            "prereq_precision": p, "prereq_recall": r, "prereq_f1": f1, "edges_predicted": len(pred),
            "question_link_top1": top1 / n, "question_link_top2": top2 / n, "retrieval_hit_at_3": hits / n}


# ------------------------------------------------------------ 3
def _true_graph_course(course):
    """A course whose concepts are the 11 lectures and edges are the true dependencies."""
    ids = {name: f"t{i}" for i, name in enumerate(LECTURE_NAMES)}
    return {"concepts": [{"id": ids[n], "name": n, "chunk_ids": [], "keywords": []} for n in LECTURE_NAMES],
            "edges": [{"src": ids[a], "dst": ids[b], "score": 1.0} for a, b in sample.TRUE_EDGES],
            "items": [], "answers": []}


def _simulate_student(rng, concept_ids, g, n_gaps, items_per_concept):
    import networkx as nx

    m = {c: float(np.clip(rng.beta(9, 2), 0.5, 0.97)) for c in concept_ids}
    roots = [c for c in concept_ids if g.out_degree(c) > 0]
    gaps = list(rng.choice(roots, size=n_gaps, replace=False))
    for r in gaps:
        m[r] = float(rng.uniform(0.35, 0.60))
        for d, dist in nx.single_source_shortest_path_length(g, r).items():
            if d != r:
                m[d] *= {1: 0.55, 2: 0.70}.get(dist, 0.85)
    items = []
    for c in concept_ids:
        for _ in range(max(1, rng.poisson(items_per_concept))):
            mx = int(rng.integers(4, 11))
            items.append({"component": "Quizzes", "title": "x", "earned": float(rng.binomial(mx, m[c])), "max": float(mx),
                          "concepts": [[c, 1.0]], "ts": None})
    return m, gaps, items


def eval_diagnosis(course, n_students=300, seed=0) -> dict:
    rng = np.random.default_rng(seed)
    tg = _true_graph_course(course)
    g_true = diagnose.build_graph(tg)
    ids_true = [c["id"] for c in tg["concepts"]]
    lec = _lecture_of_concepts(course)
    inferred = diagnose.build_graph(course)
    # map true lecture -> discovered concepts, so inferred-graph runs use the same planted gaps
    by_lec: dict[str, list] = {}
    for cid, name in lec.items():
        by_lec.setdefault(name, []).append(cid)
    out = {}
    for ipc in (1.5, 3, 6):
        for gname, graph, ids, to_ids in (("true graph", g_true, ids_true, None), ("inferred graph", inferred, None, by_lec)):
            hit_root = hit_naive = pk_root = pk_naive = 0
            for _ in range(n_students):
                n_gaps = int(rng.integers(1, 3))
                m, gaps, items = _simulate_student(rng, ids_true, g_true, n_gaps, ipc)
                if to_ids is None:
                    cdict = {"concepts": tg["concepts"], "edges": tg["edges"], "items": items, "answers": []}
                    est = mastery.estimate(cdict)
                    gold = set(gaps)
                else:
                    name_of = {f"t{i}": n for i, n in enumerate(LECTURE_NAMES)}
                    its = []
                    for it in items:
                        tid = it["concepts"][0][0]
                        for cid in to_ids.get(name_of[tid], []):
                            its.append({**it, "concepts": [[cid, 1.0 / len(to_ids[name_of[tid]])]]})
                    cdict = {"concepts": course["concepts"], "edges": course["edges"], "items": its, "answers": []}
                    est = mastery.estimate(cdict)
                    gold = {cid for gp in gaps for cid in to_ids.get(name_of[gp], [])}
                rc = diagnose.root_causes(graph, est)
                nv = diagnose.naive_weakest(est, k=max(1, len(gaps)))
                top_root = [r["concept"] for r in rc[:len(gaps)]]
                hit_root += bool(rc) and rc[0]["concept"] in gold
                hit_naive += bool(nv) and nv[0] in gold
                pk_root += len(set(top_root) & gold) / max(len(top_root), 1) if top_root else 0
                pk_naive += len(set(nv) & gold) / max(len(nv), 1) if nv else 0
            out[f"{gname}, ~{ipc} items/topic"] = {
                "root_cause_top1": hit_root / n_students, "naive_top1": hit_naive / n_students,
                "root_cause_precision_at_k": pk_root / n_students, "naive_precision_at_k": pk_naive / n_students}
    return out


# ------------------------------------------------------------ 4
def _gen_bkt(rng, n_students, length):
    seqs = []
    for _ in range(n_students):
        pl = rng.uniform(0.05, 0.35)
        learn, slip, guess = rng.uniform(0.1, 0.3), rng.uniform(0.05, 0.15), rng.uniform(0.1, 0.25)
        s = []
        for _ in range(length):
            s.append(int(rng.random() < (pl * (1 - slip) + (1 - pl) * guess)))
            if rng.random() < learn:
                pl = 1.0
        seqs.append(s)
    return seqs


def _gen_growth(rng, n_students, length):
    seqs = []
    for _ in range(n_students):
        a, b, noise = rng.uniform(0.2, 0.5), rng.uniform(0.05, 0.25), rng.uniform(0.0, 0.1)
        seqs.append([int(rng.random() < min(0.95, max(0.05, a + b * t + rng.normal(0, noise)))) for t in range(length)])
    return seqs


def _beta_pred(seq):
    out, a, b = [], 1.0, 1.0
    for c in seq:
        out.append(a / (a + b))
        a, b = a * 0.9 + c, b * 0.9 + (1 - c)  # recent answers count more
    return out


def _running_acc(seq):
    out, n, k = [], 0, 0
    for c in seq:
        out.append((k + 1) / (n + 2))
        n, k = n + 1, k + c
    return out


def eval_tracking(seed=0, n_students=400, length=10) -> dict:
    rng = np.random.default_rng(seed)
    res = {}
    for gname, gen in (("BKT-like learners", _gen_bkt), ("gradual-growth learners", _gen_growth)):
        data = gen(rng, n_students, length)
        train, test = data[: n_students // 2], data[n_students // 2:]
        bkt = mastery.fit_bkt(train)
        y = np.array([c for s in test for c in s])
        preds = {
            "global mean": np.full(len(y), np.mean([c for s in train for c in s])),
            "running accuracy": np.array([p for s in test for p in _running_acc(s)]),
            "Bayesian Beta (recency)": np.array([p for s in test for p in _beta_pred(s)]),
            "BKT (fitted)": np.array([bkt.p_correct(pl) for s in test for pl in bkt.trace(s)]),
        }
        res[gname] = {k: {"auc": float(roc_auc_score(y, np.clip(v, 1e-6, 1 - 1e-6))),
                          "log_loss": float(log_loss(y, np.clip(v, 1e-6, 1 - 1e-6)))} for k, v in preds.items()}
    return res


# ------------------------------------------------------------ 5
def eval_calibration(seed=0, n=4000) -> dict:
    rng = np.random.default_rng(seed)
    cover = {}
    for ipc in (1, 2, 4):
        hit = 0
        for _ in range(n):
            true = float(rng.beta(5, 2))
            items = []
            for _ in range(ipc):
                mx = int(rng.integers(4, 11))
                items.append({"earned": float(rng.binomial(mx, true)), "max": float(mx), "concepts": [["c", 1.0]], "ts": None})
            e = mastery.estimate({"concepts": [{"id": "c", "chunk_ids": []}], "items": items, "answers": []})["c"]
            hit += e["lo"] <= true <= e["hi"]
        cover[f"{ipc} graded item(s)"] = hit / n
    return cover


def run_all(seed=0) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        course = _sample_course(Path(tmp))
        return {"structure": eval_structure(course), "diagnosis": eval_diagnosis(course, seed=seed),
                "tracking": eval_tracking(seed), "calibration_90pct_interval": eval_calibration(seed)}


def to_markdown(res: dict) -> str:
    s = res["structure"]
    L = ["# LearnGap AI: evaluation", "",
         "## 1. Concepts, prerequisites and linking (sample course, 11 lectures)", "",
         f"- Concepts found: {s['concepts_found']} (true lectures: {s['lectures']})",
         f"- Prerequisite edges: precision {s['prereq_precision']:.2f}, recall {s['prereq_recall']:.2f}, F1 {s['prereq_f1']:.2f}",
         f"- Question linked to the right concept: top-1 {s['question_link_top1']:.0%}, top-2 {s['question_link_top2']:.0%}",
         f"- Retrieval: right lecture in the top 3 results for {s['retrieval_hit_at_3']:.0%} of questions", "",
         "## 2. Root-cause diagnosis vs naive baseline (simulated students with planted gaps)", "",
         "| Setting | Root-cause top-1 | Naive top-1 | Root-cause precision@k | Naive precision@k |", "|---|---|---|---|---|"]
    for k, v in res["diagnosis"].items():
        L.append(f"| {k} | {v['root_cause_top1']:.0%} | {v['naive_top1']:.0%} | {v['root_cause_precision_at_k']:.0%} | {v['naive_precision_at_k']:.0%} |")
    L += ["", "## 3. Next-response prediction (simulated learners)", ""]
    for g, rows in res["tracking"].items():
        L += [f"**{g}**", "", "| Estimator | AUC | Log loss |", "|---|---|---|"]
        L += [f"| {k} | {v['auc']:.3f} | {v['log_loss']:.3f} |" for k, v in rows.items()] + [""]
    L += ["## 4. Calibration of the 90% interval", "", "| Evidence | Coverage of true mastery |", "|---|---|"]
    L += [f"| {k} | {v:.0%} |" for k, v in res["calibration_90pct_interval"].items()]
    L += ["", "Simulated data tests the algorithms, not real learners. The sample course is small and clean, so real course material will score lower."]
    return "\n".join(L)


if __name__ == "__main__":
    out = Path(__file__).resolve().parent.parent / "results"
    out.mkdir(exist_ok=True)
    r = run_all()
    (out / "evaluation.json").write_text(json.dumps(r, indent=1))
    md = to_markdown(r)
    (out / "evaluation.md").write_text(md, encoding="utf-8")
    print(md)
