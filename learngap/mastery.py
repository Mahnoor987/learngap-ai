"""Bayesian mastery estimates with uncertainty, plus classic Bayesian Knowledge Tracing.

Each concept has a Beta(a, b) belief about the student's probability of success.
Every graded question or diagnostic answer adds fractional evidence:
    a += weight * score,  b += weight * (1 - score)
Evidence is down-weighted when old (half-life 60 days) and when a question covers
several concepts (its weight is split between them). The prior is shrunk toward the
course average so a single item cannot swing a concept to 0% or 100%.
"""
from __future__ import annotations

import itertools
import math
import time

import numpy as np
from scipy.stats import beta as beta_dist

HALF_LIFE_DAYS = 60.0
PRIOR_STRENGTH = 2.0
EVIDENCE_PER_ITEM = 4.0  # one graded question is worth about four yes/no trials
EVIDENCE_PER_ANSWER = 1.0  # a multiple-choice answer is a single yes/no trial
MIN_EVIDENCE = 1.5   # below this the tool says "not enough evidence"


def confidence(lo: float, hi: float) -> str:
    """How much to trust the estimate, from the width of its 90% interval."""
    w = hi - lo
    return "high" if w <= 0.30 else "medium" if w <= 0.50 else "low"


def level_key(mean: float, lo: float, hi: float, n_eff: float) -> str:
    if n_eff < MIN_EVIDENCE:
        return "none"
    if mean >= 0.85:
        return "strong"
    if mean >= 0.70:
        return "prof"
    if mean >= 0.50:
        return "dev"
    return "weak"


def _decay(ts: float | None, now: float) -> float:
    if not ts:
        return 1.0
    age_days = max(0.0, (now - ts) / 86400.0)
    return 0.5 ** (age_days / HALF_LIFE_DAYS)


def collect_evidence(course: dict, now: float | None = None):
    """List of (concept_id, score, n_eff) from graded items and diagnostic answers."""
    now = now or time.time()
    ev = []
    for it in course["items"]:
        if it.get("superseded") or it.get("earned") is None or not it.get("max"):
            continue
        frac = max(0.0, min(1.0, it["earned"] / it["max"]))
        size = 0.5 + 0.5 * min(it["max"], 10.0) / 10.0
        dec = _decay(it.get("ts"), now)
        for cid, w in it.get("concepts", []):
            ev.append((cid, frac, EVIDENCE_PER_ITEM * w * size * dec))
    for a in course["answers"]:
        ev.append((a["concept"], a["score"], EVIDENCE_PER_ANSWER * a.get("weight", 1.0) * _decay(a.get("ts"), now)))
    return ev


def estimate(course: dict, now: float | None = None) -> dict:
    """Return {concept_id: {mean, lo, hi, n_eff, level, n_items}}."""
    ev = collect_evidence(course, now)
    per: dict[str, list] = {c["id"]: [] for c in course["concepts"]}
    for cid, s, w in ev:
        if cid in per:
            per[cid].append((s, w))
    tot_w = sum(w for lst in per.values() for _, w in lst)
    m0 = (sum(s * w for lst in per.values() for s, w in lst) + 0.5 * 2) / (tot_w + 2) if tot_w else 0.5
    out = {}
    for cid, lst in per.items():
        a = PRIOR_STRENGTH * m0 + sum(s * w for s, w in lst)
        b = PRIOR_STRENGTH * (1 - m0) + sum((1 - s) * w for s, w in lst)
        n_eff = sum(w for _, w in lst)
        mean = a / (a + b)
        lo, hi = float(beta_dist.ppf(0.05, a, b)), float(beta_dist.ppf(0.95, a, b))
        out[cid] = {"mean": mean, "lo": lo, "hi": hi, "n_eff": n_eff, "n_items": len(lst),
                    "level": level_key(mean, lo, hi, n_eff), "confidence": confidence(lo, hi)}
    return out


def course_mastery(course: dict, est: dict | None = None) -> dict:
    """Course-level mean and an interval from concept variances (coverage weighted)."""
    est = est or estimate(course)
    if not est:
        return {"mean": 0.5, "lo": 0.0, "hi": 1.0, "level": "none"}
    sizes = {c["id"]: len(c["chunk_ids"]) for c in course["concepts"]}
    ids = list(est)
    w = np.array([sizes.get(i, 1) for i in ids], float)
    w /= w.sum()
    means = np.array([est[i]["mean"] for i in ids])
    sds = np.array([(est[i]["hi"] - est[i]["lo"]) / 3.29 for i in ids])  # 90% interval -> sd
    mean = float((w * means).sum())
    sd = float(math.sqrt((w ** 2 * sds ** 2).sum()))
    lo, hi = max(0.0, mean - 1.645 * sd), min(1.0, mean + 1.645 * sd)
    n_eff = sum(e["n_eff"] for e in est.values())
    return {"mean": mean, "lo": lo, "hi": hi, "level": level_key(mean, lo, hi, n_eff), "confidence": confidence(lo, hi)}


# ---------------------------------------------------------------- BKT
class BKT:
    """Classic four-parameter Bayesian Knowledge Tracing for one skill."""

    def __init__(self, p_init=0.3, p_learn=0.15, p_slip=0.1, p_guess=0.2):
        self.p_init, self.p_learn, self.p_slip, self.p_guess = p_init, p_learn, p_slip, p_guess

    def p_correct(self, pl: float) -> float:
        return pl * (1 - self.p_slip) + (1 - pl) * self.p_guess

    def update(self, pl: float, correct: bool) -> float:
        if correct:
            post = pl * (1 - self.p_slip) / (pl * (1 - self.p_slip) + (1 - pl) * self.p_guess)
        else:
            post = pl * self.p_slip / (pl * self.p_slip + (1 - pl) * (1 - self.p_guess))
        return post + (1 - post) * self.p_learn

    def trace(self, seq):
        """P(learned) before each response, so predictions never see the answer."""
        pl, out = self.p_init, []
        for c in seq:
            out.append(pl)
            pl = self.update(pl, bool(c))
        return out

    def loglik(self, seqs) -> float:
        ll = 0.0
        for seq in seqs:
            for pl, c in zip(self.trace(seq), seq):
                p = min(max(self.p_correct(pl), 1e-6), 1 - 1e-6)
                ll += math.log(p if c else 1 - p)
        return ll


def fit_bkt(seqs) -> BKT:
    """Coarse grid search maximum-likelihood fit (guess and slip capped at 0.3)."""
    best, best_ll = BKT(), -1e18
    for pi, pt, ps, pg in itertools.product([0.1, 0.3, 0.5], [0.05, 0.15, 0.3], [0.05, 0.15, 0.3], [0.05, 0.15, 0.3]):
        m = BKT(pi, pt, ps, pg)
        ll = m.loglik(seqs)
        if ll > best_ll:
            best, best_ll = m, ll
    return best


def history(course: dict, points: int = 6) -> list[tuple[float, float]]:
    """Course mastery over time: [(timestamp, mean)], re-estimated as of each moment evidence arrived."""
    stamps = sorted({i["ts"] for i in course["items"] if i.get("ts") and i.get("earned") is not None}
                    | {a["ts"] for a in course["answers"]})
    if not stamps:
        return []
    if len(stamps) > points:
        step = len(stamps) / points
        stamps = [stamps[min(len(stamps) - 1, int((k + 1) * step) - 1)] for k in range(points)]
    out = []
    for t in stamps:
        sub = {**course,
               "items": [i for i in course["items"] if i.get("ts", 0) <= t],
               "answers": [a for a in course["answers"] if a["ts"] <= t]}
        out.append((t, course_mastery(sub, estimate(sub, now=t))["mean"]))
    return out
