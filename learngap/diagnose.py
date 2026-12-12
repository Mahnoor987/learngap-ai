"""Root-cause diagnosis on the prerequisite graph.

A concept is a *symptom* if it is weak. A weak concept is a *root cause* if none of
its (transitive, up to 3 steps) prerequisites is weak. Roots are ranked by impact:
the summed shortfall (1 - mastery) of the weak concepts that depend on them, damped
by distance. The naive baseline just lists the lowest scores.
"""
from __future__ import annotations

import networkx as nx

WEAK_BELOW = 0.70  # below Proficient
DAMP = 0.8


def build_graph(course: dict) -> nx.DiGraph:
    g = nx.DiGraph()
    for c in course["concepts"]:
        g.add_node(c["id"], name=c["name"])
    for e in course["edges"]:
        if e["src"] in g and e["dst"] in g:
            g.add_edge(e["src"], e["dst"], score=e.get("score", 1.0))
    # keep it a DAG even after manual edits
    while not nx.is_directed_acyclic_graph(g):
        cyc = nx.find_cycle(g)
        weakest = min(cyc, key=lambda uv: g.edges[uv].get("score", 1.0))
        g.remove_edge(*weakest)
    return g


def _ancestors(g, node, depth=3):
    seen, frontier = {}, {node}
    for d in range(1, depth + 1):
        nxt = set()
        for n in frontier:
            for p in g.predecessors(n):
                if p not in seen:
                    seen[p] = d
                    nxt.add(p)
        frontier = nxt
    return seen


def naive_weakest(est: dict, k: int = 5):
    """Baseline: simply the lowest-scoring concepts."""
    rated = [(cid, e["mean"]) for cid, e in est.items() if e["level"] != "none"]
    return [cid for cid, _ in sorted(rated, key=lambda x: x[1])[:k]]


def root_causes(g: nx.DiGraph, est: dict, weak_below: float = WEAK_BELOW):
    """Return ranked list of dicts: {concept, impact, affected: [(concept, distance)]}."""
    weak = {c for c, e in est.items() if e["level"] != "none" and e["mean"] < weak_below}
    roots = {c for c in weak if not any(a in weak for a in _ancestors(g, c))}
    out = []
    for r in roots:
        affected = []
        impact = (1 - est[r]["mean"])
        for d in weak:
            if d == r:
                continue
            anc = _ancestors(g, d)
            if r in anc:
                affected.append((d, anc[r]))
                impact += (1 - est[d]["mean"]) * (DAMP ** anc[r])
        out.append({"concept": r, "impact": impact, "affected": sorted(affected, key=lambda x: x[1])})
    return sorted(out, key=lambda x: x["impact"], reverse=True)


def rank_study_targets(g: nx.DiGraph, est: dict, k: int | None = None):
    """Concept ids in the order to study: roots first, then their dependents, then other weak ones."""
    order, seen = [], set()
    for rc in root_causes(g, est):
        for cid in [rc["concept"]] + [d for d, _ in rc["affected"]]:
            if cid not in seen:
                order.append(cid)
                seen.add(cid)
    rest = [c for c in naive_weakest(est, k=len(est)) if c not in seen and est[c]["mean"] < 0.85]
    order += rest
    # unknowns last: they need evidence rather than study
    return order[:k] if k else order
