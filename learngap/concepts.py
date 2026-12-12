"""Concept discovery and prerequisite inference, built from the course text itself.

Pipeline
  1. TF-IDF + truncated SVD embeddings of every lecture chunk.
  2. Neighbouring chunks are blended slightly (lecture flow), then KMeans clusters the
     chunks; k is chosen with the silhouette score. Each cluster is a concept.
  3. Prerequisites: concept A -> B if A is taught earlier, the topics are related, and B's
     slides use A's vocabulary more than A's slides use B's (B builds on A).
"""
from __future__ import annotations

import re

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import normalize

from .llm import parse_json, safe_generate

_WORD = re.compile(r"[a-z][a-z\-]{2,}")


_NOISE = re.compile(r"\b(?:lecture|lec|slide|slides|week|chapter|page|part|section)\s*\d+\b|\(\d+/\d+\)", re.I)


def clean(text: str) -> str:
    """Drop slide numbering such as 'Lecture 4' or '(2/3)' that carries no meaning."""
    return _NOISE.sub(" ", text)


class TextModel:
    """Shared embedding space for slides, questions and search queries."""

    def __init__(self, texts: list[str]):
        texts = [clean(t) for t in texts]
        n = len(texts)
        self.vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True,
                                   min_df=2 if n >= 30 else 1, max_features=8000)
        self.X = self.vec.fit_transform(texts)
        dims = max(2, min(48, self.X.shape[1] - 1, n - 1))
        self.svd = TruncatedSVD(n_components=dims, random_state=0)
        self.Z = normalize(self.svd.fit_transform(self.X))
        self.terms = np.array(self.vec.get_feature_names_out())

    def embed(self, texts: list[str]) -> np.ndarray:
        return normalize(self.svd.transform(self.vec.transform([clean(t) for t in texts])))


def _smooth(Z: np.ndarray, doc_of: list[str], alpha: float = 0.3) -> np.ndarray:
    out = Z.copy()
    for i in range(len(Z)):
        nb = [j for j in (i - 1, i + 1) if 0 <= j < len(Z) and doc_of[j] == doc_of[i]]
        if nb:
            out[i] = (1 - alpha) * Z[i] + alpha * Z[nb].mean(axis=0)
    return normalize(out)


def _choose_k(Z: np.ndarray, k_min: int, k_max: int, seed: int = 0):
    """Pick k by silhouette; among near-ties (within 3%) prefer the smaller k."""
    runs = []
    for k in range(k_min, k_max + 1):
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(Z)
        if len(set(km.labels_)) < 2:
            continue
        runs.append((silhouette_score(Z, km.labels_), km, k))
    top = max(r[0] for r in runs)
    return min((r for r in runs if r[0] >= 0.97 * top), key=lambda r: r[2])


_BOILER = {"course", "lecture", "slide", "slides", "page", "example", "examples", "exercise", "exercises", "step", "steps",
           "note", "notes", "https", "http", "www", "com", "org", "edu", "pdf", "figure", "fig", "table", "solution", "proof",
           "theorem", "definition", "continued", "question", "questions", "summary", "recap", "agenda", "outline", "ml",
           "cis", "msds", "cid", "hw", "dr", "prof", "professor", "january", "february", "march", "april", "may", "june",
           "july", "august", "september", "october", "november", "december"}


def _usable_term(t: str) -> bool:
    """Keep terms made of real words: no page numbers, no boilerplate, nothing that is mostly digits."""
    words = t.split()
    return any(len(w) >= 3 and w.isalpha() for w in words) and not any(w in _BOILER for w in words) \
        and not any(re.search(r"\d", w) and len(w) > 4 for w in words)


def _name_from_keywords(kws: list[str]) -> str:
    good = [k for k in kws if _usable_term(k)]
    if not good:
        return "Miscellaneous"
    phrase = next((k for k in good if " " in k), None)
    if phrase:
        return phrase.title()
    return ", ".join(k.title() for k in good[:2])


def _top_terms(model: TextModel, rows: list[int], n: int = 8) -> list[str]:
    centroid = np.asarray(model.X[rows].mean(axis=0)).ravel()
    order = centroid.argsort()[::-1]
    picked: list[str] = []
    for idx in order:
        t = model.terms[idx]
        if not _usable_term(t) or any(t in p or p in t for p in picked):
            continue
        picked.append(t)
        if len(picked) == n:
            break
    return picked


def _title_of(text: str) -> str:
    first = text.strip().splitlines()[0] if text.strip() else ""
    first = re.sub(r"^#{1,6}\s+", "", first)   # a markdown heading from a notebook or notes file
    first = re.sub(r"^(?:lecture|lec|week|chapter|unit|module)\s*\d+\s*[:.\-\u2013]\s*", "", first, flags=re.I)
    first = re.sub(r"\s*\(\d+/\d+\)\s*$", "", first).strip()
    return first


def _good_title(t: str) -> bool:
    """A usable slide title is mostly plain letters; scrambled font-encoding output is not."""
    if t.startswith("(") or re.search(r"[\[\]{}|<>]", t) or len(re.findall(r"\b\w*[a-z][A-Z]\w*\b", t)) >= 2:
        return False
    letters = sum(ch.isalpha() or ch == " " for ch in t)
    return letters / max(1, len(t)) >= 0.8 and not re.fullmatch(r"[\d\W]+", t)


def _name_from_titles(texts: list[str]):
    from collections import Counter
    titles = [t for t in (_title_of(x) for x in texts) if 3 <= len(t) <= 60 and _good_title(t)]
    if not titles:
        return None
    t, n = Counter(titles).most_common(1)[0]
    return t if n >= 2 and n / len(texts) >= 0.5 else None


def discover_concepts(chunks: list[dict], k: int | None = None, seed: int = 0):
    """Cluster lecture chunks into concepts. Returns (concepts, TextModel)."""
    lec = [c for c in chunks if c["kind"] in ("slides", "notes") and not c.get("junk")]
    if len(lec) < 4:
        return [], None
    model = TextModel([c["text"] for c in lec])
    Z = _smooth(model.Z, [c["doc"] for c in lec])
    if k is None:
        k_max = max(3, min(40, len(lec) // 2))
        k_min = max(2, min(k_max, len(lec) // 12 or 2))
        _, km, k = _choose_k(Z, k_min, k_max, seed)
    else:
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(Z)
    labels = km.labels_
    n_orders = max(c["order"] for c in lec) or 1
    concepts = []
    for lab in sorted(set(labels)):
        rows = [i for i, l in enumerate(labels) if l == lab]
        if len(rows) < 2 and len(lec) > 12:
            continue  # tiny clusters are noise
        kws = _top_terms(model, rows)
        orders = [lec[i]["order"] for i in rows]
        concepts.append({
            "id": f"c{len(concepts) + 1}",
            "name": _name_from_titles([lec[i]["text"] for i in rows]) or _name_from_keywords(kws),
            "keywords": kws,
            "chunk_ids": [lec[i]["id"] for i in rows],
            "position": float(np.mean(orders)) / n_orders,
            "first": float(min(orders)) / n_orders,
        })
    concepts.sort(key=lambda c: c["first"])
    for i, c in enumerate(concepts, 1):
        c["id"] = f"c{i}"
    return concepts, model


def _unique_names(concepts: list[dict]):
    seen: dict[str, int] = {}
    for c in concepts:
        key = c["name"].lower()
        if key in seen:
            extra = next((k for k in c["keywords"] if _usable_term(k) and k.lower() not in key), None)
            c["name"] = f"{c['name']} ({extra.title()})" if extra else f"{c['name']} ({seen[key] + 1})"
        seen[key] = seen.get(key, 0) + 1


def name_concepts_with_llm(llm, concepts: list[dict], chunks_by_id: dict, batch: int = 20) -> dict:
    """Ask the model to name each topic and say whether it is a study topic at all.

    Clusters that are mostly course admin, title slides, references or acknowledgements are removed from the topic list
    (their slides stay searchable). If the model would remove more than 40% of the topics, it is ignored as unreliable.
    Falls back to the keyword names when the model is offline or fails. Returns {"named": n, "dropped": n}.
    """
    from collections import Counter
    named: dict[str, dict] = {}
    for s in range(0, len(concepts), batch):
        brief = []
        for c in concepts[s:s + batch]:
            texts = [chunks_by_id[i]["text"] for i in c["chunk_ids"] if i in chunks_by_id]
            titles = [t for t, _ in Counter(_title_of(x) for x in texts).most_common(4) if 3 <= len(t) <= 70 and _good_title(t)]
            brief.append({"id": c["id"], "keywords": [k for k in c["keywords"] if _usable_term(k)][:8], "slide_titles": titles,
                          "samples": [re.sub(r"\s+", " ", x)[:220] for x in texts[:3]]})
        prompt = ("These are groups of lecture slides from one university data science course. For each group give: "
                  "\"name\": the specific topic a student would study, 2-5 words, Title Case, e.g. \"Gini Impurity For Decision Trees\" "
                  "(never a person's name, date, page number, URL, or generic words like 'Introduction' alone); "
                  "\"topic\": true if it teaches course content, false if it is mostly course logistics, a title or agenda slide, "
                  "references or citations, acknowledgements, or instructions. Names must be different from each other. "
                  "Return JSON only: {\"c1\": {\"name\": \"...\", \"topic\": true}, ...}.\n" + str(brief))
        reply = safe_generate(llm, prompt, json_mode=True)
        if not reply:
            continue
        try:
            data = parse_json(reply)
        except Exception:
            continue
        for c in concepts[s:s + batch]:
            v = data.get(c["id"]) if isinstance(data, dict) else None
            if isinstance(v, dict) and isinstance(v.get("name"), str) and v["name"].strip():
                named[c["id"]] = v
    if not named:
        return {"named": 0, "dropped": 0}
    drop = {i for i, v in named.items() if v.get("topic") is False}
    if len(drop) > 0.4 * len(concepts):
        drop = set()
    for c in concepts:
        if c["id"] in named:
            c["name"] = named[c["id"]]["name"].strip()
    n_named = len(named)
    if drop:
        concepts[:] = [c for c in concepts if c["id"] not in drop]
    return {"named": n_named, "dropped": len(drop)}


def concept_centroids(model: TextModel, chunks: list[dict], concepts: list[dict]) -> np.ndarray:
    lec = [c for c in chunks if c["kind"] in ("slides", "notes") and not c.get("junk")]
    idx = {c["id"]: i for i, c in enumerate(lec)}
    cents = []
    for c in concepts:
        rows = [idx[i] for i in c["chunk_ids"] if i in idx]
        cents.append(model.Z[rows].mean(axis=0))
    return normalize(np.array(cents))


def infer_prerequisites(model: TextModel, chunks: list[dict], concepts: list[dict],
                        max_in: int = 3, min_sim: float = 0.10, min_asym: float = -0.1,
                        w_asym: float = 0.5) -> list[dict]:
    """Prerequisite edges A -> B (learn A before B)."""
    lec = [c for c in chunks if c["kind"] in ("slides", "notes") and not c.get("junk")]
    by_id = {c["id"]: c for c in lec}
    cents = concept_centroids(model, chunks, concepts)
    sim = cents @ cents.T
    toks = {c["id"]: [set(_WORD.findall(by_id[i]["text"].lower())) for i in c["chunk_ids"] if i in by_id] for c in concepts}

    def usage(a, b):  # share of b's chunks that mention a's key terms
        keys = [k for k in a["keywords"][:6] for k in k.split()]
        keys = {k for k in keys if len(k) > 3}
        rows = toks[b["id"]]
        if not rows or not keys:
            return 0.0
        return float(np.mean([bool(keys & r) for r in rows]))

    # Some courses (tools, software) have topics that share few words, so no pair reaches the similarity floor.
    # Then the floor drops to the middle of this course's own similarities, and a link must also show that the later
    # topic really uses the earlier topic's terms (asymmetry above zero).
    pairs = [float(sim[i, j]) for i, a in enumerate(concepts) for j, b in enumerate(concepts)
             if i != j and a["position"] + 0.02 < b["position"]]
    sparse = bool(pairs) and float(np.percentile(pairs, 75)) < min_sim
    floor = float(np.percentile(pairs, 40)) if sparse else min_sim
    need_asym = 0.05 if sparse else min_asym

    cand: dict[str, list] = {c["id"]: [] for c in concepts}
    for i, a in enumerate(concepts):
        for j, b in enumerate(concepts):
            if i == j or not (a["position"] + 0.02 < b["position"]):
                continue
            asym = usage(a, b) - usage(b, a)
            s = float(sim[i, j])
            if asym > need_asym and s > floor:
                cand[b["id"]].append(((1 - w_asym) * s + w_asym * asym, a["id"]))
    edges = []
    for dst, lst in cand.items():
        for score, src in sorted(lst, reverse=True)[:max_in]:
            edges.append({"src": src, "dst": dst, "score": round(score, 3), "source": "auto"})
    return edges


def map_text(model: TextModel, centroids: np.ndarray, concepts: list[dict], text: str,
             top: int = 2, min_sim: float = 0.15):
    """Link a question or answer to concepts. Returns [(concept_id, weight)] summing to 1."""
    v = model.embed([text])[0]
    sims = centroids @ v
    order = np.argsort(sims)[::-1][:top]
    keep = [(concepts[i]["id"], float(sims[i])) for i in order if sims[i] >= min_sim]
    if not keep:
        i = int(np.argmax(sims))
        keep = [(concepts[i]["id"], float(sims[i]))]
    tot = sum(s for _, s in keep) or 1.0
    return [(cid, s / tot) for cid, s in keep]


def build_course_model(course: dict):
    """Rebuild the embedding model for a processed course (deterministic)."""
    lec = [c for c in course["chunks"] if c["kind"] in ("slides", "notes") and not c.get("junk")]
    if len(lec) < 4 or not course["concepts"]:
        return None, None
    model = TextModel([c["text"] for c in lec])
    return model, concept_centroids(model, course["chunks"], course["concepts"])
