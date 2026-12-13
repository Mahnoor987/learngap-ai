"""Search the student's own material. Every hit carries its file and slide/page.

Modes (the same chunks, different ways of scoring them):
  tfidf         keyword matching only
  lsa           related-words matching only (SVD of the course's own vocabulary)
  hybrid_lsa    0.6 keywords + 0.4 related words (works offline; the original method)
  dense         neural embeddings only (Gemini embedding model)
  hybrid_dense  0.7 neural embeddings + 0.3 keywords
  auto          hybrid_dense when an embedding model is available, otherwise hybrid_lsa
If the embedding call fails (no key, no internet, quota), search silently falls back to hybrid_lsa.
"""
from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .concepts import TextModel
from .llm import safe_embed

MODES = ("tfidf", "lsa", "hybrid_lsa", "dense", "hybrid_dense")
DENSE_WEIGHT = 0.7
DENSE_FLOOR = 0.45   # a hit needs this much embedding similarity ...
LEX_FLOOR = 0.08     # ... or this much keyword similarity (starting values: tune on real material)


class Retriever:
    def __init__(self, course: dict, llm=None, mode: str = "auto"):
        self.course = course
        self.chunks = [c for c in course["chunks"] if len(c["text"].strip()) >= 15]  # empty pages cannot be embedded
        self.llm = llm
        self.requested = mode
        self.mode_used = None
        texts = [c["text"] for c in self.chunks] or ["empty"]
        self.lex = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
        self.Xl = self.lex.fit_transform(texts)
        self.model = TextModel(texts) if len(texts) >= 4 else None
        self._dense = None
        self._dense_tried = False

    def _dense_matrix(self):
        if not self._dense_tried:
            self._dense_tried = True
            self._dense = safe_embed(self.llm, [c["text"] for c in self.chunks], "document")
        return self._dense

    def scores(self, query: str, mode: str):
        """Return (score array, mode actually used, filter array)."""
        n = len(self.chunks)
        lex = (self.Xl @ self.lex.transform([query]).T).toarray().ravel()
        lsa = self.model.Z @ self.model.embed([query])[0] if self.model is not None else np.zeros(n)
        if mode == "auto":
            mode = "hybrid_dense" if getattr(self.llm, "can_embed", False) else "hybrid_lsa"
        if mode in ("dense", "hybrid_dense"):
            M = self._dense_matrix()
            q = safe_embed(self.llm, [query], "query") if M is not None else None
            if M is None or q is None:
                mode = "hybrid_lsa"
            else:
                dense = M @ q[0]
                s = dense if mode == "dense" else DENSE_WEIGHT * dense + (1 - DENSE_WEIGHT) * lex
                return s, mode, (dense >= DENSE_FLOOR) | (lex >= LEX_FLOOR)
        if mode == "tfidf":
            return lex, mode, lex > 0.02
        if mode == "lsa":
            return lsa, mode, lsa > 0.1
        s = 0.6 * lex + 0.4 * lsa if self.model is not None else lex
        return s, "hybrid_lsa", s > 0.02

    def search(self, query: str, k: int = 5, kinds=None, mode: str | None = None):
        if not self.chunks:
            return []
        s, used, ok = self.scores(query, mode or self.requested)
        self.mode_used = used
        hits = []
        for i in np.argsort(s)[::-1]:
            c = self.chunks[i]
            if kinds and c["kind"] not in kinds:
                continue
            if not ok[i] or len(hits) >= k:
                if len(hits) >= k:
                    break
                continue
            hits.append({"score": float(s[i]), "doc": c["doc"], "locator": c["locator"], "text": c["text"], "kind": c["kind"],
                         "course": self.course["name"], "label": f"{c['doc']} · {c['locator']}"})
        return hits
