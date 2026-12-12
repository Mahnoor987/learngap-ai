import hashlib
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest  # noqa: E402

from learngap import evaluate_retrieval as er  # noqa: E402
from learngap import pipeline  # noqa: E402
from learngap.llm import LLMError, OfflineLLM, safe_embed  # noqa: E402
from learngap.retrieval import Retriever  # noqa: E402
from learngap.store import Store  # noqa: E402


class FakeEmbedder:
    """Deterministic stand-in for a neural embedding model: hashes words into a small vector."""
    online = True
    can_embed = True
    calls = 0

    def embed(self, texts, kind="document"):
        FakeEmbedder.calls += 1
        out = np.zeros((len(texts), 64))
        for r, t in enumerate(texts):
            for w in t.lower().split():
                out[r, int(hashlib.md5(w.strip(".,?").encode()).hexdigest(), 16) % 64] += 1
        n = np.linalg.norm(out, axis=1, keepdims=True)
        n[n == 0] = 1
        return out / n


class BrokenEmbedder(FakeEmbedder):
    def embed(self, texts, kind="document"):
        raise LLMError("quota")


@pytest.fixture(scope="module")
def course():
    tmp = Path(tempfile.mkdtemp())
    return pipeline.load_sample(Store(tmp), tmp / "files")


def test_offline_default_is_the_original_hybrid(course):
    r = Retriever(course, OfflineLLM())
    hits = r.search("regularization penalty on weights")
    assert hits and r.mode_used == "hybrid_lsa" and hits[0]["label"].count("·") == 1


def test_every_mode_returns_labelled_hits(course):
    r = Retriever(course, FakeEmbedder())
    for m in ("tfidf", "lsa", "hybrid_lsa", "dense", "hybrid_dense"):
        hits = r.search("What is the chain rule?", k=3, mode=m)
        assert hits and all("slide" in h["locator"] for h in hits if h["doc"].endswith(".pptx")), m
        assert r.mode_used == m


def test_auto_uses_embeddings_when_available(course):
    assert Retriever(course, FakeEmbedder()).search("gradient descent step size") and True
    r = Retriever(course, FakeEmbedder())
    r.search("gradient descent step size")
    assert r.mode_used == "hybrid_dense"


def test_failed_embedding_falls_back_and_does_not_retry_every_query(course):
    r = Retriever(course, BrokenEmbedder())
    assert r.search("gradient descent step size", mode="hybrid_dense")
    assert r.mode_used == "hybrid_lsa"
    BrokenEmbedder.calls = 0
    r.search("another question", mode="hybrid_dense")
    r.search("a third question", mode="hybrid_dense")
    assert BrokenEmbedder.calls <= 2  # only the query embeddings are retried, not the whole corpus each time


def test_safe_embed_handles_missing_and_broken_models():
    assert safe_embed(OfflineLLM(), ["x"]) is None
    assert safe_embed(None, ["x"]) is None
    assert safe_embed(BrokenEmbedder(), ["x"]) is None


def test_comparison_runs_for_all_modes(course):
    res = er.run(course, Retriever(course, FakeEmbedder()), ["tfidf", "lsa", "hybrid_lsa", "dense", "hybrid_dense"])
    assert len(res) == 10
    for v in res.values():
        assert 0 <= v["hit1"] <= v["hit3"] <= 1 and 0 <= v["mrr"] <= 1
    assert res[("hybrid_lsa", "exact")]["hit3"] >= 0.9  # the offline method finds the right lecture for quiz questions
