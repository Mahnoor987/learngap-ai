"""LLM access behind one small interface.

The app works fully offline (extractive answers, rule-based question generation).
When GEMINI_API_KEY is set, the same calls go to Gemini. Responses are cached on
disk so repeated work does not use up the free-tier quota.
"""
from __future__ import annotations

import hashlib
import os
import json
import re
import time

from . import config


class LLMError(Exception):
    pass


def parse_json(text: str):
    """Parse JSON from a model reply, tolerating code fences and stray prose."""
    if text is None:
        raise ValueError("empty reply")
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t, flags=re.S)
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        m = re.search(r"(\{.*\}|\[.*\])", t, flags=re.S)
        if not m:
            raise
        return json.loads(m.group(1))


class OfflineLLM:
    name = "offline"
    online = False
    last_error = None
    can_embed = False

    def embed(self, texts, kind="document"):
        raise LLMError("No embedding model configured")

    def generate(self, prompt, system=None, images=None, json_mode=False):
        raise LLMError("No language model configured")


_FATAL = ("PERMISSION_DENIED", "NOT_FOUND", "INVALID_ARGUMENT", "UNAUTHENTICATED", "API_KEY_INVALID", "403", "404")


def short_error(e) -> str:
    """One readable line from a long API error."""
    t = str(e)
    import re as _re
    m = _re.search(r"'message': '([^']+)'", t)
    return (m.group(1) if m else t).strip()[:220]


class GeminiLLM:
    online = True
    last_error = None
    can_embed = True
    EMBED_DIMS = 768

    def __init__(self, key: str, model: str):
        from google import genai  # imported here so offline use needs no SDK

        saved = config.data_dir() / "gemini_model.txt"
        if not os.getenv("GEMINI_MODEL") and saved.exists():
            try:
                model = saved.read_text(encoding="utf-8").strip() or model  # the model that worked last time
            except Exception:
                pass
        self.name = f"gemini:{model}"
        self.model = model
        try:
            from google.genai import types as _t

            self._client = genai.Client(api_key=key, http_options=_t.HttpOptions(timeout=90_000))  # never wait more than 90 s for one call
        except Exception:
            self._client = genai.Client(api_key=key)
        self._cache_path = config.data_dir() / "llm_cache.json"
        try:
            self._cache = json.loads(self._cache_path.read_text(encoding="utf-8"))
        except Exception:
            self._cache = {}
        self._emb_path = config.data_dir() / "embed_cache.json"
        self._emb = None  # loaded on first use

    @staticmethod
    def _rank(name: str):
        """Higher is better: stable over preview, newer version, plain flash over variants."""
        import re as _re
        m = _re.search(r"gemini-(\d+(?:\.\d+)?)", name)
        ver = float(m.group(1)) if m else 0.0
        return (ver, "preview" not in name and "exp" not in name, -len(name))

    def pick_model(self) -> str | None:
        """Ask the API which models this key may use and choose the best 'flash' text model."""
        skip = ("lite", "image", "tts", "live", "audio", "embedding", "robotics", "computer", "vision", "gemma", "learnlm")
        names = []
        for m in self._client.models.list():
            acts = getattr(m, "supported_actions", None) or getattr(m, "supportedActions", None) or []
            nm = (getattr(m, "name", "") or "").replace("models/", "")
            if "generateContent" in acts and "flash" in nm and not any(x in nm for x in skip):
                names.append(nm)
        return max(names, key=self._rank) if names else None

    def _switch_model(self) -> bool:
        try:
            best = self.pick_model()
        except Exception as e:
            self.last_error = short_error(e)
            return False
        if not best or best == self.model:
            return False
        self.model, self.name = best, f"gemini:{best}"
        try:
            (config.data_dir() / "gemini_model.txt").write_text(best, encoding="utf-8")
        except Exception:
            pass
        return True

    def _save_cache(self):
        try:
            self._cache_path.write_text(json.dumps(self._cache), encoding="utf-8")
        except Exception:
            pass

    def embed(self, texts, kind="document"):
        """Unit-length embedding vectors (one row per text). Cached on disk so each text is only sent once."""
        import numpy as np
        from google.genai import types

        if self._emb is None:
            try:
                self._emb = json.loads(self._emb_path.read_text(encoding="utf-8"))
            except Exception:
                self._emb = {}
        model = config.gemini_embed_model()
        task = "RETRIEVAL_DOCUMENT" if kind == "document" else "RETRIEVAL_QUERY"
        keys = [hashlib.sha256(f"{model}|{task}|{t}".encode()).hexdigest() for t in texts]
        missing = [i for i, k in enumerate(keys) if k not in self._emb]
        for s in range(0, len(missing), 50):
            batch = missing[s:s + 50]
            last = None
            for attempt in range(4):
                try:
                    resp = self._client.models.embed_content(
                        model=model, contents=[texts[i] for i in batch],
                        config=types.EmbedContentConfig(task_type=task, output_dimensionality=self.EMBED_DIMS))
                    vecs = [e.values for e in resp.embeddings]
                    if len(vecs) != len(batch):
                        raise LLMError("embedding count mismatch")
                    for i, v in zip(batch, vecs):
                        self._emb[keys[i]] = [round(float(x), 4) for x in v]
                    break
                except Exception as e:  # network, quota
                    last = e
                    self.last_error = short_error(e)
                    if any(f in str(e) for f in _FATAL) or "RESOURCE_EXHAUSTED" in str(e) or "429" in str(e):
                        raise LLMError(str(last))  # quota used up or bad key: waiting and retrying will not help
                    time.sleep(2 * (attempt + 1))
            else:
                raise LLMError(str(last))
        if missing:
            try:
                self._emb_path.write_text(json.dumps(self._emb), encoding="utf-8")
            except Exception:
                pass
        m = np.array([self._emb[k] for k in keys], dtype=float)
        norm = np.linalg.norm(m, axis=1, keepdims=True)
        norm[norm == 0] = 1.0
        return m / norm

    def generate(self, prompt, system=None, images=None, json_mode=False):
        from google.genai import types

        key = hashlib.sha256(
            json.dumps([self.model, system, prompt, json_mode, [len(i[0]) for i in (images or [])]]).encode()
        ).hexdigest()
        if not images and key in self._cache:
            return self._cache[key]
        parts = [prompt]
        for data, mime in images or []:
            parts.append(types.Part.from_bytes(data=data, mime_type=mime))
        cfg = types.GenerateContentConfig(
            system_instruction=system,
            response_mime_type="application/json" if json_mode else None,
            temperature=0.3,
        )
        last = None
        switched = False
        for attempt in range(4):
            try:
                resp = self._client.models.generate_content(model=self.model, contents=parts, config=cfg)
                text = resp.text or ""
                if not images:
                    self._cache[key] = text
                    self._save_cache()
                self.last_error = None
                return text
            except Exception as e:  # network, quota, safety
                last = e
                self.last_error = short_error(e)
                if "NOT_FOUND" in str(e) and not switched and self._switch_model():
                    switched = True  # the model name was wrong for this key: use one it really has
                    continue
                if any(f in str(e) for f in _FATAL) or "RESOURCE_EXHAUSTED" in str(e) or "429" in str(e):
                    break  # wrong key or model, or the free quota is used up: retrying in a few seconds will not help
                time.sleep(2 * (attempt + 1))
        raise LLMError(str(last))


_llm = None


def get_llm(refresh: bool = False):
    global _llm
    if _llm is None or refresh:
        key = config.gemini_key()
        if key:
            try:
                _llm = GeminiLLM(key, config.gemini_model())
            except Exception:
                _llm = OfflineLLM()
        else:
            _llm = OfflineLLM()
    return _llm


def safe_generate(llm, prompt, system=None, images=None, json_mode=False):
    """Return the model reply, or None if offline or the call failed."""
    if llm is None or not getattr(llm, "online", False):
        return None
    try:
        return llm.generate(prompt, system=system, images=images, json_mode=json_mode)
    except LLMError:
        return None


def safe_embed(llm, texts, kind="document"):
    """Embedding matrix, or None if the model is offline or the call failed."""
    if llm is None or not getattr(llm, "can_embed", False):
        return None
    try:
        return llm.embed(texts, kind)
    except LLMError:
        return None


def health(llm):
    """Really try the model once. Returns (ok, message). 'Key present' is not the same as 'key works'."""
    if llm is None or not getattr(llm, "online", False):
        return False, "No API key found in the .env file."
    problems = []
    try:
        r = llm.generate("Reply with the single word OK.")
        if "ok" not in (r or "").lower():
            problems.append(f"unexpected reply: {r[:60]!r}")
    except LLMError as e:
        problems.append("text model: " + short_error(e))
    if getattr(llm, "can_embed", False):
        try:
            llm.embed(["connection test"], "query")
        except LLMError as e:
            problems.append("embedding model: " + short_error(e))
    return (not problems), ("Working: text and embeddings both answered." if not problems else " | ".join(problems))
