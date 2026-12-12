"""Leave-one-out check on the student's own graded work.

For every graded item that is linked to topics: hide it, estimate those topics from all the OTHER evidence,
predict the item's score, and compare with what really happened. Baseline: the average score of the other items.
Only aggregate numbers are written, never question text or marks, so the result file is safe to share.

    python -m learngap.evaluate_real
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import config, mastery


def run(data_dir: Path | None = None) -> dict:
    data_dir = data_dir or config.data_dir()
    rows = []
    for f in sorted(data_dir.glob("*.json")):
        try:
            c = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(c, dict) or "items" not in c or "concepts" not in c:
            continue
        pool = [i for i in c["items"] if i.get("earned") is not None and i.get("max") and not i.get("superseded")]
        for it in pool:
            if not it.get("concepts"):
                continue
            rest = [i for i in c["items"] if i is not it]
            est = mastery.estimate({**c, "items": rest})
            w = [(cid, wt) for cid, wt in it["concepts"] if cid in est and est[cid]["level"] != "none"]
            others = [i["earned"] / i["max"] for i in pool if i is not it]
            if not others:
                continue
            base = float(np.mean(others))
            pred = float(sum(est[cid]["mean"] * wt for cid, wt in w) / sum(wt for _, wt in w)) if w else base
            rows.append({"actual": it["earned"] / it["max"], "model": pred, "baseline": base, "covered": bool(w)})
    if not rows:
        return {"n": 0}
    a = np.array([r["actual"] for r in rows]); m = np.array([r["model"] for r in rows]); b = np.array([r["baseline"] for r in rows])
    cov = np.array([r["covered"] for r in rows])
    out = {"n": len(rows), "n_with_topic_evidence": int(cov.sum()),
           "mae_model": float(np.abs(a - m).mean()), "mae_baseline": float(np.abs(a - b).mean()),
           "corr_model": float(np.corrcoef(a, m)[0, 1]) if m.std() > 0 and a.std() > 0 else None}
    if cov.sum() >= 3:
        out["mae_model_covered"] = float(np.abs(a[cov] - m[cov]).mean())
        out["mae_baseline_covered"] = float(np.abs(a[cov] - b[cov]).mean())
    return out


def main():
    r = run()
    lines = ["# Leave-one-out check on real graded work", ""]
    if not r["n"]:
        lines.append("No linked graded items found.")
    else:
        lines += [f"- Items tested: {r['n']} (of which {r['n_with_topic_evidence']} had other evidence on the same topic)",
                  f"- Mean absolute error, topic model: {r['mae_model']:.3f} (as a fraction of the item's marks)",
                  f"- Mean absolute error, plain average of other items: {r['mae_baseline']:.3f}"]
        if r.get("mae_model_covered") is not None:
            lines += [f"- Only items with other evidence on their topic: model {r['mae_model_covered']:.3f} vs average {r['mae_baseline_covered']:.3f}"]
        if r.get("corr_model") is not None:
            lines.append(f"- Correlation between predicted and actual: {r['corr_model']:.2f}")
        lines += ["", "Small sample: treat as a sanity check, not as proof."]
    out = Path("results") / "real_data_eval.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
