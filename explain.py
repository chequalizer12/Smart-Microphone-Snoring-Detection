"""
explain.py
==========

Permutation-based Shapley-style feature-importance analysis for the trained
MLP. For each of the 32 input features, permute that feature across the
test set, measure the drop in cross-entropy relative to the un-permuted
baseline, and report the drop as the attribution.

The procedure is model-agnostic (it does not rely on gradients) and runs
in a few seconds on the full test split. Output:

    permutation_importance.json  ranked list of (feature, drop)
    permutation_importance.png   bar chart ranked top-to-bottom

Matches Snippet 8 in the Supporting Material (Section 2.8). The resulting
ranking reproduces Figure 4 of the paper, which places spectral-centroid
variability and zero-crossing-rate variability above every MFCC coefficient.

Usage
-----
    python explain.py                       # assumes ./corpus and models/mlp.npz
    python explain.py --top 10              # only plot the 10 most important
    python explain.py --repeats 30          # permutation repeats (default 30)

COM748 Masters Research Project - Samer Ali (B020044603)
Ulster University, MSc Computer Science and Technology.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from features import (
    FEATURE_NAMES,
    apply_standardiser,
    extract_feature_matrix,
    stratified_split,
)
from train_mlp import mlp_forward
from train_svm import load_corpus


# ---------------------------------------------------------------------------
#  Cross-entropy helper
# ---------------------------------------------------------------------------
def _xent(yhat: np.ndarray, y: np.ndarray) -> float:
    yhat = np.clip(yhat, 1e-9, 1.0 - 1e-9)
    return float(-np.mean(y * np.log(yhat) + (1 - y) * np.log(1 - yhat)))


# ---------------------------------------------------------------------------
#  Permutation importance (Snippet 8)
# ---------------------------------------------------------------------------
def permutation_importance(X: np.ndarray, y: np.ndarray, P: dict,
                           n_repeats: int = 30,
                           rng: np.random.Generator | None = None
                           ) -> np.ndarray:
    """Return a length-d vector of cross-entropy drops, one per feature."""
    rng = rng or np.random.default_rng(42)
    base = _xent(mlp_forward(X, P)[0].flatten(), y)
    n, d = X.shape
    deltas = np.zeros(d, dtype=np.float32)
    for j in range(d):
        drop = 0.0
        for _ in range(n_repeats):
            Xp = X.copy()
            Xp[:, j] = rng.permutation(Xp[:, j])
            drop += _xent(mlp_forward(Xp, P)[0].flatten(), y) - base
        deltas[j] = drop / n_repeats
    return deltas


# ---------------------------------------------------------------------------
#  Plotting
# ---------------------------------------------------------------------------
def plot_importance(deltas: np.ndarray, feature_names: list[str],
                    out_path: str, top_k: int | None = None) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    order = np.argsort(deltas)[::-1]
    if top_k is not None:
        order = order[:top_k]
    names = [feature_names[i] for i in order]
    values = deltas[order]

    fig, ax = plt.subplots(figsize=(8.5, 0.35 * len(order) + 1.2))
    y_pos = np.arange(len(order))
    ax.barh(y_pos, values, color="#2a6db2")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names)
    ax.invert_yaxis()
    ax.set_xlabel("Increase in cross-entropy when the feature is permuted")
    ax.set_title("Permutation-based feature importance (MLP test split)")
    ax.grid(axis="x", linewidth=0.3, alpha=0.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
#  CLI
# ---------------------------------------------------------------------------
def _cli() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--corpus", default="corpus",
                    help="Directory produced by build_corpus.py. Default: ./corpus")
    ap.add_argument("--model", default="models/mlp.npz",
                    help="MLP checkpoint. Default: ./models/mlp.npz")
    ap.add_argument("--repeats", type=int, default=30,
                    help="Permutation repeats. Default: 30.")
    ap.add_argument("--top", type=int, default=None,
                    help="Plot only the top-K most important features.")
    ap.add_argument("--out-json", default="results/permutation_importance.json")
    ap.add_argument("--out-png", default="results/permutation_importance.png")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)

    print(f"[explain] loading corpus from {args.corpus} ...")
    clips, labels = load_corpus(args.corpus)
    X = extract_feature_matrix(clips, verbose=False)

    X_tr, X_te, y_tr, y_te = stratified_split(X, labels, test_size=0.2, rng=rng)

    print(f"[explain] loading MLP from {args.model} ...")
    ckpt = np.load(args.model)
    P = {k: ckpt[k] for k in ("W1", "b1", "W2", "b2")}
    mu, sigma = ckpt["mu"], ckpt["sigma"]

    X_te = apply_standardiser(X_te, mu, sigma)

    print(f"[explain] computing permutation importance "
          f"(n_repeats={args.repeats}) ...")
    deltas = permutation_importance(X_te, y_te, P, n_repeats=args.repeats,
                                    rng=rng)

    ranked = sorted(
        zip(FEATURE_NAMES, [float(v) for v in deltas]),
        key=lambda kv: kv[1], reverse=True)
    print("[explain] top-10 features:")
    for name, delta in ranked[:10]:
        print(f"    {name:<15} {delta:+.4f}")

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_png).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump({"ranked_importance": ranked, "n_repeats": args.repeats},
                  f, indent=2)
    plot_importance(deltas, FEATURE_NAMES, args.out_png, top_k=args.top)
    print(f"[explain] wrote {args.out_json}")
    print(f"[explain] wrote {args.out_png}")


if __name__ == "__main__":
    _cli()
