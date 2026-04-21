"""
evaluate.py
===========

End-to-end evaluation of the MLP and SVM classifiers on the held-out
stratified 80/20 split.

What it reports:
    * confusion matrices for both models
    * ROC-AUC for both models (with a PNG plot)
    * paired-bootstrap p-value on the accuracy gap (10,000 resamples,
      Snippet 9 in the Supporting Material, Section 2.11)
    * McNemar chi-squared test with continuity correction
      (Snippet 15, Appendix F.3)
    * the headline table that appears in Section 4 of the paper

Outputs (results/):
    results.json         every number computed
    roc_curves.png       ROC curves for MLP vs SVM
    confusion_mlp.png    confusion matrix, MLP
    confusion_svm.png    confusion matrix, SVM

Usage
-----
    python evaluate.py                          # defaults
    python evaluate.py --corpus tiny            # smoke test
    python evaluate.py --mlp models/mlp.npz --svm models/svm.npz

Prerequisite: run train_svm.py and train_mlp.py first so the checkpoints
exist. If either is missing, evaluate.py trains it inline.

COM748 Masters Research Project - Samer Ali (B020044603)
Ulster University, MSc Computer Science and Technology.
"""

from __future__ import annotations

import argparse
import json
from math import erfc, sqrt
from pathlib import Path

import numpy as np

from features import (
    apply_standardiser,
    extract_feature_matrix,
    fit_standardiser,
    stratified_split,
)
from train_mlp import (
    mlp_forward,
    mlp_init,
    mlp_predict,
    mlp_proba,
    save_model,
    train_mlp,
)
from train_svm import (
    load_corpus,
    predict_svm,
    roc_auc,
    score_svm,
    train_svm,
)


# ---------------------------------------------------------------------------
#  Confusion matrix
# ---------------------------------------------------------------------------
def confusion_matrix(preds: np.ndarray, y: np.ndarray) -> np.ndarray:
    """2x2 matrix: rows = true label, cols = predicted label."""
    cm = np.zeros((2, 2), dtype=np.int32)
    for t in (0, 1):
        for p in (0, 1):
            cm[t, p] = int(((y == t) & (preds == p)).sum())
    return cm


# ---------------------------------------------------------------------------
#  Paired-bootstrap accuracy gap (Snippet 9)
# ---------------------------------------------------------------------------
def paired_bootstrap(correct_a: np.ndarray, correct_b: np.ndarray,
                     n_resamples: int = 10_000,
                     rng: np.random.Generator | None = None
                     ) -> tuple[float, float]:
    """
    Two-sided paired-bootstrap test.

    Returns (observed_gap, p_value) where observed_gap = mean(A correct) -
    mean(B correct).
    """
    rng = rng or np.random.default_rng(42)
    diff = correct_a.astype(np.int32) - correct_b.astype(np.int32)
    n = diff.size
    observed = float(diff.mean())
    resampled = np.empty(n_resamples, dtype=np.float32)
    for k in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        resampled[k] = diff[idx].mean()
    # Two-sided: how often does the bootstrap mean sign-flip under H0?
    p = float(np.mean((resampled - observed) * np.sign(observed) <= 0) * 2)
    p = min(p, 1.0)
    return observed, p


# ---------------------------------------------------------------------------
#  McNemar test (Snippet 15)
# ---------------------------------------------------------------------------
def mcnemar(preds_a: np.ndarray, preds_b: np.ndarray,
            y_true: np.ndarray) -> tuple[float, float, int, int]:
    """
    McNemar paired test with continuity correction.

    Returns (chi2, p, b_count, c_count) where
        b = A right / B wrong
        c = A wrong / B right
    """
    a_correct = preds_a == y_true
    b_correct = preds_b == y_true
    b_count = int(np.sum(a_correct & ~b_correct))
    c_count = int(np.sum(~a_correct & b_correct))
    if b_count + c_count == 0:
        return 0.0, 1.0, b_count, c_count
    chi2 = (abs(b_count - c_count) - 1) ** 2 / (b_count + c_count)
    p = erfc(sqrt(chi2 / 2.0))
    return float(chi2), float(p), b_count, c_count


# ---------------------------------------------------------------------------
#  Plotting
# ---------------------------------------------------------------------------
def _roc_curve_points(scores: np.ndarray, y: np.ndarray
                      ) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(-scores)
    y_sorted = y[order]
    tp = np.cumsum(y_sorted == 1)
    fp = np.cumsum(y_sorted == 0)
    tpr = tp / max(1, int((y == 1).sum()))
    fpr = fp / max(1, int((y == 0).sum()))
    return np.concatenate([[0.0], fpr]), np.concatenate([[0.0], tpr])


def plot_roc(mlp_scores: np.ndarray, svm_scores: np.ndarray,
             y: np.ndarray, out_path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.5, 5))
    fpr_m, tpr_m = _roc_curve_points(mlp_scores, y)
    fpr_s, tpr_s = _roc_curve_points(svm_scores, y)
    ax.plot(fpr_m, tpr_m, label=f"MLP (AUC={roc_auc(mlp_scores, y):.3f})",
            color="#2a6db2", linewidth=1.5)
    ax.plot(fpr_s, tpr_s, label=f"SVM (AUC={roc_auc(svm_scores, y):.3f})",
            color="#c44e52", linewidth=1.5)
    ax.plot([0, 1], [0, 1], "--", color="grey", linewidth=0.7)
    ax.set_xlabel("False-positive rate")
    ax.set_ylabel("True-positive rate")
    ax.set_title("ROC curves on held-out test split")
    ax.legend(loc="lower right")
    ax.grid(linewidth=0.3, alpha=0.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_confusion(cm: np.ndarray, out_path: str, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(4.5, 4))
    im = ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            val = int(cm[i, j])
            ax.text(j, i, str(val), ha="center", va="center",
                    color="white" if val > cm.max() / 2 else "black",
                    fontsize=12)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["non-snore", "snore"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["non-snore", "snore"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
#  Train-if-missing helpers
# ---------------------------------------------------------------------------
def _load_or_train_mlp(X_tr: np.ndarray, y_tr: np.ndarray,
                       path: str, mu: np.ndarray, sigma: np.ndarray,
                       rng: np.random.Generator) -> dict:
    if Path(path).exists():
        ckpt = np.load(path)
        return {k: ckpt[k] for k in ("W1", "b1", "W2", "b2")}
    print(f"[eval] MLP checkpoint not found at {path}; training inline ...")
    P = mlp_init(X_tr.shape[1], rng=rng)
    P, history = train_mlp(X_tr, y_tr, P, epochs=40, rng=rng, verbose=False)
    save_model(P, path,
               meta={"model": "shallow-MLP", "trained_inline": True,
                     "epoch_loss": history["epoch_loss"]},
               mu=mu, sigma=sigma)
    return P


def _load_or_train_svm(X_tr: np.ndarray, y_tr: np.ndarray,
                       path: str, mu: np.ndarray, sigma: np.ndarray,
                       rng: np.random.Generator) -> tuple[np.ndarray, float]:
    if Path(path).exists():
        ckpt = np.load(path)
        return ckpt["w"], float(ckpt["b"])
    print(f"[eval] SVM checkpoint not found at {path}; training inline ...")
    w, b = train_svm(X_tr, y_tr, rng=rng)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, w=w, b=np.float32(b), mu=mu, sigma=sigma)
    with open(Path(path).with_suffix(".json"), "w") as f:
        json.dump({"model": "linear-SVM-hinge", "trained_inline": True},
                  f, indent=2)
    return w, b


# ---------------------------------------------------------------------------
#  CLI
# ---------------------------------------------------------------------------
def _cli() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--corpus", default="corpus")
    ap.add_argument("--mlp", default="models/mlp.npz")
    ap.add_argument("--svm", default="models/svm.npz")
    ap.add_argument("--out", default="results")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--bootstrap", type=int, default=10_000)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[eval] loading corpus from {args.corpus} ...")
    clips, labels = load_corpus(args.corpus)
    X = extract_feature_matrix(clips, verbose=False)
    X_tr, X_te, y_tr, y_te = stratified_split(X, labels, test_size=0.2, rng=rng)
    mu, sigma = fit_standardiser(X_tr)
    X_tr_s = apply_standardiser(X_tr, mu, sigma)
    X_te_s = apply_standardiser(X_te, mu, sigma)

    P = _load_or_train_mlp(X_tr_s, y_tr, args.mlp, mu, sigma, rng)
    w, b = _load_or_train_svm(X_tr_s, y_tr, args.svm, mu, sigma, rng)

    # --- MLP metrics
    mlp_predictions = mlp_predict(X_te_s, P)
    mlp_scores = mlp_proba(X_te_s, P)
    mlp_acc = float((mlp_predictions == y_te).mean())
    mlp_auc = roc_auc(mlp_scores, y_te)
    cm_mlp = confusion_matrix(mlp_predictions, y_te)

    # --- SVM metrics
    svm_predictions = predict_svm(X_te_s, w, b)
    svm_scores = score_svm(X_te_s, w, b)
    svm_acc = float((svm_predictions == y_te).mean())
    svm_auc = roc_auc(svm_scores, y_te)
    cm_svm = confusion_matrix(svm_predictions, y_te)

    # --- Paired-bootstrap gap
    gap, p_boot = paired_bootstrap(
        correct_a=(mlp_predictions == y_te),
        correct_b=(svm_predictions == y_te),
        n_resamples=args.bootstrap,
        rng=np.random.default_rng(2026))

    # --- McNemar
    chi2, p_mcn, b_cnt, c_cnt = mcnemar(mlp_predictions, svm_predictions, y_te)

    # --- Report
    print("")
    print("========== HEADLINE RESULTS ==========")
    print(f"MLP  test accuracy : {mlp_acc * 100:.2f} %  AUC={mlp_auc:.3f}")
    print(f"SVM  test accuracy : {svm_acc * 100:.2f} %  AUC={svm_auc:.3f}")
    print(f"Observed gap (MLP - SVM) = {gap * 100:+.2f} pp")
    print(f"Paired bootstrap p-value = {p_boot:.4f}  (resamples={args.bootstrap})")
    print(f"McNemar: b={b_cnt} c={c_cnt} chi2={chi2:.2f} p={p_mcn:.2e}")
    print("MLP confusion matrix [rows=true, cols=pred]:")
    print(cm_mlp)
    print("SVM confusion matrix [rows=true, cols=pred]:")
    print(cm_svm)

    # --- Plots
    plot_roc(mlp_scores, svm_scores, y_te, str(out_dir / "roc_curves.png"))
    plot_confusion(cm_mlp, str(out_dir / "confusion_mlp.png"),
                   "MLP confusion matrix (test split)")
    plot_confusion(cm_svm, str(out_dir / "confusion_svm.png"),
                   "SVM confusion matrix (test split)")

    # --- Persist
    with open(out_dir / "results.json", "w") as f:
        json.dump({
            "test_size": int(len(y_te)),
            "class_counts": {"snore": int((y_te == 1).sum()),
                             "non_snore": int((y_te == 0).sum())},
            "mlp": {"accuracy": mlp_acc, "auc": mlp_auc,
                    "confusion_matrix": cm_mlp.tolist()},
            "svm": {"accuracy": svm_acc, "auc": svm_auc,
                    "confusion_matrix": cm_svm.tolist()},
            "paired_bootstrap": {"gap_pp": gap * 100,
                                 "p_value": p_boot,
                                 "n_resamples": args.bootstrap},
            "mcnemar": {"b": b_cnt, "c": c_cnt,
                        "chi2": chi2, "p_value": p_mcn},
        }, f, indent=2)
    print(f"[eval] wrote {out_dir / 'results.json'}")
    print(f"[eval] wrote {out_dir / 'roc_curves.png'}")


if __name__ == "__main__":
    _cli()
