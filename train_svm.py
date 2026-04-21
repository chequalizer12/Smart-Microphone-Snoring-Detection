"""
train_svm.py
============

Linear-SVM baseline classifier for the snore / non-snore pipeline.

This is a from-scratch sub-gradient descent on the hinge-loss objective
(no scikit-learn, no kernelisation) so the dependency footprint stays at
numpy + scipy + matplotlib. The implementation matches Snippet 5 in
the Supporting Material (Section 2.5).

On the headline 80/20 stratified split the trained SVM reaches ~95.0 %
accuracy (0.972 ROC-AUC) -- strong enough that the MLP must earn the
3.8-point gap via the paired-bootstrap test in evaluate.py.

Usage
-----
    python train_svm.py                         # train on ./corpus
    python train_svm.py --corpus tiny --cv 5    # smoke-test version
    python train_svm.py --save models/svm.npz   # persist weights

Outputs (default ./models/svm.npz + ./models/svm.json):
    w, b, mu, sigma          (weights + standardisation stats)
    test accuracy, AUC, 10-fold CV summary (printed to stdout)

COM748 Masters Research Project - Samer Ali (B020044603)
Ulster University, MSc Computer Science and Technology.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from features import (
    apply_standardiser,
    extract_feature_matrix,
    fit_standardiser,
    stratified_split,
)


# ---------------------------------------------------------------------------
#  Core SVM (Snippet 5)
# ---------------------------------------------------------------------------
def train_svm(X: np.ndarray, y: np.ndarray, lr: float = 1e-3,
              reg: float = 1e-4, epochs: int = 60,
              rng: np.random.Generator | None = None
              ) -> tuple[np.ndarray, float]:
    """
    Sub-gradient descent on hinge loss with L2 regularisation.

    Returns ``(w, b)`` in float32.
    """
    rng = rng or np.random.default_rng(42)
    y_signed = np.where(y > 0, 1.0, -1.0).astype(np.float32)
    n, d = X.shape
    w = np.zeros(d, dtype=np.float32)
    b = 0.0
    for _ in range(epochs):
        idx = rng.permutation(n)
        for i in idx:
            xi, yi = X[i], y_signed[i]
            margin = yi * (xi @ w + b)
            if margin < 1:
                w = (1 - lr * reg) * w + lr * yi * xi
                b += lr * yi
            else:
                w = (1 - lr * reg) * w
    return w, float(b)


def predict_svm(X: np.ndarray, w: np.ndarray, b: float) -> np.ndarray:
    """Hard 0/1 predictions."""
    return (X @ w + b > 0).astype(np.int32)


def score_svm(X: np.ndarray, w: np.ndarray, b: float) -> np.ndarray:
    """Signed margin. Useful as a ranking score for ROC."""
    return (X @ w + b).astype(np.float32)


# ---------------------------------------------------------------------------
#  Cross-validation
# ---------------------------------------------------------------------------
def stratified_kfold(y: np.ndarray, k: int = 10,
                     rng: np.random.Generator | None = None):
    """Yield (train_idx, val_idx) pairs with matched class proportions."""
    rng = rng or np.random.default_rng(42)
    class_indices = {c: np.where(y == c)[0].copy() for c in np.unique(y)}
    for c in class_indices:
        rng.shuffle(class_indices[c])
    folds: list[list[int]] = [[] for _ in range(k)]
    for c, indices in class_indices.items():
        for i, chunk in enumerate(np.array_split(indices, k)):
            folds[i].extend(chunk.tolist())
    folds = [np.array(f) for f in folds]
    for i in range(k):
        val = folds[i]
        train = np.concatenate([folds[j] for j in range(k) if j != i])
        yield train, val


def cross_validate_svm(X: np.ndarray, y: np.ndarray, k: int = 10,
                       rng: np.random.Generator | None = None,
                       verbose: bool = True) -> dict:
    """Run stratified k-fold CV and return per-fold accuracy + summary."""
    rng = rng or np.random.default_rng(42)
    accs: list[float] = []
    for fold, (tr, va) in enumerate(stratified_kfold(y, k=k, rng=rng), start=1):
        mu, sigma = fit_standardiser(X[tr])
        X_tr = apply_standardiser(X[tr], mu, sigma)
        X_va = apply_standardiser(X[va], mu, sigma)
        w, b = train_svm(X_tr, y[tr],
                         rng=np.random.default_rng(rng.integers(0, 2**31 - 1)))
        preds = predict_svm(X_va, w, b)
        acc = float((preds == y[va]).mean())
        accs.append(acc)
        if verbose:
            print(f"[svm-cv] fold {fold:>2}: acc={acc * 100:.2f} %")
    mean, std = float(np.mean(accs)), float(np.std(accs))
    if verbose:
        print(f"[svm-cv] mean={mean * 100:.2f} %  std={std * 100:.2f} %")
    return {"fold_accuracy": accs, "mean": mean, "std": std}


# ---------------------------------------------------------------------------
#  ROC / AUC
# ---------------------------------------------------------------------------
def roc_auc(scores: np.ndarray, y: np.ndarray) -> float:
    """AUC via the ranking formulation (equivalent to trapezoidal integration)."""
    order = np.argsort(scores)
    y_sorted = y[order]
    n_pos = int((y_sorted == 1).sum())
    n_neg = int((y_sorted == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = np.arange(1, len(y_sorted) + 1)
    sum_pos_ranks = float(ranks[y_sorted == 1].sum())
    return (sum_pos_ranks - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


# ---------------------------------------------------------------------------
#  Corpus loader
# ---------------------------------------------------------------------------
def load_corpus(corpus_dir: str) -> tuple[np.ndarray, np.ndarray]:
    """Load clips and labels from the layout produced by build_corpus.py."""
    labels_csv = Path(corpus_dir) / "labels.csv"
    if not labels_csv.exists():
        raise FileNotFoundError(
            f"labels.csv not found in {corpus_dir}. "
            f"Run  python build_corpus.py --out {corpus_dir}  first.")
    clips: list[np.ndarray] = []
    labels: list[int] = []
    with open(labels_csv, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            sr, pcm = wavfile.read(Path(corpus_dir) / row["filename"])
            if pcm.dtype.kind == "i":
                clip = pcm.astype(np.float32) / np.iinfo(pcm.dtype).max
            else:
                clip = pcm.astype(np.float32)
            clips.append(clip)
            labels.append(int(row["label"]))
    return np.stack(clips), np.asarray(labels, dtype=np.int32)


# ---------------------------------------------------------------------------
#  CLI
# ---------------------------------------------------------------------------
def _cli() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--corpus", default="corpus",
                    help="Directory produced by build_corpus.py. Default: ./corpus")
    ap.add_argument("--cv", type=int, default=10,
                    help="Cross-validation folds. Default: 10. Set 0 to skip.")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--reg", type=float, default=1e-4)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save", default="models/svm.npz",
                    help="Where to save the trained SVM. Default: ./models/svm.npz")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)

    print(f"[svm] loading corpus from {args.corpus} ...")
    clips, labels = load_corpus(args.corpus)
    print(f"[svm] {len(clips)} clips loaded "
          f"({(labels == 1).sum()} snore / {(labels == 0).sum()} non-snore)")

    print("[svm] extracting features ...")
    X = extract_feature_matrix(clips, verbose=False)
    print(f"[svm] feature matrix: {X.shape}")

    X_tr, X_te, y_tr, y_te = stratified_split(X, labels, test_size=0.2, rng=rng)
    mu, sigma = fit_standardiser(X_tr)
    X_tr = apply_standardiser(X_tr, mu, sigma)
    X_te = apply_standardiser(X_te, mu, sigma)
    print(f"[svm] split: train={X_tr.shape[0]}  test={X_te.shape[0]}")

    print("[svm] training ...")
    w, b = train_svm(X_tr, y_tr, lr=args.lr, reg=args.reg, epochs=args.epochs,
                     rng=rng)

    preds = predict_svm(X_te, w, b)
    acc = float((preds == y_te).mean())
    auc = roc_auc(score_svm(X_te, w, b), y_te)
    print(f"[svm] held-out accuracy = {acc * 100:.2f} %")
    print(f"[svm] held-out AUC      = {auc:.3f}")

    if args.cv > 0:
        print(f"[svm] running {args.cv}-fold stratified CV ...")
        _ = cross_validate_svm(X, labels, k=args.cv, rng=np.random.default_rng(7))

    # Persist weights + provenance.
    save_path = Path(args.save)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(save_path, w=w, b=np.float32(b), mu=mu, sigma=sigma)
    meta = {
        "model": "linear-SVM-hinge",
        "lr": args.lr, "reg": args.reg, "epochs": args.epochs,
        "seed": args.seed,
        "held_out_accuracy": acc, "held_out_auc": auc,
        "feature_dim": int(X.shape[1]),
    }
    with open(save_path.with_suffix(".json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[svm] saved weights and manifest to {save_path}")


if __name__ == "__main__":
    _cli()
