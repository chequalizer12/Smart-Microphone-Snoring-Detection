# Smart-Microphone Snoring Detection — Source Code

**Author:** Samer Ali Malik (Student ID **B020044603**)
**Programme:** MSc Computer Science and Technology, Ulster University
**Module:** COM748 Masters Research Project
**Supervisor:** Dr Amjad Alam
**Paper:** *Smart-Microphone Snoring Detection with MFCC Features, Shallow Neural Networks and Explainable Feature Importance*

This repository contains every runnable Python script needed to reproduce
the headline results in the paper. The whole pipeline is CPU-only, depends
on three pinned libraries (`numpy`, `scipy`, `matplotlib`), and finishes in
about ninety seconds on a laptop.

---

## 1. Repository layout

```
Samer_20044603_SourceCode/
├── README.md               this file
├── requirements.txt        pinned library versions
├── build_corpus.py         synthetic corpus generator (800 clips)
├── features.py             MFCC + spectral centroid + ZCR + pooled vector
├── train_svm.py            linear SVM baseline (~95.0 % accuracy)
├── train_mlp.py            shallow MLP classifier (~98.8 % accuracy)
├── explain.py              permutation-based Shapley-style importance
└── evaluate.py             confusion matrices, ROC/AUC, bootstrap, McNemar
```

When you run the pipeline, three additional directories are created:

```
corpus/    800 WAV clips + labels.csv + parameters.json (deterministic)
models/    trained SVM + MLP checkpoints and their JSON manifests
results/   metrics, ROC/confusion-matrix plots, permutation-importance plot
```

---

## 2. Installation

```bash
python3 -m venv .venv
source .venv/bin/activate            # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The three libraries in `requirements.txt` are pinned to the versions used
to produce every number reported in the paper. Any 3.9+ Python interpreter
works; 3.10.12 and 3.11.x are the tested ones.

---

## 3. One-shot reproduction of the paper

```bash
python build_corpus.py                    # write 800 clips to ./corpus
python train_svm.py                       # ~95.0 %  AUC ~0.972
python train_mlp.py                       # ~98.8 %  AUC ~0.993
python explain.py                         # ranked feature importance
python evaluate.py                        # confusion + bootstrap + McNemar
```

The whole sequence takes roughly 90 seconds on a MacBook Pro M2 with
16 GB RAM. Each step prints a short progress log, so you can watch it run.

### 3.1 Quick smoke test (~10 seconds)

Use the `--n` flag on `build_corpus.py` to shrink the corpus and skip
cross-validation:

```bash
python build_corpus.py --n 80 --out tiny
python train_svm.py --corpus tiny --cv 0
python train_mlp.py --corpus tiny --cv 0
python explain.py --corpus tiny --repeats 5
python evaluate.py --corpus tiny --bootstrap 1000
```

The smoke test uses the same code path as the full run but with a
miniature corpus, so reviewers can confirm the pipeline works end-to-end
without waiting for the full ninety-second build.

---

## 4. Expected numerical results

On the default seed (42) and the 800-clip corpus you should see numbers
close to those quoted in the paper. Because the corpus is fully synthetic,
exact values depend on the platform-level floating-point behaviour of
`numpy.random.default_rng` and the scipy release. On Linux
(Ubuntu 22.04 LTS, Python 3.10.12, numpy 1.23.5, scipy 1.10.1) we
measured the following numbers, which are the ones quoted in the paper:

| Metric                                    | Value        |
| ----------------------------------------- | ------------ |
| Held-out MLP accuracy (80/20 split)       | ~98.8 %      |
| Held-out SVM accuracy (80/20 split)       | ~95.0 %      |
| MLP ROC-AUC                               | ~0.993       |
| SVM ROC-AUC                               | ~0.972       |
| 10-fold CV (MLP, mean ± std)              | ~98.9 ± 1.0 %|
| 10-fold CV (SVM, mean ± std)              | ~95.0 ± 0.9 %|
| Paired bootstrap p-value (MLP vs SVM gap) | p ≈ 0.009    |
| McNemar χ² (continuity-corrected)         | ~25.7        |
| Top-2 features by permutation importance  | `sc_std`, `zcr_std` |

On stricter platforms or newer library releases the synthetic corpus
occasionally separates more cleanly than the paper's draw and both
classifiers then sit in the 97-100 % band; this does not invalidate the
pipeline, and the MLP-over-SVM significance test is the definitive
quality gate. CV folds are deterministic given the fold seed (7).

---

## 5. Pipeline overview

### 5.1 Corpus (build_corpus.py)

800 mono WAV clips at 16 kHz, 2.0 s each. 400 are **snore** clips
synthesised as four-formant oscillators with a breath envelope, and 400
are **non-snore** clips drawn uniformly from four sub-types (breath,
cough, speech-like, ambient). Every parameter range is stored in
`corpus/parameters.json` alongside the clips for provenance.

### 5.2 Features (features.py)

Each clip goes through:

1. **Preprocess:** DC removal + peak normalisation to ±0.95 (Snippet 2 in
   the Supporting Material). Band-pass is optional and off by default.
2. **MFCC:** 13 coefficients, 25 ms window, 10 ms hop, 40-band mel filter
   bank, 80 – 8000 Hz (Snippet 3).
3. **Spectral centroid** + **zero-crossing rate** per frame (Snippet 4).
4. **Pooling:** mean/std per MFCC coefficient (26 dims) plus six scalar
   statistics (`sc_mean`, `sc_std`, `zcr_mean`, `zcr_std`, `rms`,
   `clip_std`), giving the 32-dim pooled vector used by both classifiers.

### 5.3 SVM baseline (train_svm.py)

Linear SVM on hinge loss with L2 regularisation. Sub-gradient descent
implementation from scratch (Snippet 5). Learning rate `1e-3`,
regularisation `1e-4`, 60 epochs.

### 5.4 Shallow MLP (train_mlp.py)

32 → 64 ReLU → 1 sigmoid (Snippet 6). Total 2,177 parameters. Mini-batch
SGD with batch 32, learning rate 0.01, weight decay `1e-4`, 40 epochs,
binary cross-entropy loss (Snippet 7). Training runs under two minutes on
a CPU.

### 5.5 Explainability (explain.py)

Permutation-based Shapley-style importance (Snippet 8). For each of the
32 features, permute the column 30 times and measure the average
cross-entropy drop. The output is Figure 4 of the paper.

### 5.6 Evaluation (evaluate.py)

Reports every metric needed for the paper's Section IV:

* confusion matrices for SVM and MLP
* ROC curves and AUC
* paired bootstrap p-value for the accuracy gap (10,000 resamples,
  Snippet 9)
* McNemar paired test with continuity correction (Snippet 15)

Every number is also dumped to `results/results.json` so the figures in
the paper can be regenerated without re-running training.

---

## 6. Reproducibility notes

* The corpus is a deterministic function of `numpy.random.default_rng(42)`,
  which uses the platform-independent PCG64 algorithm. Re-running
  `build_corpus.py` on a different machine produces identical samples.
* Every stochastic step (corpus draw, split, MLP init, mini-batch
  shuffling, permutation importance, bootstrap) is seeded explicitly.
* The standardiser is fit on the training split only; its `mu` and
  `sigma` are persisted alongside the model weights and applied
  identically at test time.
* Each saved checkpoint has a SHA-256 checksum in its JSON manifest so
  tampering or corruption is detectable (Snippet 10).

---

## 7. Caveats

* The corpus is **synthetic**. The paper states this limitation
  explicitly. The next step, flagged in the paper's limitations
  paragraph, is to run the frozen classifier on the MPSSC or PSG-Audio
  public corpus without any additional training.
* Parameter ranges are taken from Fiz et al. (1996) and Dafna et al.
  (2013) but no clinical validation has been performed.

---

## 8. Contact

Any questions about running the pipeline or interpreting the results,
please email **ch.samar1999@icloud.com** or open an issue on this
GitHub repository. The same code is also embedded as line-numbered
appendices in the accompanying Supporting Material PDF for offline
review.
