"""
features.py
===========

Signal pre-processing + feature extraction for the snore / non-snore pipeline.

Produces a 32-dimensional pooled feature vector per clip:

    index   block               description
    -----   -----------------   ----------------------------------------
      0-12  MFCC mean           13 coefficients averaged across frames
     13-25  MFCC std            per-coefficient std across frames
     26     spectral-centroid mean
     27     spectral-centroid std
     28     zero-crossing-rate mean
     29     zero-crossing-rate std
     30     RMS energy (whole clip)
     31     clip standard deviation

All functions are pure numpy/scipy so the feature extractor is deterministic
and independent of librosa version. Implementations match Snippets 2, 3 and 4
in the Supporting Material (Sections 2.2-2.4).

COM748 Masters Research Project - Samer Ali (B020044603)
Ulster University, MSc Computer Science and Technology.
"""

from __future__ import annotations

import numpy as np
from scipy.fft import dct
from scipy.signal import butter, sosfiltfilt, get_window


SR_DEFAULT: int = 16_000
N_MFCC: int = 13

# Readable names for the 32-dim pooled vector. Used by explain.py.
FEATURE_NAMES = (
    [f"mfcc{c}_mean" for c in range(N_MFCC)]
    + [f"mfcc{c}_std" for c in range(N_MFCC)]
    + ["sc_mean", "sc_std", "zcr_mean", "zcr_std", "rms", "clip_std"]
)
assert len(FEATURE_NAMES) == 32


# ---------------------------------------------------------------------------
#  Preprocessing (Snippet 2)
# ---------------------------------------------------------------------------
def preprocess(clip: np.ndarray, sr: int = SR_DEFAULT,
               band: tuple[float, float] = (80.0, 3000.0),
               apply_band: bool = False) -> np.ndarray:
    """
    Deterministic pre-processing: DC removal + peak normalisation.

    The band-pass is off by default to avoid discarding information the
    classifier might exploit; the cheap-microphone robustness experiment in
    Section VI of the paper turns it on.
    """
    x = np.asarray(clip, dtype=np.float32)
    x = x - x.mean()
    peak = np.max(np.abs(x)) + 1e-9
    x = x * (0.95 / peak)
    if apply_band:
        sos = butter(4, band, btype="bandpass", fs=sr, output="sos")
        x = sosfiltfilt(sos, x).astype(np.float32)
    return x


# ---------------------------------------------------------------------------
#  Mel filter-bank and MFCC (Snippet 3)
# ---------------------------------------------------------------------------
def _mel(f: float | np.ndarray) -> float | np.ndarray:
    return 2595.0 * np.log10(1.0 + f / 700.0)


def _mel_filterbank(n_fft: int, sr: int, n_mels: int = 40,
                    fmin: float = 80.0, fmax: float = 8000.0) -> np.ndarray:
    mels = np.linspace(_mel(fmin), _mel(fmax), n_mels + 2)
    freqs = 700.0 * (10.0 ** (mels / 2595.0) - 1.0)
    bins = np.floor((n_fft + 1) * freqs / sr).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for m in range(1, n_mels + 1):
        l, c, r = bins[m - 1], bins[m], bins[m + 1]
        if c > l:
            fb[m - 1, l:c] = (np.arange(l, c) - l) / max(c - l, 1)
        if r > c:
            fb[m - 1, c:r] = (r - np.arange(c, r)) / max(r - c, 1)
    return fb


def _framer(clip: np.ndarray, sr: int, frame: float, hop: float) -> np.ndarray:
    """Return an ``(n_frames, win_size)`` framed view of the clip."""
    win_n = int(sr * frame)
    step = int(sr * hop)
    if clip.size < win_n:
        pad = np.zeros(win_n - clip.size, dtype=clip.dtype)
        clip = np.concatenate([clip, pad])
    frames = np.lib.stride_tricks.sliding_window_view(clip, win_n)[::step]
    return np.ascontiguousarray(frames)


def mfcc(clip: np.ndarray, sr: int = SR_DEFAULT, n_mfcc: int = N_MFCC,
         frame: float = 0.025, hop: float = 0.010, n_fft: int = 512
         ) -> np.ndarray:
    """
    Compute MFCC coefficients frame-by-frame.

    Returns
    -------
    np.ndarray
        Shape ``(n_frames, n_mfcc)`` float32.
    """
    win = get_window("hann", int(sr * frame)).astype(np.float32)
    frames = _framer(clip, sr, frame, hop)
    spec = np.abs(np.fft.rfft(frames * win, n=n_fft)) ** 2
    mel_e = spec @ _mel_filterbank(n_fft, sr).T
    log_e = np.log(mel_e + 1e-10)
    return dct(log_e, type=2, norm="ortho", axis=1)[:, :n_mfcc].astype(np.float32)


# ---------------------------------------------------------------------------
#  Spectral centroid + ZCR (Snippet 4)
# ---------------------------------------------------------------------------
def spectral_centroid(clip: np.ndarray, sr: int = SR_DEFAULT,
                      frame: float = 0.025, hop: float = 0.010) -> np.ndarray:
    win = get_window("hann", int(sr * frame)).astype(np.float32)
    frames = _framer(clip, sr, frame, hop)
    mag = np.abs(np.fft.rfft(frames * win))
    freqs = np.fft.rfftfreq(int(sr * frame), 1.0 / sr)
    return ((mag * freqs).sum(axis=1) / (mag.sum(axis=1) + 1e-9)).astype(np.float32)


def zero_crossing_rate(clip: np.ndarray, sr: int = SR_DEFAULT,
                       frame: float = 0.025, hop: float = 0.010) -> np.ndarray:
    frames = _framer(clip, sr, frame, hop)
    return np.mean(np.abs(np.diff(np.signbit(frames), axis=1)),
                   axis=1).astype(np.float32)


# ---------------------------------------------------------------------------
#  Pooled 32-dim feature vector (Snippet 4)
# ---------------------------------------------------------------------------
def pool_features(clip: np.ndarray, sr: int = SR_DEFAULT) -> np.ndarray:
    """Return the 32-dim pooled feature vector described in the paper."""
    m = mfcc(clip, sr)                        # (F, 13)
    sc = spectral_centroid(clip, sr)          # (F,)
    zcr = zero_crossing_rate(clip, sr)        # (F,)
    rms = float(np.sqrt((clip ** 2).mean()))
    vec = np.concatenate([
        m.mean(axis=0),
        m.std(axis=0),
        [float(sc.mean()), float(sc.std()),
         float(zcr.mean()), float(zcr.std()),
         rms, float(clip.std())],
    ])
    return vec.astype(np.float32)


# ---------------------------------------------------------------------------
#  Batch helper used by the training scripts
# ---------------------------------------------------------------------------
def extract_feature_matrix(clips: np.ndarray, sr: int = SR_DEFAULT,
                           apply_band: bool = False,
                           verbose: bool = True) -> np.ndarray:
    """
    Run ``preprocess`` + ``pool_features`` over every clip.

    Returns an ``(n_clips, 32)`` float32 feature matrix.
    """
    X = np.empty((len(clips), 32), dtype=np.float32)
    for i, c in enumerate(clips):
        X[i] = pool_features(preprocess(c, sr=sr, apply_band=apply_band), sr=sr)
        if verbose and (i + 1) % 100 == 0:
            print(f"[features] {i + 1}/{len(clips)} clips processed")
    return X


# ---------------------------------------------------------------------------
#  Standardisation helpers
# ---------------------------------------------------------------------------
def fit_standardiser(X_train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return per-column (mean, std) from the training split."""
    mu = X_train.mean(axis=0)
    sigma = X_train.std(axis=0) + 1e-9
    return mu.astype(np.float32), sigma.astype(np.float32)


def apply_standardiser(X: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    return ((X - mu) / sigma).astype(np.float32)


# ---------------------------------------------------------------------------
#  Stratified 80/20 splitter
# ---------------------------------------------------------------------------
def stratified_split(X: np.ndarray, y: np.ndarray,
                     test_size: float = 0.2,
                     rng: np.random.Generator | None = None
                     ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Stratified train/test split. Every class is split independently.

    Returns ``(X_train, X_test, y_train, y_test)``.
    """
    rng = rng or np.random.default_rng(42)
    idx_train, idx_test = [], []
    for c in np.unique(y):
        idx_c = np.where(y == c)[0]
        rng.shuffle(idx_c)
        n_test = int(round(test_size * idx_c.size))
        idx_test.append(idx_c[:n_test])
        idx_train.append(idx_c[n_test:])
    idx_train = np.concatenate(idx_train); rng.shuffle(idx_train)
    idx_test = np.concatenate(idx_test);   rng.shuffle(idx_test)
    return X[idx_train], X[idx_test], y[idx_train], y[idx_test]
