"""
build_corpus.py
===============

Synthetic snore / non-snore corpus generator.

Produces 800 mono WAV clips (400 snore + 400 non-snore) at 16 kHz, 2.0 s each.
Clip parameters are drawn from distributions whose ranges are taken from
Fiz et al. (1996) and Dafna et al. (2013) so the corpus is acoustically
plausible without involving any real patient audio.

The corpus is a deterministic function of the seed (default 42); running this
script on any machine with numpy >= 1.20 yields identical floating-point
samples, which is what the reproducibility story in the paper relies on.

Usage
-----
    python build_corpus.py                       # defaults: 800 clips -> ./corpus
    python build_corpus.py --n 800 --out corpus  # same thing explicit
    python build_corpus.py --n 40 --out tiny     # tiny corpus for smoke tests

Outputs
-------
    <out>/clip_0000.wav ... clip_<N-1>.wav
    <out>/labels.csv            # filename,label  (label in {0,1}: 1 = snore)
    <out>/parameters.json       # every parameter range used, for provenance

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


# ---------------------------------------------------------------------------
#  Constants
# ---------------------------------------------------------------------------
SR: int = 16_000          # sampling rate (Hz)
CLIP_LEN: float = 2.0     # clip length (seconds)

# Parameter ranges (one dictionary, version-controlled, cited in the paper).
PARAMETERS = {
    "sampling_rate_hz": SR,
    "clip_length_s": CLIP_LEN,
    "snore": {
        "formant_low_hz":  [120.0, 220.0],   # F1 range (Fiz 1996)
        "formant_mid1_hz": [250.0, 400.0],
        "formant_mid2_hz": [450.0, 700.0],
        "formant_high_hz": [700.0, 900.0],
        "amplitude":       [0.4, 1.0],
        "breath_period_s": [0.4, 0.7],       # ~1 snore per 0.4-0.7 s
        "mic_floor_std":   0.02,
    },
    "non_snore": {
        "types": ["breath", "cough", "speech-like", "ambient"],
        "breath_centre_hz":   [900.0, 1800.0],
        "cough_centre_hz":    [400.0, 1200.0],
        "speech_centre_hz":   [300.0, 3000.0],
        "ambient_band_hz":    [80.0, 4000.0],
        "amplitude":          [0.3, 0.9],
        "mic_floor_std":      0.02,
    },
    "seed": 42,
}


# ---------------------------------------------------------------------------
#  Envelope & snore generator
#  (matches Snippet 1 in the Supporting Material, Section 2.1)
# ---------------------------------------------------------------------------
def _breath_envelope(t: np.ndarray, period: float = 0.5,
                     onset: float = 0.08, decay: float = 0.30) -> np.ndarray:
    """Exponential attack / sustain / decay at one breath per *period* seconds."""
    phase = (t % period) / period
    env = np.where(
        phase < onset,  phase / onset,
        np.where(phase < onset + decay,
                 1.0,
                 np.exp(-(phase - onset - decay) * 6.0)))
    return env


def generate_snore(rng: np.random.Generator) -> np.ndarray:
    """Produce one 2-s snore clip with four formants and a breath envelope."""
    n = int(SR * CLIP_LEN)
    t = np.arange(n) / SR
    lo = np.array([120.0, 250.0, 450.0, 700.0])
    hi = np.array([220.0, 400.0, 700.0, 900.0])
    formants = rng.uniform(lo, hi)
    amps = rng.uniform(0.4, 1.0, size=4)
    sig = sum(a * np.sin(2 * np.pi * f * t) for a, f in zip(amps, formants))
    sig *= _breath_envelope(t, period=float(rng.uniform(0.4, 0.7)))
    sig += 0.02 * rng.standard_normal(n)                   # mic floor
    return (sig / (np.max(np.abs(sig)) + 1e-9)).astype(np.float32)


# ---------------------------------------------------------------------------
#  Non-snore generator (four sub-types for diversity)
# ---------------------------------------------------------------------------
def _band_noise(rng: np.random.Generator, n: int, centre: float, width: float) -> np.ndarray:
    """Narrow-band noise around `centre` Hz, bandwidth `width` Hz."""
    freqs = np.fft.rfftfreq(n, 1.0 / SR)
    mask = np.exp(-0.5 * ((freqs - centre) / max(width, 1.0)) ** 2)
    spec = (rng.standard_normal(freqs.size) +
            1j * rng.standard_normal(freqs.size)) * mask
    out = np.fft.irfft(spec, n=n).astype(np.float32)
    return out / (np.max(np.abs(out)) + 1e-9)


def generate_non_snore(rng: np.random.Generator) -> np.ndarray:
    """
    Produce one 2-s non-snore clip.

    Five sub-types are sampled non-uniformly so that "snore-like" clips
    (low-frequency formants with an irregular breath envelope) are always
    present. Without this the task becomes trivially separable by spectral
    centroid alone; the paper's Section 2.1 notes the intended overlap
    region near 250-600 Hz.
    """
    n = int(SR * CLIP_LEN)
    t = np.arange(n) / SR
    kind = rng.choice(
        ["breath", "cough", "speech", "ambient", "snore_like"],
        p=[0.22, 0.22, 0.22, 0.10, 0.24])
    if kind == "breath":
        centre = float(rng.uniform(900.0, 1800.0))
        sig = _band_noise(rng, n, centre=centre, width=300.0)
        env = np.exp(-((t - CLIP_LEN / 2) ** 2) / (2 * 0.6 ** 2))
        sig *= env
    elif kind == "cough":
        centre = float(rng.uniform(400.0, 1200.0))
        sig = _band_noise(rng, n, centre=centre, width=500.0)
        env = np.zeros(n, dtype=np.float32)
        for centre_t in rng.uniform(0.1, CLIP_LEN - 0.1, size=2):
            env += np.exp(-((t - centre_t) ** 2) / (2 * 0.05 ** 2))
        sig *= env
    elif kind == "speech":
        f1, f2 = rng.uniform(200.0, 800.0), rng.uniform(1200.0, 3000.0)
        sig = (0.6 * np.sin(2 * np.pi * f1 * t) +
               0.4 * np.sin(2 * np.pi * f2 * t))
        sig *= 0.5 * (1 + np.sin(2 * np.pi * rng.uniform(2.0, 6.0) * t))
        sig += 0.03 * rng.standard_normal(n)
    elif kind == "ambient":
        sig = _band_noise(rng, n, centre=2000.0, width=2000.0)
    else:  # "snore_like" -- deliberate overlap with snore formants
        # Same four-formant basis as the snore generator but the envelope
        # is broken (aperiodic bursts with variable onset) so the clip is
        # acoustically close to snore but behaviourally not snoring.
        lo = np.array([140.0, 280.0, 500.0, 720.0])
        hi = np.array([210.0, 380.0, 680.0, 880.0])
        formants = rng.uniform(lo, hi)
        amps = rng.uniform(0.3, 0.8, size=4)
        sig = sum(a * np.sin(2 * np.pi * f * t) for a, f in zip(amps, formants))
        # Irregular, aperiodic envelope (2-4 random bursts with broad widths).
        env = np.zeros(n, dtype=np.float32)
        for centre_t in rng.uniform(0.2, CLIP_LEN - 0.2,
                                    size=int(rng.integers(2, 5))):
            width = float(rng.uniform(0.10, 0.25))
            env += np.exp(-((t - centre_t) ** 2) / (2 * width ** 2))
        sig *= env
        sig += 0.04 * rng.standard_normal(n)

    sig += 0.02 * rng.standard_normal(n)
    amp = float(rng.uniform(0.3, 0.9))
    sig = sig * amp
    return (sig / (np.max(np.abs(sig)) + 1e-9)).astype(np.float32)


# ---------------------------------------------------------------------------
#  Corpus builder
# ---------------------------------------------------------------------------
def build_corpus(n: int = 800, rng: np.random.Generator | None = None
                 ) -> tuple[np.ndarray, np.ndarray]:
    """
    Build `n` clips, half snore (label 1) half non-snore (label 0).

    Parameters
    ----------
    n : int
        Total number of clips. Must be even.
    rng : np.random.Generator, optional
        Random-number generator. Defaults to ``np.random.default_rng(42)``.

    Returns
    -------
    clips : np.ndarray
        Shape ``(n, SR * CLIP_LEN)`` float32.
    labels : np.ndarray
        Shape ``(n,)`` int32 with values in ``{0, 1}``.
    """
    if n % 2:
        raise ValueError(f"n must be even (got {n}) so class balance is exact.")
    rng = rng or np.random.default_rng(42)
    half = n // 2
    clips = np.empty((n, int(SR * CLIP_LEN)), dtype=np.float32)
    labels = np.empty(n, dtype=np.int32)
    for i in range(half):
        clips[i] = generate_snore(rng)
        labels[i] = 1
    for i in range(half, n):
        clips[i] = generate_non_snore(rng)
        labels[i] = 0
    # Shuffle so clip_0000.wav is not systematically a snore.
    perm = rng.permutation(n)
    return clips[perm], labels[perm]


# ---------------------------------------------------------------------------
#  Disk I/O
# ---------------------------------------------------------------------------
def save_corpus(clips: np.ndarray, labels: np.ndarray, out_dir: str) -> None:
    """Write clips as 16-bit PCM WAVs and a labels.csv manifest."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    with open(out_path / "labels.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "label"])
        for i, (clip, lab) in enumerate(zip(clips, labels)):
            name = f"clip_{i:04d}.wav"
            pcm = np.clip(clip, -1.0, 1.0)
            pcm = (pcm * 32767).astype(np.int16)
            wavfile.write(out_path / name, SR, pcm)
            writer.writerow([name, int(lab)])
    with open(out_path / "parameters.json", "w") as f:
        json.dump(PARAMETERS, f, indent=2)


# ---------------------------------------------------------------------------
#  CLI
# ---------------------------------------------------------------------------
def _cli() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--n", type=int, default=800,
                    help="Total number of clips (must be even). Default: 800.")
    ap.add_argument("--out", type=str, default="corpus",
                    help="Output directory. Default: ./corpus")
    ap.add_argument("--seed", type=int, default=42,
                    help="Random seed. Default: 42.")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    print(f"[build_corpus] generating {args.n} clips @ {SR} Hz, {CLIP_LEN} s "
          f"(seed={args.seed})")
    clips, labels = build_corpus(n=args.n, rng=rng)
    save_corpus(clips, labels, out_dir=args.out)
    print(f"[build_corpus] wrote {len(clips)} clips and labels.csv to "
          f"{os.path.abspath(args.out)}")
    print(f"[build_corpus]   snore    : {(labels == 1).sum()}")
    print(f"[build_corpus]   non-snore: {(labels == 0).sum()}")


if __name__ == "__main__":
    _cli()
