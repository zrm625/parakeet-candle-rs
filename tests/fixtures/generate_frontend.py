#!/usr/bin/env python3
"""Generate tests/fixtures/reference/frontend.json for tests/frontend.rs.

Each case runs NeMo's own log-mel front end (see nemo_features.py) on a
short synthetic signal, with a preprocessor config that exercises one part
of it: the symmetric windows, a window shorter than and centred in n_fft,
the log guards, unbiased normalization, and single-frame input.

Usage, in the venv from generate_reference.py:

    /tmp/parakeet-ref/bin/python -I tests/fixtures/generate_frontend.py
"""

from __future__ import annotations

import json
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np

# `python -I` leaves this script's directory off sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from nemo_features import logmel  # noqa: E402

OUT = Path(__file__).resolve().parent / "reference" / "frontend.json"
SR = 16000


def signal() -> np.ndarray:
    """Digital silence, then a chirp with harmonics and seeded noise."""
    rng = np.random.default_rng(25)
    t = np.arange(1200) / SR
    chirp = np.sin(2 * np.pi * (300 * t + 2500 * t**2)) + 0.3 * np.sin(2 * np.pi * 3100 * t)
    x = 0.5 * chirp + 0.05 * rng.standard_normal(t.size)
    x[:100] = 0.0
    return x.astype(np.float32)


BASE = {
    "sample_rate": SR,
    "normalize": "per_feature",
    "window_size": 0.0025,  # 40 samples
    "window_stride": 0.001,  # 16 samples
    "window": "hann",
    "features": 8,
    "n_fft": 64,
}

CASES = [
    ("hann_centred_per_feature", {}, None),
    # An odd n_fft - win_length (64 - 41) puts the window at offset 11.
    ("hamming_odd_offset_all_features", {"window": "hamming", "window_size": 41 / SR, "normalize": "all_features"}, None),
    ("blackman_no_preemph_eps_guard", {"window": "blackman", "preemph": None, "log_zero_guard_value": "eps"}, None),
    ("bartlett_clamp_guard_magnitude", {"window": "bartlett", "log_zero_guard_type": "clamp", "log_zero_guard_value": 1e-3, "mag_power": 1.0}, None),
    # NeMo 3.0 accepts window "none" but its STFT then fails, so there is
    # no rectangular case. A window as long as n_fft needs no centring.
    ("hann_full_window_tiny_guard", {"window_size": 64 / SR, "log_zero_guard_value": "tiny"}, None),
    # Length not a multiple of the hop, and pad_to, which only adds masked frames.
    ("hann_ragged_length_pad_to", {"pad_to": 16, "pad_value": -1.0}, 1000),
    # One valid frame: NeMo's per_feature std is NaN, replaced by 0.
    ("hann_single_frame", {}, 20),
]


def main() -> None:
    x = signal()
    cases = []
    for name, overrides, length in CASES:
        config = BASE | overrides
        samples = x if length is None else x[:length]
        mel = logmel(samples, config)
        assert np.isfinite(mel).all(), name
        cases.append(
            {
                "name": name,
                "preprocessor": config,
                "num_samples": int(samples.size),
                "shape": list(mel.shape),
                "mel": mel.astype(np.float32).tolist(),
            }
        )
        print(f"{name:40} {mel.shape}")

    summary = {
        "generator": "tests/fixtures/generate_frontend.py",
        "versions": {pkg: version(pkg) for pkg in ["nemo-toolkit", "torch", "librosa", "numpy"]},
        "signal": x.tolist(),
        "cases": cases,
    }
    with open(OUT, "w") as f:
        json.dump(summary, f, indent=1)
        f.write("\n")


if __name__ == "__main__":
    main()
