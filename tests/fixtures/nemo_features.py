"""NeMo's log-mel front end, loaded without the rest of NeMo.

NeMo computes features in `FilterbankFeatures`, in
`nemo/collections/asr/parts/preprocessing/features.py`. Importing it the
normal way pulls in most of NeMo's dependencies. That file needs only torch,
librosa and three names from NeMo, none of which `FilterbankFeatures` uses
at inference time, so this module runs the installed file with stubs for
those three names.

Install NeMo without its dependencies: `uv pip install --no-deps
nemo-toolkit==3.0.0`. requirements.txt does this.
"""

from __future__ import annotations

import importlib.util
import logging
import os
import sys
import types
from pathlib import Path

# NeMo's per_feature normalization raises on a single-frame input only when
# CUDA is available, and otherwise uses a standard deviation of 0. Hide any
# GPU so the result doesn't depend on the machine.
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import torch

FEATURES_MODULE = "nemo.collections.asr.parts.preprocessing.features"


def _load_features_module() -> types.ModuleType:
    spec = importlib.util.find_spec("nemo")
    if spec is None or not spec.submodule_search_locations:
        raise SystemExit("nemo-toolkit is not installed; see requirements.txt")
    path = Path(spec.submodule_search_locations[0]) / "collections/asr/parts/preprocessing/features.py"

    stubs = {
        "nemo.utils": {"logging": logging.getLogger("nemo")},
        "nemo.collections.asr.parts.preprocessing.perturb": {"AudioAugmentor": None},
        "nemo.collections.asr.parts.preprocessing.segment": {"AudioSegment": None},
    }
    for name, attrs in stubs.items():
        parts = name.split(".")
        for i in range(1, len(parts) + 1):
            sys.modules.setdefault(".".join(parts[:i]), types.ModuleType(".".join(parts[:i])))
        sys.modules[name].__dict__.update(attrs)

    module_spec = importlib.util.spec_from_file_location(FEATURES_MODULE, path)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    return module


_features = _load_features_module()

# Config keys that don't change evaluation-mode features. dither is
# training-only.
_IGNORED = {"_target_", "dither"}
# Keys with only one supported value.
_FIXED = {"log": True, "frame_splicing": 1}
_PASSED = {
    "sample_rate", "normalize", "window", "n_fft", "preemph", "features",
    "log_zero_guard_type", "log_zero_guard_value", "mag_power", "pad_to", "pad_value",
}


def filterbank(config: dict):
    """`FilterbankFeatures` as NeMo's `AudioToMelSpectrogramPreprocessor`
    builds it from a config's `preprocessor` section, in evaluation mode."""
    unknown = set(config) - _IGNORED - set(_FIXED) - _PASSED - {"window_size", "window_stride"}
    if unknown:
        raise ValueError(f"unsupported preprocessor keys {sorted(unknown)}")
    for key, value in _FIXED.items():
        if config.get(key, value) != value:
            raise ValueError(f"{key} = {config[key]!r} is not supported")
    sr = config["sample_rate"]
    kwargs = {key: config[key] for key in _PASSED if key in config}
    kwargs["nfilt"] = kwargs.pop("features")
    return _features.FilterbankFeatures(
        # As AudioToMelSpectrogramPreprocessor converts them.
        n_window_size=int(config["window_size"] * sr),
        n_window_stride=int(config["window_stride"] * sr),
        dither=0.0,
        # AudioToMelSpectrogramPreprocessor's default; FilterbankFeatures'
        # is the same.
        pad_to=kwargs.pop("pad_to", 16),
        **kwargs,
    ).eval()


def logmel(samples: np.ndarray, config: dict) -> np.ndarray:
    """NeMo's normalized log-mel of float32 mono `samples`, shaped
    (frames, features). Only the valid frames are returned: NeMo fills the
    rest, including any pad_to padding, with pad_value, and its encoder
    masks them."""
    features = filterbank(config)
    x = torch.from_numpy(np.ascontiguousarray(samples, dtype=np.float32))[None]
    with torch.no_grad():
        mel, seq_len = features(x, torch.tensor([x.shape[1]]))
    return mel[0, :, : int(seq_len[0])].T.numpy()
