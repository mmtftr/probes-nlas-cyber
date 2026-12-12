"""GPU extraction, probe training, per-CWE/transfer, and steering routines.

Submodules and PyTorch / Hugging Face ``transformers`` imports are loaded lazily so
``import infra.training`` works on CPU-only environments and ``python -B -m infra.training.<mod>``
runs without ``runpy`` pre-import warnings.
"""
from __future__ import annotations

import importlib

_EXPORTS: dict[str, tuple[str, str]] = {
    "decode_states": ("activation_store", "decode_states"),
    "encode_states": ("activation_store", "encode_states"),
    "extract_activations": ("activation_store", "extract_activations"),
    "storage_dtype": ("activation_store", "storage_dtype"),
    "extract_assistant_hidden": ("assistant_extract", "extract_assistant_hidden"),
    "fit_assistant_probes": ("assistant_extract", "fit_assistant_probes"),
    "run_matched_transfer": ("percwe_transfer", "run_matched_transfer"),
    "run_primevul_percwe_grid": ("percwe_transfer", "run_primevul_percwe_grid"),
    "run_sven_percwe": ("percwe_transfer", "run_sven_percwe"),
    "run_steering": ("steering", "run_steering"),
    "build_probe": ("token_probes", "build_probe"),
    "export_split_scores": ("token_probes", "export_split_scores"),
    "fit_probe": ("token_probes", "fit_probe"),
    "load_checkpoint": ("token_probes", "load_checkpoint"),
    "score_probe": ("token_probes", "score_probe"),
    "select_best_trial": ("token_probes", "select_best_trial"),
    "span_max_loss": ("token_probes", "span_max_loss"),
    "span_max_loss_numpy": ("token_probes", "span_max_loss_numpy"),
    "train_token_heads": ("token_probes", "train_token_heads"),
    "extract_verbalized": ("verbalize", "extract_verbalized"),
    "verbalized_readout": ("verbalize", "verbalized_readout"),
    "verbalized_readout_numpy": ("verbalize", "verbalized_readout_numpy"),
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str):
    if name in _EXPORTS:
        submod, attr = _EXPORTS[name]
        module = importlib.import_module(f"{__name__}.{submod}")
        value = getattr(module, attr)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
