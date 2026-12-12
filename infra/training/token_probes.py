"""Linear and MLP token-level probe training, validation sweep, OOF thresholding, and score export.

Implements the span-max annealed token-probe objective (Obeso, Arditi et al., 2025):
    L = (1 - omega) * sum_i w_i * BCE(y_i, p_i) + omega * sum_s softplus(-max_{i in s} logit_i)
with train-only StandardScaler, validation-only selection over (layer, width, C), and 5-fold
group-clean out-of-fold 1%-FPR thresholding.

PyTorch is imported lazily inside functions (and via PEP 562 module ``__getattr__`` for
``LinearProbe`` / ``MLPProbe``) so ``import infra.training.token_probes`` works without PyTorch.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import shutil
from pathlib import Path

from infra import paths
from infra.models import MODELS, Model
from infra.stats import PairIndices, at_quantile, auc_ci
from infra.training.activation_store import (
    completed_layers,
    decode_states,
    eid_shard_map,
    entry_paths,
    read_provenance,
    validate_store,
    write_json_atomic,
)
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

DEFAULT_WIDTHS = (0, 128, 256)
DEFAULT_CS = (0.1, 1.0, 10.0)
SPLITS = ("train", "validation", "test")

_PROBE_CLASSES: dict[str, type] = {}


def _ensure_probe_classes() -> dict[str, type]:
    """Lazily define PyTorch ``LinearProbe`` and ``MLPProbe`` modules."""
    if _PROBE_CLASSES:
        return _PROBE_CLASSES
    try:
        import torch
        import torch.nn as nn
    except ImportError as exc:
        raise ImportError(
            "PyTorch is required for probe models; install with `uv sync --inexact --group train`"
        ) from exc

    class LinearProbe(nn.Module):
        """Single scalar logit per token: ``w . h + b``."""

        def __init__(self, hidden_dim: int):
            super().__init__()
            self.linear = nn.Linear(hidden_dim, 1, bias=True)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.linear(x).squeeze(-1)

    class MLPProbe(nn.Module):
        """Two-layer MLP head: ``in_dim -> hidden -> 1`` logit per token."""

        def __init__(self, in_dim: int, hidden: int = 256, dropout: float = 0.0):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(in_dim, hidden),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, 1),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.net(x).squeeze(-1)

    _PROBE_CLASSES["LinearProbe"] = LinearProbe
    _PROBE_CLASSES["MLPProbe"] = MLPProbe
    return _PROBE_CLASSES


def __getattr__(name: str):
    if name in ("LinearProbe", "MLPProbe"):
        return _ensure_probe_classes()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def build_probe(in_dim: int, width: int = 0, dropout: float = 0.0):
    """Instantiate ``MLPProbe(in_dim, width, dropout)`` when ``width > 0``, else ``LinearProbe(in_dim)``."""
    classes = _ensure_probe_classes()
    if width > 0:
        return classes["MLPProbe"](in_dim, hidden=width, dropout=dropout)
    return classes["LinearProbe"](in_dim)


def span_max_loss(logits, y, spans, omega: float, pos_weight: float = 10.0):
    """Span-max annealed BCE loss for a single function's live-code tokens (PyTorch)."""
    import torch
    import torch.nn.functional as F

    tok = (
        F.binary_cross_entropy_with_logits(logits, y.float(), reduction="none")
        * torch.where(y, pos_weight, 1.0)
    ).sum()
    span_term = logits.new_tensor(0.0)
    for mask in spans:
        if mask.any():
            span_term = span_term + F.softplus(-logits[mask].max())
    return (1.0 - omega) * tok + omega * span_term


def span_max_loss_numpy(
    logits: np.ndarray,
    y: np.ndarray,
    spans: np.ndarray,
    omega: float,
    pos_weight: float = 10.0,
) -> float:
    """Pure-NumPy equivalent of ``span_max_loss`` (for CPU tests and verification)."""
    z = np.asarray(logits, dtype=np.float64)
    labels = np.asarray(y, dtype=bool)
    # Numerically stable BCE with logits: max(z, 0) - z * y + log(1 + exp(-|z|))
    bce = np.maximum(z, 0.0) - z * labels.astype(np.float64) + np.log1p(np.exp(-np.abs(z)))
    weights = np.where(labels, pos_weight, 1.0)
    tok = float(np.sum(bce * weights))
    span_term = 0.0
    for mask in np.asarray(spans, dtype=bool):
        if mask.any():
            neg_max = -float(np.max(z[mask]))
            span_term += float(np.logaddexp(0.0, neg_max))
    return float((1.0 - omega) * tok + omega * span_term)


def select_best_trial(trials: list[dict]) -> dict:
    """Validation-only selection: highest ``val_auc``, breaking ties by lowest ``(layer, width, C)``."""
    if not trials:
        raise ValueError("Cannot select from an empty trial list")
    required = {"layer", "width", "C", "val_auc"}
    seen: set[tuple[int, int, float]] = set()
    for trial in trials:
        if not required.issubset(trial):
            raise ValueError(f"Trial missing required keys {required}: {trial}")
        if not math.isfinite(float(trial["val_auc"])):
            raise ValueError(f"Non-finite validation AUC in trial: {trial}")
        key = (int(trial["layer"]), int(trial["width"]), float(trial["C"]))
        if key in seen:
            raise ValueError(f"Duplicate trial configuration: {key}")
        seen.add(key)
    return min(trials, key=lambda t: (-float(t["val_auc"]), int(t["layer"]), int(t["width"]), float(t["C"])))


def trial_key(layer: int, width: int, C: float) -> str:
    """Canonical filename stem for a validation sweep trial."""
    return f"L{layer}-W{width}-C{C}"


def load_layer_activations(
    rows: list[dict],
    acts_dir: Path,
    layer: int,
) -> dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Load live-code token activations, binary labels, and non-empty strict spans for ``layer``."""
    prov = read_provenance(acts_dir)
    smap = eid_shard_map(prov)
    data: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for row in rows:
        eid = int(row["eid"])
        meta_path, state_path = entry_paths(acts_dir, layer, eid, shard_map=smap)
        with np.load(meta_path) as meta:
            live = meta["live"]
            spans = meta["spans"][:, live]
        spans = spans[spans.any(axis=1)]
        states = decode_states(np.load(state_path, mmap_mode="r"))
        x_live = np.asarray(states[live])
        y_live = spans.any(axis=0) if len(spans) else np.zeros(len(x_live), dtype=bool)
        data[eid] = (x_live, y_live, spans)
    return data


def fit_probe(
    data: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]],
    train_eids: list[int],
    width: int,
    C: float,
    *,
    epochs: int = 30,
    batch_size: int = 8,
    lr: float = 1e-3,
    seed: int = 7,
    device: str = "cuda",
):
    """Fit a train-only StandardScaler + LinearProbe/MLPProbe with span-max annealed loss."""
    import torch

    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    torch.manual_seed(seed)
    scaler = StandardScaler()
    for eid in train_eids:
        x_live = data[eid][0]
        if len(x_live):
            scaler.partial_fit(x_live.astype(np.float32, copy=False))

    dim = int(len(scaler.mean_))
    net = build_probe(dim, width=width).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4 / float(C))

    cached = {
        eid: (
            torch.tensor(scaler.transform(data[eid][0].astype(np.float32, copy=False)), dtype=torch.float32, device=device),
            torch.tensor(data[eid][1], dtype=torch.bool, device=device),
            torch.tensor(data[eid][2], dtype=torch.bool, device=device),
        )
        for eid in train_eids
    }

    total_steps = epochs * ((len(train_eids) + batch_size - 1) // batch_size)
    step = 0
    net.train()
    for epoch in range(epochs):
        order = list(train_eids)
        np.random.default_rng(seed + epoch).shuffle(order)
        for start in range(0, len(order), batch_size):
            optimizer.zero_grad()
            omega = step / max(total_steps - 1, 1)
            loss = next(net.parameters()).sum() * 0.0
            n_tokens = 0
            for eid in order[start : start + batch_size]:
                x_t, y_t, spans_t = cached[eid]
                loss = loss + span_max_loss(net(x_t), y_t, spans_t, omega)
                n_tokens += int(len(y_t))
            loss = loss / max(n_tokens, 1)
            if not bool(torch.isfinite(loss)):
                raise RuntimeError(f"Non-finite loss during probe training at epoch={epoch}, step={step}")
            loss.backward()
            optimizer.step()
            step += 1
    net.eval()
    return net, scaler


def score_probe(
    net,
    scaler: StandardScaler,
    data: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]],
    eids: list[int],
) -> dict[int, np.ndarray]:
    """Score live-code tokens of each ``eid`` with ``(net, scaler)`` as float32 vectors."""
    import torch

    device = next(net.parameters()).device
    net.eval()
    scores: dict[int, np.ndarray] = {}
    with torch.inference_mode():
        for eid in eids:
            x_scaled = scaler.transform(data[eid][0].astype(np.float32, copy=False))
            logits = net(torch.tensor(x_scaled, dtype=torch.float32, device=device))
            scores[eid] = logits.detach().cpu().numpy().astype(np.float32, copy=False)
    return scores


def save_checkpoint(
    path: Path,
    net,
    scaler: StandardScaler,
    config: dict,
    *,
    provenance_identity: str | None = None,
) -> Path:
    """Save probe state_dict, scaler statistics, and config atomically."""
    import torch

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "state_dict": {k: v.detach().cpu().clone() for k, v in net.state_dict().items()},
        "mean": np.asarray(scaler.mean_, dtype=np.float64),
        "scale": np.asarray(scaler.scale_, dtype=np.float64),
        "config": dict(config),
        "provenance_identity": provenance_identity,
    }
    tmp = target.with_name(target.name + ".tmp.pt")
    torch.save(payload, tmp)
    tmp.replace(target)
    return target


def load_checkpoint(path: Path, device: str = "cuda"):
    """Load a saved probe checkpoint into ``(net, scaler, config)``."""
    import torch

    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    ckpt = torch.load(Path(path), map_location="cpu", weights_only=False)
    cfg = dict(ckpt["config"])
    scaler = StandardScaler()
    scaler.mean_ = np.asarray(ckpt["mean"], dtype=np.float64)
    scaler.scale_ = np.asarray(ckpt["scale"], dtype=np.float64)
    scaler.var_ = scaler.scale_ ** 2
    scaler.n_features_in_ = int(len(scaler.mean_))
    net = build_probe(len(scaler.mean_), width=int(cfg.get("width", 0))).to(device)
    net.load_state_dict(ckpt["state_dict"])
    net.eval()
    return net, scaler, cfg


def token_auc(
    data: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]],
    scores_by_eid: dict[int, np.ndarray],
) -> float:
    """Compute token-level ROC AUC across all functions in ``scores_by_eid``."""
    y = np.concatenate([data[eid][1] for eid in scores_by_eid])
    s = np.concatenate([scores_by_eid[eid] for eid in scores_by_eid])
    return float(roc_auc_score(y, s))


def token_auc_ci(
    rows: list[dict],
    data: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]],
    scores_by_eid: dict[int, np.ndarray],
    *,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict:
    """Token-level ROC AUC with pair-clustered bootstrap 95% CI using ``infra.stats.auc_ci``."""
    if not rows or not any(len(scores_by_eid[row["eid"]]) for row in rows):
        return {"available": False, "reason": "empty_slice", "auc": None, "ci95": None}
    y = np.concatenate([data[row["eid"]][1] for row in rows])
    scores = np.concatenate([scores_by_eid[row["eid"]] for row in rows])
    pairs = np.concatenate([np.repeat(row["pair_id"], len(scores_by_eid[row["eid"]])) for row in rows])
    if len(np.unique(y)) < 2:
        return {"available": False, "reason": "single_class", "auc": None, "ci95": None, "n_tokens": int(len(y))}
    estimate = auc_ci(y, scores, pair_ids=pairs, boot=PairIndices(seed=seed, draws=n_boot))
    return {
        "available": True,
        "auc": float(estimate.value),
        "ci95": [float(estimate.ci95[0]), float(estimate.ci95[1])],
        "bootstrap_pairs": int(n_boot),
        "seed": int(seed),
    }


def oof_threshold_1pct_fpr(
    data: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]],
    rows: list[dict],
    *,
    width: int,
    C: float,
    epochs: int = 30,
    folds: int = 5,
    fold_seed: int = 42,
    quantile: float = 0.99,
    device: str = "cuda",
) -> tuple[float, list[dict]]:
    """5-fold group-clean out-of-fold 1%-FPR threshold on training-negative max token scores."""
    import torch

    groups = sorted({row["group_id"] for row in rows if row["split"] == "train"})
    oof_records: list[dict] = []
    for _, held_indices in KFold(folds, shuffle=True, random_state=fold_seed).split(groups):
        held = {groups[idx] for idx in held_indices}
        fit_eids = [row["eid"] for row in rows if row["token_training"] and row["group_id"] not in held]
        neg_eids = [
            row["eid"] for row in rows if row["split"] == "train" and row["group_id"] in held and row["label"] == 0
        ]
        fold_net, fold_scaler = fit_probe(data, fit_eids, width, C, epochs=epochs, device=device)
        fold_scores = score_probe(fold_net, fold_scaler, data, neg_eids)
        for eid, vec in fold_scores.items():
            oof_records.append({"eid": int(eid), "score": float(vec.max())})
        del fold_net
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    threshold = at_quantile(np.array([rec["score"] for rec in oof_records], dtype=np.float64), quantile)
    return threshold, oof_records


def _filter_language(rows: list[dict], lang: str) -> list[dict]:
    if lang == "pooled":
        return rows
    if lang == "python":
        return [row for row in rows if row["lang"] == "python"]
    return [row for row in rows if row["lang"] in ("c", "cpp", "c++")]


def train_token_heads(
    dataset: str,
    model: Model,
    *,
    layers: list[int] | None = None,
    widths: tuple[int, ...] = DEFAULT_WIDTHS,
    Cs: tuple[float, ...] = DEFAULT_CS,
    epochs: int = 30,
    device: str = "cuda",
    acts_dir: Path | None = None,
    out_dir: Path | None = None,
    manifest_path: Path | None = None,
) -> dict:
    """Sweep ``(layer, width, C)``, select best linear and MLP heads on validation, and evaluate on test."""
    import torch

    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    manifest = Path(manifest_path) if manifest_path is not None else paths.manifest(dataset)
    acts = Path(acts_dir) if acts_dir is not None else paths.activations_dir(dataset, model)
    out = Path(out_dir) if out_dir is not None else paths.head_dir(dataset, model)
    trials_dir = out / "trials"
    trials_dir.mkdir(parents=True, exist_ok=True)

    prov = read_provenance(acts)
    all_rows = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
    rows = [row for row in all_rows if row["eligible"]]

    available = completed_layers(acts, prov)
    requested = sorted(set(layers)) if layers is not None else available
    if not requested:
        raise ValueError(f"No extracted layers available in {acts}")
    validate_store(acts, prov, rows, requested)

    train_eids = [row["eid"] for row in rows if row["token_training"]]
    val_eids = [row["eid"] for row in rows if row["token_validation"]]
    test_rows = [row for row in rows if row["token_eval"]]
    test_eids = [row["eid"] for row in test_rows]

    progress_path = out / "trials-progress.json"
    trials: list[dict] = json.loads(progress_path.read_text()) if progress_path.exists() else []
    completed = {trial_key(t["layer"], t["width"], t["C"]) for t in trials}

    for layer in requested:
        data = None
        for width in widths:
            for C in Cs:
                key = trial_key(layer, width, C)
                ckpt_path = trials_dir / f"{key}.pt"
                if key in completed and ckpt_path.exists():
                    continue
                if data is None:
                    data = load_layer_activations(rows, acts, layer)
                net, scaler = fit_probe(data, train_eids, width, C, epochs=epochs, device=device)
                val_auc = token_auc(data, score_probe(net, scaler, data, val_eids))
                if not math.isfinite(val_auc):
                    raise RuntimeError(f"Non-finite validation AUC for {key}")
                record = {"layer": int(layer), "width": int(width), "C": float(C), "val_auc": float(val_auc)}
                save_checkpoint(ckpt_path, net, scaler, record, provenance_identity=prov["identity"])
                trials.append(record)
                completed.add(key)
                write_json_atomic(progress_path, trials)
                print(f"[train] {dataset}/{model.key} {key} val_auc={val_auc:.5f}", flush=True)
                del net
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        del data

    selected: dict[str, dict] = {}
    for family in ("linear", "mlp"):
        family_trials = [t for t in trials if bool(t["width"]) == (family == "mlp")]
        if not family_trials:
            continue
        best = select_best_trial(family_trials)
        selected[family] = best
        src = trials_dir / f"{trial_key(best['layer'], best['width'], best['C'])}.pt"
        dest = out / f"{family}.pt" if out_dir is not None else paths.head_checkpoint(dataset, model, family)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dest)

    write_json_atomic(
        out / "selection.json" if out_dir is not None else paths.head_selection(dataset, model),
        {"provenance": prov, "trials": trials, "selected": selected},
    )

    results: dict[str, dict] = {}
    for family, cfg in selected.items():
        layer = int(cfg["layer"])
        data = load_layer_activations(rows, acts, layer)
        ckpt_path = out / f"{family}.pt" if out_dir is not None else paths.head_checkpoint(dataset, model, family)
        net, scaler, _ = load_checkpoint(ckpt_path, device=device)
        test_scores = score_probe(net, scaler, data, test_eids)

        scores_path = (
            out / f"{family}-scores.npz" if out_dir is not None else paths.head_scores(dataset, model, family)
        )
        tmp_npz = scores_path.with_name(scores_path.name + ".tmp.npz")
        np.savez_compressed(tmp_npz, **{str(eid): vec for eid, vec in test_scores.items()})
        tmp_npz.replace(scores_path)

        test_by_lang = {
            lang: token_auc_ci(_filter_language(test_rows, lang), data, test_scores)
            for lang in ("pooled", "python", "cpp")
        }

        threshold, oof_records = oof_threshold_1pct_fpr(
            data,
            rows,
            width=int(cfg["width"]),
            C=float(cfg["C"]),
            epochs=epochs,
            device=device,
        )
        y_func = np.array([row["label"] for row in test_rows], dtype=int)
        max_scores = np.array([float(test_scores[row["eid"]].max()) for row in test_rows], dtype=np.float64)
        flagged = max_scores > threshold
        results[family] = {
            "config": cfg,
            "test": test_by_lang,
            "threshold_1pct_fpr": threshold,
            "oof_train_negatives": oof_records,
            "test_function_detection": {
                "auc": float(roc_auc_score(y_func, max_scores)),
                "threshold": threshold,
                "tpr": float(flagged[y_func == 1].mean()),
                "fpr": float(flagged[y_func == 0].mean()),
                "rows": [
                    {"eid": int(row["eid"]), "label": int(row["label"]), "score": float(sc)}
                    for row, sc in zip(test_rows, max_scores)
                ],
            },
        }
        del net, data
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    record_path = out / "training.json" if out_dir is not None else paths.head_record(dataset, model)
    write_json_atomic(record_path, results)
    return results


def export_split_scores(
    dataset: str,
    model: Model,
    *,
    kinds: tuple[str, ...] = ("linear", "mlp"),
    device: str = "cuda",
    acts_dir: Path | None = None,
    out_dir: Path | None = None,
    manifest_path: Path | None = None,
) -> dict[str, dict[str, dict]]:
    """Export per-split live-code token score tables (``{kind}-{split}.npz``) for finalized heads."""
    import torch

    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    manifest = Path(manifest_path) if manifest_path is not None else paths.manifest(dataset)
    acts = Path(acts_dir) if acts_dir is not None else paths.activations_dir(dataset, model)
    out = Path(out_dir) if out_dir is not None else paths.head_dir(dataset, model)
    prov = read_provenance(acts)
    smap = eid_shard_map(prov)

    all_rows = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
    rows = [row for row in all_rows if row["eligible"]]
    all_eids = [int(row["eid"]) for row in rows]

    summary: dict[str, dict[str, dict]] = {}
    for kind in kinds:
        ckpt_path = out / f"{kind}.pt" if out_dir is not None else paths.head_checkpoint(dataset, model, kind)
        net, scaler, cfg = load_checkpoint(ckpt_path, device=device)
        layer = int(cfg["layer"])
        data = load_layer_activations(rows, acts, layer)
        scores = score_probe(net, scaler, data, all_eids)

        # Cross-check against saved test scores if present.
        saved_test_path = (
            out / f"{kind}-scores.npz" if out_dir is not None else paths.head_scores(dataset, model, kind)
        )
        if saved_test_path.exists():
            with np.load(saved_test_path) as saved:
                for row in rows:
                    if row["split"] == "test" and row.get("token_eval", True):
                        eid = int(row["eid"])
                        if not np.allclose(scores[eid], saved[str(eid)], atol=1e-3, rtol=0.0):
                            raise ValueError(f"Split export disagrees with {saved_test_path.name} on eid={eid}")

        by_split: dict[str, list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = {
            s: [] for s in SPLITS
        }
        for row in rows:
            eid = int(row["eid"])
            meta_path, _ = entry_paths(acts, layer, eid, shard_map=smap)
            with np.load(meta_path) as meta:
                live = meta["live"]
                token_indices = np.flatnonzero(live).astype(np.int64)
                offsets = meta["offsets"][live].astype(np.int32)
                spans = meta["spans"][:, live]
                y = spans.any(axis=0) if len(spans) else np.zeros(len(token_indices), dtype=bool)
            if not np.array_equal(y, data[eid][1]) or scores[eid].shape != y.shape:
                raise ValueError(f"Metadata/score alignment error for eid={eid}")
            by_split[row["split"]].append((eid, token_indices, offsets, y, scores[eid].astype(np.float32)))

        summary[kind] = {}
        for split in SPLITS:
            items = by_split[split]
            arrays = {
                "eid": np.concatenate([np.full(len(item[4]), item[0], dtype=np.int64) for item in items]),
                "token_index": np.concatenate([item[1] for item in items]).astype(np.int64),
                "offsets": np.concatenate([item[2] for item in items], axis=0).astype(np.int32),
                "y": np.concatenate([item[3] for item in items]).astype(bool),
                "scores": np.concatenate([item[4] for item in items]).astype(np.float32),
            }
            if not np.isfinite(arrays["scores"]).all():
                raise ValueError(f"Non-finite exported scores for {dataset}/{model.key}/{kind}/{split}")
            dest = (
                out / f"{kind}-{split}.npz"
                if out_dir is not None
                else paths.split_scores(dataset, model, kind, split)
            )
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_name(dest.name + ".tmp.npz")
            np.savez_compressed(tmp, **arrays)
            tmp.replace(dest)
            summary[kind][split] = {
                "path": str(dest),
                "tokens": int(len(arrays["scores"])),
                "functions": int(len(items)),
            }

        del net, data
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train token-level linear and MLP probes from cached activations.")
    parser.add_argument("--dataset", required=True, choices=("sven", "primevul"))
    parser.add_argument("--model", required=True, help="Model key from infra.models.MODELS")
    parser.add_argument("--layers", help="Comma-separated layers to sweep (default: all extracted)")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--export-splits", action="store_true", help="Also write {linear,mlp}-{train,validation,test}.npz")
    args = parser.parse_args(argv)

    model = MODELS[args.model]
    layers = [int(x) for x in args.layers.split(",")] if args.layers else None
    train_token_heads(args.dataset, model, layers=layers, epochs=args.epochs, device=args.device)
    if args.export_splits:
        export_split_scores(args.dataset, model, device=args.device)


if __name__ == "__main__":
    main()
