"""Unified per-CWE probe training (PrimeVul 12x12 grid & SVEN matched-patch) and matched-layer transfer.

Reuses the span-max linear probe trainer from ``infra.training.token_probes`` and cached
layer activations from ``infra.training.activation_store``.

Outputs:
  - Per-CWE: ``store/percwe/{dataset}/{model.slug}/``
      - ``CWE-{num}-scores.npz`` (keyed by ``str(eid)``, compatible with ``infra.scores.TokenScores``)
      - ``CWE-{num}-linear.pt``
      - ``grid.json``
  - Matched-layer transfer (SVEN <-> PrimeVul): ``store/transfer/{model.slug}/``
      - ``L{layer}-{source}-to-{target}.npz`` (arrays ``y``, ``score``, ``pair``, compatible with
        ``infra.scores.LabelledTokenScores``)
      - ``L{layer}-grid.json``
"""
from __future__ import annotations

import argparse
import gc
import json
import re
from pathlib import Path

from infra import paths
from infra.models import MODELS, Model
from infra.stats import PairIndices, auc_ci
from infra.training.activation_store import (
    eid_shard_map,
    entry_paths,
    read_provenance,
    validate_store,
    write_json_atomic,
)
from infra.training.token_probes import (
    DEFAULT_CS,
    fit_probe,
    load_checkpoint,
    load_layer_activations,
    save_checkpoint,
    score_probe,
    select_best_trial,
)
import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

PRIMEVUL_CWES: tuple[int, ...] = (119, 125, 190, 20, 200, 369, 415, 416, 476, 617, 703, 787)
TRANSFER_POPULATIONS: tuple[str, ...] = ("sven", "sven_cpp", "primevul")


def row_cwe_str(row: dict) -> str | None:
    """Return the canonical uppercase CWE string of a vulnerable manifest row (e.g. ``'CWE-125'``)."""
    value = row.get("cwe") or row.get("vuln_type")
    if isinstance(value, list):
        value = value[0] if value else None
    if not value:
        return None
    text = str(value).strip()
    if text.lower().startswith("cwe-"):
        return "CWE-" + text[4:]
    return text


def cwe_number(cwe: str | int) -> int:
    """Parse integer CWE number from ``'CWE-089'``, ``'CWE-89'``, or ``89``."""
    if isinstance(cwe, int):
        return cwe
    match = re.fullmatch(r"CWE-(\d+)", str(cwe).strip())
    if not match:
        raise ValueError(f"Expected 'CWE-<digits>' or int, got {cwe!r}")
    return int(match.group(1))


def pack_token_arrays(
    rows: list[dict],
    data: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]],
    scores: dict[int, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Concatenate live-token ``(y, score, pair_id)`` vectors across ``rows`` in manifest order."""
    eids = [int(row["eid"]) for row in rows]
    y = np.concatenate([data[eid][1] for eid in eids]).astype(bool)
    s = np.concatenate([scores[eid] for eid in eids]).astype(np.float32)
    pair = np.concatenate([np.repeat(str(row["pair_id"]), len(scores[int(row["eid"])])) for row in rows])
    return y, s, pair


def _load_eligible_rows(dataset: str, manifest_path: Path | None = None) -> list[dict]:
    manifest = Path(manifest_path) if manifest_path is not None else paths.manifest(dataset)
    rows = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
    return [row for row in rows if row["eligible"]]


def _fit_best_linear_c(
    data: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]],
    train_eids: list[int],
    val_eids: list[int],
    layer: int,
    *,
    Cs: tuple[float, ...] = DEFAULT_CS,
    epochs: int = 30,
    device: str = "cuda",
):
    """Fit linear probes across ``Cs`` and return ``(best_net, best_scaler, best_cfg, trials)``."""
    import torch

    val_y = np.concatenate([data[eid][1] for eid in val_eids])
    best_tuple = None
    trials: list[dict] = []
    for C in Cs:
        net, scaler = fit_probe(data, train_eids, width=0, C=C, epochs=epochs, device=device)
        val_pred = score_probe(net, scaler, data, val_eids)
        val_s = np.concatenate([val_pred[eid] for eid in val_eids])
        val_auc = float(roc_auc_score(val_y, val_s))
        record = {"layer": int(layer), "width": 0, "C": float(C), "val_auc": val_auc}
        trials.append(record)
        state_cpu = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        if best_tuple is None or val_auc > best_tuple[0]["val_auc"]:
            best_tuple = (record, state_cpu, scaler)
        del net
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    best_cfg, best_state, best_scaler = best_tuple
    from infra.training.token_probes import build_probe

    best_net = build_probe(len(best_scaler.mean_), width=0).to(device)
    best_net.load_state_dict(best_state)
    best_net.eval()
    return best_net, best_scaler, best_cfg, trials


def run_primevul_percwe_grid(
    model: Model,
    *,
    layer: int | None = None,
    cwes: tuple[int, ...] = PRIMEVUL_CWES,
    Cs: tuple[float, ...] = DEFAULT_CS,
    epochs: int = 30,
    n_boot: int = 1000,
    seed: int = 42,
    device: str = "cuda",
    acts_dir: Path | None = None,
    out_dir: Path | None = None,
    manifest_path: Path | None = None,
) -> dict:
    """Train one PrimeVul linear probe per CWE and evaluate the full ``len(cwes) x len(cwes)`` grid."""
    import torch

    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    if layer is None:
        _, _, head_cfg = load_checkpoint(paths.head_checkpoint("primevul", model, "linear"), device="cpu")
        layer = int(head_cfg["layer"])

    acts = Path(acts_dir) if acts_dir is not None else paths.activations_dir("primevul", model)
    dest = Path(out_dir) if out_dir is not None else paths.per_cwe_dir("primevul", model)
    dest.mkdir(parents=True, exist_ok=True)

    rows = _load_eligible_rows("primevul", manifest_path)
    prov = read_provenance(acts)
    validate_store(acts, prov, rows, [layer])
    data = load_layer_activations(rows, acts, layer)

    train_rows = [row for row in rows if row["token_training"]]
    val_rows = [row for row in rows if row["token_validation"]]
    test_rows = [row for row in rows if row["token_eval"]]
    test_eids = [int(row["eid"]) for row in test_rows]

    boot = PairIndices(seed=seed, draws=n_boot)
    n_cells = len(cwes) ** 2
    cells: list[dict] = []

    for src_num in cwes:
        src_name = f"CWE-{src_num}"
        src_train = [int(row["eid"]) for row in train_rows if row["label"] == 0 or row_cwe_str(row) == src_name]
        src_val = [int(row["eid"]) for row in val_rows if row["label"] == 0 or row_cwe_str(row) == src_name]

        has_train_pos = any(data[eid][1].any() for eid in src_train)
        has_val_pos = any(data[eid][1].any() for eid in src_val)
        if not has_train_pos or not has_val_pos:
            for tgt_num in cwes:
                cells.append({
                    "source": src_name,
                    "target": f"CWE-{tgt_num}",
                    "status": "UNAVAILABLE",
                    "reason": "No train or validation positive live-code tokens",
                })
            continue

        net, scaler, cfg, _ = _fit_best_linear_c(
            data, src_train, src_val, layer, Cs=Cs, epochs=epochs, device=device
        )
        save_checkpoint(dest / f"{src_name}-linear.pt", net, scaler, cfg, provenance_identity=prov["identity"])

        test_pred = score_probe(net, scaler, data, test_eids)
        scores_path = (
            dest / f"{src_name}-scores.npz"
            if out_dir is not None
            else paths.per_cwe_probe_scores(model, src_num, dataset="primevul")
        )
        tmp_npz = scores_path.with_name(scores_path.name + ".tmp.npz")
        np.savez_compressed(tmp_npz, **{str(eid): vec for eid, vec in test_pred.items()})
        tmp_npz.replace(scores_path)

        for tgt_num in cwes:
            tgt_name = f"CWE-{tgt_num}"
            cell_rows = [row for row in test_rows if row["label"] == 0 or row_cwe_str(row) == tgt_name]
            y, s, pair = pack_token_arrays(cell_rows, data, test_pred)
            if len(np.unique(y)) < 2:
                cells.append({
                    "source": src_name,
                    "target": tgt_name,
                    "status": "UNAVAILABLE",
                    "reason": "No test positive live-code tokens",
                })
                continue
            estimate = auc_ci(y, s, pair_ids=pair, boot=boot, point="mann-whitney")
            p_raw, _ = estimate.p_value(null=0.5)
            cells.append({
                "source": src_name,
                "target": tgt_name,
                "status": "PASS",
                "auc": float(estimate.value),
                "ci95": [float(estimate.ci95[0]), float(estimate.ci95[1])],
                "p_raw": float(p_raw),
                "p_bonferroni": min(1.0, float(p_raw) * n_cells),
                "multiplicity": n_cells,
                "n_boot": int(n_boot),
                "n_positive": int(y.sum()),
                "n_tokens": int(len(y)),
            })

        del net
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        grid_path = dest / "grid.json" if out_dir is not None else paths.per_cwe_grid(model, dataset="primevul")
        write_json_atomic(
            grid_path,
            {
                "dataset": "primevul",
                "model": model.hf_id,
                "layer": int(layer),
                "expected": n_cells,
                "cells": cells,
            },
        )
        print(f"[percwe-primevul] {model.key} finished {src_name} ({len(cells)}/{n_cells} cells)", flush=True)

    return {"dataset": "primevul", "model": model.hf_id, "layer": int(layer), "cells": cells}


def _matched_pair_aucs(
    test_rows: list[dict],
    data: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]],
    scores: dict[int, np.ndarray],
    cwe: str,
) -> dict[str, float]:
    """Per-pair token AUC combining the vulnerable function of ``cwe`` with its fixed partner."""
    fixed_by_pair = {row["pair_id"]: row for row in test_rows if row["label"] == 0}
    out: dict[str, float] = {}
    for row in test_rows:
        if row["label"] != 1 or row_cwe_str(row) != cwe:
            continue
        eid_vuln = int(row["eid"])
        eid_fix = int(fixed_by_pair[row["pair_id"]]["eid"])
        y = np.concatenate([data[eid_vuln][1], data[eid_fix][1]])
        v = np.concatenate([scores[eid_vuln], scores[eid_fix]])
        if y.any() and not y.all():
            out[str(row["pair_id"])] = float(roc_auc_score(y, v))
    return out


def _summarize_matched_pairs(pair_scores: dict[str, dict[str, float]], *, n_boot: int = 10000, seed: int = 42) -> dict:
    """Pair-bootstrap mean matched-patch AUC and differences against ``per_cwe_probe``."""
    names = list(pair_scores.keys())
    pair_ids = sorted(pair_scores[names[0]])
    if not pair_ids:
        return {"available": False, "n": 0}
    mat = np.array([[pair_scores[name][pid] for pid in pair_ids] for name in names], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(pair_ids), size=(n_boot, len(pair_ids)))
    draws = mat[:, idx].mean(axis=2)
    out: dict = {"available": True, "n": len(pair_ids), "n_lt_10": len(pair_ids) < 10, "methods": {}, "differences": {}}
    for j, name in enumerate(names):
        out["methods"][name] = {
            "auc": float(mat[j].mean()),
            "ci95": np.quantile(draws[j], [0.025, 0.975]).tolist(),
            "pair_auc": pair_scores[name],
        }
    for j, name in enumerate(names[1:], start=1):
        out["differences"][f"{names[0]}_minus_{name}"] = {
            "delta": float((mat[0] - mat[j]).mean()),
            "ci95": np.quantile(draws[0] - draws[j], [0.025, 0.975]).tolist(),
        }
    return out


def run_sven_percwe(
    model: Model,
    *,
    layer: int | None = None,
    Cs: tuple[float, ...] = DEFAULT_CS,
    epochs: int = 30,
    device: str = "cuda",
    acts_dir: Path | None = None,
    out_dir: Path | None = None,
    manifest_path: Path | None = None,
) -> dict:
    """Train per-CWE SVEN linear probes and matched-patch text-scanner baselines."""
    import torch

    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    pooled_ckpt = paths.head_checkpoint("sven", model, "linear")
    pooled_net, pooled_scaler, pooled_cfg = load_checkpoint(pooled_ckpt, device=device)
    if layer is None:
        layer = int(pooled_cfg["layer"])

    acts = Path(acts_dir) if acts_dir is not None else paths.activations_dir("sven", model)
    dest = Path(out_dir) if out_dir is not None else paths.per_cwe_dir("sven", model)
    dest.mkdir(parents=True, exist_ok=True)

    rows = _load_eligible_rows("sven", manifest_path)
    prov = read_provenance(acts)
    validate_store(acts, prov, rows, [layer])
    smap = eid_shard_map(prov)
    data = load_layer_activations(rows, acts, layer)

    test_rows = [row for row in rows if row["token_eval"]]
    test_eids = [int(row["eid"]) for row in test_rows]
    pooled_scores = score_probe(pooled_net, pooled_scaler, data, test_eids)
    del pooled_net
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Precompute token text features once for the three text-scanner baselines.
    hv = HashingVectorizer(
        analyzer="char", ngram_range=(3, 5), n_features=2**18, alternate_sign=False, norm=None, dtype=np.float32
    )
    texts: dict[str, dict[int, list[str]]] = {"char48": {}, "causal_char": {}, "unigram": {}}
    hashed: dict[str, dict[int, sparse.csr_matrix]] = {"char48": {}, "causal_char": {}}
    for row in rows:
        eid = int(row["eid"])
        meta_path, _ = entry_paths(acts, layer, eid, shard_map=smap)
        with np.load(meta_path) as meta:
            offsets = meta["offsets"][meta["live"]]
        code = row["code"]
        texts["unigram"][eid] = [code[a:b].strip() for a, b in offsets]
        texts["char48"][eid] = [code[max(0, a - 48) : b + 48] for a, b in offsets]
        texts["causal_char"][eid] = [code[max(0, a - 48) : b] for a, b in offsets]
        hashed["char48"][eid] = hv.transform(texts["char48"][eid])
        hashed["causal_char"][eid] = hv.transform(texts["causal_char"][eid])

    cwe_list = sorted({str(row["cwe"]) for row in rows if row["label"] == 1 and row.get("cwe")})
    cells: list[dict] = []

    for cwe in cwe_list:
        train_eids = [
            int(row["eid"])
            for row in rows
            if row["split"] == "train" and row["token_training"] and (row["label"] == 0 or row["cwe"] == cwe)
        ]
        val_eids = [
            int(row["eid"])
            for row in rows
            if row["split"] == "validation" and (row["label"] == 0 or (row["cwe"] == cwe and row["token_validation"]))
        ]
        y_train = np.concatenate([data[eid][1] for eid in train_eids])
        y_val = np.concatenate([data[eid][1] for eid in val_eids])
        counts = {
            sp: sum(row["split"] == sp and row["label"] == 1 and row["cwe"] == cwe for row in rows)
            for sp in ("train", "validation", "test")
        }
        cell: dict = {
            "cwe": cwe,
            "counts_pairs": counts,
            "n_train_positive_tokens": int(y_train.sum()),
            "n_validation_positive_tokens": int(y_val.sum()),
            "selection": {},
        }
        if not y_train.any() or not y_val.any():
            cell["status"] = "UNAVAILABLE"
            cell["reason"] = "No train or validation positive live-code tokens"
            cell["pooled_only"] = _summarize_matched_pairs({"pooled_probe": _matched_pair_aucs(test_rows, data, pooled_scores, cwe)})
            cells.append(cell)
            continue

        net, scaler, cfg, probe_trials = _fit_best_linear_c(
            data, train_eids, val_eids, layer, Cs=Cs, epochs=epochs, device=device
        )
        preds: dict[str, dict[int, np.ndarray]] = {
            "per_cwe_probe": score_probe(net, scaler, data, test_eids),
            "pooled_probe": pooled_scores,
        }
        save_checkpoint(dest / f"{cwe}-linear.pt", net, scaler, cfg, provenance_identity=prov["identity"])
        cell["selection"]["per_cwe_probe"] = {"C": cfg["C"], "val_auc": cfg["val_auc"], "trials": probe_trials}
        del net
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        for kind in ("char48", "causal_char", "unigram"):
            if kind == "unigram":
                vocab = {tok: idx for idx, tok in enumerate(sorted({t for e in train_eids for t in texts["unigram"][e]} - {""}))}

                def feat_of(eid: int) -> sparse.csr_matrix:
                    toks = texts["unigram"][eid]
                    pairs_rc = [(j, vocab[t]) for j, t in enumerate(toks) if t in vocab]
                    rr = [p[0] for p in pairs_rc]
                    cc = [p[1] for p in pairs_rc]
                    return sparse.csr_matrix((np.ones(len(pairs_rc)), (rr, cc)), shape=(len(toks), len(vocab)))
            else:
                def feat_of(eid: int, _kind: str = kind) -> sparse.csr_matrix:
                    return hashed[_kind][eid]

            X_tr = sparse.vstack([feat_of(e) for e in train_eids])
            X_va = sparse.vstack([feat_of(e) for e in val_eids])
            best_sc = None
            sc_trials: list[dict] = []
            for C in Cs:
                clf = LogisticRegression(solver="liblinear", C=C, max_iter=1000, random_state=42).fit(X_tr, y_train)
                v_auc = float(roc_auc_score(y_val, clf.decision_function(X_va)))
                sc_trials.append({"C": float(C), "val_auc": v_auc})
                if best_sc is None or v_auc > best_sc[0]:
                    best_sc = (v_auc, float(C), clf)
            v_auc, best_C, best_clf = best_sc
            preds[kind] = {eid: best_clf.decision_function(feat_of(eid)).astype(np.float32) for eid in test_eids}
            cell["selection"][kind] = {"C": best_C, "val_auc": v_auc, "trials": sc_trials}

        pair_aucs = {name: _matched_pair_aucs(test_rows, data, pred, cwe) for name, pred in preds.items()}
        cell["matched_patch"] = _summarize_matched_pairs(pair_aucs)
        cell["status"] = "PASS" if cell["matched_patch"]["available"] else "UNAVAILABLE"
        cells.append(cell)

        num = cwe_number(cwe)
        scores_path = (
            dest / f"CWE-{num}-scores.npz"
            if out_dir is not None
            else paths.per_cwe_probe_scores(model, num, dataset="sven")
        )
        tmp_npz = scores_path.with_name(scores_path.name + ".tmp.npz")
        np.savez_compressed(tmp_npz, **{str(eid): vec for eid, vec in preds["per_cwe_probe"].items()})
        tmp_npz.replace(scores_path)

        grid_path = dest / "grid.json" if out_dir is not None else paths.per_cwe_grid(model, dataset="sven")
        write_json_atomic(grid_path, {"dataset": "sven", "model": model.hf_id, "layer": int(layer), "cells": cells})
        print(f"[percwe-sven] {model.key} finished {cwe}", flush=True)

    return {"dataset": "sven", "model": model.hf_id, "layer": int(layer), "cells": cells}


def run_matched_transfer(
    model: Model,
    *,
    layers: list[int] | None = None,
    Cs: tuple[float, ...] = DEFAULT_CS,
    epochs: int = 30,
    n_boot: int = 1000,
    seed: int = 42,
    device: str = "cuda",
    out_dir: Path | None = None,
) -> dict[int, list[dict]]:
    """Run matched-layer cross-dataset transfer across ``(sven, sven_cpp, primevul)``."""
    import torch

    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    own_heads: dict[str, tuple[Path, int]] = {}
    for ds in ("sven", "primevul"):
        ckpt = paths.head_checkpoint(ds, model, "linear")
        if ckpt.exists():
            _, _, cfg = load_checkpoint(ckpt, device="cpu")
            own_heads[ds] = (ckpt, int(cfg["layer"]))

    target_layers = sorted(set(layers)) if layers is not None else sorted({lyr for _, lyr in own_heads.values()})
    if not target_layers:
        raise ValueError(f"No layers specified and no saved linear heads found for {model.key}")

    dest = Path(out_dir) if out_dir is not None else paths.transfer_dir(model)
    dest.mkdir(parents=True, exist_ok=True)

    rows_by_ds = {ds: _load_eligible_rows(ds) for ds in ("sven", "primevul")}
    boot = PairIndices(seed=seed, draws=n_boot)
    grids: dict[int, list[dict]] = {}

    for layer in target_layers:
        data_by_ds = {}
        for ds in ("sven", "primevul"):
            acts = paths.activations_dir(ds, model)
            prov = read_provenance(acts)
            validate_store(acts, prov, rows_by_ds[ds], [layer])
            data_by_ds[ds] = load_layer_activations(rows_by_ds[ds], acts, layer)

        grid_rows: list[dict] = []
        for source in TRANSFER_POPULATIONS:
            src_ds = "primevul" if source == "primevul" else "sven"
            src_rows = [
                row
                for row in rows_by_ds[src_ds]
                if source != "sven_cpp" or row["lang"] in ("c", "cpp", "c++")
            ]

            own_entry = own_heads.get(source)
            if own_entry is not None and own_entry[1] == layer:
                head_path = own_entry[0]
                net, scaler, _ = load_checkpoint(head_path, device=device)
            else:
                tr_eids = [int(row["eid"]) for row in src_rows if row["token_training"]]
                va_eids = [int(row["eid"]) for row in src_rows if row["token_validation"]]
                net, scaler, best_cfg, _ = _fit_best_linear_c(
                    data_by_ds[src_ds], tr_eids, va_eids, layer, Cs=Cs, epochs=epochs, device=device
                )
                head_path = dest / f"L{layer}-{source}.pt"
                save_checkpoint(head_path, net, scaler, best_cfg)

            for target in TRANSFER_POPULATIONS:
                tgt_ds = "primevul" if target == "primevul" else "sven"
                tgt_rows = [
                    row
                    for row in rows_by_ds[tgt_ds]
                    if row["token_eval"] and (target != "sven_cpp" or row["lang"] in ("c", "cpp", "c++"))
                ]
                tgt_eids = [int(row["eid"]) for row in tgt_rows]
                pred = score_probe(net, scaler, data_by_ds[tgt_ds], tgt_eids)
                y, s, pair = pack_token_arrays(tgt_rows, data_by_ds[tgt_ds], pred)

                cell_path = (
                    dest / f"L{layer}-{source}-to-{target}.npz"
                    if out_dir is not None
                    else paths.transfer_cell_scores(model, layer, source, target)
                )
                tmp_npz = cell_path.with_name(cell_path.name + ".tmp.npz")
                np.savez_compressed(tmp_npz, y=y, score=s, pair=pair)
                tmp_npz.replace(cell_path)

                estimate = auc_ci(y, s, pair_ids=pair, boot=boot, point="mann-whitney")
                grid_rows.append({
                    "source": source,
                    "target": target,
                    "layer": int(layer),
                    "head": str(head_path.name),
                    "auc": float(estimate.value),
                    "ci95": [float(estimate.ci95[0]), float(estimate.ci95[1])],
                })

            del net
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        grid_path = (
            dest / f"L{layer}-grid.json" if out_dir is not None else paths.matched_transfer_grid(model, layer)
        )
        write_json_atomic(grid_path, grid_rows)
        grids[layer] = grid_rows
        print(f"[transfer] {model.key} L{layer} complete ({len(grid_rows)} cells)", flush=True)

        del data_by_ds
        gc.collect()

    return grids


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run per-CWE probe grids or matched-layer cross-dataset transfer.")
    parser.add_argument("task", choices=("primevul-percwe", "sven-percwe", "transfer"))
    parser.add_argument("--model", required=True, help="Model key from infra.models.MODELS")
    parser.add_argument("--layers", default=None, help="Optional comma-separated layer index(es)")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)

    model = MODELS[args.model]
    layer_list = [int(x) for x in args.layers.split(",")] if args.layers else None

    if args.task == "primevul-percwe":
        run_primevul_percwe_grid(
            model,
            layer=layer_list[0] if layer_list else None,
            epochs=args.epochs,
            device=args.device,
        )
    elif args.task == "sven-percwe":
        run_sven_percwe(
            model,
            layer=layer_list[0] if layer_list else None,
            epochs=args.epochs,
            device=args.device,
        )
    else:
        run_matched_transfer(
            model,
            layers=layer_list,
            epochs=args.epochs,
            device=args.device,
        )


if __name__ == "__main__":
    main()
