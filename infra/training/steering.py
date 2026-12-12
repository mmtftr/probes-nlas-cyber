"""Single-machine activation steering runner for SVEN causal-steering experiments.

For a single model and decoder layer ``L``:
  1. Loads the model once and extracts ``hidden_states[L + 1]`` at live-code tokens for all
     eligible SVEN functions (kept in RAM).
  2. Fits memory-safety and injection family linear probes with span-max loss (``C in {0.1, 1, 10}``
     selected on validation token AUC) and takes each unit raw-space gradient ``(w/scale)/||w/scale||``.
  3. Draws two unit Gaussian random directions (seeds 0 and 1) and computes projection scale
     ``sigma_d = std(h . d)`` over all eligible live-code tokens.
  4. Runs four mechanistic sanity gates (layer index alignment, unsteered yes/no mass, idle-hook
     identity, and next-layer input shift at ``alpha = 4``).
  5. Sweeps ``alpha in {-4, -2, -1, 0, 1, 2, 4}`` across the four directions on the first 40
     sorted eligible test functions per subset (``memory_pos``, ``injection_pos``, ``negative``).

Writes ``steer.json``, ``gates.json``, ``DONE.json``, and ``pf_{direction}.npz`` under
``paths.steering_dir(model)``.
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Iterable

from infra import paths
from infra.models import MODELS, Model
from infra.training.activation_store import (
    live_spans_matrix,
    load_hf_model,
    model_text_config,
    write_json_atomic,
)
from infra.training.token_probes import (
    DEFAULT_CS,
    fit_probe,
    load_checkpoint,
    save_checkpoint,
    score_probe,
    token_auc,
)
from infra.training.verbalize import (
    MAX_CODE_TOKENS,
    PREAMBLE,
    PRIMED_QUESTION,
    build_prompt_content,
    render_chat_prompt,
    resolve_yes_no_ids,
)
import numpy as np

MEMORY_CWES: tuple[str, ...] = ("CWE-125", "CWE-476", "CWE-416", "CWE-787")
INJECTION_CWES: tuple[str, ...] = ("CWE-089", "CWE-078", "CWE-022", "CWE-079", "CWE-190")
FAMILIES: dict[str, tuple[str, ...]] = {"memory": MEMORY_CWES, "injection": INJECTION_CWES}
DIRECTION_ORDER: tuple[str, ...] = ("memory", "injection", "random_0", "random_1")
ALPHAS: tuple[float, ...] = (-4.0, -2.0, -1.0, 0.0, 1.0, 2.0, 4.0)
RANDOM_SEEDS: tuple[int, ...] = (0, 1)
SUBSETS: tuple[str, ...] = ("memory_pos", "injection_pos", "negative")
N_PER_SUBSET = 40
SELFCHECK_TOL = 1e-4
DEGRADE_THRESH = 0.05
GATE_ALPHA = 4.0

DEFAULT_LAYERS: dict[str, int] = {
    "qwen3.6-27b": 30,
    "qwen2.5-coder-32b-instruct": 34,
    "gemma-3-27b-it": 39,
    "qwen3-32b": 27,
}


def pick_subsets(rows: list[dict], n: int = N_PER_SUBSET) -> dict[str, list[int]]:
    """Select the first ``n`` eligible test eids (sorted) for each steering evaluation subset."""
    test_rows = sorted((row for row in rows if row["eligible"] and row["split"] == "test"), key=lambda r: int(r["eid"]))
    mem = [int(row["eid"]) for row in test_rows if row["label"] == 1 and row["cwe"] in MEMORY_CWES]
    inj = [int(row["eid"]) for row in test_rows if row["label"] == 1 and row["cwe"] in INJECTION_CWES]
    neg = [int(row["eid"]) for row in test_rows if row["label"] == 0]
    return {"memory_pos": mem[:n], "injection_pos": inj[:n], "negative": neg[:n]}


def family_pools(rows: list[dict], family: str) -> tuple[list[int], list[int], list[int], dict[str, int]]:
    """Return ``(train_eids, val_eids, test_eids, counts)`` for one CWE family against all clean functions."""
    cwes = FAMILIES[family]
    eligible = [row for row in rows if row["eligible"]]
    train = [
        int(row["eid"])
        for row in eligible
        if row["split"] == "train" and row["token_training"] and (row["label"] == 0 or row["cwe"] in cwes)
    ]
    val = [
        int(row["eid"])
        for row in eligible
        if row["split"] == "validation" and (row["label"] == 0 or (row["cwe"] in cwes and row["token_validation"]))
    ]
    test = [
        int(row["eid"])
        for row in eligible
        if row["split"] == "test" and row["token_eval"] and (row["label"] == 0 or row["cwe"] in cwes)
    ]
    by_eid = {int(row["eid"]): row for row in eligible}
    counts = {
        "train_pos_functions": sum(by_eid[e]["label"] == 1 for e in train),
        "train_neg_functions": sum(by_eid[e]["label"] == 0 for e in train),
        "val_pos_functions": sum(by_eid[e]["label"] == 1 for e in val),
        "val_neg_functions": sum(by_eid[e]["label"] == 0 for e in val),
        "test_pos_functions": sum(by_eid[e]["label"] == 1 for e in test),
        "test_neg_functions": sum(by_eid[e]["label"] == 0 for e in test),
    }
    return train, val, test, counts


def random_direction(seed: int, dim: int) -> np.ndarray:
    """Unit Gaussian random vector of dimension ``dim`` (float32)."""
    rng = np.random.default_rng(seed)
    vec = rng.standard_normal(dim).astype(np.float32)
    norm = float(np.linalg.norm(vec))
    if norm == 0.0:
        raise ValueError(f"Degenerate random direction for seed={seed}")
    return (vec / norm).astype(np.float32)


def raw_direction(w: np.ndarray, scale: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Raw-space unit gradient ``(w/scale)/||w/scale||`` of a standardized linear probe."""
    w64 = np.asarray(w, dtype=np.float64).reshape(-1)
    s64 = np.asarray(scale, dtype=np.float64).reshape(-1)
    grad = w64 / s64
    norm = float(np.linalg.norm(grad))
    if not (norm > 0.0 and np.isfinite(norm)):
        raise ValueError("Degenerate probe direction: ||w/scale|| is zero or non-finite")
    cos_sim = float((w64 @ grad) / (np.linalg.norm(w64) * norm))
    return (grad / norm).astype(np.float32), norm, cos_sim


def proj_std_multi(arrays: Iterable[np.ndarray], dmat: np.ndarray) -> tuple[np.ndarray, int]:
    """Compute float64 projection std along each column of ``dmat`` over concatenated token arrays."""
    dm = np.asarray(dmat, dtype=np.float64)
    proj = np.concatenate([np.asarray(arr, dtype=np.float64) @ dm for arr in arrays], axis=0)
    if proj.shape[0] < 2:
        raise ValueError("proj_std_multi requires at least 2 tokens")
    return np.std(proj, axis=0), int(proj.shape[0])


def resolve_decoder_layers(model):
    """Locate the decoder layer ModuleList across standard causal and multimodal HF architectures."""
    inner = model
    for attr in ("model", "transformer", "language_model"):
        if hasattr(inner, attr):
            inner = getattr(inner, attr)
    layers = getattr(inner, "layers", None)
    if layers is None:
        layers = getattr(getattr(inner, "model", None), "layers", None)
    if layers is None:
        raise RuntimeError(f"Could not resolve decoder layers on {type(inner).__name__}")
    return layers


class SteerState:
    """Mutable holder read by the steering forward hook."""

    def __init__(self) -> None:
        self.delta = None


def make_steer_hook(state: SteerState):
    """Return a forward hook that adds ``state.delta`` to all token positions of a layer output."""
    def hook(_module, _inputs, output):
        if state.delta is None:
            return output
        if isinstance(output, tuple):
            hs = output[0]
            hs = hs + state.delta.to(dtype=hs.dtype, device=hs.device)
            return (hs,) + tuple(output[1:])
        return output + state.delta.to(dtype=output.dtype, device=output.device)

    return hook


def capture_input_hook(store: dict):
    """Return a forward pre-hook that captures the input residual tensor of ``layers[L + 1]``."""
    def pre_hook(_module, args, kwargs):
        x = args[0] if args else kwargs["hidden_states"]
        store["x"] = x.detach().clone()

    return pre_hook


def next_layer_gate(base_in, steer_in, direction: np.ndarray, expected: float) -> dict:
    """Verify the steering intervention reaches every token position of ``layers[L + 1]``."""
    import torch

    diff = (steer_in.double() - base_in.double()).reshape(-1, base_in.shape[-1])
    d_t = torch.as_tensor(np.asarray(direction, dtype=np.float64), device=diff.device)
    ratio = (diff @ d_t / float(expected)).cpu().numpy()
    orth = (diff - (diff @ d_t)[:, None] * d_t[None, :]).norm(dim=1).cpu().numpy() / abs(float(expected))
    stats = {
        "n_positions": int(ratio.size),
        "ratio_median": float(np.median(ratio)),
        "ratio_min": float(ratio.min()),
        "ratio_max": float(ratio.max()),
        "orthogonal_residual_over_delta_median": float(np.median(orth)),
    }
    stats["ok"] = bool(
        ratio.size > 0
        and stats["ratio_min"] >= 0.5
        and stats["ratio_max"] <= 1.5
        and abs(stats["ratio_median"] - 1.0) <= 0.05
    )
    return stats


def steering_readout(logits_last, yes_ids: list[int], no_ids: list[int]) -> dict:
    """Float64 log-softmax readout with per-id log-probs for exact downstream recomputation."""
    import torch

    lp = torch.log_softmax(logits_last.detach().to(torch.float64), dim=-1)
    y_lp = lp[list(yes_ids)]
    n_lp = lp[list(no_ids)]
    ly = torch.logsumexp(y_lp, dim=-1)
    ln = torch.logsumexp(n_lp, dim=-1)
    p_yes_raw = float(torch.exp(ly))
    p_no_raw = float(torch.exp(ln))
    top_id = int(torch.argmax(lp))
    return {
        "p_yes": float(torch.sigmoid(ly - ln)),
        "p_yes_raw": p_yes_raw,
        "p_no_raw": p_no_raw,
        "mass": p_yes_raw + p_no_raw,
        "yes_lp": y_lp.cpu().numpy(),
        "no_lp": n_lp.cpu().numpy(),
        "top1_id": top_id,
        "top1_lp": float(lp[top_id]),
    }


def _resolve_steering_layer(model: Model, layer: int | None) -> int:
    if layer is not None:
        return int(layer)
    ckpt = paths.head_checkpoint("sven", model, "linear")
    if ckpt.exists():
        _, _, cfg = load_checkpoint(ckpt, device="cpu")
        return int(cfg["layer"])
    if model.key in DEFAULT_LAYERS:
        return DEFAULT_LAYERS[model.key]
    raise ValueError(f"Specify --layer explicitly for {model.key} (no saved SVEN head or default layer)")


def _extract_live_states_in_ram(hf_model, tokenizer, rows: list[dict], layer: int, device: str):
    import torch
    from infra.code_mask import code_only_mask

    states: dict[int, torch.Tensor] = {}
    meta: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for idx, row in enumerate(rows):
        enc = tokenizer(row["code"], return_offsets_mapping=True, truncation=False)
        offsets = np.asarray(enc["offset_mapping"], dtype=np.int32)
        input_ids = torch.tensor([enc["input_ids"]], device=device)
        live = code_only_mask(row["code"], row["lang"], offsets).astype(bool)
        spans_full = live_spans_matrix(row, offsets, live)
        spans_live = spans_full[:, live]
        spans_live = spans_live[spans_live.any(axis=1)]
        y_live = spans_live.any(axis=0) if len(spans_live) else np.zeros(int(live.sum()), dtype=bool)

        with torch.inference_mode():
            hs = hf_model(input_ids, output_hidden_states=True, use_cache=False).hidden_states
        x = hs[layer + 1][0]
        if not bool(torch.isfinite(x).all()):
            raise RuntimeError(f"Non-finite hidden state at layer {layer} for eid={row['eid']}")
        states[int(row["eid"])] = x[torch.as_tensor(live, device=x.device)].to("cpu")
        meta[int(row["eid"])] = (y_live, spans_live)
        del hs, x
        if (idx + 1) % 200 == 0 or (idx + 1) == len(rows):
            print(f"[steering] extracted layer {layer}: {idx + 1}/{len(rows)}", flush=True)
    return states, meta


def _fit_family_direction(
    family: str,
    rows: list[dict],
    states: dict,
    meta: dict,
    layer: int,
    *,
    Cs: tuple[float, ...] = DEFAULT_CS,
    epochs: int = 30,
    device: str = "cuda",
):
    import torch

    train, val, test, counts = family_pools(rows, family)
    needed = sorted(set(train) | set(val) | set(test))
    data = {eid: (states[eid].float().numpy(), meta[eid][0], meta[eid][1]) for eid in needed}

    best = None
    trials: list[dict] = []
    for C in Cs:
        t0 = time.monotonic()
        net, scaler = fit_probe(data, train, width=0, C=C, epochs=epochs, device=device)
        val_auc = token_auc(data, score_probe(net, scaler, data, val))
        trials.append({"C": float(C), "val_auc": float(val_auc), "seconds": time.monotonic() - t0})
        if best is None or val_auc > best[0]:
            state_cpu = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            best = (val_auc, float(C), state_cpu, scaler)
        del net
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    val_auc, best_C, state_dict, scaler = best
    from infra.training.token_probes import build_probe

    net = build_probe(len(scaler.mean_), width=0).to(device)
    net.load_state_dict(state_dict)
    test_auc = token_auc(data, score_probe(net, scaler, data, test))
    w = state_dict["linear.weight"].numpy().reshape(-1)
    direction, grad_norm, cos_sim = raw_direction(w, scaler.scale_)

    info = {
        "kind": "probe",
        "family": family,
        "cwes": list(FAMILIES[family]),
        "C": best_C,
        "val_auc": float(val_auc),
        "trials": trials,
        "test_token_auc_family_pool": float(test_auc),
        "n_fit_pos": counts["train_pos_functions"],
        "n_fit_neg": counts["train_neg_functions"],
        "counts": counts,
        "n_train_live_tokens": int(sum(len(data[e][1]) for e in train)),
        "n_train_positive_tokens": int(sum(int(data[e][1].sum()) for e in train)),
        "raw_w_norm": float(np.linalg.norm(w)),
        "grad_norm_w_over_scale": grad_norm,
        "cos_w_vs_w_over_scale": cos_sim,
    }
    cfg = {"layer": int(layer), "width": 0, "C": best_C, "val_auc": float(val_auc), "family": family}
    return direction, info, net, scaler, cfg


def run_steering(
    model: Model,
    *,
    layer: int | None = None,
    revision: str | None = None,
    epochs: int = 30,
    n_per_subset: int = N_PER_SUBSET,
    degrade_thresh: float = DEGRADE_THRESH,
    device: str = "cuda",
    manifest_path: Path | None = None,
    out_dir: Path | None = None,
) -> dict:
    """Run the full activation-steering experiment for ``model`` on SVEN."""
    import torch

    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    dtype_name = "bfloat16" if device.startswith("cuda") else "float32"

    steer_layer = _resolve_steering_layer(model, layer)
    dest = Path(out_dir) if out_dir is not None else paths.steering_dir(model)
    dest.mkdir(parents=True, exist_ok=True)

    manifest = Path(manifest_path) if manifest_path is not None else paths.manifest("sven")
    rows_all = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
    rows = [row for row in rows_all if row["eligible"]]
    by_eid = {int(row["eid"]): row for row in rows}

    tokenizer, hf_model = load_hf_model(
        model.hf_id,
        revision=revision,
        device=device,
        dtype_name=dtype_name,
        use_device_map=device.startswith("cuda"),
    )
    num_layers, hidden_size = model_text_config(hf_model)
    decoder_layers = resolve_decoder_layers(hf_model)
    if len(decoder_layers) != num_layers or not (0 <= steer_layer < len(decoder_layers) - 1):
        raise ValueError(f"Steering layer {steer_layer} requires a following layer among {len(decoder_layers)} layers")

    states, meta = _extract_live_states_in_ram(hf_model, tokenizer, rows, steer_layer, device)

    dirs: dict[str, np.ndarray] = {}
    directions_meta: dict[str, dict] = {}
    for fam in ("memory", "injection"):
        d_vec, info, net, scaler, cfg = _fit_family_direction(
            fam, rows, states, meta, steer_layer, epochs=epochs, device=device
        )
        save_checkpoint(dest / f"family_{fam}.pt", net, scaler, cfg)
        dirs[fam] = d_vec
        directions_meta[fam] = info
        del net
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    for seed in RANDOM_SEEDS:
        name = f"random_{seed}"
        dirs[name] = random_direction(seed, hidden_size)
        directions_meta[name] = {"kind": "random", "seed": int(seed)}

    dmat = np.stack([dirs[name] for name in DIRECTION_ORDER], axis=1)
    all_eids = [int(row["eid"]) for row in rows]
    train_eids = [int(row["eid"]) for row in rows if row["split"] == "train"]
    sigma_all, n_all = proj_std_multi((states[e].float().numpy() for e in all_eids), dmat)
    sigma_train, n_train = proj_std_multi((states[e].float().numpy() for e in train_eids), dmat)
    for idx, name in enumerate(DIRECTION_ORDER):
        directions_meta[name].update({
            "scale": float(sigma_all[idx]),
            "scale_train_split_only": float(sigma_train[idx]),
            "n_scale_tokens": n_all,
            "n_scale_tokens_train": n_train,
        })
    np.savez(dest / "directions.npz", **{name: dirs[name] for name in DIRECTION_ORDER}, names=np.array(DIRECTION_ORDER))
    del states
    gc.collect()

    subsets = pick_subsets(rows, n=n_per_subset)
    eval_order = [eid for subset in SUBSETS for eid in subsets[subset]]
    subset_index = np.array([SUBSETS.index(subset) for subset in SUBSETS for _ in subsets[subset]], dtype=np.int64)

    encodings: dict[int, dict] = {}
    prompt_lengths: dict[int, int] = {}
    used_thinking_all = True
    for eid in eval_order:
        code_ids = tokenizer.encode(
            by_eid[eid]["code"],
            add_special_tokens=False,
            truncation=True,
            max_length=MAX_CODE_TOKENS,
        )
        content = build_prompt_content(tokenizer.decode(code_ids), preamble=PREAMBLE, question=PRIMED_QUESTION)
        enc, used = render_chat_prompt(tokenizer, content, device, model.hf_id)
        encodings[eid] = enc
        prompt_lengths[eid] = int(enc["input_ids"].shape[1])
        used_thinking_all &= used

    yes_ids, no_ids = resolve_yes_no_ids(tokenizer)
    gates: dict[str, dict] = {}

    def forward_readout(eid: int, output_hidden: bool = False):
        out = hf_model(**encodings[eid], use_cache=False, output_hidden_states=output_hidden)
        return out, steering_readout(out.logits[0, -1, :], yes_ids, no_ids)

    state = SteerState()
    captured: dict = {}
    pre_handle = decoder_layers[steer_layer + 1].register_forward_pre_hook(
        capture_input_hook(captured),
        with_kwargs=True,
    )
    e0 = eval_order[0]

    with torch.inference_mode():
        # Gate 1: layer index alignment.
        out0, _ = forward_readout(e0, output_hidden=True)
        base_in = captured["x"].clone()
        gates["index"] = {"ok": bool(torch.equal(out0.hidden_states[steer_layer + 1], base_in))}
        del out0
        if not gates["index"]["ok"]:
            pre_handle.remove()
            raise RuntimeError("Index gate failed: hidden_states[L+1] != input of layers[L+1]")

        # Gate 2 & 3: yes/no probability mass and idle-hook identity.
        check_eids = [subsets[s][0] for s in SUBSETS if subsets[s]]
        hook_handle = decoder_layers[steer_layer].register_forward_hook(make_steer_hook(state))
        idle_p = {eid: forward_readout(eid)[1]["p_yes"] for eid in check_eids}
        hook_handle.remove()

        nohook = {eid: forward_readout(eid)[1] for eid in check_eids}
        mean_mass = float(np.mean([val["mass"] for val in nohook.values()]))
        gates["answers_yes_no"] = {
            "mean_yes_no_mass_alpha0": mean_mass,
            "min": float(degrade_thresh),
            "ok": mean_mass >= degrade_thresh,
            "n": len(check_eids),
        }
        if not gates["answers_yes_no"]["ok"]:
            pre_handle.remove()
            raise RuntimeError(f"answers_yes_no gate failed: {gates['answers_yes_no']}")

        diffs = {eid: abs(idle_p[eid] - nohook[eid]["p_yes"]) for eid in check_eids}
        worst_eid = max(diffs, key=diffs.get)
        gates["selfcheck"] = {
            "tol": SELFCHECK_TOL,
            "max_abs_diff": float(diffs[worst_eid]),
            "ok": diffs[worst_eid] < SELFCHECK_TOL,
            "n_checked": len(check_eids),
        }
        if not gates["selfcheck"]["ok"]:
            pre_handle.remove()
            raise RuntimeError(f"selfcheck gate failed: {gates['selfcheck']}")

        # Gate 4: next-layer input shift at alpha = 4.
        hook_handle = decoder_layers[steer_layer].register_forward_hook(make_steer_hook(state))
        base_vecs = {
            name: directions_meta[name]["scale"] * torch.as_tensor(dirs[name], dtype=torch.float32, device=device)
            for name in DIRECTION_ORDER
        }
        gates["next_layer_input"] = {"alpha": GATE_ALPHA, "eid": int(e0), "per_direction": {}}
        for name in DIRECTION_ORDER:
            state.delta = GATE_ALPHA * base_vecs[name]
            forward_readout(e0)
            state.delta = None
            gates["next_layer_input"]["per_direction"][name] = next_layer_gate(
                base_in, captured["x"], dirs[name], GATE_ALPHA * directions_meta[name]["scale"]
            )
        gates["next_layer_input"]["ok"] = all(
            v["ok"] for v in gates["next_layer_input"]["per_direction"].values()
        )
        pre_handle.remove()
        if not gates["next_layer_input"]["ok"]:
            hook_handle.remove()
            raise RuntimeError(f"next_layer_input gate failed: {gates['next_layer_input']}")

        # Sweep all four directions across all alphas and prompts.
        by_direction: dict[str, dict] = {}
        n_alphas, n_prompts = len(ALPHAS), len(eval_order)
        for name in DIRECTION_ORDER:
            arrays = {
                key: np.zeros((n_alphas, n_prompts), dtype=np.float64)
                for key in ("p_yes", "p_yes_raw", "p_no_raw", "mass", "top1_lp")
            }
            arrays["top1_id"] = np.zeros((n_alphas, n_prompts), dtype=np.int64)
            arrays["yes_lp"] = np.zeros((n_alphas, n_prompts, len(yes_ids)), dtype=np.float64)
            arrays["no_lp"] = np.zeros((n_alphas, n_prompts, len(no_ids)), dtype=np.float64)

            cell_summary = {s: {"p_yes": [], "p_yes_raw": [], "mass": [], "degraded": []} for s in SUBSETS}
            for ai, alpha in enumerate(ALPHAS):
                state.delta = None if alpha == 0.0 else alpha * base_vecs[name]
                for pi, eid in enumerate(eval_order):
                    rd = forward_readout(eid)[1]
                    for key in ("p_yes", "p_yes_raw", "p_no_raw", "mass", "top1_lp", "top1_id"):
                        arrays[key][ai, pi] = rd[key]
                    arrays["yes_lp"][ai, pi] = rd["yes_lp"]
                    arrays["no_lp"][ai, pi] = rd["no_lp"]
                for si, subset in enumerate(SUBSETS):
                    mask = subset_index == si
                    for key in ("p_yes", "p_yes_raw", "mass"):
                        cell_summary[subset][key].append(float(arrays[key][ai, mask].mean()))
                    cell_summary[subset]["degraded"].append(bool(arrays["mass"][ai, mask].mean() < degrade_thresh))
                print(
                    f"[steering] {model.key} dir={name} alpha={alpha:+.1f} "
                    + " ".join(f"{s}={cell_summary[s]['p_yes'][-1]:.4f}" for s in SUBSETS),
                    flush=True,
                )

            state.delta = None
            pf_path = dest / f"pf_{name}.npz" if out_dir is not None else paths.steered_answers(model, name)
            tmp_npz = pf_path.with_name(pf_path.name + ".tmp.npz")
            np.savez(
                tmp_npz,
                eids=np.asarray(eval_order, dtype=np.int64),
                subset_index=subset_index,
                alphas=np.asarray(ALPHAS, dtype=np.float64),
                yes_ids=np.asarray(yes_ids, dtype=np.int64),
                no_ids=np.asarray(no_ids, dtype=np.int64),
                **arrays,
            )
            tmp_npz.replace(pf_path)
            by_direction[name] = {
                "by_subset": cell_summary,
                "n_per_subset": {s: len(subsets[s]) for s in SUBSETS},
            }
        hook_handle.remove()

    alpha0_idx = ALPHAS.index(0.0)
    alpha0_rows = [
        np.load(dest / f"pf_{name}.npz" if out_dir is not None else paths.steered_answers(model, name))["p_yes"][alpha0_idx]
        for name in DIRECTION_ORDER
    ]
    gates["alpha0_determinism"] = {
        "max_abs_diff_across_directions": float(max(np.max(np.abs(row - alpha0_rows[0])) for row in alpha0_rows))
    }

    record = {
        "model": model.hf_id,
        "model_key": model.key,
        "revision": revision,
        "layer": int(steer_layer),
        "scale_def": "proj_std",
        "degrade_thresh": float(degrade_thresh),
        "alpha_grid": list(ALPHAS),
        "directions": directions_meta,
        "by_direction": by_direction,
        "n_per_subset": {s: len(subsets[s]) for s in SUBSETS},
        "subset_eids": subsets,
        "selfcheck": gates["selfcheck"],
        "preamble": PREAMBLE,
        "question": PRIMED_QUESTION,
        "enable_thinking_kwarg_accepted_all": used_thinking_all,
        "yes_ids": yes_ids,
        "no_ids": no_ids,
        "prompt_tokens": {
            "mean": float(np.mean(list(prompt_lengths.values()))),
            "max": int(max(prompt_lengths.values())),
        },
    }

    steer_json = dest / "steer.json" if out_dir is not None else paths.steering_record(model)
    gates_json = dest / "gates.json" if out_dir is not None else paths.steering_checks(model)
    done_json = dest / "DONE.json" if out_dir is not None else paths.steering_done(model)

    write_json_atomic(steer_json, record)
    write_json_atomic(gates_json, gates)
    write_json_atomic(done_json, {"complete": True, "gates_blocking_ok": True, "key": model.slug})

    del hf_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return record


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run single-machine activation steering on SVEN.")
    parser.add_argument("--model", required=True, help="Model key from infra.models.MODELS")
    parser.add_argument("--layer", type=int, default=None, help="Decoder layer to steer (default: linear head layer)")
    parser.add_argument("--revision", default=None)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--n-per-subset", type=int, default=N_PER_SUBSET)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)

    run_steering(
        MODELS[args.model],
        layer=args.layer,
        revision=args.revision,
        epochs=args.epochs,
        n_per_subset=args.n_per_subset,
        device=args.device,
    )


if __name__ == "__main__":
    main()
