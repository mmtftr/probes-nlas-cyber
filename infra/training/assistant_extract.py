"""Unified assistant-turn last-token hidden-state extraction and probe fitting (SVEN & PrimeVul).

For each eligible function and prompt ("primed" or "neutral"), extracts the hidden state at
the final prompt token (the assistant turn boundary, across all layers in float32) and saves
it to ``paths.hidden_states(dataset, model, prompt)`` for ``infra.example_probes``.

Also provides ``fit_assistant_probes`` to sweep ``(layer, C)`` on validation AUC, compute
5-fold group-clean out-of-fold 1%-FPR thresholds, and write the uniform probe artifacts to
``paths.assistant_probe_scores`` and ``paths.assistant_probe_record``.
"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

from infra import paths
from infra.data import Manifest
from infra.models import MODELS, Model
from infra.stats import at_quantile, auc
from infra.training.activation_store import load_hf_model, write_json_atomic
from infra.training.verbalize import (
    MAX_CODE_TOKENS,
    NEUTRAL_QUESTION,
    PREAMBLE,
    PRIMED_QUESTION,
    build_prompt_content,
    check_no_think_prefix,
    render_chat_prompt,
    resolve_yes_no_ids,
    verbalized_readout,
)
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

PROMPTS: dict[str, str] = {
    "primed": PRIMED_QUESTION,
    "neutral": NEUTRAL_QUESTION,
}
DEFAULT_CS: tuple[float, ...] = (3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0)


def extract_assistant_hidden(
    dataset: str,
    model: Model,
    prompt: str,
    *,
    revision: str | None = None,
    device: str = "cuda",
    max_code_tokens: int = MAX_CODE_TOKENS,
    manifest_path: Path | None = None,
    out_path: Path | None = None,
) -> Path:
    """Extract all-layer last-prompt-token hidden states (float32) for ``(dataset, model, prompt)``."""
    import torch

    if prompt not in PROMPTS:
        raise ValueError(f"Unknown prompt {prompt!r}; expected one of {sorted(PROMPTS)}")
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    dtype_name = "bfloat16" if device.startswith("cuda") else "float32"

    manifest = Path(manifest_path) if manifest_path is not None else paths.manifest(dataset)
    all_rows = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
    rows = sorted((row for row in all_rows if row["eligible"]), key=lambda r: int(r["eid"]))

    tokenizer, hf_model = load_hf_model(
        model.hf_id,
        revision=revision,
        device=device,
        dtype_name=dtype_name,
    )
    yes_ids, no_ids = resolve_yes_no_ids(tokenizer)
    question = PROMPTS[prompt]

    hidden_rows: list[np.ndarray] = []
    eids: list[int] = []
    labels: list[int] = []
    p_yes_col: list[float] = []
    yes_lp_col: list[float] = []
    no_lp_col: list[float] = []
    margin_col: list[float] = []

    checked_first = False
    with torch.inference_mode():
        for idx, row in enumerate(rows):
            code_ids = tokenizer.encode(
                row["code"],
                add_special_tokens=False,
                truncation=True,
                max_length=max_code_tokens,
            )
            content = build_prompt_content(tokenizer.decode(code_ids), preamble=PREAMBLE, question=question)
            enc, _ = render_chat_prompt(tokenizer, content, device, model.hf_id)
            out = hf_model(**enc, use_cache=False, output_hidden_states=True)
            logits_last = out.logits[0, -1, :]

            if not checked_first:
                check_no_think_prefix(tokenizer, logits_last, model.hf_id)
                checked_first = True

            # Float32 prevents float16 overflow on late-layer massive activations.
            hs = torch.stack([layer_h[0, -1, :] for layer_h in out.hidden_states], dim=0)
            hidden_rows.append(hs.to(torch.float32).cpu().numpy())

            rec = verbalized_readout(logits_last, yes_ids, no_ids)
            eids.append(int(row["eid"]))
            labels.append(int(row["label"]))
            p_yes_col.append(rec["p_yes"])
            yes_lp_col.append(rec["yes_lp"])
            no_lp_col.append(rec["no_lp"])
            margin_col.append(rec["margin"])

            if (idx + 1) % 100 == 0 or (idx + 1) == len(rows):
                print(f"[assistant-extract] {dataset}/{model.key}/{prompt}: {idx + 1}/{len(rows)}", flush=True)

    H = np.asarray(hidden_rows, dtype=np.float32)
    if not np.isfinite(H).all():
        n_bad = int((~np.isfinite(H)).sum())
        raise RuntimeError(f"Non-finite hidden states ({n_bad} entries) for {dataset}/{model.key}/{prompt}")

    dest = Path(out_path) if out_path is not None else paths.hidden_states(dataset, model, prompt)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".tmp.npz")
    np.savez_compressed(
        tmp,
        H=H,
        eid=np.asarray(eids, dtype=np.int64),
        label=np.asarray(labels, dtype=np.int8),
        p_yes=np.asarray(p_yes_col, dtype=np.float64),
        yes_lp=np.asarray(yes_lp_col, dtype=np.float64),
        no_lp=np.asarray(no_lp_col, dtype=np.float64),
        margin=np.asarray(margin_col, dtype=np.float64),
        yes_ids=np.asarray(yes_ids, dtype=np.int32),
        no_ids=np.asarray(no_ids, dtype=np.int32),
        meta_model=np.array(model.hf_id),
        meta_prompt=np.array(prompt),
        meta_max_length=np.int32(max_code_tokens),
    )
    tmp.replace(dest)

    del hf_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return dest


def fit_assistant_probes(
    dataset: str,
    model: Model,
    *,
    prompts: tuple[str, ...] = ("primed", "neutral"),
    layers: list[int] | None = None,
    C_candidates: tuple[float, ...] = DEFAULT_CS,
    max_iterations: int = 1000,
    folds: int = 5,
    fold_seed: int = 42,
    quantile: float = 0.99,
) -> dict:
    """Fit assistant-turn logistic probes on extracted hidden states and save uniform probe artifacts."""
    from infra.example_probes import HiddenStates

    functions = Manifest.load(dataset).eligible()
    train = functions.train()
    validation = functions.where(split="validation")
    test = functions.test()
    train_eids = np.array([row["eid"] for row in train], dtype=np.int64)
    test_eids = np.array([row["eid"] for row in test], dtype=np.int64)

    records: dict[str, dict] = {}
    for prompt in prompts:
        hidden = HiddenStates.load(dataset, model, prompt)
        candidate_layers = sorted(set(layers)) if layers is not None else list(range(hidden.layers))
        best = None
        trials: list[dict] = []

        for layer in candidate_layers:
            x_train = hidden.at(layer, train)
            scaler = StandardScaler().fit(x_train)
            x_train_s = scaler.transform(x_train)
            x_val_s = scaler.transform(hidden.at(layer, validation))
            for C in C_candidates:
                clf = LogisticRegression(C=C, max_iter=max_iterations).fit(x_train_s, train.labels)
                val_auc = auc(validation.labels, clf.decision_function(x_val_s))
                trials.append({"layer": int(layer), "C": float(C), "val_auc": float(val_auc)})
                if best is None or val_auc > best[0]:
                    best = (val_auc, layer, C, scaler, clf)

        val_auc, best_layer, best_C, scaler, clf = best
        states_train = hidden.at(best_layer, train)
        oof_scores_parts: list[np.ndarray] = []
        oof_eids_parts: list[np.ndarray] = []
        for held_mask in train.held_out_folds(folds, fold_seed):
            fold_scaler = StandardScaler().fit(states_train[~held_mask])
            fold_clf = LogisticRegression(C=best_C, max_iter=max_iterations)
            fold_clf.fit(fold_scaler.transform(states_train[~held_mask]), train.labels[~held_mask])
            neg_mask = held_mask & (train.labels == 0)
            oof_scores_parts.append(fold_clf.decision_function(fold_scaler.transform(states_train[neg_mask])))
            oof_eids_parts.append(train_eids[neg_mask])

        oof_scores = np.concatenate(oof_scores_parts).astype(np.float64)
        oof_eids = np.concatenate(oof_eids_parts).astype(np.int64)
        threshold = at_quantile(oof_scores, quantile)

        test_scores = clf.decision_function(scaler.transform(hidden.at(best_layer, test))).astype(np.float64)
        test_auc = auc(test.labels, test_scores)
        flagged = test_scores > threshold

        probe_path = paths.assistant_probe_scores(dataset, model, prompt)
        probe_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = probe_path.with_name(probe_path.name + ".tmp.npz")
        np.savez_compressed(
            tmp,
            eid=test_eids,
            score=test_scores,
            label=test.labels.astype(np.int8),
            threshold=np.float64(threshold),
            oof_negatives=oof_scores,
            oof_eids=oof_eids,
            w=clf.coef_,
            b=clf.intercept_,
            mean=scaler.mean_,
            scale=scaler.scale_,
            layer=np.int64(best_layer),
            C=np.float64(best_C),
        )
        tmp.replace(probe_path)

        records[prompt] = {
            "config": {"layer": int(best_layer), "C": float(best_C), "val_auc": float(val_auc)},
            "auc": float(test_auc),
            "threshold": threshold,
            "tpr": float(flagged[test.labels == 1].mean()),
            "fpr": float(flagged[test.labels == 0].mean()),
            "trials": trials,
            "oof_negatives": [{"eid": int(e), "score": float(s)} for e, s in zip(oof_eids, oof_scores)],
        }

    write_json_atomic(paths.assistant_probe_record(dataset, model), records)
    return records


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Extract assistant-turn hidden states and/or fit linear probes.")
    parser.add_argument("action", choices=("extract", "fit", "both"))
    parser.add_argument("--dataset", required=True, choices=("sven", "primevul"))
    parser.add_argument("--model", required=True, help="Model key from infra.models.MODELS")
    parser.add_argument("--prompts", default="primed,neutral", help="Comma-separated prompts: primed,neutral")
    parser.add_argument("--revision", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--layers", default=None, help="Optional comma-separated layers for fitting")
    args = parser.parse_args(argv)

    model = MODELS[args.model]
    prompt_list = tuple(p.strip() for p in args.prompts.split(",") if p.strip())
    if args.action in ("extract", "both"):
        for prompt in prompt_list:
            extract_assistant_hidden(
                args.dataset,
                model,
                prompt,
                revision=args.revision,
                device=args.device,
            )
    if args.action in ("fit", "both"):
        layers = [int(x) for x in args.layers.split(",")] if args.layers else None
        fit_assistant_probes(args.dataset, model, prompts=prompt_list, layers=layers)


if __name__ == "__main__":
    main()
