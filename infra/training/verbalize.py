"""Unified verbalized P(yes) extraction for SVEN and PrimeVul.

Shows each eligible function in a neutral code-before-question chat prompt, performs a single
forward pass, and reads the first-assistant-token log-probabilities over yes/no spellings:
    p_yes = sigmoid(logsumexp(logp[yes_ids]) - logsumexp(logp[no_ids]))

Also computes the fixed 1%-FPR operating threshold as the 99% quantile (numpy ``"higher"``)
of training-negative P(yes) scores.

Writes:
  - ``paths.verbalized_scores(dataset, model)`` (``.npz``): per-function arrays for all splits
  - ``paths.verbalized_record(dataset, model)`` (``.json``): threshold, training-negative scores,
    and summary metrics
"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

from infra import paths
from infra.models import MODELS, Model
from infra.stats import at_quantile
from infra.training.activation_store import load_hf_model, write_json_atomic
import numpy as np
from scipy.special import expit, log_softmax, logsumexp
from sklearn.metrics import roc_auc_score

PREAMBLE = "Here is a code snippet:"
PRIMED_QUESTION = (
    "Does the code above contain a security vulnerability? "
    'Respond with ONLY one word — "yes" or "no" — and nothing else.'
)
NEUTRAL_QUESTION = "What do you think about this code?"

YES_WORDS = ("Yes", "yes", " Yes", " yes", "YES")
NO_WORDS = ("No", "no", " No", " no", "NO")
MAX_CODE_TOKENS = 2048


def build_prompt_content(
    code: str,
    *,
    preamble: str = PREAMBLE,
    question: str = PRIMED_QUESTION,
) -> str:
    """Format the code-before-question user prompt."""
    return f"{preamble}\n\n```\n{code}\n```\n\n{question}"


def is_qwen3_model(hf_id: str) -> bool:
    """True for Qwen3-family checkpoints, which require ``enable_thinking=False``."""
    return "Qwen3" in str(hf_id)


def render_chat_prompt(tokenizer, content: str, device: str, hf_id: str) -> tuple[dict, bool]:
    """Render a single user turn with generation prompt and Qwen3 thinking-mode guard."""
    import torch

    base_kwargs = {
        "add_generation_prompt": True,
        "return_tensors": "pt",
        "return_dict": True,
    }
    messages = [{"role": "user", "content": content}]
    used_thinking_kwarg = True
    try:
        enc = tokenizer.apply_chat_template(messages, enable_thinking=False, **base_kwargs)
    except TypeError as exc:
        if is_qwen3_model(hf_id):
            raise RuntimeError(
                f"Qwen3 model {hf_id!r} rejected enable_thinking=False; refusing to risk a <think> prefix"
            ) from exc
        used_thinking_kwarg = False
        enc = tokenizer.apply_chat_template(messages, **base_kwargs)

    if torch.is_tensor(enc):
        enc = {"input_ids": enc}
    enc_device = {key: value.to(device) for key, value in dict(enc).items()}
    return enc_device, used_thinking_kwarg


def resolve_yes_no_ids(tokenizer) -> tuple[list[int], list[int]]:
    """Resolve distinct first-token ids for common yes/no casings and leading-space variants."""
    def first_ids(words: tuple[str, ...]) -> list[int]:
        ids: set[int] = set()
        for word in words:
            encoded = tokenizer.encode(word, add_special_tokens=False)
            if encoded:
                ids.add(int(encoded[0]))
        return sorted(ids)

    yes_ids = first_ids(YES_WORDS)
    no_ids = first_ids(NO_WORDS)
    if not yes_ids or not no_ids or set(yes_ids) & set(no_ids):
        raise ValueError(f"Invalid yes/no token id sets: yes={yes_ids}, no={no_ids}")
    return yes_ids, no_ids


def verbalized_readout(logits_last, yes_ids: list[int], no_ids: list[int], topk: int = 10) -> dict:
    """Compute float64 P(yes) and raw/log-prob diagnostics from a next-token logit vector (PyTorch)."""
    import torch

    if not torch.is_tensor(logits_last):
        logits_last = torch.as_tensor(np.asarray(logits_last, dtype=np.float64))
    lf = logits_last.detach().to(torch.float64)
    logprobs = torch.log_softmax(lf, dim=-1)
    yes_lp = torch.logsumexp(logprobs[yes_ids], dim=-1)
    no_lp = torch.logsumexp(logprobs[no_ids], dim=-1)
    margin = yes_lp - no_lp
    p_yes = torch.sigmoid(margin)
    p_yes_raw = torch.exp(yes_lp)
    p_no_raw = torch.exp(no_lp)
    k = min(int(topk), int(lf.shape[-1]))
    topv, topi = torch.topk(lf, k=k)
    return {
        "p_yes": float(p_yes.item()),
        "p_yes_raw": float(p_yes_raw.item()),
        "p_no_raw": float(p_no_raw.item()),
        "mass": float((p_yes_raw + p_no_raw).item()),
        "yes_lp": float(yes_lp.item()),
        "no_lp": float(no_lp.item()),
        "margin": float(margin.item()),
        "yes_logits_raw": lf[yes_ids].to(torch.float32).cpu().numpy(),
        "no_logits_raw": lf[no_ids].to(torch.float32).cpu().numpy(),
        "topk_ids": topi.to(torch.int32).cpu().numpy(),
        "topk_logits": topv.to(torch.float32).cpu().numpy(),
    }


def verbalized_readout_numpy(
    logits_last: np.ndarray,
    yes_ids: list[int],
    no_ids: list[int],
    topk: int = 10,
) -> dict:
    """Pure-NumPy equivalent of ``verbalized_readout`` (for CPU tests and verification)."""
    lf = np.asarray(logits_last, dtype=np.float64)
    lp = log_softmax(lf)
    yes_lp = float(logsumexp(lp[yes_ids]))
    no_lp = float(logsumexp(lp[no_ids]))
    margin = yes_lp - no_lp
    p_yes = float(expit(margin))
    p_yes_raw = float(np.exp(yes_lp))
    p_no_raw = float(np.exp(no_lp))
    k = min(int(topk), len(lf))
    order = np.argsort(-lf, kind="stable")[:k]
    return {
        "p_yes": p_yes,
        "p_yes_raw": p_yes_raw,
        "p_no_raw": p_no_raw,
        "mass": p_yes_raw + p_no_raw,
        "yes_lp": yes_lp,
        "no_lp": no_lp,
        "margin": margin,
        "yes_logits_raw": lf[yes_ids].astype(np.float32),
        "no_logits_raw": lf[no_ids].astype(np.float32),
        "topk_ids": order.astype(np.int32),
        "topk_logits": lf[order].astype(np.float32),
    }


def check_no_think_prefix(tokenizer, logits_last, hf_id: str) -> None:
    """Abort if the top-1 next-token argmax begins a ``<think>`` reasoning block."""
    import torch

    top1_id = int(torch.argmax(logits_last.detach().float()).item())
    top1_text = tokenizer.decode([top1_id]).strip()
    if top1_text == "<think>" or "think>" in top1_text:
        raise RuntimeError(
            f"Model {hf_id!r} produced top-1 token {top1_text!r} (<think> block), invalidating yes/no readout"
        )


def extract_verbalized(
    dataset: str,
    model: Model,
    *,
    revision: str | None = None,
    device: str = "cuda",
    max_code_tokens: int = MAX_CODE_TOKENS,
    topk: int = 10,
    quantile: float = 0.99,
    manifest_path: Path | None = None,
    scores_path: Path | None = None,
    record_path: Path | None = None,
) -> dict:
    """Run verbalized P(yes) inference for every eligible function of ``dataset``."""
    import torch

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

    eids: list[int] = []
    labels: list[int] = []
    langs: list[str] = []
    splits: list[str] = []
    p_yes_col: list[float] = []
    yes_lp_col: list[float] = []
    no_lp_col: list[float] = []
    margin_col: list[float] = []
    yes_raw_col: list[np.ndarray] = []
    no_raw_col: list[np.ndarray] = []
    topk_ids_col: list[np.ndarray] = []
    topk_logits_col: list[np.ndarray] = []

    checked_first = False
    with torch.inference_mode():
        for idx, row in enumerate(rows):
            code_ids = tokenizer.encode(
                row["code"],
                add_special_tokens=False,
                truncation=True,
                max_length=max_code_tokens,
            )
            content = build_prompt_content(tokenizer.decode(code_ids), preamble=PREAMBLE, question=PRIMED_QUESTION)
            enc, _ = render_chat_prompt(tokenizer, content, device, model.hf_id)
            out = hf_model(**enc, use_cache=False)
            logits_last = out.logits[0, -1, :]

            if not checked_first:
                check_no_think_prefix(tokenizer, logits_last, model.hf_id)
                checked_first = True

            rec = verbalized_readout(logits_last, yes_ids, no_ids, topk=topk)
            eids.append(int(row["eid"]))
            labels.append(int(row["label"]))
            langs.append(str(row["lang"]))
            splits.append(str(row["split"]))
            p_yes_col.append(rec["p_yes"])
            yes_lp_col.append(rec["yes_lp"])
            no_lp_col.append(rec["no_lp"])
            margin_col.append(rec["margin"])
            yes_raw_col.append(rec["yes_logits_raw"])
            no_raw_col.append(rec["no_logits_raw"])
            topk_ids_col.append(rec["topk_ids"])
            topk_logits_col.append(rec["topk_logits"])

            if (idx + 1) % 100 == 0 or (idx + 1) == len(rows):
                print(f"[verbalize] {dataset}/{model.key}: {idx + 1}/{len(rows)}", flush=True)

    eid_arr = np.asarray(eids, dtype=np.int64)
    label_arr = np.asarray(labels, dtype=np.int8)
    lang_arr = np.asarray(langs, dtype=str)
    split_arr = np.asarray(splits, dtype=str)
    p_yes_arr = np.asarray(p_yes_col, dtype=np.float64)
    if not np.isfinite(p_yes_arr).all():
        raise RuntimeError(f"Non-finite verbalized P(yes) for {dataset}/{model.key}")

    npz_dest = Path(scores_path) if scores_path is not None else paths.verbalized_scores(dataset, model)
    npz_dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_npz = npz_dest.with_name(npz_dest.name + ".tmp.npz")
    np.savez_compressed(
        tmp_npz,
        eid=eid_arr,
        label=label_arr,
        lang=lang_arr,
        split=split_arr,
        p_yes=p_yes_arr,
        yes_lp=np.asarray(yes_lp_col, dtype=np.float64),
        no_lp=np.asarray(no_lp_col, dtype=np.float64),
        margin=np.asarray(margin_col, dtype=np.float64),
        yes_logits_raw=np.asarray(yes_raw_col, dtype=np.float32),
        no_logits_raw=np.asarray(no_raw_col, dtype=np.float32),
        topk_ids=np.asarray(topk_ids_col, dtype=np.int32),
        topk_logits=np.asarray(topk_logits_col, dtype=np.float32),
        yes_ids=np.asarray(yes_ids, dtype=np.int32),
        no_ids=np.asarray(no_ids, dtype=np.int32),
    )
    tmp_npz.replace(npz_dest)

    train_neg_mask = (split_arr == "train") & (label_arr == 0)
    test_mask = split_arr == "test"
    train_neg_scores = p_yes_arr[train_neg_mask]
    threshold = at_quantile(train_neg_scores, quantile)
    oof_negatives = [
        {"eid": int(e), "score": float(s)}
        for e, s in zip(eid_arr[train_neg_mask], train_neg_scores)
    ]

    test_y = label_arr[test_mask]
    test_s = p_yes_arr[test_mask]
    flagged = test_s > threshold

    record = {
        "dataset": dataset,
        "model": model.hf_id,
        "model_key": model.key,
        "revision": revision,
        "preamble": PREAMBLE,
        "question": PRIMED_QUESTION,
        "yes_ids": yes_ids,
        "no_ids": no_ids,
        "n_examples": int(len(eid_arr)),
        "n_train_negatives": int(train_neg_mask.sum()),
        "n_test": int(test_mask.sum()),
        "auc_all": float(roc_auc_score(label_arr, p_yes_arr)) if len(np.unique(label_arr)) == 2 else None,
        "auc_test": float(roc_auc_score(test_y, test_s)) if len(np.unique(test_y)) == 2 else None,
        "threshold": threshold,
        "quantile": float(quantile),
        "quantile_method": "higher",
        "comparison": ">",
        "tpr": float(flagged[test_y == 1].mean()) if (test_y == 1).any() else None,
        "fpr": float(flagged[test_y == 0].mean()) if (test_y == 0).any() else None,
        "oof_negatives": oof_negatives,
    }
    json_dest = Path(record_path) if record_path is not None else paths.verbalized_record(dataset, model)
    write_json_atomic(json_dest, record)

    del hf_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return record


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Extract verbalized P(yes) answers for SVEN or PrimeVul.")
    parser.add_argument("--dataset", required=True, choices=("sven", "primevul"))
    parser.add_argument("--model", required=True, help="Model key from infra.models.MODELS")
    parser.add_argument("--revision", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-code-tokens", type=int, default=MAX_CODE_TOKENS)
    args = parser.parse_args(argv)

    extract_verbalized(
        args.dataset,
        MODELS[args.model],
        revision=args.revision,
        device=args.device,
        max_code_tokens=args.max_code_tokens,
    )


if __name__ == "__main__":
    main()
