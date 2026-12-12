"""Resumable, provenance-checked layer-shard activation store and HF token extractor.

Extracts per-token hidden states ``hidden_states[layer + 1]`` (the residual output of
decoder block ``layer``) for every eligible function in a dataset manifest, storing:
  - ``provenance.json``: dataset/model/layer/coverage identity
  - ``metadata/{eid}.npz``: token ids, character offsets, tree-sitter live-code mask,
    and strict vulnerable-span indicator matrix
  - ``layer-{L:02d}/shard-{idx:04d}/{eid}.npy`` + ``DONE.json``: resumable 500-row shards

PyTorch and Hugging Face ``transformers`` are imported lazily inside GPU functions so this
module can be imported in CPU-only environments.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import re
import time
from pathlib import Path
from typing import Iterable

from infra import paths
from infra.models import MODELS, Model
import numpy as np

STORE_VERSION = "layer-store-v4-gemma-bfloat16-bits"
SHARD_SIZE = 500
MAX_TOKENS = 2048


def storage_dtype(hf_id: str) -> str:
    """Return on-disk activation dtype name for ``hf_id``.

    Gemma-3 4B/12B/27B exhibit late-layer activations exceeding float16's 65504 range,
    so we store exact bfloat16 upper 16-bit patterns as ``uint16``. Other models use
    ``float16``.
    """
    if hf_id.startswith("google/gemma-3-") and "-1b-" not in hf_id:
        return "uint16"
    return "float16"


def encode_states(values: np.ndarray, hf_id: str) -> np.ndarray:
    """Convert float32 hidden states to the model's compact on-disk representation."""
    arr = np.asarray(values)
    if not np.isfinite(arr).all():
        raise ValueError("Non-finite model hidden states before storage conversion")
    dtype_name = storage_dtype(hf_id)
    if dtype_name == "uint16":
        bits = arr.astype(np.float32).view(np.uint32)
        if np.any(bits & np.uint32(0xFFFF)):
            raise ValueError("Expected exact bfloat16 values; refusing lossy truncation")
        return (bits >> np.uint32(16)).astype(np.uint16)
    with np.errstate(over="ignore", invalid="ignore"):
        stored = arr.astype(dtype_name)
    if not np.isfinite(stored).all():
        raise ValueError(f"Activation storage conversion overflow for dtype {dtype_name}")
    return stored


def decode_states(stored: np.ndarray) -> np.ndarray:
    """Restore on-disk states (uint16 bfloat16 bits or float16) to floating-point arrays."""
    if stored.dtype == np.uint16:
        return (stored.astype(np.uint32) << np.uint32(16)).view(np.float32)
    return stored


def file_digest(path: Path, algorithm: str = "sha256") -> str:
    """Hex digest of ``path`` using ``algorithm``."""
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, algorithm).hexdigest()


def write_json_atomic(path: Path, value: object) -> None:
    """Write strict JSON (no NaN/Inf) atomically via a sibling temporary file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, indent=2, allow_nan=False)
    tmp = target.with_name(target.name + ".tmp")
    tmp.write_text(text)
    tmp.replace(target)


def spans_to_mask(offsets: np.ndarray, spans: Iterable[tuple[int, int] | list[int]]) -> np.ndarray:
    """Boolean token mask for tokens with non-empty span overlapping any ``[start, end)``."""
    o = np.asarray(offsets)
    mask = np.zeros(len(o), dtype=bool)
    non_empty = o[:, 1] > o[:, 0]
    for start, end in spans:
        mask |= (o[:, 0] < end) & (o[:, 1] > start) & non_empty
    return mask


def live_spans_matrix(row: dict, offsets: np.ndarray, live: np.ndarray) -> np.ndarray:
    """Return ``(n_strict_spans, n_tokens)`` bool matrix of each strict span intersected with ``live``."""
    o = np.asarray(offsets)
    strict_spans = row.get("strict_spans") or []
    if not strict_spans:
        return np.zeros((0, len(o)), dtype=bool)
    rows = [spans_to_mask(o, [span]) & live for span in strict_spans]
    return np.asarray(rows, dtype=bool).reshape(len(strict_spans), len(o))


def _row_code_md5(row: dict) -> str:
    return row.get("code_md5") or hashlib.md5(row["code"].encode("utf-8")).hexdigest()


def build_provenance(
    manifest_path: Path,
    model: Model,
    *,
    layers: list[int],
    num_hidden_layers: int,
    hidden_size: int,
    model_revision: str | None = None,
    tokenizer_revision: str | None = None,
    shard_size: int = SHARD_SIZE,
) -> tuple[dict, list[dict]]:
    """Construct the activation store provenance record and eligible manifest rows."""
    for rev in (model_revision, tokenizer_revision):
        if rev is not None and not re.fullmatch(r"[0-9a-f]{40}", rev):
            raise ValueError(f"Expected a 40-hex-char commit revision or None, got {rev!r}")
    all_rows = [json.loads(line) for line in Path(manifest_path).read_text().splitlines() if line.strip()]
    rows = [row for row in all_rows if row["eligible"]]
    if len({row["eid"] for row in rows}) != len(rows):
        raise ValueError(f"{manifest_path}: duplicate eid in eligible rows")
    sorted_layers = sorted(set(layers))
    if not sorted_layers or sorted_layers[0] < 0 or sorted_layers[-1] >= num_hidden_layers:
        raise ValueError(f"Invalid layers {layers} for model with {num_hidden_layers} layers")

    prov = {
        "schema": 2,
        "manifest_md5": file_digest(manifest_path, "md5"),
        "model": model.hf_id,
        "model_revision": model_revision,
        "tokenizer": model.hf_id,
        "tokenizer_revision": tokenizer_revision,
        "extraction_version": STORE_VERSION,
        "num_hidden_layers": int(num_hidden_layers),
        "hidden_size": int(hidden_size),
        "layers": sorted_layers,
        "coverage": [int(row["eid"]) for row in rows],
        "dtype": storage_dtype(model.hf_id),
        "shard_size": int(shard_size),
    }
    prov["identity"] = hashlib.sha256(json.dumps(prov, sort_keys=True).encode("utf-8")).hexdigest()
    return prov, rows


def initialize_store(root: Path, provenance: dict) -> None:
    """Create ``root/provenance.json`` or verify it matches an existing store.

    When adding new layers to an already-initialized store for the same model/manifest/coverage,
    the ``layers`` list in ``provenance.json`` is updated cleanly only if all non-layer fields match.
    """
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    prov_path = root / "provenance.json"
    if not prov_path.exists():
        if any(root.iterdir()):
            raise RuntimeError(f"Refusing to initialize non-empty unversioned activation root: {root}")
        write_json_atomic(prov_path, provenance)
        return

    existing = json.loads(prov_path.read_text())
    if existing == provenance:
        return
    # Allow widening the layer list inside the same store while keeping identity-critical fields immutable.
    immutable_keys = (
        "schema",
        "manifest_md5",
        "model",
        "model_revision",
        "tokenizer",
        "tokenizer_revision",
        "extraction_version",
        "num_hidden_layers",
        "hidden_size",
        "coverage",
        "dtype",
        "shard_size",
    )
    if all(existing.get(k) == provenance.get(k) for k in immutable_keys):
        merged = dict(existing)
        merged["layers"] = sorted(set(existing["layers"]) | set(provenance["layers"]))
        merged_no_id = {k: v for k, v in merged.items() if k != "identity"}
        merged["identity"] = hashlib.sha256(
            json.dumps(merged_no_id, sort_keys=True).encode("utf-8")
        ).hexdigest()
        write_json_atomic(prov_path, merged)
        provenance.clear()
        provenance.update(merged)
        return
    raise ValueError(f"Activation provenance mismatch in {prov_path}")


def read_provenance(root: Path) -> dict:
    """Read ``root/provenance.json``."""
    return json.loads((Path(root) / "provenance.json").read_text())


def eid_shard_map(provenance: dict) -> dict[int, int]:
    """Map each covered ``eid`` to its integer shard index."""
    size = int(provenance["shard_size"])
    return {int(eid): idx // size for idx, eid in enumerate(provenance["coverage"])}


def entry_paths(
    root: Path,
    layer: int,
    eid: int,
    *,
    shard_map: dict[int, int] | None = None,
    provenance: dict | None = None,
) -> tuple[Path, Path]:
    """Return ``(metadata_npz_path, layer_state_npy_path)`` for one ``(layer, eid)``."""
    root = Path(root)
    if shard_map is not None:
        shard_idx = shard_map[int(eid)]
    else:
        prov = provenance if provenance is not None else read_provenance(root)
        shard_idx = prov["coverage"].index(int(eid)) // int(prov["shard_size"])
    meta = root / "metadata" / f"{eid}.npz"
    state = root / f"layer-{layer:02d}" / f"shard-{shard_idx:04d}" / f"{eid}.npy"
    return meta, state


def save_metadata(
    root: Path,
    row: dict,
    *,
    offsets: np.ndarray,
    ids: np.ndarray,
    live: np.ndarray,
    spans: np.ndarray,
) -> Path:
    """Persist per-function token metadata atomically (or check consistency if already written)."""
    path = Path(root) / "metadata" / f"{row['eid']}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {
        "offsets": np.asarray(offsets, dtype=np.int32),
        "ids": np.asarray(ids),
        "live": np.asarray(live, dtype=bool),
        "spans": np.asarray(spans, dtype=bool),
        "eid": np.int64(row["eid"]),
        "code_md5": np.array(_row_code_md5(row)),
    }
    if path.exists():
        with np.load(path) as existing:
            if set(existing.files) != set(arrays) or not all(
                np.array_equal(existing[k], v) for k, v in arrays.items()
            ):
                raise ValueError(f"Token metadata changed across extraction passes for eid={row['eid']}")
        return path
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez(tmp, **arrays)
    tmp.replace(path)
    return path


def commit_shard(root: Path, provenance: dict, layer: int, shard_index: int, rows: list[dict]) -> Path:
    """Write ``DONE.json`` with per-example SHA-256 digests once all rows of a shard are saved."""
    smap = eid_shard_map(provenance)
    shard_dir = Path(root) / f"layer-{layer:02d}" / f"shard-{shard_index:04d}"
    records = []
    for row in rows:
        meta_path, state_path = entry_paths(root, layer, row["eid"], shard_map=smap)
        records.append({
            "eid": int(row["eid"]),
            "metadata_sha256": file_digest(meta_path),
            "state_sha256": file_digest(state_path),
        })
    done_path = shard_dir / "DONE.json"
    write_json_atomic(
        done_path,
        {
            "layer": int(layer),
            "shard": int(shard_index),
            "manifest_md5": provenance["manifest_md5"],
            "model": provenance["model"],
            "records": records,
        },
    )
    return done_path


def completed_layers(root: Path, provenance: dict | None = None) -> list[int]:
    """Return sorted list of layer indices whose shards are all committed."""
    root = Path(root)
    prov = provenance if provenance is not None else read_provenance(root)
    shard_size = int(prov["shard_size"])
    expected_shards = (len(prov["coverage"]) + shard_size - 1) // shard_size
    found: list[int] = []
    for layer_dir in root.glob("layer-*"):
        layer = int(layer_dir.name.split("-")[1])
        markers = sorted(layer_dir.glob("shard-*/DONE.json"))
        if len(markers) == expected_shards:
            found.append(layer)
    return sorted(found)


def validate_store(
    root: Path,
    provenance: dict,
    rows: list[dict],
    layers: list[int],
    shard_indices: set[int] | None = None,
) -> bool:
    """Verify checksums, shapes, dtypes, live/span invariants, and finiteness for ``layers``."""
    root = Path(root)
    on_disk = read_provenance(root)
    if on_disk["manifest_md5"] != provenance["manifest_md5"] or on_disk["model"] != provenance["model"]:
        raise ValueError(f"Activation provenance mismatch in {root}")
    if shard_indices is None and not set(layers).issubset(set(completed_layers(root, on_disk))):
        missing = sorted(set(layers) - set(completed_layers(root, on_disk)))
        raise ValueError(f"Missing or incomplete layers in {root}: {missing}")

    by_eid = {int(row["eid"]): row for row in rows}
    if list(by_eid.keys()) != [int(e) for e in on_disk["coverage"]]:
        raise ValueError("Manifest eid order/coverage differs from activation store provenance")

    shard_size = int(on_disk["shard_size"])
    smap = eid_shard_map(on_disk)
    expected_dtype = np.dtype(on_disk["dtype"])
    hidden_size = int(on_disk["hidden_size"])

    for layer in layers:
        covered: list[int] = []
        base = root / f"layer-{layer:02d}"
        for shard_idx, start in enumerate(range(0, len(rows), shard_size)):
            if shard_indices is not None and shard_idx not in shard_indices:
                continue
            shard_dir = base / f"shard-{shard_idx:04d}"
            done = json.loads((shard_dir / "DONE.json").read_text())
            wanted = [int(e) for e in on_disk["coverage"][start : start + shard_size]]
            if (done["layer"], done["shard"]) != (layer, shard_idx):
                raise ValueError(f"Shard header mismatch in {shard_dir}")
            if [int(rec["eid"]) for rec in done["records"]] != wanted:
                raise ValueError(f"Shard eid coverage mismatch in {shard_dir}")
            npy_names = {p.name for p in shard_dir.glob("*.npy")}
            if npy_names != {f"{eid}.npy" for eid in wanted}:
                raise ValueError(f"State file inventory mismatch in {shard_dir}")
            for rec in done["records"]:
                eid = int(rec["eid"])
                row = by_eid[eid]
                meta_path, state_path = entry_paths(root, layer, eid, shard_map=smap)
                if file_digest(meta_path) != rec["metadata_sha256"] or file_digest(state_path) != rec["state_sha256"]:
                    raise ValueError(f"Checksum mismatch for layer={layer} eid={eid}")
                with np.load(meta_path) as meta:
                    n_tok = len(meta["ids"])
                    offsets = meta["offsets"]
                    if int(meta["eid"]) != eid or str(meta["code_md5"]) != _row_code_md5(row):
                        raise ValueError(f"Metadata eid/code_md5 mismatch for eid={eid}")
                    if (
                        offsets.shape != (n_tok, 2)
                        or not (0 < n_tok <= MAX_TOKENS)
                        or (offsets[:, 0] < 0).any()
                        or (offsets[:, 1] < offsets[:, 0]).any()
                        or (offsets[:, 1] > len(row["code"])).any()
                    ):
                        raise ValueError(f"Invalid token offsets for eid={eid}")
                    live = meta["live"]
                    spans = meta["spans"]
                    if live.shape != (n_tok,) or spans.shape != (len(row.get("strict_spans") or []), n_tok):
                        raise ValueError(f"Invalid live/spans shapes for eid={eid}")
                    if (spans & ~live).any():
                        raise ValueError(f"Strict span token outside live-code mask for eid={eid}")
                    state = np.load(state_path, mmap_mode="r")
                    if (
                        state.shape != (n_tok, hidden_size)
                        or state.dtype != expected_dtype
                        or not np.isfinite(decode_states(state)).all()
                    ):
                        raise ValueError(f"State shape/dtype/finiteness failure for layer={layer} eid={eid}")
                covered.append(eid)
        if shard_indices is None:
            if covered != [int(e) for e in on_disk["coverage"]]:
                raise ValueError(f"Layer {layer} coverage incomplete")
            expected_n_shards = (len(rows) + shard_size - 1) // shard_size
            if len(list(base.glob("shard-*"))) != expected_n_shards:
                raise ValueError(f"Unexpected shard count in {base}")
    return True


def load_hf_model(
    hf_id: str,
    *,
    revision: str | None = None,
    device: str = "cuda",
    dtype_name: str = "bfloat16",
    use_device_map: bool = False,
):
    """Load a Hugging Face tokenizer and model (CausalLM, falling back to ImageTextToText).

    Checks that no non-tied weights are randomly initialized, moves to ``device``, and sets
    ``eval()`` mode. All PyTorch and ``transformers`` imports are kept local to this function.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

    if device.startswith("cuda") and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False

    dtype = getattr(torch, dtype_name)
    tok_kwargs = {"revision": revision} if revision else {}
    tokenizer = AutoTokenizer.from_pretrained(hf_id, **tok_kwargs)

    model_kwargs: dict = {
        "dtype": dtype,
        "attn_implementation": "eager",
    }
    if revision:
        model_kwargs["revision"] = revision
    if use_device_map:
        model_kwargs["device_map"] = device

    failures: list[str] = []
    model = None
    for cls in (AutoModelForCausalLM, AutoModelForImageTextToText):
        error_msg = None
        try:
            loaded, info = cls.from_pretrained(hf_id, output_loading_info=True, **model_kwargs)
            tied = bool(
                getattr(loaded.config, "tie_word_embeddings", False)
                or getattr(getattr(loaded.config, "text_config", None), "tie_word_embeddings", False)
            )
            missing = [
                k for k in info.get("missing_keys", []) if not (tied and k.endswith("lm_head.weight"))
            ]
            if missing:
                del loaded, info
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                raise KeyError(f"{cls.__name__}: {len(missing)} missing keys, e.g. {sorted(missing)[:3]}")
            model = loaded
        except (ValueError, KeyError, OSError) as exc:
            error_msg = f"{cls.__name__}: {type(exc).__name__}: {str(exc)[:240]}"
        if error_msg is None:
            break
        failures.append(error_msg)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if model is None:
        raise RuntimeError(f"Failed to load {hf_id}: " + " | ".join(failures))

    if not use_device_map:
        model = model.to(device)
    model.eval()
    return tokenizer, model


def model_text_config(model) -> tuple[int, int]:
    """Return ``(num_hidden_layers, hidden_size)`` for text-only or multimodal HF models."""
    cfg = getattr(model.config, "text_config", model.config)
    return int(cfg.num_hidden_layers), int(cfg.hidden_size)


def extract_activations(
    dataset: str,
    model: Model,
    *,
    layers: list[int] | None = None,
    revision: str | None = None,
    device: str = "cuda",
    out_dir: Path | None = None,
    manifest_path: Path | None = None,
    shard_size: int = SHARD_SIZE,
) -> dict:
    """Extract and validate per-token hidden states for ``(dataset, model)``.

    Existing completed shards are validated and skipped, making interrupted runs safely
    resumable.
    """
    import torch
    from infra.code_mask import code_only_mask

    manifest = Path(manifest_path) if manifest_path is not None else paths.manifest(dataset)
    root = Path(out_dir) if out_dir is not None else paths.activations_dir(dataset, model)

    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    dtype_name = "bfloat16" if device.startswith("cuda") else "float32"

    tokenizer, hf_model = load_hf_model(
        model.hf_id,
        revision=revision,
        device=device,
        dtype_name=dtype_name,
    )
    num_hidden_layers, hidden_size = model_text_config(hf_model)
    target_layers = sorted(set(layers)) if layers is not None else list(range(num_hidden_layers))

    prov, rows = build_provenance(
        manifest,
        model,
        layers=target_layers,
        num_hidden_layers=num_hidden_layers,
        hidden_size=hidden_size,
        model_revision=revision,
        tokenizer_revision=revision,
        shard_size=shard_size,
    )
    initialize_store(root, prov)

    done_layers = completed_layers(root, prov)
    for layer in sorted(set(target_layers) & set(done_layers)):
        validate_store(root, prov, rows, [layer])
    pending = [layer for layer in target_layers if layer not in done_layers]
    if not pending:
        return {"provenance": prov, "available_layers": done_layers, "extracted_layers": []}

    smap = eid_shard_map(prov)
    total_tokens = 0
    forward_seconds = 0.0
    wall_start = time.monotonic()

    for shard_idx, start in enumerate(range(0, len(rows), shard_size)):
        batch = rows[start : start + shard_size]
        active: list[int] = []
        for layer in pending:
            marker = root / f"layer-{layer:02d}" / f"shard-{shard_idx:04d}" / "DONE.json"
            if marker.exists():
                validate_store(root, prov, rows, [layer], shard_indices={shard_idx})
            else:
                active.append(layer)
        if not active:
            continue

        for layer in active:
            shard_dir = root / f"layer-{layer:02d}" / f"shard-{shard_idx:04d}"
            shard_dir.mkdir(parents=True, exist_ok=True)
            (shard_dir / "DONE.json").unlink(missing_ok=True)

        for row in batch:
            enc = tokenizer(row["code"], return_offsets_mapping=True, truncation=False)
            offsets = np.asarray(enc["offset_mapping"], dtype=np.int32)
            input_ids = torch.tensor([enc["input_ids"]], device=device)
            if input_ids.shape[1] > MAX_TOKENS:
                raise ValueError(
                    f"Eligible function eid={row['eid']} has {input_ids.shape[1]} tokens (> {MAX_TOKENS})"
                )
            live = code_only_mask(row["code"], row["lang"], offsets).astype(bool)
            spans = live_spans_matrix(row, offsets, live)
            save_metadata(
                root,
                row,
                offsets=offsets,
                ids=np.asarray(enc["input_ids"]),
                live=live,
                spans=spans,
            )

            if device.startswith("cuda"):
                torch.cuda.synchronize()
            t0 = time.monotonic()
            with torch.inference_mode():
                hidden_states = hf_model(
                    input_ids,
                    output_hidden_states=True,
                    use_cache=False,
                ).hidden_states
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            forward_seconds += time.monotonic() - t0
            total_tokens += int(input_ids.numel())

            for layer in active:
                _, dest = entry_paths(root, layer, row["eid"], shard_map=smap)
                encoded = encode_states(hidden_states[layer + 1][0].float().cpu().numpy(), model.hf_id)
                tmp = dest.with_name(dest.name + ".tmp.npy")
                np.save(tmp, encoded)
                tmp.replace(dest)
            del hidden_states

        for layer in active:
            commit_shard(root, prov, layer, shard_idx, batch)
        print(f"[extract] {dataset}/{model.key} shard {shard_idx} committed for layers {active}", flush=True)

    validate_store(root, prov, rows, target_layers)
    summary = {
        "provenance": read_provenance(root),
        "available_layers": completed_layers(root),
        "extracted_layers": pending,
        "tokens": total_tokens,
        "forward_seconds": forward_seconds,
        "wall_seconds": time.monotonic() - wall_start,
    }
    write_json_atomic(root / "extraction.json", summary)

    del hf_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Extract per-token hidden states into a resumable shard store.")
    parser.add_argument("--dataset", required=True, choices=("sven", "primevul"))
    parser.add_argument("--model", required=True, help="Model key from infra.models.MODELS")
    parser.add_argument("--layers", help="Comma-separated layer indices (default: all layers)")
    parser.add_argument("--revision", default=None, help="Optional 40-hex-char Hugging Face commit SHA")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    model = MODELS[args.model]
    layers = [int(x) for x in args.layers.split(",")] if args.layers else None
    extract_activations(
        args.dataset,
        model,
        layers=layers,
        revision=args.revision,
        device=args.device,
        out_dir=args.out,
    )


if __name__ == "__main__":
    main()
