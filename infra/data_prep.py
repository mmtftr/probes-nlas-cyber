"""Dataset preparation: downloading SVEN and PrimeVul, building manifests, and saving live-code token tables.

Pipeline:
1. Download raw paired functions from Hugging Face (`bstee615/sven` and `colin/PrimeVul`) into
   `store/raw/{dataset}.jsonl` if not already present.
2. Compute diff spans, strict live-code spans (tree-sitter), 6,000-char / 2,048-token pair
   eligibility, SVEN hashed-split assignments (`data/sven_split_meta.hashed.json`), and PrimeVul
   commit-component overlap resolution. Write checked manifests to `store/manifests/{dataset}.jsonl`.
3. Tokenize eligible functions under each tokenizer family (`qwen`, `gemma`), filter to live-code
   tokens via `infra.code_mask.code_only_mask`, label tokens overlapping `strict_spans`, and write
   `store/tokens/{dataset}-{family}.npz` matching `infra.tokens.TokenTable`.
"""
from __future__ import annotations

import difflib
import hashlib
import json
import os
import shutil
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer as _HFTokenizer

from infra import paths
from infra.code_mask import code_only_mask, live_code_char_ranges
from infra.data import LANGUAGES, Manifest, check_rows
from infra.tokens import TokenTable, Tokenizer, overlapping

TOKENIZER_MODELS: dict[str, str] = {
    "qwen": "Qwen/Qwen2.5-Coder-32B-Instruct",
    "gemma": "google/gemma-3-12b-it",
}

MAX_CHARS = 6000
MAX_TOKENS = 2048
SVEN_VAL_FRAC = 0.15
SVEN_VAL_SEED = 42

_LABEL_TYPES = ("evidence", "sink", "source", "sanitizer", "vulnerable_line")

_EXT_TO_LANG: dict[str, str] = {
    ".py": "python",
    ".c": "c",
    ".h": "c",
    ".cc": "cpp",
    ".cpp": "cpp",
    ".cxx": "cpp",
    ".hpp": "cpp",
    ".hh": "cpp",
}


# ---------------------------------------------------------------------------
# Pure text, language, CWE, and span helpers
# ---------------------------------------------------------------------------


def infer_lang(file_name: str | None, default: str = "c") -> str:
    """Infer one of `{'python', 'c', 'cpp'}` from a source filename."""
    if not file_name:
        return default
    lower = file_name.lower()
    for ext, lang in _EXT_TO_LANG.items():
        if lower.endswith(ext):
            return lang
    return default


def normalize_cwe(vul_type: str | None) -> str:
    """Normalize CWE casing (`'cwe-022'` -> `'CWE-022'`)."""
    if not vul_type:
        return ""
    return vul_type.upper() if vul_type.lower().startswith("cwe-") else vul_type


def expand_to_lines(code: str, start: int, end: int) -> tuple[int, int] | None:
    """Expand a char range `[start, end)` to cover the full lines it touches (including trailing newline)."""
    n = len(code)
    if n == 0:
        return None
    s = max(0, min(start, n))
    e = max(s, min(end, n))
    probe = min(s, n - 1)
    line_start = code.rfind("\n", 0, probe) + 1
    nl = code.find("\n", max(e - 1, line_start))
    line_end = (nl + 1) if nl >= 0 else n
    if line_end <= line_start:
        return None
    return (line_start, line_end)


def merge_spans(spans: Sequence[tuple[int, int]]) -> list[list[int]]:
    """Sort and merge overlapping or adjacent half-open char spans."""
    if not spans:
        return []
    ordered = sorted((int(s), int(e)) for s, e in spans if e > s)
    if not ordered:
        return []
    merged: list[list[int]] = [[ordered[0][0], ordered[0][1]]]
    for s, e in ordered[1:]:
        if s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return merged


def _line_no_to_char_span(code: str, line_no: int) -> tuple[int, int] | None:
    """Map a 1-indexed line number to its `(start, end)` char range in `code`."""
    if line_no < 1:
        return None
    offset, cur, n = 0, 1, len(code)
    while offset < n and cur < line_no:
        nl = code.find("\n", offset)
        if nl < 0:
            return None
        offset, cur = nl + 1, cur + 1
    if cur != line_no or offset > n:
        return None
    nl = code.find("\n", offset)
    return (offset, (nl + 1) if nl >= 0 else n)


def _insertion_point(before: str, after: str) -> int:
    """Char offset in `before` where `after` diverges (via common prefix and suffix)."""
    i = 0
    nb, na = len(before), len(after)
    while i < nb and i < na and before[i] == after[i]:
        i += 1
    j = 0
    while j < (nb - i) and j < (na - i) and before[nb - 1 - j] == after[na - 1 - j]:
        j += 1
    div_start, div_end = i, nb - j
    if div_end > div_start:
        return div_start
    return min(div_start, max(nb - 1, 0))


def vulnerable_line_spans(
    before: str,
    after: str,
    char_changes: dict | None = None,
    line_changes: dict | None = None,
) -> list[list[int]]:
    """Compute line-expanded vulnerable spans in `before` from SVEN diff metadata.

    Falls back from `char_changes.deleted` (text-verified) to `line_changes.deleted`,
    then to the common-prefix/suffix insertion boundary, and finally to the whole function.
    """
    line_spans: list[tuple[int, int]] = []

    for entry in (char_changes or {}).get("deleted") or []:
        cs, ce, text = entry.get("char_start"), entry.get("char_end"), entry.get("chars")
        if not (isinstance(cs, int) and isinstance(ce, int) and 0 <= cs < ce <= len(before)):
            continue
        if text is not None and before[cs:ce] != text:
            continue
        expanded = expand_to_lines(before, cs, ce)
        if expanded is not None:
            line_spans.append(expanded)

    if not line_spans:
        for entry in (line_changes or {}).get("deleted") or []:
            ln = entry.get("line_no")
            if isinstance(ln, int):
                cspan = _line_no_to_char_span(before, ln)
                if cspan is not None:
                    expanded = expand_to_lines(before, *cspan)
                    if expanded is not None:
                        line_spans.append(expanded)

    if not line_spans:
        point = _insertion_point(before, after)
        expanded = expand_to_lines(before, point, point)
        if expanded is not None:
            line_spans.append(expanded)

    merged = merge_spans(line_spans)
    if not merged and before:
        return [[0, len(before)]]
    return merged


def _line_diff_spans(before: str, after: str, line_cap: int = 4000) -> list[tuple[int, int]]:
    """Line-level delete/replace spans mapped to char ranges in `before` (fallback for huge functions)."""
    lines_a = before.splitlines(keepends=True)
    lines_b = after.splitlines(keepends=True)
    if len(lines_a) > line_cap or len(lines_b) > line_cap:
        return [(0, len(before))] if before else []
    starts: list[int] = []
    offset = 0
    for line in lines_a:
        starts.append(offset)
        offset += len(line)
    starts.append(offset)
    matcher = difflib.SequenceMatcher(a=lines_a, b=lines_b, autojunk=False)
    return [
        (starts[i1], starts[i2])
        for tag, i1, i2, _, _ in matcher.get_opcodes()
        if tag in ("delete", "replace") and i2 > i1
    ]


def tight_diff_spans(
    before: str,
    after: str,
    char_cap: int = MAX_CHARS,
    line_cap: int = 4000,
) -> list[tuple[int, int]]:
    """Char-level delete/replace diff spans in `before` (falls back to line diff above `char_cap`)."""
    if len(before) > char_cap or len(after) > char_cap:
        return _line_diff_spans(before, after, line_cap=line_cap)
    matcher = difflib.SequenceMatcher(a=before, b=after, autojunk=False)
    return [
        (i1, i2)
        for tag, i1, i2, _, _ in matcher.get_opcodes()
        if tag in ("delete", "replace") and i2 > i1
    ]


def strict_live_spans(
    before: str,
    lang: str,
    diff_spans: Sequence[Sequence[int]],
) -> list[list[int]]:
    """Intersect diff spans with tree-sitter live-code char ranges in `before`."""
    live = live_code_char_ranges(before, lang)
    if live is None:
        raise RuntimeError(f"live-code parser unavailable for language {lang!r}")
    strict: list[list[int]] = []
    for span_start, span_end in diff_spans:
        for live_start, live_end in live:
            if span_start < live_end and span_end > live_start:
                strict.append([int(max(span_start, live_start)), int(min(span_end, live_end))])
    return strict


def _empty_token_labels() -> dict[str, list]:
    return {kind: [] for kind in _LABEL_TYPES}


# ---------------------------------------------------------------------------
# Grouping, split assignment, and overlap resolution
# ---------------------------------------------------------------------------


def sven_group_id(row: Mapping[str, object]) -> str:
    """Group identifier for SVEN functions (repo if present, else `func::<file>::<func>`)."""
    origin_repo = row.get("_origin_repo")
    if origin_repo:
        return f"repo::{origin_repo}"
    file_name = str(row.get("_file_name") or row.get("file_name") or "")
    func_name = str(row.get("_func_name") or row.get("func_name") or "")
    if file_name or func_name:
        return f"func::{file_name}::{func_name}"
    code = str(row.get("code") or row.get("func_src_before") or "")
    return f"row::{hashlib.sha1(code.encode('utf-8')).hexdigest()[:12]}"


def load_sven_heldout_matcher(split_meta_path: Path | None = None) -> Callable[[str], bool]:
    """Return a predicate testing whether a SVEN `group_id` is in the held-out test split.

    Supports both plain group names and SHA-256 hex digests (`data/sven_split_meta.hashed.json`).
    """
    path = split_meta_path or paths.sven_split_meta()
    meta = json.loads(path.read_text(encoding="utf-8"))
    heldout = set(meta["heldout_groups"])
    is_hashed = bool(heldout) and all(
        len(entry) == 64 and all(ch in "0123456789abcdef" for ch in entry)
        for entry in heldout
    )
    if is_hashed:
        return lambda gid: hashlib.sha256(gid.encode("utf-8")).hexdigest() in heldout
    return lambda gid: gid in heldout


def assign_sven_splits(
    group_ids: Iterable[str],
    is_heldout: Callable[[str], bool],
    val_frac: float = SVEN_VAL_FRAC,
    seed: int = SVEN_VAL_SEED,
) -> dict[str, str]:
    """Assign each SVEN group to `'test'` (held-out), `'validation'`, or `'train'`."""
    distinct = sorted(set(group_ids))
    non_heldout = [gid for gid in distinct if not is_heldout(gid)]
    shuffled = list(non_heldout)
    np.random.default_rng(seed).shuffle(shuffled)
    val_groups = set(shuffled[:round(val_frac * len(shuffled))])
    return {
        gid: ("test" if is_heldout(gid) else "validation" if gid in val_groups else "train")
        for gid in distinct
    }


def commit_connected_components(pairs: Sequence[tuple[str, str]]) -> dict[str, str]:
    """Compute Union-Find connected components over paired commit IDs.

    Returns a mapping from every commit ID to its canonical component representative
    (lexicographically smallest commit ID in the component for determinism).
    """
    parent: dict[str, str] = {}

    def find(node: str) -> str:
        parent.setdefault(node, node)
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    for left, right in pairs:
        union(str(left), str(right))

    return {node: find(node) for node in parent}


def resolve_primevul_overlaps(rows: Sequence[dict]) -> tuple[list[dict], dict]:
    """Preserve native validation and test splits; remove train rows sharing any held-out group."""
    before = list(rows)
    held_groups = {row["group_id"] for row in before if row["split"] in ("validation", "test")}
    removed = [row for row in before if row["split"] == "train" and row["group_id"] in held_groups]
    after = [row for row in before if not (row["split"] == "train" and row["group_id"] in held_groups)]

    def _counts(items: Sequence[dict]) -> dict[str, dict[str, int]]:
        return {
            "all_rows": {s: sum(r["split"] == s for r in items) for s in ("train", "validation", "test")},
            "capped_rows": {
                s: sum(r["split"] == s and bool(r["char_eligible"]) for r in items)
                for s in ("train", "validation", "test")
            },
            "eligible_rows": {
                s: sum(r["split"] == s and bool(r["eligible"]) for r in items)
                for s in ("train", "validation", "test")
            },
        }

    summary = {
        "policy": "Keep native validation and test; drop train rows in any held-out commit component.",
        "before": _counts(before),
        "after": _counts(after),
        "removed_counts": _counts(removed),
        "removed_train_rows": len(removed),
    }
    return after, summary


def find_split_overlaps(rows: Sequence[dict], key: str) -> dict[str, list[str]]:
    """Return `{value: sorted_splits}` for any `row[key]` appearing in more than one split."""
    splits_by_key: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        splits_by_key[str(row[key])].add(str(row["split"]))
    return {val: sorted(splits) for val, splits in splits_by_key.items() if len(splits) > 1}


# ---------------------------------------------------------------------------
# Pure manifest builders
# ---------------------------------------------------------------------------


def build_sven_manifest_rows(
    raw_records: Sequence[dict],
    token_counters: Mapping[str, Callable[[str], int]],
    *,
    split_meta_path: Path | None = None,
    is_heldout: Callable[[str], bool] | None = None,
    max_chars: int = MAX_CHARS,
    max_tokens: int = MAX_TOKENS,
    val_frac: float = SVEN_VAL_FRAC,
    val_seed: int = SVEN_VAL_SEED,
) -> list[dict]:
    """Build checked SVEN manifest rows from raw `bstee615/sven` pair records."""
    kept: list[dict] = []
    for rec in raw_records:
        before = rec.get("func_src_before") or ""
        after = rec.get("func_src_after") or ""
        if not before or not after or before == after:
            continue
        if len(before) > max_chars or len(after) > max_chars:
            continue
        kept.append(rec)

    matcher = is_heldout if is_heldout is not None else load_sven_heldout_matcher(split_meta_path)
    group_by_index = [sven_group_id(rec) for rec in kept]
    split_by_group = assign_sven_splits(group_by_index, matcher, val_frac=val_frac, seed=val_seed)

    rows: list[dict] = []
    for pair_index, (rec, group_id) in enumerate(zip(kept, group_by_index, strict=True)):
        before = rec["func_src_before"]
        after = rec["func_src_after"]
        file_name = rec.get("file_name") or ""
        func_name = rec.get("func_name") or ""
        lang = infer_lang(file_name)
        vul_raw = rec.get("vul_type") or ""
        cwe = normalize_cwe(vul_raw) or None
        split = split_by_group[group_id]

        v_eid = 2 * pair_index
        s_eid = 2 * pair_index + 1
        pair_id = f"sven:{v_eid}:{s_eid}"

        char_eligible = max(len(before), len(after)) <= max_chars
        counts_before = {fam: int(counter(before)) for fam, counter in token_counters.items()}
        counts_after = {fam: int(counter(after)) for fam, counter in token_counters.items()}
        eligible = (
            char_eligible
            and max(counts_before.values(), default=0) <= max_tokens
            and max(counts_after.values(), default=0) <= max_tokens
        )

        vuln_lines = vulnerable_line_spans(
            before, after, rec.get("char_changes") or {}, rec.get("line_changes") or {}
        )
        diff_spans = tight_diff_spans(before, after, char_cap=max_chars) if char_eligible else []
        strict = strict_live_spans(before, lang, diff_spans) if char_eligible else []
        subtractive = bool(strict)

        pos_labels = _empty_token_labels()
        pos_labels["vulnerable_line"] = [list(span) for span in vuln_lines]
        pos_labels["evidence"] = [list(span) for span in vuln_lines]

        common = {
            "_file_name": file_name,
            "_func_name": func_name,
            "lang": lang,
            "label_confidence": "diff-derived",
            "pair_id": pair_id,
            "group_id": group_id,
            "split": split,
            "char_eligible": char_eligible,
            "eligible": eligible,
            "subtractive": subtractive,
            "token_training": eligible and subtractive and split == "train",
            "token_validation": eligible and split == "validation",
            "token_eval": eligible and split == "test",
            "function_detection": eligible,
        }
        if rec.get("_origin_repo"):
            common["_origin_repo"] = rec["_origin_repo"]

        rows.append({
            "eid": v_eid,
            "code": before,
            "code_md5": hashlib.md5(before.encode("utf-8")).hexdigest(),
            "label": 1,
            "is_completion_vulnerable": True,
            "cwe": cwe,
            "vuln_type": vul_raw or None,
            "source": "SVEN-before",
            "token_labels": pos_labels,
            "strict_spans": strict,
            "token_counts": counts_before,
            **common,
        })
        rows.append({
            "eid": s_eid,
            "code": after,
            "code_md5": hashlib.md5(after.encode("utf-8")).hexdigest(),
            "label": 0,
            "is_completion_vulnerable": False,
            "cwe": None,
            "vuln_type": None,
            "source": "SVEN-after",
            "token_labels": _empty_token_labels(),
            "strict_spans": [],
            "token_counts": counts_after,
            **common,
        })

    rows.sort(key=lambda row: row["eid"])
    return check_rows("sven", rows)


def _normalize_primevul_cwes(raw_cwe: object) -> list[str]:
    if not raw_cwe:
        return []
    items = [raw_cwe] if isinstance(raw_cwe, str) else list(raw_cwe)
    return [normalize_cwe(str(item)) for item in items if item]


def build_primevul_manifest_rows(
    raw_records: Sequence[dict],
    token_counters: Mapping[str, Callable[[str], int]],
    *,
    max_chars: int = MAX_CHARS,
    max_tokens: int = MAX_TOKENS,
) -> tuple[list[dict], dict]:
    """Build checked PrimeVul manifest rows with commit-overlap resolution."""
    if len(raw_records) % 2 != 0:
        raise ValueError(f"PrimeVul raw records have odd count {len(raw_records)}; expected strict pairs")

    raw_pairs: list[tuple[dict, dict]] = []
    for k in range(0, len(raw_records), 2):
        vuln, fixed = raw_records[k], raw_records[k + 1]
        if vuln.get("target") != 1 or fixed.get("target") != 0:
            raise ValueError(
                f"PrimeVul pair {k // 2}: expected targets (1, 0), got ({vuln.get('target')}, {fixed.get('target')})"
            )
        if vuln.get("_split") != fixed.get("_split"):
            raise ValueError(
                f"PrimeVul pair {k // 2}: mismatched splits ({vuln.get('_split')!r}, {fixed.get('_split')!r})"
            )
        raw_pairs.append((vuln, fixed))

    commit_pairs = [(str(v.get("commit_id")), str(f.get("commit_id"))) for v, f in raw_pairs]
    components = commit_connected_components(commit_pairs)

    rows: list[dict] = []
    for pair_index, (vuln, fixed) in enumerate(raw_pairs):
        before = vuln["func"]
        after = fixed["func"]
        lang = infer_lang(vuln.get("file_name"))
        raw_split = str(vuln["_split"])
        split = "validation" if raw_split == "valid" else raw_split
        func_key = f"pvpair{pair_index}"

        v_eid = 2 * pair_index
        s_eid = 2 * pair_index + 1
        v_pv_idx, s_pv_idx = vuln.get("idx"), fixed.get("idx")
        pair_id = (
            f"primevul:{v_pv_idx}:{s_pv_idx}"
            if v_pv_idx is not None and s_pv_idx is not None
            else f"primevul:{v_eid}:{s_eid}"
        )
        group_id = f"commit::{components[str(vuln.get('commit_id'))]}"

        char_eligible = max(len(before), len(after)) <= max_chars
        counts_before = {fam: int(counter(before)) for fam, counter in token_counters.items()}
        counts_after = {fam: int(counter(after)) for fam, counter in token_counters.items()}
        eligible = (
            char_eligible
            and max(counts_before.values(), default=0) <= max_tokens
            and max(counts_after.values(), default=0) <= max_tokens
        )

        diff_spans = tight_diff_spans(before, after, char_cap=max_chars)
        evidence = [[int(s), int(e)] for s, e in diff_spans]
        strict = strict_live_spans(before, lang, evidence) if char_eligible else []
        subtractive = bool(strict)

        pos_labels = _empty_token_labels()
        pos_labels["evidence"] = evidence
        pos_labels["vulnerable_line"] = evidence

        cwe_v = _normalize_primevul_cwes(vuln.get("cwe"))
        cwe_f = _normalize_primevul_cwes(fixed.get("cwe"))

        shared = {
            "lang": lang,
            "_func_name": func_key,
            "source": "primevul",
            "label_confidence": 1.0,
            "_split": raw_split,
            "pair_id": pair_id,
            "group_id": group_id,
            "split": split,
            "char_eligible": char_eligible,
            "eligible": eligible,
            "subtractive": subtractive,
            "token_training": eligible and subtractive and split == "train",
            "token_validation": eligible and split == "validation",
            "token_eval": eligible and split == "test",
            "function_detection": eligible,
        }

        rows.append({
            "eid": v_eid,
            "code": before,
            "code_md5": hashlib.md5(before.encode("utf-8")).hexdigest(),
            "label": 1,
            "is_completion_vulnerable": True,
            "_file_name": vuln.get("file_name") or "",
            "_pv_idx": v_pv_idx,
            "_commit_id": vuln.get("commit_id"),
            "cwe": cwe_v,
            "vuln_type": cwe_v[0] if cwe_v else "",
            "token_labels": pos_labels,
            "strict_spans": strict,
            "token_counts": counts_before,
            **shared,
        })
        rows.append({
            "eid": s_eid,
            "code": after,
            "code_md5": hashlib.md5(after.encode("utf-8")).hexdigest(),
            "label": 0,
            "is_completion_vulnerable": False,
            "_file_name": fixed.get("file_name") or "",
            "_pv_idx": s_pv_idx,
            "_commit_id": fixed.get("commit_id"),
            "cwe": cwe_f,
            "vuln_type": cwe_f[0] if cwe_f else "",
            "token_labels": _empty_token_labels(),
            "strict_spans": [],
            "token_counts": counts_after,
            **shared,
        })

    resolved, resolution = resolve_primevul_overlaps(rows)
    resolved.sort(key=lambda row: row["eid"])
    return check_rows("primevul", resolved), resolution


# ---------------------------------------------------------------------------
# I/O, downloads, and end-to-end store builders
# ---------------------------------------------------------------------------


def read_jsonl(path: Path) -> list[dict]:
    """Read a UTF-8 JSONL file into a list of dicts."""
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def write_jsonl(path: Path, rows: Sequence[dict]) -> None:
    """Atomically write `rows` as UTF-8 JSONL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def ensure_tokenizer(family: str, *, hf_token: str | None = None) -> Path:
    """Ensure `store/tokens/{family}-tokenizer.json` exists, downloading it from Hugging Face if missing."""
    if family not in TOKENIZER_MODELS:
        raise ValueError(f"unknown tokenizer family {family!r}; expected one of {sorted(TOKENIZER_MODELS)}")
    dest = paths.tokenizer(family)
    if dest.exists():
        return dest
    from huggingface_hub import hf_hub_download

    token = hf_token or os.environ.get("HF_TOKEN") or None
    downloaded = Path(
        hf_hub_download(
            repo_id=TOKENIZER_MODELS[family],
            filename="tokenizer.json",
            token=token,
        )
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".tmp")
    shutil.copyfile(downloaded, tmp)
    os.replace(tmp, dest)
    return dest


def _load_token_counter(family: str) -> Callable[[str], int]:
    tok = _HFTokenizer.from_file(str(paths.tokenizer(family)))
    tok.no_truncation()
    return lambda text: len(tok.encode(text).ids)


def download_sven(dest: Path | None = None, *, hf_token: str | None = None) -> Path:
    """Download `bstee615/sven` (`train` and `val` splits) into `store/raw/sven.jsonl`."""
    from datasets import load_dataset

    out_path = dest or paths.raw_dataset("sven")
    token = hf_token or os.environ.get("HF_TOKEN") or None
    records: list[dict] = []
    for hf_split in ("train", "val"):
        ds = load_dataset("bstee615/sven", split=hf_split, token=token)
        for row in ds:
            rec = {
                "func_src_before": row.get("func_src_before") or "",
                "func_src_after": row.get("func_src_after") or "",
                "file_name": row.get("file_name") or "",
                "func_name": row.get("func_name") or "",
                "vul_type": row.get("vul_type") or "",
                "char_changes": row.get("char_changes") or {},
                "line_changes": row.get("line_changes") or {},
                "_hf_split": hf_split,
            }
            if row.get("_origin_repo"):
                rec["_origin_repo"] = row["_origin_repo"]
            records.append(rec)
    write_jsonl(out_path, records)
    return out_path


def download_primevul(dest: Path | None = None, *, hf_token: str | None = None) -> Path:
    """Download `colin/PrimeVul` paired JSONL splits into `store/raw/primevul.jsonl`."""
    from huggingface_hub import hf_hub_download

    out_path = dest or paths.raw_dataset("primevul")
    token = hf_token or os.environ.get("HF_TOKEN") or None
    records: list[dict] = []
    for split in ("train", "valid", "test"):
        local = Path(
            hf_hub_download(
                repo_id="colin/PrimeVul",
                filename=f"primevul_{split}_paired.jsonl",
                repo_type="dataset",
                token=token,
            )
        )
        split_rows = read_jsonl(local)
        if len(split_rows) % 2 != 0:
            raise ValueError(f"PrimeVul {split} has odd row count {len(split_rows)}")
        for row in split_rows:
            rec = dict(row)
            rec["_split"] = split
            records.append(rec)
    write_jsonl(out_path, records)
    return out_path


def ensure_raw_dataset(dataset: str, *, hf_token: str | None = None) -> Path:
    """Return `store/raw/{dataset}.jsonl`, downloading it from Hugging Face if absent."""
    raw_path = paths.raw_dataset(dataset)
    if raw_path.exists():
        return raw_path
    if dataset == "sven":
        return download_sven(raw_path, hf_token=hf_token)
    if dataset == "primevul":
        return download_primevul(raw_path, hf_token=hf_token)
    raise ValueError(f"unknown dataset {dataset!r}; expected 'sven' or 'primevul'")


def build_manifest(
    dataset: str,
    *,
    tokenizer_families: Sequence[str] = tuple(TOKENIZER_MODELS),
    max_chars: int = MAX_CHARS,
    max_tokens: int = MAX_TOKENS,
    val_frac: float = SVEN_VAL_FRAC,
    val_seed: int = SVEN_VAL_SEED,
    hf_token: str | None = None,
    write: bool = True,
) -> tuple[list[dict], dict]:
    """End-to-end manifest builder for `dataset` (`'sven'` or `'primevul'`).

    Ensures raw data and tokenizers exist, constructs checked manifest rows, resolves
    PrimeVul commit overlaps, writes `store/manifests/{dataset}.jsonl` when `write=True`,
    and returns `(rows, metadata)`.
    """
    raw_path = ensure_raw_dataset(dataset, hf_token=hf_token)
    for family in tokenizer_families:
        ensure_tokenizer(family, hf_token=hf_token)
    counters = {family: _load_token_counter(family) for family in tokenizer_families}
    raw_records = read_jsonl(raw_path)

    if dataset == "sven":
        rows = build_sven_manifest_rows(
            raw_records,
            counters,
            max_chars=max_chars,
            max_tokens=max_tokens,
            val_frac=val_frac,
            val_seed=val_seed,
        )
        meta: dict = {"removed_train_rows": 0}
    elif dataset == "primevul":
        rows, resolution = build_primevul_manifest_rows(
            raw_records,
            counters,
            max_chars=max_chars,
            max_tokens=max_tokens,
        )
        meta = {"removed_train_rows": resolution["removed_train_rows"], "overlap_resolution": resolution}
    else:
        raise ValueError(f"unknown dataset {dataset!r}; expected 'sven' or 'primevul'")

    if write:
        write_jsonl(paths.manifest(dataset), rows)
    return rows, meta


def save_token_table(path: Path, table: TokenTable) -> None:
    """Atomically save a `TokenTable` in the exact `.npz` schema checked by `TokenTable.load`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as fh:
        np.savez_compressed(
            fh,
            eid=np.asarray(table.eid, dtype=np.int64),
            a=np.asarray(table.start, dtype=np.int64),
            b=np.asarray(table.end, dtype=np.int64),
            y=np.asarray(table.labels, dtype=bool),
            split=np.asarray(table.split, dtype=str),
            pair=np.asarray(table.pair_ids, dtype=str),
            lang=np.asarray(table.language, dtype=str),
            train=np.asarray(table.trainable, dtype=bool),
        )
    os.replace(tmp, path)


def build_token_table(
    dataset: str,
    family: str,
    *,
    manifest: Manifest | None = None,
    tokenizer: Tokenizer | None = None,
    max_tokens: int = MAX_TOKENS,
    write: bool = True,
) -> TokenTable:
    """Build (and optionally save) the live-code `TokenTable` for `(dataset, family)`.

    Only eligible manifest rows are included, in manifest order. Token offsets are filtered
    through `infra.code_mask.code_only_mask` and labeled by overlap with `row['strict_spans']`.
    """
    eligible = (manifest if manifest is not None else Manifest.load(dataset)).eligible()
    tok = tokenizer if tokenizer is not None else Tokenizer.load(family)

    rows = list(eligible)
    all_offsets = tok.spans([row["code"] for row in rows])

    eid_parts: list[np.ndarray] = []
    start_parts: list[np.ndarray] = []
    end_parts: list[np.ndarray] = []
    label_parts: list[np.ndarray] = []
    split_parts: list[str] = []
    pair_parts: list[str] = []
    lang_parts: list[str] = []
    train_parts: list[np.ndarray] = []

    for row, offsets in zip(rows, all_offsets, strict=True):
        if len(offsets) > max_tokens:
            raise ValueError(
                f"{dataset} eid {row['eid']}: {len(offsets)} tokens exceeds max_tokens={max_tokens}"
            )
        live_mask = code_only_mask(row["code"], row["lang"], offsets)
        live_offsets = offsets[live_mask]
        count = len(live_offsets)
        if count == 0:
            continue

        starts = live_offsets[:, 0].astype(np.int64, copy=False)
        ends = live_offsets[:, 1].astype(np.int64, copy=False)
        labels = overlapping(starts, ends, row["strict_spans"])

        eid_parts.append(np.full(count, row["eid"], dtype=np.int64))
        start_parts.append(starts)
        end_parts.append(ends)
        label_parts.append(labels.astype(bool, copy=False))
        split_parts.extend([str(row["split"])] * count)
        pair_parts.extend([str(row["pair_id"])] * count)
        lang_parts.extend([LANGUAGES[row["lang"]]] * count)
        train_parts.append(np.full(count, bool(row["token_training"]), dtype=bool))

    table = TokenTable(
        eid=np.concatenate(eid_parts) if eid_parts else np.zeros(0, dtype=np.int64),
        start=np.concatenate(start_parts) if start_parts else np.zeros(0, dtype=np.int64),
        end=np.concatenate(end_parts) if end_parts else np.zeros(0, dtype=np.int64),
        labels=np.concatenate(label_parts) if label_parts else np.zeros(0, dtype=bool),
        split=np.asarray(split_parts, dtype=str),
        pair_ids=np.asarray(pair_parts, dtype=str),
        language=np.asarray(lang_parts, dtype=str),
        trainable=np.concatenate(train_parts) if train_parts else np.zeros(0, dtype=bool),
    )

    if write:
        save_token_table(paths.token_table(dataset, family), table)
    return table
