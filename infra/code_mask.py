"""AST-based live-code mask for token-level vulnerability labeling and evaluation.

Drops tokens that cannot carry a vulnerability: comments, import/include/use
statements, function/class/namespace signatures (keeping their bodies),
decorators, and C/C++ preprocessor directives. Keeps everything else,
including string literals where injection vulnerabilities can appear.

Supported languages: Python (`tree_sitter_python`), C (`tree_sitter_c`), and
C++ (`tree_sitter_cpp`). If `tree_sitter` or a language grammar is missing,
`code_only_mask` falls back to keeping all tokens and emits a single warning
per language.
"""
from __future__ import annotations

import warnings
from collections.abc import Iterable, Sequence
from functools import lru_cache

import numpy as np

# AST node types whose entire byte span is excluded from live code.
_DROP_WHOLE: dict[str, frozenset[str]] = {
    "python": frozenset({
        "comment",
        "import_statement",
        "import_from_statement",
        "future_import_statement",
        "decorator",
    }),
    "c": frozenset({
        "comment",
        "preproc_include",
        "preproc_def",
        "preproc_function_def",
        "preproc_call",
        "preproc_if",
        "preproc_ifdef",
        "preproc_else",
        "preproc_elif",
    }),
    "cpp": frozenset({
        "comment",
        "preproc_include",
        "preproc_def",
        "preproc_function_def",
        "preproc_call",
        "preproc_if",
        "preproc_ifdef",
        "preproc_else",
        "preproc_elif",
        "using_declaration",
        "using_directive",
        "namespace_alias_definition",
    }),
}

# Definition nodes where only the signature (before `body`) is excluded.
_SIGNATURE_DROP: dict[str, dict[str, str]] = {
    "python": {
        "function_definition": "body",
        "class_definition": "body",
    },
    "c": {
        "function_definition": "body",
    },
    "cpp": {
        "function_definition": "body",
        "namespace_definition": "body",
        "class_specifier": "body",
        "struct_specifier": "body",
    },
}

_LANG_ALIASES: dict[str, str] = {
    "python": "python",
    "py": "python",
    "c": "c",
    "cpp": "cpp",
    "c++": "cpp",
    "cxx": "cpp",
    "cc": "cpp",
}


@lru_cache(maxsize=8)
def _get_parser(lang: str):
    """Lazily load and cache a tree-sitter parser for `lang`, or return None."""
    try:
        from tree_sitter import Language, Parser
    except ImportError:
        warnings.warn(
            "tree-sitter is not installed; code_only_mask will keep all tokens. "
            "Install tree-sitter, tree-sitter-python, tree-sitter-c, and tree-sitter-cpp.",
            stacklevel=2,
        )
        return None

    try:
        if lang == "python":
            import tree_sitter_python as ts_lang
        elif lang == "c":
            import tree_sitter_c as ts_lang
        elif lang == "cpp":
            import tree_sitter_cpp as ts_lang
        else:
            return None
    except ImportError:
        warnings.warn(
            f"tree-sitter grammar for {lang!r} is not installed; "
            "code_only_mask will keep all tokens for this language.",
            stacklevel=2,
        )
        return None

    return Parser(Language(ts_lang.language()))


def _build_drop_ranges(root, lang: str) -> list[tuple[int, int]]:
    """Collect half-open `[start_byte, end_byte)` ranges to exclude from live code."""
    drop_whole = _DROP_WHOLE.get(lang, frozenset())
    sig_drop = _SIGNATURE_DROP.get(lang, {})
    ranges: list[tuple[int, int]] = []

    stack = [root]
    while stack:
        node = stack.pop()
        ntype = node.type

        if ntype in drop_whole:
            ranges.append((node.start_byte, node.end_byte))
            continue

        if ntype in sig_drop:
            body = node.child_by_field_name(sig_drop[ntype])
            if body is not None:
                if body.start_byte > node.start_byte:
                    ranges.append((node.start_byte, body.start_byte))
                stack.append(body)
            else:
                ranges.append((node.start_byte, node.end_byte))
            continue

        stack.extend(node.children)

    return ranges


def _byte_to_char_ranges(
    byte_ranges: list[tuple[int, int]],
    code_bytes: bytes,
) -> list[tuple[int, int]]:
    """Convert UTF-8 byte offsets from tree-sitter into Python character offsets."""
    if code_bytes.isascii():
        return list(byte_ranges)

    code_str = code_bytes.decode("utf-8", errors="replace")
    byte_starts = [0] * (len(code_str) + 1)
    pos = 0
    for i, ch in enumerate(code_str):
        byte_starts[i] = pos
        pos += len(ch.encode("utf-8"))
    byte_starts[len(code_str)] = pos

    def to_char(byte_offset: int) -> int:
        lo, hi = 0, len(byte_starts) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if byte_starts[mid] < byte_offset:
                lo = mid + 1
            else:
                hi = mid
        return lo

    return [(to_char(start), to_char(end)) for start, end in byte_ranges]


def live_code_char_ranges(code: str, lang: str) -> list[tuple[int, int]] | None:
    """Return sorted, merged `(start_char, end_char)` spans of live code in `code`.

    Returns None when the language is unknown, tree-sitter is unavailable, or
    parsing fails; callers should treat None as keeping all tokens.
    """
    lang_norm = _LANG_ALIASES.get((lang or "").lower())
    if lang_norm is None:
        return None

    parser = _get_parser(lang_norm)
    if parser is None:
        return None

    code_bytes = code.encode("utf-8")
    try:
        tree = parser.parse(code_bytes)
    except Exception:
        return None

    drop_byte_ranges = _build_drop_ranges(tree.root_node, lang_norm)
    drop_char_ranges = _byte_to_char_ranges(drop_byte_ranges, code_bytes)

    n = len(code)
    if not drop_char_ranges:
        return [(0, n)]

    drop_char_ranges.sort()
    merged: list[tuple[int, int]] = []
    cur_start, cur_end = drop_char_ranges[0]
    for start, end in drop_char_ranges[1:]:
        if start <= cur_end:
            cur_end = max(cur_end, end)
        else:
            merged.append((cur_start, cur_end))
            cur_start, cur_end = start, end
    merged.append((cur_start, cur_end))

    live: list[tuple[int, int]] = []
    prev_end = 0
    for start, end in merged:
        if start > prev_end:
            live.append((prev_end, start))
        prev_end = end
    if prev_end < n:
        live.append((prev_end, n))
    return live


def _token_in_live(
    tok_start: int,
    tok_end: int,
    live_ranges: Sequence[tuple[int, int]],
) -> bool:
    """Return True if `[tok_start, tok_end)` overlaps any sorted live-code range."""
    for start, end in live_ranges:
        if tok_end <= start:
            return False
        if tok_start >= end:
            continue
        return True
    return False


def code_only_mask(
    code: str,
    lang: str,
    token_offsets: Iterable[tuple[int, int]],
) -> np.ndarray:
    """Return a `(n_tokens,)` boolean mask marking live-code tokens.

    Drops zero-length special tokens, tokens outside live AST regions, and
    tokens whose slice in `code` is pure whitespace. Falls back to all-True if
    tree-sitter is unavailable, the language is unsupported, or parsing fails.
    """
    offsets = list(token_offsets)
    n = len(offsets)
    if n == 0:
        return np.zeros(0, dtype=bool)

    live = live_code_char_ranges(code, lang)
    if live is None:
        return np.ones(n, dtype=bool)

    mask = np.zeros(n, dtype=bool)
    for i, (tok_start, tok_end) in enumerate(offsets):
        start, end = int(tok_start), int(tok_end)
        if end <= start:
            continue
        if not _token_in_live(start, end, live):
            continue
        if code[start:end].strip() == "":
            continue
        mask[i] = True
    return mask
