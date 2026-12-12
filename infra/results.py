"""Result tables (rows found by their fields, never by position) and atomic JSON writing."""
from __future__ import annotations

import json
import os
from pathlib import Path

from infra.inputs import input_file


class Table:
    """Result rows of one kind, each identified by its `key` fields; `about` describes the whole table."""

    def __init__(self, key: tuple[str, ...], **about):
        self.key = tuple(key)
        self.about = about
        self.rows: list[dict] = []

    def add(self, **row) -> None:
        """Add a row; values that have `.to_json()` (estimates) are stored as their JSON form."""
        missing = [name for name in self.key if name not in row]
        if missing:
            raise ValueError(f"row {row} lacks the key fields {missing}")
        if self.where(**{name: row[name] for name in self.key}):
            raise ValueError(f"a row with key {[row[name] for name in self.key]} already exists")
        self.rows.append({name: _json(value) for name, value in row.items()})

    def where(self, **match) -> list[dict]:
        """The rows whose fields equal `match`."""
        return [row for row in self.rows if all(row.get(name) == value for name, value in match.items())]

    def one(self, **match) -> dict:
        """The single row whose fields equal `match`."""
        rows = self.where(**match)
        if len(rows) != 1:
            raise LookupError(f"{len(rows)} rows match {match}, expected 1")
        return rows[0]

    def to_json(self) -> dict:
        """The table as written: its key fields, its description, then its rows."""
        return {"key": list(self.key), **{name: _json(value) for name, value in self.about.items()},
                "rows": self.rows}

    @classmethod
    def load(cls, path: Path) -> Table:
        """A saved table."""
        saved = json.loads(input_file(path).read_text())
        table = cls(saved.pop("key"), **{name: value for name, value in saved.items() if name != "rows"})
        table.rows = saved["rows"]
        return table


def _json(value):
    """A value as JSON stores it: objects that have `.to_json()` (estimates, strategies) say how."""
    if isinstance(value, dict):
        return {name: _json(item) for name, item in value.items()}
    return value.to_json() if hasattr(value, "to_json") else value


def as_text(obj) -> str:
    """`obj` as the JSON text of a result file (NaN refused)."""
    return json.dumps(obj, indent=2, allow_nan=False)


def write_text(path: Path, text: str) -> None:
    """Write a file whole or not at all: to a temporary file in the same folder, then moved into place."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text)
    os.replace(temporary, path)
