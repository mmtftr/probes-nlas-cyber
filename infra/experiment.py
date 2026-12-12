"""Experiments, their stages and their gates: the bookkeeping around the science.

A stage is a method that returns result tables. While it runs, every file a loader reads is recorded;
then its tables are written and, last, a provenance record of what they were computed from. The next run
skips the stage if nothing in that record changed, and stops, naming the change, if something did.
A gate compares a recomputed value with a stored one and records the observation in the running stage.
"""
from __future__ import annotations

import dataclasses
import functools
import inspect
import json
import platform
import sys
import types
from importlib import metadata
from pathlib import Path

from infra import paths
from infra.inputs import checked, in_stage_process, name_of, sha256, sha256_of, stage_running
from infra.results import as_text, write_text


def _infra_source() -> dict[str, str]:
    """Hashes of the infra source a result can depend on. infra/figures draws results and computes none."""
    infra = paths.REPO / "infra"
    return {name_of(file): sha256(file) for file in sorted(infra.rglob("*.py"))
            if not file.is_relative_to(infra / "figures")}


# The infra source as it was when it was imported. A result is recorded with the code that was loaded,
# not with a file edited afterwards (in a long notebook session, say).
_INFRA_SOURCE = _infra_source()


class StaleResult(Exception):
    """A stage has results, but something they were computed from has changed since."""


class GateError(Exception):
    """A blocking gate failed, or a gate observed the same key twice in one stage."""


@dataclasses.dataclass(frozen=True)
class close:
    """Comparator: two numbers, or two equal-length tuples of numbers item by item, differ by less than
    `tol` (strictly, as the old asserts did). A dataclass, so that a record shows it as `close(tol=1e-08)`."""

    tol: float

    def __call__(self, recomputed: float | tuple, stored: float | tuple) -> bool:
        if isinstance(recomputed, tuple):
            return all(abs(new - old) < self.tol for new, old in zip(recomputed, stored, strict=True))
        return abs(recomputed - stored) < self.tol


def equal(recomputed, stored) -> bool:
    """Comparator: the two values are equal."""
    return recomputed == stored


def fingerprint(array) -> str:
    """A numpy array's dtype, shape and the sha256 of its bytes as one text, e.g. "float64 (73652,) 3f2a...":
    two arrays with one fingerprint hold the same bits. For a gate that compares arrays with `equal`."""
    return f"{array.dtype} {array.shape} {sha256_of(array.tobytes())}"


def gate(what: str, comparator, blocking: bool = True):
    """Mark a method that returns (recomputed, stored) as a check: compared, recorded, raised on failure.

    The method's first argument names the observation (its `.key` if it has one, else its text), so a gate
    called in a loop leaves one record per call. Inside a stage the same name must not be observed twice.
    """
    def decorate(method):
        @functools.wraps(method)
        def check(self: Experiment, subject, *args) -> None:
            recomputed, stored = method(self, subject, *args)
            key = str(getattr(subject, "key", subject))
            passed = bool(comparator(recomputed, stored))
            if self.gates is not None:  # a stage is running
                if any(seen["gate"] == method.__name__ and seen["key"] == key for seen in self.gates):
                    raise GateError(f"gate {method.__name__} observed {key!r} twice")
                self.gates.append({"gate": method.__name__, "what": what, "key": key, "recomputed": recomputed,
                                   "stored": stored, "passed": passed,
                                   "comparator": getattr(comparator, "__name__", repr(comparator))})
            if blocking and not passed:
                raise GateError(f"gate {method.__name__} failed for {key!r}: recomputed {recomputed!r}, "
                                f"stored {stored!r} ({what})")
        return check
    return decorate


def stage(writes: str | tuple[str, ...]):
    """Mark a method that returns result tables, one per file in `writes`, as a stage (see the module doc)."""
    files = (writes,) if isinstance(writes, str) else tuple(writes)

    def decorate(method):
        @functools.wraps(method)
        def run(self: Experiment, rerun: bool = False) -> None:
            with stage_running() as inputs:
                record = self.results / "_provenance" / f"{method.__name__}.json"
                # 1. A recorded run is reused if nothing it was computed from has changed, else refused.
                if record.exists() and not rerun:
                    changes = self.changes_since(json.loads(record.read_text()), method.__name__, files)
                    if changes:
                        raise StaleResult(f"{self.name} {method.__name__}: changed since the last run:\n  "
                                          + "\n  ".join(changes) + "\nrun again with --rerun to recompute")
                    print(f"skip: {self.name} {method.__name__} (up to date)")
                    return
                # 2. Run. The old record goes first: from here until step 4 ends there is no record, so
                #    a run that fails or is interrupted is computed again next time. A record means:
                #    complete and checked. Every file a loader reads from here on is in `inputs`.
                record.unlink(missing_ok=True)
                identity = self.identity()
                inputs.clear()
                self.gates = []
                try:
                    tables = method(self)
                    # 3. Turn everything into text first, so that nothing is on disk if a value cannot
                    #    be written.
                    tables = (tables,) if len(files) == 1 else tables
                    texts = {file: as_text(table.to_json()) for file, table in zip(files, tables, strict=True)}
                    about = as_text({"experiment": self.name, "stage": method.__name__, **identity,
                                     "inputs": dict(sorted(inputs.items())), "gates": self.gates,
                                     "outputs": {file: sha256_of(text) for file, text in texts.items()}})
                finally:
                    self.gates = None
                # 4. Write the outputs, then, last, the record. Only the process that started the stage
                #    writes: a forked copy of it that got this far has recorded nothing.
                if not in_stage_process():
                    raise RuntimeError("a forked copy of a running stage cannot write its results")
                for file, text in texts.items():
                    write_text(self.results / file, text)
                write_text(record, about)
                print(f"done: {self.name} {method.__name__} -> {', '.join(files)}")

        run.writes = files
        return run
    return decorate


class Experiment:
    """Base class of an experiment: its stages are the methods marked @stage, its parameters the public
    class attributes that are not methods."""

    def __init_subclass__(cls):
        # The experiment's file and its hash as loaded (see _INFRA_SOURCE). load_experiment has
        # the exact bytes it compiled and puts their hash in the module first.
        cls._file = Path(inspect.getfile(cls)).resolve()
        cls._file_sha256 = vars(sys.modules[cls.__module__]).get("__sha256__") or sha256(cls._file)

    def __init__(self, results: Path | None = None):
        self.name = self._file.parent.name
        self.results = results or paths.experiment(self.name) / "results"
        self.gates: list[dict] | None = None  # the gate observations of the running stage, else None

    @classmethod
    def stages(cls) -> list[str]:
        """The names of the stages, in definition order (a base class's stages first)."""
        names = {name: None for base in reversed(cls.__mro__) for name in vars(base)}
        return [name for name in names if hasattr(getattr(cls, name), "writes")]

    def parameters(self) -> dict:
        """Name -> value of every parameter, as the stage will use it (also if set on the instance).
        A parameter is text, a number, a tuple, a frozenset or a dictionary (text keys) of those, or a frozen
        dataclass such as PairWeights."""
        cls, found = type(self), {}
        for name in dir(cls):
            value = getattr(self, name)
            if name.startswith("_") or name in vars(Experiment) or inspect.isroutine(value):
                continue
            found[name] = _plain(value, f"{cls.__name__}.{name}")
        return found

    def identity(self) -> dict:
        """What a result depends on besides its inputs: the parameters, the source as loaded (this
        experiment's file and the infra source a result can depend on) and the package versions."""
        versions = {name: metadata.version(name) for name in (
            "numpy", "scipy", "scikit-learn", "tokenizers",
            "tree-sitter", "tree-sitter-c", "tree-sitter-cpp", "tree-sitter-python")}
        return {"parameters": self.parameters(),
                "source": {name_of(self._file): self._file_sha256, **_INFRA_SOURCE},
                "packages": {"python": platform.python_version(), **versions}}

    def changes_since(self, record: dict, stage_name: str, files: tuple[str, ...]) -> list[str]:
        """What differs between a provenance record and the parameters, source, inputs and outputs now."""
        now, changes = self.identity(), []
        if (record.get("experiment"), record.get("stage")) != (self.name, stage_name):
            changes.append("the record belongs to another experiment or stage")
        if set(record["outputs"]) != set(files):
            changes.append(f"the record lists outputs {sorted(record['outputs'])}, the stage writes {sorted(files)}")
        for kind, part in (("parameter", "parameters"), ("source file", "source"), ("package", "packages")):
            for name in sorted(record[part].keys() | now[part].keys()):
                if as_text(record[part].get(name)) != as_text(now[part].get(name)):  # 2 is not 2.0
                    changes.append(f"{kind} {name}")
        on_disk = {name_of(self._file): sha256(self._file), **_infra_source()}
        for name in sorted(on_disk.keys() | now["source"].keys()):
            if on_disk.get(name) != now["source"].get(name):
                changes.append(f"source file {name} changed after it was loaded; start a new process")
        for name, digest in record["inputs"].items():
            try:
                same = checked(name) == digest
            except FileNotFoundError:
                same = False
            if not same:
                changes.append(f"input {name}")
        for file, digest in record["outputs"].items():
            if not (self.results / file).exists() or sha256(self.results / file) != digest:
                changes.append(f"output {file}")
        return changes


def _plain(value, name: str):
    """A parameter as a provenance record stores it: every field of a dataclass, tuples as lists, a frozenset
    as {"frozenset": [sorted members]}."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, tuple):
        return [_plain(item, name) for item in value]
    if isinstance(value, frozenset):
        def contents(member):
            if isinstance(member, dict) and member.keys() == {"frozenset"}:
                member = member["frozenset"]
            return [contents(item) for item in member] if isinstance(member, list) else member

        members = [_plain(item, name) for item in value]
        try:
            # Compare sequence contents first, then the exact JSON for ties such as [1] and [1.0].
            return {"frozenset": sorted(members, key=lambda item: (contents(item), as_text(item)))}
        except (TypeError, ValueError):
            pass  # incomparable members or non-finite numbers: use the parameter error below
    if isinstance(value, dict) and all(isinstance(key, str) for key in value):
        return {key: _plain(item, name) for key, item in value.items()}
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        fields = {f.name: _plain(getattr(value, f.name), name) for f in dataclasses.fields(value)}
        return {type(value).__name__: fields}
    raise TypeError(f"{name} = {value!r} cannot be a parameter (see Experiment.parameters)")


def load_module(file: Path, name: str) -> types.ModuleType:
    """Run a file of an experiment folder as a module. Hash and compile the same bytes, read once."""
    source = file.read_bytes()
    module = types.ModuleType(name)
    module.__file__, module.__sha256__ = str(file), sha256_of(source)
    sys.modules[name] = module  # inspect and dataclasses look modules up by name
    exec(compile(source, str(file), "exec"), vars(module))
    return module


def load_experiment(name: str) -> type[Experiment]:
    """The one Experiment subclass defined in experiments/<name>/experiment.py."""
    file = paths.experiment(name) / "experiment.py"
    module = load_module(file, name)
    found = [value for value in vars(module).values()
             if isinstance(value, type) and issubclass(value, Experiment) and value.__module__ == name]
    if len(found) != 1:
        raise LookupError(f"{file}: {len(found)} Experiment subclasses, expected 1")
    return found[0]
