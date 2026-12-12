"""Input files: every file a loader reads is hashed and recorded for the running stage."""
from __future__ import annotations

import fcntl
import hashlib
import os
from contextlib import contextmanager
from pathlib import Path

from infra import paths

# The inputs of the running stage, {name: sha256}; None when no stage runs. Set by `stage_running()`,
# so loaders need no extra argument. One variable is enough: only one stage runs at a time.
_inputs: dict[str, str] | None = None
_owner: int | None = None  # the process that runs the stage (a forked child inherits `_inputs`, not the pid)


def sha256(path: Path) -> str:
    """The sha256 of a file's bytes as they are now (never cached)."""
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def sha256_of(content: str | bytes) -> str:
    """The sha256 of a file that holds `content`."""
    return hashlib.sha256(content.encode() if isinstance(content, str) else content).hexdigest()


def name_of(path: Path) -> str:
    """How a provenance record names a file: `store/<path in the store>`, or its path in the repo."""
    if path.is_relative_to(paths.STORE):
        return "store/" + path.relative_to(paths.STORE).as_posix()
    return path.relative_to(paths.REPO).as_posix()


def located(name: str) -> Path:
    """The file a provenance record's name refers to."""
    if name.startswith("store/"):
        return paths.STORE / name.removeprefix("store/")
    return paths.REPO / name


def checked(name: str) -> str:
    """The current sha256 of the input file called `name`."""
    return sha256(located(name))


def input_file(path: Path) -> Path:
    """Record a file as an input of the running stage (hashing its bytes) and return `path`.

    While a stage runs, only its own process reads inputs: a read in any other process (a worker the
    stage started, another terminal) could not be recorded, so it is refused.
    """
    name = name_of(path)
    if not in_stage_process():
        if _run_lock_is_held():
            raise RuntimeError(f"{name} is read while a stage runs in another process, where the read cannot "
                               "be recorded; read inputs in the stage's own process, or wait for the stage")
        checked(name)
    elif _inputs.setdefault(name, digest := checked(name)) != digest:
        raise RuntimeError(f"{name} changed while the stage was running")
    return path


def in_stage_process() -> bool:
    """Whether this process is the one that runs a stage now (a forked copy of it is not)."""
    return _inputs is not None and os.getpid() == _owner


def _run_lock_is_held() -> bool:
    """Whether a stage is running in this checkout (asked from a process that runs none)."""
    lock_path = paths.REPO / ".run.lock"
    if not lock_path.exists():
        return False
    with open(lock_path, "r+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


@contextmanager
def stage_running():
    """Hold the checkout's run lock and collect {name: sha256} of every `input_file` read in the block.

    One stage runs at a time per checkout: a stage started while another runs (inside it, in a process
    it started, or in another terminal) is refused. So no two runs write one result, and no stage reads
    a result while another writes it.
    """
    global _inputs, _owner
    if _inputs is not None:
        raise RuntimeError("a stage cannot run inside another stage")
    with open(paths.REPO / ".run.lock", "a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("a stage is already running in this checkout (in another process, or in the "
                               "one that started this one); one stage runs at a time") from None
        _inputs, _owner = {}, os.getpid()
        try:
            yield _inputs
        finally:
            _inputs, _owner = None, None
