# Data

This repository does not redistribute upstream dataset source code or raw vulnerability pairs.

## Included

- [`sven_split_meta.hashed.json`](sven_split_meta.hashed.json) — The SVEN train/held-out split specification used across all experiments (`seed: 42`, `frac_heldout: 0.2`, `n_groups: 704`). Each held-out group identifier is replaced with its SHA-256 hex digest so [`0a-dataset`](../experiments/0a-dataset/experiment.py) reproduces the exact held-out split locally without redistributing upstream code or repository/file identifiers.

## Upstream datasets

- **SVEN** — `bstee615/sven` (MIT License).
- **PrimeVul** — `colin/PrimeVul` (MIT License).

## Building local manifests and token tables

Running `python -B -m infra run 0a-dataset` (with the `train` dependency group installed) downloads both upstream datasets into `store/raw/`, verifies splits and overlap resolution, writes checked manifests to `store/manifests/`, and builds tree-sitter live-code token tables in `store/tokens/`. See [`docs/RUNNING.md`](../docs/RUNNING.md) for CLI commands and [`docs/METHODS.md`](../docs/METHODS.md) for filtering and labeling rules.
