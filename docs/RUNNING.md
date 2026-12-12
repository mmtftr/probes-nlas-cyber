# Running

How to inspect the committed results, render figures, set up the environment, use the `infra` CLI, and rerun the full pipeline from raw Hugging Face datasets and model weights. Statistical and training definitions are in [METHODS.md](METHODS.md).

## What works out of the box (CPU, no `store/` needed)

All 19 analysis experiments (`2a`–`7a`) commit their JSON result tables (`experiments/<name>/results/*.json`) and provenance records (`experiments/<name>/results/_provenance/<stage>.json`):

- **Inspect results directly:** read the JSON files with any tool, or load and query them in Python with `infra.results.Table.load` after `uv sync`.
- **Inspect experiments and stages:** `.venv/bin/python -B -m infra list` lists all 21 experiments (`0a`–`7a`) and their `@stage` names.
- **Render all 12 figures (24 PNGs):** after `uv sync --inexact --group figures`, `.venv/bin/python -B -m infra figures` draws every light and dark PNG directly from the committed `results/*.json` tables. No `store/` files or custom fonts are required (`infra/figures/style.py` uses Inter if available on the system or under `store/fonts/`, and otherwise falls back cleanly to matplotlib's default sans-serif stack).

Re-running data preparation (`0a-dataset`), GPU extraction/training (`1a-token-probes`, `infra/training/*`), or recomputing analysis stages (`2a`–`7a`) populates the git-ignored `store/` directory on disk.

## Environment

`.python-version` specifies Python `3.11.11`, [`pyproject.toml`](../pyproject.toml) pins core CPU and figure packages, and [`uv.lock`](../uv.lock) pins the resolved CPU/figures environment.

```sh
uv sync                           # core CPU analysis, tree-sitter masking, and text baselines
uv sync --inexact --group figures # add matplotlib and pillow for figure rendering
uv sync --inexact --group train   # add torch, transformers, datasets, and accelerate (GPU + HF download)
```

`infra` imports `torch`, `transformers`, and `datasets` lazily inside functions, so `import infra`, `Table.load`, text baselines, and figure rendering work in CPU-only environments without PyTorch installed.

Run CLI commands with the synced interpreter and `-B` (disables `.pyc` bytecode caching so loaded code always matches the source file hashes recorded in provenance):

```sh
PY=".venv/bin/python -B"
```

`infra/__init__.py` sets `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`, and `VECLIB_MAXIMUM_THREADS` to `"1"` before `numpy` is imported, because fitted estimators and floating-point sums can depend on thread count. If `numpy` is imported before `infra` without those variables set to `"1"`, importing `infra` raises `ImportError`.

## Reading committed results

### Table JSON format

Every result file in `experiments/<name>/results/*.json` is a serialized `infra.results.Table` with three parts:

- `key`: list of field names that uniquely identify each row (for example `["dataset", "model", "head", "slice"]` in `experiments/2a-token-auc/results/token_auc.json`).
- Table-level metadata (`about` fields, such as `bootstrap` describing the resampling strategy, seed, and draw count).
- `rows`: list of dicts, each containing the key fields and the computed estimates (for example `{"value": ..., "ci95": [lo, hi], "valid_draws": 2000}`).

Load and query committed tables with `Table.load`:

```python
from infra import Table, paths

table = Table.load(paths.experiment("2a-token-auc") / "results" / "token_auc.json")
row = table.one(dataset="sven", model="qwen2.5-coder-32b-instruct", head="linear", slice="Python")
print(row["auc"])

# Filter multiple rows by any subset of fields
cpp_rows = table.where(dataset="sven", head="linear", slice="C/C++")
```

`Table.load` passes paths through `infra.inputs.input_file`, which expects an absolute `Path` inside the repository or `store/` (use `paths.experiment(...)` or `Path(...).resolve()`). Read-only loads outside a stage do not create `.run.lock`.

### Provenance records

Each `experiments/<name>/results/_provenance/<stage>.json` file records what the stage computed its tables from:

- `experiment`, `stage`: experiment directory name and `@stage` method name.
- `parameters`: public class attributes on the `Experiment` subclass.
- `source`: SHA-256 of `experiments/<name>/experiment.py` and every non-figure module under `infra/`.
- `packages`: Python version and exact versions of the core scientific and parser packages.
- `inputs`: SHA-256 of every repository or `store/` file read during the stage.
- `gates`: list of `@gate` checks executed during the stage (`gate`, `what`, `key`, `recomputed`, `stored`, `passed`, `comparator`).
- `outputs`: SHA-256 of each result table written by the stage.

## The `infra` CLI

[`infra/__main__.py`](../infra/__main__.py) provides three subcommands:

```sh
$PY -m infra list                            # list all 21 experiments and their stages
$PY -m infra run <experiment>                # run all @stage methods in definition order
$PY -m infra run <experiment> <stage>        # run one named stage (e.g. 2a-token-auc analyze)
$PY -m infra run <experiment> --rerun        # recompute even if provenance exists or changed
$PY -m infra figures                         # draw light and dark PNGs for all 11 plotted experiments
$PY -m infra figures <experiment>            # draw figures for one experiment (e.g. 2a-token-auc)
```

For each `@stage`, the runner checks `results/_provenance/<stage>.json`, executes the stage while hashing every input file read via `infra.inputs.input_file` and recording every `@gate` check, serializes all output tables to JSON before touching disk, writes the tables atomically, and writes the provenance record last.

Outputs and exceptions during `infra run`:

| Output / exception | Meaning |
|---|---|
| `done: <exp> <stage> -> <files>` | Stage ran, all blocking gates passed, tables and provenance record were written. |
| `skip: <exp> <stage> (up to date)` | Provenance record exists and no parameter, source file, package, input, or output changed. |
| `StaleResult` | Provenance record exists, but one or more listed items changed since it was written. Pass `--rerun` to recompute. |
| `GateError` | A blocking `@gate` check failed, or observed the same key twice in one stage; nothing is written. |

One stage runs at a time per checkout via `.run.lock` at the repository root. Starting a second stage concurrently fails immediately with `RuntimeError`.

## Generated artifact layout (`store/`)

All downloaded datasets, manifests, cached activations, trained probes, extracted scores, and steering outputs live under `store/` (git-ignored). Set `PROBES_STORE=/path/to/store` to relocate it; otherwise [`infra/paths.py`](../infra/paths.py) defaults to `<repo>/store`.

| Directory | `infra/paths.py` helpers | Produced by |
|---|---|---|
| `store/raw/{dataset}.jsonl` | `raw_dataset` | `0a-dataset` (`build_manifests`) |
| `store/manifests/{dataset}.jsonl` | `manifest` | `0a-dataset` (`build_manifests`) |
| `store/tokens/{dataset}-{family}.npz`, `{family}-tokenizer.json` | `token_table`, `tokenizer` | `0a-dataset` (`build_manifests`, `build_token_tables`) |
| `store/activations/{dataset}/{model.slug}/` | `activations_dir` | `1a-token-probes` (`extract_activations`) / `infra.training.activation_store` |
| `store/heads/{dataset}/{model.slug}/` (`{linear,mlp}.pt`, `{linear,mlp}-scores.npz`, `selection.json`, `training.json`, `{linear,mlp}-{train,validation,test}.npz`) | `head_dir`, `head_checkpoint`, `head_scores`, `head_record`, `head_selection`, `split_scores` | `1a-token-probes` (`train_heads`, `export_split_scores`) / `infra.training.token_probes` |
| `store/verbalized/{dataset}/{model.slug}.{npz,json}` | `verbalized_scores`, `verbalized_record` | `infra.training.verbalize` |
| `store/assistant/{dataset}/{model.slug}-{prompt}-{hidden,probe}.npz`, `{model.slug}-results.json` | `hidden_states`, `assistant_probe_scores`, `assistant_probe_record` | `infra.training.assistant_extract` and `3c-assistant-turn-probe` (`fit_probes`) |
| `store/scanners/{dataset}-{tokenizer}-token.npz`, `{dataset}-function-char.npz` | `text_scanner_scores`, `char_scanner_scores` | `4c-probe-vs-text-scanners` (`fit_scanners`) and `6g-function-text-baselines` (`fit_char_scanner`) |
| `store/percwe/{dataset}/{model.slug}/` (`CWE-{num}-scores.npz`, `grid.json`) | `per_cwe_dir`, `per_cwe_probe_scores`, `per_cwe_grid` | `infra.training.percwe_transfer` |
| `store/transfer/{model.slug}/` (`L{layer}-{source}-to-{target}.npz`, `L{layer}-grid.json`) | `transfer_dir`, `transfer_cell_scores`, `matched_transfer_grid` | `infra.training.percwe_transfer` |
| `store/steering/{model.slug}/` (`steer.json`, `gates.json`, `DONE.json`, `pf_{direction}.npz`) | `steering_dir`, `steering_record`, `steering_checks`, `steering_done`, `steered_answers` | `infra.training.steering` |
| `store/fonts/Inter*.ttf` *(optional)* | — (`infra/figures/style.py`) | Optional local Inter fonts for figure rendering |

## Registered models

[`infra/models.py`](../infra/models.py) (`MODELS`) defines the nine models and which dataset artifacts each model evaluates (`model.slug` replaces `/` with `_`):

| Model key | Hugging Face ID | Tokenizer family | SVEN artifacts | PrimeVul artifacts |
|---|---|---|---|---|
| `gemma-3-1b-it` | `google/gemma-3-1b-it` | `gemma` | token heads, assistant probes, verbalized | — |
| `gemma-3-4b-it` | `google/gemma-3-4b-it` | `gemma` | token heads, assistant probes, verbalized | — |
| `gemma-3-12b-pt` | `google/gemma-3-12b-pt` | `gemma` | token heads | — |
| `gemma-3-12b-it` | `google/gemma-3-12b-it` | `gemma` | token heads, assistant probes, verbalized | token heads, assistant probes, thresholded verbalized |
| `gemma-3-27b-it` | `google/gemma-3-27b-it` | `gemma` | token heads, assistant probes, verbalized, steering | assistant probes, thresholded verbalized |
| `qwen2.5-coder-7b-instruct` | `Qwen/Qwen2.5-Coder-7B-Instruct` | `qwen` | token heads, assistant probes, verbalized | token heads, assistant probes, thresholded verbalized |
| `qwen2.5-coder-32b-instruct` | `Qwen/Qwen2.5-Coder-32B-Instruct` | `qwen` | token heads, assistant probes, verbalized, steering | assistant probes, thresholded verbalized |
| `qwen3-32b` | `Qwen/Qwen3-32B` | — | steering | — |
| `qwen3.6-27b` | `Qwen/Qwen3.6-27B` | — | steering | — |

Gemma-3 models are gated on Hugging Face; authenticate (for example via `HF_TOKEN` or `huggingface-cli login`) before downloading Gemma tokenizers or weights.

## End-to-end reproduction

### 1. Prepare datasets, manifests, and live-code token tables (`0a-dataset`)

Requires the `train` dependency group (for `datasets` / Hugging Face Hub downloads):

```sh
$PY -m infra run 0a-dataset
```

This runs two stages:
1. `build_manifests` — Downloads `bstee615/sven` and `colin/PrimeVul` into `store/raw/`, caches the `qwen` and `gemma` `tokenizer.json` files into `store/tokens/`, matches the committed SVEN split in [`data/sven_split_meta.hashed.json`](../data/sven_split_meta.hashed.json), resolves PrimeVul commit overlaps, writes `store/manifests/{sven,primevul}.jsonl`, and records `experiments/0a-dataset/results/manifests.json`.
2. `build_token_tables` — Builds tree-sitter live-code token tables `store/tokens/{sven,primevul}-{qwen,gemma}.npz` and records `experiments/0a-dataset/results/token_tables.json`.

### 2. Extract per-token activations and train token probes (`1a-token-probes`, GPU)

Run all token-probe models across SVEN and PrimeVul in one command:

```sh
$PY -m infra run 1a-token-probes
```

Its three stages are `extract_activations`, `train_heads`, and `export_split_scores`. To run one model at a time (for example across separate GPU jobs; extraction is resumable per 500-row shard and layer):

```sh
$PY -m infra.training.activation_store --dataset sven --model qwen2.5-coder-7b-instruct [--layers ...] [--revision SHA] [--device cuda]
$PY -m infra.training.token_probes --dataset sven --model qwen2.5-coder-7b-instruct --export-splits [--layers ...] [--epochs 30] [--device cuda]
```

### 3. Run verbalization, assistant-turn, per-CWE/transfer, and steering (GPU)

Each remaining GPU extraction/training job has a standalone module CLI under `infra/training/`:

- **Verbalized `P(yes)`** (writes `store/verbalized/{dataset}/{model.slug}.{npz,json}` for every model with verbalized or thresholded answers):
  ```sh
  $PY -m infra.training.verbalize --dataset sven --model qwen2.5-coder-32b-instruct [--revision SHA] [--device cuda] [--max-code-tokens 2048]
  $PY -m infra.training.verbalize --dataset primevul --model qwen2.5-coder-32b-instruct
  ```
- **Assistant-turn hidden states and probes** (writes `store/assistant/{dataset}/{model.slug}-{prompt}-{hidden,probe}.npz` and `{model.slug}-results.json`):
  ```sh
  $PY -m infra.training.assistant_extract both --dataset sven --model qwen2.5-coder-32b-instruct [--prompts primed,neutral] [--layers ...] [--device cuda]
  $PY -m infra.training.assistant_extract both --dataset primevul --model qwen2.5-coder-32b-instruct
  ```
  Subcommands are `extract` (GPU hidden states only), `fit` (CPU probe fitting from cached hidden states), or `both`.
- **Per-CWE probe grids and matched-layer transfer** (reads cached token activations from `store/activations/` and writes `store/percwe/` and `store/transfer/`):
  ```sh
  $PY -m infra.training.percwe_transfer primevul-percwe --model qwen2.5-coder-7b-instruct [--layers ...] [--epochs 30] [--device cuda]
  $PY -m infra.training.percwe_transfer sven-percwe --model qwen2.5-coder-7b-instruct
  $PY -m infra.training.percwe_transfer transfer --model qwen2.5-coder-7b-instruct
  ```
  Run `primevul-percwe` and `transfer` for both PrimeVul token-probe models (`gemma-3-12b-it`, `qwen2.5-coder-7b-instruct`).
- **Activation steering** (writes `store/steering/{model.slug}/{steer.json,gates.json,DONE.json,pf_{direction}.npz}`):
  ```sh
  $PY -m infra.training.steering --model qwen2.5-coder-32b-instruct [--layer 34] [--revision SHA] [--epochs 30] [--n-per-subset 40] [--device cuda]
  ```
  Run for the four steering models (`gemma-3-27b-it`, `qwen2.5-coder-32b-instruct`, `qwen3-32b`, `qwen3.6-27b`).

### 4. Run analysis stages (`2a`–`7a`, CPU)

Because `experiments/2a..7a/results/` already contain committed provenance records from the published run, pass `--rerun` when recomputing against a newly generated `store/`.

When running into a fresh `store/`, run the stages that write shared scanner/probe caches into `store/` first:

```sh
$PY -m infra run 4c-probe-vs-text-scanners fit_scanners --rerun    # writes store/scanners/*-token.npz
$PY -m infra run 6g-function-text-baselines fit_char_scanner --rerun # writes store/scanners/*-function-char.npz
$PY -m infra run 3c-assistant-turn-probe fit_probes --rerun        # fits/verifies store/assistant/sven/*-probe.npz
```

Then run any or all remaining experiments in `2a`–`7a` (for example `2a-token-auc`, `2b-cwe-families`, `2c-example-level-naive`, `3a-mlp-vs-linear`, `3b-verbalization`, `3c-assistant-turn-probe`, `3d-tpr-at-1pct-fpr`, `4a-caught-and-missed`, `4b-flip-examples`, `4c-probe-vs-text-scanners`, `5a-language-only-baseline`, `5c-additive-pairs`, `6a-transfer-from-sven`, `6b-primevul-per-cwe-grid`, `6d-primevul-example-level`, `6e-primevul-fixed-threshold`, `6f-primevul-mlp-vs-linear`, `6g-function-text-baselines`, `7a-steering`).

### 5. Draw figures

Eleven experiments define `Figure` subclasses in `experiments/<name>/figure.py` (12 figures total; `6d-primevul-example-level` defines two):

```sh
$PY -m infra figures                 # render all 12 figures (24 PNGs)
$PY -m infra figures 2a-token-auc    # render figures for one experiment
```

Each figure writes both light (`<image>.png`) and dark (`<image>-dark.png`) PNGs into `experiments/<name>/figures/`. `Figure.values()` reads only from `experiments/<name>/results/*.json`, so figure rendering never requires `store/`.
