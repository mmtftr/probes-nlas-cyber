# Vulnerability Probes: Code & Results

Companion repository for **[Probes for code vulnerabilities hit a lexical ceiling](https://mmtf.dev/posts/vulnerability-probes-lexical-ceiling/)**.

This repository contains the end-to-end codebase and committed result tables for evaluating linear and MLP token-level probes, assistant-turn probes, direct verbalization (`P(yes)`), and activation steering across Gemma-3 (1B–27B), Qwen2.5-Coder (7B/32B), Qwen3-32B, and Qwen3.6-27B on the SVEN and PrimeVul vulnerability benchmarks. Every probe and model readout is compared head-to-head against language-only and surface-text n-gram baselines under pair-clustered bootstrap confidence intervals and pre-fixed 1%-FPR operating thresholds.

## Quick start (no GPU required)

Every analysis experiment (`2a`–`7a`) ships with its committed JSON result tables and provenance records under `experiments/<name>/results/`. You can inspect every estimate, confidence interval, and p-value directly without model weights, external datasets, or a GPU.

Set up the Python `3.11.11` environment with [`uv`](https://docs.astral.sh/uv/):

```bash
uv sync                                        # core CPU analysis and table loading
.venv/bin/python -B -m infra list              # list all 21 experiments and their stages
```

Regenerate all 12 blog-post figures (24 light and dark PNGs) directly from the committed JSON tables:

```bash
uv sync --inexact --group figures
.venv/bin/python -B -m infra figures               # all 12 figures (24 PNGs)
.venv/bin/python -B -m infra figures 2a-token-auc  # one experiment
```

To rerun the full pipeline from scratch (Hugging Face datasets and model weights through probe training, steering, analysis, and figures), see [`docs/RUNNING.md`](docs/RUNNING.md).

## Repository layout

| Path | Contents |
|---|---|
| [`experiments/`](experiments/) | 21 self-contained experiments: dataset preparation (`0a-dataset`), token-probe extraction and training (`1a-token-probes`), and 19 analysis experiments (`2a`–`7a`), each with `experiment.py`, committed JSON tables in `results/` (plus `_provenance/`), and `figure.py` on 11 plotted experiments. |
| [`infra/`](infra/) | Shared library for dataset prep and tree-sitter live-code masking, GPU activation extraction, probe/steering training, manifests, token tables, text baselines, pair-clustered statistics, provenance-tracked experiment execution, and figure rendering. |
| [`docs/`](docs/) | [`docs/RUNNING.md`](docs/RUNNING.md) (environment, CLI, `store/` layout, end-to-end rerun guide) and [`docs/METHODS.md`](docs/METHODS.md) (dataset prep, probe training, statistical definitions, baselines, thresholds, steering). |
| [`data/`](data/) | [`sven_split_meta.hashed.json`](data/sven_split_meta.hashed.json) (the SVEN held-out group split with SHA-256-hashed group IDs) and [`data/README.md`](data/README.md). |

Top-level files: [`pyproject.toml`](pyproject.toml), [`uv.lock`](uv.lock), [`.python-version`](.python-version) (Python `3.11.11`), and [`LICENSE`](LICENSE). Generated artifacts (downloaded datasets, manifests, cached activations, trained probes, and scores) live in the git-ignored `store/` directory.

## Guided tour of `experiments/`

Each experiment directory contains an `experiment.py` defining `@stage` methods and `@gate` integrity checks. Analysis experiments (`2a`–`7a`) also commit their JSON result tables and `_provenance/` records in `results/`, and plotted experiments include a `figure.py` that reads only from those tables.

### Dataset preparation & token probe training (`0a`–`1a`)
- [`0a-dataset`](experiments/0a-dataset/experiment.py) — Downloads SVEN (`bstee615/sven`) and PrimeVul (`colin/PrimeVul`) into `store/raw/`, builds checked manifests in `store/manifests/` (using `data/sven_split_meta.hashed.json` and commit-component overlap resolution), and writes tree-sitter live-code token tables to `store/tokens/`.
- [`1a-token-probes`](experiments/1a-token-probes/experiment.py) — Extracts per-token hidden states across all decoder layers (`store/activations/`), sweeps `(layer, width, C)` for linear and MLP token probes with span-max annealed loss and 5-fold group OOF 1%-FPR thresholding (`store/heads/`), and exports per-split token scores.

### Initial results (`2a`–`2c`)
- [`2a-token-auc`](experiments/2a-token-auc/experiment.py) ([`figure.py`](experiments/2a-token-auc/figure.py), [`results/`](experiments/2a-token-auc/results/)) — Token-level ROC AUC of linear and MLP probes on held-out SVEN and PrimeVul test tokens, pooled and per language.
- [`2b-cwe-families`](experiments/2b-cwe-families/experiment.py) ([`figure.py`](experiments/2b-cwe-families/figure.py), [`results/`](experiments/2b-cwe-families/results/)) — Token AUC broken down by CWE vulnerability family and language, plus the injection-to-memory-safety vulnerable token ratio.
- [`2c-example-level-naive`](experiments/2c-example-level-naive/experiment.py) ([`figure.py`](experiments/2c-example-level-naive/figure.py), [`results/`](experiments/2c-example-level-naive/results/)) — Naive function-level AUC obtained from token probes via max-pooling or last-token readout.

### Stronger probes & operating points (`3a`–`3d`)
- [`3a-mlp-vs-linear`](experiments/3a-mlp-vs-linear/experiment.py) ([`figure.py`](experiments/3a-mlp-vs-linear/figure.py), [`results/`](experiments/3a-mlp-vs-linear/results/)) — Paired bootstrap comparison of MLP vs. linear token-probe AUC on SVEN.
- [`3b-verbalization`](experiments/3b-verbalization/experiment.py) ([`figure.py`](experiments/3b-verbalization/figure.py), [`results/`](experiments/3b-verbalization/results/)) — Zero-shot model verbalization (`P(yes)`) compared against the character n-gram scanner and naive token-probe readouts.
- [`3c-assistant-turn-probe`](experiments/3c-assistant-turn-probe/experiment.py) ([`figure.py`](experiments/3c-assistant-turn-probe/figure.py), [`results/`](experiments/3c-assistant-turn-probe/results/)) — Linear probes on the assistant-turn prompt state (`primed` and `neutral` prompts) on SVEN, compared against the character scanner.
- [`3d-tpr-at-1pct-fpr`](experiments/3d-tpr-at-1pct-fpr/experiment.py) ([`figure.py`](experiments/3d-tpr-at-1pct-fpr/figure.py), [`results/`](experiments/3d-tpr-at-1pct-fpr/results/)) — Test TPR and FPR across all example-level detectors at thresholds fixed at ≤1% FPR on training negatives.

### Error analysis & text scanners (`4a`–`4c`)
- [`4a-caught-and-missed`](experiments/4a-caught-and-missed/experiment.py) ([`results/`](experiments/4a-caught-and-missed/results/)) — Which vulnerable SVEN functions every probe catches or misses, and where false-alarm spans land on fixed code.
- [`4b-flip-examples`](experiments/4b-flip-examples/experiment.py) ([`results/`](experiments/4b-flip-examples/results/)) — Per-token probe probabilities on three held-out SVEN vulnerable/fixed pairs.
- [`4c-probe-vs-text-scanners`](experiments/4c-probe-vs-text-scanners/experiment.py) ([`figure.py`](experiments/4c-probe-vs-text-scanners/figure.py), [`results/`](experiments/4c-probe-vs-text-scanners/results/)) — Fits the token-level text scanners (`causal_char`, `char48`, `unigram`) and runs paired comparisons against every token probe, pooled and within-language.

### Language & additive controls (`5a`, `5c`)
- [`5a-language-only-baseline`](experiments/5a-language-only-baseline/experiment.py) ([`results/`](experiments/5a-language-only-baseline/results/)) — Token AUC achievable from knowing only a function's programming language, and the share of probe margin above chance it explains.
- [`5c-additive-pairs`](experiments/5c-additive-pairs/experiment.py) ([`results/`](experiments/5c-additive-pairs/results/)) — Pair-by-pair ranking accuracy on subtractive fixes (code modified/removed) vs. additive fixes (guard added only).

### PrimeVul cross-check (`6a`–`6g`)
- [`6a-transfer-from-sven`](experiments/6a-transfer-from-sven/experiment.py) ([`results/`](experiments/6a-transfer-from-sven/results/)) — Matched-layer cross-dataset token-probe transfer between SVEN, SVEN C/C++, and PrimeVul, plus the SVEN C/C++ test vs. PrimeVul training overlap count.
- [`6b-primevul-per-cwe-grid`](experiments/6b-primevul-per-cwe-grid/experiment.py) ([`results/`](experiments/6b-primevul-per-cwe-grid/results/)) — 12×12 per-CWE transfer grid on PrimeVul testing whether probes trained on one CWE generalize across memory-safety families.
- [`6d-primevul-example-level`](experiments/6d-primevul-example-level/experiment.py) ([`figure.py`](experiments/6d-primevul-example-level/figure.py), [`results/`](experiments/6d-primevul-example-level/results/)) — Assistant-turn probes on PrimeVul compared against the character n-gram scanner and each model's own `P(yes)`.
- [`6e-primevul-fixed-threshold`](experiments/6e-primevul-fixed-threshold/experiment.py) ([`figure.py`](experiments/6e-primevul-fixed-threshold/figure.py), [`results/`](experiments/6e-primevul-fixed-threshold/results/)) — Fixed 1%-FPR operating points of `P(yes)` on PrimeVul (overall and across eight CWEs) and paired probe-minus-scanner TPR differences.
- [`6f-primevul-mlp-vs-linear`](experiments/6f-primevul-mlp-vs-linear/experiment.py) ([`figure.py`](experiments/6f-primevul-mlp-vs-linear/figure.py), [`results/`](experiments/6f-primevul-mlp-vs-linear/results/)) — Paired bootstrap comparison of MLP vs. linear token probes on PrimeVul.
- [`6g-function-text-baselines`](experiments/6g-function-text-baselines/experiment.py) ([`results/`](experiments/6g-function-text-baselines/results/)) — Whole-function text-only baselines (character n-grams, token bag, and max-pooled token scanners) compared against probes and `P(yes)` on both datasets.

### Steering (`7a`)
- [`7a-steering`](experiments/7a-steering/experiment.py) ([`results/`](experiments/7a-steering/results/)) — Shifts in `P(yes)` when adding memory-safety or injection token-probe directions (vs. random directions) to residual activations during inference across four models (Gemma-3 27B, Qwen2.5-Coder 32B, Qwen3-32B, Qwen3.6-27B).

## Architecture of `infra/`

Start with these core modules to trace how raw datasets, GPU extraction/training, statistics, and experiments connect:

- **Dataset prep & live-code masking** — [`infra/code_mask.py`](infra/code_mask.py) (`live_code_char_ranges`, `code_only_mask`) filters out comments, imports/includes, preprocessor directives, decorators, and signatures via tree-sitter. [`infra/data_prep.py`](infra/data_prep.py) downloads SVEN and PrimeVul and builds checked manifests and live-code token tables.
- **Datasets, tokens & models** — [`Manifest`](infra/data.py) loads per-function metadata and [`Pairs`](infra/data.py) aligns vulnerable/fixed pairs in sorted-ID order. [`TokenTable`](infra/tokens.py) holds aligned live-code token arrays under each model family's [`Tokenizer`](infra/tokens.py). Model metadata and artifact coverage live in [`MODELS`](infra/models.py); all `store/` paths are centralized in [`infra/paths.py`](infra/paths.py).
- **GPU extraction, training & steering** — [`infra/training/`](infra/training/__init__.py) keeps `torch` and `transformers` imports lazy so CPU analysis runs without PyTorch installed:
  - [`activation_store.py`](infra/training/activation_store.py) — Resumable layer-shard hidden-state extraction.
  - [`token_probes.py`](infra/training/token_probes.py) — `LinearProbe`/`MLPProbe`, span-max annealed loss, validation sweep, 5-fold group OOF thresholding, and split score export.
  - [`verbalize.py`](infra/training/verbalize.py) — Unified SVEN/PrimeVul verbalized `P(yes)` extraction and 1%-FPR thresholding.
  - [`assistant_extract.py`](infra/training/assistant_extract.py) — All-layer assistant-turn hidden-state extraction and probe fitting.
  - [`percwe_transfer.py`](infra/training/percwe_transfer.py) — PrimeVul and SVEN per-CWE probe grids and matched-layer cross-dataset transfer.
  - [`steering.py`](infra/training/steering.py) — Single-machine activation steering runner with mechanistic sanity gates.
- **Probes, detectors & baselines** — [`Head`](infra/heads.py) wraps a trained token probe and its saved scores. [`Detector`](infra/detectors.py) pairs any function-level scorer with its pre-fixed threshold and out-of-fold negatives. [`ScannerFitting`](infra/baselines.py) and [`FunctionScannerFitting`](infra/baselines.py) fit token- and function-level lexical baselines; [`ProbeFitting`](infra/example_probes.py) fits logistic probes on assistant-turn hidden states; [`SteeringRun`](infra/steering.py) and [`SteeringChecks`](infra/steering_checks.py) load and validate steering runs.
- **Statistics** — [`infra.stats`](infra/stats/__init__.py) implements ROC AUC ([`auc.py`](infra/stats/auc.py)), pair-clustered bootstrap strategies (`PairWeights`, `PairIndices`, `SharedFunctionIndices` in [`bootstrap.py`](infra/stats/bootstrap.py)), paired differences and Bonferroni families ([`paired.py`](infra/stats/paired.py)), operating-point thresholds ([`thresholds.py`](infra/stats/thresholds.py)), TPR/FPR ratios ([`rates.py`](infra/stats/rates.py)), subset means ([`means.py`](infra/stats/means.py)), and pair ranking ([`ranking.py`](infra/stats/ranking.py)).
- **Experiment runner & provenance** — [`Experiment`](infra/experiment.py) subclasses declare `@stage` methods (which write JSON [`Table`](infra/results.py) outputs plus `_provenance/<stage>.json` recording source hashes, parameters, and input SHA-256 digests) and `@gate` checks. CLI entry point: [`infra/__main__.py`](infra/__main__.py).
- **Figures** — [`infra.figures`](infra/figures/__init__.py) provides light/dark themes ([`style.py`](infra/figures/style.py)), chart helpers ([`charts.py`](infra/figures/charts.py)), and the [`Figure`](infra/figures/figure.py) base class reading only from committed `results/*.json` tables.

## End-to-end reproduction

To regenerate all artifacts and analysis tables from scratch:

1. Install the optional `train` group (`uv sync --inexact --group train`).
2. Run dataset preparation: `.venv/bin/python -B -m infra run 0a-dataset`.
3. Run GPU extraction, probe training, verbalization, assistant-turn extraction, per-CWE/transfer, and steering (`1a-token-probes` and `python -B -m infra.training.<module>`).
4. Run analysis experiments (`2a`–`7a`) via `.venv/bin/python -B -m infra run <experiment> --rerun`.
5. Render figures via `.venv/bin/python -B -m infra figures`.

Exact per-module CLI commands, model keys, and the `store/` directory layout are documented in [`docs/RUNNING.md`](docs/RUNNING.md). Full statistical, training, and baseline definitions are in [`docs/METHODS.md`](docs/METHODS.md).

## Not included, datasets, and license

- **Not shipped:** Raw model weights, downloaded dataset files, cached layer activations, trained probe checkpoints/scores (`store/`), and rendered PNGs (`experiments/*/figures/`) are git-ignored and generated locally when rerunning.
- **Datasets:**
  - **SVEN** — `bstee615/sven` (MIT License); held-out split metadata is committed in [`data/sven_split_meta.hashed.json`](data/sven_split_meta.hashed.json).
  - **PrimeVul** — `colin/PrimeVul` (MIT License).
- **License:** Code and committed result tables in this repository are released under the [MIT License](LICENSE).
