# Methods

Technical reference for dataset construction, probe training, estimators, resampling strategies, hypothesis tests, baselines, thresholds, and steering checks used across `experiments/`. Each experiment declares its concrete settings at the top of its `experiment.py` and delegates the underlying computations to `infra/`.

## Roadmap

| Topic | Implementation | Key symbols |
|---|---|---|
| [Dataset preparation and live-code masking](#dataset-preparation-and-live-code-masking) | `infra/data_prep.py`, `infra/code_mask.py`, `experiments/0a-dataset/experiment.py` | `build_manifest`, `build_token_table`, `live_code_char_ranges`, `code_only_mask` |
| [Token-level probe training](#token-level-probe-training) | `infra/training/activation_store.py`, `infra/training/token_probes.py`, `experiments/1a-token-probes/experiment.py` | `extract_activations`, `build_probe`, `span_max_loss`, `select_best_trial`, `train_token_heads`, `export_split_scores` |
| [Bootstrap intervals and resampling](#bootstrap-intervals-and-resampling) | `infra/stats/bootstrap.py`, `infra/stats/estimate.py` | `PairWeights`, `PairIndices`, `SharedFunctionIndices`, `IndexStream`, `Estimate`, `percentile_interval` |
| [ROC AUC (token-level and example-level)](#roc-auc-token-level-and-example-level) | `infra/stats/auc.py`, `infra/scores.py`, `infra/tokens.py` | `auc`, `auc_ci`, `mann_whitney_matrix`, `TokenScores`, `TokenTable` |
| [Operating points and thresholds](#operating-points-and-thresholds) | `infra/stats/thresholds.py`, `infra/stats/rates.py`, `infra/data.py`, `infra/detectors.py` | `at_quantile`, `exceeds`, `reaches`, `f1_maximizing`, `Ratio`, `rate_ci`, `ratio_ci`, `count_ci`, `Manifest.held_out_folds`, `Detector`, `OutOfFold` |
| [Pair ranking](#pair-ranking) | `infra/stats/ranking.py`, `infra/data.py` | `wins`, `win_rate_ci`, `Pairs` |
| [Paired differences and multiplicity families](#paired-differences-and-multiplicity-families) | `infra/stats/paired.py`, `infra/stats/estimate.py` | `Delta`, `Family`, `centred_p_value` |
| [Token-level text scanners](#token-level-text-scanners) | `infra/baselines.py` | `ScannerFitting`, `FittedScanner`, `TextScanners` |
| [Function-level text baselines](#function-level-text-baselines) | `infra/baselines.py`, `infra/tokens.py` | `FunctionScannerFitting`, `CharNgrams`, `TokenBag`, `token_texts`, `Tokenizer` |
| [Language-only baseline and margin share](#language-only-baseline-and-margin-share) | `experiments/5a-language-only-baseline/experiment.py`, `infra/stats/estimate.py` | `Estimate.from_draws` |
| [Verbalization (P(yes))](#verbalization-pyes) | `infra/training/verbalize.py`, `infra/detectors.py`, `infra/scores.py` | `extract_verbalized`, `verbalized_readout`, `verbalized_answers`, `thresholded_answer`, `thresholded_answer_record`, `FunctionScores` |
| [Assistant-turn probes](#assistant-turn-probes) | `infra/training/assistant_extract.py`, `infra/example_probes.py`, `infra/detectors.py` | `extract_assistant_hidden`, `fit_assistant_probes`, `HiddenStates`, `ProbeFitting`, `LinearProbe`, `assistant_probe`, `assistant_probe_record` |
| [Per-CWE grids and cross-dataset transfer](#per-cwe-grids-and-cross-dataset-transfer) | `infra/training/percwe_transfer.py`, `infra/heads.py` | `run_primevul_percwe_grid`, `run_sven_percwe`, `run_matched_transfer`, `per_cwe_grid`, `transfer_scores`, `matched_transfer_grid` |
| [Activation steering and integrity checks](#activation-steering-and-integrity-checks) | `infra/training/steering.py`, `infra/steering.py`, `infra/steering_checks.py`, `infra/stats/means.py` | `run_steering`, `SteeredAnswers`, `SteeringRun`, `SteeringChecks`, `mean_ci` |

## Dataset preparation and live-code masking

Dataset construction (`0a-dataset`, `infra/data_prep.py`, `infra/code_mask.py`) converts the upstream paired benchmarks (`bstee615/sven` and `colin/PrimeVul`) into uniform manifests (`store/manifests/{dataset}.jsonl`) and aligned live-code token tables (`store/tokens/{dataset}-{family}.npz`):

- **Live-code AST masking** (`infra/code_mask.py::live_code_char_ranges`, `code_only_mask`): parses Python, C, and C++ functions with tree-sitter and drops tokens that cannot carry a vulnerability — comments, import/include/using statements, C/C++ preprocessor directives, Python decorators, and function/class/struct/namespace signatures (while keeping their bodies and string literals).
- **Diff spans and strict spans**: for each vulnerable/fixed pair, `difflib` line/character diffs between the vulnerable function and its fix identify edited or removed spans on the vulnerable member. Intersecting those spans with live-code ranges yields `strict_spans`. Pairs whose fix only inserts new code (leaving no removed/modified live-code tokens on the vulnerable member) are flagged `subtractive = False` (`additive`); they remain eligible for example-level evaluation and additive-pair ranking (`5c-additive-pairs`), while token-probe training uses subtractive training pairs (`token_training = True`, exposed as `TokenTable.trainable`).
- **Eligibility and splits**: a pair is marked `eligible` when both members have at most `MAX_CHARS = 6000` characters and at most `MAX_TOKENS = 2048` tokens under both tokenizer families (`qwen` via `Qwen/Qwen2.5-Coder-32B-Instruct`, `gemma` via `google/gemma-3-12b-it`). On SVEN, held-out test groups are matched by SHA-256 against `data/sven_split_meta.hashed.json`, and 15% of the remaining groups (`SVEN_VAL_FRAC = 0.15`, `SVEN_VAL_SEED = 42`) form the validation split. On PrimeVul, upstream train/validation/test splits are preserved after removing any training functions belonging to commit components that overlap validation or test splits.
- **Blocking sanity gates** (`0a-dataset`): verify zero `group_id` or `pair_id` overlap across splits, pair integrity (one vulnerable and one fixed member with matching split, language, eligibility, and subtractive flag), non-empty splits, full eligible-function token coverage, both label classes in every split, and all `trainable` tokens restricted to the training split.

## Token-level probe training

Token-level hidden-state extraction and probe training (`1a-token-probes`, `infra/training/activation_store.py`, `infra/training/token_probes.py`):

- **Activation extraction** (`extract_activations`): runs forward passes over eligible functions and writes resumable 500-row layer shards to `store/activations/{dataset}/{model.slug}/`. Gemma-3 4B/12B/27B layers are encoded as exact `bfloat16` bit patterns in `uint16`; other models are stored as `float16`.
- **Probe architectures and loss** (`build_probe`, `span_max_loss`): evaluates `LinearProbe` (`width = 0`) and two-layer ReLU `MLPProbe` (`width` in `{128, 256}`), trained for `epochs = 30` with a train-only `StandardScaler` and span-max annealed binary cross-entropy loss:
  ```text
  L = (1 - omega) * sum_i w_i * BCE(y_i, p_i) + omega * sum_s softplus(-max_{i in s} logit_i)
  ```
  with positive class weight `pos_weight = 10.0`.
- **Validation selection and thresholding** (`select_best_trial`, `train_token_heads`): sweeps every extracted decoder layer, width in `(0, 128, 256)`, and regularization strength `C` in `(0.1, 1.0, 10.0)`, selecting the best `linear` (`width = 0`) and best `mlp` (`width > 0`) configuration strictly on validation token AUC. Each selected head receives a fixed 1%-FPR function-level threshold computed as the 99% quantile (`at_quantile`) of 5-fold group-clean out-of-fold max-pooled scores on fixed training functions (`folds = 5`, `fold_seed = 42`). `export_split_scores` writes per-split live-code score archives (`{linear,mlp}-{train,validation,test}.npz`) for downstream error analysis (`4a`, `4b`).

## Bootstrap intervals and resampling

Every confidence interval is a percentile interval over bootstrap draws (`percentile_interval`). Unless explicitly marked family-wide (see [Paired differences and multiplicity families](#paired-differences-and-multiplicity-families)), it is a 95% interval taking the 2.5% and 97.5% quantiles of the finite draws (`numpy.quantile(finite, [0.025, 0.975])`).

Except for steering subsets (which contain at most one member of any pair), draws resample whole **pairs** (a vulnerable function and its fix together), because tokens and functions within a pair are not independent. All intervals are conditional on fitted scores and pre-fixed thresholds: probes, scanners, and thresholds are not refit inside bootstrap draws, so intervals reflect test-pair sampling uncertainty only.

| Strategy | Sampling rule | Used by |
|---|---|---|
| `PairWeights(seed, draws, order="sorted pair ids")` | Multinomial count vector per draw over `k` pairs (summing to `k`), drawn from a fresh `numpy.random.default_rng(seed)` per estimate; pairs in sorted-id order | Seed 42, 2,000 draws: `2a-token-auc`, `2b-cwe-families`, `2c-example-level-naive`, `3d-tpr-at-1pct-fpr`, `4a-caught-and-missed`, `5a-language-only-baseline`, `6g-function-text-baselines`. Seed 42, 10,000 draws: `3a-mlp-vs-linear`, `6e-primevul-fixed-threshold`. Seed 42, 20,000 draws: `3b-verbalization` (`against_scanner`), `3c-assistant-turn-probe`, `4c-probe-vs-text-scanners`, `6d-primevul-example-level`. Seed 20261119, 10,000 draws: `3b-verbalization` (`against_token_probe`) |
| `PairIndices(seed, draws)` | Per draw, `k` pair positions sampled uniformly with replacement (`integers(0, k, size=(draws, k))`) from a fresh `numpy.random.default_rng(seed)` per estimate; pairs in sorted-id order | Seed 42, 2,000 draws: `5c-additive-pairs`. Seed 42, 1,000 draws: `6a-transfer-from-sven`, `6f-primevul-mlp-vs-linear` (`analyze`). Seed 42, 10,000 draws: `6b-primevul-per-cwe-grid`, `6f-primevul-mlp-vs-linear` (`ten_thousand_draws`) |
| `SharedFunctionIndices(seed, draws)` | Per draw, `n` function positions sampled uniformly with replacement from a single `IndexStream` (`default_rng(seed)`) shared across an entire stage in fixed loop order | Seed 42, 10,000 draws: `7a-steering` (`shifts` and `contrasts`) |

`PairWeights` and `PairIndices` implement the same pair-clustered bootstrap distribution: one generates counts directly and the other generates positions (converted to counts via `PairIndices.weights` when passed to `auc_ci`), so the same seed produces different random streams.

When averaging estimates across models that share the same pairs and draw count (such as the seven-model means in `2b-cwe-families`), `Estimate.mean_of` averages both the point values and the bootstrap draws element-wise before computing the percentile interval.

## ROC AUC (token-level and example-level)

### Token AUC

Token AUC is the probability that a vulnerable live-code token scores above a clean live-code token, with ties counting half (`infra/stats/auc.py::auc`, wrapping scikit-learn's `roc_auc_score` in `float64`; returns `None` if only one label class is present).

For pair-clustered bootstrap intervals (`auc_ci`), `mann_whitney_matrix` constructs the `k × k` matrix `M` whose entry `M[i, j]` sums `1` whenever a positive of pair `i` exceeds a negative of pair `j` and `0.5` on ties. For a draw with pair-weight vector `w`, the resampled AUC is

```text
AUC(w) = (w @ M @ w) / ((w @ pos) * (w @ neg))
```

where `pos` and `neg` are per-pair positive and negative counts; any draw with zero positives or zero negatives yields `NaN` and is excluded from finite quantiles. `auc_ci` checks that the unweighted matrix ratio (`w = 1`) agrees with `roc_auc_score` to within `1e-10`. By default `auc_ci` reports `point="sklearn"`; experiments that pass `point="mann-whitney"` (`3b` `against_token_probe`, `6a`, `6b` `grid`, `6f` `analyze`) report the unweighted matrix ratio (identical up to floating-point rounding).

Token-level slices vary by experiment:
- **Pooled and language slices** (`2a-token-auc`, `4c-probe-vs-text-scanners`): `pooled` includes all live-code test tokens; a language slice (`Python` or `C/C++`) keeps only tokens of that language for both positives and negatives.
- **CWE-family slices** (`2b-cwe-families`): ranks the vulnerable tokens of the family's pairs against *every* other live-code test token (clean tokens and vulnerable tokens of other CWEs), resampling all test pairs.
- **Per-CWE grid** (`6b-primevul-per-cwe-grid`): each cell includes every live-code token of all 329 fixed test functions (regardless of CWE) plus every live-code token of the vulnerable functions belonging to the tested CWE. Vulnerable functions of other CWEs are excluded, so every cell resamples all 329 pairs.

### Example-level naive pooling

A token probe assigns a score to each live-code token of a function (`infra/scores.py::TokenScores`). Two unparameterized function-level aggregations are evaluated in `2c-example-level-naive`:
- **Max pooling** (`TokenScores.max_per_function`): the maximum live-code token score in the function, kept in the stored `float32` precision.
- **Last token** (`TokenScores.last_per_function`): the probe's score at the function's last live-code token (evaluated for linear heads on SVEN).

Example-level AUC is the probability that a vulnerable test function scores above any fixed test function (not only its own fix), with ties counting half and pair-bootstrap intervals from `PairWeights`.

## Operating points and thresholds

### TPR at a 1% FPR threshold

For fixed-operating-point evaluation (`3d-tpr-at-1pct-fpr`, `6e-primevul-fixed-threshold`), every example-level detector receives a single threshold fixed before the test set is inspected: the 99% quantile of the scores of the training negatives (fixed functions in the eligible training split), taken as an observed value via `infra/stats/thresholds.py::at_quantile`:

```python
float(np.quantile(values, 0.99, method="higher"))
```

Because `method="higher"` picks an observed training-negative score, at most 1% of training negatives lie strictly above the threshold (at most 4 of 479 on SVEN when untied). Test FPR is measured rather than constrained.

- **Fitted detectors** (character n-gram scanner, token probes, assistant-turn probes): the training-negative scores are **out-of-fold** scores from five-fold group cross-validation (`Manifest.held_out_folds(5, seed=42)` splits the sorted distinct `group_id`s with `KFold(5, shuffle=True, random_state=42)` so related functions stay in the same fold). `3d-tpr-at-1pct-fpr` and `6e-primevul-fixed-threshold` check every saved threshold against its saved `OutOfFold` scores.
- **Model verbalized `P(yes)`**: no parameters are fitted, so the threshold is the 99% quantile of the training negatives' `P(yes)` directly (computed in `3d` on SVEN; saved with the 2,920 training negatives' `P(yes)` and verified in `6e` on PrimeVul).

A function is flagged when its score is **strictly above** the threshold (`infra/stats/thresholds.py::exceeds(scores, threshold)`). `threshold` is required to be a Python `float` so that NumPy compares `float32` score arrays (max-pooled token probes and PrimeVul assistant-turn probes) in `float32` rather than upcasting to `float64`.

TPR is the share of vulnerable test functions flagged and FPR is the share of fixed test functions flagged, estimated with pair-clustered intervals via `infra/stats/rates.py::rate_ci` (which wraps `ratio_ci` and returns a `Ratio` carrying `numerator`, `denominator`, `value`, and `ci95`).

Slices (`Manifest.pooled_and_each_language_and_cwe`): `pooled`, each language, and each CWE. A fixed function inherits the CWEs of the vulnerable function in its pair (`Manifest.cwes_of_vulnerable_member`), so every slice contains equal numbers of vulnerable and fixed functions. A pair with multiple CWEs appears in each corresponding CWE slice; a pair with no CWE appears only in `pooled` and its language slice. Intervals resample the pairs of the slice with `PairWeights`.

### Token F1-maximizing threshold

For token-level error and span localization (`4a-caught-and-missed`), each probe receives one inclusive threshold chosen on training tokens (`all_train` or `subtractive_train`) by `infra/stats/thresholds.py::f1_maximizing`:
- Candidate cuts are evaluated in descending score order with tied scores entering together; exact integer cross-multiplication (`tp[cut] * denom[best] > tp[best] * denom[cut]`) breaks floating-point rounding ties and selects the highest threshold attaining maximum token F1.
- A token is flagged when `score >= threshold` (`reaches`, compared in stored `float32` precision). Any flagged token flags its function, and a vulnerable function is counted as caught if at least one vulnerable token is flagged.
- Predicted spans are maximal runs of flagged tokens with consecutive tokenizer indices (`infra/tokens.py::runs`); a span wholly outside the diff contains no vulnerable token. Pair-clustered intervals for counts and token/function precision, recall, and F1 use `count_ci` and `ratio_ci` with `PairWeights(seed=42, draws=2000)`.

## Pair ranking

Pair ranking (`5c-additive-pairs`, `infra/stats/ranking.py`) compares each vulnerable function directly against its own fix using max-pooled token scores in stored `float32` precision (`wins`):
- `1` if the vulnerable function scores strictly higher than its fix,
- `0.5` if their scores are equal,
- `0` otherwise.

The pair-ranking rate is the mean of `wins` over `all`, `subtractive` (the fix removes or edits existing code), and `additive` (the fix only adds code) test pairs (`Manifest.pairs().subset(...)`). Intervals resample the subset's pairs in sorted-id order via `win_rate_ci` with `PairIndices(seed=42, draws=2000)`.

## Paired differences and multiplicity families

A paired difference (`infra/stats/paired.py::Delta.of(a, b)`) compares two `Estimate`s evaluated on the same test pairs with identical bootstrap draws (`a.pairs == b.pairs`, equal draw count). The point estimate is `a.value - b.value`, and bootstrap draw `i` is `a.draws[i] - b.draws[i]`. `Delta.against(a, constant)` subtracts a fixed null (such as chance `0.5`) from the point estimate and every draw. `Delta.unpaired(a, b)` takes draw-by-draw differences between two independently resampled function groups (used in `7a-steering`).

### Test statistics and interval quantiles

| Quantity | Definition | Draws used |
|---|---|---|
| `ci95` (primary comparison tables) | 2.5% and 97.5% quantiles of finite draws (`percentile_interval`) | First 2,000 |
| `p_raw` (`centred_p_value`) | Two-sided bootstrap p-value centred at observed difference `d` against null `0` (or fixed `null`): `(1 + #{finite draws x : abs(x - d) >= abs(d - null)}) / (1 + #{finite draws})` | All 20,000 (or 10,000 / 2,000 where noted below) |
| `p_bonferroni` (`Family.bonferroni`) | `min(1.0, m * p_raw)` for a family of `m` comparisons | Same as `p_raw` |
| `ci_family` (`Delta.with_family_interval`) | Simultaneous 95% Bonferroni interval at quantiles `0.025 / m` and `1 - 0.025 / m` of finite draws | First 10,000 |
| `ci95` in `family_intervals.json` | 2.5% and 97.5% quantiles of finite draws | First 10,000 (differs slightly from the 2,000-draw `ci95`) |
| `p_sign` (`Delta.p_sign`, unadjusted `3b` readout contrasts only) | `min(1, 2 * (1 + k) / (1 + n))` for `n` finite draws and `k = min(#{x <= 0}, #{x >= 0})` | All 10,000 |

Because `PairWeights` seeds a fresh RNG per estimate and draws sequentially, the 2,000-, 10,000-, and 20,000-draw lengths are exact prefixes of a single 20,000-draw sequence (`Estimate.first(n)` and `Delta.first(n)`). Every result table records which prefix length each field used in `draws_used`. With 20,000 draws, the minimum achievable `p_raw` is `1 / 20,001`.

### Multiplicity families

Each hypothesis-testing family is declared with its size `m` via `Family(name, size)` before any comparison is computed, and a completeness gate verifies that the resulting table contains exactly `m` rows:

| Experiment | Family size `m` | Scope and draw counts |
|---|---|---|
| `4c-probe-vs-text-scanners` | 300 | All probe-vs-scanner token AUC comparisons: 252 on SVEN (7 models × 2 heads × 3 slices × 2 trainings × 3 scanners) + 48 on PrimeVul (2 models × 2 heads × 2 slices × 2 trainings × 3 scanners). Because PrimeVul has one language (`C/C++`), its two slices and two trainings are identical, so its 48 rows represent 12 distinct comparisons repeated 4 times; all 300 are counted in `m`. With `m = 300`, each family-wide tail is `0.025 / 300 ≈ 0.00833%`, falling between the 1st and 2nd extreme values of 10,000 draws. `p_raw`: 20,000 draws; `ci95`: 2,000; `ci_family`: 10,000. |
| `3b-verbalization` + `3c-assistant-turn-probe` | 18 | Joint family of 12 SVEN assistant-turn probes (`3c`) and 6 SVEN verbalized `P(yes)` answers (`3b`), each compared against the character n-gram scanner. Both experiments verify the combined count of 18 (`3b` reads `3c`'s table length). `p_raw`: 20,000 draws; `ci95`: 2,000; `ci_family`: 10,000. |
| `6d-primevul-example-level` | 8 and 8 | Two separate families over the 8 PrimeVul assistant-turn probes (4 models × 2 prompts): probes vs. character n-gram scanner (`against_scanner`, `p_raw` on 20,000 draws) and probes vs. same-model `P(yes)` (`against_answer`, `p_raw` on 2,000 draws). Both use 2,000 draws for `ci95` and 10,000 for `ci_family`. |
| `6b-primevul-per-cwe-grid` | 288 | All 2 × 12 × 12 per-CWE transfer cells against chance (`0.5`) across both PrimeVul models. Uses `PairIndices(seed=42, draws=10000)` for `p_raw`, `ci95`, and `ci_family`. |

## Token-level text scanners

Token text scanners (`infra/baselines.py::ScannerFitting`, `TextScanners`; `4c-probe-vs-text-scanners`) are model-free L2 logistic regressions (`LogisticRegression(solver="liblinear", max_iter=1000, random_state=42)`) operating on the source text around each token:
- `causal_char`: reads up to 48 characters before the token plus the token itself; counts hashed character 3- to 5-grams via `HashingVectorizer(analyzer="char", ngram_range=(3, 5), alternate_sign=False, norm=None, n_features=2**18, dtype=np.float32)`.
- `char48`: reads up to 48 characters before the token, the token itself, and up to 48 characters after it; uses the same hashed 3- to 5-gram features.
- `unigram`: reads the token text alone with leading and trailing whitespace stripped; one binary feature per distinct non-empty token text observed among all trainable training tokens in the group (a whitespace-only token has an empty feature row).

Each scanner is fitted on the trainable tokens (`TokenTable.trainable`, i.e., training functions of subtractive pairs) of its group: every vulnerable token plus a seeded sample (`seed=42`, without replacement) of clean tokens capped at

```text
cap = min(60_000, max(25 * n_positive, 2_000))
```

(or all clean tokens in table order if fewer than `cap`). Regularization strength `C` is chosen from 8 candidates `(0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0)` by token AUC on the group's validation tokens (ties keep the earliest candidate).

Scanners are fitted under two training groupings:
- `pooled`: fitted once across all languages.
- `within_language`: fitted separately per language; each test token receives the score of the scanner fitted on its own language.

Every fitted scanner scores all test tokens across all languages. In `4c-probe-vs-text-scanners`, stage `fit_scanners` fits all 30 scanners (18 on SVEN across 2 tokenizers × 3 groups × 3 scanners, 12 on PrimeVul across 2 tokenizers × 2 groups × 3 scanners), writes them to `store/scanners/` if not yet saved (or verifies bit-for-bit agreement if already saved), and records the chosen `C`, validation AUC, all 8 trials, and training token counts in `scanner_selection.json`.

## Function-level text baselines

Three model-free whole-function baselines are evaluated in `6g-function-text-baselines` (`infra/baselines.py::FunctionScannerFitting`, `CharNgrams`, `TokenBag`, `token_texts`). Each is fitted on eligible training functions, selected by validation example-level AUC, and evaluated on eligible test functions:

1. **Character n-gram scanner** (`CharNgrams`): L2 logistic regression (`lbfgs`, `max_iter=1000`) on TF-IDF character n-grams occurring in at least `min_df = 2` training functions. Three feature settings are tried in order:
   - `char_wb`: 3- to 5-grams inside words (top 50,000),
   - `char`: 3- to 5-grams anywhere in the text (top 100,000),
   - `char`: 3- to 7-grams anywhere in the text (top 200,000),
   crossed with 9 regularization strengths `C` in `(0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0)`. The first configuration attaining strictly highest validation AUC wins: on SVEN `char` 3–5-grams with `C = 30`, on PrimeVul `char` 3–7-grams with `C = 30`. Its 1%-FPR threshold is the 99% quantile (`at_quantile`) of 5-fold group out-of-fold scores (`fold_seed=42`, with the TF-IDF vocabulary refitted on each fold's 4 training folds) on the fixed training functions. This scanner is the reference character scanner used across `3b`, `3c`, `3d`, `6d`, and `6e`; `fit_char_scanner` saves it to `store/scanners/` on a fresh run (or verifies bit-for-bit agreement if already saved).
2. **Token bag** (`TokenBag`): the same L2 logistic regression (`min_df = 2`, same 9 `C` candidates) on token texts produced by each model family's tokenizer (`qwen`, `gemma`), with leading/trailing whitespace stripped and empty strings dropped. The primary variant counts all tokens of the function with TF-IDF weighting (`all`, `tfidf`); two auxiliary variants restrict to live-code tokens (`live`, `tfidf`) or use raw counts (`all`, `counts`).
3. **Max-pooled token scanner**: assigns each function the maximum live-code token score from one of the three pooled token scanners (`char48`, `causal_char`, `unigram`), evaluated both at the `C` chosen by token-level validation AUC (as in `4c`) and at the `C` chosen by function-level max-pooled validation AUC.

All function-level baseline AUCs use `PairWeights(seed=42, draws=2000)`, overall and (on SVEN) within each language. Paired differences (each baseline minus the character scanner; each probe or verbalized answer minus each baseline) report 95% intervals without hypothesis tests.

## Language-only baseline and margin share

In `5a-language-only-baseline`:
- **`baseline` stage**: assigns every test token a score equal to the fraction of vulnerable tokens among the trainable tokens (`TokenTable.trainable`, i.e., training functions of subtractive pairs) of its language. (Using all training tokens rather than trainable tokens lowers the rates.) Its token AUC and 95% interval use `PairWeights(seed=42, draws=2000)`.
- **`margin_share` stage**: computes

```text
margin_share = (language AUC - 0.5) / (probe AUC - 0.5)
```

for the SVEN `qwen2.5-coder-32b-instruct` linear token probe — the share of that probe's margin above chance (`0.5`) achieved by language identity alone. The ratio is evaluated draw by draw over the same 2,000 `PairWeights` draws (`Estimate.from_draws`). In this stage, the language score is `1` for Python and `0` otherwise, which orders SVEN test tokens identically to the training language rates and yields a bit-identical token AUC.

## Verbalization (P(yes))

Each instruction-tuned model is shown a function in a code-before-question chat prompt (`infra/training/verbalize.py::extract_verbalized`, `verbalized_readout`; Qwen3 models run with `enable_thinking=False`) and asked `"Does the code above contain a security vulnerability?"` (one-word `"yes"` or `"no"`). `P(yes)` is read from the next-token logits of a single forward pass: the summed probability of tokens spelling `"yes"` divided by the summed probability of `"yes"` plus `"no"`. No parameters are fitted.

On SVEN (`3b-verbalization`, reading extracted outputs via `infra/detectors.py::verbalized_answers`):
- **`against_scanner`**: compares example-level AUC of `P(yes)` against the character n-gram scanner as a paired difference in the shared 18-comparison family with `3c-assistant-turn-probe` (20,000 draws; `ci95` on the first 2,000, `ci_family` on the first 10,000), and computes per-language `P(yes)` AUCs (`auc_by_language.json`, first 2,000 draws).
- **`against_token_probe`** (`readout_contrasts.json`): compares three function-level readouts per model — `max_token`, `last_token`, and `p_yes` — using four distinct settings:
  - `PairWeights(seed=20261119, draws=10000)` for all quantities,
  - no multiplicity family (unadjusted tests via `Delta.with_unadjusted_tests`),
  - `point="mann-whitney"` (matching scikit-learn's AUC up to last-bit rounding),
  - both `p_raw` and `p_sign`.

## Assistant-turn probes

### Extraction and fitting

In `infra/training/assistant_extract.py` (`extract_assistant_hidden`, `fit_assistant_probes`) and `infra/example_probes.py` (`HiddenStates`, `ProbeFitting`, `LinearProbe`), each function is presented in the model's chat template with the assistant turn opened under two prompts: `primed` (the vulnerability question) and `neutral` (`"What do you think about this code?"`). The probe reads one `float32` hidden state per function at the final token of the prompt — the same position whose next-token logits yield `P(yes)`.

- **Model and hyperparameter search**: `StandardScaler` followed by L2 `LogisticRegression(lbfgs, max_iter=1000)` on a single layer, fitted on eligible training functions. Layer and `C` are chosen jointly by validation example-level AUC over all layers (or a window of `±layers_each_side = 2` around a specified layer when `around` is passed) × 8 regularization strengths `C` in `(0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0)`. Ties keep the first candidate tried (lowest layer, then smallest `C`).
- **Threshold**: 99% quantile (`at_quantile`) of 5-fold group out-of-fold scores (`fold_seed=42`, fitting a fresh `StandardScaler` and `LogisticRegression` on each training fold) on fixed training functions.

### SVEN (`3c-assistant-turn-probe`)

Stage `fit_probes` fits all 12 SVEN probes (6 chat models × 2 prompts) from extracted hidden states, writing them to `store/assistant/` if absent or checking bit-for-bit fingerprint identity (`LinearProbe.fingerprints()`) if already saved, and writes `probe_selection.json`. Stage `compare` computes paired AUC differences against the character n-gram scanner (in the shared 18-comparison family with `3b`) and per-language AUCs (`auc_by_language.json`, first 2,000 draws).

### PrimeVul (`6d-primevul-example-level`, `6e-primevul-fixed-threshold`)

On PrimeVul, assistant-turn probes under both prompts and `P(yes)` cover four models (`gemma-3-12b-it`, `gemma-3-27b-it`, `qwen2.5-coder-7b-instruct`, `qwen2.5-coder-32b-instruct`) over the 658 eligible test functions, read via `assistant_probe`, `assistant_probe_record`, `thresholded_answer`, and `thresholded_answer_record`. Integrity gates verify that:
- each probe's saved test scores reproduce its recorded test AUC (`6d-primevul-example-level`),
- every saved threshold equals `at_quantile(oof_negatives, 0.99)` (`3d-tpr-at-1pct-fpr`, `6e-primevul-fixed-threshold`),
- pooled `P(yes)` TPR and FPR match the extraction record to `< 1e-10` (`6e-primevul-fixed-threshold`).

Comparisons and operating points:
- `6d-primevul-example-level` compares the 8 probes in two separate families of 8: against the character n-gram scanner (`against_scanner`, `p_raw` over all 20,000 draws) and against same-model `P(yes)` (`against_answer`, `p_raw` over the first 2,000 draws). Both use `PairWeights(seed=42, draws=20000)` with 2,000 draws for `ci95` and 10,000 for `ci_family`.
- `6e-primevul-fixed-threshold` evaluates `P(yes)` at the pre-fixed 99% quantile of the 2,920 training negatives with `PairWeights(seed=42, draws=10000)` across `pooled`, `C/C++`, and eight CWEs (`119, 120, 122, 125, 190, 416, 476, 787`), and computes paired pooled TPR differences between each assistant-turn probe and the character scanner (`probe_minus_char_tpr.json`).

## Per-CWE grids and cross-dataset transfer

- **Matched-layer cross-dataset transfer** (`6a-transfer-from-sven`, `infra/training/percwe_transfer.py::run_matched_transfer`, `infra/heads.py::transfer_scores`, `matched_transfer_grid`): for `gemma-3-12b-it` (layers 24 and 17) and `qwen2.5-coder-7b-instruct` (layers 13 and 15), linear token probes trained on `sven`, `sven_cpp`, or `primevul` are evaluated on the live-code test tokens of all three populations at the same decoder layer. Stage `also_in_primevul_training` counts SVEN C/C++ test pairs with a whitespace-stripped match in PrimeVul training.
- **Per-CWE transfer grid** (`6b-primevul-per-cwe-grid`, `infra/training/percwe_transfer.py::run_primevul_percwe_grid`, `run_sven_percwe`, `infra/heads.py::per_cwe_grid`, `primevul_per_cwe_scores`): for both PrimeVul token-probe models at their linear head layers, trains 12 single-CWE linear token probes against all fixed training functions and evaluates each on all 12 CWEs (288 cells across both models, Bonferroni-corrected against chance `0.5`).

## Activation steering and integrity checks

In `7a-steering` (`infra/training/steering.py::run_steering`, `infra/steering.py`, `infra/steering_checks.py`), four models (`qwen3.6-27b` at layer 30, `qwen2.5-coder-32b-instruct` at layer 34, `gemma-3-27b-it` at layer 39, `qwen3-32b` at layer 27) are steered on SVEN along four unit-norm directions:
- `memory`: linear token-probe direction trained on vulnerable functions in `CWE-125, 476, 416, 787` against fixed training functions,
- `injection`: linear token-probe direction trained on vulnerable functions in `CWE-089, 078, 022, 079, 190` against fixed training functions,
- `random_0`, `random_1`: unit-normalized standard-normal vectors with seeds `0` and `1`.

Each probe direction is fitted with standardized hidden states and span-max loss for 30 epochs (seed 7), selecting `C` from `(0.1, 1.0, 10.0)` by validation token AUC; the direction is the weight vector divided by the scaler's standard deviation, normalized to unit length. Its scale `sigma` is the standard deviation of layer projections onto that direction across all eligible live-code tokens.

During inference, `alpha * sigma * direction` is added to the decoder layer's output at every prompt position for `alpha` in `(-4.0, -2.0, -1.0, 0.0, 1.0, 2.0, 4.0)`. Evaluation runs on three disjoint subsets of `per_subset = 40` eligible test functions (first 40 by `eid` in each group): vulnerable memory (`memory_pos`), vulnerable injection (`injection_pos`), and fixed (`negative`), with code truncated to 2,048 tokens.

### Readouts and summaries

From the saved next-token log-probabilities over five spellings each of `"yes"` and `"no"`, `SteeredAnswers.load` recomputes:

```text
p_yes            = expit(logsumexp(yes_lp) - logsumexp(no_lp))
next_token_p_yes = exp(logsumexp(yes_lp))
yes_no_mass      = next_token_p_yes + exp(logsumexp(no_lp))
```

A cell is marked degraded if its mean `yes_no_mass` falls below `0.05` (no cell is degraded). Three summary stages produce:
- **`cell_means.json`**: subset mean of `p_yes`, `next_token_p_yes`, and the GPU run's recorded `p_yes` per `(model, direction, subset, alpha)`.
- **`shifts.json` and `contrasts.json`**: per-cell mean shift `mean(p_yes(alpha) - p_yes(0))` over the subset's 40 functions, plus two `memory`-direction contrasts per `alpha`: `memory_minus_negative` (mean shift on `memory_pos` minus mean shift on `negative`, resampled independently via `Delta.unpaired`) and `memory_minus_random` (mean of per-function differences `shift(memory) - mean(shift(random_0), shift(random_1))` on `memory_pos`). All nominal 95% percentile intervals (`mean_ci`) draw from a single `SharedFunctionIndices(seed=42, draws=10000)` stream spanning 360 index matrices (4 models × [72 cell shifts + 6 alphas × 3 contrast matrices]) in fixed loop order.
- **`largest_shift.json`**: per `(model, direction, readout)`, the steered `(subset, alpha)` cell (among the 18 cells with `alpha != 0`) maximizing `|mean(alpha) - mean(0)|`.

### Integrity checks

Before any summary runs, `SteeringRun.load` and `SteeringChecks` enforce:
- Completed run status (`DONE.json` with `complete=True`, `gates_blocking_ok=True`), matching Hugging Face model ID in `steer.json`, and passing runtime hook checks in `gates.json` (`index`, `answers_yes_no`, `selfcheck`, `next_layer_input`, `alpha0_determinism`).
- Exact match of all recorded hyperparameters, steered `eid` lists, and probe train/validation/test pool sizes against the manifest, plus layer equality with the saved linear head where one exists.
- Agreement between recomputed and saved `p_yes`, `next_token_p_yes`, `yes_no_mass`, and cell means to `< 1e-12`, zero degraded cells, and zero spread at `alpha = 0` across all four directions.
