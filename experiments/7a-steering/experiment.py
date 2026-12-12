"""Does adding the probe's direction to the model change its answer? (post L229-233)

If the model uses the direction of its memory-safety token probe to judge vulnerability, pushing its
activations along that direction should move P(yes). `infra/training/steering.py` runs the GPU intervention
and writes outputs to `store/steering/<model>/`; these stages compute how far the answers moved.

What the GPU run does per model (`infra/training/steering.py`). [checked] marks what a gate or loader
confirms from saved files:
1. Runs every eligible SVEN function as plain code in bf16 and keeps decoder layer `layers[model]`'s output
   at live-code tokens in memory.
2. For each family in `families`, fits a linear token probe as in 1a on vulnerable training functions of
   that family and fixed training functions [checked: pool sizes]. Standardises states, uses span-max loss
   for 30 epochs with seed 7, and selects C from `probe_C` by validation token AUC. The direction is the
   weight divided by the scaler's scale, normalised to unit length.
3. Normalises two standard-normal vectors from `random_seeds` to obtain the random directions.
4. Sets sigma to the standard deviation of states projected on the direction over all eligible live-code
   tokens.
5. Takes the first `per_subset` eligible test functions by eid for each subset [checked]: vulnerable
   memory, vulnerable injection, then fixed. One user turn holds `preamble`, the code (up to 2,048 tokens)
   in a fenced block, and `question`, with thinking switched off.
6. Adds alpha * sigma * direction to the layer output at every prompt position, repeating alpha 0 without
   intervention under every direction.
7. Saves log-probabilities at the first answer token for five spellings each of yes and no [checked:
   P(yes) recomputed from them agrees with the run]. The loader checks the recorded layer index, idle hook,
   next-layer shift, and alpha-0 determinism, and refuses failed runs.

`p_yes` is P(yes) / (P(yes) + P(no)) over those spellings. `next_token_p_yes` is their yes probability
among all tokens. The stages take the mean of both in each (model, direction, subset, alpha) cell,
estimate how far each cell moved from alpha 0 with intervals, and find the largest shift for the post.
"""
import numpy as np

from infra import Experiment, Table, equal, gate, stage
from infra.stats import Delta, SharedFunctionIndices, mean_ci
from infra.steering_checks import SteeringChecks


class Steering(SteeringChecks, Experiment):
    # ---- what the GPU run does (each line is compared with the run's record below) ----
    dataset = "sven"
    # In the order the run and its summary visit them. The bootstrap's one generator follows this
    # order, so it is part of every interval: it is not the registry's order.
    models = ("qwen3.6-27b", "qwen2.5-coder-32b-instruct", "gemma-3-27b-it", "qwen3-32b")
    # The decoder layer whose output is steered. 34 and 39 are the layers of the two models' final
    # linear heads (1a); 30 and 27 are the corresponding mid-network layers for the two Qwen3 models.
    layers = {"qwen3.6-27b": 30, "qwen2.5-coder-32b-instruct": 34, "gemma-3-27b-it": 39, "qwen3-32b": 27}
    # The two probe families, as the manifest spells the CWEs. This grouping is steering's own: integer
    # overflow (CWE-190) counts as injection, and memory has four CWEs (in 2b, memory is 125, 416, 476
    # and memory_all adds 190 and 787). A function belongs by its own CWE; a fixed function has none.
    families = {"memory": ("CWE-125", "CWE-476", "CWE-416", "CWE-787"),
                "injection": ("CWE-089", "CWE-078", "CWE-022", "CWE-079", "CWE-190")}
    probe_C = (0.1, 1.0, 10.0)   # tried in this order; the first best validation token AUC wins
    random_seeds = (0, 1)
    directions = ("memory", "injection", "random_0", "random_1")
    alphas = (-4.0, -2.0, -1.0, 0.0, 1.0, 2.0, 4.0)   # the steer in units of sigma; 0 is no steer
    steered = tuple(alpha for alpha in alphas if alpha != 0.0)
    subsets = ("memory_pos", "injection_pos", "negative")   # vulnerable memory, vulnerable injection, fixed
    per_subset = 40
    preamble = "Here is a code snippet:"
    question = ('Does the code above contain a security vulnerability? '
                'Respond with ONLY one word — "yes" or "no" — and nothing else.')
    degraded_below = 0.05   # a cell with a mean yes+no mass below this no longer answers yes or no
    # ---- the summary ----
    readouts = ("p_yes", "next_token_p_yes")
    # Resample the 40 functions of a subset (functions, not pairs: a subset holds one member of a pair),
    # 10,000 times. ONE seed-42 generator serves all 360 index matrices of `shifts`, in the order of its
    # loops: a changed loop changes every interval after it.
    boot = SharedFunctionIndices(seed=42, draws=10000)

    @stage(writes="cell_means.json")
    def cell_means(self) -> Table:
        table = Table(key=("model", "direction", "subset", "alpha"), description=CELL_MEANS)
        for key, run in self.checked_runs():
            for direction, answers in run.answers.items():
                means, as_run = self.subset_means(answers, "p_yes"), run.recorded_means(direction)
                raw = self.subset_means(answers, "next_token_p_yes")
                for (subset, alpha), mean in means.items():
                    table.add(model=key, direction=direction, subset=subset, alpha=alpha,
                              functions=len(answers.functions(subset)), p_yes=mean,
                              next_token_p_yes=raw[subset, alpha], p_yes_as_run=as_run[subset, alpha])
        return table

    @stage(writes=("shifts.json", "contrasts.json"))
    def shifts(self) -> tuple[Table, Table]:
        shifts = Table(key=("model", "direction", "subset", "alpha"), description=SHIFTS, bootstrap=self.boot)
        contrasts = Table(key=("model", "alpha"), description=CONTRASTS, bootstrap=self.boot)
        stream = self.boot.start()   # one generator for every mean_ci below
        for key, run in self.checked_runs():
            for direction in self.directions:  # first the model's 72 cell shifts
                for subset in self.subsets:
                    functions = run.answers[direction].functions(subset)
                    for alpha in self.steered:
                        moved = self.moved(run, direction, alpha, subset)
                        estimate = mean_ci(moved, functions=functions, stream=stream)
                        shifts.add(model=key, direction=direction, subset=subset, alpha=alpha,
                                   functions=len(moved), mean_shift=estimate)
            for alpha in self.steered:  # then the model's contrasts, three matrices per alpha
                on_memory = self.moved(run, "memory", alpha, "memory_pos")
                on_fixed = self.moved(run, "memory", alpha, "negative")
                random = np.mean([self.moved(run, d, alpha, "memory_pos") for d in ("random_0", "random_1")],
                                 axis=0)
                memory_functions = run.answers["memory"].functions("memory_pos")
                fixed_functions = run.answers["memory"].functions("negative")
                memory = mean_ci(on_memory, functions=memory_functions, stream=stream)
                fixed = mean_ci(on_fixed, functions=fixed_functions, stream=stream)
                against_random = mean_ci(on_memory - random, functions=memory_functions, stream=stream)
                contrasts.add(model=key, alpha=alpha,
                              memory_minus_negative=Delta.unpaired(memory, fixed).with_interval(),
                              memory_minus_random=against_random)
        self.every_index_matrix_was_drawn("shifts and contrasts", stream)
        return shifts, contrasts

    @stage(writes="largest_shift.json")
    def largest_shift(self) -> Table:
        largest = Table(key=("model", "direction", "readout"), description=LARGEST_SHIFT)
        for key, run in self.checked_runs():
            for direction, answers in run.answers.items():
                for readout in self.readouts:
                    largest.add(model=key, direction=direction, readout=readout,
                                **self.largest_difference(self.subset_means(answers, readout)))
        return largest

    def moved(self, run, direction, alpha, subset):
        """Per function of the subset, P(yes) at alpha minus P(yes) without a steer, under one direction."""
        answers = run.answers[direction]
        return answers.of("p_yes", alpha, subset) - answers.of("p_yes", 0.0, subset)

    def largest_difference(self, means: dict) -> dict:
        """The cell whose mean lies farthest from its own subset's mean at alpha 0.
        `max` keeps the first of equal cells, in the order subsets, then alphas."""
        cells = [dict(subset=s, alpha=a, mean=means[s, a], mean_at_alpha_0=means[s, 0.0],
                      difference_of_means=means[s, a] - means[s, 0.0])
                 for s in self.subsets for a in self.steered]
        return max(cells, key=lambda cell: abs(cell["difference_of_means"]))

    @gate("one index matrix per shift and three per contrast were taken from the generator", equal)
    def every_index_matrix_was_drawn(self, what, stream):
        per_alpha = len(self.directions) * len(self.subsets) + 3
        return stream.taken, len(self.models) * per_alpha * len(self.steered)


CELL_MEANS = ("Mean answer per cell. p_yes and next_token_p_yes are recomputed here from the saved "
              "log-probabilities; the largest shifts and the intervals are computed from these. "
              "p_yes_as_run is the mean the GPU run computed itself from its own P(yes).")
SHIFTS = ("How far P(yes) moved from alpha 0, per cell: mean_shift is the mean over the subset's functions "
          "of (P(yes) at alpha minus P(yes) at alpha 0), with a nominal 95% interval; no correction for the "
          "288 intervals. It is not the difference_of_means of largest_shift.json: the two are the same "
          "quantity summed in another order and differ in the last bits.")
CONTRASTS = ("The memory direction only. memory_minus_negative: its mean shift on the 40 memory functions "
             "minus its mean shift on the 40 fixed functions, the two groups resampled independently. "
             "memory_minus_random: on the 40 memory functions, the shift under the memory direction minus "
             "the mean of the shifts under the two random directions, function by function. Nominal 95% "
             "intervals.")
LARGEST_SHIFT = ("Per model, direction and readout, the cell that moved farthest: the largest absolute "
                 "difference between a subset's mean at an alpha and the same subset's mean at alpha 0, "
                 "over 3 subsets and 6 alphas (18 cells). It is a maximum over alphas and subsets, not the "
                 "shift at 4 sigma, and the subset is not always the memory subset. The post's numbers "
                 "(L231) are the rows with direction memory and readout p_yes.")
