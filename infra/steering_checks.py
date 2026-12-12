"""Checks made on the saved GPU run before any steering summary uses its answers."""
import numpy as np

from infra import Head, Manifest, MODELS, close, equal, gate
from infra.steering import SteeringRun


class SteeringChecks:
    """The gates shared by the three stages of the steering experiment."""

    def checked_runs(self):
        """Load and check each model before yielding it, including when a stage runs by itself."""
        functions = Manifest.load(self.dataset).eligible()
        steered = self.steered_functions(functions.test())
        for key in self.models:
            model = MODELS[key]
            run = SteeringRun.load(model, self.directions, self.subsets)
            self.settings_are_the_runs(model, run)
            self.steered_functions_are_the_first_by_eid(model, run, steered)
            self.probe_pools_are_the_manifests(model, run, functions)
            if model in MODELS.with_token_probe(self.dataset):
                self.layer_is_the_final_heads(model)
            self.unsteered_is_the_same_under_every_direction(model, run)
            for direction in self.directions:
                answers, name = run.answers[direction], f"{key}/{direction}"
                means, as_run = self.subset_means(answers, "p_yes"), run.recorded_means(direction)
                self.answers_are_reproduced(name, answers)
                self.no_cell_is_degraded(name, self.subset_means(answers, "yes_no_mass"),
                                         run.recorded_degraded(direction))
                self.means_are_the_runs(name, means, as_run)
            yield key, run

    def subset_means(self, answers, readout):
        """(subset, alpha) -> the mean of one readout over the subset's functions."""
        return {(s, a): float(answers.of(readout, a, s).mean()) for s in self.subsets for a in self.alphas}

    def steered_functions(self, test):
        groups = {"memory_pos": test.where(label=1).with_own_cwe(self.families["memory"]),
                  "injection_pos": test.where(label=1).with_own_cwe(self.families["injection"]),
                  "negative": test.where(label=0)}
        return {s: rows.first_by_eid(self.per_subset) for s, rows in groups.items()}

    @gate("the settings at the top are the ones the run recorded", equal)
    def settings_are_the_runs(self, model, run):
        r, d = run.record, run.record["directions"]
        expected = dict(layer=self.layers[model.key], alphas=self.alphas, preamble=self.preamble,
                        question=self.question, degraded_below=self.degraded_below, families=self.families,
                        probe_C=dict.fromkeys(self.families, self.probe_C), random_seeds=self.random_seeds,
                        directions=self.directions, n_per_subset=dict.fromkeys(self.subsets, self.per_subset))
        recorded = dict(layer=r["layer"], alphas=tuple(r["alpha_grid"]), preamble=r["preamble"],
                        question=r["question"], degraded_below=r["degrade_thresh"],
                        families={f: tuple(d[f]["cwes"]) for f in self.families},
                        probe_C={f: tuple(t["C"] for t in d[f]["trials"]) for f in self.families},
                        random_seeds=tuple(d[n]["seed"] for n in ("random_0", "random_1")),
                        directions=tuple(r["by_direction"]), n_per_subset=r["n_per_subset"])
        return expected, recorded

    @gate("the steered functions are the first per_subset eligible test functions of each subset, by eid",
          equal)
    def steered_functions_are_the_first_by_eid(self, model, run, steered):
        return {s: [row["eid"] for row in rows] for s, rows in steered.items()}, run.record["subset_eids"]

    @gate("each probe was trained, selected and tested on as many vulnerable and fixed functions as "
          "the manifest gives its family", equal)
    def probe_pools_are_the_manifests(self, model, run, functions):
        fields = [f"{s}_{label}_functions" for s in ("train", "val", "test") for label in ("pos", "neg")]
        return ({f: self.probe_pool_sizes(functions, f) for f in self.families},
                {f: [run.record["directions"][f]["counts"][k] for k in fields] for f in self.families})

    def probe_pool_sizes(self, functions, family):
        cwes = self.families[family]
        train = functions.train().where(token_training=True)
        val = functions.where(split="validation")
        test = functions.test().where(token_eval=True)
        return [len(train.where(label=1).with_own_cwe(cwes)), len(train.where(label=0)),
                len(val.where(label=1, token_validation=True).with_own_cwe(cwes)), len(val.where(label=0)),
                len(test.where(label=1).with_own_cwe(cwes)), len(test.where(label=0))]

    @gate("a model with a final linear head is steered at that head's layer", equal)
    def layer_is_the_final_heads(self, model):
        head = Head(self.dataset, model, "linear")
        return head.training_record()["config"]["layer"], self.layers[model.key]

    @gate("P(yes), next-token P(yes) and the yes+no mass recomputed from the saved log-probabilities "
          "are the run's own to less than 1e-12", close(1e-12))
    def answers_are_reproduced(self, name, answers):
        return answers.differences_from_saved(), (0.0, 0.0, 0.0)

    @gate("in every cell the mean yes+no mass is at least degraded_below, as the run recorded", equal)
    def no_cell_is_degraded(self, name, mass_means, recorded):
        return [mass < self.degraded_below for mass in mass_means.values()], [recorded[k] for k in mass_means]

    @gate("the mean P(yes) of every cell is the one the run recorded, to less than 1e-12", close(1e-12))
    def means_are_the_runs(self, name, means, as_run):
        return max(abs(value - as_run[k]) for k, value in means.items()), 0.0

    @gate("at alpha 0 the run's P(yes) is the same under all four directions", equal)
    def unsteered_is_the_same_under_every_direction(self, model, run):
        rows = [run.answers[d].of("saved_p_yes", 0.0) for d in self.directions]
        recorded = run.checks["alpha0_determinism"]["max_abs_diff_across_directions"]
        spread = float(max(np.max(np.abs(row - rows[0])) for row in rows))
        return (spread, recorded), (0.0, 0.0)
