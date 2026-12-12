"""Does a probe on the assistant turn detect vulnerable functions? (post L107-109)

The model is shown a whole function with one of two prompts: "primed" asks whether the code is vulnerable,
"neutral" asks what the model thinks of it. A linear probe reads one hidden state per function: the one at
the last token of the prompt, where the model is about to answer. `fit_probes` fits the probes from the
extracted hidden states (and checks consistency if a saved probe already exists). `compare` reads the
fitted probes' test scores: each probe's example-level AUC against the character n-gram scanner's
(docs/METHODS.md, "Paired differences and their family"), and its AUC within each language.
"""
from infra import Experiment, Manifest, MODELS, Table, equal, gate, paths, stage
from infra.detectors import assistant_probe, char_scanner
from infra.example_probes import HiddenStates, LinearProbe, ProbeFitting
from infra.stats import Delta, Family, PairWeights, auc_ci


class AssistantTurnProbe(Experiment):
    dataset = "sven"
    prompts = ("primed", "neutral")
    # How a probe is fitted (docs/METHODS.md, "Probes on the assistant turn").
    fitting = ProbeFitting(
        layers_each_side=2,  # used when searching around a specified layer; None sweeps all layers
        C_candidates=(0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0),  # the best validation AUC wins
        max_iterations=1000,
        folds=5, fold_seed=42,  # for the out-of-fold scores of the fixed training functions, ...
        threshold_quantile=0.99)  # ... whose 99% quantile is the probe's threshold (3d uses it)
    boot = PairWeights(seed=42, draws=20000, order="sorted pair ids")
    interval_draws = 2000
    family_interval_draws = 10000
    # One family with 3b: the 12 probes here and the 6 answers there, each against the character scanner.
    family = Family("every probe of 3c and every answer of 3b against the character scanner", size=18)

    @stage(writes="probe_selection.json")
    def fit_probes(self) -> Table:
        """Fit every probe from extracted assistant-turn hidden states; verify refit consistency if a saved
        probe already exists, otherwise save the fitted probe to store/assistant/."""
        functions = Manifest.load(self.dataset).eligible()
        test = functions.test()
        table = Table(key=("model", "prompt"), fitting=self.fitting)
        for model in MODELS.with_assistant_probe(self.dataset):
            for prompt in self.prompts:
                fit = self.fitting.fit(HiddenStates.load(self.dataset, model, prompt), functions)
                probe_path = paths.assistant_probe_scores(self.dataset, model, prompt)
                if probe_path.exists():
                    self.refit_gives_the_saved_probe(f"{model.key}/{prompt}", fit.probe,
                                                     LinearProbe.load(self.dataset, model, prompt))
                else:
                    fit.probe.save(probe_path, layer=fit.layer, C=fit.C, labels=test.labels)
                table.add(model=model.key, prompt=prompt, layer=fit.layer, C=fit.C,
                          validation_auc=fit.validation_auc, trials=fit.trials)
        return table

    @stage(writes=("probe_vs_char_scanner.json", "auc_by_language.json", "family_intervals.json"))
    def compare(self) -> tuple[Table, Table, Table]:
        test = Manifest.load(self.dataset).eligible().test()
        labels, pair_ids = test.labels, test.pair_ids
        probe_vs_scanner = Table(key=("model", "prompt"), bootstrap=self.boot, family=self.family,
                                 draws_used={"ci95": self.interval_draws, "p_raw": self.boot.draws})
        by_language = Table(key=("model", "prompt", "language"), bootstrap=self.boot,
                            draws_used={"ci95": self.interval_draws})
        family_intervals = Table(key=("model", "prompt"), bootstrap=self.boot, family=self.family,
                                 draws_used={"ci95": self.family_interval_draws,
                                             "ci_family": self.family_interval_draws})
        scanner_auc = auc_ci(labels, char_scanner(self.dataset).scores.aligned_to(test), pair_ids=pair_ids,
                             boot=self.boot)
        for model in MODELS.with_assistant_probe(self.dataset):
            for prompt in self.prompts:
                row = dict(model=model.key, prompt=prompt)
                scores = assistant_probe(self.dataset, model, prompt).scores.aligned_to(test)
                probe_auc = auc_ci(labels, scores, pair_ids=pair_ids, boot=self.boot)
                delta = Delta.of(probe_auc, scanner_auc)  # same pairs and draws: the difference draw by draw
                probe_vs_scanner.add(
                    **row, auc=probe_auc.first(self.interval_draws),
                    char_scanner_auc=scanner_auc.first(self.interval_draws),
                    delta=delta.with_p_value(self.family, interval_draws=self.interval_draws))
                family_intervals.add(**row, delta=delta.with_family_interval(
                    self.family, interval_draws=self.family_interval_draws))
                for language, mask in test.each_language():
                    within = auc_ci(labels[mask], scores[mask], pair_ids=pair_ids[mask], boot=self.boot)
                    by_language.add(**row, language=language, auc=within.first(self.interval_draws))
        self.family_is_complete(self.family, probe_vs_scanner)
        return probe_vs_scanner, by_language, family_intervals

    @gate("a probe fitted again matches the saved probe, bit for bit: its test scores, threshold, "
          "out-of-fold scores, weights and scaler", equal)
    def refit_gives_the_saved_probe(self, which, refit, saved):
        return refit.fingerprints(), saved.fingerprints()

    @gate("the family is the probes of this table and the answers of 3b", equal)
    def family_is_complete(self, family, table):
        return len(table.rows) + len(MODELS.with_verbalized_answer(self.dataset)), family.size
