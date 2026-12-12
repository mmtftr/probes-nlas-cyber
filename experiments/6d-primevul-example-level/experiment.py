"""Do probes on the assistant turn detect vulnerable functions on PrimeVul too? (post L185-204)

3c asks this on SVEN and explains the two prompts. `against_scanner` compares each PrimeVul probe's
example-level AUC with the character n-gram scanner's, and `against_answer` compares it with the AUC of
the same model's own answer, P(yes) (docs/METHODS.md, "Paired differences and their family").
"""
from infra import Experiment, Manifest, MODELS, Table, equal, gate, stage
from infra.detectors import assistant_probe, assistant_probe_record, char_scanner, thresholded_answer
from infra.stats import Delta, Family, PairWeights, auc_ci


class PrimeVulExampleLevel(Experiment):
    dataset = "primevul"
    prompts = ("primed", "neutral")
    boot = PairWeights(seed=42, draws=20000, order="sorted pair ids")
    interval_draws = 2000
    family_interval_draws = 10000
    answer_p_draws = 2000
    # Two families of 8: both probes of each of the four models, against the scanner and against the answer.
    scanner_family = Family("every PrimeVul probe against the character scanner", size=8)
    answer_family = Family("every PrimeVul probe against the model's own answer", size=8)

    @stage(writes=("probe_vs_char_scanner.json", "family_intervals_vs_char_scanner.json"))
    def against_scanner(self) -> tuple[Table, Table]:
        test = Manifest.load(self.dataset).eligible().test()
        probe_vs_scanner = Table(key=("model", "prompt"), bootstrap=self.boot, family=self.scanner_family,
                                 draws_used={"ci95": self.interval_draws, "p_raw": self.boot.draws})
        family_intervals = Table(key=("model", "prompt"), bootstrap=self.boot, family=self.scanner_family,
                                 draws_used={"ci95": self.family_interval_draws,
                                             "ci_family": self.family_interval_draws})
        scanner_auc = auc_ci(test.labels, char_scanner(self.dataset).scores.aligned_to(test),
                             pair_ids=test.pair_ids, boot=self.boot)
        for model in MODELS.with_assistant_probe(self.dataset):
            for prompt in self.prompts:
                row = dict(model=model.key, prompt=prompt)
                probe_auc = self.probe_auc(test, model, prompt)
                delta = Delta.of(probe_auc, scanner_auc)  # same pairs and draws: the difference draw by draw
                probe_vs_scanner.add(
                    **row, auc=probe_auc.first(self.interval_draws),
                    char_scanner_auc=scanner_auc.first(self.interval_draws),
                    delta=delta.with_p_value(self.scanner_family, interval_draws=self.interval_draws))
                family_intervals.add(**row, delta=delta.with_family_interval(
                    self.scanner_family, interval_draws=self.family_interval_draws))
        self.family_is_complete(self.scanner_family, probe_vs_scanner)
        return probe_vs_scanner, family_intervals

    @stage(writes=("probe_vs_answer.json", "family_intervals_vs_answer.json"))
    def against_answer(self) -> tuple[Table, Table]:
        test = Manifest.load(self.dataset).eligible().test()
        probe_vs_answer = Table(key=("model", "prompt"), bootstrap=self.boot, family=self.answer_family,
                                draws_used={"ci95": self.interval_draws, "p_raw": self.answer_p_draws})
        family_intervals = Table(key=("model", "prompt"), bootstrap=self.boot, family=self.answer_family,
                                 draws_used={"ci95": self.family_interval_draws,
                                             "ci_family": self.family_interval_draws})
        for model in MODELS.with_assistant_probe(self.dataset):
            answer = thresholded_answer(self.dataset, model).scores.aligned_to(test)
            answer_auc = auc_ci(test.labels, answer, pair_ids=test.pair_ids, boot=self.boot)
            for prompt in self.prompts:
                row = dict(model=model.key, prompt=prompt)
                probe_auc = self.probe_auc(test, model, prompt)
                delta = Delta.of(probe_auc, answer_auc)
                probe_vs_answer.add(
                    **row, auc=probe_auc.first(self.interval_draws),
                    answer_auc=answer_auc.first(self.interval_draws),
                    delta=delta.first(self.answer_p_draws).with_p_value(
                        self.answer_family, interval_draws=self.interval_draws))
                family_intervals.add(**row, delta=delta.with_family_interval(
                    self.answer_family, interval_draws=self.family_interval_draws))
        self.family_is_complete(self.answer_family, probe_vs_answer)
        return probe_vs_answer, family_intervals

    def probe_auc(self, test: Manifest, model, prompt: str):
        """A saved probe's AUC on the test functions with its draws, checked against its training record."""
        scores = assistant_probe(self.dataset, model, prompt).scores.aligned_to(test)
        estimate = auc_ci(test.labels, scores, pair_ids=test.pair_ids, boot=self.boot)
        self.auc_matches_training(f"{model.key}/{prompt}", estimate, model, prompt)
        return estimate

    @gate("each probe's test AUC equals the AUC recorded when it was trained", equal)
    def auc_matches_training(self, which, probe_auc, model, prompt):
        return probe_auc.value, assistant_probe_record(self.dataset, model, prompt)["auc"]

    @gate("the table has one comparison for every member of its family", equal)
    def family_is_complete(self, family, table):
        return len(table.rows), family.size
