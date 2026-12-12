"""Can the model simply be asked? (post L103-105)

Each chat model is shown a function and asked whether it is vulnerable; P(yes) is the probability that it
answers yes, read in one forward pass. How well does P(yes) rank the test functions:
against the character n-gram scanner and within each language (`against_scanner`; docs/METHODS.md, "Paired
differences and their family"), and against the two simple ways to score a function with the model's token
probe, its highest token score and its score at the last token (`against_token_probe`; 2c has those two
alone)?
"""
from infra import Experiment, Head, Manifest, MODELS, Table, TokenTable, equal, gate, paths, stage
from infra.detectors import char_scanner, verbalized_answers
from infra.stats import Delta, Family, PairWeights, auc_ci


class Verbalization(Experiment):
    dataset = "sven"
    # As 3c: every AUC drawn once, 20,000 times; p-values from all the draws, intervals from the first 2,000
    # (answer_vs_char_scanner.json and auc_by_language.json) and the first 10,000 (family_intervals.json).
    boot = PairWeights(seed=42, draws=20000, order="sorted pair ids")
    interval_draws = 2000
    family_interval_draws = 10000
    # One family with 3c: the 6 answers here and the 12 probes there, each against the character scanner.
    family = Family("every probe of 3c and every answer of 3b against the character scanner", size=18)
    # The comparisons with the token probe were run later, by a script of their own: another seed, 10,000
    # draws, the Mann-Whitney AUC as the point, and no family.
    token_probe_boot = PairWeights(seed=20261119, draws=10000, order="sorted pair ids")
    contrasts = (("max_token", "p_yes"), ("max_token", "last_token"), ("p_yes", "last_token"))  # a minus b

    @stage(writes=("answer_vs_char_scanner.json", "family_intervals.json", "auc_by_language.json"))
    def against_scanner(self) -> tuple[Table, Table, Table]:
        test = Manifest.load(self.dataset).eligible().test()
        labels, pair_ids = test.labels, test.pair_ids
        answer_vs_scanner = Table(key=("model",), bootstrap=self.boot, family=self.family,
                                  draws_used={"ci95": self.interval_draws, "p_raw": self.boot.draws})
        family_intervals = Table(key=("model",), bootstrap=self.boot, family=self.family,
                                 draws_used={"ci95": self.family_interval_draws,
                                             "ci_family": self.family_interval_draws})
        by_language = Table(key=("model", "language"), bootstrap=self.boot,
                            draws_used={"ci95": self.interval_draws})
        scanner_auc = auc_ci(labels, char_scanner(self.dataset).scores.aligned_to(test), pair_ids=pair_ids,
                             boot=self.boot)
        for model in MODELS.with_verbalized_answer(self.dataset):
            p_yes = verbalized_answers(self.dataset, model).only(test).scores
            answer_auc = auc_ci(labels, p_yes, pair_ids=pair_ids, boot=self.boot)
            delta = Delta.of(answer_auc, scanner_auc)  # same pairs and draws: the difference draw by draw
            answer_vs_scanner.add(model=model.key, auc=answer_auc.first(self.interval_draws),
                                  char_scanner_auc=scanner_auc.first(self.interval_draws),
                                  delta=delta.with_p_value(self.family, interval_draws=self.interval_draws))
            family_intervals.add(model=model.key, delta=delta.with_family_interval(
                self.family, interval_draws=self.family_interval_draws))
            for language, mask in test.each_language():
                within = auc_ci(labels[mask], p_yes[mask], pair_ids=pair_ids[mask], boot=self.boot)
                by_language.add(model=model.key, language=language, auc=within.first(self.interval_draws))
        self.family_is_complete(self.family, answer_vs_scanner)
        return answer_vs_scanner, family_intervals, by_language

    @stage(writes="readout_contrasts.json")
    def against_token_probe(self) -> Table:
        test = Manifest.load(self.dataset).eligible().test()
        table = Table(key=("model", "a", "b"), bootstrap=self.token_probe_boot, point="mann-whitney")
        for model in MODELS.with_verbalized_answer(self.dataset):
            tokens = TokenTable.load(self.dataset, model.tokenizer_family).test()
            token_scores = Head(self.dataset, model, "linear").test_scores()
            scores = {"max_token": token_scores.max_per_function(tokens, test),
                      "last_token": token_scores.last_per_function(tokens, test),
                      "p_yes": verbalized_answers(self.dataset, model).only(test).scores}
            aucs = {name: auc_ci(test.labels, values, pair_ids=test.pair_ids, boot=self.token_probe_boot,
                                 point="mann-whitney") for name, values in scores.items()}
            for a, b in self.contrasts:
                table.add(model=model.key, a=a, b=b, a_auc=aucs[a].value, b_auc=aucs[b].value,
                          delta=Delta.of(aucs[a], aucs[b]).with_unadjusted_tests())
        return table

    @gate("the family is the answers of this table and the probes of 3c", equal)
    def family_is_complete(self, family, table):
        probes = paths.experiment("3c-assistant-turn-probe") / "results/probe_vs_char_scanner.json"
        return len(table.rows) + len(Table.load(probes).rows), family.size
