"""Detection at a threshold that allows 1% false positives (post L111-116; PrimeVul L206-208).

Every example-level score gets one threshold, fixed on training negatives: the value that at most 1% of
them exceed. On the test set: what share of vulnerable functions is flagged (TPR), what share of fixed
ones (FPR)? Overall, per language and per CWE. The scores come from 1a (token probes), 3b (the model's own
answer), 3c and 6d (probes on the assistant turn) and 4c (the character scanner).
"""
from infra import Experiment, Head, Manifest, MODELS, Table, TokenTable, close, equal, gate, stage
from infra.detectors import Detector, assistant_probe, char_scanner, max_pooled, verbalized_answers
from infra.stats import PairWeights, at_quantile, exceeds, rate_ci


class TprAt1PctFpr(Experiment):
    datasets = ("sven", "primevul")
    kinds = ("linear", "mlp")
    prompts = ("neutral", "primed")
    quantile = 0.99  # of the training negatives' scores: at most 1% of them lie above the threshold
    boot = PairWeights(seed=42, draws=2000, order="sorted pair ids")

    @stage(writes="operating_points.json")
    def analyze(self) -> Table:
        table = Table(key=("dataset", "model", "head", "slice"), bootstrap=self.boot)
        for dataset in self.datasets:
            functions = Manifest.load(dataset).eligible()
            test, train_negatives = functions.test(), functions.train().where(label=0)
            self.slices_are_balanced(dataset, test)   # so every TPR and FPR below has functions to count
            for detector in self.detectors(dataset, test, train_negatives):
                flagged = exceeds(detector.scores.aligned_to(test), detector.threshold)
                for name, mask in test.pooled_and_each_language_and_cwe():
                    vulnerable, pair_ids = test.labels[mask] == 1, test.pair_ids[mask]
                    table.add(dataset=dataset, model=detector.model, head=detector.head, slice=name,
                              threshold=detector.threshold, pairs=len(set(pair_ids)),
                              tpr=rate_ci(flagged[mask], among=vulnerable, pair_ids=pair_ids, boot=self.boot),
                              fpr=rate_ci(flagged[mask], among=~vulnerable, pair_ids=pair_ids, boot=self.boot))
        return table

    def detectors(self, dataset: str, test: Manifest, train_negatives: Manifest):
        """Every example-level score of the post on this dataset, each with its threshold."""
        # Fitted elsewhere and saved with a threshold and the out-of-fold scores it was taken from:
        # the character n-gram scanner and the probes on the assistant turn ...
        saved = [char_scanner(dataset)]
        saved += [assistant_probe(dataset, model, prompt)
                  for model in MODELS.with_assistant_probe(dataset) for prompt in self.prompts]
        for detector in saved:
            self.threshold_is_training_quantile(detector, train_negatives)
            yield detector
        # ... and the token probes, where a function's score is its highest token score.
        for model in MODELS.with_token_probe(dataset):
            tokens = TokenTable.load(dataset, model.tokenizer_family).test()
            for kind in self.kinds:
                head = Head(dataset, model, kind)
                detector = max_pooled(head, tokens, test)
                self.threshold_is_training_quantile(detector, train_negatives)
                self.rates_match_training(head, detector, test)
                yield detector
        # The model's own answer. P(yes) is not fitted, so its threshold is taken here, from the P(yes) of
        # all training negatives.
        for model in MODELS.with_verbalized_answer(dataset):
            answers = verbalized_answers(dataset, model)
            threshold = at_quantile(answers.only(train_negatives).scores, self.quantile)
            yield Detector(dataset, model.key, "verbalized_p_yes", answers.only(test), threshold)

    @gate("every slice holds as many vulnerable functions as fixed ones", equal)
    def slices_are_balanced(self, dataset, test):
        counts = [(int((test.labels[mask] == 1).sum()), int((test.labels[mask] == 0).sum()))
                  for _, mask in test.pooled_and_each_language_and_cwe()]
        return [vulnerable for vulnerable, _ in counts], [fixed for _, fixed in counts]

    @gate("the saved threshold is the 99% quantile of the out-of-fold scores saved for the training negatives",
          equal)
    def threshold_is_training_quantile(self, detector, train_negatives):
        return at_quantile(detector.out_of_fold.of(train_negatives), self.quantile), detector.threshold

    @gate("the saved token scores give the test TPR and FPR recorded when the head was trained", close(1e-10))
    def rates_match_training(self, head, detector, test):
        flagged = exceeds(detector.scores.aligned_to(test), detector.threshold)
        recorded = head.training_record()["test_function_detection"]
        return ((float(flagged[test.labels == 1].mean()), float(flagged[test.labels == 0].mean())),
                (recorded["tpr"], recorded["fpr"]))
