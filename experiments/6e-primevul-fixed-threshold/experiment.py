"""The model's own answer at a threshold fixed in advance, on PrimeVul (post L206-208)

One threshold is fixed per model: the value that at most 1% of the training negatives' P(yes) exceed.
On the test set: what share of vulnerable functions does that threshold flag (TPR), what share of fixed
ones (FPR)? Overall, in C/C++ (every PrimeVul function) and for eight CWEs. 3d has the same for the
probes and the character scanner, with 2,000 draws and every CWE.
The second stage compares each probe's pooled TPR with the character scanner's on the same test pairs.
"""
from infra import Experiment, Manifest, MODELS, Table, close, equal, gate, stage
from infra.detectors import assistant_probe, char_scanner, thresholded_answer, thresholded_answer_record
from infra.stats import Delta, PairWeights, at_quantile, exceeds, rate_ci


class PrimeVulFixedThreshold(Experiment):
    dataset = "primevul"
    prompts = ("primed", "neutral")  # of the probes on the assistant turn
    quantile = 0.99
    cwes = ("CWE-119", "CWE-120", "CWE-122", "CWE-125", "CWE-190", "CWE-416", "CWE-476", "CWE-787")  # as ran
    boot = PairWeights(seed=42, draws=10000, order="sorted pair ids")  # 3d draws 2,000 times

    @stage(writes="operating_points.json")
    def analyze(self) -> Table:
        functions = Manifest.load(self.dataset).eligible()
        test, train_negatives = functions.test(), functions.train().where(label=0)
        table = Table(key=("dataset", "model", "head", "slice"), bootstrap=self.boot)
        self.slices_are_balanced(self.dataset, test)  # so every TPR and FPR below has functions to count
        for model in MODELS.with_thresholded_answer(self.dataset):
            detector = thresholded_answer(self.dataset, model)
            self.threshold_is_training_quantile(detector, train_negatives)
            flagged = exceeds(detector.scores.aligned_to(test), detector.threshold)
            for name, mask in test.pooled_and_each_language_and_cwe(cwes=self.cwes):
                vulnerable, pair_ids = test.labels[mask] == 1, test.pair_ids[mask]
                tpr = rate_ci(flagged[mask], among=vulnerable, pair_ids=pair_ids, boot=self.boot)
                fpr = rate_ci(flagged[mask], among=~vulnerable, pair_ids=pair_ids, boot=self.boot)
                if name == "pooled":
                    self.pooled_rates_match_record(model, tpr, fpr)
                table.add(dataset=self.dataset, model=model.key, head=detector.head, slice=name,
                          threshold=detector.threshold, pairs=len(set(pair_ids)), tpr=tpr, fpr=fpr)
        return table

    @stage(writes="probe_minus_char_tpr.json")
    def probes_against_char_scanner(self) -> Table:
        """Each probe on the assistant turn against the character scanner, each at its own saved threshold:
        the TPR and FPR over all test functions, and the difference of the two TPRs over the same draws."""
        functions = Manifest.load(self.dataset).eligible()
        test, train_negatives = functions.test(), functions.train().where(label=0)
        table = Table(key=("dataset", "model", "prompt"), bootstrap=self.boot)
        scanner = char_scanner(self.dataset)
        self.threshold_is_training_quantile(scanner, train_negatives)
        char_tpr, char_fpr = self.rates(scanner, test)
        for model in MODELS.with_assistant_probe(self.dataset):
            for prompt in self.prompts:
                probe = assistant_probe(self.dataset, model, prompt)
                self.threshold_is_training_quantile(probe, train_negatives)
                tpr, fpr = self.rates(probe, test)
                table.add(dataset=self.dataset, model=model.key, prompt=prompt, tpr=tpr, fpr=fpr,
                          char_tpr=char_tpr, char_fpr=char_fpr, threshold=probe.threshold,
                          char_threshold=scanner.threshold, delta=Delta.of(tpr, char_tpr).with_interval())
        return table

    def rates(self, detector, test):
        """The TPR and FPR of a detector at its saved threshold: the share of the vulnerable test functions,
        and of the fixed ones, whose score is above it."""
        flagged = exceeds(detector.scores.aligned_to(test), detector.threshold)
        vulnerable = test.labels == 1
        return (rate_ci(flagged, among=vulnerable, pair_ids=test.pair_ids, boot=self.boot),
                rate_ci(flagged, among=~vulnerable, pair_ids=test.pair_ids, boot=self.boot))

    @gate("the saved threshold is the 99% quantile of the scores saved for the training negatives", equal)
    def threshold_is_training_quantile(self, detector, train_negatives):
        return at_quantile(detector.out_of_fold.of(train_negatives), self.quantile), detector.threshold

    @gate("every slice holds as many vulnerable functions as fixed ones", equal)
    def slices_are_balanced(self, dataset, test):
        counts = [(int((test.labels[mask] == 1).sum()), int((test.labels[mask] == 0).sum()))
                  for _, mask in test.pooled_and_each_language_and_cwe(cwes=self.cwes)]
        return [vulnerable for vulnerable, _ in counts], [fixed for _, fixed in counts]

    @gate("the pooled TPR and FPR match the verbalized extraction record", close(1e-10))
    def pooled_rates_match_record(self, model, tpr, fpr):
        record = thresholded_answer_record(self.dataset, model)
        return (tpr.value, fpr.value), (record["tpr"], record["fpr"])
