"""With one threshold per probe, fixed on training tokens, which vulnerable functions does every probe
catch, which do they all miss, and where do false alarms fall (post L118-124)? A token is flagged when
its score reaches the threshold. Any flagged token flags its function. A probe catches a vulnerable
function if it flags a vulnerable token. A span is a maximal run of flagged tokens with consecutive
tokenizer indices. A span wholly outside the diff contains no vulnerable token.
"""
from dataclasses import dataclass

from infra import Experiment, Head, Manifest, MODELS, Table, TokenTable, close, equal, gate, stage
from infra.experiment import fingerprint
from infra.stats import PairWeights, count_ci, f1_maximizing, ratio_ci, reaches
from infra.tokens import overlapping, runs
import numpy as np
from sklearn.metrics import precision_recall_curve


@dataclass(frozen=True)
class Errors:
    threshold: float
    train_f1: float
    train_tokens: int
    train_positive_tokens: int
    functions: list[dict]
    spans: list[dict]

    def summary(self, boot):
        pairs = np.array([row["pair_id"] for row in self.functions])
        columns = {k: np.array([row[k] for row in self.functions]) for k in self.functions[0]
                   if k not in ("eid", "pair_id", "label", "predicted", "max_score")}
        counts = {k: count_ci(values, pair_ids=pairs, boot=boot) for k, values in columns.items()}
        metrics = {}
        for level in ("token", "function"):
            tp, fp, fn = (columns[f"{level}_{k}"] for k in ("tp", "fp", "fn"))
            for name, num, den in (("precision", tp, tp + fp), ("recall", tp, tp + fn),
                                   ("f1", 2 * tp, 2 * tp + fp + fn)):
                metrics[f"{level}_{name}"] = ratio_ci(num, den, pair_ids=pairs, boot=boot)
        return dict(threshold=self.threshold, train_f1=self.train_f1, train_tokens=self.train_tokens,
                    train_positive_tokens=self.train_positive_tokens, pairs=len(set(pairs)),
                    counts=counts, metrics=metrics)


def function_errors(row, tokens, threshold, run_counts=None):
    y, score, index = tokens.labels, tokens.scores, tokens.token_index
    pred = reaches(score, threshold)
    tp, fp = pred & y, pred & ~y
    label, positive = bool(row["label"]), bool(pred.any())
    flagged, fp_only = runs(pred, index), runs(fp, index)
    if run_counts is not None:  # include flagged runs that overlap the diff and aren't written
        run_counts[row["eid"]] = (sum(map(len, fp_only)), sum(map(len, flagged)), int(pred.sum()))
    outside = [g for g in flagged if not y[g].any()]
    hit_at_max = y[score == score.max()].any()
    member = dict(eid=row["eid"], pair_id=row["pair_id"], label=int(label))
    record = dict(**member, predicted=int(positive), max_score=float(score.max()),
                  # Tokens
                  tokens=len(y),
                  positive_tokens=int(y.sum()),
                  negative_tokens=int((~y).sum()),
                  token_tp=int(tp.sum()),
                  token_fp=int(fp.sum()),
                  token_fn=int((~pred & y).sum()),
                  token_tn=int((~pred & ~y).sum()),
                  # The function's outcome
                  functions=1,
                  function_tp=int(positive and label),
                  function_fp=int(positive and not label),
                  function_fn=int(not positive and label),
                  function_tn=int(not positive and not label),
                  # Spans
                  predicted_spans=len(flagged),
                  predicted_spans_wholly_outside_diff=len(outside),
                  predicted_spans_overlapping_diff=len(flagged) - len(outside),
                  fp_only_spans=len(fp_only),
                  # Where the false positives are
                  functions_with_fp_tokens=int(fp.any()),
                  functions_with_wholly_outside_spans=int(bool(outside)),
                  fp_tokens_vulnerable=int(fp.sum()) if label else 0,
                  fp_tokens_fixed=0 if label else int(fp.sum()),
                  outside_spans_vulnerable=len(outside) if label else 0,
                  outside_spans_fixed=0 if label else len(outside),
                  vulnerable_detected_without_diff_hit=int(label and positive and not tp.any()),
                  vulnerable_detected_max_outside_diff=int(label and positive and not hit_at_max))
    groups = (("predicted_wholly_outside", outside), ("fp_only", fp_only))
    spans = []
    for kind, reported in groups:
        for g in reported:
            spans.append(dict(**member, kind=kind, first_token_index=int(index[g[0]]),
                              last_token_index=int(index[g[-1]]), char_start=int(tokens.start[g].min()),
                              char_end=int(tokens.end[g].max()), tokens=len(g),
                              max_score=float(score[g].max())))
    return record, spans


class CaughtAndMissed(Experiment):
    dataset = "sven"
    kinds = ("linear", "mlp")
    threshold_populations = ("all_train", "subtractive_train")
    detailed = ("linear", "all_train")  # the post reads these heads' per-function counts
    injection = frozenset({22, 78, 79, 89})  # CWE numbers
    boot = PairWeights(seed=42, draws=2000, order="sorted pair ids")

    def errors(self, model, kind, population) -> Errors:
        functions = Manifest.load(self.dataset).eligible()
        tokens = TokenTable.load(self.dataset, model.tokenizer_family)
        head = Head(self.dataset, model, kind)
        train = head.split_scores("train").checked_against(tokens.train(), functions.train())
        test = head.split_scores("test").checked_against(tokens.test(), functions.test())
        training = functions.train()
        if population == "subtractive_train":
            training = training.where(token_training=True)
        elif population != "all_train":
            raise ValueError(f"unknown threshold population {population!r}")
        mask = np.isin(train.eid, list(training.eids))
        y, score = train.labels[mask], train.scores[mask]
        threshold, f1 = f1_maximizing(y, score)
        subject = f"{head.key}/{population}"
        self.largest_f1(subject, y, score, threshold, f1)
        by_eid = {row["eid"]: row for row in functions.test()}
        records, spans, run_counts = [], [], {}
        for eid, group in test.by_function():
            record, reported = function_errors(by_eid[eid], group, threshold, run_counts)
            records.append(record)
            spans.extend(reported)
        self.function_identities(subject, threshold, records, run_counts)
        self.outside_spans(subject, spans, by_eid)
        return Errors(threshold, f1, len(y), int(y.sum()), records, spans)

    def check_labels(self, models, manifest, *, validation):
        for family in sorted({m.tokenizer_family for m in models}):
            table = TokenTable.load(self.dataset, family)
            self.strict_labels(f"{family}/train", table.train(), manifest.train())
            if validation:
                self.strict_labels(f"{family}/validation", table.validation(),
                                   manifest.where(split="validation"))
            test = table.test()
            self.strict_labels(f"{family}/test", test, manifest.test())
            self.fixed_labels(f"{family}/test", test, manifest.test().where(label=0))

    @stage(writes=("error_counts.json", "functions.json", "spans.json"))
    def count_errors(self):
        counts = Table(key=("dataset", "model", "head", "threshold_population"), bootstrap=self.boot,
                       description="A token is flagged at score >= threshold. Choose the highest threshold "
                                   "maximizing token F1 on the specified training population.")
        functions = Table(key=("model", "eid"))
        spans = Table(key=("model", "eid", "kind", "first_token_index"))
        manifest = Manifest.load(self.dataset).eligible()
        models = MODELS.with_token_probe(self.dataset)
        self.check_labels(models, manifest, validation=True)
        for model in models:
            table = TokenTable.load(self.dataset, model.tokenizer_family)
            for kind in self.kinds:
                head = Head(self.dataset, model, kind)
                validation = head.split_scores("validation")
                validation.checked_against(table.validation(), manifest.where(split="validation"))
                self.test_scores_match(head, table.test(), manifest.test())
                for population in self.threshold_populations:
                    result = self.errors(model, kind, population)
                    counts.add(dataset=self.dataset, model=model.key, head=kind,
                               threshold_population=population, **result.summary(self.boot))
                    if (kind, population) == self.detailed:
                        for output, rows in ((functions, result.functions), (spans, result.spans)):
                            for row in rows:
                                output.add(model=model.key, **row)
        return counts, functions, spans

    @stage(writes=("caught_by_probes.json", "outside_spans_on_fixed_code.json"))
    def caught_and_missed(self):
        caught, outside = Table(key=("dataset", "eid")), Table(key=("dataset", "model"))
        manifest = Manifest.load(self.dataset).eligible()
        test = manifest.test()
        models = MODELS.with_token_probe(self.dataset)
        self.check_labels(models, manifest, validation=False)
        injection = {p for p, codes in test.cwe_numbers_by_pair().items() if codes & self.injection}
        probes = []
        for model in models:
            head = Head(self.dataset, model, self.detailed[0])
            self.test_scores_match(head, TokenTable.load(self.dataset, model.tokenizer_family).test(), test)
            result = self.errors(model, *self.detailed)
            probes.append({r["eid"]: r for r in result.functions})
            fixed = [s for s in result.spans if s["label"] == 0 and s["kind"] == "predicted_wholly_outside"]
            outside.add(dataset=self.dataset, model=model.key, spans=len(fixed),
                        in_injection_pairs=sum(s["pair_id"] in injection for s in fixed))
        for row in test.where(label=1):
            members = [probe[row["eid"]] for probe in probes]
            caught.add(dataset=self.dataset, eid=row["eid"], pair_id=row["pair_id"], cwe=row["cwe"],
                       injection=row["pair_id"] in injection, subtractive=row["subtractive"],
                       probes=len(probes), flagged_by=sum(r["predicted"] for r in members),
                       caught_by=sum(r["token_tp"] >= 1 for r in members))
        return caught, outside

    @gate("a token's label says whether it overlaps a strict vulnerable span of its function", equal)
    def strict_labels(self, split, tokens, functions):
        invalid = 0
        for row in functions:
            at = tokens.eid == row["eid"]
            start, end = tokens.start[at], tokens.end[at]
            bounded = (0 <= start) & (start < end) & (end <= len(row["code"]))
            labels = overlapping(start, end, row["strict_spans"])
            invalid += int(np.count_nonzero(~bounded | (labels != tokens.labels[at])))
        return invalid, 0

    @gate("no token of a fixed test function has a vulnerable label", equal)
    def fixed_labels(self, split, tokens, fixed):
        return int(tokens.labels[np.isin(tokens.eid, list(fixed.eids))].sum()), 0

    @gate("the exported test scores are the scores saved with the head", equal)
    def test_scores_match(self, head, tokens, test):
        export = head.split_scores("test").checked_against(tokens, test)
        saved = head.test_scores().aligned_to(tokens, test)
        return fingerprint(export.scores.astype(float)), fingerprint(saved)

    @gate("the threshold's F1 is the largest F1 scikit-learn finds on the same tokens", close(1e-12))
    def largest_f1(self, subject, y, score, threshold, f1):
        p, r, _ = precision_recall_curve(y, score)
        curve = np.divide(2 * p * r, p + r, out=np.zeros_like(p), where=p + r > 0)
        pred = reaches(score, threshold)
        observed = float(2 * (pred & y).sum() / (pred.sum() + y.sum()))
        return (observed, float(curve.max())), (f1, f1)

    @gate("each function's maximum gives its prediction and its FP allocation and run totals agree", equal)
    def function_identities(self, subject, threshold, records, run_counts):
        invalid = 0
        for r in records:
            fp, flagged, predicted = run_counts[r["eid"]]
            invalid += not (r["predicted"] == (r["max_score"] >= threshold)
                            and r["token_fp"] == r["fp_tokens_vulnerable"] + r["fp_tokens_fixed"]
                            and fp == r["token_fp"] and flagged == predicted)
        return invalid, 0

    @gate("no span reported as wholly outside the diff overlaps a strict vulnerable span", equal)
    def outside_spans(self, subject, spans, by_eid):
        return sum(any(s["char_start"] < hi and s["char_end"] > lo
                       for lo, hi in by_eid[s["eid"]]["strict_spans"]) for s in spans), 0
