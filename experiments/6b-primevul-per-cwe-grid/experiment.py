"""Does a PrimeVul probe trained on one kind of bug find another, and do memory-safety CWEs share a direction?

For Qwen2.5-Coder 7B (shown in the post, L175-177) and Gemma-3 12B, twelve linear token probes each trained
on vulnerable functions of one CWE against all fixed functions, at the model's PrimeVul linear head layer
(15 and 17 respectively, 1a-token-probes). Each stage reads the saved test scores of each probe.

A cell contains every token of all 329 fixed test functions, whatever their CWE, and every token of the
vulnerable functions of the tested CWE. Positives are the vulnerable tokens in those functions. Vulnerable
functions of other CWEs are left out whole, so every cell resamples all 329 pairs.

grid writes the cell AUCs and centred tests against chance, and four positive-token-weighted off-diagonal
family means for Qwen-7B. This experiment uses a larger memory family than 2b. family_intervals writes the
later pass's cell-minus-chance differences with their individual and family-wide intervals.
"""
from collections import Counter

from infra import Experiment, MODELS, Manifest, Table, TokenTable, equal, gate, stage
from infra.heads import disagreeing_aucs, per_cwe_grid, primevul_per_cwe_scores
from infra.stats import Delta, Family, PairIndices, auc_ci
import numpy as np


class PrimeVulPerCweGrid(Experiment):
    dataset = "primevul"
    # Listed in lexicographic CWE order (CWE-20 between CWE-190 and CWE-200).
    cwes = (119, 125, 190, 20, 200, 369, 415, 416, 476, 617, 703, 787)
    memory = frozenset({119, 125, 190, 415, 416, 476, 787})  # the other five form the "other" family
    blocks_model = "qwen2.5-coder-7b-instruct"  # the post's family blocks
    chance = 0.5
    boot = PairIndices(seed=42, draws=10000)
    family = Family("every cell of the per-CWE grids of both models", size=288)  # 2 x 12 x 12

    def cell_tokens(self, tokens, fixed, cwes_by_pair, tested):
        """All fixed functions' tokens and the vulnerable functions' tokens of the tested CWE."""
        pairs = [pair for pair, cwes in cwes_by_pair.items() if tested in cwes]
        return fixed | np.isin(tokens.pair_ids, pairs)

    def cells(self, point):
        """Each cell's key, AUC estimate, token labels and count of vulnerable test functions."""
        test = Manifest.load(self.dataset).eligible().test()
        self.cwe_matches_vuln_type(self.dataset, test)
        cwes_by_pair = test.cwe_numbers_by_pair()  # one vulnerable test function per pair
        counts = {c: sum(c in cwes for cwes in cwes_by_pair.values()) for c in self.cwes}
        for model in MODELS.with_token_probe(self.dataset):
            tokens = TokenTable.load(self.dataset, model.tokenizer_family).test()
            fixed = np.isin(tokens.eid, list(test.where(label=0).eids))
            masks = {c: self.cell_tokens(tokens, fixed, cwes_by_pair, c) for c in self.cwes}
            points = {}
            for trained in self.cwes:
                scores = primevul_per_cwe_scores(model, trained).aligned_to(tokens, functions=test)
                for tested, mask in masks.items():
                    row = dict(model=model.key, trained_on=f"CWE-{trained}", tested_on=f"CWE-{tested}")
                    labels = tokens.labels[mask]
                    estimate = auc_ci(labels, scores[mask], pair_ids=tokens.pair_ids[mask], boot=self.boot,
                                      point=point)
                    points[row["trained_on"], row["tested_on"]] = estimate.value
                    yield row, estimate, labels, counts[tested]
            self.cell_aucs_match_run(model, points)

    @gate("each vulnerable test function's CWE list contains exactly its vuln_type", equal)
    def cwe_matches_vuln_type(self, dataset, test):
        return [r["eid"] for r in test.where(label=1) if r["cwe"] != [r["vuln_type"]]], []

    @gate("every cell has the AUC the run recorded, to less than 1e-10", equal)
    def cell_aucs_match_run(self, model, points):
        recorded = {(r["source"], r["target"]): r["auc"] for r in per_cwe_grid(model)}
        return disagreeing_aucs(points, recorded, 1e-10), []

    @stage(writes=("grid.json", "family_blocks.json"))
    def grid(self) -> tuple[Table, Table]:
        table = Table(key=("model", "trained_on", "tested_on"), bootstrap=self.boot,
                      point="mann-whitney", family=self.family, chance=self.chance)
        for row, estimate, labels, functions in self.cells("mann-whitney"):
            p_raw, _ = estimate.p_value(null=self.chance)
            table.add(**row, auc=estimate, p_raw=p_raw, p_bonferroni=self.family.bonferroni(p_raw),
                      pairs=len(estimate.pairs), positive_tokens=int(labels.sum()), tokens=len(labels),
                      vulnerable_functions=functions)
        self.family_is_complete(self.family, table)
        blocks = Table(key=("model", "trained_family", "tested_family"))
        families = {"memory": [c for c in self.cwes if c in self.memory],
                    "other": [c for c in self.cwes if c not in self.memory]}
        for trained, sources in families.items():
            for tested, targets in families.items():
                cells = [table.one(model=self.blocks_model, trained_on=f"CWE-{s}", tested_on=f"CWE-{t}")
                         for s in sources for t in targets if s != t]
                blocks.add(model=self.blocks_model, trained_family=trained, tested_family=tested,
                           cells=len(cells), auc=block_mean(cells))
        return table, blocks

    @stage(writes="family_intervals.json")
    def family_intervals(self) -> Table:
        # The later pass reported scikit-learn's point. The grid above reported the Mann-Whitney point.
        table = Table(key=("model", "trained_on", "tested_on"), bootstrap=self.boot, point="sklearn",
                      family=self.family, chance=self.chance,
                      draws_used={"ci95": self.boot.draws, "ci_family": self.boot.draws})
        for row, estimate, _, _ in self.cells("sklearn"):
            delta = Delta.against(estimate, self.chance)
            table.add(**row, delta=delta.with_family_interval(self.family, interval_draws=self.boot.draws))
        self.family_is_complete(self.family, table)
        return table

    @gate("the table holds as many cells as the family was declared with", equal)
    def family_is_complete(self, family, table):
        counts = Counter(row["model"] for row in table.rows)
        expected = {m.key: len(self.cwes) ** 2 for m in MODELS.with_token_probe(self.dataset)}
        return (len(table.rows), dict(counts)), (family.size, expected)


def block_mean(cells):
    """Mean off-diagonal AUC weighted by the tested CWE's positive tokens."""
    total = weight = 0.0
    for row in cells:  # accumulate in text order as the figure did, preserving its rounding
        positives = row["positive_tokens"]
        total += row["auc"]["value"] * positives
        weight += positives
    return total / weight
