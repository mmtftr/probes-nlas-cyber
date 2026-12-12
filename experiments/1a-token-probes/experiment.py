"""Token-level probe extraction, training, validation selection, and split-score export.

Extracts per-token hidden states into ``store/activations/{dataset}/{model_slug}/``, sweeps
``(layer, width, C)`` with span-max annealed loss to select the best linear and MLP head per
model and dataset on validation token AUC, calibrates 5-fold group-clean 1%-FPR thresholds,
and exports per-split token score arrays consumed by downstream experiments (2a through 7a).
"""
from __future__ import annotations

from infra import Experiment, MODELS, SplitScores, Table, equal, gate, paths, stage
from infra.stats import at_quantile
from infra.training.activation_store import extract_activations as run_extract_activations
from infra.training.token_probes import (
    SPLITS,
    export_split_scores as run_export_split_scores,
    train_token_heads as run_train_token_heads,
)
import numpy as np


class TokenProbes(Experiment):
    datasets = ("sven", "primevul")
    kinds = ("linear", "mlp")
    widths = (0, 128, 256)
    C_candidates = (0.1, 1.0, 10.0)
    epochs = 30
    folds = 5
    fold_seed = 42
    threshold_quantile = 0.99

    @stage(writes="activations.json")
    def extract_activations(self) -> Table:
        """Extract all decoder-layer hidden states for every dataset/model pair with token probes."""
        table = Table(key=("dataset", "model"))
        for dataset in self.datasets:
            for model in MODELS.with_token_probe(dataset):
                summary = run_extract_activations(dataset, model)
                prov = summary["provenance"]
                self.all_layers_extracted(f"{dataset}/{model.key}", summary)
                table.add(
                    dataset=dataset,
                    model=model.key,
                    num_hidden_layers=int(prov["num_hidden_layers"]),
                    hidden_size=int(prov["hidden_size"]),
                    dtype=str(prov["dtype"]),
                    functions=len(prov["coverage"]),
                    available_layers=len(summary["available_layers"]),
                )
        return table

    @stage(writes="heads.json")
    def train_heads(self) -> Table:
        """Sweep (layer, width, C) on validation AUC, save best linear/MLP heads, and calibrate thresholds."""
        table = Table(key=("dataset", "model", "head"))
        for dataset in self.datasets:
            for model in MODELS.with_token_probe(dataset):
                records = run_train_token_heads(
                    dataset,
                    model,
                    widths=self.widths,
                    Cs=self.C_candidates,
                    epochs=self.epochs,
                )
                for kind in self.kinds:
                    rec = records[kind]
                    key = f"{dataset}/{model.key}/{kind}"
                    self.head_scores_are_finite(key, dataset, model, kind)
                    self.threshold_matches_oof_quantile(key, rec)
                    cfg = rec["config"]
                    func_det = rec["test_function_detection"]
                    table.add(
                        dataset=dataset,
                        model=model.key,
                        head=kind,
                        layer=int(cfg["layer"]),
                        width=int(cfg["width"]),
                        C=float(cfg["C"]),
                        val_auc=float(cfg["val_auc"]),
                        test_token_auc=rec["test"]["pooled"]["auc"],
                        test_function_auc=float(func_det["auc"]),
                        threshold_1pct_fpr=float(rec["threshold_1pct_fpr"]),
                        tpr_at_1pct_fpr=float(func_det["tpr"]),
                        fpr_at_1pct_fpr=float(func_det["fpr"]),
                    )
        return table

    @stage(writes="split_exports.json")
    def export_split_scores(self) -> Table:
        """Export per-split live-code token score archives for every finalized token head."""
        table = Table(key=("dataset", "model", "head", "split"))
        for dataset in self.datasets:
            for model in MODELS.with_token_probe(dataset):
                exports = run_export_split_scores(dataset, model, kinds=self.kinds)
                for kind in self.kinds:
                    for split in SPLITS:
                        info = exports[kind][split]
                        self.split_export_loads_cleanly(
                            f"{dataset}/{model.key}/{kind}/{split}",
                            dataset,
                            model,
                            kind,
                            split,
                        )
                        table.add(
                            dataset=dataset,
                            model=model.key,
                            head=kind,
                            split=split,
                            functions=int(info["functions"]),
                            tokens=int(info["tokens"]),
                        )
        return table

    @gate("every decoder layer was extracted and validated", equal)
    def all_layers_extracted(self, key: str, summary: dict):
        expected = int(summary["provenance"]["num_hidden_layers"])
        return len(summary["available_layers"]), expected

    @gate("saved test token scores exist and are finite", equal)
    def head_scores_are_finite(self, key: str, dataset: str, model, kind: str):
        path = paths.head_scores(dataset, model, kind)
        with np.load(path) as saved:
            all_finite = bool(saved.files) and all(bool(np.isfinite(saved[f]).all()) for f in saved.files)
        return all_finite, True

    @gate("the saved 1%-FPR threshold equals the 99% quantile of out-of-fold training negatives", equal)
    def threshold_matches_oof_quantile(self, key: str, record: dict):
        oof = np.array([entry["score"] for entry in record["oof_train_negatives"]], dtype=np.float64)
        return at_quantile(oof, self.threshold_quantile), float(record["threshold_1pct_fpr"])

    @gate("the exported split score archive passes SplitScores.load checks", equal)
    def split_export_loads_cleanly(self, key: str, dataset: str, model, kind: str, split: str):
        loaded = SplitScores.load(paths.split_scores(dataset, model, kind, split))
        return len(loaded.scores) > 0, True
