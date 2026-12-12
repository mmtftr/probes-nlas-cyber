"""Dataset preparation: build SVEN and PrimeVul manifests and live-code token tables.

Downloads upstream pairs (`bstee615/sven` and `colin/PrimeVul`) into `store/raw/` if not
already present, builds checked manifests in `store/manifests/`, and saves tree-sitter
filtered live-code token tables in `store/tokens/`.
"""
from __future__ import annotations

from infra import Experiment, Manifest, Table, TokenTable, equal, gate, paths, stage
from infra.data import LANGUAGES
from infra.data_prep import (
    MAX_CHARS,
    MAX_TOKENS,
    SVEN_VAL_FRAC,
    SVEN_VAL_SEED,
    build_manifest,
    build_token_table,
    ensure_raw_dataset,
    ensure_tokenizer,
    find_split_overlaps,
)
from infra.inputs import input_file
from infra.tokens import Tokenizer


class DatasetPrep(Experiment):
    datasets = ("sven", "primevul")
    tokenizer_families = ("qwen", "gemma")
    max_chars = MAX_CHARS
    max_tokens = MAX_TOKENS
    sven_val_frac = SVEN_VAL_FRAC
    sven_val_seed = SVEN_VAL_SEED

    @stage(writes="manifests.json")
    def build_manifests(self) -> Table:
        for family in self.tokenizer_families:
            input_file(ensure_tokenizer(family))

        summary = Table(
            key=("dataset", "split"),
            max_chars=self.max_chars,
            max_tokens=self.max_tokens,
            tokenizer_families=list(self.tokenizer_families),
        )

        for dataset in self.datasets:
            input_file(ensure_raw_dataset(dataset))
            if dataset == "sven":
                input_file(paths.sven_split_meta())

            rows, meta = build_manifest(
                dataset,
                tokenizer_families=self.tokenizer_families,
                max_chars=self.max_chars,
                max_tokens=self.max_tokens,
                val_frac=self.sven_val_frac,
                val_seed=self.sven_val_seed,
                write=True,
            )

            self.no_split_group_overlap(dataset, rows)
            self.no_split_pair_overlap(dataset, rows)
            self.pair_integrity(dataset, rows)
            self.non_empty_splits(dataset, rows)

            removed_train = int(meta.get("removed_train_rows", 0))
            for split in ("train", "validation", "test"):
                split_rows = [row for row in rows if row["split"] == split]
                pairs = {row["pair_id"] for row in split_rows}
                char_eligible_pairs = {row["pair_id"] for row in split_rows if row["char_eligible"]}
                eligible_pairs = {row["pair_id"] for row in split_rows if row["eligible"]}
                subtractive_pairs = {
                    row["pair_id"] for row in split_rows if row["eligible"] and row["subtractive"]
                }
                summary.add(
                    dataset=dataset,
                    split=split,
                    total_pairs=len(pairs),
                    char_eligible_pairs=len(char_eligible_pairs),
                    eligible_pairs=len(eligible_pairs),
                    subtractive_pairs=len(subtractive_pairs),
                    token_training_rows=sum(1 for row in split_rows if row["token_training"]),
                    token_validation_rows=sum(1 for row in split_rows if row["token_validation"]),
                    token_eval_rows=sum(1 for row in split_rows if row["token_eval"]),
                    removed_overlap_rows=removed_train if split == "train" else 0,
                )

        return summary

    @stage(writes="token_tables.json")
    def build_token_tables(self) -> Table:
        summary = Table(
            key=("dataset", "family", "split"),
            max_tokens=self.max_tokens,
        )

        for dataset in self.datasets:
            manifest = Manifest.load(dataset).eligible()
            for family in self.tokenizer_families:
                tokenizer = Tokenizer.load(family)
                table = build_token_table(
                    dataset,
                    family,
                    manifest=manifest,
                    tokenizer=tokenizer,
                    max_tokens=self.max_tokens,
                    write=True,
                )
                key = f"{dataset}:{family}"
                self.every_eligible_function_has_tokens(key, table, manifest)
                self.splits_have_both_classes(key, table)
                self.trainable_tokens_in_train_split(key, table)

                for split in ("train", "validation", "test"):
                    mask = table.split == split
                    summary.add(
                        dataset=dataset,
                        family=family,
                        split=split,
                        tokens=int(mask.sum()),
                        positive_tokens=int((mask & table.labels).sum()),
                        negative_tokens=int((mask & ~table.labels).sum()),
                        trainable_tokens=int((mask & table.trainable).sum()),
                        functions=int(len(set(table.eid[mask].tolist()))),
                        pairs=int(len(set(table.pair_ids[mask].tolist()))),
                    )

        return summary

    @gate("no group_id appears in more than one split", equal)
    def no_split_group_overlap(self, dataset: str, rows: list[dict]):
        return len(find_split_overlaps(rows, "group_id")), 0

    @gate("no pair_id appears in more than one split", equal)
    def no_split_pair_overlap(self, dataset: str, rows: list[dict]):
        return len(find_split_overlaps(rows, "pair_id")), 0

    @gate(
        "every pair has one vulnerable and one fixed function with matching split, "
        "language, eligibility, and subtractive flag",
        equal,
    )
    def pair_integrity(self, dataset: str, rows: list[dict]):
        members: dict[str, list[dict]] = {}
        for row in rows:
            members.setdefault(row["pair_id"], []).append(row)
        broken = [
            pair_id
            for pair_id, found in members.items()
            if sorted(row["label"] for row in found) != [0, 1]
            or len({
                (row["split"], LANGUAGES[row["lang"]], bool(row["eligible"]), bool(row["subtractive"]))
                for row in found
            }) != 1
        ]
        return len(broken), 0

    @gate("train, validation, and test splits each contain eligible pairs", equal)
    def non_empty_splits(self, dataset: str, rows: list[dict]):
        eligible_splits = {row["split"] for row in rows if row["eligible"]}
        return sorted(eligible_splits), ["test", "train", "validation"]

    @gate("every eligible function contributes at least one live-code token", equal)
    def every_eligible_function_has_tokens(self, key: str, table: TokenTable, manifest: Manifest):
        present = set(table.eid.tolist())
        return len(manifest.eids - present), 0

    @gate("train, validation, and test splits each have positive and negative live-code tokens", equal)
    def splits_have_both_classes(self, key: str, table: TokenTable):
        present = [
            split
            for split in ("train", "validation", "test")
            if bool(table.labels[table.split == split].any())
            and bool((~table.labels[table.split == split]).any())
        ]
        return sorted(present), ["test", "train", "validation"]

    @gate("all trainable tokens belong to the training split", equal)
    def trainable_tokens_in_train_split(self, key: str, table: TokenTable):
        return int((table.trainable & (table.split != "train")).sum()), 0
