"""How does the probe score the tokens of three held-out functions and their fixes (post L126-128)?"""
from infra import Experiment, Head, Manifest, MODELS, Table, TokenTable, equal, gate, stage
import numpy as np


class FlipExamples(Experiment):
    probe = ("sven", "qwen2.5-coder-32b-instruct", "linear")
    pairs = {"sven:67:846": (67, 846),         # get_article (vulnerable eid, fixed eid)
             "sven:1130:1192": (1130, 1192),   # delete_playlist
             "sven:149:221": (149, 221)}       # _remove_volume_from_volume_set

    @stage(writes="token_probabilities.json")
    def token_probabilities(self):
        dataset, key, kind = self.probe
        model = MODELS[key]
        test = Manifest.load(dataset).eligible().test()
        pairs = test.pairs().subset("subtractive")
        members = {p: (test.rows[v]["eid"], test.rows[f]["eid"])
                   for p, v, f in zip(pairs.ids, pairs.vulnerable, pairs.fixed)}
        for pair in self.pairs:
            self.figure_pair(pair, members)
        tokens = TokenTable.load(dataset, model.tokenizer_family).test()
        score = Head(dataset, model, kind).test_scores().aligned_to(tokens, test)
        probability = 1 / (1 + np.exp(-score))
        table = Table(key=("eid", "token"), description="Label is the function's vulnerable/fixed label.")
        for pair, eids in self.pairs.items():
            for eid in eids:
                row, = test.where(eid=eid)
                for token, i in enumerate(np.flatnonzero(tokens.eid == eid)):
                    table.add(eid=eid, token=token, pair_id=pair, label=row["label"],
                              start=int(tokens.start[i]), end=int(tokens.end[i]),
                              probability=float(probability[i]))
        return table

    @gate("the subtractive test pair has the figure's vulnerable and fixed eids", equal)
    def figure_pair(self, pair, members):
        return members.get(pair), self.pairs[pair]
