"""Text-only and prior baselines for the triple metric. Both are fitted on TRAIN records only.

B0 (text-only): the most frequent train caption (ties: the alphabetically first), the same text for every image.
B1 (prior): given the gold object list of the image (the object names of the reference caption), for every pair of
    different classes present, state the single most frequent train triple of that pair (either orientation); a
    pair never seen together in train states nothing. It uses the object list the model does not get, so it shows
    how much of the score is class-pair statistics rather than looking at the picture. B1 states no stacks.
    B1's object and stack rows are not comparable with the model's (it is handed the objects, states no stacks) and
    are left out of comparisons. Both baselines are fitted on the rebalanced train subset: on the natural-distribution
    test split their priors are shifted (documented in docs/EVAL.md and the report's split_note).
A record whose split is not 'train' is refused: fitting on val or test would leak the labels being scored.
"""

from __future__ import annotations

from collections import Counter
from itertools import combinations

from ..data.relations import PHRASE, RELATIONS
from ..data.text import with_article
from .parse import ParsedCaption, Triple


def require_train(records: list[dict]) -> None:
    bad = sorted({str(r.get("split")) for r in records if r.get("split") != "train"})
    if bad or not records:
        raise ValueError(f"baselines are fitted on split 'train' only; got splits {bad or 'none (no records)'}")


def fit_b0(records: list[dict]) -> str:
    """The most frequent train caption."""
    require_train(records)
    counts = Counter(r["caption"] for r in records)
    return min(counts, key=lambda c: (-counts[c], c))


class PairPrior:
    """B1: number of train images that state each (subject, relation, object) triple."""

    def __init__(self) -> None:
        self.triple_images: Counter[Triple] = Counter()

    def fit(self, records: list[dict]) -> PairPrior:
        require_train(records)
        for r in records:
            self.triple_images.update({(t[0], t[1], t[2]) for t in r["triples"]})
        return self

    def predict(self, objects: set[str]) -> list[Triple]:
        """Top-1 train triple per pair of different classes in `objects`, in sorted pair order."""
        out: list[Triple] = []
        for a, b in combinations(sorted(objects), 2):
            options = [(c, t) for t, c in self.triple_images.items() if {t[0], t[2]} == {a, b}]
            if options:
                out.append(min(options, key=lambda ct: (-ct[0], ct[1][0], RELATIONS.index(ct[1][1])))[1])
        return out


def triples_to_text(triples: list[Triple]) -> str:
    """Caption-format text of triples (one sentence per triple), so BLEU can score B1 too."""
    return "".join(f"{with_article(s)} is {PHRASE[r]} {with_article(o)}. " for s, r, o in triples).strip()


def b1_prediction(prior: PairPrior, ref: ParsedCaption) -> ParsedCaption:
    triples = prior.predict(ref.objects)
    return ParsedCaption(triples=triples, objects=set(ref.objects), n_sentences=len(triples))
