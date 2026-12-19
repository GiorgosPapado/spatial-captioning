"""Caption metrics. Primary: triple agreement with the rule labels (never real-world accuracy).

Per image the reference is the record's `triples` (the relations stated in the rule caption); the prediction is the
triples parsed from the generated text (eval/parse.py). A triple counts as correct only when subject, relation and
object all match. Counts are kept per image, so the same summary runs on the full set and on bootstrap resamples.

  rel/<relation>/{precision,recall,f1,support}   per relation, micro over images
  macro/{precision,recall,f1}                    mean over the relations that occur in the references (a relation
                                                 that is only predicted is not in it)
  micro/{precision,recall,f1}                    all triples pooled, co-primary with macro (it does count them)
Triples are a multiset: a repeated sentence earns one hit and the copies are false positives.
  stack/<kind>/..., stack/micro/...              (object, stack kind) items parsed from the text; 'h' side by side,
                                                 'v' one on top of the other, 'z' one in front of the other
  objects/{precision,recall,f1}                  distinct object names mentioned
A ratio with a zero denominator is 0.0 (the support is reported next to it). Secondary: pure-Python corpus BLEU-4.
"""

from __future__ import annotations

import math
import random
import re
from collections import Counter
from typing import Iterable, Sequence

from ..data.relations import RELATIONS
from .parse import ParsedCaption

STACK_KINDS = ("h", "v", "z")
Counts = dict[str, list[int]]  # key -> [tp, fp, fn]


def _tally(counts: Counts, key: str, pred: Counter, ref: Counter) -> None:
    """Multiset counts: tp = min(pred, ref) per item; extra copies of a repeated item are false positives.
    All-zero rows are left out, so per-image counts stay sparse and the bootstrap stays fast."""
    tp, fp, fn = sum((pred & ref).values()), sum((pred - ref).values()), sum((ref - pred).values())
    if tp or fp or fn:
        counts[key] = [tp, fp, fn]


def _of(items: Counter, index: int, value: str) -> Counter:
    return Counter({k: c for k, c in items.items() if k[index] == value})


def image_counts(pred: ParsedCaption, ref_triples: Iterable[Iterable[str]], ref: ParsedCaption) -> Counts:
    """tp/fp/fn per key for one image (zero rows omitted). ref_triples: the record's `triples`; ref: the parsed
    reference caption (source of the reference stacks and object mentions). Triples are a multiset: a sentence
    repeated N times is one hit and N-1 false positives. Stacks are (class, kind) and objects class names, both as
    sets (v3 stacks have no count word)."""
    ref_t, pred_t = Counter(tuple(t) for t in ref_triples), Counter(pred.triples)
    counts: Counts = {}
    for rel in RELATIONS:
        _tally(counts, f"rel/{rel}", _of(pred_t, 1, rel), _of(ref_t, 1, rel))
    _tally(counts, "micro", pred_t, ref_t)
    ref_s, pred_s = Counter(ref.stacks), Counter(pred.stacks)
    for kind in STACK_KINDS:
        _tally(counts, f"stack/{kind}", _of(pred_s, 1, kind), _of(ref_s, 1, kind))
    _tally(counts, "stack/micro", pred_s, ref_s)
    _tally(counts, "objects", Counter(pred.objects), Counter(ref.objects))
    return counts


def duplicate_triples(pred: ParsedCaption) -> int:
    """Repeated triple statements in a prediction (copies beyond the first)."""
    return len(pred.triples) - len(set(pred.triples))


def _prf(c: list[int]) -> tuple[float, float, float]:
    tp, fp, fn = c
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def sum_counts(per_image: Iterable[Counts]) -> Counts:
    total: Counts = {}
    for counts in per_image:
        for key, (tp, fp, fn) in counts.items():
            t = total.setdefault(key, [0, 0, 0])
            t[0] += tp
            t[1] += fp
            t[2] += fn
    return total


ALL_KEYS = (
    *(f"rel/{r}" for r in RELATIONS),
    "micro",
    *(f"stack/{k}" for k in STACK_KINDS),
    "stack/micro",
    "objects",
)
HEADLINE = tuple(f"{g}/{m}" for g in ("macro", "micro") for m in ("precision", "recall", "f1"))


def summarise(total: Counts) -> dict[str, float]:
    """Flat metric dict from summed counts (every key of ALL_KEYS is present). macro = mean over the relations that
    occur in the references; a relation that is only predicted does not enter it (micro covers that case)."""
    out: dict[str, float] = {}
    for key in ALL_KEYS:
        c = total.get(key, [0, 0, 0])
        p, r, f = _prf(c)
        out.update({f"{key}/precision": p, f"{key}/recall": r, f"{key}/f1": f, f"{key}/support": float(c[0] + c[2])})
    present = [f"rel/{rel}" for rel in RELATIONS if out[f"rel/{rel}/support"] > 0]
    for m in ("precision", "recall", "f1"):
        out[f"macro/{m}"] = sum(out[f"{k}/{m}"] for k in present) / len(present) if present else 0.0
    out["macro/n_relations"] = float(len(present))
    return out


Interval = tuple[float, float]


def _interval(values: list[float], alpha: float) -> Interval:
    v, n = sorted(values), len(values)
    return v[int(n * alpha / 2)], v[min(n - 1, int(n * (1 - alpha / 2)))]


def bootstrap_systems(
    systems: dict[str, list[Counts]],
    seed: int,
    n_boot: int = 1000,
    alpha: float = 0.05,
    pairs: Sequence[tuple[str, str]] = (),
) -> tuple[dict[str, dict[str, Interval]], dict[str, dict[str, Interval]]]:
    """(per-system CIs, paired CIs). Percentile CIs over images for every metric of summarise() except support and
    n_relations, and for each (a, b) in pairs the CI of the difference a - b on the HEADLINE metrics, keyed 'a-b'.
    Every system uses the SAME resampled image indices in each draw, which is what makes the difference paired.
    Seeded: same seed, same intervals."""
    sizes = {len(v) for v in systems.values()}
    if len(sizes) != 1:
        raise ValueError("every system needs one count dict per image, for the same images")
    n = sizes.pop()
    if n == 0:
        return {}, {}
    rng = random.Random(seed)
    draws: dict[str, dict[str, list[float]]] = {s: {} for s in systems}
    diffs: dict[str, dict[str, list[float]]] = {f"{a}-{b}": {} for a, b in pairs}
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        stats = {s: summarise(sum_counts(per[i] for i in idx)) for s, per in systems.items()}
        for s, st in stats.items():
            for k, v in st.items():
                if not k.endswith(("/support", "/n_relations")):
                    draws[s].setdefault(k, []).append(v)
        for a, b in pairs:
            for k in HEADLINE:
                diffs[f"{a}-{b}"].setdefault(k, []).append(stats[a][k] - stats[b][k])
    return (
        {s: {k: _interval(v, alpha) for k, v in d.items()} for s, d in draws.items()},
        {p: {k: _interval(v, alpha) for k, v in d.items()} for p, d in diffs.items()},
    )


def bootstrap_ci(per_image: list[Counts], seed: int, n_boot: int = 1000, alpha: float = 0.05) -> dict[str, Interval]:
    """Percentile CI over images for one system (see bootstrap_systems)."""
    return bootstrap_systems({"x": per_image}, seed, n_boot, alpha)[0].get("x", {})


def _tokens(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def bleu(hypotheses: list[str], references: list[str], max_n: int = 4) -> dict[str, float]:
    """Corpus BLEU (Papineni et al. 2002) with one reference per hypothesis, lowercased word tokens, no smoothing:
    0.0 when any n-gram order has no match. Secondary metric; CIDEr is not computed (no new dependency)."""
    if len(hypotheses) != len(references):
        raise ValueError("hypotheses and references differ in length")
    match, total = [0] * max_n, [0] * max_n
    hyp_len = ref_len = 0
    for h, r in zip(hypotheses, references):
        ht, rt = _tokens(h), _tokens(r)
        hyp_len, ref_len = hyp_len + len(ht), ref_len + len(rt)
        for n in range(1, max_n + 1):
            hg = Counter(tuple(ht[i : i + n]) for i in range(len(ht) - n + 1))
            rg = Counter(tuple(rt[i : i + n]) for i in range(len(rt) - n + 1))
            match[n - 1] += sum(min(c, rg[g]) for g, c in hg.items())
            total[n - 1] += sum(hg.values())
    if hyp_len == 0 or min(match) == 0:
        return {"bleu4": 0.0, "hyp_len": float(hyp_len), "ref_len": float(ref_len)}
    log_p = sum(math.log(m / t) for m, t in zip(match, total)) / max_n
    brevity = 1.0 if hyp_len > ref_len else math.exp(1 - ref_len / hyp_len)
    return {"bleu4": brevity * math.exp(log_p), "hyp_len": float(hyp_len), "ref_len": float(ref_len)}
