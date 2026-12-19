"""Inverse of the caption templates (data/captions.py, format v3): text -> triples, object mentions, stacks.

Grammar, one sentence at a time (sentences are separated by '. ', the text ends with '.'):
  there is <a|an> <name>
  <a|an> <name> is <phrase> [and <phrase> ...] <a|an> <name>        phrase in relations.PHRASE
  <plural name> <stack phrase>                                      stack phrase in relations.STACK_PHRASE (no count)
`name` ranges over a vocabulary of display names (default: the 80 COCO classes through text.display_name).
A sentence that matches none of these, or names something outside the vocabulary, or has the wrong article, is
unparsable: it is returned in `ParsedCaption.unparsable` and counted by the caller, never dropped silently.
Pure functions, no third-party imports.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..data.relations import PHRASE, RELATIONS, STACK_PHRASE
from ..data.text import article, display_name, plural

Triple = tuple[str, str, str]  # (subject display name, relation, object display name)

COCO_CLASSES = (
    "person bicycle car motorcycle airplane bus train truck boat traffic_light fire_hydrant stop_sign "
    "parking_meter bench bird cat dog horse sheep cow elephant bear zebra giraffe backpack umbrella handbag tie "
    "suitcase frisbee skis snowboard sports_ball kite baseball_bat baseball_glove skateboard surfboard "
    "tennis_racket bottle wine_glass cup fork knife spoon bowl banana apple sandwich orange broccoli carrot "
    "hot_dog pizza donut cake chair couch potted_plant bed dining_table toilet tv laptop mouse remote keyboard "
    "cell_phone microwave oven toaster sink refrigerator book clock vase scissors teddy_bear hair_drier toothbrush"
).split()
DEFAULT_VOCAB = frozenset(display_name(c.replace("_", " ")) for c in COCO_CLASSES)

_PHRASE_TO_REL = {p: r for r, p in PHRASE.items()}
_STACK_TO_KIND = {p: k for k, p in STACK_PHRASE.items()}
_PH = "|".join(re.escape(p) for p in sorted(PHRASE.values(), key=len, reverse=True))
_REL_RE = re.compile(rf"^(?P<sa>an?) (?P<s>.+?) is (?P<ph>(?:{_PH})(?: and (?:{_PH}))*) (?P<oa>an?) (?P<o>.+)$")
_SOLO_RE = re.compile(r"^there is (?P<a>an?) (?P<n>.+)$")
_STACK_PH = "|".join(re.escape(p) for p in STACK_PHRASE.values())
_STACK_RE = re.compile(rf"^(?P<pl>.+) (?P<ph>{_STACK_PH})$")
_SPLIT_PHRASES = re.compile(rf"\s+and\s+(?=(?:{_PH})\b)")


@dataclass
class ParsedCaption:
    triples: list[Triple] = field(default_factory=list)  # in order of appearance
    objects: set[str] = field(default_factory=set)  # display names mentioned anywhere
    stacks: set[tuple[str, str]] = field(default_factory=set)  # (display name, kind 'h'|'v'|'z')
    unparsable: list[str] = field(default_factory=list)  # sentences that match no template
    n_sentences: int = 0


def split_sentences(text: str) -> list[str]:
    """Sentences without their final period. Empty or whitespace text has none. A last sentence without a final
    period (generation cut off) is kept as is and will most likely fail to parse."""
    body = text.strip()
    if body.endswith("."):
        body = body[:-1]
    return [s.strip() for s in body.split(". ") if s.strip()] if body else []


def _plural_index(vocab: frozenset[str]) -> dict[str, str]:
    return {plural(n): n for n in vocab}


def _parse_rel(m: re.Match, vocab: frozenset[str]) -> list[Triple] | None:
    subj, obj = m["s"], m["o"]
    if subj not in vocab or obj not in vocab or m["sa"] != article(subj) or m["oa"] != article(obj):
        return None
    rels = [_PHRASE_TO_REL[p] for p in _SPLIT_PHRASES.split(m["ph"])]
    if len(set(rels)) != len(rels):
        return None
    return [(subj, r, obj) for r in sorted(rels, key=RELATIONS.index)]


def parse_caption(text: str, vocab: frozenset[str] = DEFAULT_VOCAB) -> ParsedCaption:
    out = ParsedCaption()
    plurals = _plural_index(vocab)
    for sentence in split_sentences(text):
        out.n_sentences += 1
        if not _parse_sentence(sentence, vocab, plurals, out):
            out.unparsable.append(sentence)
    return out


def _parse_sentence(sentence: str, vocab: frozenset[str], plurals: dict[str, str], out: ParsedCaption) -> bool:
    if m := _SOLO_RE.match(sentence):
        if m["n"] in vocab and m["a"] == article(m["n"]):
            out.objects.add(m["n"])
            return True
        return False
    if m := _STACK_RE.match(sentence):
        if m["pl"] in plurals:
            name = plurals[m["pl"]]
            out.objects.add(name)
            out.stacks.add((name, _STACK_TO_KIND[m["ph"]]))
            return True
        return False
    if m := _REL_RE.match(sentence):
        triples = _parse_rel(m, vocab)
        if triples is None:
            return False
        out.triples.extend(triples)
        out.objects.update((triples[0][0], triples[0][2]))
        return True
    return False
