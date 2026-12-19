import random
from itertools import combinations

import pytest

from spcap.data.captions import caption_items, emit_caption
from spcap.data.relations import PHRASE, RELATIONS, STACK_PHRASE, RelationParams, SceneObject, build_scene
from spcap.data.text import display_name, plural, with_article
from spcap.eval.parse import DEFAULT_VOCAB, parse_caption, split_sentences

P = RelationParams()
POOL = ["person", "cup", "dining table", "skis", "scissors", "bus", "hair drier", "sheep", "wine glass", "couch", "tv"]


def random_scene(rng):
    n = rng.randint(1, 5)
    objs = []
    for i in range(n):
        x, y = rng.uniform(0, 500), rng.uniform(0, 400)
        w, h = rng.uniform(20, 160), rng.uniform(20, 160)
        box = (x, y, x + w, y + h)
        objs.append(SceneObject(i, rng.choice(POOL), box, w * h, rng.uniform(1, 9), 0.9))
    return build_scene(objs, 640, 480, P)


def test_parser_round_trips_every_generated_caption_on_random_scenes():
    rng = random.Random(2024)
    seen = {"triples": 0, "stacks": 0, "solo": 0, "multi_rel": 0}
    for _ in range(1500):
        scene = random_scene(rng)
        for budget in (None, 12):
            (rec,) = emit_caption(scene, "i", 1, max_words=budget) or [None]
            if rec is None or rec.get("budget_empty"):
                continue
            parsed = parse_caption(rec["caption"])
            assert parsed.unparsable == [], rec["caption"]
            assert [list(t) for t in parsed.triples] == rec["triples"], rec["caption"]  # ordered equality
            assert parsed.n_sentences == len(split_sentences(rec["caption"]))
            seen["triples"] += len(rec["triples"])
            seen["stacks"] += len(parsed.stacks)
            seen["solo"] += rec["caption"].startswith("there is")
            seen["multi_rel"] += any(" and " in s for s in split_sentences(rec["caption"]) if " is " in s)
    assert all(v > 20 for v in seen.values()), seen


def test_stacks_round_trip_with_their_kind():
    rng = random.Random(5)
    kinds = 0
    for _ in range(800):
        scene = random_scene(rng)
        items = caption_items(scene)
        parsed = parse_caption(". ".join(s for s, _ in items) + "." if items else "")
        assert parsed.stacks == {(display_name(s.label), s.kind) for s in scene.stacks}
        kinds += len(scene.stacks)
    assert kinds > 20


@pytest.mark.parametrize("name", sorted(DEFAULT_VOCAB))
def test_every_vocabulary_name_in_every_template(name):
    assert parse_caption(f"there is {with_article(name)}.").objects == {name}
    for kind, phrase in STACK_PHRASE.items():
        text = f"{plural(name)} {phrase}."
        parsed = parse_caption(text)
        assert parsed.unparsable == [] and parsed.stacks == {(name, kind)} and parsed.objects == {name}, text
        assert parse_caption(f"two {plural(name)} {phrase}.").unparsable  # counted form (v2) is not v3
    other = "cup" if name != "cup" else "bowl"
    for r in RELATIONS:
        assert parse_caption(f"{with_article(name)} is {PHRASE[r]} {with_article(other)}.").triples == [
            (name, r, other)
        ]


def test_all_relation_combinations_parse_in_canonical_order():
    for k in (1, 2, 3):
        for rels in combinations(RELATIONS, k):
            text = f"a cup is {' and '.join(PHRASE[r] for r in rels)} a bowl."
            assert parse_caption(text).triples == [("cup", r, "bowl") for r in rels]


@pytest.mark.parametrize(
    "text",
    [
        "a cup is to the left a bowl.",  # phrase is not in the grammar
        "an cup is above a bowl.",  # wrong article
        "a cup is above an bowl.",
        "a unicorn is above a bowl.",  # outside the vocabulary
        "there is a",
        "there is a unicorn.",
        "two cups together.",
        "two cups side by side.",  # the v2 counted form
        "2 cups side by side.",
        "cup side by side.",  # not the plural
        "a cup is above and above a bowl.",  # a relation twice
        "a cup is above a bowl and a chair.",
        "a cup is above a bowl and",
        "the cup is above the bowl.",
        "hello",
    ],
)
def test_malformed_sentence_is_rejected_and_counted(text):
    parsed = parse_caption(text)
    assert parsed.triples == [] and parsed.stacks == set()
    assert len(parsed.unparsable) == 1 and parsed.n_sentences == 1


def test_unparsable_sentences_are_counted_not_dropped():
    parsed = parse_caption("a cup is above a bowl. nonsense here. cups side by side. a cup is")
    assert parsed.triples == [("cup", "above", "bowl")] and parsed.stacks == {("cup", "h")}
    assert parsed.unparsable == ["nonsense here", "a cup is"] and parsed.n_sentences == 4


def test_empty_text_has_no_sentences():
    for text in ("", "   ", "."):
        p = parse_caption(text)
        assert p.n_sentences == 0 and p.unparsable == [] and p.triples == []


def test_vocabulary_is_the_display_names():
    assert "ski" in DEFAULT_VOCAB and "skis" not in DEFAULT_VOCAB
    assert "pair of scissors" in DEFAULT_VOCAB and "scissors" not in DEFAULT_VOCAB and len(DEFAULT_VOCAB) == 80
    assert display_name("skis") == "ski"
    assert parse_caption("a cup is above a bowl.", vocab=frozenset({"cup"})).unparsable == ["a cup is above a bowl"]
