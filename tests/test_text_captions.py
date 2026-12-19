import random
import re
from dataclasses import replace

import pytest

from spcap.data.captions import CAPTION_FORMAT, caption_sentences, caption_text, emit_caption
from spcap.data.relations import PHRASE, RULE_VERSION, STACK_PHRASE, RelationParams, SceneObject, build_scene
from spcap.data.text import NUMBER_WORDS, article, display_name, number_word, plural, with_article

P = RelationParams()


def o(uid, label, box, depth=3.0):
    return SceneObject(uid, label, box, (box[2] - box[0]) * (box[3] - box[1]), depth, 0.9)


def test_text_helpers():
    assert article("apple") == "an" and article("cup") == "a"
    assert plural("person") == "people" and plural("bus") == "buses" and plural("cup") == "cups"
    assert plural("pair of scissors") == "pairs of scissors" and plural("baby") == "babies"
    assert display_name("skis") == "ski" and display_name("scissors") == "pair of scissors"
    assert number_word(3) == "three"


def test_caption_two_classes_one_direction():
    # equal areas: tie broken by class name, so 'bowl' is the subject; the inverse sentence is gone
    sc = build_scene([o(0, "cup", (200, 0, 300, 100)), o(1, "bowl", (0, 0, 100, 100))], 640, 480, P)
    assert caption_text(sc) == "a bowl is to the left of a cup."


def test_subject_is_the_smaller_object_and_relations_are_joined():
    small, big = o(0, "cup", (500, 300, 540, 330)), o(1, "table", (0, 0, 300, 200))
    sc = build_scene([small, big], 640, 480, P)
    assert caption_text(sc) == "a cup is to the right of and below a table."
    sc = build_scene([o(0, "table", (0, 0, 300, 200)), o(1, "cup", (500, 300, 540, 330))], 640, 480, P)
    assert caption_text(sc) == "a cup is to the right of and below a table."  # uid order does not matter


def test_one_direction_per_pair_on_random_scenes():
    rng = random.Random(7)
    labels = ["cup", "bowl", "dog", "bus"]
    total = 0
    for _ in range(200):
        objs = []
        for i in range(4):
            x, y = rng.uniform(0, 500), rng.uniform(0, 400)
            objs.append(o(i, labels[i], (x, y, x + rng.uniform(20, 150), y + rng.uniform(20, 150)), rng.uniform(1, 8)))
        sc = build_scene(objs, 640, 480, P)
        (s,) = emit_caption(sc, "i", 1) or [{"triples": []}]
        seen = set()
        for subj, rel, anchor in s["triples"]:
            assert subj != anchor and (anchor, subj) not in seen  # no inverse pair
            seen.add((subj, anchor))
            total += 1
    assert total > 50


def test_two_instances_of_a_class_give_one_class_pair_sentence():
    # two people of different areas, both to the left of one larger table: ONE sentence, no reversed triple
    table = o(0, "dining table", (400, 100, 640, 300))
    tall, small = o(1, "person", (0, 100, 80, 300)), o(2, "person", (100, 150, 150, 250))
    sc = build_scene([table, tall, small], 640, 480, P)
    assert caption_text(sc).count("is") == 1 and "person" in caption_text(sc)  # a stack sentence may be absent
    (s,) = emit_caption(sc, "i", 1)
    assert s["triples"] == [["person", "left", "dining table"]]
    assert not [t for t in s["triples"] if t[0] == "dining table"]
    assert caption_text(build_scene([small, table, tall], 640, 480, P)) == caption_text(sc)  # input order is irrelevant


def test_conflicting_axis_across_instances_is_not_stated():
    # one person on each side of the table: left and right both hold for the class pair, so neither is stated
    table = o(0, "dining table", (200, 100, 440, 300))
    left, right = o(1, "person", (0, 150, 60, 250)), o(2, "person", (560, 150, 620, 250))
    text = caption_text(build_scene([table, left, right], 640, 480, P))
    assert "to the left of" not in text and "to the right of" not in text
    assert "there is a" in text or "side by side" in text  # no relation sentence left: fallback or stack only


def test_class_pair_triples_are_unique_and_output_is_deterministic():
    rng = random.Random(11)
    labels = ["cup", "cup", "bowl", "bowl", "dog", "dog"]
    seen_pairs = 0
    for _ in range(300):
        objs = []
        for i, lab in enumerate(labels):
            x, y = rng.uniform(0, 500), rng.uniform(0, 400)
            objs.append(o(i, lab, (x, y, x + rng.uniform(20, 150), y + rng.uniform(20, 150)), rng.uniform(1, 8)))
        sc = build_scene(objs, 640, 480, replace(P, n_big_items=6))
        triples = [tuple(t) for s in emit_caption(sc, "i", 1) for t in s.get("triples", [])]
        assert len(triples) == len(set(triples))  # (cup, above, bowl) at most once
        classes = {(a, b) for a, _, b in triples}
        assert not any((b, a) in classes for a, b in classes)  # one subject class per class pair
        axes = {
            (a, b, {"left": "x", "right": "x", "above": "y", "below": "y", "behind": "z", "front": "z"}[r])
            for a, r, b in triples
        }
        assert len(axes) == len(triples)  # never both directions of an axis
        seen_pairs += len(classes)
        assert emit_caption(sc, "i", 1) == emit_caption(sc, "i", 1)
    assert seen_pairs > 100


def test_caption_single_object():
    sc = build_scene([o(0, "apple", (0, 0, 100, 100))], 640, 480, P)
    assert caption_text(sc) == "there is an apple."


def test_versions_and_subset_default_are_pinned():
    assert RULE_VERSION == "v3" and CAPTION_FORMAT == "v3"
    # subset selection (data/subset.py) builds scenes with RelationParams() defaults, not the config: changing this
    # default silently changes the subset and the pinned test manifest. n for captions lives in configs/default.yaml.
    assert RelationParams().n_big_items == 4


def test_caption_same_class_stack_and_mixed():
    row = [o(i, "cup", (i * 100, 0, i * 100 + 50, 50)) for i in range(3)]
    assert caption_sentences(build_scene(row, 640, 480, P)) == ["cups side by side"]  # no count word
    vert = [o(0, "person", (0, 0, 50, 50)), o(1, "person", (0, 100, 50, 150))]
    assert caption_text(build_scene(vert, 640, 480, P)) == "people one on top of the other."


def test_unrelated_objects_get_existential_fallback_largest_first():
    sc = build_scene(
        [o(0, "cup", (0, 0, 100, 100)), o(1, "bowl", (10, 10, 90, 90)), o(2, "cup", (10, 10, 30, 30))], 640, 480, P
    )
    assert not sc.relations and not sc.stacks
    assert caption_text(sc) == "there is a cup. there is a bowl."  # distinct names, merged, area order
    (s,) = emit_caption(sc, "img", 1)
    assert s["triples"] == [] and s["complete"] is True and s["n_dropped"] == 0


def test_scene_without_used_objects_gives_no_sample():
    assert emit_caption(build_scene([], 640, 480, P), "img", 1) == []
    low = build_scene([SceneObject(0, "cup", (0, 0, 50, 50), 2500.0, 3.0, 0.1)], 640, 480, P)
    assert low.n_used == 0 and emit_caption(low, "img", 1) == []


def test_emit_records_counts():
    sc = build_scene([o(0, "cup", (200, 0, 300, 100)), o(1, "bowl", (0, 0, 100, 100))], 640, 480, P)
    (s,) = emit_caption(sc, "img", 1)
    assert s["image_id"] == "img" and s["n_detected"] == 2 and s["n_used"] == 2
    assert s["triples"] == [["bowl", "left", "cup"]] and s["truncated"] is False and s["n_sentences_dropped"] == 0


def test_incomplete_scene_is_captioned_and_flagged():
    objs = [o(i, "cup", (i * 100, 0, i * 100 + 50, 50)) for i in range(5)]  # 5 eligible, 4 used: not_top_n
    sc = build_scene(objs, 640, 480, P)
    assert not sc.complete
    (s,) = emit_caption(sc, "img", 1)
    assert s["caption"] == "cups side by side." and s["complete"] is False and s["n_dropped"] == 1
    assert s["n_detected"] == 5 and s["n_used"] == 4


def row_scene():
    # four classes left to right with strictly decreasing area (distinct subjects) and similar depth
    return build_scene(
        [
            o(0, "cup", (0, 0, 40, 40)),
            o(1, "bowl", (100, 0, 160, 60)),
            o(2, "dog", (250, 0, 330, 80)),
            o(3, "bus", (450, 0, 560, 110)),
        ],
        640,
        480,
        P,
    )


def test_budget_drops_whole_trailing_sentences_deterministically():
    sc = row_scene()
    full = emit_caption(sc, "i", 1)[0]
    sentences = full["caption"].rstrip(".").split(". ")
    assert len(sentences) > 3 and not full["truncated"]
    limit = len(" ".join(sentences[:3]).split())
    cut = emit_caption(sc, "i", 1, max_words=limit)[0]
    assert cut["caption"] == ". ".join(sentences[:3]) + "." and cut["truncated"]
    assert cut["n_sentences_dropped"] == len(sentences) - 3
    assert cut == emit_caption(sc, "i", 1, max_words=limit)[0]
    assert emit_caption(sc, "i", 1, max_words=limit + 1)[0]["caption"] == cut["caption"]  # never mid-sentence
    assert emit_caption(sc, "i", 1, max_words=1) == [{"image_id": "i", "budget_empty": True}]  # flagged, not silent


def test_no_sentence_is_not_budget_empty():
    # budget_empty counting is covered in test_assemble; a scene with no sentence at all is just no sample
    sc = build_scene([], 640, 480, P)
    assert emit_caption(sc, "img", 1, max_words=1) == []


def rebuilt_relation_sentences(s):
    """Relation sentences re-created from the record's triples, in triple order."""
    from spcap.data.relations import PHRASE

    grouped: dict[tuple[str, str], list[str]] = {}
    for subj, rel, anchor in s["triples"]:
        grouped.setdefault((subj, anchor), []).append(PHRASE[rel])
    return [f"{with_article(a)} is {' and '.join(ph)} {with_article(b)}" for (a, b), ph in grouped.items()]


def test_stack_plus_relation_and_solo_cases():
    scene = build_scene(
        [o(0, "cup", (0, 0, 50, 50)), o(1, "cup", (100, 0, 150, 50)), o(2, "table", (300, 200, 600, 450))], 640, 480, P
    )
    (s,) = emit_caption(scene, "i", 1)
    sentences = s["caption"].rstrip(".").split(". ")
    assert sentences[-1] == "cups side by side"
    assert sentences[:-1] == rebuilt_relation_sentences(s) and s["triples"]
    (solo,) = emit_caption(build_scene([o(0, "apple", (0, 0, 100, 100))], 640, 480, P), "i", 1)
    assert solo["caption"] == "there is an apple." and solo["triples"] == []


def test_triples_round_trip_with_the_text():
    rng = random.Random(3)
    labels = ["cup", "bowl", "dog", "bus"]
    checked = 0
    for _ in range(100):
        objs = []
        for i in range(4):
            x, y = rng.uniform(0, 500), rng.uniform(0, 400)
            objs.append(o(i, labels[i], (x, y, x + rng.uniform(20, 150), y + rng.uniform(20, 150)), rng.uniform(1, 8)))
        for limit in (None, 14):
            for s in emit_caption(build_scene(objs, 640, 480, P), "i", 1, max_words=limit):
                if s.get("budget_empty"):
                    continue
                rebuilt = rebuilt_relation_sentences(s)
                relation_sentences = [x for x in s["caption"].rstrip(".").split(". ") if " is " in x]
                assert rebuilt == relation_sentences  # same sentences, same order
                checked += len(rebuilt)
    assert checked > 50


def _hidden(reason):
    """(hidden same-class object, params) that is dropped for `reason` next to the cups and the table."""
    if reason == "low_score":
        return SceneObject(9, "cup", (0, 300, 50, 350), 2500.0, 3.0, 0.4), P
    if reason == "big_box":
        return SceneObject(9, "cup", (0, 0, 630, 470), 296100.0, 3.0, 0.9), P
    return SceneObject(9, "cup", (0, 300, 20, 310), 10.0, 3.0, 0.9), replace(P, n_big_items=3)


@pytest.mark.parametrize("reason", ["low_score", "big_box", "not_top_n"])
def test_hidden_same_class_object_cannot_change_caption_or_triples(reason):
    base = [o(0, "cup", (0, 0, 50, 50)), o(1, "cup", (100, 0, 150, 50)), o(2, "table", (300, 200, 600, 450))]
    hidden, p = _hidden(reason)
    plain = build_scene(base, 640, 480, p)
    with_hidden = build_scene([*base, hidden], 640, 480, p)
    assert plain.complete and with_hidden.dropped == [(9, "cup", reason)] and not with_hidden.complete
    (a,) = emit_caption(plain, "i", 1)
    (b,) = emit_caption(with_hidden, "i", 1)
    assert a["caption"] == b["caption"] and a["triples"] == b["triples"]
    assert "cups side by side" in b["caption"] and b["triples"]  # stack and relation both present
    assert b["complete"] is False and b["n_dropped"] == 1 and a["complete"] is True


def test_no_number_word_or_digit_in_any_caption():
    rng = random.Random(11)
    labels = ["cup", "cup", "bowl", "person", "person"]
    words = set(NUMBER_WORDS)
    fixed = sorted([*PHRASE.values(), *STACK_PHRASE.values()], key=len, reverse=True)
    checked = 0
    for _ in range(300):
        objs = []
        for i in range(5):
            x, y = rng.uniform(0, 500), rng.uniform(0, 400)
            objs.append(o(i, labels[i], (x, y, x + rng.uniform(20, 150), y + rng.uniform(20, 150)), rng.uniform(1, 8)))
        for s in emit_caption(build_scene(objs, 640, 480, P), "i", 1):
            text = s["caption"]
            for phrase in fixed:  # 'one on top of the other' is template text, not a count
                text = text.replace(phrase, " ")
            assert not re.search(r"\d", text) and not words & set(text.replace(".", "").split())
            checked += 1
    assert checked > 100
