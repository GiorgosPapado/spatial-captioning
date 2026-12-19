import itertools
import random

import pytest

from spcap.data.relations import (
    INVERSE,
    RULE_VERSION,
    RelationParams,
    SceneObject,
    build_scene,
    directed_relations,
    relations_of,
    select_objects,
)

P = RelationParams()


def obj(uid, label, box, depth=3.0, area=None, score=0.9):
    x0, y0, x1, y1 = box
    return SceneObject(uid, label, box, area if area is not None else (x1 - x0) * (y1 - y0), depth, score)


def rels(objs, p=P):
    return {(r.subj, r.rel, r.obj) for r in relations_of(objs, p)}


def test_right_and_left_both_directions():
    a, b = obj(0, "cup", (200, 100, 300, 200)), obj(1, "bowl", (0, 100, 100, 200))
    assert rels([a, b]) == {(0, "right", 1), (1, "left", 0)}


def test_below_and_above_both_directions():
    a, b = obj(0, "cup", (100, 200, 200, 300)), obj(1, "bowl", (100, 0, 200, 100))
    assert rels([a, b]) == {(0, "below", 1), (1, "above", 0)}


def test_behind_and_front_by_depth_only():
    a, b = obj(0, "cup", (100, 100, 200, 200), depth=5.0), obj(1, "bowl", (100, 100, 200, 200), depth=3.0)
    assert rels([a, b]) == {(0, "behind", 1), (1, "front", 0)}


def test_depth_difference_threshold_is_strict():
    box = (100, 100, 200, 200)
    assert P.depth_diff == 1.5
    assert rels([obj(0, "a", box, depth=4.5), obj(1, "b", box, depth=3.0)]) == set()  # exactly 1.5
    assert rels([obj(0, "a", box, depth=4.51), obj(1, "b", box, depth=3.0)]) == {(0, "behind", 1), (1, "front", 0)}
    assert rels([obj(0, "a", box, depth=3.9), obj(1, "b", box, depth=3.0)]) == set()  # v1 would have fired


def test_depth_close_blocks_left_right_but_not_behind():
    a, b = obj(0, "cup", (200, 100, 300, 200), depth=9.0), obj(1, "bowl", (0, 100, 100, 200), depth=3.0)
    assert rels([a, b]) == {(0, "behind", 1), (1, "front", 0)}


def test_overlap_threshold_needs_enough_separation():
    # widths 100+100, centre distance 60 -> 0.30 < 0.325 : no relation; 70 -> 0.35 : relation
    near = [obj(0, "a", (60, 0, 160, 100)), obj(1, "b", (0, 0, 100, 100))]
    assert rels(near) == set()
    ok = [obj(0, "a", (70, 0, 170, 100)), obj(1, "b", (0, 0, 100, 100))]
    assert rels(ok) == {(0, "right", 1), (1, "left", 0)}


def test_far_threshold_on_the_other_axis():
    a, b = obj(0, "a", (200, 1000, 300, 1010)), obj(1, "b", (0, 0, 100, 10))  # dy/(h sum) = 50 > 3.2
    assert "right" not in {r for _, r, _ in rels([a, b])}


def test_edges_must_both_shift():
    a, b = obj(0, "a", (150, 0, 190, 100)), obj(1, "b", (0, 0, 100, 100))  # a is inside b's x-range on one edge
    wide = obj(2, "c", (0, 0, 400, 100))
    assert directed_relations(a, wide, P) == []
    assert directed_relations(a, b, P) == ["right"]


def test_symmetry_on_random_scenes():
    rng = random.Random(1)
    for _ in range(200):
        objs = []
        for i in range(4):
            x, y = rng.uniform(0, 500), rng.uniform(0, 400)
            objs.append(obj(i, "cup", (x, y, x + rng.uniform(20, 150), y + rng.uniform(20, 150)), rng.uniform(1, 8)))
        found = rels(objs)
        for s, r, o in found:
            assert (o, INVERSE[r], s) in found
        for a, b in itertools.permutations(objs, 2):
            kinds = {r for s, r, o in found if (s, o) == (a.uid, b.uid)}
            assert not ({"left", "right"} <= kinds or {"above", "below"} <= kinds or {"behind", "front"} <= kinds)


def test_select_filters_and_top_n_with_counts():
    big = obj(0, "table", (0, 0, 640, 440))  # 0.9 * 640*480 = 276480 ; box 281600 > -> dropped
    exact = obj(9, "wall", (0, 0, 640, 432))  # box 276480 == limit -> kept
    low = obj(1, "cup", (10, 10, 50, 50), score=0.40)
    smalls = [obj(10 + i, "cup", (10 + 60 * i, 10, 50 + 60 * i, 50)) for i in range(5)]
    sc = select_objects([big, exact, low, *smalls], 640, 480, P)
    assert sc.n_detected == 8 and sc.n_eligible == 6 and sc.n_used == 4 and not sc.complete
    assert sc.used[0].uid == 9
    reasons = {u: why for u, _, why in sc.dropped}
    assert reasons[0] == "big_box" and reasons[1] == "low_score" and list(reasons.values()).count("not_top_n") == 2


def test_max_box_frac_is_configurable():
    o = obj(0, "table", (0, 0, 640, 400))  # 0.83 of the image
    assert select_objects([o], 640, 480, RelationParams(max_box_frac=0.8)).n_eligible == 0
    assert select_objects([o], 640, 480, P).n_eligible == 1


def test_single_object_is_solo_and_has_no_relations():
    sc = build_scene([obj(0, "cup", (10, 10, 60, 60))], 640, 480, P)
    assert sc.solo and sc.relations == [] and sc.complete


def test_same_class_stacks_by_kind_and_component():
    row = [obj(i, "cup", (i * 100, 0, i * 100 + 50, 50)) for i in range(3)]
    sc = build_scene(row, 640, 480, P)
    assert [(s.label, s.kind, s.uids) for s in sc.stacks] == [("cup", "h", (0, 1, 2))]
    col = [obj(0, "dog", (0, 0, 50, 50)), obj(1, "dog", (0, 100, 50, 150))]
    assert [(s.kind, s.uids) for s in build_scene(col, 640, 480, P).stacks] == [("v", (0, 1))]
    z = [obj(0, "car", (0, 0, 50, 50), depth=6.0), obj(1, "car", (0, 0, 50, 50), depth=2.0)]
    assert [(s.kind, s.uids) for s in build_scene(z, 640, 480, P).stacks] == [("z", (0, 1))]


def test_different_classes_make_no_stack():
    sc = build_scene([obj(0, "cup", (0, 0, 50, 50)), obj(1, "bowl", (200, 0, 250, 50))], 640, 480, P)
    assert sc.stacks == [] and len(sc.relations) == 2


def test_missing_depth_skips_depth_rules():
    a = SceneObject(0, "a", (100, 100, 200, 200), 1.0, None)
    b = SceneObject(1, "b", (100, 100, 200, 200), 1.0, 3.0)
    assert directed_relations(a, b, P) == []


def test_rule_version_and_defaults():
    assert RULE_VERSION == "v3" and P.min_score == 0.6 and P.container_iom == 0.8


def test_min_score_drop_makes_scene_incomplete():
    low, ok = obj(0, "cup", (0, 0, 50, 50), score=0.59), obj(1, "bowl", (200, 0, 250, 50), score=0.6)
    sc = build_scene([low, ok], 640, 480, P)
    assert sc.dropped == [(0, "cup", "low_score")] and not sc.complete and sc.n_used == 1


TABLE = (0, 0, 400, 100)


@pytest.mark.parametrize(
    ("cup_box", "suppressed"),
    [
        ((364, 40, 404, 60), True),  # iom 0.9, shifted right of the table centre: right/left suppressed
        ((368, 40, 408, 60), True),  # iom 0.8 exactly: boundary is inclusive
        ((372, 40, 412, 60), False),  # iom 0.7 < 0.8: still left/right
        ((500, 40, 540, 60), False),  # disjoint: still left/right
    ],
)
def test_container_suppresses_left_right(cup_box, suppressed):
    cup, table = obj(0, "cup", cup_box), obj(1, "table", TABLE)
    assert directed_relations(cup, table, P) == ["right"]  # the raw rule fires either way
    kinds = {r for _, r, _ in rels([cup, table])}
    assert (kinds & {"left", "right"} == set()) is suppressed
    assert rels([cup, table], RelationParams(container_iom=1.01)) >= {(0, "right", 1), (1, "left", 0)}


def test_container_keeps_depth_relations():
    cup, table = obj(0, "cup", (364, 80, 404, 100), depth=5.0), obj(1, "table", TABLE, depth=3.0)
    kinds = {r for _, r, _ in rels([cup, table])}
    assert kinds == {"behind", "front"}


def test_params_from_config_accepts_original_name():
    p = RelationParams.from_config({"depth_enough_difference": 0.5, "overlap": 0.4, "unknown": 1})
    assert p.depth_diff == 0.5 and p.overlap == 0.4
