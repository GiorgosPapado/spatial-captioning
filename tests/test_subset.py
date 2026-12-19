import json
import random

import pytest

from spcap.data.subset import SubsetConfig, assert_disjoint, run_selection, select_split

CATS = [{"id": i + 1, "name": n} for i, n in enumerate(["person", "cup", "bowl", "dog", "car", "chair", "book"])]


def make_coco(split, n_images, seed, id0):
    rng = random.Random(seed)
    images, anns = [], []
    aid = id0 * 1000
    for k in range(n_images):
        iid = id0 + k
        w, h = 640, 480
        images.append({"id": iid, "file_name": f"COCO_{split}2014_{iid:012d}.jpg", "width": w, "height": h})
        n = rng.randint(2, 4)
        for _ in range(n):
            bw, bh = rng.randint(80, 200), rng.randint(80, 200)
            x, y = rng.randint(0, w - bw), rng.randint(0, h - bh)
            # person is very common, to exercise the per-class cap
            cat = 1 if rng.random() < 0.6 else rng.randint(2, 7)
            aid += 1
            anns.append(
                {
                    "id": aid,
                    "image_id": iid,
                    "category_id": cat,
                    "bbox": [x, y, bw, bh],
                    "area": bw * bh * 0.7,
                    "iscrowd": 0,
                }
            )
    return {"images": images, "annotations": anns, "categories": CATS}


def add_bad_images(coco, split, base):
    def im(i, w=640, h=480):
        d = {"id": base + i, "file_name": f"COCO_{split}2014_{base + i:012d}.jpg", "width": w, "height": h}
        coco["images"].append(d)
        return d["id"]

    def ann(iid, box, area=None, crowd=0, cat=2):
        coco["annotations"].append(
            {
                "id": 10**8 + len(coco["annotations"]),
                "image_id": iid,
                "category_id": cat,
                "bbox": box,
                "area": area or box[2] * box[3] * 0.7,
                "iscrowd": crowd,
            }
        )

    tiny = im(1, 200, 150)
    ann(tiny, [0, 0, 80, 80]), ann(tiny, [100, 60, 80, 80])
    single = im(2)
    ann(single, [0, 0, 100, 100])
    crowd = im(3)
    ann(crowd, [0, 0, 100, 100]), ann(crowd, [200, 0, 100, 100]), ann(crowd, [400, 0, 100, 100], crowd=1)
    full = im(4)
    ann(full, [0, 0, 620, 470]), ann(full, [200, 0, 100, 100])
    return {tiny, single, crowd, full}


@pytest.fixture
def cfg():
    return SubsetConfig(min_side=300, class_cap_frac=0.5, max_per_multiset=50)


def test_filters_reject_bad_images(cfg):
    coco = make_coco("train", 40, 1, 1000)
    bad = add_bad_images(coco, "train", 5000)
    res = select_split(coco, "train", 1000, cfg)
    got = {i["image_id"] for i in res["images"]}
    assert not got & bad
    assert res["meta"]["filter_rejects"]["min_resolution"] == 1
    assert res["meta"]["filter_rejects"]["has_crowd_annotation"] == 1
    assert res["meta"]["filter_rejects"]["near_full_image_box"] == 1
    assert res["meta"]["filter_rejects"]["instance_count"] == 1


def test_deterministic_and_count(cfg):
    coco = make_coco("train", 120, 2, 1000)
    a = select_split(coco, "train", 30, cfg)
    b = select_split(coco, "train", 30, cfg)
    assert a["images"] == b["images"] and len(a["images"]) == 30
    assert len({i["image_id"] for i in a["images"]}) == 30
    assert all(i["reasons"] and "score" in i and i["tags"] for i in a["images"])


def test_class_cap_limits_person(cfg):
    coco = make_coco("train", 300, 4, 1000)
    small = SubsetConfig(**{**cfg.__dict__, "class_cap_frac": 0.3})
    res = select_split(coco, "train", 40, small)
    strict = [i for i in res["images"] if not i["components"].get("cap_relaxed")]
    with_person = sum("person" in i["categories"] for i in strict)
    assert with_person <= 12 and len(strict) > 0
    with_person = sum("person" in i["categories"] for i in res["images"])
    plain = select_split(coco, "train", 40, SubsetConfig(**{**cfg.__dict__, "class_cap_frac": 1.0}))
    assert with_person <= sum("person" in i["categories"] for i in plain["images"])


def test_no_duplicate_layouts(cfg):
    coco = make_coco("train", 100, 5, 1000)
    # clone image 1000 with a new id: identical categories and layout
    clone_id = 9999
    coco["images"].append({**coco["images"][0], "id": clone_id, "file_name": f"COCO_train2014_{clone_id:012d}.jpg"})
    for a in [a for a in coco["annotations"] if a["image_id"] == 1000]:
        coco["annotations"].append({**a, "id": a["id"] + 10**7, "image_id": clone_id})
    res = select_split(coco, "train", 100, cfg)
    ids = {i["image_id"] for i in res["images"]}
    assert not ({1000, clone_id} <= ids)


def test_wrong_split_name_rejected(cfg):
    with pytest.raises(ValueError):
        select_split(make_coco("val", 10, 6, 1000), "train", 5, cfg)


def test_val_and_train_disjoint_and_files_written(tmp_path, cfg):
    ann = tmp_path / "ann"
    ann.mkdir()
    (ann / "instances_train2014.json").write_text(json.dumps(make_coco("train", 80, 7, 1000)))
    (ann / "instances_val2014.json").write_text(json.dumps(make_coco("val", 40, 8, 500000)))
    cfg.n_train, cfg.n_val = 30, 10
    res = run_selection(ann, tmp_path / "out", cfg)
    train = json.loads((tmp_path / "out" / "subset_train.json").read_text())
    val = json.loads((tmp_path / "out" / "subset_val.json").read_text())
    assert len(train["images"]) == 30 and len(val["images"]) == 10
    assert all("_val2014_" in i["file_name"] for i in val["images"])
    assert not {i["image_id"] for i in train["images"]} & {i["image_id"] for i in val["images"]}
    report = (tmp_path / "out" / "subset_report.md").read_text()
    assert "Class histogram" in report and "Relation geometry" in report
    assert set(res) == {"train", "val"}


def test_subset_candidates_do_not_depend_on_v2_rule_values(cfg):
    """Rule v2 (depth_diff, min_score, container rule) must not change subset selection: geometry_tags and
    candidates_from_coco give identical output for the defaults and for the v1 values."""
    from dataclasses import asdict

    from spcap.data.relations import RelationParams
    from spcap.data.subset import candidates_from_coco

    coco = make_coco("train", 60, seed=5, id0=1000)
    v1 = RelationParams(depth_diff=0.8, min_score=0.45)
    new, stats_new = candidates_from_coco(coco, cfg, RelationParams())
    old, stats_old = candidates_from_coco(coco, cfg, v1)
    assert new and [asdict(c) for c in new] == [asdict(c) for c in old] and stats_new == stats_old
    assert {t for c in new for t in c.tags} & {"left_right", "above_below"}  # the tags are actually exercised


def test_assert_disjoint_detects_overlap():
    with pytest.raises(AssertionError):
        assert_disjoint([{"image_id": 1, "file_name": "a"}], [{"image_id": 1, "file_name": "b"}])


@pytest.mark.parametrize(
    "a,b,c,ok",
    [
        ([(1, "a")], [(2, "b")], [(3, "c")], True),
        ([(1, "a")], [(2, "b")], [(1, "x")], False),  # id shared by the 1st and 3rd split
        ([(1, "a")], [(2, "b")], [(3, "b")], False),  # file name shared by the 2nd and 3rd split
    ],
)
def test_assert_disjoint_over_n_splits(a, b, c, ok):
    def mk(rows):
        return [{"image_id": i, "file_name": n} for i, n in rows]

    if ok:
        assert_disjoint(mk(a), mk(b), mk(c))
    else:
        with pytest.raises(AssertionError):
            assert_disjoint(mk(a), mk(b), mk(c))


def test_box_iom_is_shared_and_matches_definition():
    from spcap.data import subset
    from spcap.data.relations import box_iom

    assert subset.box_iom is box_iom and not hasattr(subset, "_iom")
    assert box_iom((0, 0, 10, 10), (5, 5, 20, 20)) == pytest.approx(25 / 100)
    assert box_iom((0, 0, 10, 10), (2, 2, 4, 4)) == 1.0
    assert box_iom((0, 0, 10, 10), (10, 0, 20, 10)) == 0.0


def _val_and_selection(cfg):
    from spcap.data.subset import select_test

    coco = make_coco("val", 150, 9, 500000)
    val = select_split(coco, "val", 20, cfg)["images"]
    return coco, val, select_test


def test_select_test_deterministic_disjoint_and_eligible(cfg):
    coco, val, select_test = _val_and_selection(cfg)
    a = select_test(coco, val, 40, cfg)
    b = select_test(coco, val, 40, cfg)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True) and len(a["images"]) == 40
    assert_disjoint(val, a["images"])
    assert all("_val2014_" in i["file_name"] for i in a["images"])
    assert a["meta"]["salt"] == "test" and a["meta"]["seed"] == 42
    assert a["meta"]["constants"] == {"TEST_N": 1000, "TEST_SEED": 42, "TEST_SALT": "test"}
    other_seed = select_test(coco, val, 40, cfg, seed=43)
    assert [i["image_id"] for i in other_seed["images"]] != [i["image_id"] for i in a["images"]]
    from spcap.data.subset import candidates_from_coco

    eligible = {c.image_id for c in candidates_from_coco(coco, cfg)[0]}
    assert {i["image_id"] for i in a["images"]} <= eligible


def test_select_test_excludes_val_by_name_even_with_different_id(cfg):
    coco, val, select_test = _val_and_selection(cfg)
    clash = {"image_id": -1, "file_name": coco["images"][0]["file_name"]}
    res = select_test(coco, [*val, clash], 1000, cfg, allow_short=True)
    assert coco["images"][0]["id"] not in {i["image_id"] for i in res["images"]}


def test_select_test_fails_when_short_unless_allowed(cfg):
    coco, val, select_test = _val_and_selection(cfg)
    with pytest.raises(ValueError, match="allow_short"):
        select_test(coco, val, 1000, cfg)
    assert len(select_test(coco, val, 1000, cfg, allow_short=True)["images"]) < 1000


def test_run_selection_rejects_val_containing_test_id(tmp_path, cfg):
    ann = tmp_path / "ann"
    ann.mkdir()
    val_coco = make_coco("val", 40, 8, 500000)
    (ann / "instances_val2014.json").write_text(json.dumps(val_coco))
    cfg.n_val = 10
    clean = run_selection(ann, tmp_path / "o1", cfg, ("val",))
    picked = clean["val"]["images"][0]
    manifest = tmp_path / "test_val2014.json"
    manifest.write_text(json.dumps({"images": [{"image_id": picked["image_id"], "file_name": "x.jpg"}]}))
    with pytest.raises(AssertionError, match="overlap"):
        run_selection(ann, tmp_path / "o2", cfg, ("val",), manifest)
    assert not (tmp_path / "o2" / "subset_val.json").exists()
    # an absent manifest is skipped (logged), not an error
    run_selection(ann, tmp_path / "o3", cfg, ("val",), tmp_path / "missing.json")


def test_select_test_rejects_train_annotations(cfg):
    from spcap.data.subset import select_test

    with pytest.raises(ValueError):
        select_test(make_coco("train", 10, 3, 1000), [], 5, cfg)
