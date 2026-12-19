"""Near-duplicate detection (pHash) on synthetic images, the exclusion list, and its use by train/eval readers."""

import hashlib
import json

import numpy as np
import pytest

pytest.importorskip("PIL")
from PIL import Image  # noqa: E402

from spcap.data import dedup  # noqa: E402
from spcap.data.captions import CAPTION_FORMAT  # noqa: E402
from spcap.data.relations import RULE_VERSION  # noqa: E402
from spcap.eval import evaluate  # noqa: E402
from spcap.training import data  # noqa: E402


def _base(seed: int, size=(160, 120)) -> Image.Image:
    """A smooth random image: low-frequency blobs, so the hash is stable under mild edits and differs per seed."""
    rng = np.random.default_rng(seed)
    small = rng.integers(0, 255, (6, 8, 3), dtype=np.uint8)
    return Image.fromarray(small).resize(size, Image.BICUBIC)


def _perturbed(img: Image.Image) -> Image.Image:
    arr = np.asarray(img, dtype=np.int16)
    noise = np.random.default_rng(99).integers(-6, 7, arr.shape)
    out = Image.fromarray(np.clip(arr + noise, 0, 255).astype(np.uint8))
    return out.resize((int(img.width * 0.8), int(img.height * 0.8)), Image.BILINEAR)  # rescale + noise


def test_phash_is_64_bits_and_deterministic():
    h = dedup.phash(_base(1))
    assert h.dtype == np.uint8 and h.shape == (8,)
    assert np.array_equal(h, dedup.phash(_base(1)))


def test_near_duplicate_pairs_are_accepted():
    for seed in range(5):
        img = _base(seed)
        assert dedup.hamming(dedup.phash(img), dedup.phash(_perturbed(img))) <= dedup.DEFAULT_MAX_DISTANCE


def test_different_images_are_rejected():
    hashes = [dedup.phash(_base(s)) for s in range(10)]
    dists = [dedup.hamming(hashes[i], hashes[j]) for i in range(10) for j in range(i + 1, 10)]
    assert min(dists) > dedup.DEFAULT_MAX_DISTANCE


def _make_splits(tmp_path):
    """train: a0,a1; test: a0 twin (t_dup) + fresh (t_new); val: a1 twin (v_dup), t_new twin (v_t), fresh (v_new)."""
    imgs = {
        "train": {"a0.jpg": _base(0), "a1.jpg": _base(1)},
        "test": {"t_dup.jpg": _perturbed(_base(0)), "t_new.jpg": _base(20)},
        "val": {"v_dup.jpg": _perturbed(_base(1)), "v_t.jpg": _perturbed(_base(20)), "v_new.jpg": _base(30)},
    }
    entries, dirs = {}, {}
    for split, files in imgs.items():
        d = tmp_path / f"img_{split}"
        d.mkdir()
        for name, im in files.items():
            im.save(d / name, quality=100)
        dirs[split] = d
        entries[split] = [{"image_id": i, "file_name": n} for i, n in enumerate(sorted(files))]
    return dirs, entries


def test_build_exclusions_drops_the_lower_priority_member_of_each_cross_split_pair(tmp_path):
    dirs, entries = _make_splits(tmp_path)
    doc = dedup.build_exclusions(dirs, entries)
    dropped = {(r["split"], r["file_name"]) for r in doc["exclude"]}
    # train twin of test -> test drops; train twin of val -> val drops; val/test twin -> val drops (test kept)
    assert dropped == {("test", "t_dup.jpg"), ("val", "v_dup.jpg"), ("val", "v_t.jpg")}
    assert doc["meta"]["n_excluded"] == {"test": 1, "train": 0, "val": 2}
    assert not any(r["split"] == "train" for r in doc["exclude"])


def test_build_exclusions_is_deterministic_and_written_as_lf_json(tmp_path):
    dirs, entries = _make_splits(tmp_path)
    t1 = dedup.write_exclusions(dedup.build_exclusions(dirs, entries), tmp_path / "a" / "x.json")
    t2 = dedup.write_exclusions(dedup.build_exclusions(dirs, entries), tmp_path / "b" / "x.json")
    assert t1 == t2 and "\r" not in t1
    assert (tmp_path / "a" / "x.json").read_bytes() == t1.encode()


def test_missing_image_raises_instead_of_skipping(tmp_path):
    dirs, entries = _make_splits(tmp_path)
    entries["val"].append({"image_id": 99, "file_name": "gone.jpg"})
    with pytest.raises(FileNotFoundError, match="gone.jpg"):
        dedup.build_exclusions(dirs, entries)


def test_unknown_split_name_raises(tmp_path):
    with pytest.raises(ValueError, match="unknown split"):
        dedup.build_exclusions({"dev": tmp_path}, {"dev": []})


def test_load_exclusions_rejects_wrong_version_and_malformed_rows(tmp_path):
    p = tmp_path / "e.json"
    p.write_text(json.dumps({"meta": {"version": "old"}, "exclude": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="version"):
        dedup.load_exclusions(p)
    p.write_text(
        json.dumps({"meta": {"version": dedup.EXCLUSION_VERSION}, "exclude": [{"split": "dev"}]}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="row 0"):
        dedup.load_exclusions(p)


def test_apply_exclusions_filters_only_the_named_split_and_refuses_empty():
    recs = [{"image_file": "a.jpg"}, {"image_file": "b.jpg"}]
    assert dedup.apply_exclusions(recs, None, "val") is recs
    assert dedup.apply_exclusions(recs, {"test": {"a.jpg"}}, "val") == recs
    assert dedup.apply_exclusions(recs, {"val": {"a.jpg"}}, "val") == [{"image_file": "b.jpg"}]
    with pytest.raises(ValueError, match="removes every val"):
        dedup.apply_exclusions(recs, {"val": {"a.jpg", "b.jpg"}}, "val")


def _rec(i, split):
    return {
        "image_id": f"img{i}",
        "coco_id": i,
        "image_file": f"f{i}.jpg",
        "split": split,
        "language": "en",
        "rule_version": RULE_VERSION,
        "caption_format": CAPTION_FORMAT,
        "caption": "a cup is to the left of a bowl.",
        "triples": [["cup", "left of", "bowl"]],
        "n_dropped": 0,
        "complete": True,
    }


def _write(tmp_path, name, split, n=3):
    d = tmp_path / name
    d.mkdir()
    (d / "captions.jsonl").write_text("".join(json.dumps(_rec(i, split)) + "\n" for i in range(n)), encoding="utf-8")
    (d / "prepare_data.manifest.json").write_text(json.dumps({"config": {"split": split}}), encoding="utf-8")
    return d


def test_training_reader_applies_the_exclusion_list_to_val(tmp_path):
    d = _write(tmp_path, "val", "val")
    rows = data.read_split(d, "val", excluded={"val": {"f1.jpg"}, "train": {"f0.jpg"}})
    assert [r["image_file"] for r in rows] == ["f0.jpg", "f2.jpg"]
    assert len(data.read_split(d, "val")) == 3


def test_eval_reader_applies_the_exclusion_list(tmp_path):
    d = _write(tmp_path, "val", "val")
    rows = evaluate.read_eval_records(d, "val", excluded={"val": {"f2.jpg"}})
    assert [r["image_file"] for r in rows] == ["f0.jpg", "f1.jpg"]


def test_test_split_must_equal_the_manifest_minus_the_excluded_images(tmp_path):
    d = _write(tmp_path, "test", "test")
    manifest = tmp_path / "m.json"
    manifest.write_text(json.dumps({"images": [{"image_id": i, "file_name": f"f{i}.jpg"} for i in range(3)]}))
    excluded = {"test": {"f1.jpg"}}
    records = evaluate.read_eval_records(d, "test", excluded=excluded)
    assert evaluate.check_test_manifest(manifest, records, "test", excluded)["n_images"] == 2
    with pytest.raises(ValueError, match="differ from the test manifest"):  # records filtered, manifest not
        evaluate.check_test_manifest(manifest, records, "test")


def test_run_evaluation_on_test_requires_the_exclusion_list(tmp_path):
    with pytest.raises(ValueError, match="run `dedup`"):
        evaluate.run_evaluation(
            {},
            captioner=None,
            checkpoint=tmp_path,
            data_dir=tmp_path,
            images_dir=tmp_path,
            train_dir=tmp_path,
            split="test",
            allow_test=True,
            test_manifest=tmp_path / "m.json",
            exclusions=tmp_path / "none.json",
            out=tmp_path / "r.json",
        )


def test_cli_dedup_writes_the_list_and_exclusion_path_resolves_from_data_root(tmp_path, monkeypatch):
    from spcap import cli

    dirs, entries = _make_splits(tmp_path)
    for s in ("train", "val", "test"):
        (tmp_path / f"{s}.json").write_text(json.dumps({"images": entries[s]}), encoding="utf-8")
    monkeypatch.setattr(cli, "_config", lambda args: ({}, tmp_path / "root"))
    out = tmp_path / "root" / "manifests" / "exclude_near_duplicates.json"
    argv = [
        "dedup",
        "--train-images",
        str(dirs["train"]),
        "--train-subset",
        str(tmp_path / "train.json"),
        "--val-images",
        str(dirs["val"]),
        "--val-subset",
        str(tmp_path / "val.json"),
        "--test-manifest",
        str(tmp_path / "test.json"),
    ]
    # the test split lives in its own dir in this fixture; point --val-images at a merged dir instead
    merged = tmp_path / "merged"
    merged.mkdir()
    for s in ("val", "test"):
        for f in dirs[s].iterdir():
            (merged / f.name).write_bytes(f.read_bytes())
    argv[argv.index("--val-images") + 1] = str(merged)
    assert cli.main(argv) == 0
    assert dedup.load_exclusions(out) == {"test": {"t_dup.jpg"}, "val": {"v_dup.jpg", "v_t.jpg"}}
    assert cli._exclusion_path({}, tmp_path / "root") == out
    with pytest.raises(SystemExit, match="select-test"):
        cli.main([*argv[:-1], str(tmp_path / "missing.json")])
    meta = json.loads(out.read_text(encoding="utf-8"))["meta"]
    assert meta["input_sha256"]["test"] == hashlib.sha256((tmp_path / "test.json").read_bytes()).hexdigest()
    with pytest.raises(SystemExit, match="0..64"):
        cli.main([*argv, "--max-distance", "99"])
    assert cli.main([*argv, "--max-distance", "0"]) == 0  # custom threshold: only identical hashes
    assert json.loads(out.read_text(encoding="utf-8"))["meta"]["max_distance"] == 0


def test_max_distance_is_validated_in_0_to_64(tmp_path):
    dirs, entries = _make_splits(tmp_path)
    for bad in (-1, 65, 6.5, True):
        with pytest.raises(ValueError, match="0..64"):
            dedup.build_exclusions(dirs, entries, bad)
    dedup.build_exclusions(dirs, entries, 0)
    dedup.build_exclusions(dirs, entries, 64)


def test_threshold_boundary_is_inclusive_and_a_larger_distance_drops_more(tmp_path):
    dirs, entries = _make_splits(tmp_path)
    hashes = {s: dedup.hash_split(dirs[s], entries[s]) for s in entries}
    pairs = dedup.find_cross_split_pairs(hashes, entries, 64)
    d = min(p["distance"] for p in pairs if p["file_name"] == "t_dup.jpg")
    at = {r["file_name"] for r in dedup.build_exclusions(dirs, entries, d)["exclude"]}
    assert "t_dup.jpg" in at  # distance == threshold counts as a duplicate
    if d:
        below = {r["file_name"] for r in dedup.build_exclusions(dirs, entries, d - 1)["exclude"]}
        assert "t_dup.jpg" not in below
    assert len(dedup.build_exclusions(dirs, entries, 64)["exclude"]) > len(at)


def test_a_large_drop_share_warns(tmp_path, caplog):
    dirs, entries = _make_splits(tmp_path)
    with caplog.at_level("WARNING"):
        dedup.build_exclusions(dirs, entries)  # val loses 2 of 3
    assert "dedup drops 2 of 3 val" in caplog.text


def _bound_list(tmp_path, manifest):
    path = tmp_path / "list.json"
    meta = {
        "version": dedup.EXCLUSION_VERSION,
        "input_sha256": {"test": hashlib.sha256(manifest.read_bytes()).hexdigest()},
        "n_images": {"test": 3},
        "max_distance": 6,
        "n_excluded": {"test": 1},
    }
    path.write_text(json.dumps({"meta": meta, "exclude": [{"split": "test", "file_name": "f1.jpg"}]}))
    return path


def _manifest(path, prefix, ids=range(3)):
    path.write_text(json.dumps({"images": [{"image_id": i, "file_name": f"{prefix}{i}.jpg"} for i in ids]}))
    return path


def test_exclusion_list_is_bound_to_the_test_manifest_it_was_built_from(tmp_path):
    manifest = _manifest(tmp_path / "m.json", "f")
    path = _bound_list(tmp_path, manifest)
    dedup.verify_test_binding(path, manifest)  # same manifest: fine
    assert dedup.exclusion_stats(path)["max_distance"] == 6
    _manifest(manifest, "g")  # select-test re-run after dedup
    with pytest.raises(ValueError, match="another test manifest"):
        dedup.verify_test_binding(path, manifest)


def test_binding_rejects_stray_rows_count_mismatch_and_unbound_lists(tmp_path):
    manifest = _manifest(tmp_path / "m.json", "x")
    path = _bound_list(tmp_path, manifest)
    with pytest.raises(ValueError, match="not in the test manifest"):
        dedup.verify_test_binding(path, manifest)
    doc = json.loads(path.read_text())
    doc["exclude"] = []
    doc["meta"]["n_images"]["test"] = 9
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="n_images.test"):
        dedup.verify_test_binding(path, manifest)
    doc["meta"]["input_sha256"] = {}
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="no test-manifest sha256"):
        dedup.verify_test_binding(path, manifest)


def test_select_test_rerun_after_dedup_is_rejected_by_test_evaluation(tmp_path):
    d = _write(tmp_path, "test", "test")
    manifest = _manifest(tmp_path / "m.json", "f")
    path = _bound_list(tmp_path, manifest)
    _manifest(manifest, "f", range(1, 4))
    with pytest.raises(ValueError, match="another test manifest"):
        evaluate.run_evaluation(
            {},
            captioner=None,
            checkpoint=tmp_path,
            data_dir=d,
            images_dir=tmp_path,
            train_dir=tmp_path,
            split="test",
            allow_test=True,
            test_manifest=manifest,
            exclusions=path,
            out=tmp_path / "r.json",
        )
