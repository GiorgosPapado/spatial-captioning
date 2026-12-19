import json

import pytest

pytest.importorskip("numpy")
pytest.importorskip("PIL")

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from spcap.data.assemble import (  # noqa: E402
    RECORD_KEYS,
    assemble,
    derive_seed,
    mean_depth_in_mask,
    validate_record,
)
from spcap.data.captions import emit_caption  # noqa: E402
from spcap.data.detect import Detection, Detector  # noqa: E402
from spcap.data.relations import RelationParams  # noqa: E402


class FakeDetector(Detector):
    name = "fake"

    def detect(self, image):
        w, h = image.size
        m1 = np.zeros((h, w), bool)
        m1[10:60, 200:260] = True
        m2 = np.zeros((h, w), bool)
        m2[10:60, 10:70] = True
        return [
            Detection("cup", 0.9, (200, 10, 260, 60), m1),
            Detection("bowl", 0.8, (10, 10, 70, 60), m2),
            Detection("N/A", 0.9, (0, 0, 5, 5), None),
        ]


class FakeDepth:
    def predict(self, image):
        return np.full((image.height, image.width), 2.5, np.float32)


def test_mean_depth_uses_mask_and_resizes_mask():
    d = np.arange(16, dtype=np.float32).reshape(4, 4)
    m = np.zeros((4, 4), bool)
    m[0, :] = True
    assert mean_depth_in_mask(d, m) == pytest.approx(1.5)
    small = np.zeros((2, 2), bool)
    small[0, :] = True  # nearest resize -> rows 0,1 of the 4x4 map
    assert mean_depth_in_mask(d, small) == pytest.approx(np.mean(d[:2]))
    assert mean_depth_in_mask(d, None, (0, 0, 2, 2)) == pytest.approx(np.mean(d[:2, :2]))
    assert np.isnan(mean_depth_in_mask(d, None, None))
    d[0, 0] = np.nan
    assert np.isfinite(mean_depth_in_mask(d, m))


def run(tmp_path, name):
    img = tmp_path / "imgs"
    img.mkdir(exist_ok=True)
    Image.new("RGB", (320, 240)).save(img / "a.jpg")
    out = tmp_path / name
    stats = assemble(
        [img / "a.jpg"],
        out,
        params=RelationParams(),
        detector=FakeDetector(),
        depth=FakeDepth(),
        emit=emit_caption,
        emit_name="captions",
        seed=1,
        config={"x": 1},
    )
    return out, stats


def test_assemble_writes_meta_and_is_deterministic(tmp_path):
    out1, s1 = run(tmp_path, "o1")
    out2, s2 = run(tmp_path, "o2")
    assert s1["outputs_sha256"] == s2["outputs_sha256"]
    meta = json.loads((out1 / "meta" / "a.json").read_text())
    assert meta["n_detected"] == 2 and meta["n_used"] == 2 and meta["complete"]
    assert {r[1] for r in meta["relations"]} == {"left", "right"}
    assert meta["objects"][0]["depth"] == 2.5
    rows = (out1 / "meta" / "a_meta.csv").read_text().splitlines()
    assert rows[0] == "class_names,object_uids,spatial_relationships" and any("right" in r for r in rows)
    line = json.loads((out1 / "captions.jsonl").read_text().splitlines()[0])
    assert line["caption"] == "a bowl is to the left of a cup."  # equal areas: the subject class is chosen by name
    assert line["triples"] == [["bowl", "left", "cup"]] and line["truncated"] is False
    assert s1["truncated"] == 0 and s1["incomplete"] == 0
    manifest = json.loads((out1 / "prepare_data.manifest.json").read_text())
    assert len(manifest["config_sha256"]) == 64


class FiveCups(Detector):
    name = "five"

    def detect(self, image):
        w, h = image.size
        dets = []
        for i in range(5):  # 5 eligible objects, 4 used: the scene is incomplete (not_top_n)
            m = np.zeros((h, w), bool)
            m[10:50, 10 + 60 * i : 50 + 60 * i] = True
            dets.append(Detection("cup", 0.9, (10 + 60 * i, 10, 50 + 60 * i, 50), m))
        return dets


def _assemble_one(tmp_path, detector, emit):
    img = tmp_path / "imgs"
    img.mkdir(exist_ok=True)
    Image.new("RGB", (320, 240)).save(img / "a.jpg")
    out = tmp_path / "o"
    stats = assemble(
        [img / "a.jpg"],
        out,
        params=RelationParams(),
        detector=detector,
        depth=FakeDepth(),
        emit=emit,
        emit_name="captions",
        seed=1,
        config={"x": 1},
    )
    return out, stats


def test_incomplete_scene_is_captioned_with_flags(tmp_path):
    out, stats = _assemble_one(tmp_path, FiveCups(), emit_caption)
    assert stats["incomplete"] == 1 and stats["with_samples"] == 1 and stats["samples"] == 1
    (rec,) = [json.loads(x) for x in (out / "captions.jsonl").read_text().splitlines()]
    assert rec["complete"] is False and rec["n_dropped"] == 1 and rec["caption"] == "cups side by side."


def test_budget_empty_is_counted_and_writes_no_sample(tmp_path):
    import functools

    out, stats = _assemble_one(tmp_path, FakeDetector(), functools.partial(emit_caption, max_words=1))
    assert stats["budget_empty"] == 1 and stats["samples"] == 0 and stats["with_samples"] == 0
    assert (out / "captions.jsonl").read_text() == ""
    manifest = json.loads((out / "prepare_data.manifest.json").read_text())
    assert manifest["metrics"]["budget_empty"] == 1


REQUIRED_KEYS = [
    "image_id",
    "coco_id",
    "image_file",
    "split",
    "language",
    "rule_version",
    "caption_format",
    "caption",
    "triples",
]
EXTRA = {"split": "val", "language": "en", "rule_version": "v3", "caption_format": "v3"}


def _run_named(tmp_path, file_name, out_name, **kw):
    img = tmp_path / "imgs"
    img.mkdir(exist_ok=True)
    Image.new("RGB", (320, 240)).save(img / file_name)
    out = tmp_path / out_name
    assemble(
        [img / file_name],
        out,
        params=RelationParams(),
        detector=FakeDetector(),
        depth=FakeDepth(),
        emit=emit_caption,
        emit_name="captions",
        seed=1,
        config={"x": 1},
        images_root=img,
        record_extra=EXTRA,
        **kw,
    )
    return out


def test_record_key_contract(tmp_path):
    out = _run_named(tmp_path, "COCO_val2014_000000000042.jpg", "o", coco_ids={"COCO_val2014_000000000042": 42})
    rec = json.loads((out / "captions.jsonl").read_text().splitlines()[0])
    validate_record(rec)  # accepted
    assert all(k in rec for k in REQUIRED_KEYS)
    assert rec["image_id"] == "COCO_val2014_000000000042" and rec["coco_id"] == 42
    assert rec["image_file"] == "COCO_val2014_000000000042.jpg" and rec["split"] == "val"
    assert rec["language"] == "en" and rec["rule_version"] == "v3" and rec["caption_format"] == "v3"
    for drop in RECORD_KEYS:  # rejected: a record missing any one key fails the validator
        with pytest.raises(ValueError, match=f"missing {drop}"):
            validate_record({k: v for k, v in rec.items() if k != drop})
    for bad in ({"image_id": ""}, {"image_file": None}, {"language": "el"}):
        with pytest.raises(ValueError):
            validate_record({**rec, **bad})
    assert list(rec)[:7] == list(RECORD_KEYS)


def test_coco_id_defaults_to_trailing_digits_or_none(tmp_path):
    out = _run_named(tmp_path, "COCO_val2014_000000000007.jpg", "o1")
    assert json.loads((out / "captions.jsonl").read_text().splitlines()[0])["coco_id"] == 7
    out = _run_named(tmp_path, "a.jpg", "o2")
    assert json.loads((out / "captions.jsonl").read_text().splitlines()[0])["coco_id"] is None


def test_manifest_inputs_hash_subset_and_image_list(tmp_path):
    subset = tmp_path / "subset.json"
    subset.write_text('{"images": []}', encoding="utf-8")
    out1 = _run_named(tmp_path, "a.jpg", "o1", inputs=[subset])
    out2 = _run_named(tmp_path, "b.jpg", "o2", inputs=[subset])
    m1 = json.loads((out1 / "prepare_data.manifest.json").read_text())
    m2 = json.loads((out2 / "prepare_data.manifest.json").read_text())
    assert (out1 / "images.txt").read_text() == "a.jpg\n"
    assert set(m1["inputs"]) == {"subset.json", "images.txt"}  # keys are names, never absolute paths
    h1, h2 = (m["inputs"] for m in (m1, m2))
    assert h1["subset.json"] == h2["subset.json"]
    assert h1["images.txt"] != h2["images.txt"]  # one image name changed
    assert m1["metrics"]["outputs_sha256"] != m2["metrics"]["outputs_sha256"]


def test_missing_manifest_input_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="nope.json"):
        _run_named(tmp_path, "a.jpg", "o1", inputs=[tmp_path / "nope.json"])


def test_outputs_have_no_carriage_returns(tmp_path):
    out = _run_named(tmp_path, "a.jpg", "o1")
    files = [p for p in out.rglob("*") if p.is_file()]
    assert {p.name for p in files} >= {"images.txt", "captions.jsonl", "meta_index.csv", "a_meta.csv"}
    assert all(b"\r" not in p.read_bytes() for p in files)


def test_derive_seed_stable_and_distinct():
    assert derive_seed(1, "a") == derive_seed(1, "a") != derive_seed(1, "b")


# ---- resumable prepare-data: raw cache ----


class CountingDetector(FakeDetector):
    """Counts calls; raises on call number fail_at (1-based) if set."""

    def __init__(self, fail_at=None):
        self.calls = 0
        self.fail_at = fail_at

    def detect(self, image):
        self.calls += 1
        if self.fail_at == self.calls:
            raise RuntimeError("simulated crash")
        return super().detect(image)


RAW_CFG = {"detector": {"name": "fake", "mask_threshold": 0.5}, "depth": {"name": "fake"}}


def _images(tmp_path, n=5):
    img = tmp_path / "imgs"
    img.mkdir(exist_ok=True)
    paths = []
    for i in range(n):
        if not (img / f"im_{i}.jpg").exists():
            Image.new("RGB", (320, 240)).save(img / f"im_{i}.jpg")
        paths.append(img / f"im_{i}.jpg")
    return paths


def _resume_run(tmp_path, out_name, detector, raw_dir, params=None, raw_config=RAW_CFG):
    return assemble(
        _images(tmp_path),
        tmp_path / out_name,
        params=params or RelationParams(),
        detector=detector,
        depth=FakeDepth(),
        emit=emit_caption,
        emit_name="captions",
        seed=1,
        config={"x": 1},
        raw_dir=raw_dir,
        raw_config=raw_config,
    )


def test_resume_after_crash_calls_detector_only_for_remaining_and_is_byte_identical(tmp_path):
    clean = _resume_run(tmp_path, "clean", CountingDetector(), tmp_path / "raw_clean")
    crashing = CountingDetector(fail_at=3)  # images 0 and 1 succeed, the third call raises
    with pytest.raises(RuntimeError, match="simulated"):
        _resume_run(tmp_path, "resumed", crashing, tmp_path / "raw")
    out = tmp_path / "resumed"
    assert not (out / "captions.jsonl").exists() and (out / "captions.jsonl.part").exists()
    assert sorted(p.name for p in (tmp_path / "raw").iterdir()) == ["im_0.json", "im_1.json"]
    det = CountingDetector()
    resumed = _resume_run(tmp_path, "resumed", det, tmp_path / "raw")
    assert det.calls == 3 and resumed["raw_reused"] == 2
    assert resumed["outputs_sha256"] == clean["outputs_sha256"]
    assert not list(out.glob("*.part"))


def test_changed_relation_params_do_not_call_detector(tmp_path):
    raw = tmp_path / "raw"
    _resume_run(tmp_path, "a", CountingDetector(), raw)
    det = CountingDetector()
    stats = _resume_run(tmp_path, "b", det, raw, params=RelationParams(min_score=0.85))
    assert det.calls == 0 and stats["raw_reused"] == 5 and stats["raw_computed"] == 0


def test_changed_detector_config_raises_with_actionable_message(tmp_path):
    raw = tmp_path / "raw"
    _resume_run(tmp_path, "a", CountingDetector(), raw)
    det = CountingDetector()
    changed = {**RAW_CFG, "detector": {"name": "fake", "mask_threshold": 0.7}}
    with pytest.raises(ValueError, match="--raw-dir"):
        _resume_run(tmp_path, "b", det, raw, raw_config=changed)
    assert det.calls == 0


def test_raw_write_is_atomic(tmp_path, monkeypatch):
    import os

    from spcap.data.assemble import RawCache

    cache = RawCache(tmp_path / "raw", RAW_CFG)
    raw = {"width": 1, "height": 1, "depth_stats": {}, "objects": [], "image_bytes": 1}

    def boom(*a, **k):
        raise OSError("disk full")

    with monkeypatch.context() as m:
        m.setattr(os, "replace", boom)
        with pytest.raises(OSError):
            cache.write("x", raw)
    assert list((tmp_path / "raw").iterdir()) == []  # neither a final nor a .tmp file
    cache.write("x", raw)
    assert cache.read("x")["objects"] == [] and cache.read("missing") is None


class RngDepth:
    """Non-trivial float depth (seeded), so raw round-trips are tested on real-looking values."""

    def predict(self, image):
        rng = np.random.default_rng(3)
        return (rng.random((image.height, image.width)) * 5 + 0.1).astype(np.float32)


def test_reused_raw_gives_identical_scene_to_fresh(tmp_path):
    from spcap.data.assemble import RawCache, detect_raw, scene_from_raw
    from spcap.data.relations import scene_to_dict

    path = _images(tmp_path, 1)[0]
    with Image.open(path) as im:
        fresh = detect_raw(im, FakeDetector(), RngDepth())
    fresh["image_bytes"] = path.stat().st_size
    cache = RawCache(tmp_path / "raw", RAW_CFG)
    cache.write("a", fresh)
    reused = cache.read("a")
    cache.check_image(reused, path)
    assert any(o["depth"] not in (None, 2.5) for o in fresh["objects"])
    assert scene_to_dict(scene_from_raw(reused, RelationParams())) == scene_to_dict(
        scene_from_raw(fresh, RelationParams())
    )


def test_raw_reuse_refuses_changed_image(tmp_path):
    raw = tmp_path / "raw"
    _resume_run(tmp_path, "a", CountingDetector(), raw)
    Image.new("RGB", (330, 240)).save(tmp_path / "imgs" / "im_0.jpg")  # same name, different size
    det = CountingDetector()
    with pytest.raises(ValueError, match=r"im_0\.jpg changed.*--raw-dir"):
        _resume_run(tmp_path, "b", det, raw)
    assert det.calls == 0


def test_corrupt_raw_file_raises_not_recomputes(tmp_path):
    raw = tmp_path / "raw"
    _resume_run(tmp_path, "a", CountingDetector(), raw)
    (raw / "im_1.json").write_text('{"raw_version": 1, "config_sh', encoding="utf-8")
    det = CountingDetector()
    with pytest.raises(ValueError, match="corrupt raw file .*im_1.json: delete it to recompute"):
        _resume_run(tmp_path, "b", det, raw)
    assert det.calls == 0
    (raw / "im_1.json").write_text("{}", encoding="utf-8")  # valid JSON, missing keys
    with pytest.raises(ValueError, match="corrupt raw file"):
        _resume_run(tmp_path, "b", det, raw)


def test_raw_dir_inside_out_dir_is_not_part_of_outputs_digest(tmp_path):
    outside = _resume_run(tmp_path, "o1", CountingDetector(), tmp_path / "raw")
    inside = _resume_run(tmp_path, "o2", CountingDetector(), tmp_path / "o2" / "raw")
    assert inside["outputs_sha256"] == outside["outputs_sha256"]


def test_stale_part_files_from_a_crash_are_overwritten(tmp_path):
    clean = _resume_run(tmp_path, "clean", CountingDetector(), tmp_path / "raw_clean")
    out = tmp_path / "o"
    out.mkdir()
    (out / "captions.jsonl.part").write_text("stale junk\n", encoding="utf-8")
    (out / "meta_index.csv.part").write_text("stale junk\n", encoding="utf-8")
    stats = _resume_run(tmp_path, "o", CountingDetector(), tmp_path / "raw")
    assert stats["outputs_sha256"] == clean["outputs_sha256"] and not list(out.glob("*.part"))


class NanDepth:
    def predict(self, image):
        d = np.full((image.height, image.width), 2.5, np.float32)
        d[0, 0] = np.nan
        return d


def test_raw_json_is_strict_with_null_for_non_finite_depth_stats(tmp_path):
    from spcap.data.assemble import RawCache, detect_raw

    path = _images(tmp_path, 1)[0]
    with Image.open(path) as im:
        raw = detect_raw(im, FakeDetector(), NanDepth())
    assert raw["depth_stats"]["min"] is None and raw["depth_stats"]["finite"] is False
    raw["image_bytes"] = 1
    RawCache(tmp_path / "raw", RAW_CFG).write("a", raw)
    text = (tmp_path / "raw" / "a.json").read_text(encoding="utf-8")

    def no_constants(c):
        raise AssertionError(f"non-JSON constant {c}")

    assert json.loads(text, parse_constant=no_constants)["depth_stats"]["min"] is None
