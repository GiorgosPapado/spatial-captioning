import pytest

from spcap.cli import STAGES, build_parser, main


@pytest.mark.parametrize("stage", list(STAGES))
def test_stage_is_stub_with_clear_message(stage):
    with pytest.raises(NotImplementedError, match=stage):
        main([stage])


def test_only_export_onnx_stays_a_stub():
    assert set(STAGES) == {"export-onnx"}


def test_evaluate_and_infer_parser_arguments():
    parser = build_parser()
    ev = ["evaluate", "--checkpoint", "c", "--data", "d", "--images", "i", "--train-data", "t", "--out", "o.json"]
    args = parser.parse_args(ev)
    assert args.split == "val" and args.allow_test is False and args.device == "auto"
    assert parser.parse_args([*ev, "--split", "test", "--allow-test"]).allow_test is True
    with pytest.raises(SystemExit):
        parser.parse_args(["evaluate", "--checkpoint", "c"])
    with pytest.raises(SystemExit):
        parser.parse_args([*ev, "--split", "train"])
    assert parser.parse_args(["infer", "--checkpoint", "c", "a.jpg", "b.jpg"]).images == ["a.jpg", "b.jpg"]


def test_evaluate_test_split_without_the_flag_exits_before_loading_anything(tmp_path):
    argv = ["evaluate", "--checkpoint", str(tmp_path), "--data", "d", "--images", "i", "--train-data", "t"]
    with pytest.raises(ValueError, match="--allow-test"):
        main([*argv, "--out", str(tmp_path / "r.json"), "--split", "test"])


def test_train_parser_arguments():
    parser = build_parser()
    required = ["train", "--data", "d", "--images", "i", "--val-data", "vd", "--val-images", "vi", "--out", "o"]
    args = parser.parse_args(required)
    assert (args.resume, args.max_steps, args.device, args.allow_unpinned) == (False, None, None, False)
    args = parser.parse_args([*required, "--resume", "--max-steps", "3", "--device", "cpu", "--allow-unpinned"])
    assert (args.resume, args.max_steps, args.device, args.allow_unpinned) == (True, 3, "cpu", True)
    with pytest.raises(SystemExit):  # all four data/image dirs and --out are mandatory
        parser.parse_args(["train", "--data", "d"])


def test_parser_requires_command():
    with pytest.raises(SystemExit):
        build_parser().parse_args([])


def test_info_runs(capsys):
    assert main(["info"]) == 0
    assert "seed" in capsys.readouterr().out


def test_prepare_data_wires_depth_section_end_to_end(tmp_path, monkeypatch):
    """Regression (integration run): the CLI must build the configured depth backend through the registry,
    pass cache_dir as a string, and assemble must call its predict(); a fake backend stands in for the model."""
    np = pytest.importorskip("numpy")
    PIL_Image = pytest.importorskip("PIL.Image")
    from spcap import config as cfgmod
    from spcap.data import depth as depth_mod
    from spcap.data import detect as detect_mod

    seen = {}

    class FakeDet(detect_mod.Detector):
        def __init__(self, **kw):
            seen["det"] = kw

        def detect(self, image):
            w, h = image.size
            m = np.zeros((h, w), bool)
            m[10:50, 10:50] = True
            m2 = np.zeros((h, w), bool)
            m2[10:50, 150:190] = True
            return [
                detect_mod.Detection("cup", 0.9, (10, 10, 50, 50), m),
                detect_mod.Detection("bowl", 0.9, (150, 10, 190, 50), m2),
            ]

    class FakeDepth(depth_mod.DepthEstimator):
        def __init__(self, **kw):
            seen["depth"] = kw

        def predict(self, image):
            return np.full((image.height, image.width), 2.0, np.float32)

    detect_mod.register_detector("fake_det", FakeDet)
    depth_mod.register_depth_estimator("fake_depth", FakeDepth)
    imgs = tmp_path / "imgs"
    imgs.mkdir()
    PIL_Image.new("RGB", (200, 100)).save(imgs / "a.jpg")
    cfg = tmp_path / "c.yaml"
    cfg.write_text(
        "seed: 1\ndetector: {name: fake_det, score_threshold: 0.35, mask_threshold: 0.5}\n"
        "depth: {name: fake_depth, model_id: m, dtype: fp32, device: null}\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("SPATIAL_DATA_ROOT", str(tmp_path / "root"))
    cfgmod.get_settings.cache_clear()
    out = tmp_path / "out"
    run = ["--config", str(cfg), "prepare-data", "--images", str(imgs), "--out", str(out), "--split", "train"]
    assert main(run) == 0
    cfgmod.get_settings.cache_clear()
    assert isinstance(seen["depth"]["cache_dir"], str) and seen["depth"]["cache_dir"].endswith("hf")
    assert seen["depth"]["model_id"] == "m" and seen["det"]["score_threshold"] == 0.35
    import json

    scene = json.loads((out / "meta" / "a.json").read_text(encoding="utf-8"))
    assert [o["depth"] for o in scene["objects"]] == [2.0, 2.0]
    assert (out / "captions.jsonl").exists()
    assert set(
        json.loads((out / "prepare_data.manifest.json").read_text(encoding="utf-8"))["metrics"]["timings_s"]
    ) == {"detect", "depth", "total"}


def test_prepare_data_passes_word_budget_and_echoes_rule_version(tmp_path, monkeypatch):
    """Runs without pydantic_settings: spcap.cli._config is replaced, so no Settings object is built."""
    np = pytest.importorskip("numpy")
    PIL_Image = pytest.importorskip("PIL.Image")
    import json

    from spcap import cli
    from spcap.data import detect as detect_mod

    class FakeDet(detect_mod.Detector):
        def __init__(self, **kw):
            pass

        def detect(self, image):
            w, h = image.size
            m, m2 = np.zeros((h, w), bool), np.zeros((h, w), bool)
            m[10:50, 10:50] = True
            m2[10:50, 150:190] = True
            return [
                detect_mod.Detection("cup", 0.9, (10, 10, 50, 50), m),
                detect_mod.Detection("bowl", 0.9, (150, 10, 190, 50), m2),
            ]

    detect_mod.register_detector("fake_det_budget", FakeDet)
    imgs = tmp_path / "imgs"
    imgs.mkdir()
    PIL_Image.new("RGB", (200, 100)).save(imgs / "a.jpg")
    cfg = {"seed": 1, "detector": {"name": "fake_det_budget"}, "model": {"max_caption_words": 3}}

    def run(out_name, model_cfg):
        monkeypatch.setattr(cli, "_config", lambda args: ({**cfg, "model": model_cfg}, tmp_path / "root"))
        out = tmp_path / out_name
        assert cli.main(["prepare-data", "--images", str(imgs), "--out", str(out), "--split", "train"]) == 0
        return out, json.loads((out / "prepare_data.manifest.json").read_text(encoding="utf-8"))

    out, manifest = run("tight", {"max_caption_words": 3})  # 'a cup is to the left of a bowl' = 8 words
    assert manifest["metrics"]["budget_empty"] == 1 and manifest["metrics"]["samples"] == 0
    assert manifest["config"]["rule_version"] == "v3" and manifest["config"]["max_caption_words"] == 3
    out, manifest = run("roomy", {"max_caption_words": 50})
    assert manifest["metrics"]["budget_empty"] == 0 and manifest["metrics"]["samples"] == 1
    assert "a bowl is to the right of a cup." in (out / "captions.jsonl").read_text(encoding="utf-8")


def _fake_det_module(name):
    np = pytest.importorskip("numpy")
    from spcap.data import detect as detect_mod

    class FakeDet(detect_mod.Detector):
        def __init__(self, **kw):
            pass

        def detect(self, image):
            w, h = image.size
            m, m2 = np.zeros((h, w), bool), np.zeros((h, w), bool)
            m[10:50, 10:50] = True
            m2[10:50, 150:190] = True
            return [
                detect_mod.Detection("cup", 0.9, (10, 10, 50, 50), m),
                detect_mod.Detection("bowl", 0.9, (150, 10, 190, 50), m2),
            ]

    detect_mod.register_detector(name, FakeDet)


def _subset_setup(tmp_path, monkeypatch, on_disk):
    import json

    PIL_Image = pytest.importorskip("PIL.Image")
    from spcap import cli

    _fake_det_module("fake_det_subset")
    imgs = tmp_path / "imgs"
    imgs.mkdir()
    names = {7: "COCO_val2014_000000000007.jpg", 8: "COCO_val2014_000000000008.jpg"}
    for i in on_disk:
        PIL_Image.new("RGB", (200, 100)).save(imgs / names[i])
    PIL_Image.new("RGB", (200, 100)).save(imgs / "COCO_val2014_000000000099.jpg")  # not in the manifest
    manifest = tmp_path / "test_val2014.json"
    manifest.write_text(
        json.dumps({"meta": {"split": "test"}, "images": [{"image_id": i, "file_name": n} for i, n in names.items()]}),
        encoding="utf-8",
    )
    monkeypatch.setattr(cli, "_config", lambda args: ({"seed": 1, "detector": {"name": "fake_det_subset"}}, tmp_path))
    return cli, imgs, manifest


def test_prepare_data_subset_filters_to_manifest_and_records_fields(tmp_path, monkeypatch):
    import json

    cli, imgs, manifest = _subset_setup(tmp_path, monkeypatch, on_disk=[7, 8])
    out = tmp_path / "out"
    args = ["prepare-data", "--images", str(imgs), "--out", str(out), "--split", "test", "--subset", str(manifest)]
    assert cli.main(args) == 0
    recs = [json.loads(x) for x in (out / "captions.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["coco_id"] for r in recs] == [7, 8] and {r["split"] for r in recs} == {"test"}
    assert all(r["language"] == "en" and r["rule_version"] == "v3" and r["caption_format"] == "v3" for r in recs)
    assert (out / "images.txt").read_text() == "COCO_val2014_000000000007.jpg\nCOCO_val2014_000000000008.jpg\n"
    m = json.loads((out / "prepare_data.manifest.json").read_text(encoding="utf-8"))
    assert set(m["inputs"]) == {manifest.name, "images.txt"} and m["config"]["split"] == "test"


def test_prepare_data_subset_fails_on_missing_file_and_split_mismatch(tmp_path, monkeypatch):
    cli, imgs, manifest = _subset_setup(tmp_path, monkeypatch, on_disk=[7])
    base = ["prepare-data", "--images", str(imgs), "--out", str(tmp_path / "o"), "--subset", str(manifest)]
    with pytest.raises(SystemExit, match="missing"):
        cli.main([*base, "--split", "test"])
    with pytest.raises(SystemExit, match="does not match"):
        cli.main([*base, "--split", "val"])
    with pytest.raises(SystemExit):  # --split is mandatory (argparse error)
        cli.main(base)


def test_prepare_data_refuses_folder_wide_val_and_test(tmp_path, monkeypatch):
    cli, imgs, _ = _subset_setup(tmp_path, monkeypatch, on_disk=[7, 8])
    for split in ("val", "test"):
        with pytest.raises(SystemExit, match="needs --subset"):
            cli.main(["prepare-data", "--images", str(imgs), "--out", str(tmp_path / "o"), "--split", split])
    assert not (tmp_path / "o").exists()


def test_val_folder_with_test_images_only_processes_val_manifest(tmp_path, monkeypatch):
    import json

    cli, imgs, test_manifest = _subset_setup(tmp_path, monkeypatch, on_disk=[7, 8])  # 7, 8 = test; 99 = val
    val_manifest = tmp_path / "subset_val.json"
    val_manifest.write_text(
        json.dumps(
            {"meta": {"split": "val"}, "images": [{"image_id": 99, "file_name": "COCO_val2014_000000000099.jpg"}]}
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        cli,
        "_config",
        lambda args: (
            {"seed": 1, "detector": {"name": "fake_det_subset"}, "test_manifest": str(test_manifest)},
            tmp_path,
        ),
    )
    out = tmp_path / "out"
    assert (
        cli.main(
            ["prepare-data", "--images", str(imgs), "--out", str(out), "--split", "val", "--subset", str(val_manifest)]
        )
        == 0
    )
    recs = [json.loads(x) for x in (out / "captions.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["coco_id"] for r in recs] == [99]
    assert (out / "images.txt").read_text() == "COCO_val2014_000000000099.jpg\n"


def test_prepare_data_rejects_val_subset_containing_test_id(tmp_path, monkeypatch):
    import json

    cli, imgs, test_manifest = _subset_setup(tmp_path, monkeypatch, on_disk=[7, 8])
    bad = tmp_path / "subset_val.json"
    bad.write_text(
        json.dumps({"meta": {"split": "val"}, "images": [{"image_id": 7, "file_name": "other_name.jpg"}]}),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        cli,
        "_config",
        lambda args: (
            {"seed": 1, "detector": {"name": "fake_det_subset"}, "test_manifest": str(test_manifest)},
            tmp_path,
        ),
    )
    with pytest.raises(AssertionError, match="overlap"):
        cli.main(
            [
                "prepare-data",
                "--images",
                str(imgs),
                "--out",
                str(tmp_path / "o"),
                "--split",
                "val",
                "--subset",
                str(bad),
            ]
        )


def test_prepare_data_limit_with_subset_and_no_cr_bytes(tmp_path, monkeypatch):
    cli, imgs, manifest = _subset_setup(tmp_path, monkeypatch, on_disk=[7, 8])
    out = tmp_path / "out"
    args = ["prepare-data", "--images", str(imgs), "--out", str(out), "--split", "test", "--subset", str(manifest)]
    assert cli.main([*args, "--limit", "1"]) == 0
    assert (out / "images.txt").read_text() == "COCO_val2014_000000000007.jpg\n"
    files = [p for p in out.rglob("*") if p.is_file()]
    assert files and all(b"\r" not in p.read_bytes() for p in files)


def test_select_test_cli_writes_deterministic_manifest(tmp_path, monkeypatch):
    import json

    from spcap import cli
    from test_subset import make_coco

    ann = tmp_path / "ann"
    ann.mkdir()
    coco = make_coco("val", 120, 3, 500000)
    (ann / "instances_val2014.json").write_text(json.dumps(coco), encoding="utf-8")
    val = [{"image_id": i["id"], "file_name": i["file_name"]} for i in coco["images"][:10]]
    (tmp_path / "subset_val.json").write_text(json.dumps({"images": val}), encoding="utf-8")
    monkeypatch.setattr(cli, "_config", lambda args: ({"seed": 5, "subset": {"min_side": 300}}, tmp_path))
    outs = []
    for name in ("a.json", "b.json"):
        args = ["select-test", "--annotations-dir", str(ann), "--val-subset", str(tmp_path / "subset_val.json")]
        assert cli.main([*args, "--n-test", "25", "--out", str(tmp_path / "m" / name)]) == 0
        outs.append((tmp_path / "m" / name).read_bytes())
    assert outs[0] == outs[1]
    res = json.loads(outs[0])
    from spcap.data.subset import TEST_N, TEST_SALT, TEST_SEED

    assert len(res["images"]) == 25 and res["meta"]["seed"] == TEST_SEED != 5  # the config seed is not used
    assert res["meta"]["constants"] == {"TEST_N": TEST_N, "TEST_SEED": TEST_SEED, "TEST_SALT": TEST_SALT}
    assert b"\r" not in outs[0]
    with pytest.raises(ValueError, match="allow_short"):  # only ~110 eligible images exist
        cli.main([*args, "--n-test", "5000", "--out", str(tmp_path / "m" / "c.json")])
    assert not (tmp_path / "m" / "c.json").exists()
    assert not {i["image_id"] for i in res["images"]} & {v["image_id"] for v in val}


def test_relative_test_manifest_resolves_from_data_root_not_cwd(tmp_path, monkeypatch):
    import json

    from spcap import cli
    from spcap.data.subset import assert_disjoint_from_test

    root = tmp_path / "root"
    (root / "manifests").mkdir(parents=True)
    entry = {"image_id": 7, "file_name": "COCO_val2014_000000000007.jpg"}
    (root / "manifests" / "test_val2014.json").write_text(json.dumps({"images": [entry]}), encoding="utf-8")
    elsewhere = tmp_path / "cwd"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    assert cli._test_manifest_path({}, root) == root / "manifests" / "test_val2014.json"
    assert cli._test_manifest_path({"test_manifest": "m/t.json"}, root) == root / "m" / "t.json"
    absolute = tmp_path / "abs.json"
    assert cli._test_manifest_path({"test_manifest": str(absolute)}, root) == absolute
    with pytest.raises(AssertionError, match="overlap"):  # found via the data root although the cwd has none
        assert_disjoint_from_test(cli._test_manifest_path({}, root), [entry])


def _raw_cfg(**over):
    det = {"name": "d", "score_threshold": 0.35, "mask_threshold": 0.5, **over.pop("det", {})}
    return {"detector": det, "depth": {"name": "z", "model_id": "m", "dtype": "fp32", "device": None, **over}}


def test_raw_config_hash_depends_on_detector_depth_and_device_only():
    from spcap import cli
    from spcap.data.assemble import config_sha256
    from spcap.data.detect import MASKRCNN_V2_WEIGHTS_TAG, TorchvisionMaskRCNNV2

    det = TorchvisionMaskRCNNV2()
    h = lambda cfg: config_sha256(cli._raw_config(cfg, det))  # noqa: E731
    base = h(_raw_cfg())
    assert base == h({**_raw_cfg(), "relations": {"min_score": 0.9}, "seed": 9})  # rules/seed do not matter
    assert h(_raw_cfg(det={"score_threshold": 0.5})) != base
    assert h(_raw_cfg(det={"mask_threshold": 0.6})) != base
    assert h(_raw_cfg(device="cpu")) != h(_raw_cfg(device="cuda"))
    assert h(_raw_cfg(det={"device": "cpu"})) != h(_raw_cfg(det={"device": "cuda"}))
    assert h(_raw_cfg(revision="abc")) != base
    rc = cli._raw_config(_raw_cfg(revision="abc"), det)
    assert rc["detector"]["weights"] == MASKRCNN_V2_WEIGHTS_TAG and rc["depth_revision"] == "abc"
    assert set(rc["libraries"]) == {"torch", "torchvision", "transformers"}


def test_build_models_puts_resolved_mask_threshold_and_depth_block_in_raw_config(tmp_path):
    from spcap import cli
    from spcap.data import depth as depth_mod

    _fake_det_module("fake_det_raw")

    class D(depth_mod.DepthEstimator):
        def __init__(self, **kw):
            pass

        def predict(self, image):
            return None

    depth_mod.register_depth_estimator("fake_depth_raw", D)
    cfg = {"detector": {"name": "fake_det_raw"}, "depth": {"name": "fake_depth_raw", "model_id": "m"}}
    _, _, rc = cli._build_models(cfg, tmp_path)
    assert rc["detector"]["mask_threshold"] == 0.5 and rc["detector"]["score_threshold"] == 0.35  # defaults resolved
    assert rc["depth"] == {"name": "fake_depth_raw", "model_id": "m"}


def test_raw_dir_default_and_override(tmp_path, monkeypatch):
    cli, imgs, _ = _subset_setup(tmp_path, monkeypatch, on_disk=[7])
    args = ["prepare-data", "--images", str(imgs), "--split", "train"]
    assert cli.main([*args, "--out", str(tmp_path / "o1")]) == 0
    default_dir = tmp_path / "work" / "raw" / "fake_det_subset_none"
    assert (default_dir / "COCO_val2014_000000000007.json").is_file()
    custom = tmp_path / "custom_raw"
    assert cli.main([*args, "--out", str(tmp_path / "o2"), "--raw-dir", str(custom)]) == 0
    assert (custom / "COCO_val2014_000000000007.json").is_file()
