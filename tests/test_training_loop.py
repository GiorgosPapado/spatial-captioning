"""Training loop, recipe and run manifest on a tiny random VisionEncoderDecoder (tests/tiny_ved.py, no download, CPU).

The hash, pin and device tests need no model; everything else needs torch and transformers."""

import hashlib
import json
import math
import random

import pytest

PINS_CFG = {
    "encoder": "tiny-vit",
    "encoder_revision": "a" * 40,
    "decoder": "tiny-gpt2",
    "decoder_revision": "b" * 40,
    "max_caption_words": 50,
}
TRAIN_CFG = {
    "epochs": 3,
    "batch_size": 2,
    "grad_accum": 2,
    "lr": 1e-2,
    "warmup_frac": 0.2,
    "precision": "fp32",
    "device": "cpu",
    "max_target_tokens": 40,
    "save_every": 0,
    "num_workers": 0,
}


def make_cfg(**train):
    return {
        "seed": 7,
        "model": dict(PINS_CFG),
        "train": {**TRAIN_CFG, **train},
        "relations": {"depth_diff": 1.5},
        "detector": {"name": "d"},
    }


# pure: hashes, pins, device ---------------------------------------------------------------------------------------


def test_run_control_keys_do_not_change_the_resume_hash_but_hyperparameters_do():
    from spcap.training.run import RUN_CONTROL_KEYS, check_pins, config_sha256, full_config_sha256

    pins, base = check_pins(PINS_CFG), dict(TRAIN_CFG)
    control = {k: 1 for k in RUN_CONTROL_KEYS}
    ref = config_sha256(base, 7, pins)
    assert config_sha256({**base, **control, "resume": True, "max_steps": 3}, 7, pins) == ref
    assert full_config_sha256({}, {**base, **control}, 7, pins) == full_config_sha256({}, base, 7, pins)
    assert {"resume", "max_steps", "save_every", "save_resume", "num_workers"} <= RUN_CONTROL_KEYS
    for change in ({"lr": 2e-2}, {"epochs": 4}, {"batch_size": 4}, {"precision": "bf16"}, {"grad_accum": 1}):
        assert config_sha256({**base, **change}, 7, pins) != ref, change
    assert config_sha256(base, 8, pins) != ref
    other = check_pins({**PINS_CFG, "decoder_revision": "c" * 40})
    assert config_sha256(base, 7, other) != ref


def test_full_config_hash_covers_relations_and_captions_but_the_resume_hash_does_not():
    from spcap.training.run import check_pins, config_sha256, full_config_sha256

    pins, tcfg = check_pins(PINS_CFG), dict(TRAIN_CFG)
    a = {"relations": {"depth_diff": 1.5}, "captions": {"x": 1}}
    b = {"relations": {"depth_diff": 0.8}, "captions": {"x": 1}}
    c = {"relations": {"depth_diff": 1.5}, "captions": {"x": 2}}
    assert len({full_config_sha256(cfg, tcfg, 7, pins) for cfg in (a, b, c)}) == 3
    assert config_sha256(tcfg, 7, pins) == config_sha256(tcfg, 7, pins)


@pytest.mark.parametrize("rev", [None, "", "main", "UNPINNED", "a" * 39, "A" * 40, "g" * 40])
def test_unpinned_revisions_are_refused_unless_allowed(rev):
    from spcap.training.run import check_pins

    with pytest.raises(ValueError, match="not pinned"):
        check_pins({**PINS_CFG, "encoder_revision": rev})
    with pytest.raises(ValueError, match="not pinned"):
        check_pins({**PINS_CFG, "decoder_revision": rev})
    pins = check_pins({**PINS_CFG, "encoder_revision": rev}, allow_unpinned=True)
    assert pins["encoder"] == {"id": "tiny-vit", "revision": None, "pinned": False} and pins["decoder"]["pinned"]


@pytest.mark.parametrize("ident", [None, "", "TODO(author)"])
def test_model_ids_must_be_set_even_when_unpinned_is_allowed(ident):
    from spcap.training.run import check_pins

    with pytest.raises(ValueError, match="model.encoder is not set"):
        check_pins({**PINS_CFG, "encoder": ident}, allow_unpinned=True)


def test_shipped_config_pins_both_models_to_commit_hashes():
    from spcap.config import load_config
    from spcap.training.run import check_pins, resolve_train_config

    cfg = load_config()
    pins = check_pins(cfg["model"])  # raises if a TODO(author) or a non-hash revision is left
    assert pins["encoder"]["id"] == "google/vit-base-patch16-224-in21k" and pins["decoder"]["id"].endswith("gpt2")
    tcfg = resolve_train_config(cfg)
    assert tcfg["precision"] == "bf16" and tcfg["max_target_tokens"] >= 70 and tcfg["epochs"] >= 1


def test_resolve_train_config_requires_keys_and_the_per_step_schedule():
    from spcap.training.run import resolve_train_config

    with pytest.raises(ValueError, match="misses"):
        resolve_train_config({"train": {"epochs": 1}})
    with pytest.raises(ValueError, match="lr_schedule"):
        resolve_train_config({"train": {**TRAIN_CFG, "lr_schedule": "exponential"}})
    assert resolve_train_config({"train": TRAIN_CFG}, {"max_steps": 3, "device": None})["max_steps"] == 3


def test_device_validation_is_actionable_and_cpu_always_works(monkeypatch):
    torch = pytest.importorskip("torch")
    from spcap.training import loop

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert loop.resolve_device("cpu").type == "cpu" and loop.resolve_device("auto").type == "cpu"
    with pytest.raises(RuntimeError, match="--device cpu"):
        loop.resolve_device("cuda")
    with pytest.raises(RuntimeError, match="nvidia-smi"):
        loop.resolve_device("cuda:0")
    with pytest.raises(ValueError, match="unknown device"):
        loop.resolve_device("tpu")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    assert loop.resolve_device("cuda") == torch.device("cuda", 0) and loop.resolve_device("auto") == torch.device(
        "cuda", 0
    )
    with pytest.raises(RuntimeError, match="only 1 CUDA device"):
        loop.resolve_device("cuda:3")


def test_precision_resolution(monkeypatch):
    torch = pytest.importorskip("torch")
    from spcap.training import loop

    cpu, gpu = torch.device("cpu"), torch.device("cuda", 0)
    assert loop.resolve_precision("bf16", cpu) == ("fp32", None) and loop.resolve_precision("auto", cpu)[1] is None
    seen = []

    def bf16(including_emulation=True):
        seen.append(including_emulation)
        return True

    monkeypatch.setattr(torch.cuda, "is_bf16_supported", bf16)
    assert loop.resolve_precision("auto", gpu) == ("bf16", torch.bfloat16)
    assert loop.resolve_precision("fp16", gpu) == ("fp16", torch.float16)
    assert seen and not any(seen)  # emulated bf16 does not count as supported
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda **k: False)
    assert loop.resolve_precision("auto", gpu) == ("fp16", torch.float16)
    with pytest.raises(RuntimeError, match="does not support"):
        loop.resolve_precision("bf16", gpu)
    with pytest.raises(ValueError, match="unknown train.precision"):
        loop.resolve_precision("fp8", cpu)


def test_seed_everything_seeds_python_numpy_and_torch():
    torch = pytest.importorskip("torch")
    np = pytest.importorskip("numpy")
    from spcap.training.loop import seed_everything

    def draw():
        seed_everything(11)
        return random.random(), float(np.random.rand()), float(torch.rand(1))

    assert draw() == draw()
    seed_everything(12)
    assert draw() != (random.random(), float(np.random.rand()), float(torch.rand(1)))


# schedule and accumulation ----------------------------------------------------------------------------------------


def test_lr_factor_is_a_per_step_warmup_then_cosine():
    pytest.importorskip("torch")
    from spcap.training.loop import lr_factor, steps_per_epoch, warmup_steps_for

    total, warm = 20, 4
    f = [lr_factor(s, total, warm) for s in range(total)]
    assert f[:4] == pytest.approx([0.25, 0.5, 0.75, 1.0])  # linear warmup, peak at the last warmup step
    assert f[4] == pytest.approx(1.0) and all(a > b for a, b in zip(f[4:], f[5:]))  # then strictly decaying
    assert f[10] == pytest.approx(0.5 * (1 + math.cos(math.pi * 6 / 16)))  # cosine position (10 - 4) / (20 - 4)
    assert 0 < f[-1] < 0.02
    assert warmup_steps_for({"warmup_frac": 0.03}, 1000) == 30 and warmup_steps_for({"warmup_frac": 0.0}, 100) == 1
    assert steps_per_epoch(5, 2, 2) == 2 and steps_per_epoch(8, 2, 2) == 2 and steps_per_epoch(9, 2, 2) == 3


def test_group_size_is_the_real_size_of_the_last_group():
    pytest.importorskip("torch")
    from spcap.training.loop import group_size

    assert [group_size(p, 5, 2) for p in range(5)] == [2, 2, 2, 2, 1]
    assert [group_size(p, 4, 4) for p in range(4)] == [4, 4, 4, 4]
    assert [group_size(p, 3, 1) for p in range(3)] == [1, 1, 1]


def _linear_spec(tmp_path, values, **tcfg):
    """A one-weight model whose micro-batch gradient is exactly the batch value, so accumulation is checkable."""
    torch = pytest.importorskip("torch")
    from spcap.training import loop

    model = torch.nn.Linear(1, 1, bias=False)
    torch.nn.init.zeros_(model.weight)

    def make_loader(batches, epoch):
        for b in batches:
            yield {"x": torch.tensor([[values[b[0]]]]), "n_items": 1, "n_tokens": 1}

    spec = loop.FitSpec(
        tcfg={"epochs": 1, "lr": 0.1, "precision": "fp32", "save_resume": False, **tcfg},
        seed=3,
        n_items=len(values),
        batch_size=1,
        make_loader=make_loader,
        loss_fn=lambda m, b: (m.weight * b["x"]).sum(),
        out_dir=tmp_path / "run",
        device=torch.device("cpu"),
    )
    return model, spec


class _RecordingOpt:
    """Stands in for AdamW: records the gradient and the lr at every optimizer step, applies plain SGD."""

    log: list = []

    def __new__(cls, params, lr, weight_decay=0.0, fused=False):
        torch = pytest.importorskip("torch")

        class Opt(torch.optim.SGD):
            def step(self, closure=None):
                cls.log.append(
                    ([p.grad.clone() for g in self.param_groups for p in g["params"]], self.param_groups[0]["lr"])
                )
                return super().step(closure)

        return Opt(params, lr=lr)


def test_accumulation_scales_by_the_real_group_size_including_the_short_last_group(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from spcap.training import loop
    from spcap.training.data import make_batches

    values = [1.0, 3.0, 10.0]
    model, spec = _linear_spec(tmp_path, values, grad_accum=2)
    monkeypatch.setattr(torch.optim, "AdamW", _RecordingOpt)
    _RecordingOpt.log = []
    metrics = loop.fit(model, spec)
    order = [values[b[0]] for b in make_batches(3, 1, 3, 0)]
    grads = [float(g[0]) for g, _ in _RecordingOpt.log]
    assert grads == pytest.approx([(order[0] + order[1]) / 2, order[2]])  # last group of 1 is NOT divided by 2
    assert metrics["steps"] == 2


def test_reported_step_loss_is_the_mean_of_the_real_group(tmp_path):
    torch = pytest.importorskip("torch")
    from spcap.training import loop

    model, spec = _linear_spec(tmp_path, [2.0, 4.0, 6.0], grad_accum=2, lr=0.0)
    spec.loss_fn = lambda m, b: b["x"].sum() + 0 * m.weight.sum()  # loss == the batch value, weights irrelevant
    metrics = loop.fit(model, spec)
    from spcap.training.data import make_batches

    order = [[2.0, 4.0, 6.0][b[0]] for b in make_batches(3, 1, 3, 0)]
    assert metrics["losses"] == pytest.approx([(order[0] + order[1]) / 2, order[2]])
    assert torch.isfinite(model.weight).all()


def test_lr_follows_the_schedule_per_optimizer_step_not_per_epoch(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from spcap.training import loop

    model, spec = _linear_spec(tmp_path, [1.0, 2.0, 3.0, 4.0], epochs=2, grad_accum=2, lr=0.1, warmup_frac=0.5)
    monkeypatch.setattr(torch.optim, "AdamW", _RecordingOpt)
    _RecordingOpt.log = []
    metrics = loop.fit(model, spec)
    total, warm = 4, 2  # 2 epochs x 2 steps; round(0.5 * 4) = 2 warmup steps
    expected = [0.1 * loop.lr_factor(s, total, warm) for s in range(total)]
    assert [lr for _, lr in _RecordingOpt.log] == pytest.approx(expected)
    assert metrics["lrs"] == pytest.approx(expected)
    assert expected == pytest.approx([0.05, 0.1, 0.1, 0.05])
    assert expected[0] != expected[1] and expected[2] != expected[3]  # the lr changes inside an epoch
    assert metrics["total_steps"] == total and metrics["warmup_steps"] == warm


# best checkpoint, early stopping ----------------------------------------------------------------------------------


def test_best_checkpoint_is_chosen_by_val_loss_only(tmp_path):
    torch = pytest.importorskip("torch")
    from spcap.training import loop

    model, spec = _linear_spec(tmp_path, [1.0, 2.0], epochs=4, lr=0.1)
    val = iter([0.5, 0.3, 0.4, 0.2])
    saved = []
    spec.validate = lambda m: {"val_loss": next(val)}
    spec.save_best = lambda: saved.append(float(model.weight.detach()))
    spec.save_last = lambda: saved.append("last")
    metrics = loop.fit(model, spec)
    assert metrics["best"] == {"val_loss": 0.2, "epoch": 4}
    assert [h["epoch"] for h in metrics["val_history"]] == [1, 2, 3, 4]
    assert len(saved) == 4 and saved[-1] == "last"  # best saved at epochs 1, 2, 4 only (not at epoch 3), then last
    assert torch.isfinite(model.weight).all()


def test_ties_keep_the_earliest_epoch_and_nan_is_never_best(tmp_path):
    pytest.importorskip("torch")
    from spcap.training import loop

    model, spec = _linear_spec(tmp_path, [1.0, 2.0], epochs=3)
    val = iter([float("nan"), 0.4, 0.4])
    spec.validate = lambda m: {"val_loss": next(val)}
    assert loop.fit(model, spec)["best"] == {"val_loss": 0.4, "epoch": 2}


def test_early_stopping_after_patience_epochs_without_improvement(tmp_path):
    pytest.importorskip("torch")
    from spcap.training import loop

    model, spec = _linear_spec(tmp_path, [1.0, 2.0], epochs=6, patience=2)
    val = iter([0.1, 0.2, 0.3, 0.05, 0.05, 0.05])
    spec.validate = lambda m: {"val_loss": next(val)}
    metrics = loop.fit(model, spec)
    assert metrics["stopped_early"] and metrics["epochs_done"] == 3 and metrics["best"]["epoch"] == 1


# tiny VisionEncoderDecoder: model wiring, seeding, run manifest, resume -------------------------------------------


@pytest.fixture
def tiny_run(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from tiny_ved import make_components, write_split

    from spcap.training.run import TrainPaths

    tr_data, tr_img = write_split(tmp_path, "train", 5, start_id=1)
    va_data, va_img = write_split(tmp_path, "val", 3, start_id=100)
    # where the CLI looks by default: <data_root>/manifests/test_val2014.json; ids and names disjoint from train/val
    manifest = tmp_path / "root" / "manifests" / "test_val2014.json"
    manifest.parent.mkdir(parents=True)
    images = [{"image_id": i, "file_name": f"COCO_val2014_{i:012d}.jpg"} for i in (900, 901)]
    manifest.write_text(json.dumps({"meta": {"split": "test"}, "images": images}), encoding="utf-8")

    def paths(name="run"):
        return TrainPaths(tr_data, tr_img, va_data, va_img, tmp_path / name)

    return tmp_path, paths, make_components


def _train(tiny, cfg, name="run", **kw):
    from spcap.training.run import train

    tmp_path, paths, make_components = tiny
    comp = kw.pop("components", None) or make_components(0)
    kw.setdefault("test_manifest", tmp_path / "root" / "manifests" / "test_val2014.json")
    return train(cfg, tmp_path / "root", paths(name), components=comp, **kw)


def test_loss_matches_a_manual_cross_entropy_so_the_labels_are_not_shifted_twice(tiny_run):
    torch = pytest.importorskip("torch")
    from PIL import Image
    from tiny_ved import TinyImageProcessor, TinyTokenizer, make_tiny_model

    from spcap.training.data import CaptionCollator
    from spcap.training.run import configure_tokens

    tok = TinyTokenizer()
    model = make_tiny_model(len(tok), seed=1).eval()
    configure_tokens(model, tok)
    assert tok.pad_token_id == tok.eos_token_id == model.config.pad_token_id
    assert model.config.decoder_start_token_id == tok.bos_token_id == model.generation_config.decoder_start_token_id
    pixels = TinyImageProcessor()(Image.new("RGB", (8, 8)))["pixel_values"][0]
    captions = ("there is a cup.", "a cup is to the left of a bowl.")
    items = [{"pixel_values": pixels, "caption": c, "image_id": c} for c in captions]
    batch = CaptionCollator(tok, 40)(items)
    out = model(pixel_values=batch["pixel_values"], labels=batch["labels"])
    start = torch.full((2, 1), tok.bos_token_id)
    inputs = torch.cat([start, batch["labels"][:, :-1].clamp(min=0)], dim=1)  # decoder input = [start] + labels[:-1]
    logits = model(pixel_values=batch["pixel_values"], decoder_input_ids=inputs).logits
    manual = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), batch["labels"].reshape(-1))
    assert float(out.loss) == pytest.approx(float(manual), rel=1e-5)


def test_same_seed_gives_the_same_first_step_loss_on_cpu(tiny_run):
    cfg = make_cfg(epochs=1)
    a = _train(tiny_run, cfg, "a")
    b = _train(tiny_run, cfg, "b")
    c = _train(tiny_run, {**cfg, "seed": 8}, "c")
    assert a["loss_first"] == b["loss_first"] and a["losses"] == b["losses"]
    assert c["loss_first"] != a["loss_first"] and a["device"] == "cpu" and a["precision"] == "fp32"


def test_run_writes_metrics_manifest_checkpoints_and_provenance(tiny_run, tmp_path):
    tmp, paths, _ = tiny_run
    test_manifest = tmp / "root" / "manifests" / "test_val2014.json"
    m = _train(tiny_run, make_cfg(epochs=2))
    out = tmp / "run"
    assert m["status"] == "ok" and m["steps"] == 4 and m["epochs_done"] == 2 and len(m["val_history"]) == 2
    assert (out / "checkpoint_best").is_dir() and (out / "checkpoint_last").is_dir() and (out / "resume.pt").is_file()
    assert (out / "checkpoint_best" / "config.json").is_file() and (out / "metrics.json").is_file()
    manifest = json.loads((out / "train.manifest.json").read_text(encoding="utf-8"))
    prov = manifest["metrics"]
    assert prov["test_manifest_sha256"] == hashlib.sha256(test_manifest.read_bytes()).hexdigest()
    assert prov["test_manifest_present"] is True and "resumes" not in manifest
    assert not list(out.glob("*.tmp")) and not list(out.glob("*.old"))  # checkpoints were swapped in, not left behind
    assert prov["rule_version"] == "v3" and prov["caption_format"] == "v3" and prov["unpinned"] is False
    assert set(prov["data_fingerprints"]) == {"train", "val"} and prov["data_sha256"] == m["data_sha256"]
    assert set(prov) >= {"git_commit", "git_dirty", "config_sha256", "full_config_sha256", "libraries", "loss_version"}
    assert (
        manifest["config"]["relations"] == {"depth_diff": 1.5}
        and manifest["config_sha256"] == prov["full_config_sha256"]
    )
    assert "resume" not in manifest["config"]["train"] and manifest["seed"] == 7
    assert m["truncation_check"]["train"]["over_cap"] == 0 and m["n_train"] == 5 and m["n_val"] == 3


@pytest.mark.parametrize("missing", ["none", "absent_file"])
def test_missing_test_manifest_stops_the_run_unless_explicitly_allowed(tiny_run, missing):
    tmp = tiny_run[0]
    manifest = None if missing == "none" else tmp / "nowhere" / "test_val2014.json"
    with pytest.raises(ValueError, match="--allow-no-test-manifest"):
        _train(tiny_run, make_cfg(epochs=1), test_manifest=manifest)
    assert not (tmp / "run").exists()  # refused before any work
    m = _train(tiny_run, make_cfg(epochs=1), test_manifest=manifest, allow_no_test_manifest=True)
    assert m["test_manifest_sha256"] is None and m["test_manifest_present"] is False
    recorded = json.loads((tmp / "run" / "train.manifest.json").read_text(encoding="utf-8"))["metrics"]
    assert recorded["test_manifest_present"] is False


def test_train_or_val_record_in_the_test_manifest_stops_the_run(tiny_run):
    tmp, paths, _ = tiny_run
    manifest = tmp / "root" / "manifests" / "test_val2014.json"
    by_id = {"images": [{"image_id": 100, "file_name": "other.jpg"}]}  # val coco id 100
    manifest.write_text(json.dumps(by_id), encoding="utf-8")
    with pytest.raises(AssertionError, match="overlap"):
        _train(tiny_run, make_cfg(epochs=1))
    by_name = {"images": [{"image_id": 5000, "file_name": "COCO_train2014_000000000002.jpg"}]}  # a train file name
    manifest.write_text(json.dumps(by_name), encoding="utf-8")
    with pytest.raises(AssertionError, match="overlap"):
        _train(tiny_run, make_cfg(epochs=1))
    assert not (tmp / "run" / "metrics.json").exists()


def test_a_test_split_record_in_either_input_stops_the_run(tiny_run):
    from tiny_ved import write_records

    tmp, paths, _ = tiny_run
    p = paths()
    rows = [json.loads(x) for x in (p.val_data / "captions.jsonl").read_text(encoding="utf-8").splitlines()]
    rows[1]["split"] = "test"
    write_records(p.val_data, "val", rows)
    with pytest.raises(ValueError, match="'test' must never be read"):
        _train(tiny_run, make_cfg(epochs=1))
    rows[1]["split"] = None
    write_records(p.val_data, "val", rows)
    with pytest.raises(ValueError, match="split must be one of"):
        _train(tiny_run, make_cfg(epochs=1))
    write_records(p.val_data, "test", [{**r, "split": "test"} for r in rows])  # a whole test output dir
    with pytest.raises(ValueError, match="config.split"):
        _train(tiny_run, make_cfg(epochs=1))
    assert not (tmp / "run" / "metrics.json").exists()


def test_overlapping_train_and_val_stops_the_run(tiny_run):
    from tiny_ved import write_records

    _, paths, _ = tiny_run
    p = paths()
    rows = [json.loads(x) for x in (p.data / "captions.jsonl").read_text(encoding="utf-8").splitlines()]
    write_records(p.val_data, "val", [{**rows[0], "split": "val"}])
    with pytest.raises(AssertionError, match="overlap"):
        _train(tiny_run, make_cfg(epochs=1))


def test_overlong_caption_stops_the_run_before_training(tiny_run):
    with pytest.raises(ValueError, match="nothing is truncated"):
        _train(tiny_run, make_cfg(epochs=1, max_target_tokens=6))


def test_unpinned_run_is_refused_before_any_work(tiny_run, monkeypatch):
    cfg = make_cfg(epochs=1)
    cfg["model"]["decoder_revision"] = None
    with pytest.raises(ValueError, match="not pinned"):
        _train(tiny_run, cfg)
    assert not (tiny_run[0] / "run").exists()
    assert _train(tiny_run, cfg, allow_unpinned=True)["unpinned"] is True


def _cli_train(cli, tiny, name, *extra):
    tmp, paths, _ = tiny
    p = paths(name)
    argv = ["train", "--data", str(p.data), "--images", str(p.images), "--val-data", str(p.val_data)]
    argv += ["--val-images", str(p.val_images), "--out", str(p.out), "--device", "cpu", *extra]
    return cli.main(argv), p.out


def _patch_cli(monkeypatch, tiny, cfg):
    from spcap import cli
    from spcap.training import run

    tmp, _, make_components = tiny
    monkeypatch.setattr(cli, "_config", lambda args: (cfg, tmp / "root"))
    monkeypatch.setattr(run, "load_pretrained", lambda data_root, pins: make_components(0))
    return cli


def test_cli_resume_after_interruption_reaches_the_same_final_loss(tiny_run, monkeypatch):
    cli = _patch_cli(monkeypatch, tiny_run, make_cfg(epochs=3))
    rc, full = _cli_train(cli, tiny_run, "full")
    assert rc == 0
    rc, part = _cli_train(cli, tiny_run, "part", "--max-steps", "3")  # stops inside epoch 2, mid-epoch
    first = json.loads((part / "metrics.json").read_text(encoding="utf-8"))
    assert rc == 0 and first["steps"] == 3 and first["epochs_done"] == 1 and len(first["val_history"]) == 1
    assert first["stopped_by_max_steps"] is True
    leg1 = json.loads((part / "train.manifest.json").read_text(encoding="utf-8"))
    rc, _ = _cli_train(cli, tiny_run, "part", "--resume")  # run-control keys differ from the first leg
    assert rc == 0
    a = json.loads((full / "metrics.json").read_text(encoding="utf-8"))
    b = json.loads((part / "metrics.json").read_text(encoding="utf-8"))
    assert a["stopped_by_max_steps"] is False and b["stopped_by_max_steps"] is False
    leg2 = json.loads((part / "train.manifest.json").read_text(encoding="utf-8"))
    assert {k: v for k, v in leg2.items() if k != "resumes"} == leg1  # the first leg's provenance is untouched
    assert len(leg2["resumes"]) == 1 and set(leg2["resumes"][0]) >= {"created_utc", "git_commit", "git_dirty"}
    assert (
        leg2["resumes"][0]["run_control"]["resume"] is True
        and leg2["resumes"][0]["run_control"].get("max_steps") is None
    )
    assert a["steps"] == b["steps"] == 6 and a["epochs_done"] == b["epochs_done"] == 3
    assert a["loss_last"] == b["loss_last"] and a["losses"] == b["losses"] and a["lrs"] == b["lrs"]
    assert a["val_history"] == b["val_history"] and a["best"] == b["best"]


def test_resume_file_is_tensors_only_and_loaded_with_weights_only(tiny_run, monkeypatch):
    torch = pytest.importorskip("torch")
    cli = _patch_cli(monkeypatch, tiny_run, make_cfg(epochs=2))
    _, out = _cli_train(cli, tiny_run, "r", "--max-steps", "2")
    ck = torch.load(out / "resume.pt", map_location="cpu", weights_only=True)  # raises on any pickled object
    assert set(ck) >= {"trainable", "opt", "scaler", "state", "rng_cpu", "rng_py_np", "config_sha256", "data_sha256"}
    seen = []
    real = torch.load
    monkeypatch.setattr(torch, "load", lambda *a, **k: (seen.append(k.get("weights_only")), real(*a, **k))[1])
    assert _cli_train(cli, tiny_run, "r", "--resume")[0] == 0
    assert seen == [True]


def test_resume_is_refused_when_the_config_or_the_data_changed(tiny_run, monkeypatch):
    from tiny_ved import write_records

    cli = _patch_cli(monkeypatch, tiny_run, make_cfg(epochs=2))
    _cli_train(cli, tiny_run, "r", "--max-steps", "2")
    _patch_cli(monkeypatch, tiny_run, make_cfg(epochs=2, lr=3e-2))
    with pytest.raises(RuntimeError, match="different config or data"):
        _cli_train(cli, tiny_run, "r", "--resume")
    _patch_cli(monkeypatch, tiny_run, make_cfg(epochs=2))
    p = tiny_run[1]("r")
    rows = [json.loads(x) for x in (p.data / "captions.jsonl").read_text(encoding="utf-8").splitlines()]
    rows[0]["caption"] = "cups side by side."  # was 'there is a cup.'
    write_records(p.data, "train", rows)
    with pytest.raises(RuntimeError, match="different config or data"):
        _cli_train(cli, tiny_run, "r", "--resume")


def _write_exclusions(tmp, ghosts):
    import hashlib

    man = tmp / "root" / "manifests" / "test_val2014.json"
    rows = [{"split": "val", "file_name": g} for g in ghosts]  # names not in val: the val set stays the same
    meta = {
        "version": "phash64-v1",
        "input_sha256": {"test": hashlib.sha256(man.read_bytes()).hexdigest()},
        "n_images": {"test": 2},
    }
    (tmp / "root" / "manifests" / "exclude_near_duplicates.json").write_text(
        json.dumps({"meta": meta, "exclude": rows}), encoding="utf-8"
    )


def test_resume_is_refused_when_the_exclusion_list_changed_but_not_when_it_is_the_same(tiny_run, monkeypatch):
    cli = _patch_cli(monkeypatch, tiny_run, make_cfg(epochs=2))
    tmp = tiny_run[0]
    _write_exclusions(tmp, ["ghost1.jpg"])
    _cli_train(cli, tiny_run, "r", "--max-steps", "2")
    assert _cli_train(cli, tiny_run, "r", "--resume")[0] == 0  # same list: fine
    _cli_train(cli, tiny_run, "r2", "--max-steps", "2")
    _write_exclusions(tmp, ["ghost1.jpg", "ghost2.jpg"])  # list changed
    with pytest.raises(RuntimeError, match="exclusion list"):
        _cli_train(cli, tiny_run, "r2", "--resume")
    (tmp / "root" / "manifests" / "exclude_near_duplicates.json").unlink()  # list removed: 'none'
    with pytest.raises(RuntimeError, match="'none'"):
        _cli_train(cli, tiny_run, "r2", "--resume")


def test_train_refuses_an_exclusion_list_built_from_another_test_manifest(tiny_run, monkeypatch):
    cli = _patch_cli(monkeypatch, tiny_run, make_cfg(epochs=1))
    tmp = tiny_run[0]
    _write_exclusions(tmp, [])
    man = tmp / "root" / "manifests" / "test_val2014.json"
    doc = json.loads(man.read_text(encoding="utf-8"))
    doc["images"].append({"image_id": 902, "file_name": "COCO_val2014_000000000902.jpg"})  # select-test re-run
    man.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(ValueError, match="another test manifest"):
        _cli_train(cli, tiny_run, "x")


def test_lr_schedule_does_not_advance_on_an_fp16_overflow_skipped_step(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from spcap.training import loop

    model, spec = _linear_spec(tmp_path, [1.0, 2.0, 3.0], lr=0.1, warmup_frac=0.0)
    monkeypatch.setattr(torch.optim, "AdamW", _RecordingOpt)
    _RecordingOpt.log = []
    tr = loop.Trainer(model, spec)

    class FakeScaler:  # step 1 overflows (scale halves, optimizer skipped); the others are applied
        def __init__(self):
            self.value, self.n = 8.0, 0

        def get_scale(self):
            return self.value

        def step(self, opt):
            self.n += 1
            if self.n != 1:
                opt.step()

        def update(self):
            if self.n == 1:
                self.value /= 2

        def scale(self, loss):
            return loss

    tr.scaler = FakeScaler()
    metrics = tr.fit()
    assert metrics["steps"] == 3 and metrics["skipped_steps"] == 1
    total = tr.total_steps
    expected = [0.1 * loop.lr_factor(s, total, tr.warmup) for s in (0, 0, 1)]  # the skipped step's lr is reused
    assert metrics["lrs"] == pytest.approx(expected)
    assert tr.st["sched_step"] == 2


def test_resume_without_a_checkpoint_starts_fresh(tiny_run, monkeypatch, capsys):
    cli = _patch_cli(monkeypatch, tiny_run, make_cfg(epochs=1))
    rc, out = _cli_train(cli, tiny_run, "fresh", "--resume")
    assert rc == 0 and "starting from scratch" in capsys.readouterr().out  # cli.main resets logging to stdout
    assert json.loads((out / "metrics.json").read_text(encoding="utf-8"))["steps"] == 2


def test_cli_train_reports_cuda_absence_with_the_way_out(tiny_run, monkeypatch):
    torch = pytest.importorskip("torch")
    cli = _patch_cli(monkeypatch, tiny_run, make_cfg(epochs=1))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    tmp, paths, _ = tiny_run
    p = paths("nocuda")
    argv = ["train", "--data", str(p.data), "--images", str(p.images), "--val-data", str(p.val_data)]
    with pytest.raises(RuntimeError, match="--device cpu"):
        cli.main([*argv, "--val-images", str(p.val_images), "--out", str(p.out), "--device", "cuda"])
    assert not p.out.exists()
