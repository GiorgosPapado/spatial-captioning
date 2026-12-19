"""Training guards: hub calls enforce revision and cache_dir, resume refuses another precision/device, a diverged val
loss fails the run, fp16 overflow steps are skipped, non-fp32 weights are refused. Tiny model, CPU, no download."""

import json

import pytest

from test_training_loop import (  # noqa: F401  (tiny_run is a fixture)
    _cli_train,
    _linear_spec,
    _patch_cli,
    make_cfg,
    tiny_run,
)

SHA_ENC, SHA_DEC = "a" * 40, "b" * 40


def _fake_hub(monkeypatch, tmp_path):
    """Replace every transformers Auto*.from_pretrained that load_pretrained uses by a recorder that returns tiny
    random objects. load_pretrained itself is NOT patched."""
    pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from tiny_ved import IMG, TinyImageProcessor, TinyTokenizer
    from transformers import GPT2Config, GPT2LMHeadModel, ViTConfig, ViTModel

    calls = []

    def make(name, build):
        def fake(*args, **kwargs):
            calls.append((name, args[0], kwargs))
            return build(args[0], kwargs)

        monkeypatch.setattr(getattr(transformers, name), "from_pretrained", fake)

    vit = ViTConfig(
        image_size=IMG, patch_size=16, hidden_size=16, num_hidden_layers=1, num_attention_heads=2, intermediate_size=32
    )
    gpt = GPT2Config(vocab_size=len(TinyTokenizer()), n_embd=16, n_layer=1, n_head=2, n_positions=64, n_ctx=64)
    make("AutoTokenizer", lambda i, kw: TinyTokenizer())
    make("AutoImageProcessor", lambda i, kw: TinyImageProcessor())
    make("AutoConfig", lambda i, kw: vit if i == "tiny-vit" else gpt)
    make("AutoModel", lambda i, kw: ViTModel(kw["config"]))
    make("AutoModelForCausalLM", lambda i, kw: GPT2LMHeadModel(kw["config"]))
    return calls


def _pins(**over):
    from spcap.training.run import check_pins

    cfg = {"encoder": "tiny-vit", "encoder_revision": SHA_ENC, "decoder": "tiny-gpt2", "decoder_revision": SHA_DEC}
    return check_pins({**cfg, **over})


def test_load_pretrained_passes_revision_and_cache_dir_to_every_hub_call(tmp_path, monkeypatch):
    from spcap.training import run

    calls = _fake_hub(monkeypatch, tmp_path)
    monkeypatch.setattr(run, "resolve_snapshot_commit", lambda repo, rev, cache: rev)  # the cache holds the pin
    pins = _pins()
    comp = run.load_pretrained(tmp_path, pins)
    cache = str(tmp_path / "weights" / "hf")
    expected = {
        "AutoTokenizer": ("tiny-gpt2", SHA_DEC),
        "AutoImageProcessor": ("tiny-vit", SHA_ENC),
        "AutoConfig": None,  # called for both models
        "AutoModel": ("tiny-vit", SHA_ENC),
        "AutoModelForCausalLM": ("tiny-gpt2", SHA_DEC),
    }
    assert {c[0] for c in calls} == set(expected) and len(calls) == 6
    for name, ident, kwargs in calls:
        assert kwargs["cache_dir"] == cache, name
        want = {"tiny-vit": SHA_ENC, "tiny-gpt2": SHA_DEC}[ident]
        assert kwargs["revision"] == want, f"{name} {ident} did not get its pinned revision"
        if expected[name] is not None:
            assert (ident, kwargs["revision"]) == expected[name]
    assert {c[1] for c in calls if c[0] == "AutoConfig"} == {"tiny-vit", "tiny-gpt2"}
    dec_cfg = comp.model.decoder.config
    assert dec_cfg.is_decoder and dec_cfg.add_cross_attention and not comp.model.encoder.config.is_decoder
    assert comp.model.config.tie_word_embeddings is False
    assert pins["encoder"]["resolved_commit"] == SHA_ENC and pins["decoder"]["pinned"] is True


def test_unpinned_models_are_loaded_without_a_revision_and_marked_unpinned(tmp_path, monkeypatch):
    from spcap.training import run
    from spcap.training.run import check_pins

    calls = _fake_hub(monkeypatch, tmp_path)
    monkeypatch.setattr(run, "resolve_snapshot_commit", lambda repo, rev, cache: "c" * 40)  # whatever main was
    pins = check_pins(
        {"encoder": "tiny-vit", "encoder_revision": None, "decoder": "tiny-gpt2", "decoder_revision": "main"},
        allow_unpinned=True,
    )
    run.load_pretrained(tmp_path, pins)
    assert all(kw["revision"] is None for n, i, kw in calls)  # a non-hash revision is dropped, not forwarded
    assert pins["encoder"] == {"id": "tiny-vit", "revision": None, "pinned": False, "resolved_commit": "c" * 40}
    assert pins["decoder"]["pinned"] is False and pins["decoder"]["resolved_commit"] == "c" * 40


def test_a_cached_snapshot_other_than_the_pin_is_an_error_and_unconfirmed_is_not_pinned(tmp_path, monkeypatch):
    from spcap.training import run

    _fake_hub(monkeypatch, tmp_path)
    monkeypatch.setattr(run, "resolve_snapshot_commit", lambda repo, rev, cache: "c" * 40)
    with pytest.raises(RuntimeError, match="cache holds snapshot"):
        run.load_pretrained(tmp_path, _pins())
    monkeypatch.setattr(run, "resolve_snapshot_commit", lambda repo, rev, cache: None)
    pins = _pins()
    run.load_pretrained(tmp_path, pins)  # still loaded with the pin, but the manifest must not claim it was confirmed
    assert pins["encoder"]["pinned"] is False and pins["encoder"]["resolved_commit"] is None


def test_resume_is_refused_for_another_precision_or_device(tiny_run, monkeypatch):
    torch = pytest.importorskip("torch")
    cli = _patch_cli(monkeypatch, tiny_run, make_cfg(epochs=2))
    _, out = _cli_train(cli, tiny_run, "r", "--max-steps", "2")
    ck = torch.load(out / "resume.pt", map_location="cpu", weights_only=True)
    assert ck["precision"] == "fp32" and ck["device_type"] == "cpu"
    for field, value in (("precision", "bf16"), ("device_type", "cuda")):
        torch.save({**ck, field: value}, out / "resume.pt")
        with pytest.raises(RuntimeError, match="Resume with the same precision and device"):
            _cli_train(cli, tiny_run, "r", "--resume")
    torch.save(ck, out / "resume.pt")
    assert _cli_train(cli, tiny_run, "r", "--resume")[0] == 0


def test_repeated_non_finite_val_loss_fails_the_run(tmp_path):
    pytest.importorskip("torch")
    from spcap.training import loop

    model, spec = _linear_spec(tmp_path, [1.0, 2.0], epochs=5)
    saved = []
    spec.validate = lambda m: {"val_loss": float("nan")}
    spec.save_best = lambda: saved.append("best")
    spec.save_last = lambda: saved.append("last")
    metrics = loop.fit(model, spec)
    assert metrics["status"] == "nonfinite_val_loss" and metrics["epochs_done"] == 2 and metrics["best"] is None
    assert saved == []  # no 'last' checkpoint for a failed run
    assert json.loads((tmp_path / "run" / "metrics.json").read_text(encoding="utf-8"))["status"] == "nonfinite_val_loss"


def test_cli_exits_non_zero_when_the_val_loss_diverges(tiny_run, monkeypatch):
    from spcap.training import loop

    cli = _patch_cli(monkeypatch, tiny_run, make_cfg(epochs=3))
    monkeypatch.setattr(loop, "evaluate_loss", lambda *a, **k: {"loss": float("nan"), "tokens": 1, "items": 1})
    rc, out = _cli_train(cli, tiny_run, "nan")
    assert rc == 1 and json.loads((out / "metrics.json").read_text(encoding="utf-8"))["status"] == "nonfinite_val_loss"
    assert not (out / "checkpoint_last").exists()


def test_a_single_non_finite_val_loss_does_not_fail_the_run(tmp_path):
    pytest.importorskip("torch")
    from spcap.training import loop

    model, spec = _linear_spec(tmp_path, [1.0, 2.0], epochs=3)
    val = iter([float("nan"), 0.5, 0.4])
    spec.validate = lambda m: {"val_loss": next(val)}
    metrics = loop.fit(model, spec)
    assert metrics["status"] == "ok" and metrics["best"] == {"val_loss": 0.4, "epoch": 3}


def test_fp16_overflow_step_is_skipped_by_the_scaler_and_counted(tmp_path, monkeypatch):
    """CPU stand-in for the GPU fp16 path: resolve_precision says fp16 without autocast, so the real GradScaler
    (device 'cpu') sees an inf gradient on one micro-batch and must skip exactly that optimizer step."""
    torch = pytest.importorskip("torch")
    from spcap.training import loop

    monkeypatch.setattr(loop, "resolve_precision", lambda name, device: ("fp16", None))
    model, spec = _linear_spec(tmp_path, [float("inf"), 1.0, 2.0], lr=0.1)
    metrics = loop.fit(model, spec)
    assert metrics["precision"] == "fp16" and metrics["steps"] == 3 and metrics["skipped_steps"] == 1
    assert (
        torch.isfinite(model.weight).all() and float(model.weight.detach()) != 0.0
    )  # the two finite steps did update it


def test_half_precision_trainable_weights_are_refused(tmp_path):
    pytest.importorskip("torch")
    from spcap.training import loop

    model, spec = _linear_spec(tmp_path, [1.0])
    with pytest.raises(ValueError, match="not float32"):
        loop.fit(model.half(), spec)


def test_checkpoint_swap_keeps_the_previous_checkpoint_when_saving_fails(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from tiny_ved import make_components

    from spcap.training.run import _save

    comp = make_components(0)
    target = tmp_path / "checkpoint_best"
    _save(comp, target)
    before = (target / "config.json").read_bytes()

    def boom(path):
        raise OSError("disk full")

    comp.image_processor.save_pretrained = boom
    with pytest.raises(OSError):
        _save(comp, target)
    assert (target / "config.json").read_bytes() == before  # untouched; the half-written folder is only the .tmp one
