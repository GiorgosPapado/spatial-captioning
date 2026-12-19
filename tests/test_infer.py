"""infer on the tiny random VisionEncoderDecoder (tests/tiny_ved.py): CPU, no download. The pure parts need no torch."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from spcap import infer


def test_importing_infer_loads_neither_torch_nor_transformers():
    code = "import sys, spcap.infer; print(any(m.split('.')[0] in ('torch', 'transformers') for m in sys.modules))"
    src = str(Path(__file__).resolve().parents[1] / "src")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=src, check=True)
    assert out.stdout.strip() == "False"


def test_max_new_tokens_is_derived_from_the_word_budget_and_capped_by_the_label_cap():
    assert infer.max_new_tokens_for(50) == 101  # ceil(2 * 50) + 1: HF max_new_tokens counts the eos it generates
    assert infer.max_new_tokens_for(50, max_target_tokens=96) == 96  # the cap binds: training labels incl. eos <= 96
    assert infer.max_new_tokens_for(10, max_target_tokens=96) == 21  # the cap does not bind
    assert infer.max_new_tokens_for(47, max_target_tokens=96) == 95
    with pytest.raises(ValueError):
        infer.max_new_tokens_for(0)


class FakeTok:
    eos_token_id = 50256  # GPT-2: decoder_start == bos == eos == pad == 50256

    def batch_decode(self, batch, skip_special_tokens=True):
        return [" ".join(f"w{i}" for i in ids if i != self.eos_token_id) + " " for ids in batch]


def test_decode_rows_handles_start_eq_eos_immediate_eos_and_no_eos():
    E = 50256
    rows = [
        [E, 5, 6, E, E, E],  # normal: text, eos, padding (pad == eos)
        [E, E, E, E, E, E],  # immediate eos: empty, NOT truncated
        [E, 5, 6, 7, 8, 9],  # no eos within max_new_tokens: truncated
        [E, 5, E, 7, E, E],  # the first eos ends the text; later ids are ignored
    ]
    got = infer.decode_rows(rows, FakeTok())
    assert [(g.text, g.truncated, g.n_tokens) for g in got] == [
        ("w5 w6", False, 2),
        ("", False, 0),
        ("w5 w6 w7 w8 w9", True, 5),
        ("w5", False, 1),
    ]
    other = FakeTok()
    other.eos_token_id = 2  # a tokenizer whose start token (1) differs from eos: the start id is skipped, not decoded
    assert [g.text for g in infer.decode_rows([[1, 5, 2]], other)] == ["w5"]


def test_missing_weights_file_is_an_actionable_error(tmp_path):
    (tmp_path / "pytorch_model.bin").write_bytes(b"x")
    with pytest.raises(FileNotFoundError, match="model.safetensors"):
        infer.Captioner.from_checkpoint(tmp_path, "cpu", 10)


def test_device_names_are_validated_and_cpu_needs_no_torch():
    assert infer.resolve_device("cpu") == "cpu"
    with pytest.raises(ValueError, match="unknown device"):
        infer.resolve_device("tpu")


def test_cuda_without_cuda_falls_back_to_cpu_with_a_warning(caplog, monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)  # simulate a CPU-only host
    with caplog.at_level("WARNING"):
        assert infer.resolve_device("cuda") == "cpu"
    assert "falling back to the CPU" in caplog.text
    assert infer.resolve_device("auto") == "cpu"


def test_missing_checkpoint_is_an_actionable_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="checkpoint_best"):
        infer.Captioner.from_checkpoint(tmp_path / "nope", "cpu", 10)


@pytest.fixture
def tiny(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("PIL")
    from tiny_ved import make_components, write_split

    from spcap.training.run import configure_tokens

    comp = make_components(seed=3)
    configure_tokens(comp.model, comp.tokenizer)
    _, images = write_split(tmp_path, "val", 5, start_id=100)
    return comp, sorted(images.glob("*.jpg")), tmp_path


def test_infer_smoke_on_cpu_is_greedy_deterministic_and_flags_truncation(tiny):
    comp, paths, _ = tiny
    cap = infer.Captioner(comp.model, comp.tokenizer, comp.image_processor, "cpu", max_new_tokens=6)
    first = cap.generate(paths)
    assert len(first) == 5 and first == cap.generate(paths)  # greedy: same input, same output
    assert cap.generate_batched(paths, batch_size=2) == first  # batching does not change the result
    for g in first:
        assert isinstance(g.text, str) and g.n_tokens <= 6
        assert g.truncated == (g.n_tokens == 6)  # no eos within the cap <=> cut off
    assert not cap.model.training
    assert cap.precision == "fp32" and str(next(cap.model.parameters()).dtype) == "torch.float32"
    assert cap.generation_config()["eos_token_id"] == 0 and cap.generation_config()["pad_token_id"] == 0


def test_a_half_precision_model_is_cast_to_float32(tiny):
    import torch

    comp, paths, _ = tiny
    comp.model.half()
    cap = infer.Captioner(comp.model, comp.tokenizer, comp.image_processor, "cpu", max_new_tokens=3)
    assert next(cap.model.parameters()).dtype == torch.float32 and len(cap.generate(paths[:2])) == 2


def test_cuda_out_of_memory_suggests_a_smaller_batch_size(tiny, monkeypatch):
    import torch

    comp, paths, _ = tiny
    cap = infer.Captioner(comp.model, comp.tokenizer, comp.image_processor, "cpu", max_new_tokens=3)

    def boom(**kwargs):
        raise torch.cuda.OutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr(cap.model, "generate", boom)
    with pytest.raises(RuntimeError, match="smaller --batch-size"):
        cap.generate(paths[:4])


def test_evaluate_end_to_end_with_the_tiny_model(tiny):
    from spcap.eval.evaluate import run_evaluation
    from spcap.eval.parse import parse_caption
    from tiny_ved import write_records, write_split

    comp, _, root = tiny
    train_dir, _ = write_split(root, "train", 5, start_id=1)
    val_dir, val_images = root / "val_data", root / "val_images"
    for d in (train_dir, val_dir):  # the helper writes empty triples: make them match the captions
        split = "train" if d == train_dir else "val"
        rows = [json.loads(x) for x in (d / "captions.jsonl").read_text(encoding="utf-8").splitlines()]
        for r in rows:
            r["triples"] = [list(t) for t in parse_caption(r["caption"]).triples]
        write_records(d, split, rows)
    (root / "ckpt").mkdir()
    (root / "ckpt" / "model.safetensors").write_bytes(b"w")  # evaluate needs the weights file for its provenance
    cap = infer.Captioner(comp.model, comp.tokenizer, comp.image_processor, "cpu", max_new_tokens=8)
    cfg = {"seed": 3, "model": {"encoder": "tiny-vit", "decoder": "tiny-gpt2", "max_caption_words": 50}}
    report = run_evaluation(
        cfg, captioner=cap, checkpoint=root / "ckpt", data_dir=val_dir, images_dir=val_images, train_dir=train_dir,
        out=root / "report.json", test_manifest=root / "none.json", n_boot=10, limit=4,
    )  # fmt: skip
    assert report["n_images"] == 4 and report["decode"]["device"] == "cpu" and report["decode"]["max_new_tokens"] == 8
    assert (root / "report.json").is_file() and report["n_truncated"] <= 4
