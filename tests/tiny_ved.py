"""Tiny random VisionEncoderDecoder, word tokenizer, image processor and prepare-data style dataset for tests.
No download, no GPU. Import it only after pytest.importorskip("torch") / ("transformers")."""

from __future__ import annotations

import json
import re
from pathlib import Path

CAPTIONS = [
    "there is a cup.",
    "a cup is to the left of a bowl.",
    "a cup is to the left of and above a bowl.",
    "a bowl is above a chair. a cup is in front of a chair.",
    "cups side by side.",
    "a bottle is behind a chair and a cup is to the right of a bottle.",
]
DATA_WORDS = sorted({w for c in CAPTIONS for w in re.findall(r"\w+|\.", c)})
IMG = 32


class TinyTokenizer:
    """Word-level stand-in for the GPT-2 tokenizer: eos = bos = pad = 0 (as GPT-2 where pad is set to eos)."""

    eos_token, bos_token = "<eos>", "<eos>"
    eos_token_id = bos_token_id = 0

    def __init__(self, words: list[str] = DATA_WORDS):
        self.vocab = {"<eos>": 0, **{w: i + 1 for i, w in enumerate(words)}}
        self.pad_token = None  # like GPT-2: configure_tokens must set pad = eos

    @property
    def pad_token_id(self) -> int | None:
        return self.eos_token_id if self.pad_token is not None else None

    def __len__(self) -> int:
        return len(self.vocab)

    def __call__(self, texts: list[str], add_special_tokens: bool = True) -> dict:
        assert not add_special_tokens, "the collator must ask for no special tokens"
        return {"input_ids": [[self.vocab[w] for w in re.findall(r"\w+|\.", t)] for t in texts]}

    def batch_decode(self, batch: list[list[int]], skip_special_tokens: bool = True) -> list[str]:
        inv = {i: w for w, i in self.vocab.items()}
        return [
            re.sub(r" \.", ".", " ".join(inv[i] for i in ids if not (skip_special_tokens and i == self.eos_token_id)))
            for ids in batch
        ]

    def save_pretrained(self, path: Path) -> None:
        Path(path).mkdir(parents=True, exist_ok=True)
        (Path(path) / "vocab.json").write_text(json.dumps(self.vocab), encoding="utf-8")


class TinyImageProcessor:
    """PIL image -> {'pixel_values': (1, 3, IMG, IMG) float tensor in [-1, 1]}; same call shape as ViTImageProcessor."""

    def __call__(self, image, return_tensors: str = "pt") -> dict:
        import numpy as np
        import torch

        arr = np.asarray(image.resize((IMG, IMG)), dtype=np.float32) / 127.5 - 1.0
        return {"pixel_values": torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).contiguous()}

    def save_pretrained(self, path: Path) -> None:
        Path(path).mkdir(parents=True, exist_ok=True)
        (Path(path) / "preprocessor_config.json").write_text("{}", encoding="utf-8")


def make_tiny_model(vocab_size: int, seed: int = 0):
    """VisionEncoderDecoderModel with a 1-layer ViT and a 1-layer GPT-2 (random weights, cross-attention included).
    Dropout is left ON in the decoder, so resume tests also cover the RNG state."""
    import torch
    from transformers import GPT2Config, VisionEncoderDecoderConfig, VisionEncoderDecoderModel, ViTConfig

    torch.manual_seed(seed)
    enc = ViTConfig(
        image_size=IMG, patch_size=16, hidden_size=16, num_hidden_layers=1, num_attention_heads=2, intermediate_size=32
    )
    dec = GPT2Config(vocab_size=vocab_size, n_embd=16, n_layer=1, n_head=2, n_positions=64, n_ctx=64)
    cfg = VisionEncoderDecoderConfig.from_encoder_decoder_configs(enc, dec)
    return VisionEncoderDecoderModel(config=cfg)


def make_components(seed: int = 0):
    from spcap.training.run import Components

    tok = TinyTokenizer()
    return Components(make_tiny_model(len(tok), seed), tok, TinyImageProcessor())


def write_split(root: Path, split: str, n: int, start_id: int = 1) -> tuple[Path, Path]:
    """images dir + prepare-data output dir for `split` with n records, in the real layout (captions.jsonl,
    prepare_data.manifest.json, image_file relative to the images dir). Returns (data_dir, images_dir)."""
    from PIL import Image

    from spcap.data.captions import CAPTION_FORMAT
    from spcap.data.relations import RULE_VERSION

    data_dir, images = Path(root) / f"{split}_data", Path(root) / f"{split}_images"
    data_dir.mkdir(parents=True)
    images.mkdir(parents=True)
    rows = []
    for k in range(n):
        coco_id = start_id + k
        name = f"COCO_{'train' if split == 'train' else 'val'}2014_{coco_id:012d}.jpg"
        shade = (37 * coco_id) % 256
        Image.new("RGB", (48, 40), (shade, 255 - shade, (shade * 7) % 256)).save(images / name)
        rows.append(
            {
                "image_id": name[:-4],
                "coco_id": coco_id,
                "image_file": name,
                "split": split,
                "language": "en",
                "rule_version": RULE_VERSION,
                "caption_format": CAPTION_FORMAT,
                "caption": CAPTIONS[k % len(CAPTIONS)],
                "triples": [],
                "n_dropped": 0,
                "complete": True,
                "truncated": False,
                "n_sentences_dropped": 0,
            }
        )
    write_records(data_dir, split, rows)
    return data_dir, images


def write_records(data_dir: Path, split: str | None, rows: list[dict]) -> None:
    """Write captions.jsonl + a manifest whose config.split is `split`."""
    (data_dir / "captions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (data_dir / "prepare_data.manifest.json").write_text(
        json.dumps({"name": "prepare_data", "config": {"split": split}, "metrics": {"samples": len(rows)}}),
        encoding="utf-8",
    )
