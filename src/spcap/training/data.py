"""Caption data for training: reads the prepare-data outputs (captions.jsonl + images), batching and collation.

Split policy: training reads `train` and `val` only. A record whose split is null, unknown or 'test' is refused,
and no test image or id is ever loaded by this module (run.py only hashes the test manifest and checks the train/val
records against its ids). torch, PIL and numpy are imported inside the functions that need them,
so the pure parts (record validation, batching) import and test without the ML stack.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Callable

from .. import lineage
from ..data.assemble import validate_record
from ..data.captions import CAPTION_FORMAT
from ..data.dedup import apply_exclusions
from ..data.relations import RULE_VERSION
from ..data.subset import assert_disjoint

MANIFEST = "prepare_data.manifest.json"
CAPTIONS = "captions.jsonl"
TRAIN_SPLITS = ("train", "val")
KNOWN_SPLITS = ("train", "val", "test")
IGNORE_INDEX = -100
LABEL_VERSION = "ved-eos-kept-v1"  # labels = caption ids + eos, padding -100, the first eos is a real label
LOSS_VERSION = (
    "ved-token-mean-ce-v1"  # mean cross-entropy over label tokens != -100, per micro-batch (loop.caption_loss)
)


def read_manifest(data_dir: Path) -> dict[str, Any]:
    path = Path(data_dir) / MANIFEST
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found: run prepare-data first (it writes the manifest this run pins)")
    return json.loads(path.read_text(encoding="utf-8"))


def data_fingerprint(data_dir: Path) -> dict[str, str]:
    """sha256 of the prepare-data manifest (which pins config, inputs and an outputs digest) and of captions.jsonl
    itself, so an edited caption file is noticed even when the manifest is untouched."""
    data_dir = Path(data_dir)
    return {
        "manifest_sha256": lineage.file_sha256(data_dir / MANIFEST),
        "captions_sha256": lineage.file_sha256(data_dir / CAPTIONS),
    }


def _check_split(rec: dict, expected: str, where: str) -> None:
    split = rec.get("split")
    if not isinstance(split, str) or split not in KNOWN_SPLITS:
        raise ValueError(f"{where}: split must be one of {KNOWN_SPLITS}, got {split!r}")
    if split == "test":
        raise ValueError(f"{where}: split 'test' must never be read during training")
    if split != expected:
        raise ValueError(f"{where}: record split {split!r} but {expected!r} was requested")


def _check_record(rec: dict, expected: str, where: str, max_words: int | None) -> None:
    _check_split(rec, expected, where)
    try:
        validate_record(rec)
    except ValueError as e:
        raise ValueError(f"{where}: {e}") from e
    caption = rec.get("caption")
    if not isinstance(caption, str) or not caption.strip():
        raise ValueError(f"{where}: caption must be a non-empty string")
    if rec["rule_version"] != RULE_VERSION or rec["caption_format"] != CAPTION_FORMAT:
        raise ValueError(
            f"{where}: made with rule_version {rec['rule_version']!r} / caption_format {rec['caption_format']!r}, "
            f"this code expects {RULE_VERSION!r} / {CAPTION_FORMAT!r}: re-run prepare-data"
        )
    if max_words is not None and len(caption.split()) > max_words:
        raise ValueError(f"{where}: caption has {len(caption.split())} words, over the budget of {max_words}")


def read_split(
    data_dir: Path, split: str, max_words: int | None = None, excluded: dict[str, set[str]] | None = None
) -> list[dict]:
    """Records of one prepare-data output dir, sorted by image_id. Refuses: a split other than train/val, a
    manifest or record with another split, null/unknown/test split values, a wrong rule version or caption format,
    a missing contract field, an empty caption, one over the word budget, a duplicate image_id. `excluded`
    (data.dedup.load_exclusions) drops the listed near-duplicate images of this split after validation."""
    if split not in TRAIN_SPLITS:
        raise ValueError(f"cannot read split {split!r} for training: only {TRAIN_SPLITS} (never 'test')")
    data_dir = Path(data_dir)
    manifest_split = (read_manifest(data_dir).get("config") or {}).get("split")
    if manifest_split != split:
        raise ValueError(f"{data_dir / MANIFEST}: config.split is {manifest_split!r}, expected {split!r}")
    rows: list[dict] = []
    path = data_dir / CAPTIONS
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        rec = json.loads(line)
        _check_record(rec, split, f"{path}:{n}", max_words)
        rows.append(rec)
    ids = [r["image_id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: duplicate image_id values: one caption per image is expected")
    if not rows:
        raise ValueError(f"{path} holds no records")
    return sorted(apply_exclusions(rows, excluded, split), key=lambda r: r["image_id"])


def split_entries(rows: list[dict]) -> list[dict]:
    """Records as {image_id, file_name} entries (COCO id, or the file stem when there is none) for the subset
    module's disjointness checks."""
    return [
        {"image_id": r["coco_id"] if r.get("coco_id") is not None else r["image_id"], "file_name": r["image_file"]}
        for r in rows
    ]


def assert_splits_disjoint(train: list[dict], val: list[dict]) -> None:
    """Train and val records share no COCO id (or file stem when there is none) and no image file."""
    assert_disjoint(split_entries(train), split_entries(val))


def check_images_exist(records: list[dict], images_dir: Path) -> None:
    missing = [r["image_file"] for r in records if not (Path(images_dir) / r["image_file"]).is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} of {len(records)} images missing under {images_dir}: {missing[:3]}")


def encode_caption(tokenizer: Any, caption: str) -> list[int]:
    """Label ids of one caption: the tokenizer's ids without special tokens, then eos. The decoder start token is
    NOT part of the labels: the model shifts the labels right and prepends decoder_start_token_id itself."""
    ids = list(tokenizer([caption], add_special_tokens=False)["input_ids"][0])
    return ids + [int(tokenizer.eos_token_id)]


def check_truncation(tokenizer: Any, records: list[dict], max_tokens: int) -> dict[str, Any]:
    """Label lengths (caption ids + eos) against max_tokens. Refuses, never truncates silently."""
    lengths = [len(encode_caption(tokenizer, r["caption"])) for r in records]
    over = [r["image_id"] for r, n in zip(records, lengths) if n > max_tokens]
    if over:
        raise ValueError(
            f"{len(over)} captions need more than max_target_tokens={max_tokens} tokens (e.g. {over[:3]}, longest "
            f"{max(lengths)}): raise train.max_target_tokens or shorten the caption budget; nothing is truncated"
        )
    return {"max_target_tokens": max_tokens, "longest": max(lengths), "n": len(records), "over_cap": 0}


def make_batches(n_items: int, batch_size: int, seed: int, epoch: int, shuffle: bool = True) -> list[list[int]]:
    """Index batches for one epoch; depends only on (seed, epoch), so a resumed run sees the same order."""
    order = list(range(n_items))
    if shuffle:
        random.Random(seed * 1_000_003 + epoch).shuffle(order)
    return [order[i : i + batch_size] for i in range(0, n_items, batch_size)]


def load_pixels(image_processor: Any, path: Path) -> Any:
    from PIL import Image

    with Image.open(path) as im:
        return image_processor(im.convert("RGB"), return_tensors="pt")["pixel_values"][0]


class CaptionDataset:
    """Map-style dataset: one item per record, image loaded and preprocessed on access (never cached in RAM)."""

    def __init__(self, records: list[dict], images_dir: Path, image_processor: Any):
        self.records, self.images_dir, self.processor = records, Path(images_dir), image_processor

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, i: int) -> dict:
        r = self.records[i]
        return {
            "pixel_values": load_pixels(self.processor, self.images_dir / r["image_file"]),
            "caption": r["caption"],
            "image_id": r["image_id"],
        }


class CaptionCollator:
    """Batch of items -> pixel_values (B,3,H,W), labels (B,L), n_items, n_tokens.

    Padding is dynamic: L is the longest label sequence of the batch. labels = caption ids + eos; positions after
    the first eos are IGNORE_INDEX. Padding is built from the sequence lengths, not from `labels == pad_id`, because
    GPT-2 pad = eos and the first eos is a real label (the model must learn to stop). A caption longer than
    max_tokens raises."""

    def __init__(self, tokenizer: Any, max_tokens: int):
        self.tokenizer, self.max_tokens = tokenizer, int(max_tokens)

    def __call__(self, items: list[dict]) -> dict:
        import torch

        seqs = [encode_caption(self.tokenizer, x["caption"]) for x in items]
        longest = max(len(s) for s in seqs)
        if longest > self.max_tokens:
            raise ValueError(f"a caption needs {longest} label tokens, over max_target_tokens={self.max_tokens}")
        labels = torch.full((len(seqs), longest), IGNORE_INDEX, dtype=torch.long)
        for i, s in enumerate(seqs):
            labels[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        return {
            "pixel_values": torch.stack([x["pixel_values"] for x in items]),
            "labels": labels,
            "n_items": len(items),
            "n_tokens": int((labels != IGNORE_INDEX).sum()),
        }


def _seed_worker(worker_id: int) -> None:
    import torch

    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass


def build_loader(
    dataset: CaptionDataset,
    collate: Callable[[list[dict]], dict],
    batches: list[list[int]],
    *,
    seed: int,
    epoch: int,
    num_workers: int = 0,
    pin_memory: bool = False,
) -> Any:
    """DataLoader over explicit index batches. It gets its OWN generator seeded from (seed, epoch): the loader draws
    a base seed every time an iterator is created, and from the global torch RNG that draw would shift the dropout
    stream and make a resumed run differ from an uninterrupted one."""
    import torch

    gen = torch.Generator()
    gen.manual_seed(seed * 1_000_003 + epoch)
    return torch.utils.data.DataLoader(
        dataset,
        batch_sampler=batches,
        collate_fn=collate,
        num_workers=num_workers,
        pin_memory=pin_memory,
        generator=gen,
        worker_init_fn=_seed_worker if num_workers else None,
    )
