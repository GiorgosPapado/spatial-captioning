"""Near-duplicate images across splits: a 64-bit perceptual hash (pHash) and an exclusion list.

pHash: grayscale, resize to 32x32, 2-D DCT, keep the 8x8 low-frequency block, one bit per coefficient (above/below
the median of the block without the DC term). Two images are near-duplicates when the Hamming distance of their
hashes is <= max_distance (default 6 of 64 bits, untuned). It catches pHash-visible duplicates only: not crops, flips or heavy colour edits.
Pure numpy + PIL; PIL is imported inside the functions.

The exclusion list names the images to drop from the LOWER-priority split of every cross-split pair
(priority: train > test > val), so train stays whole, the test split loses an image only when it duplicates a train
image, and val absorbs val/test overlaps. Training reads it for val, evaluation for val and test (see
`apply_exclusions`)."""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np

log = logging.getLogger(__name__)

HASH_SIDE = 32
HASH_BLOCK = 8  # 8x8 = 64 bits
DEFAULT_MAX_DISTANCE = 6
SPLIT_PRIORITY = ("train", "test", "val")  # earlier = kept; the later member of a pair is excluded
DROP_WARN_FRACTION = 0.20  # warn when the list drops more than this share of a split
EXCLUSION_VERSION = "phash64-v1"
_POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def _dct_matrix(n: int) -> np.ndarray:
    k, i = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    m = np.cos(np.pi * (2 * i + 1) * k / (2 * n)) * np.sqrt(2.0 / n)
    m[0] *= 1 / np.sqrt(2)
    return m


def phash(image: Any) -> np.ndarray:
    """64-bit pHash of a PIL image as 8 uint8 bytes."""
    from PIL import Image

    gray = image.convert("L").resize((HASH_SIDE, HASH_SIDE), Image.BILINEAR)
    pix = np.asarray(gray, dtype=np.float64)
    dct = _dct_matrix(HASH_SIDE)
    low = (dct @ pix @ dct.T)[:HASH_BLOCK, :HASH_BLOCK]
    bits = (low > np.median(low.ravel()[1:])).ravel()  # median without the DC term
    return np.packbits(bits)


def phash_file(path: Path) -> np.ndarray:
    from PIL import Image

    with Image.open(path) as im:
        return phash(im)


def hamming(a: np.ndarray, b: np.ndarray) -> int:
    return int(_POPCOUNT[np.bitwise_xor(a, b)].sum())


def hash_split(images_dir: Path, entries: list[dict]) -> np.ndarray:
    """(n, 8) uint8 matrix of the hashes of entries' files (entry["file_name"] under images_dir). A missing or
    unreadable file raises: an unchecked image would silently stay in the split."""
    out = np.zeros((len(entries), HASH_BLOCK), dtype=np.uint8)
    for i, e in enumerate(entries):
        path = Path(images_dir) / e["file_name"]
        if not path.is_file():
            raise FileNotFoundError(f"{path} not found: dedup hashes every image of the split")
        out[i] = phash_file(path)
    return out


def _distances(hashes: np.ndarray, query: np.ndarray) -> np.ndarray:
    return _POPCOUNT[np.bitwise_xor(hashes, query)].sum(axis=1)


def find_cross_split_pairs(
    hashes: dict[str, np.ndarray], entries: dict[str, list[dict]], max_distance: int
) -> list[dict]:
    """Every (kept, excluded) pair across two different splits within max_distance, by SPLIT_PRIORITY. The excluded
    image is the one of the lower-priority split. Deterministic order."""
    order = [s for s in SPLIT_PRIORITY if s in hashes]
    pairs: list[dict] = []
    for a_i, keep in enumerate(order):
        for drop in order[a_i + 1 :]:
            for j, q in enumerate(hashes[drop]):
                d = _distances(hashes[keep], q)
                for i in np.flatnonzero(d <= max_distance):
                    pairs.append(
                        {
                            "split": drop,
                            "file_name": entries[drop][j]["file_name"],
                            "image_id": entries[drop][j].get("image_id"),
                            "duplicate_of": {
                                "split": keep,
                                "file_name": entries[keep][int(i)]["file_name"],
                                "image_id": entries[keep][int(i)].get("image_id"),
                            },
                            "distance": int(d[i]),
                        }
                    )
    pairs.sort(key=lambda p: (p["split"], p["file_name"], p["distance"], p["duplicate_of"]["file_name"]))
    return pairs


def check_max_distance(max_distance: int) -> int:
    if not isinstance(max_distance, int) or isinstance(max_distance, bool) or not 0 <= max_distance <= HASH_BLOCK * 8:
        raise ValueError(f"max_distance must be an integer in 0..{HASH_BLOCK * 8}, got {max_distance!r}")
    return max_distance


def build_exclusions(
    images_dirs: dict[str, Path],
    entries: dict[str, list[dict]],
    max_distance: int = DEFAULT_MAX_DISTANCE,
    input_sha256: dict[str, str] | None = None,
) -> dict[str, Any]:
    """The exclusion list document: one row per excluded image (its closest kept twin), plus the settings.
    input_sha256 {split: sha256 of the manifest/subset file the entries came from} binds the list to its inputs
    (see `verify_test_binding`)."""
    check_max_distance(max_distance)
    for s in entries:
        if s not in SPLIT_PRIORITY:
            raise ValueError(f"unknown split {s!r}; expected a subset of {SPLIT_PRIORITY}")
    hashes = {s: hash_split(images_dirs[s], entries[s]) for s in entries}
    best: dict[tuple[str, str], dict] = {}
    for p in find_cross_split_pairs(hashes, entries, max_distance):
        best.setdefault((p["split"], p["file_name"]), p)  # pairs are sorted by distance within an image
    rows = sorted(best.values(), key=lambda p: (p["split"], p["file_name"]))
    for s in sorted(entries):
        n_drop = sum(1 for r in rows if r["split"] == s)
        if entries[s] and n_drop / len(entries[s]) > DROP_WARN_FRACTION:
            log.warning(
                "dedup drops %d of %d %s images (%.0f%% > %.0f%%): check max_distance=%d",
                n_drop, len(entries[s]), s, 100 * n_drop / len(entries[s]), 100 * DROP_WARN_FRACTION, max_distance,
            )  # fmt: skip
    return {
        "meta": {
            "version": EXCLUSION_VERSION,
            "max_distance": max_distance,
            "hash_bits": HASH_BLOCK * 8,
            "priority": list(SPLIT_PRIORITY),
            "n_images": {s: len(entries[s]) for s in sorted(entries)},
            "n_excluded": {s: sum(1 for r in rows if r["split"] == s) for s in sorted(entries)},
            "input_sha256": dict(sorted((input_sha256 or {}).items())),
        },
        "exclude": rows,
    }


def write_exclusions(doc: dict[str, Any], out: Path) -> str:
    """Write the list as LF-only sorted JSON and return its text."""
    text = json.dumps(doc, indent=1, sort_keys=True) + "\n"
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8", newline="\n")
    return text


def load_exclusions(path: Path) -> dict[str, set[str]]:
    """{split: {file_name}} from an exclusion list file. A wrong version or a malformed row raises."""
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    version = (doc.get("meta") or {}).get("version")
    if version != EXCLUSION_VERSION:
        raise ValueError(f"{path}: exclusion list version {version!r}, expected {EXCLUSION_VERSION!r}")
    out: dict[str, set[str]] = {}
    for n, row in enumerate(doc.get("exclude") or []):
        if row.get("split") not in SPLIT_PRIORITY or not isinstance(row.get("file_name"), str):
            raise ValueError(f"{path}: row {n} needs a known split and a file_name, got {row!r}")
        out.setdefault(row["split"], set()).add(row["file_name"])
    return out


def exclusion_stats(path: Path) -> dict[str, Any]:
    """{max_distance, n_images, n_excluded} (per split) from the list's meta, for the evaluation report."""
    meta = json.loads(Path(path).read_text(encoding="utf-8")).get("meta") or {}
    return {k: meta.get(k) for k in ("max_distance", "n_images", "n_excluded")}


def verify_test_binding(path: Path, test_manifest: Path) -> None:
    """The list must have been built from the CURRENT test manifest: its stored sha256 equals the file's, its
    n_images.test equals the manifest's image count, and every test row names a file in the manifest. A test
    manifest re-selected after `dedup` therefore fails here, until `dedup` is run again."""
    path, test_manifest = Path(path), Path(test_manifest)
    doc = json.loads(path.read_text(encoding="utf-8"))
    meta = doc.get("meta") or {}
    stored = (meta.get("input_sha256") or {}).get("test")
    hint = "run `dedup` again after the last select-test"
    if stored is None:
        raise ValueError(f"{path}: the list records no test-manifest sha256 (meta.input_sha256.test): {hint}")
    current = hashlib.sha256(test_manifest.read_bytes()).hexdigest()
    if stored != current:
        raise ValueError(
            f"{path} was built from another test manifest (sha256 {stored[:12]} vs {current[:12]}): {hint}"
        )
    images = json.loads(test_manifest.read_text(encoding="utf-8"))["images"]
    if (meta.get("n_images") or {}).get("test") != len(images):
        raise ValueError(
            f"{path}: n_images.test is {(meta.get('n_images') or {}).get('test')}, manifest has {len(images)}: {hint}"
        )
    names = {e["file_name"] for e in images}
    stray = sorted(
        r["file_name"] for r in doc.get("exclude") or [] if r.get("split") == "test" and r["file_name"] not in names
    )
    if stray:
        raise ValueError(
            f"{path}: {len(stray)} test rows name files not in the test manifest, e.g. {stray[:3]}: {hint}"
        )


def apply_exclusions(records: list[dict], excluded: dict[str, set[str]] | None, split: str) -> list[dict]:
    """records (prepare-data rows, key image_file) without the images the list excludes from `split`. The list
    being None (not supplied) returns the records unchanged. Refuses to leave nothing."""
    if not excluded:
        return records
    drop = excluded.get(split, set())
    kept = [r for r in records if r["image_file"] not in drop]
    if len(kept) != len(records):
        log.warning(
            "near-duplicate exclusion: dropped %d of %d %s images", len(records) - len(kept), len(records), split
        )
    if not kept:
        raise ValueError(f"the exclusion list removes every {split} image")
    return kept


def load_exclusions_if_present(path: Path | None) -> dict[str, set[str]] | None:
    """The list at path, or None with a warning when it does not exist (train/val use). Evaluation on the test
    split must not use this: it requires the file."""
    if path is None or not Path(path).is_file():
        log.warning("no near-duplicate exclusion list at %s: run `dedup` before scoring (val/test not filtered)", path)
        return None
    return load_exclusions(path)
