"""Fetch the COCO 2014 images listed in the split manifests (subset_train.json, subset_val.json, test manifest).

Each split goes into its own folder under <root>/images/ (train2014, val2014, test2014), so a flat folder can
never leak test images into training. Per image: https only, a timeout on every request, bounded retries with
exponential backoff, the body length must equal Content-Length before the .part file is promoted, PIL verify()
must accept it, and its sha256 goes into <folder>/images_sha256.json (hashes of files already present are
recorded too, after the same verification).

    python scripts/fetch_images.py --root "$SPATIAL_DATA_ROOT" [--test-manifest PATH] [--splits train val test]

"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

# images.cocodataset.org serves a TLS certificate for another host (verification fails), so use the same S3 bucket
# by its path-style https URL, which has a valid certificate.
BASE_URL = "https://s3.amazonaws.com/images.cocodataset.org"
CHUNK = 1 << 16


class FetchError(Exception):
    """A download that must not be kept (truncated, not https, not a valid image) after all retries."""


def coco_source_folder(file_name: str) -> str:
    """COCO serves 'COCO_val2014_<id>.jpg' from /val2014/ (the test split is carved from val2014)."""
    for folder in ("train2014", "val2014"):
        if f"_{folder}_" in file_name:
            return folder
    raise ValueError(f"cannot tell the COCO folder of {file_name!r}")


def verify_image(path: Path) -> None:
    from PIL import Image

    try:
        with Image.open(path) as im:
            im.verify()
    except Exception as exc:  # PIL raises many types for corrupt data
        raise FetchError(f"{path.name}: not a valid image ({exc})") from exc


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_once(url: str, part: Path, opener: Callable[..., Any], timeout: float) -> None:
    if not url.startswith("https://"):
        raise FetchError(f"refusing non-https url {url}")
    with opener(url, timeout=timeout) as resp:
        final = getattr(resp, "geturl", lambda: url)()
        if not str(final).startswith("https://"):
            raise FetchError(f"redirected to non-https url {final}")
        expected = resp.headers.get("Content-Length")
        if expected is None:
            raise FetchError(f"{url}: no Content-Length header, cannot check completeness")
        size = 0
        with open(part, "wb") as fh:
            while chunk := resp.read(CHUNK):
                fh.write(chunk)
                size += len(chunk)
    if size != int(expected):
        raise FetchError(f"{url}: got {size} bytes, Content-Length says {expected}")
    verify_image(part)


def fetch_one(
    url: str,
    target: Path,
    *,
    opener: Callable[..., Any] = urllib.request.urlopen,
    retries: int = 4,
    backoff: float = 1.0,
    timeout: float = 60.0,
    sleep: Callable[[float], None] = time.sleep,
) -> str:
    """Download url to target (atomic: .part is promoted only after the length and image checks). Returns sha256.
    `retries` is the maximum number of attempts; a failing file raises FetchError and leaves no target."""
    part = target.with_name(target.name + ".part")
    last: Exception | None = None
    for attempt in range(retries):
        try:
            _download_once(url, part, opener, timeout)
            part.replace(target)
            return sha256_file(target)
        except (FetchError, OSError) as exc:  # URLError/HTTPError/timeouts are OSError subclasses
            last = exc
            part.unlink(missing_ok=True)
            if attempt + 1 < retries:
                sleep(backoff * 2**attempt)
    raise FetchError(f"{url}: failed after {retries} attempts: {last}")


def fetch_split(
    manifest: Path, folder: Path, *, base_url: str = BASE_URL, workers: int = 16, **kw: Any
) -> dict[str, Any]:
    """Fetch every image of one manifest into folder and write folder/images_sha256.json."""
    images = json.loads(manifest.read_text(encoding="utf-8"))["images"]
    folder.mkdir(parents=True, exist_ok=True)
    hashes: dict[str, str] = {}
    failed: dict[str, str] = {}

    def one(name: str) -> str:
        target = folder / name
        if target.exists():
            verify_image(target)
            return sha256_file(target)
        return fetch_one(f"{base_url}/{coco_source_folder(name)}/{name}", target, **kw)

    names = sorted(i["file_name"] for i in images)
    with ThreadPoolExecutor(max_workers=workers) as pool:  # I/O bound; each file has its own .part path
        for name, fut in [(n, pool.submit(one, n)) for n in names]:
            try:
                hashes[name] = fut.result()
            except FetchError as exc:
                failed[name] = str(exc)
    (folder / "images_sha256.json").write_text(
        json.dumps(dict(sorted(hashes.items())), indent=1) + "\n", encoding="utf-8"
    )
    return {"requested": len(images), "ok": len(hashes), "failed": failed}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", required=True, help="data root (the SPATIAL_DATA_ROOT folder)")
    ap.add_argument("--test-manifest", default=None, help="test manifest (default <root>/splits/test_val2014.json)")
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"], choices=["train", "val", "test"])
    args = ap.parse_args(argv)
    root = Path(args.root).expanduser()
    plan = {
        "train": (root / "work" / "subset_train.json", root / "images" / "train2014"),
        "val": (root / "work" / "subset_val.json", root / "images" / "val2014"),
        "test": (
            Path(args.test_manifest) if args.test_manifest else root / "splits" / "test_val2014.json",
            root / "images" / "test2014",
        ),
    }
    rc = 0
    for split in args.splits:
        manifest, folder = plan[split]
        res = fetch_split(manifest, folder)
        print(f"{split}: {res['ok']}/{res['requested']} ok -> {folder}")
        for name, why in res["failed"].items():
            print(f"  FAILED {name}: {why}", file=sys.stderr)
        rc |= bool(res["failed"])
    return int(rc)


if __name__ == "__main__":
    raise SystemExit(main())
