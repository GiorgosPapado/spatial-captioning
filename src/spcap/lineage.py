"""Run manifest: what was run, with which config and seed, and what came out.
Written next to the outputs so any result can be traced back and reproduced."""

import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def library_versions() -> dict[str, str | None]:
    """Installed versions of the libraries that change model output; None when not installed. Looked up at call time."""
    from importlib import metadata

    out: dict[str, str | None] = {}
    for lib in ("torch", "torchvision", "transformers"):
        try:
            out[lib] = metadata.version(lib)
        except metadata.PackageNotFoundError:
            out[lib] = None
    return out


def _hash_inputs(inputs: list[Path], root: Path | None) -> dict[str, str]:
    """sha256 per input, keyed by the path relative to root (or the file name), never an absolute path.
    A missing input is an error: a manifest must not claim lineage it cannot hash."""
    out: dict[str, str] = {}
    for p in map(Path, inputs):
        if not p.is_file():
            raise FileNotFoundError(f"manifest input not found: {p}")
        key = p.relative_to(root).as_posix() if root else p.name
        if key in out:
            raise ValueError(f"two manifest inputs share the key {key!r}")
        out[key] = file_sha256(p)
    return out


def write_manifest(
    out_dir: Path,
    name: str,
    *,
    config: dict[str, Any],
    seed: int,
    metrics: dict[str, Any] | None = None,
    inputs: list[Path] | None = None,
    inputs_root: Path | None = None,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "name": name,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "seed": seed,
        "config": config,
        "config_sha256": hashlib.sha256(json.dumps(config, sort_keys=True, default=str).encode()).hexdigest(),
        "metrics": metrics or {},
        "inputs": _hash_inputs(inputs or [], inputs_root),
    }
    path = out_dir / f"{name}.manifest.json"
    path.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8", newline="\n")
    return path
