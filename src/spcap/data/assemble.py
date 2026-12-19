"""Shared data assembly: image -> detections + depth -> Scene (relations.py) -> per-image meta files.

The repo-specific generator (captions.py or qa.py) is passed in as `emit(scene, image_id, seed) -> list[dict]`,
so this module is identical in both repos. Outputs under out_dir:
  meta/<id>.json        full scene (used objects with depth, dropped objects, relations, stacks, n_detected/n_used)
  meta/<id>_meta.csv    original-style class_names;object_uids;spatial_relationships rows
  meta_index.csv        one row per image: counts and status
  <emit_name>.jsonl     generated samples
  prepare_data.manifest.json   config, config hash, seed, counts, sha256 of every output file

Resumable: with raw_dir, the expensive part (detector + depth) is cached per image as raw/<id>.json (pre-rule
objects, image size, depth stats, sha256 of the detector/depth config). Rules and captions are always re-derived
from the raw record, so a rule change never needs the GPU. Format: docs/DATA_CARD.md, "Raw detection cache".
"""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Protocol

from .. import lineage
from .detect import Detection, Detector
from .relations import RelationParams, Scene, SceneObject, build_scene, scene_to_dict
from .text import display_name

log = logging.getLogger(__name__)
IGNORED_LABELS = {"N/A", "__background__"}
Emit = Callable[[Scene, str, int], list[dict]]
RAW_VERSION = 1
RAW_REQUIRED = ("width", "height", "depth_stats", "objects", "image_bytes")
OBJECT_KEYS = ("uid", "label", "box", "area", "depth", "score")
INDEX_HEADER = [
    "image_id",
    "n_detected",
    "n_eligible",
    "n_used",
    "n_relations",
    "n_stacks",
    "solo",
    "complete",
    "n_samples",
]


class DepthEstimator(Protocol):
    """Anything with predict(PIL image) -> (H, W) array of depth in metres (see the depth backend module)."""

    def predict(self, image: Any) -> Any: ...


def mean_depth_in_mask(depth: Any, mask: Any = None, box: tuple[float, float, float, float] | None = None) -> float:
    """Mean of the finite depth values under a boolean mask (nearest-neighbour resize of the MASK if its size
    differs from the depth map). Falls back to the box region when the mask is missing or empty; nan if nothing
    usable is left."""
    import numpy as np

    depth = np.asarray(depth, dtype=np.float32)
    h, w = depth.shape
    sel = None
    if mask is not None:
        m = np.asarray(mask).astype(bool)
        if m.shape != (h, w):
            ys = (np.arange(h) * m.shape[0] // h).clip(0, m.shape[0] - 1)
            xs = (np.arange(w) * m.shape[1] // w).clip(0, m.shape[1] - 1)
            m = m[np.ix_(ys, xs)]
        if m.any():
            sel = m
    if sel is None and box is not None:
        x0, y0, x1, y1 = (int(round(v)) for v in box)
        sel = np.zeros((h, w), dtype=bool)
        sel[max(0, y0) : max(0, y1), max(0, x0) : max(0, x1)] = True
    if sel is None:
        return float("nan")
    vals = depth[sel]
    vals = vals[np.isfinite(vals)]
    return float(vals.mean()) if vals.size else float("nan")


def derive_seed(seed: int, image_id: str) -> int:
    """Per-image seed independent of processing order."""
    return int.from_bytes(hashlib.sha256(f"{seed}:{image_id}".encode()).digest()[:8], "big")


def config_sha256(cfg: Any) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()


def detections_to_objects(dets: list[Detection], depth_map: Any) -> list[SceneObject]:
    """uid = position in the detector output. area = mask pixels (box area if no mask). A depth that is not
    finite becomes None, which makes the depth based rules skip that object."""
    objs = []
    for uid, d in enumerate(dets):
        if d.label in IGNORED_LABELS:
            continue
        area = (
            float(d.mask.sum())
            if d.mask is not None
            else (d.box_xyxy[2] - d.box_xyxy[0]) * (d.box_xyxy[3] - d.box_xyxy[1])
        )
        depth = mean_depth_in_mask(depth_map, d.mask, d.box_xyxy) if depth_map is not None else None
        if depth is not None and not math.isfinite(depth):
            depth = None
        objs.append(SceneObject(uid, d.label, tuple(d.box_xyxy), area, depth, d.score))
    return objs


def _depth_stats(dmap: Any) -> dict[str, Any]:
    import numpy as np

    if dmap is None:
        return {}
    stats: dict[str, Any] = {
        "min": float(np.min(dmap)),
        "median": float(np.median(dmap)),
        "max": float(np.max(dmap)),
        "mean": float(np.mean(dmap)),
    }
    stats = {k: (v if math.isfinite(v) else None) for k, v in stats.items()}  # JSON has no NaN: null = not finite
    stats["finite"] = bool(np.isfinite(dmap).all())
    return stats


def detect_raw(
    image: Any, detector: Detector, depth: DepthEstimator | None, timings: dict[str, float] | None = None
) -> dict[str, Any]:
    """The expensive, rule-independent part: detector + depth -> raw record (pre-rule objects, size, depth stats).
    timings, if given, accumulates wall seconds under 'detect' and 'depth' (never written to the outputs)."""
    image = image.convert("RGB")
    t0 = time.perf_counter()
    dets = detector.detect(image)
    t1 = time.perf_counter()
    dmap = depth.predict(image) if depth is not None else None
    t2 = time.perf_counter()
    if timings is not None:
        timings["detect"] = timings.get("detect", 0.0) + (t1 - t0)
        timings["depth"] = timings.get("depth", 0.0) + (t2 - t1)
    objects = [
        {"uid": o.uid, "label": o.label, "box": list(o.box), "area": o.area, "depth": o.depth, "score": o.score}
        for o in detections_to_objects(dets, dmap)
    ]
    return {"width": image.width, "height": image.height, "depth_stats": _depth_stats(dmap), "objects": objects}


def scene_from_raw(raw: dict[str, Any], params: RelationParams) -> Scene:
    objs = [
        SceneObject(o["uid"], o["label"], tuple(o["box"]), o["area"], o["depth"], o["score"]) for o in raw["objects"]
    ]
    return build_scene(objs, raw["width"], raw["height"], params)


def analyse_image(
    image: Any,
    detector: Detector,
    depth: DepthEstimator | None,
    params: RelationParams,
    timings: dict[str, float] | None = None,
) -> tuple[Scene, dict[str, float]]:
    raw = detect_raw(image, detector, depth, timings)
    return scene_from_raw(raw, params), raw["depth_stats"]


class RawCache:
    """raw_dir/<image_id>.json, each holding the sha256 of the detector/depth config (raw_config). A record made
    under a different config is never reused silently: it raises with the way out."""

    def __init__(self, raw_dir: Path, raw_config: dict[str, Any]):
        self.dir = Path(raw_dir)
        self.config_sha256 = config_sha256(raw_config)

    def path(self, image_id: str) -> Path:
        return self.dir / f"{image_id}.json"

    def read(self, image_id: str) -> dict[str, Any] | None:
        p = self.path(image_id)
        if not p.is_file():
            return None
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
            version, sha = raw["raw_version"], raw["config_sha256"]
            for key in RAW_REQUIRED:
                raw[key]
            for o in raw["objects"]:
                for key in OBJECT_KEYS:
                    o[key]
        except (ValueError, KeyError, TypeError) as e:
            raise ValueError(f"corrupt raw file {p}: delete it to recompute ({e!r})") from e
        if version != RAW_VERSION or sha != self.config_sha256:
            raise ValueError(
                f"raw cache {p} was made with a different detector/depth config (or raw format). Use another "
                f"--raw-dir, or delete {self.dir} to re-run the detector and depth model."
            )
        return raw

    def check_image(self, raw: dict[str, Any], path: Path) -> None:
        """A raw record belongs to one image file: same byte size and same header width/height."""
        from PIL import Image

        with Image.open(path) as im:  # lazy: reads the header only
            size = im.size
        if path.stat().st_size != raw["image_bytes"] or size != (raw["width"], raw["height"]):
            raise ValueError(
                f"image {path} changed since its raw record was made (bytes {raw['image_bytes']}, "
                f"{raw['width']}x{raw['height']} then; now {path.stat().st_size}, {size[0]}x{size[1]}). "
                f"Use another --raw-dir, or delete {self.path(path.stem)} to recompute it."
            )

    def write(self, image_id: str, raw: dict[str, Any]) -> None:
        """Atomic: a complete .tmp file is renamed over the final name, so no partial raw file is ever visible."""
        self.dir.mkdir(parents=True, exist_ok=True)
        final = self.path(image_id)
        tmp = final.with_name(final.name + ".tmp")
        record = {"raw_version": RAW_VERSION, "image_id": image_id, "config_sha256": self.config_sha256, **raw}
        try:
            with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(json.dumps(record, allow_nan=False))
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, final)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise


def meta_rows(scene: Scene) -> list[list[str]]:
    """Original-style rows: class_names;object_uids;relationship (right/left/... , h_stack/v_stack/z_stack, solo)."""
    by_uid = {o.uid: display_name(o.label) for o in scene.used}
    rows: list[list[str]] = []
    if scene.solo and scene.used:
        rows.append([by_uid[scene.used[0].uid], str(scene.used[0].uid), "solo"])
    for r in scene.relations:
        if by_uid[r.subj] != by_uid[r.obj]:
            rows.append([f"{by_uid[r.subj]};{by_uid[r.obj]}", f"{r.subj};{r.obj}", r.rel])
    for s in scene.stacks:
        rows.append([";".join([display_name(s.label)] * len(s.uids)), ";".join(map(str, s.uids)), f"{s.kind}_stack"])
    return rows


def write_scene(meta_dir: Path, image_id: str, scene: Scene, depth_stats: dict[str, float]) -> None:
    meta_dir.mkdir(parents=True, exist_ok=True)
    data = scene_to_dict(scene)
    data["image_id"] = image_id
    data["depth_map"] = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in depth_stats.items()}
    (meta_dir / f"{image_id}.json").write_text(json.dumps(data, indent=1), encoding="utf-8", newline="\n")
    with open(meta_dir / f"{image_id}_meta.csv", "w", newline="\n", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["class_names", "object_uids", "spatial_relationships"])
        w.writerows(meta_rows(scene))


def _outputs_digest(out_dir: Path, exclude_dir: Path | None = None) -> dict[str, str]:
    """sha256 of every output file; the raw cache (exclude_dir) is not an output, even when it sits inside out_dir."""
    skip = {"prepare_data.manifest.json"}
    ex = exclude_dir.resolve() if exclude_dir else None
    return {
        p.relative_to(out_dir).as_posix(): lineage.file_sha256(p)
        for p in sorted(out_dir.rglob("*"))
        if p.is_file() and p.name not in skip and not (ex and p.resolve().is_relative_to(ex))
    }


RECORD_KEYS = ("image_id", "coco_id", "image_file", "split", "language", "rule_version", "caption_format")


def validate_record(rec: dict) -> None:
    """Record contract: every identity/provenance key is present; image_id and image_file are non-empty strings,
    language is 'en'. Raises ValueError listing what is wrong."""
    problems = [f"missing {k}" for k in RECORD_KEYS if k not in rec]
    for k in ("image_id", "image_file"):
        if k in rec and not (isinstance(rec[k], str) and rec[k]):
            problems.append(f"{k} must be a non-empty string")
    if rec.get("language", "en") != "en":
        problems.append("language must be 'en'")
    if problems:
        raise ValueError("; ".join(problems))


def _with_record_fields(
    sample: dict,
    image_id: str,
    path: Path,
    image_file: str,
    coco_ids: dict[str, int] | None,
    extra: dict[str, Any] | None,
) -> dict:
    """Identity and provenance fields first; the emitter's own keys follow and never override them."""
    tail = path.stem.rsplit("_", 1)[-1]
    coco_id = coco_ids.get(image_id) if coco_ids is not None else (int(tail) if tail.isdigit() else None)
    head = {"image_id": image_id, "coco_id": coco_id, "image_file": image_file, **(extra or {})}
    return {**head, **{k: v for k, v in sample.items() if k not in head}}


class _Streams:
    """captions.jsonl and meta_index.csv, written per image and flushed to .part files; commit() renames them
    to their final names. An interrupted run leaves only .part files, never a truncated final output."""

    def __init__(self, out_dir: Path, emit_name: str):
        self.finals = [out_dir / "meta_index.csv", out_dir / f"{emit_name}.jsonl"]
        self.parts = [f.with_name(f.name + ".part") for f in self.finals]
        self.index_fh = open(self.parts[0], "w", newline="\n", encoding="utf-8")
        self.samples_fh = open(self.parts[1], "w", newline="\n", encoding="utf-8")
        self.index = csv.writer(self.index_fh, lineterminator="\n")
        self.index.writerow(INDEX_HEADER)

    def add(self, scene: Scene, image_id: str, samples: list[dict]) -> None:
        self.index.writerow(
            [
                image_id,
                scene.n_detected,
                scene.n_eligible,
                scene.n_used,
                len(scene.relations),
                len(scene.stacks),
                int(scene.solo),
                int(scene.complete),
                len(samples),
            ]
        )
        for s in samples:
            self.samples_fh.write(json.dumps(s, ensure_ascii=False) + "\n")
        self.index_fh.flush()
        self.samples_fh.flush()

    def close(self) -> None:
        self.index_fh.close()
        self.samples_fh.close()

    def commit(self) -> None:
        self.close()
        for part, final in zip(self.parts, self.finals):
            os.replace(part, final)

    def __enter__(self) -> "_Streams":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


@dataclass
class _Run:
    """What one image needs besides itself; keeps the per-image function small."""

    params: RelationParams
    detector: Detector
    depth: DepthEstimator | None
    emit: Emit
    seed: int
    out_dir: Path
    image_files: dict[Path, str]
    coco_ids: dict[str, int] | None
    record_extra: dict[str, Any] | None
    cache: RawCache | None
    stats: dict[str, Any]
    timings: dict[str, float]


def _raw_for(run: _Run, path: Path) -> dict[str, Any]:
    """Cached raw record if there is one (detector and depth not called), else compute and cache it."""
    from PIL import Image

    image_id = path.stem
    raw = run.cache.read(image_id) if run.cache else None
    if raw is not None:
        run.cache.check_image(raw, path)
        run.stats["raw_reused"] += 1
        return raw
    with Image.open(path) as im:
        raw = detect_raw(im, run.detector, run.depth, run.timings)
    raw["image_bytes"] = path.stat().st_size
    run.stats["raw_computed"] += 1
    if run.cache:
        run.cache.write(image_id, raw)
    return raw


def _count(stats: dict[str, Any], scene: Scene, samples: list[dict], budget_empty: int) -> None:
    stats["budget_empty"] += budget_empty
    stats["images"] += 1
    stats["with_samples"] += bool(samples)
    stats["solo"] += scene.solo
    stats["incomplete"] += not scene.complete
    stats["samples"] += len(samples)
    stats["truncated"] += sum(bool(s.get("truncated")) for s in samples)


def _process_image(run: _Run, streams: _Streams, path: Path) -> None:
    image_id = path.stem
    raw = _raw_for(run, path)
    scene = scene_from_raw(raw, run.params)
    write_scene(run.out_dir / "meta", image_id, scene, raw["depth_stats"])
    out = run.emit(scene, image_id, derive_seed(run.seed, image_id))
    # an emitter may return {"budget_empty": True} instead of a sample when the word budget removed every sentence
    n_empty = sum(bool(s.get("budget_empty")) for s in out)
    out = [s for s in out if not s.get("budget_empty")]
    out = [_with_record_fields(s, image_id, path, run.image_files[path], run.coco_ids, run.record_extra) for s in out]
    streams.add(scene, image_id, out)
    _count(run.stats, scene, out, n_empty)
    log.info(
        "%s: detected=%d used=%d relations=%d samples=%d",
        image_id,
        scene.n_detected,
        scene.n_used,
        len(scene.relations),
        len(out),
    )


def _gpu_peak_mib() -> float | None:
    try:
        import torch

        if torch.cuda.is_available():
            return round(torch.cuda.max_memory_allocated() / 2**20, 1)
    except ImportError:
        pass
    return None


def assemble(
    images: list[Path],
    out_dir: Path,
    *,
    params: RelationParams,
    detector: Detector,
    depth: DepthEstimator | None,
    emit: Callable[[Scene, str, int], list[dict]],
    emit_name: str,
    seed: int,
    config: dict[str, Any],
    images_root: Path | None = None,
    coco_ids: dict[str, int] | None = None,
    record_extra: dict[str, Any] | None = None,
    inputs: list[Path] | None = None,
    raw_dir: Path | None = None,
    raw_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """images_root: image_file is relative to it (default: the file name). coco_ids: image_id (file stem) -> COCO
    id (default: trailing digits of the stem, else None). record_extra (split, language, rule_version, ...) is put
    on every sample. inputs (e.g. the subset json) are hashed in the manifest together with images.txt.
    raw_dir: per-image raw cache (detector + depth results), reused on rerun; raw_config (default: config) is
    what its hash covers, so it must hold the detector/depth settings and nothing about relations or captions."""
    out_dir.mkdir(parents=True, exist_ok=True)
    image_files = {p: (p.relative_to(images_root) if images_root else Path(p.name)).as_posix() for p in images}
    (out_dir / "images.txt").write_text(
        "".join(f"{f}\n" for f in sorted(image_files.values())), encoding="utf-8", newline="\n"
    )
    stats: dict[str, Any] = dict.fromkeys(
        ("images", "with_samples", "solo", "incomplete", "samples", "truncated", "budget_empty"), 0
    )
    stats.update(raw_reused=0, raw_computed=0)
    timings: dict[str, float] = {}
    cache = RawCache(raw_dir, raw_config if raw_config is not None else config) if raw_dir else None
    run = _Run(params, detector, depth, emit, seed, out_dir, image_files, coco_ids, record_extra, cache, stats, timings)
    t_start = time.perf_counter()
    with _Streams(out_dir, emit_name) as streams:
        for path in sorted(images):
            _process_image(run, streams, path)
        streams.commit()
    stats["timings_s"] = {
        "detect": round(timings.get("detect", 0.0), 2),
        "depth": round(timings.get("depth", 0.0), 2),
        "total": round(time.perf_counter() - t_start, 2),
    }
    peak = _gpu_peak_mib()
    if peak is not None:
        stats["gpu_peak_mem_mib"] = peak
    stats["outputs_sha256"] = hashlib.sha256(json.dumps(_outputs_digest(out_dir, raw_dir), sort_keys=True).encode()).hexdigest()
    lineage.write_manifest(
        out_dir,
        "prepare_data",
        config=config,
        seed=seed,
        metrics=stats,
        inputs=[*(inputs or []), out_dir / "images.txt"],
    )
    return stats
