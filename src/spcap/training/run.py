"""`train` command: resolve the recipe from the config, build model and data, run the loop, write the run manifest.

Test-split policy: the data layer (data.py) refuses every record whose split is not train/val. This module only
hashes the test manifest file (provenance) and checks the train/val records against its ids and file names; a
missing test manifest stops the run unless --allow-no-test-manifest, because without it nothing guards against a
test image sitting in train or val. Nothing from the test manifest reaches the loaders or the loop.
Torch and transformers are imported inside the functions that need them.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .. import lineage
from ..data.captions import CAPTION_FORMAT
from ..data.dedup import load_exclusions_if_present, verify_test_binding
from ..data.relations import RULE_VERSION

log = logging.getLogger(__name__)
REPO_ROOT = Path(__file__).resolve().parents[3]
# train.* keys that control how a run is executed, not what it computes: a resume may change them
RUN_CONTROL_KEYS = frozenset(
    {
        "resume",
        "max_steps",
        "save_every",
        "save_resume",
        "num_workers",
        "gpu_memory_fraction",
        "device",
        "patience",
        "smoke_images",  # unused by the loop; kept in the config for the smoke script
        "smoke_epochs",
    }
)
# config sections of the label pipeline that go into the provenance hash next to the train config
LABEL_PIPELINE_SECTIONS = ("relations", "detector", "depth", "captions")
REQUIRED_TRAIN_KEYS = ("epochs", "lr", "batch_size", "max_target_tokens")
_COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")


@dataclass
class TrainPaths:
    data: Path  # prepare-data output dir of the train split (captions.jsonl, prepare_data.manifest.json)
    images: Path  # the --images dir that prepare-data was run with (image_file is relative to it)
    val_data: Path
    val_images: Path
    out: Path  # run dir: metrics.json, train.manifest.json, checkpoint_best/, checkpoint_last/, resume.pt


@dataclass
class Components:
    """What a run needs from the model hub. Built by load_pretrained; tests inject a tiny random one."""

    model: Any
    tokenizer: Any
    image_processor: Any


def resolve_train_config(cfg: dict[str, Any], overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """cfg['train'] overlaid with the non-None overrides (CLI flags). Checks the required keys and the schedule."""
    out = {**(cfg.get("train") or {}), **{k: v for k, v in (overrides or {}).items() if v is not None}}
    missing = [k for k in REQUIRED_TRAIN_KEYS if out.get(k) is None]
    if missing:
        raise ValueError(f"train config misses {missing}: set them under train: in the config")
    if out.get("lr_schedule", "warmup_cosine") != "warmup_cosine":
        raise ValueError(f"unknown train.lr_schedule {out['lr_schedule']!r}: only 'warmup_cosine' (per optimizer step)")
    return out


def hashed_train_config(tcfg: dict[str, Any]) -> dict[str, Any]:
    """tcfg without the run-control keys, which may change between a run and its resume."""
    return {k: v for k, v in tcfg.items() if k not in RUN_CONTROL_KEYS}


def _sha256_json(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def config_sha256(tcfg: dict[str, Any], seed: int, pins: dict[str, Any]) -> str:
    """Resume hash: what the run computes (train config minus run-control keys, seed, pinned model ids, loss and
    label definition). A resume.pt with another hash is refused."""
    from .data import LABEL_VERSION, LOSS_VERSION

    return _sha256_json(
        {
            "train": hashed_train_config(tcfg),
            "seed": seed,
            "model": {part: {"id": p["id"], "revision": p["revision"]} for part, p in pins.items()},
            "loss_version": LOSS_VERSION,
            "label_version": LABEL_VERSION,
        }
    )


def full_config(cfg: dict[str, Any], tcfg: dict[str, Any], seed: int, pins: dict[str, Any]) -> dict[str, Any]:
    """Provenance config: the resume-relevant part plus the label-pipeline sections (relations, captions, ...)."""
    return {
        "train": hashed_train_config(tcfg),
        "seed": seed,
        "model": {**(cfg.get("model") or {}), "pins": pins},
        "rule_version": RULE_VERSION,
        "caption_format": CAPTION_FORMAT,
        **{k: cfg.get(k) for k in LABEL_PIPELINE_SECTIONS},
    }


def full_config_sha256(cfg: dict[str, Any], tcfg: dict[str, Any], seed: int, pins: dict[str, Any]) -> str:
    return _sha256_json(full_config(cfg, tcfg, seed, pins))


def _git(args: list[str]) -> str | None:
    try:
        out = subprocess.run(["git", *args], capture_output=True, text=True, timeout=10, check=True, cwd=REPO_ROOT)
        return out.stdout
    except (OSError, subprocess.SubprocessError):
        return None


def git_commit() -> str | None:
    out = _git(["rev-parse", "HEAD"])
    return (out.strip() or None) if out is not None else None


def git_dirty() -> bool | None:
    """True when the working tree has uncommitted changes (the commit then does not describe the code)."""
    out = _git(["status", "--porcelain"])
    return None if out is None else bool(out.strip())


def check_pins(model_cfg: dict[str, Any], allow_unpinned: bool = False) -> dict[str, Any]:
    """{'encoder': {id, revision, pinned}, 'decoder': ...}. A model id must be set; a revision must be a 40-character
    commit hash (a branch name moves). Otherwise raises, unless allow_unpinned (the run then uses the hub default
    and the manifest says unpinned)."""
    pins: dict[str, Any] = {}
    for part in ("encoder", "decoder"):
        ident, rev = model_cfg.get(part), model_cfg.get(f"{part}_revision")
        if not ident or "TODO" in str(ident):
            raise ValueError(f"model.{part} is not set in the config: give a Hugging Face model id")
        pinned = isinstance(rev, str) and bool(_COMMIT_RE.match(rev))
        if not pinned:
            msg = f"model.{part}_revision is {rev!r}, not a 40-character commit hash: the weights are not pinned"
            if not allow_unpinned:
                raise ValueError(msg + ". Pin it in the config, or pass --allow-unpinned for a throwaway run.")
            log.warning("%s (--allow-unpinned)", msg)
        pins[part] = {"id": ident, "revision": rev if pinned else None, "pinned": pinned}
    return pins


def configure_tokens(model: Any, tokenizer: Any) -> None:
    """GPT-2 has no pad token: pad = eos (set on the tokenizer when missing). decoder_start_token_id = bos, or eos
    when the tokenizer has no bos. The model shifts the labels right with these ids, so they must be set."""
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    eos, pad = tokenizer.eos_token_id, tokenizer.pad_token_id
    start = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else eos
    model.config.decoder_start_token_id = start
    for target in (model.config, model.config.decoder, model.generation_config):
        target.pad_token_id = pad
        target.eos_token_id = eos
    model.generation_config.decoder_start_token_id = start
    model.config.vocab_size = model.config.decoder.vocab_size


def resolve_snapshot_commit(repo_id: str, revision: str | None, cache_dir: str) -> str | None:
    """Commit hash of the snapshot folder that is in the cache for (repo_id, revision); None when it cannot be
    determined (nothing cached, huggingface_hub missing)."""
    try:
        from huggingface_hub import snapshot_download

        return Path(snapshot_download(repo_id, revision=revision, cache_dir=cache_dir, local_files_only=True)).name
    except Exception as e:  # noqa: BLE001  (any failure means 'cannot confirm'; the caller records None)
        log.warning("cannot resolve the cached snapshot of %s@%s: %s", repo_id, revision, type(e).__name__)
        return None


def _confirm_pins(pins: dict[str, Any], cache: str) -> None:
    """Record the snapshot commit actually in the cache for each model and set 'pinned' from it: a pin counts only
    when the cached snapshot IS the pinned commit. A different snapshot raises."""
    for p in pins.values():
        got = resolve_snapshot_commit(p["id"], p["revision"], cache)
        p["resolved_commit"] = got
        if p["revision"] and got and got != p["revision"]:
            raise RuntimeError(f"{p['id']}: pinned revision {p['revision']} but the cache holds snapshot {got}")
        p["pinned"] = bool(p["revision"]) and got == p["revision"]
        if p["revision"] and not p["pinned"]:
            log.warning("%s: pinned revision was requested but the cached snapshot could not be confirmed", p["id"])


def load_pretrained(data_root: Path, pins: dict[str, Any]) -> Components:
    """Tokenizer, image processor and VisionEncoderDecoderModel from the pinned revisions, cached under
    <data_root>/weights/hf. The cross-attention layers are new (random init, seeded by the caller).

    Every hub call gets revision= and cache_dir= explicitly. VisionEncoderDecoderModel.from_encoder_decoder_pretrained
    forwards its encoder_*/decoder_* kwargs to AutoConfig.from_pretrained only, which consumes them before the
    weights are fetched (transformers 5.x): the weights would then come from the default branch and cache. So the
    two models are loaded here and handed over as encoder_model / decoder_model."""
    from transformers import (
        AutoConfig,
        AutoImageProcessor,
        AutoModel,
        AutoModelForCausalLM,
        AutoTokenizer,
        VisionEncoderDecoderModel,
    )

    cache = str(Path(data_root) / "weights" / "hf")
    enc, dec = pins["encoder"], pins["decoder"]
    enc_src, dec_src = (
        {"revision": enc["revision"], "cache_dir": cache},
        {"revision": dec["revision"], "cache_dir": cache},
    )
    tokenizer = AutoTokenizer.from_pretrained(dec["id"], **dec_src)
    processor = AutoImageProcessor.from_pretrained(enc["id"], **enc_src)
    enc_cfg = AutoConfig.from_pretrained(enc["id"], **enc_src)
    enc_cfg.is_decoder, enc_cfg.add_cross_attention = False, False
    dec_cfg = AutoConfig.from_pretrained(dec["id"], **dec_src)
    dec_cfg.is_decoder, dec_cfg.add_cross_attention = True, True
    encoder = AutoModel.from_pretrained(enc["id"], config=enc_cfg, **enc_src)
    decoder = AutoModelForCausalLM.from_pretrained(dec["id"], config=dec_cfg, **dec_src)
    model = VisionEncoderDecoderModel.from_encoder_decoder_pretrained(
        None, None, encoder_model=encoder, decoder_model=decoder
    )
    _confirm_pins(pins, cache)
    return Components(model, tokenizer, processor)


def hash_test_manifest(path: Path | None) -> str | None:
    """sha256 of the test manifest file for the run manifest (bytes, not parsed)."""
    if path is None or not Path(path).is_file():
        return None
    return lineage.file_sha256(Path(path))


def require_test_manifest(test_manifest: Path | None, allow_missing: bool = False) -> bool:
    """True when the test manifest file exists. A missing one raises ValueError unless allow_missing (then False,
    logged): without it nothing guards against a test image sitting in train or val."""
    if test_manifest is not None and Path(test_manifest).is_file():
        return True
    msg = f"test manifest {test_manifest} not found: train/val cannot be checked against the test split"
    if not allow_missing:
        raise ValueError(msg + ". Create it with select-test, or pass --allow-no-test-manifest.")
    log.warning("%s (--allow-no-test-manifest)", msg)
    return False


def check_against_test_manifest(test_manifest: Path, train: list[dict], val: list[dict]) -> None:
    """No train/val record shares an id or a file name with the test manifest (AssertionError on overlap)."""
    from ..data.subset import assert_disjoint_from_test
    from .data import split_entries

    assert_disjoint_from_test(Path(test_manifest), split_entries(train), split_entries(val))


def write_run_manifest(out: Path, config: dict[str, Any], seed: int, metrics: dict[str, Any], resuming: bool) -> Path:
    """train.manifest.json. A resume does not overwrite the first leg's provenance: it appends an entry to
    'resumes' (time, git commit and dirty flag, libraries, device, run-control values)."""
    path = out / "train.manifest.json"
    if resuming and path.is_file():
        manifest = json.loads(path.read_text(encoding="utf-8"))
        manifest.setdefault("resumes", []).append(
            {
                "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                **{k: metrics.get(k) for k in ("git_commit", "git_dirty", "libraries", "device", "run_control")},
            }
        )
        path.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8", newline="\n")
        return path
    return lineage.write_manifest(out, "train", config=config, seed=seed, metrics=metrics)


def _save(comp: Components, path: Path) -> None:
    """Write the checkpoint to <path>.tmp, then swap it in: a crash mid-write leaves the previous checkpoint
    (or the complete .tmp), never a half-written folder under the final name."""
    tmp, old = (path.with_name(path.name + suffix) for suffix in (".tmp", ".old"))
    for stale in (tmp, old):
        shutil.rmtree(stale, ignore_errors=True)
    comp.model.save_pretrained(tmp)
    comp.tokenizer.save_pretrained(tmp)
    comp.image_processor.save_pretrained(tmp)
    if path.exists():
        os.replace(path, old)
    os.replace(tmp, path)
    shutil.rmtree(old, ignore_errors=True)


def _make_validator(vds: Any, collate: Any, tcfg: dict, seed: int, device: Any) -> Any:
    """validate(model) -> val loss (label-token mean) over the val split in a fixed order. Val only, never test."""
    from . import data, loop

    _, amp = loop.resolve_precision(str(tcfg.get("precision", "auto")), device)
    batches = data.make_batches(len(vds), int(tcfg.get("val_batch_size") or tcfg["batch_size"]), seed, 0, shuffle=False)
    workers, pin = int(tcfg.get("num_workers", 0)), device.type == "cuda"

    def validate(model: Any) -> dict[str, Any]:
        loader = data.build_loader(vds, collate, batches, seed=seed, epoch=0, num_workers=workers, pin_memory=pin)
        res = loop.evaluate_loss(model, loader, loop.caption_loss, device, amp)
        return {"val_loss": res["loss"], "val_tokens": res["tokens"], "val_items": res["items"]}

    return validate


def _load_records(
    cfg: dict[str, Any],
    tcfg: dict[str, Any],
    paths: TrainPaths,
    tokenizer: Any,
    excluded: dict[str, set[str]] | None = None,
) -> tuple[list, list, dict]:
    from . import data

    max_words = (cfg.get("model") or {}).get("max_caption_words")
    max_words = int(max_words) if max_words is not None else None
    train = data.read_split(paths.data, "train", max_words)
    val = data.read_split(paths.val_data, "val", max_words, excluded)  # near-duplicates of train/test dropped
    # the only splits a training run may hold: checked again here, after reading, so no later edit can slip one in
    if {r["split"] for r in train} != {"train"} or {r["split"] for r in val} != {"val"}:
        raise ValueError("training inputs must hold exactly the splits 'train' and 'val'")
    data.assert_splits_disjoint(train, val)
    data.check_images_exist(train, paths.images)
    data.check_images_exist(val, paths.val_images)
    cap = int(tcfg["max_target_tokens"])
    trunc = {"train": data.check_truncation(tokenizer, train, cap), "val": data.check_truncation(tokenizer, val, cap)}
    return train, val, trunc


def _provenance(
    cfg: dict, tcfg: dict, seed: int, pins: dict, paths: TrainPaths, test_manifest: Path | None, device: Any
) -> dict[str, Any]:
    from . import data

    test_manifest_present = test_manifest is not None and Path(test_manifest).is_file()
    fps = {"train": data.data_fingerprint(paths.data), "val": data.data_fingerprint(paths.val_data)}
    return {
        "git_commit": git_commit(),
        "git_dirty": git_dirty(),
        "config_sha256": config_sha256(tcfg, seed, pins),
        "full_config_sha256": full_config_sha256(cfg, tcfg, seed, pins),
        "data_sha256": _sha256_json(fps),
        "data_fingerprints": fps,
        "rule_version": RULE_VERSION,
        "caption_format": CAPTION_FORMAT,
        "label_version": data.LABEL_VERSION,
        "loss_version": data.LOSS_VERSION,
        "test_manifest_sha256": hash_test_manifest(test_manifest),
        "test_manifest_present": test_manifest_present,
        "model_pins": pins,
        "unpinned": not all(p["pinned"] for p in pins.values()),
        "libraries": lineage.library_versions(),
        "device": str(device),
        "run_control": {k: tcfg.get(k) for k in sorted(RUN_CONTROL_KEYS) if k in tcfg},
    }


def train(
    cfg: dict[str, Any],
    data_root: Path,
    paths: TrainPaths,
    *,
    overrides: dict[str, Any] | None = None,
    allow_unpinned: bool = False,
    allow_no_test_manifest: bool = False,
    test_manifest: Path | None = None,
    exclusions: Path | None = None,
    components: Components | None = None,
) -> dict[str, Any]:
    """Train on paths.data, validate on paths.val_data every epoch, return the metrics dict (also metrics.json).
    components: tests inject a tiny model; by default the pinned hub models are loaded."""
    from . import data, loop

    tcfg = resolve_train_config(cfg, overrides)
    seed = int(tcfg["seed"] if tcfg.get("seed") is not None else cfg.get("seed", 42))
    pins = check_pins(cfg.get("model") or {}, allow_unpinned)
    has_test_manifest = require_test_manifest(test_manifest, allow_no_test_manifest)  # before any download
    device = loop.resolve_device(tcfg.get("device", "auto"))
    loop.resolve_precision(str(tcfg.get("precision", "auto")), device)  # fail now, not after the model download
    loop.seed_everything(seed)  # before the model: the new cross-attention layers are initialised from this seed
    comp = components or load_pretrained(data_root, pins)
    configure_tokens(comp.model, comp.tokenizer)
    excluded = load_exclusions_if_present(exclusions)  # None (warned) when `dedup` has not been run yet
    if excluded is not None and has_test_manifest and test_manifest is not None and exclusions is not None:
        verify_test_binding(exclusions, test_manifest)  # the list must match the current test manifest
    train_recs, val_recs, trunc = _load_records(cfg, tcfg, paths, comp.tokenizer, excluded)
    if has_test_manifest and test_manifest is not None:
        check_against_test_manifest(test_manifest, train_recs, val_recs)
    prov = _provenance(cfg, tcfg, seed, pins, paths, test_manifest, device)
    prov["exclusions_sha256"] = hash_test_manifest(exclusions) if excluded is not None else None  # sha256 of the file
    paths.out.mkdir(parents=True, exist_ok=True)
    resuming = bool(tcfg.get("resume")) and (paths.out / "resume.pt").is_file()
    write_run_manifest(
        paths.out,
        full_config(cfg, tcfg, seed, pins),
        seed,
        {**prov, "truncation_check": trunc},
        resuming,
    )

    cap = int(tcfg["max_target_tokens"])
    collate = data.CaptionCollator(comp.tokenizer, cap)
    ds = data.CaptionDataset(train_recs, paths.images, comp.image_processor)
    vds = data.CaptionDataset(val_recs, paths.val_images, comp.image_processor)
    workers, pin = int(tcfg.get("num_workers", 0)), device.type == "cuda"
    spec = loop.FitSpec(
        tcfg=tcfg,
        seed=seed,
        n_items=len(ds),
        batch_size=int(tcfg["batch_size"]),
        make_loader=lambda batches, epoch: data.build_loader(
            ds, collate, batches, seed=seed, epoch=epoch, num_workers=workers, pin_memory=pin
        ),
        loss_fn=loop.caption_loss,
        out_dir=paths.out,
        device=device,
        config_sha256=prov["config_sha256"],
        data_sha256=prov["data_sha256"],
        exclusions_sha256=prov["exclusions_sha256"] or "none",
        extra_metrics={**prov, "truncation_check": trunc, "n_train": len(ds), "n_val": len(vds), "train_config": tcfg},
        validate=_make_validator(vds, collate, tcfg, seed, device),
        save_best=lambda: _save(comp, paths.out / "checkpoint_best"),
        save_last=lambda: _save(comp, paths.out / "checkpoint_last"),
    )
    return loop.fit(comp.model, spec)
