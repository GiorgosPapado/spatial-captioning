"""`evaluate` command: generate captions for a split, parse them to triples, score against the rule labels, and
score the B0/B1 baselines on the same images. Writes one JSON report, ready for docs/evaluation/.

Split policy: **val** is the default (rebalanced subset, also used for checkpoint choice, so it is a development
number). **test** needs allow_test=True (CLI --allow-test) and is logged loudly: it is the natural-distribution
number and should be scored once, after the checkpoint and the decode settings are final. A null, unknown or missing
split is refused. The baselines are fitted on the train records only (--train-data), never on the scored split.
The label is the rule caption: scores measure agreement with rules, not real-world spatial accuracy.
Torch is imported only by infer.Captioner; the scoring part (evaluate_records) is pure Python.
"""

from __future__ import annotations

import csv
import hashlib
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from .. import lineage
from ..constants import LABEL_NOTE
from ..data.assemble import INDEX_HEADER, validate_record
from ..data.captions import CAPTION_FORMAT
from ..data.dedup import (
    apply_exclusions,
    exclusion_stats,
    load_exclusions,
    load_exclusions_if_present,
    verify_test_binding,
)
from ..data.relations import RULE_VERSION
from ..data.subset import assert_disjoint_from_test
from ..infer import Generation, weights_file
from . import baselines, metrics
from .parse import ParsedCaption, parse_caption

log = logging.getLogger(__name__)
EVAL_SPLITS = ("val", "test")
KNOWN_SPLITS = ("train", "val", "test")
MANIFEST, CAPTIONS = "prepare_data.manifest.json", "captions.jsonl"


def check_split(split: Any, allow_test: bool) -> str:
    """The split to score. null/unknown/train are refused; test needs the explicit flag and is logged loudly."""
    if not isinstance(split, str) or split not in KNOWN_SPLITS:
        raise ValueError(f"split must be one of {KNOWN_SPLITS}, got {split!r}")
    if split not in EVAL_SPLITS:
        raise ValueError(f"cannot evaluate split {split!r}: use 'val' (default) or 'test'")
    if split == "test":
        if not allow_test:
            raise ValueError("split 'test' is scored once, after the checkpoint is final: pass --allow-test to confirm")
        log.warning("*" * 72)
        log.warning("SCORING THE TEST SPLIT: the held-out number. Do not tune anything on it; do not rerun to improve.")
        log.warning("*" * 72)
    return split


def read_eval_records(
    data_dir: Path, split: str, limit: int | None = None, excluded: dict[str, set[str]] | None = None
) -> list[dict]:
    """Records of a prepare-data output dir for `split` (val or test), sorted by image_id. The manifest's
    config.split and every record's split must equal `split`; rule version and caption format must be current.
    `excluded` (data.dedup.load_exclusions) drops near-duplicate images of the split after validation."""
    data_dir = Path(data_dir)
    manifest = json.loads((data_dir / MANIFEST).read_text(encoding="utf-8"))
    got = (manifest.get("config") or {}).get("split")
    if got != split:
        raise ValueError(f"{data_dir / MANIFEST}: config.split is {got!r}, expected {split!r}")
    rows = [json.loads(ln) for ln in (data_dir / CAPTIONS).read_text(encoding="utf-8").splitlines() if ln.strip()]
    for n, rec in enumerate(rows, 1):
        where = f"{data_dir / CAPTIONS}:{n}"
        if rec.get("split") != split:
            raise ValueError(f"{where}: record split is {rec.get('split')!r}, expected {split!r}")
        try:
            validate_record(rec)
        except ValueError as e:
            raise ValueError(f"{where}: {e}") from e
        if rec["rule_version"] != RULE_VERSION or rec["caption_format"] != CAPTION_FORMAT:
            raise ValueError(f"{where}: rule_version/caption_format differ from {RULE_VERSION}/{CAPTION_FORMAT}")
        if not isinstance(rec.get("complete"), bool) or type(rec.get("n_dropped")) is not int:
            raise ValueError(f"{where}: v3 records need a bool `complete` and an int `n_dropped`")
        if rec["complete"] != (rec["n_dropped"] == 0):
            raise ValueError(f"{where}: complete={rec['complete']} contradicts n_dropped={rec['n_dropped']}")
        if "n_detected" in rec and "n_used" in rec and rec["n_dropped"] != rec["n_detected"] - rec["n_used"]:
            raise ValueError(f"{where}: n_dropped != n_detected - n_used")
    ids = [r["image_id"] for r in rows]
    if not rows or len(set(ids)) != len(ids):
        raise ValueError(f"{data_dir / CAPTIONS}: empty, or duplicate image_id values")
    rows = apply_exclusions(rows, excluded, split)
    rows.sort(key=lambda r: r["image_id"])
    return rows[:limit] if limit else rows


def check_test_manifest(
    manifest: Path | None,
    records: list[dict],
    split: str,
    excluded: dict[str, set[str]] | None = None,
    data_dir: Path | None = None,
) -> dict[str, Any] | None:
    """val: no record is in the test manifest (returns None). test: the manifest must exist and the records must be
    its images minus the near-duplicates the exclusion list drops from test (same ids and file names; the error
    names missing and extra ids). The one allowed gap: a manifest image with no record, when `data_dir`'s
    meta_index.csv lists it with n_samples == 0 (prepare-data writes no record for it). Any other missing image,
    any extra record, or a missing meta_index.csv raises. Returns the evidence for the report: n_images and
    ids_sha256 cover the manifest ids minus exclusions (skipped ones included); n_scored, n_skipped_no_sample
    and skipped_ids describe the gap."""
    from ..training.data import split_entries

    if split == "val":
        assert_disjoint_from_test(manifest, split_entries(records))
        return None
    if manifest is None or not Path(manifest).is_file():
        raise ValueError(f"test manifest {manifest} not found: the test split cannot be verified without it")
    entries = json.loads(Path(manifest).read_text(encoding="utf-8"))["images"]
    dropped = (excluded or {}).get("test", set())
    entries = [e for e in entries if e["file_name"] not in dropped]
    want = {(int(e["image_id"]), e["file_name"]) for e in entries}
    got = {(int(e["image_id"]), e["file_name"]) for e in split_entries(records)}
    missing, extra = sorted(want - got), sorted(got - want)
    skippable = _no_sample_stems(data_dir) if missing else set()
    skipped = [m for m in missing if Path(m[1]).stem in skippable]
    unexplained = [m for m in missing if m not in skipped]
    if unexplained or extra or len(records) != len(entries) - len(skipped):
        raise ValueError(
            f"test records differ from the test manifest ({len(records)} records, {len(entries)} manifest images): "
            f"{len(unexplained)} missing, e.g. ids {[m[0] for m in unexplained[:5]]}; "
            f"{len(extra)} extra, e.g. ids {[x[0] for x in extra[:5]]}"
        )
    skipped_ids = sorted(m[0] for m in skipped)
    return {
        "n_images": len(want),
        "ids_sha256": _sha_json(sorted(i for i, _ in want)),
        "n_scored": len(records),
        "n_skipped_no_sample": len(skipped_ids),
        "skipped_ids": skipped_ids,
    }


def _no_sample_stems(data_dir: Path | None) -> set[str]:
    """image_id values of meta_index.csv rows with n_samples == 0 (empty set when there is no data_dir or no file)."""
    path = Path(data_dir) / "meta_index.csv" if data_dir is not None else None
    if path is None or not path.is_file():
        return set()
    with open(path, newline="", encoding="utf-8") as fh:
        rows = csv.DictReader(fh)
        if not set(INDEX_HEADER) <= set(rows.fieldnames or []):
            raise ValueError(f"{path}: header {rows.fieldnames} lacks {INDEX_HEADER}")
        return {r["image_id"] for r in rows if r["n_samples"].strip() == "0"}


def _reference(rec: dict) -> ParsedCaption:
    ref = parse_caption(rec["caption"])
    stated = [tuple(t) for t in rec["triples"]]
    if ref.unparsable or [tuple(t) for t in ref.triples] != stated:
        raise ValueError(f"{rec['image_id']}: the reference caption does not parse back to its triples (data bug)")
    return ref


def score_system(
    preds: list[ParsedCaption], texts: list[str], records: list[dict], per_image: list[metrics.Counts]
) -> dict[str, Any]:
    """Point estimates and parse/duplicate statistics of one system (the bootstrap CIs are added by the caller)."""
    return {
        "metrics": metrics.summarise(metrics.sum_counts(per_image)),
        "bleu": metrics.bleu(texts, [r["caption"] for r in records]),
        "n_unparsable_sentences": sum(len(p.unparsable) for p in preds),
        "n_images_with_unparsable": sum(1 for p in preds if p.unparsable),
        "n_sentences": sum(p.n_sentences for p in preds),
        "n_empty": sum(1 for t in texts if not t.strip()),
        "n_duplicate_triples": sum(
            metrics.duplicate_triples(p) for p in preds
        ),  # copies beyond the first: false positives
        "n_duplicate_images": sum(1 for p in preds if metrics.duplicate_triples(p)),
    }


def by_completeness(
    per_image: list[metrics.Counts], records: list[dict], seed: int, n_boot: int
) -> dict[str, dict[str, Any]]:
    """Scores over the fully described scenes (record.complete) and the rest, from the per-image counts.
    n_images of the two parts add up to the number of records. Same seed as the overall CIs."""
    out: dict[str, dict[str, Any]] = {}
    for key, want in (("complete", True), ("incomplete", False)):
        part = [c for c, r in zip(per_image, records) if r["complete"] is want]
        out[key] = {
            "n_images": len(part),
            "metrics": metrics.summarise(metrics.sum_counts(part)),
            "ci95": {k: list(v) for k, v in metrics.bootstrap_ci(part, seed, n_boot).items()},
        }
    return out


def evaluate_records(
    records: list[dict],
    generations: Sequence[Generation],
    train_records: list[dict],
    *,
    seed: int,
    n_boot: int = 1000,
) -> dict[str, Any]:
    """Scores of the model and of B0/B1 on the same records. Pure function of its inputs."""
    if len(records) != len(generations):
        raise ValueError("one generation per record is needed")
    refs = [_reference(r) for r in records]
    texts = [g.text for g in generations]
    b0_text = baselines.fit_b0(train_records)
    prior = baselines.PairPrior().fit(train_records)
    b1 = [baselines.b1_prediction(prior, ref) for ref in refs]
    preds = {
        "model": ([parse_caption(t) for t in texts], texts),
        "b0_most_frequent_caption": ([parse_caption(b0_text)] * len(records), [b0_text] * len(records)),
        "b1_class_pair_prior": (b1, [baselines.triples_to_text(p.triples) for p in b1]),
    }
    per_image = {
        name: [metrics.image_counts(p, r["triples"], ref) for p, r, ref in zip(parsed, records, refs)]
        for name, (parsed, _) in preds.items()
    }
    systems = {name: score_system(parsed, t, records, per_image[name]) for name, (parsed, t) in preds.items()}
    pairs = [("model", "b1_class_pair_prior"), ("model", "b0_most_frequent_caption")]
    cis, paired = metrics.bootstrap_systems(per_image, seed, n_boot, pairs=pairs)  # one shared set of resamples
    for name, sys_ in systems.items():
        sys_["ci95"] = {k: list(v) for k, v in cis.get(name, {}).items()}
        sys_["by_completeness"] = by_completeness(per_image[name], records, seed, n_boot)
    systems["model"]["n_truncated"] = sum(1 for g in generations if g.truncated)
    systems["b0_most_frequent_caption"]["caption"] = b0_text
    systems["b1_class_pair_prior"]["not_comparable"] = ["objects", "stack"]  # uses the gold object list; no stacks
    systems["paired_difference"] = {
        pair: {
            k: {"diff": systems[pair.split("-")[0]]["metrics"][k] - systems[pair.split("-", 1)[1]]["metrics"][k],
                "ci95": list(iv)} for k, iv in ivs.items()
        } for pair, ivs in paired.items()
    }  # fmt: skip
    return systems


def _provenance(cfg: dict, checkpoint: Path, test_manifest: Path | None) -> dict[str, Any]:
    from ..training import run

    parent_manifest = Path(checkpoint).parent / "train.manifest.json"
    return {
        "model_pins": run.check_pins(cfg.get("model") or {}, allow_unpinned=True),
        "checkpoint": str(checkpoint),
        "checkpoint_weights_sha256": lineage.file_sha256(weights_file(checkpoint)),  # absent weights raise
        "train_manifest_sha256": lineage.file_sha256(parent_manifest) if parent_manifest.is_file() else None,
        "test_manifest_sha256": run.hash_test_manifest(test_manifest),
        "git_commit": run.git_commit(),
        "git_dirty": run.git_dirty(),
        "libraries": lineage.library_versions(),
    }


def check_run_data(checkpoint: Path, train_fp: dict[str, str], allow_mismatch: bool = False) -> dict[str, Any]:
    """Compare the train data this evaluation fits the baselines on with the one the checkpoint's run trained on
    (data_fingerprints.train in <run>/train.manifest.json). A mismatch raises unless allow_mismatch (then warned and
    recorded); no run manifest next to the checkpoint is warned and recorded as unknown."""
    path = Path(checkpoint).parent / "train.manifest.json"
    recorded = None
    if path.is_file():
        recorded = (
            (json.loads(path.read_text(encoding="utf-8")).get("metrics") or {}).get("data_fingerprints") or {}
        ).get("train")
    if recorded is None:
        log.warning(
            "no train data fingerprint next to %s: cannot confirm --train-data is the run's train split", checkpoint
        )
        return {"train_data_matches_run": None, "run_train_data_fingerprint": None}
    ok = recorded == train_fp
    if not ok:
        msg = f"--train-data differs from the data the run trained on (fingerprints {train_fp} vs {recorded})"
        if not allow_mismatch:
            raise ValueError(msg + ": B0/B1 would be fitted on other data. Pass --allow-train-data-mismatch to go on.")
        log.warning("%s (--allow-train-data-mismatch)", msg)
    return {"train_data_matches_run": ok, "run_train_data_fingerprint": recorded}


def check_run_versions(checkpoint: Path) -> None:
    """Refuse a checkpoint whose train.manifest.json records another rule_version/caption_format than the current
    constants (its captions were learned under other label rules, so its scores are not comparable). A manifest
    that lacks the keys is not refused (older runs); no manifest is handled by check_run_data."""
    path = Path(checkpoint).parent / "train.manifest.json"
    if not path.is_file():
        return
    manifest = json.loads(path.read_text(encoding="utf-8"))
    for key, want in (("rule_version", RULE_VERSION), ("caption_format", CAPTION_FORMAT)):
        got = {(manifest.get("config") or {}).get(key), (manifest.get("metrics") or {}).get(key)} - {None}
        if got and got != {want}:
            raise ValueError(f"{path}: the checkpoint was trained with {key} {sorted(got)}, current is {want!r}")


SPLIT_NOTES = {
    "val": "rebalanced val subset (greedy, class/pair caps): a development number used for checkpoint choice. B0/B1 "
    "are fitted on the equally rebalanced train subset, so their priors match this distribution",
    "test": "random iid sample of eligible val2014 images (natural distribution). B0/B1 are fitted on the REBALANCED "
    "train subset, so their priors are shifted relative to this split (prior shift): read them as text-only floors "
    "fitted on another distribution, not as tuned baselines",
}


def build_report(
    systems: dict[str, Any],
    records: list[dict],
    *,
    split: str,
    seed: int,
    effort: str,
    data_fingerprint: dict[str, str],
    decode: dict[str, Any],
    n_boot: int,
    extra: dict[str, Any],
) -> dict[str, Any]:
    systems = dict(systems)
    paired = systems.pop("paired_difference", {})
    model = systems["model"]
    headline = {
        k: {"value": model["metrics"][k], "ci95": model["ci95"].get(k)} for k in metrics.HEADLINE
    }  # macro and micro are co-primary: macro ignores relations that are only predicted, micro counts them
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "label_note": LABEL_NOTE,
        "split": split,
        "split_note": SPLIT_NOTES[split],
        "headline": headline,
        "paired_difference": paired,  # model minus B1 / B0, shared bootstrap resamples
        "n_images": len(records),
        "n_unparsable": model["n_unparsable_sentences"],
        "n_truncated": model["n_truncated"],
        "rule_version": RULE_VERSION,
        "caption_format": CAPTION_FORMAT,
        "data_sha256": _sha_json(data_fingerprint),
        "data_fingerprint": data_fingerprint,
        "seed": seed,
        "effort": effort,
        "bootstrap": {"n_boot": n_boot, "level": 0.95, "unit": "image", "seed": seed},
        "decode": decode,
        "systems": systems,
        **extra,
    }


def _sha_json(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def run_evaluation(
    cfg: dict[str, Any],
    *,
    captioner: Any,
    checkpoint: Path,
    data_dir: Path,
    images_dir: Path,
    train_dir: Path,
    split: str = "val",
    allow_test: bool = False,
    test_manifest: Path | None = None,
    exclusions: Path | None = None,
    out: Path,
    effort: str = "unspecified",
    n_boot: int = 1000,
    limit: int | None = None,
    batch_size: int = 8,
    allow_train_data_mismatch: bool = False,
) -> dict[str, Any]:
    """Score `captioner` on the records of data_dir. Writes the JSON report to `out` and returns it.
    The test split refuses `limit`: it is scored whole, and its records must equal the test manifest."""
    from ..training.data import data_fingerprint, read_split

    split = check_split(split, allow_test)
    if split == "test" and limit:
        raise ValueError("--limit is not allowed with split 'test': the test split is scored whole, once")
    if split == "test" and (exclusions is None or not Path(exclusions).is_file()):
        raise ValueError(f"near-duplicate exclusion list {exclusions} not found: run `dedup` before scoring test")
    excluded = load_exclusions(exclusions) if split == "test" else load_exclusions_if_present(exclusions)
    if excluded is not None and test_manifest is not None and Path(test_manifest).is_file():
        verify_test_binding(Path(exclusions), Path(test_manifest))  # type: ignore[arg-type]
    records = read_eval_records(data_dir, split, limit, excluded)
    test_evidence = check_test_manifest(test_manifest, records, split, excluded, data_dir)
    weights_file(checkpoint)  # fail before generating anything when the checkpoint has no weights
    check_run_versions(checkpoint)
    train_fp = data_fingerprint(train_dir)
    run_data = check_run_data(checkpoint, train_fp, allow_train_data_mismatch)
    max_words = (cfg.get("model") or {}).get("max_caption_words")
    train_records = read_split(train_dir, "train", int(max_words) if max_words is not None else None)
    paths = [Path(images_dir) / r["image_file"] for r in records]
    missing = [p.name for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} images missing under {images_dir}: {missing[:3]}")
    seed = int(cfg.get("seed", 42))
    gens = captioner.generate_batched(paths, batch_size)
    systems = evaluate_records(records, gens, train_records, seed=seed, n_boot=n_boot)
    decode = {
        "max_new_tokens": captioner.max_new_tokens,
        "num_beams": captioner.num_beams,
        "do_sample": False,
        "device": captioner.device,
        "precision": getattr(captioner, "precision", "fp32"),
        "batch_size": batch_size,
        "max_caption_words": max_words,
        "generation_config": captioner.generation_config(),
    }
    report = build_report(
        systems,
        records,
        split=split,
        seed=seed,
        effort=effort,
        data_fingerprint=data_fingerprint(data_dir),
        decode=decode,
        n_boot=n_boot,
        extra={**_provenance(cfg, checkpoint, test_manifest), **run_data},
    )
    report.update(limit=limit, train_data_fingerprint=train_fp, test_manifest_evidence=test_evidence)
    report["exclusions_sha256"] = lineage.file_sha256(Path(exclusions)) if excluded is not None else None
    report["exclusion_stats"] = exclusion_stats(Path(exclusions)) if excluded is not None else None  # dropped per split
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(report, indent=1, default=str) + "\n", encoding="utf-8", newline="\n")
    log.info("wrote %s", out)
    return report
