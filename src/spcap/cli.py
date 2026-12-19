"""CLI entry: python -m spcap <command>. Heavy stages are stubs until their phase is built."""

import argparse
import functools
from pathlib import Path
from typing import Any

from .lineage import library_versions
from .log_setup import setup_logging

STAGES = {
    "export-onnx": "export to ONNX with a parity check (planned: later phase)",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="spatial-captioning")
    parser.add_argument("--log-level", default="INFO")
    parser.add_argument("--config", default=None, help="YAML config (default: configs/default.yaml)")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("info", help="print resolved settings and config")
    sel = sub.add_parser("select-subset", help="choose train/val images from the COCO annotations only")
    sel.add_argument("--split", choices=["train", "val", "both"], default="both")
    sel.add_argument("--annotations-dir", default=None, help="default: <data_root>/annotations")
    sel.add_argument("--out-dir", default=None, help="default: <data_root>/work")
    sel.add_argument("--n-train", type=int, default=None)
    sel.add_argument("--n-val", type=int, default=None)
    tst = sub.add_parser("select-test", help="draw the random val2014 test manifest (disjoint from the val subset)")
    tst.add_argument("--annotations-dir", default=None, help="default: <data_root>/annotations")
    tst.add_argument("--val-subset", default=None, help="default: <data_root>/work/subset_val.json")
    tst.add_argument("--train-subset", default=None, help="optional: also checked for disjointness")
    tst.add_argument("--out", default=None, help="default: test_manifest from the config, under <data_root>")
    tst.add_argument("--n-test", type=int, default=None, help="default: subset.TEST_N")
    tst.add_argument("--allow-short", action="store_true", help="accept fewer than n eligible images")
    ded = sub.add_parser(
        "dedup", help="perceptual-hash near-duplicates across train/val/test; writes the exclusion list"
    )
    ded.add_argument("--train-images", required=True, help="directory of the train2014 images")
    ded.add_argument("--train-subset", required=True, help="train subset json (work/subset_train.json)")
    ded.add_argument("--val-images", required=True, help="directory of the val2014 images (val and test)")
    ded.add_argument("--val-subset", required=True, help="val subset json (work/subset_val.json)")
    ded.add_argument("--test-manifest", default=None, help="default: test_manifest from the config, under <data_root>")
    ded.add_argument("--out", default=None, help="default: exclusion_list from the config, under <data_root>")
    ded.add_argument("--max-distance", type=int, default=None, help="max Hamming distance of 64 bits (default 6)")
    prep = sub.add_parser("prepare-data", help="detect, estimate depth, derive relations, write samples")
    prep.add_argument("--images", required=True, help="directory of .jpg images")
    prep.add_argument("--out", required=True, help="output directory")
    prep.add_argument(
        "--raw-dir", default=None, help="raw detection cache, default: <data_root>/work/raw/<detector>_<depth>"
    )
    prep.add_argument("--limit", type=int, default=None)
    prep.add_argument("--split", choices=["train", "val", "test"], required=True)
    prep.add_argument("--subset", default=None, help="subset/test manifest json (required for val and test)")
    tr = sub.add_parser("train", help="train the ViT encoder + GPT-2 decoder on train, validate on val every epoch")
    tr.add_argument("--data", required=True, help="prepare-data output dir of the train split")
    tr.add_argument("--images", required=True, help="the --images dir that train prepare-data was run with")
    tr.add_argument("--val-data", required=True, help="prepare-data output dir of the val split")
    tr.add_argument("--val-images", required=True, help="the --images dir that val prepare-data was run with")
    tr.add_argument("--out", required=True, help="run dir: metrics.json, train.manifest.json, checkpoints, resume.pt")
    tr.add_argument("--resume", action="store_true", help="continue from <out>/resume.pt if present")
    tr.add_argument("--max-steps", type=int, default=None, help="stop after this many optimizer steps in total")
    tr.add_argument("--device", default=None, help="auto|cpu|cuda|cuda:N, overrides train.device")
    tr.add_argument("--allow-unpinned", action="store_true", help="train with model revisions that are not pinned")
    tr.add_argument(
        "--allow-no-test-manifest",
        action="store_true",
        help="train although the test manifest is missing (train/val cannot then be checked against the test split)",
    )
    ev = sub.add_parser("evaluate", help="score a checkpoint on val (default) or test against the rule triples")
    ev.add_argument("--checkpoint", required=True, help="checkpoint_best/ or checkpoint_last/ dir of a train run")
    ev.add_argument("--data", required=True, help="prepare-data output dir of the split to score")
    ev.add_argument("--images", required=True, help="the --images dir that prepare-data was run with")
    ev.add_argument("--train-data", required=True, help="prepare-data output dir of train (baselines are fitted on it)")
    ev.add_argument("--out", required=True, help="JSON report path (ready for docs/evaluation/)")
    ev.add_argument("--split", choices=["val", "test"], default="val")
    ev.add_argument("--allow-test", action="store_true", help="required for --split test: the held-out score, once")
    ev.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    ev.add_argument("--effort", default="unspecified", help="effort level of the build, recorded in the report")
    ev.add_argument("--n-boot", type=int, default=1000)
    ev.add_argument("--limit", type=int, default=None, help="score only the first N images (val smoke runs only)")
    ev.add_argument(
        "--allow-train-data-mismatch",
        action="store_true",
        help="go on although --train-data is not the data the checkpoint's run trained on",
    )
    ev.add_argument("--batch-size", type=int, default=8)
    inf = sub.add_parser("infer", help="caption images with a trained checkpoint (greedy decode)")
    inf.add_argument("--checkpoint", required=True)
    inf.add_argument("images", nargs="+", help="image files")
    inf.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    inf.add_argument("--batch-size", type=int, default=8)
    for stage, text in STAGES.items():
        sub.add_parser(stage, help=text)
    return parser


def run_stage(stage: str) -> None:
    raise NotImplementedError(f"'{stage}' is not implemented yet: {STAGES[stage]}")


def _config(args: argparse.Namespace) -> tuple[dict, Path]:
    from .config import get_settings, load_config

    cfg = load_config(Path(args.config) if args.config else None)
    return cfg, get_settings().data_root


def _select_subset(args: argparse.Namespace) -> int:
    from .data.subset import SubsetConfig, run_selection

    cfg, root = _config(args)
    sc = SubsetConfig.from_config({"seed": cfg.get("seed", 42), **(cfg.get("subset") or {})})
    if args.n_train is not None:
        sc.n_train = args.n_train
    if args.n_val is not None:
        sc.n_val = args.n_val
    splits = ("train", "val") if args.split == "both" else (args.split,)
    ann = Path(args.annotations_dir) if args.annotations_dir else root / "annotations"
    out = Path(args.out_dir) if args.out_dir else root / "work"
    res = run_selection(ann, out, sc, splits, _test_manifest_path(cfg, root))
    for split, r in res.items():
        print(split, "selected", r["meta"]["selected"], "of", r["meta"]["n_eligible"], "eligible")
    return 0


def _select_test(args: argparse.Namespace) -> int:
    import hashlib
    import json

    from .data.subset import TEST_N, SubsetConfig, assert_disjoint, select_test

    cfg, root = _config(args)
    sc = SubsetConfig.from_config({"seed": cfg.get("seed", 42), **(cfg.get("subset") or {})})
    ann = Path(args.annotations_dir) if args.annotations_dir else root / "annotations"
    val_path = Path(args.val_subset) if args.val_subset else root / "work" / "subset_val.json"
    val = json.loads(val_path.read_text(encoding="utf-8"))["images"]
    coco = json.loads((ann / "instances_val2014.json").read_text(encoding="utf-8"))
    n = args.n_test if args.n_test is not None else TEST_N
    res = select_test(coco, val, n, sc, allow_short=args.allow_short)  # seed: subset.TEST_SEED, not the config seed
    if args.train_subset:
        train = json.loads(Path(args.train_subset).read_text(encoding="utf-8"))["images"]
        assert_disjoint(train, val, res["images"])
    text = json.dumps(res, indent=1, sort_keys=True) + "\n"
    out = Path(args.out) if args.out else _test_manifest_path(cfg, root)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8", newline="\n")
    print("test selected", res["meta"]["selected"], "sha256", hashlib.sha256(text.encode()).hexdigest())
    return 0


def _test_manifest_path(cfg: dict, root: Path) -> Path:
    """cfg["test_manifest"] (default manifests/test_val2014.json); a relative path is under the data root, not the cwd."""
    p = Path(cfg.get("test_manifest") or "manifests/test_val2014.json")
    return p if p.is_absolute() else root / p


def _exclusion_path(cfg: dict, root: Path) -> Path:
    """cfg["exclusion_list"] (default manifests/exclude_near_duplicates.json); relative = under the data root."""
    p = Path(cfg.get("exclusion_list") or "manifests/exclude_near_duplicates.json")
    return p if p.is_absolute() else root / p


def _dedup(args: argparse.Namespace) -> int:
    import hashlib
    import json

    from .data.dedup import DEFAULT_MAX_DISTANCE, build_exclusions, write_exclusions

    cfg, root = _config(args)
    test_path = Path(args.test_manifest) if args.test_manifest else _test_manifest_path(cfg, root)
    if not test_path.is_file():
        raise SystemExit(f"test manifest {test_path} not found: run select-test first (test must be deduplicated too)")
    entries = {
        "train": json.loads(Path(args.train_subset).read_text(encoding="utf-8"))["images"],
        "val": json.loads(Path(args.val_subset).read_text(encoding="utf-8"))["images"],
        "test": json.loads(test_path.read_text(encoding="utf-8"))["images"],
    }
    dirs = {"train": Path(args.train_images), "val": Path(args.val_images), "test": Path(args.val_images)}
    dist = DEFAULT_MAX_DISTANCE if args.max_distance is None else args.max_distance
    shas = {
        s: hashlib.sha256(Path(p).read_bytes()).hexdigest()
        for s, p in (("train", args.train_subset), ("val", args.val_subset), ("test", test_path))
    }
    try:
        doc = build_exclusions(dirs, entries, dist, shas)
    except ValueError as e:
        raise SystemExit(str(e)) from e
    out = Path(args.out) if args.out else _exclusion_path(cfg, root)
    text = write_exclusions(doc, out)
    print("excluded", doc["meta"]["n_excluded"], "sha256", hashlib.sha256(text.encode()).hexdigest(), "->", out)
    return 0


def _check_not_test(args: argparse.Namespace, entries: list[dict], cfg: dict, root: Path) -> None:
    """train/val inputs must not contain a test image (id or file name); the test split itself is exempt."""
    from .data.subset import assert_disjoint_from_test

    if args.split != "test":
        assert_disjoint_from_test(_test_manifest_path(cfg, root), entries)


def _subset_images(args: argparse.Namespace, cfg: dict, root_dir: Path) -> tuple[list[Path], dict[str, int] | None]:
    """Images of the manifest in --images (fails on missing files). Without --subset only split train may run on
    the whole folder; val and test need their manifest because val2014 holds both."""
    import json

    root = Path(args.images)
    if not args.subset:
        if args.split != "train":
            raise SystemExit(f"--split {args.split} needs --subset: val2014 holds val and test images")
        paths = sorted(root.glob("*.jpg"))[: args.limit]
        _check_not_test(
            args,
            [
                {
                    "image_id": int(p.stem.rsplit("_", 1)[-1]) if p.stem.rsplit("_", 1)[-1].isdigit() else p.name,
                    "file_name": p.name,
                }
                for p in paths
            ],
            cfg,
            root_dir,
        )
        return paths, None
    manifest = json.loads(Path(args.subset).read_text(encoding="utf-8"))
    if manifest["meta"].get("split") != args.split:
        raise SystemExit(f"--split {args.split} does not match the manifest split {manifest['meta'].get('split')!r}")
    entries = sorted(manifest["images"], key=lambda i: i["file_name"])[: args.limit]
    _check_not_test(args, entries, cfg, root_dir)
    paths = [root / i["file_name"] for i in entries]
    missing = [p.name for p in paths if not p.is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} of {len(paths)} manifest images are missing in {root}: {missing[:3]}")
    return paths, {Path(i["file_name"]).stem: int(i["image_id"]) for i in entries}


def _resolve_device(configured: str | None) -> str:
    """The device a backend will use: the configured one, else cuda if available, else cpu."""
    if configured:
        return str(configured)
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def _raw_config(cfg: dict, detector: Any) -> dict:
    """What the raw cache hash covers: every detector/depth setting and version that changes pre-rule output
    (resolved mask_threshold, weights tag, depth block incl. revision, resolved devices, library versions).
    Nothing about relations or captions. A library upgrade invalidates the cache on purpose."""
    det_cfg = dict(cfg.get("detector") or {})
    dcfg = cfg.get("depth")
    return {
        "detector": {
            "name": det_cfg.get("name"),
            "score_threshold": det_cfg.get("score_threshold", 0.35),
            "mask_threshold": det_cfg.get("mask_threshold", 0.5),
            "weights": getattr(detector, "weights_tag", None),
            "device": _resolve_device(det_cfg.get("device")),
        },
        "depth": dcfg,
        "depth_revision": (dcfg or {}).get("revision"),
        "depth_device": _resolve_device((dcfg or {}).get("device")) if dcfg else None,
        "libraries": library_versions(),
    }


def _build_models(cfg: dict, root: Path) -> tuple[Any, Any, dict]:
    """(detector, depth or None, raw_config)."""
    from .data.detect import build_detector

    det_cfg = dict(cfg.get("detector") or {})
    kwargs = {
        "score_threshold": det_cfg.get("score_threshold", 0.35),
        "mask_threshold": det_cfg.get("mask_threshold", 0.5),
    }
    if det_cfg.get("device"):
        kwargs["device"] = det_cfg["device"]
    detector = build_detector(det_cfg.get("name"), **kwargs)
    depth = None
    if "depth" in cfg:  # the depth backend module is owned separately; imported only when configured
        from .data.depth import build_depth_estimator

        dcfg = dict(cfg["depth"])
        depth = build_depth_estimator(dcfg.pop("name", None), cache_dir=str(root / "weights" / "hf"), **dcfg)
    return detector, depth, _raw_config(cfg, detector)


def _raw_dir(args: argparse.Namespace, cfg: dict, root: Path) -> Path:
    if args.raw_dir:
        return Path(args.raw_dir)
    det = (cfg.get("detector") or {}).get("name") or "default"
    dep = (cfg.get("depth") or {}).get("name") or "none"
    return root / "work" / "raw" / f"{det}_{dep}"


def _prepare_data(args: argparse.Namespace) -> int:
    from .data.assemble import assemble
    from .data.captions import CAPTION_FORMAT, emit_caption
    from .data.relations import RULE_VERSION, RelationParams

    cfg, root = _config(args)
    images, coco_ids = _subset_images(args, cfg, root)
    detector, depth, raw_config = _build_models(cfg, root)
    max_words = (cfg.get("model") or {}).get("max_caption_words")
    emit = functools.partial(emit_caption, max_words=int(max_words) if max_words is not None else None)
    config = {k: cfg.get(k) for k in ("detector", "depth", "relations", "seed")}
    config.update(
        rule_version=RULE_VERSION, caption_format=CAPTION_FORMAT, max_caption_words=max_words, split=args.split
    )
    extra = {"split": args.split, "language": "en", "rule_version": RULE_VERSION, "caption_format": CAPTION_FORMAT}
    stats = assemble(
        images,
        Path(args.out),
        params=RelationParams.from_config(cfg.get("relations")),
        detector=detector,
        depth=depth,
        emit=emit,
        emit_name="captions",
        seed=int(cfg.get("seed", 42)),
        config=config,
        images_root=Path(args.images),
        coco_ids=coco_ids,
        record_extra=extra,
        inputs=[Path(args.subset)] if args.subset else None,
        raw_dir=_raw_dir(args, cfg, root),
        raw_config=raw_config,
    )
    print(stats)
    return 0


def _train(args: argparse.Namespace) -> int:
    from .training.run import TrainPaths, train

    cfg, root = _config(args)
    paths = TrainPaths(Path(args.data), Path(args.images), Path(args.val_data), Path(args.val_images), Path(args.out))
    overrides = {"max_steps": args.max_steps, "resume": True if args.resume else None, "device": args.device}
    metrics = train(
        cfg,
        root,
        paths,
        overrides=overrides,
        allow_unpinned=args.allow_unpinned,
        allow_no_test_manifest=args.allow_no_test_manifest,
        test_manifest=_test_manifest_path(cfg, root),  # hashed, and train/val are checked against its ids
        exclusions=_exclusion_path(cfg, root),
    )
    print(
        {k: metrics.get(k) for k in ("status", "steps", "epochs_done", "loss_first", "loss_last", "best", "precision")}
    )
    return 0 if metrics["status"] == "ok" else 1


def _captioner(cfg: dict, checkpoint: str, device: str) -> Any:
    from .infer import Captioner, max_new_tokens_for, resolve_device

    model_cfg = cfg.get("model") or {}
    if model_cfg.get("max_caption_words") is None:
        raise SystemExit("model.max_caption_words is not set in the config: the decode length is derived from it")
    cap = (cfg.get("train") or {}).get("max_target_tokens")
    n_new = max_new_tokens_for(int(model_cfg["max_caption_words"]), int(cap) if cap else None)
    return Captioner.from_checkpoint(Path(checkpoint), resolve_device(device), n_new)


def _evaluate(args: argparse.Namespace) -> int:
    from .eval.evaluate import check_split, run_evaluation

    cfg, root = _config(args)
    check_split(args.split, args.allow_test)  # fail before loading the model; logs the test banner
    if args.split == "test" and args.limit:
        raise ValueError("--limit is not allowed with --split test: the test split is scored whole, once")
    report = run_evaluation(
        cfg,
        captioner=_captioner(cfg, args.checkpoint, args.device),
        checkpoint=Path(args.checkpoint),
        data_dir=Path(args.data),
        images_dir=Path(args.images),
        train_dir=Path(args.train_data),
        split=args.split,
        allow_test=args.allow_test,
        test_manifest=_test_manifest_path(cfg, root),
        exclusions=_exclusion_path(cfg, root),
        out=Path(args.out),
        effort=args.effort,
        n_boot=args.n_boot,
        limit=args.limit,
        batch_size=args.batch_size,
        allow_train_data_mismatch=args.allow_train_data_mismatch,
    )
    model = report["systems"]["model"]
    print({k: round(model["metrics"][k], 4) for k in ("macro/precision", "macro/recall", "macro/f1")})
    print({k: report[k] for k in ("split", "n_images", "n_unparsable", "n_truncated")})
    return 0


def _infer(args: argparse.Namespace) -> int:
    import json

    cfg, _ = _config(args)
    paths = [Path(p) for p in args.images]
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise SystemExit(f"image files not found: {missing[:3]}")
    for path, gen in zip(paths, _captioner(cfg, args.checkpoint, args.device).generate_batched(paths, args.batch_size)):
        print(json.dumps({"image": str(path), "caption": gen.text, "truncated": gen.truncated}))
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(args.log_level)
    if args.command == "info":
        from .config import get_settings, load_config

        print(get_settings().model_dump())
        print(load_config(Path(args.config) if args.config else None))
        return 0
    if args.command == "select-subset":
        return _select_subset(args)
    if args.command == "select-test":
        return _select_test(args)
    if args.command == "dedup":
        return _dedup(args)
    if args.command == "prepare-data":
        return _prepare_data(args)
    if args.command == "train":
        return _train(args)
    if args.command == "evaluate":
        return _evaluate(args)
    if args.command == "infer":
        return _infer(args)
    run_stage(args.command)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
