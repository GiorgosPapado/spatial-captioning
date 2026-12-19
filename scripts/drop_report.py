"""Drop-reason and caption-length report over cached raw detection records (no models, no GPU, no network).

For the first N images of a subset manifest it re-derives each scene from raw/<id>.json and, for every candidate
n_big_items, runs the v3 caption emitter (data/captions.emit_caption, with the word budget) and reports

  * why objects were dropped (low_score / big_box / not_top_n / other), same-class vs other-class;
  * the sweep table per n: not_top_n objects/images, share of captioned images that are `complete`, caption words
    p50/p95/max, sentences per caption, truncated, budget_empty, skip rate and the zero-object residual;
  * the top classes dropped in images a v2 run would have skipped (every incomplete scene);
  * the n chosen by the rule of docs/DATA_CARD.md ('Caption format v3'): the smallest candidate
    in {4,5,6} with budget_empty == 0, p95 words <= 50 and only zero-object images skipped (truncation is info).

    python scripts/drop_report.py --raw-dir <data>/work/raw/<det>_<depth> --subset <data>/work/subset_train.json \
        --limit 400 --n-big-items 4,5,6,8 --out report.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any

REASONS = ("low_score", "not_top_n", "big_box")
SELECT_FROM = (4, 5, 6)  # 8 is informational only
MAX_P95_WORDS = 50


def _load_scene(path: Path, params: Any) -> Any:
    from spcap.data.assemble import scene_from_raw

    return scene_from_raw(json.loads(path.read_text(encoding="utf-8")), params)


def image_ids(subset: Path, limit: int) -> list[str]:
    images = json.loads(subset.read_text(encoding="utf-8"))["images"]
    # same order as `prepare-data --subset ... --limit N` (cli._subset_images): sorted by file name, not by rank
    return [Path(im["file_name"]).stem for im in sorted(images, key=lambda i: i["file_name"])[:limit]]


def reason_stats(scenes: dict[str, Any]) -> dict[str, dict[str, int]]:
    from spcap.data.text import display_name

    out = {r: Counter() for r in (*REASONS, "other")}
    images: dict[str, set[str]] = {r: set() for r in out}
    for iid, sc in scenes.items():
        used = {display_name(o.label) for o in sc.used}
        for _uid, label, reason in sc.dropped:
            key = reason if reason in REASONS else "other"
            out[key]["objects"] += 1
            out[key]["same_class" if display_name(label) in used else "other_class"] += 1
            images[key].add(iid)
    return {r: {**dict(c), "images": len(images[r])} for r, c in out.items()}


def _percentile(values: list[int], q: float) -> int:
    if not values:
        return 0
    s = sorted(values)
    return s[min(len(s) - 1, math.ceil(q * len(s)) - 1)]


def sweep_row(scenes: dict[str, Any], n: int, max_words: int | None) -> dict[str, Any]:
    """v3 simulation for one n: scenes must have been built with n_big_items=n."""
    from spcap.data.captions import emit_caption

    words: list[int] = []
    sentences: list[int] = []
    truncated = budget_empty = complete = 0
    for iid, sc in scenes.items():
        for s in emit_caption(sc, iid, 0, max_words):
            if s.get("budget_empty"):
                budget_empty += 1
                continue
            words.append(len(s["caption"].split()))
            sentences.append(s["caption"].count(". ") + 1)
            truncated += bool(s["truncated"])
            complete += bool(s["complete"])
    captioned = len(words)
    n_images = len(scenes)
    skipped = n_images - captioned - budget_empty
    return {
        "n_big_items": n,
        "images": n_images,
        "captioned": captioned,
        "skip_rate": round((n_images - captioned) / n_images, 4) if n_images else 0.0,
        "zero_object_residual": sum(sc.n_used == 0 for sc in scenes.values()),
        "other_skipped": skipped - sum(sc.n_used == 0 for sc in scenes.values()),
        "not_top_n_objects": sum(r == "not_top_n" for sc in scenes.values() for _u, _l, r in sc.dropped),
        "not_top_n_images": sum(any(r == "not_top_n" for _u, _l, r in sc.dropped) for sc in scenes.values()),
        "complete_share": round(complete / captioned, 4) if captioned else 0.0,
        "words_p50": _percentile(words, 0.5),
        "words_p95": _percentile(words, 0.95),
        "words_max": max(words, default=0),
        "sentences_mean": round(sum(sentences) / captioned, 2) if captioned else 0.0,
        "truncated": truncated,
        "budget_empty": budget_empty,
    }


def choose_n(rows: list[dict[str, Any]]) -> int | None:
    """Smallest n in SELECT_FROM meeting the rule (budget_empty == 0, p95 <= 50, only zero-object images skipped).

    Truncation is information only (a budget cut omits whole trailing sentences, never falsifies one), so higher n
    gains nothing and the smallest passing candidate (the default, 4) is kept. None when no candidate passes.
    """
    ok = [
        r["n_big_items"]
        for r in rows
        if r["n_big_items"] in SELECT_FROM
        and r["budget_empty"] == 0
        and r["words_p95"] <= MAX_P95_WORDS
        and r.get("other_skipped", 0) == 0
    ]
    return min(ok) if ok else None


def v2_skipped_classes(scenes: dict[str, Any], n: int = 8) -> list[tuple[str, int]]:
    """Classes of the dropped objects in images a v2 run would have skipped (incomplete scenes)."""
    from spcap.data.text import display_name

    c = Counter(display_name(lab) for sc in scenes.values() if not sc.complete for _u, lab, _r in sc.dropped)
    return c.most_common(n)


def build_report(
    raw_dir: Path, subset: Path, limit: int, params: Any, ns: list[int] | None = None, max_words: int | None = None
) -> dict[str, Any]:
    ns = ns or [params.n_big_items]
    ids = image_ids(subset, limit)
    raws = {iid: raw_dir / f"{iid}.json" for iid in ids}
    missing = [iid for iid, f in raws.items() if not f.is_file()]
    by_n = {
        n: {iid: _load_scene(f, replace(params, n_big_items=n)) for iid, f in raws.items() if f.is_file()} for n in ns
    }
    base = by_n[params.n_big_items] if params.n_big_items in by_n else by_n[ns[0]]
    rows = [sweep_row(by_n[n], n, max_words) for n in ns]
    return {
        "n_images": len(base),
        "n_missing_raw": len(missing),
        "max_caption_words": max_words,
        "reasons": reason_stats(base),
        "images_with_any_drop": sum(bool(sc.dropped) for sc in base.values()),
        "sweep": rows,
        "chosen_n": choose_n(rows),
        "v2_skipped_top_dropped_classes": v2_skipped_classes(base),
    }


def format_report(rep: dict[str, Any]) -> str:
    lines = [
        f"images with raw record: {rep['n_images']} (missing raw: {rep['n_missing_raw']}); "
        f"images with any drop: {rep['images_with_any_drop']}; max_caption_words {rep['max_caption_words']}",
        "",
        f"{'reason':<10} {'objects':>8} {'images':>7} {'same_class':>11} {'other_class':>12}",
    ]
    for r, s in rep["reasons"].items():
        lines.append(
            f"{r:<10} {s.get('objects', 0):>8} {s['images']:>7} {s.get('same_class', 0):>11} {s.get('other_class', 0):>12}"
        )
    lines += [
        "",
        f"{'n':>2} {'skip':>6} {'resid':>5} {'not_top_n obj/img':>18} {'complete':>8} "
        f"{'words p50/p95/max':>18} {'sent':>5} {'trunc':>5} {'b_empty':>7}",
    ]
    for r in rep["sweep"]:
        lines.append(
            f"{r['n_big_items']:>2} {r['skip_rate']:>6.1%} {r['zero_object_residual']:>5} "
            f"{r['not_top_n_objects']:>12}/{r['not_top_n_images']:<5} {r['complete_share']:>8.1%} "
            f"{r['words_p50']:>6}/{r['words_p95']}/{r['words_max']:<6} {r['sentences_mean']:>5} "
            f"{r['truncated']:>5} {r['budget_empty']:>7}"
        )
    lines += [
        "",
        f"chosen n (smallest of {SELECT_FROM}: budget_empty == 0, p95 words <= {MAX_P95_WORDS}, only zero-object "
        f"images skipped; truncation is informational): {rep['chosen_n']}",
        "top dropped classes in v2-skipped images: "
        + ", ".join(f"{k}={v}" for k, v in rep["v2_skipped_top_dropped_classes"]),
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", required=True, type=Path, help="work/raw/<detector>_<depth>")
    ap.add_argument("--subset", required=True, type=Path, help="subset manifest json (order = image order)")
    ap.add_argument("--limit", type=int, default=400, help="first N images of the subset")
    ap.add_argument("--n-big-items", default=None, help="comma-separated candidates (default: the config value)")
    ap.add_argument("--config", type=Path, default=None, help="config yaml (default: the configured default.yaml)")
    ap.add_argument("--out", type=Path, default=None, help="write the report as JSON here")
    args = ap.parse_args(argv)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from spcap.config import load_config
    from spcap.data.relations import RelationParams

    cfg = load_config(args.config)
    params = RelationParams.from_config(cfg.get("relations"))
    ns = [int(x) for x in args.n_big_items.split(",")] if args.n_big_items else None
    max_words = (cfg.get("model") or {}).get("max_caption_words")
    rep = build_report(args.raw_dir, args.subset, args.limit, params, ns, int(max_words) if max_words else None)
    print(format_report(rep))
    if args.out:
        args.out.write_text(json.dumps(rep, indent=1), encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
