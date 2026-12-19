"""Annotation-only subset selection from COCO instances JSON (no image is read or fetched).

Per image, from category, bbox, area, iscrowd, width and height:
 1. Quality filters: min side in pixels; no crowd annotation; between min_instances and max_instances
    non-crowd instances whose area is at least min_area_frac of the image (so relations are meaningful); no
    non-crowd box above max_box_frac of the image; not heavily crowded (max_total_instances of any size).
 2. Greedy selection (lazy greedy, submodular-style diminishing returns) maximising per step
      w_class * mean_c 1/(1+n_c/class_scale)      rare and under-represented categories
    + w_pair  * mean_p 1/(1+n_p)                  (category pair) combinations, including same-class pairs
    + w_geom  * relation-geometry deficit         left/right, above/below, overlap, same-class and size ratio bins
                                                  against target proportions (geometry_targets, size_targets)
    + w_quality * quality                         mild preference for 3-5 clearly visible instances
    under hard constraints: per-class cap (class_cap_frac of N images contain any one class, relaxed only if the
    pool runs dry), near-duplicate rejection (same layout signature) and max_per_multiset images per category
    multiset.
 3. Deterministic: ties are broken by a hash of (seed, image id); no global random state.
Geometry uses the same planar rules as relations.py on the top-n_big_items instances by area. Front/behind cannot
be judged from annotations (it needs depth) and is not balanced here: the overlap tag is its proxy.
Lazy greedy keeps stale gains as upper bounds; the geometry term is not strictly submodular, so the selection is
an approximation of the exact greedy choice."""

from __future__ import annotations

import hashlib
import heapq
import json
import logging
import math
from collections import Counter
from dataclasses import asdict, dataclass, field
from itertools import combinations
from pathlib import Path
from typing import Any

from .relations import RelationParams, SceneObject, box_area, box_iom, directed_relations

log = logging.getLogger(__name__)
# Test split constants: ONE place, so every run draws the same test ids.
TEST_N = 1000
TEST_SEED = 42
TEST_SALT = "test"
REL_TAGS = ("left_right", "above_below", "overlap", "same_class")
SIZE_TAGS = ("size_similar", "size_mixed", "size_extreme")


@dataclass
class SubsetConfig:
    n_train: int = 20000
    n_val: int = 2000
    seed: int = 42
    min_side: int = 320
    min_instances: int = 2
    max_instances: int = 6
    min_area_frac: float = 0.01
    max_box_frac: float = 0.8
    max_total_instances: int = 12
    class_cap_frac: float = 0.25
    max_per_multiset: int = 10
    class_scale: float = 10.0
    w_class: float = 1.0
    w_pair: float = 1.0
    w_geom: float = 1.0
    w_quality: float = 0.2
    # Target fraction of selected images showing each geometry tag (multi-label) / each size bin (one per image).
    geometry_targets: dict[str, float] = field(
        default_factory=lambda: {"left_right": 0.5, "above_below": 0.4, "overlap": 0.35, "same_class": 0.25}
    )
    size_targets: dict[str, float] = field(
        default_factory=lambda: {"size_similar": 1 / 3, "size_mixed": 1 / 3, "size_extreme": 1 / 3}
    )
    size_similar_max: float = 2.5  # largest/smallest instance area ratio bins
    size_mixed_max: float = 8.0
    overlap_min_iom: float = 0.1  # intersection over the smaller box for the 'overlap' tag

    @classmethod
    def from_config(cls, cfg: dict[str, Any] | None) -> SubsetConfig:
        cfg = cfg or {}
        return cls(**{k: cfg[k] for k in cls.__dataclass_fields__ if k in cfg})


@dataclass
class Candidate:
    image_id: int
    file_name: str
    width: int
    height: int
    cats: tuple[int, ...]  # category ids of qualifying instances, sorted
    pairs: tuple[tuple[int, int], ...]  # distinct unordered category pairs
    tags: tuple[str, ...]  # geometry tags incl. one size tag
    quality: float
    signature: str
    jitter: float
    n_qual: int


def _h(seed: int, key: str) -> int:
    return int.from_bytes(hashlib.sha256(f"{seed}:{key}".encode()).digest()[:8], "big")


def _box(bbox: list[float]) -> tuple[float, float, float, float]:
    x, y, w, h = bbox
    return (x, y, x + w, y + h)


def geometry_tags(objs: list[SceneObject], cfg: SubsetConfig, params: RelationParams) -> tuple[str, ...]:
    tags: set[str] = set()
    for a, b in combinations(objs, 2):
        rels = set(directed_relations(a, b, params)) | {
            "left" if r == "right" else "above" for r in directed_relations(b, a, params) if r in ("right", "below")
        }
        if rels & {"right", "left"}:
            tags.add("left_right")
        if rels & {"below", "above"}:
            tags.add("above_below")
        if box_iom(a.box, b.box) > cfg.overlap_min_iom:
            tags.add("overlap")
        if a.label == b.label:
            tags.add("same_class")
    areas = [o.area for o in objs]
    ratio = max(areas) / min(areas) if min(areas) > 0 else float("inf")
    tags.add(
        "size_similar"
        if ratio <= cfg.size_similar_max
        else "size_mixed"
        if ratio <= cfg.size_mixed_max
        else "size_extreme"
    )
    return tuple(sorted(tags))


def candidates_from_coco(
    coco: dict[str, Any], cfg: SubsetConfig, params: RelationParams | None = None
) -> tuple[list[Candidate], dict[str, Any]]:
    """Returns (eligible candidates, stats). stats: n_images, rejects by reason, per-category image counts
    over all images ('all') and over eligible ones are derived later from the candidates."""
    params = params or RelationParams()
    cat_name = {c["id"]: c["name"] for c in coco["categories"]}
    per_image: dict[int, list[dict]] = {}
    for a in coco["annotations"]:
        per_image.setdefault(a["image_id"], []).append(a)
    all_class_images: Counter = Counter()
    rejects: Counter = Counter()
    out: list[Candidate] = []
    for im in sorted(coco["images"], key=lambda i: i["id"]):
        anns = per_image.get(im["id"], [])
        for c in {a["category_id"] for a in anns if not a.get("iscrowd")}:
            all_class_images[cat_name[c]] += 1
        w, h = im["width"], im["height"]
        if min(w, h) < cfg.min_side:
            rejects["min_resolution"] += 1
            continue
        if any(a.get("iscrowd") for a in anns):
            rejects["has_crowd_annotation"] += 1
            continue
        if len(anns) > cfg.max_total_instances:
            rejects["too_crowded"] += 1
            continue
        if any(box_area(_box(a["bbox"])) > cfg.max_box_frac * w * h for a in anns):
            rejects["near_full_image_box"] += 1
            continue
        qual = [a for a in anns if a["area"] >= cfg.min_area_frac * w * h]
        if not cfg.min_instances <= len(qual) <= cfg.max_instances:
            rejects["instance_count"] += 1
            continue
        qual.sort(key=lambda a: (-a["area"], a["id"]))
        top = [
            SceneObject(i, cat_name[a["category_id"]], _box(a["bbox"]), float(a["area"]))
            for i, a in enumerate(qual[: params.n_big_items])
        ]
        cats = tuple(sorted(a["category_id"] for a in qual))
        pairs = tuple(sorted({(min(x, y), max(x, y)) for x, y in combinations(cats, 2)}))
        cells = sorted(
            (
                a["category_id"],
                int(3 * (a["bbox"][0] + a["bbox"][2] / 2) / w),
                int(3 * (a["bbox"][1] + a["bbox"][3] / 2) / h),
                0 if a["area"] < 0.03 * w * h else 1 if a["area"] < 0.1 * w * h else 2,
            )
            for a in qual
        )
        sig = hashlib.sha256(json.dumps(cells).encode()).hexdigest()[:16]
        count_score = 1.0 if 3 <= len(qual) <= 5 else 0.6
        size_score = min(1.0, sum(a["area"] for a in qual) / (0.3 * w * h))
        out.append(
            Candidate(
                im["id"],
                im["file_name"],
                w,
                h,
                cats,
                pairs,
                geometry_tags(top, cfg, params),
                (count_score + size_score) / 2,
                sig,
                _h(cfg.seed, str(im["id"])) / 2**64 * 1e-6,
                len(qual),
            )
        )
    stats = {
        "n_images": len(coco["images"]),
        "n_eligible": len(out),
        "rejects": dict(rejects),
        "all_class_images": dict(all_class_images),
        "cat_name": cat_name,
    }
    return out, stats


class _State:
    def __init__(self, cfg: SubsetConfig, n_target: int):
        self.cfg, self.n_target = cfg, n_target
        self.k = 0
        self.cls: Counter = Counter()
        self.pair: Counter = Counter()
        self.tag: Counter = Counter()
        self.multiset: Counter = Counter()
        self.signatures: set[str] = set()
        self.cap = max(1, int(cfg.class_cap_frac * n_target))

    def components(self, c: Candidate) -> dict[str, float]:
        cfg = self.cfg
        classes = sorted(set(c.cats))
        cls_term = sum(1 / (1 + self.cls[x] / cfg.class_scale) for x in classes) / len(classes)
        pair_term = (sum(1 / (1 + self.pair[p]) for p in c.pairs) / len(c.pairs)) if c.pairs else 0.0
        targets = {**cfg.geometry_targets, **cfg.size_targets}
        deficit = 0.0
        for t in c.tags:
            tgt = targets.get(t, 0.0)
            if tgt > 0:
                deficit += max(0.0, tgt - self.tag[t] / max(1, self.k)) / tgt if self.k else 1.0
        geom_term = deficit / (len(cfg.geometry_targets) + 1)
        return {"class": cls_term, "pair": pair_term, "geometry": geom_term, "quality": c.quality}

    def gain(self, c: Candidate) -> tuple[float, dict[str, float]]:
        comp = self.components(c)
        cfg = self.cfg
        g = (
            cfg.w_class * comp["class"]
            + cfg.w_pair * comp["pair"]
            + cfg.w_geom * comp["geometry"]
            + cfg.w_quality * comp["quality"]
        )
        return g + c.jitter, comp

    def blocked(self, c: Candidate, relax_cap: bool) -> str | None:
        if c.signature in self.signatures:
            return "duplicate_layout"
        if self.multiset[c.cats] >= self.cfg.max_per_multiset:
            return "multiset_cap"
        if not relax_cap and any(self.cls[x] >= self.cap for x in set(c.cats)):
            return "class_cap"
        return None

    def add(self, c: Candidate) -> None:
        self.k += 1
        self.cls.update(set(c.cats))
        self.pair.update(c.pairs)
        self.tag.update(c.tags)
        self.multiset[c.cats] += 1
        self.signatures.add(c.signature)


def greedy_select(
    cands: list[Candidate], n: int, cfg: SubsetConfig
) -> tuple[list[tuple[Candidate, float, dict]], dict[str, int]]:
    st = _State(cfg, n)
    skipped: Counter = Counter()
    chosen: list[tuple[Candidate, float, dict]] = []
    cap_blocked: list[Candidate] = []
    for relax in (False, True):
        heap = []
        pool = cands if not relax else cap_blocked
        done = {c.image_id for c, _, _ in chosen}
        for i, c in enumerate(pool):
            if c.image_id not in done:
                heap.append((-st.gain(c)[0], c.image_id, i, st.k))
        heapq.heapify(heap)
        while heap and len(chosen) < n:
            neg, _, i, ver = heapq.heappop(heap)
            c = pool[i]
            why = st.blocked(c, relax)
            if why:
                if why == "class_cap" and not relax:
                    cap_blocked.append(c)
                else:
                    skipped[why] += 1
                continue
            if ver != st.k:
                heapq.heappush(heap, (-st.gain(c)[0], c.image_id, i, st.k))
                continue
            g, comp = st.gain(c)
            chosen.append((c, g, {**comp, "cap_relaxed": relax}))
            st.add(c)
        if len(chosen) >= n or not cap_blocked:
            break
    return chosen, dict(skipped)


def reasons_for(c: Candidate, comp: dict[str, Any], cat_name: dict[int, str], cls_before: Counter) -> list[str]:
    names = sorted({cat_name[x] for x in c.cats})
    rare = [f"{cat_name[x]}(n={cls_before[x]})" for x in sorted(set(c.cats), key=lambda x: cls_before[x])[:2]]
    out = [
        f"passed quality filters ({c.n_qual} instances: {', '.join(names)})",
        f"least covered classes at pick time: {', '.join(rare)}",
        f"{len(c.pairs)} category pairs, class term {comp['class']:.2f}, pair term {comp['pair']:.2f}",
        f"geometry tags: {', '.join(c.tags)} (deficit term {comp['geometry']:.2f})",
    ]
    if comp.get("cap_relaxed"):
        out.append("class cap relaxed because the pool ran dry")
    return out


def select_split(coco: dict[str, Any], split: str, n: int, cfg: SubsetConfig) -> dict[str, Any]:
    """Returns {'meta': ..., 'images': [...], 'stats': ...}. The split name is checked against the file names."""
    bad = [i["file_name"] for i in coco["images"] if f"_{split}2014_" not in i["file_name"]][:3]
    if bad:
        raise ValueError(f"annotations do not look like {split}2014: {bad}")
    cands, stats = candidates_from_coco(coco, cfg)
    chosen, skipped = greedy_select(cands, n, cfg)
    cat_name = stats["cat_name"]
    st = _State(cfg, n)
    images = []
    for rank, (c, g, comp) in enumerate(chosen, 1):
        images.append(
            {
                "rank": rank,
                "image_id": c.image_id,
                "file_name": c.file_name,
                "width": c.width,
                "height": c.height,
                "score": round(g, 4),
                "components": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in comp.items()},
                "categories": sorted({cat_name[x] for x in c.cats}),
                "n_instances": c.n_qual,
                "tags": list(c.tags),
                "reasons": reasons_for(c, comp, cat_name, st.cls),
            }
        )
        st.add(c)
    meta = {
        "split": split,
        "requested": n,
        "selected": len(images),
        "n_images_in_file": stats["n_images"],
        "n_eligible": stats["n_eligible"],
        "filter_rejects": stats["rejects"],
        "greedy_skipped": skipped,
        "config": asdict(cfg),
    }
    return {
        "meta": meta,
        "images": images,
        "_internal": {"cands": cands, "stats": stats, "chosen": [c for c, _, _ in chosen]},
    }


def _hist(counter: Counter, total: int, order: list[str]) -> list[str]:
    return [f"| {k} | {counter[k]} | {100 * counter[k] / max(1, total):.1f}% |" for k in order]


def split_report(res: dict[str, Any]) -> str:
    meta, internal = res["meta"], res["_internal"]
    cfg = SubsetConfig(**{k: v for k, v in meta["config"].items()})
    stats, cands, chosen = internal["stats"], internal["cands"], internal["chosen"]
    cat_name = stats["cat_name"]
    sel_cls: Counter = Counter()
    el_cls: Counter = Counter()
    for c in chosen:
        sel_cls.update(cat_name[x] for x in set(c.cats))
    for c in cands:
        el_cls.update(cat_name[x] for x in set(c.cats))
    all_cls = Counter(stats["all_class_images"])
    names = sorted(cat_name.values(), key=lambda k: -all_cls[k])
    lines = [
        f"## Split {meta['split']}2014",
        "",
        f"- images in annotation file: {meta['n_images_in_file']}",
        f"- eligible after quality filters: {meta['n_eligible']}",
        f"- requested / selected: {meta['requested']} / {meta['selected']}",
        f"- filter rejects (first failing rule): {json.dumps(meta['filter_rejects'])}",
        f"- greedy skipped candidates: {json.dumps(meta['greedy_skipped'])}",
        f"- seed {cfg.seed}; per-class cap {max(1, int(cfg.class_cap_frac * meta['requested']))} images",
        "",
    ]

    def stat_line(label: str, counter: Counter, total: int) -> str:
        vals = [counter[k] for k in names]
        shares = [v / max(1, sum(vals)) for v in vals if v]
        ent = -sum(s * math.log(s) for s in shares) / math.log(len(names)) if len(names) > 1 else 0.0
        return (
            f"| {label} | {total} | {max(vals)} ({100 * max(vals) / max(1, total):.1f}% of images) | "
            f"{sum(1 for v in vals if v < 10)} | {ent:.3f} |"
        )

    lines += [
        "### Class balance summary",
        "",
        "| set | images | most frequent class | classes with fewer than 10 images | normalised entropy |",
        "|---|---|---|---|---|",
        stat_line("all images", all_cls, meta["n_images_in_file"]),
        stat_line("eligible", el_cls, len(cands)),
        stat_line("selected", sel_cls, len(chosen)),
        "",
        "### Class histogram (images containing the class)",
        "",
        "| class | all | eligible | selected | selected share |",
        "|---|---|---|---|---|",
    ]
    lines += [
        f"| {k} | {all_cls[k]} | {el_cls[k]} | {sel_cls[k]} | {100 * sel_cls[k] / max(1, len(chosen)):.1f}% |"
        for k in names
    ]
    for title, keys in (
        ("Relation geometry (images showing the tag; multi-label)", REL_TAGS),
        ("Size ratio bins (one per image)", SIZE_TAGS),
    ):
        tgt = {**cfg.geometry_targets, **cfg.size_targets}
        e, s = Counter(t for c in cands for t in c.tags), Counter(t for c in chosen for t in c.tags)
        lines += [
            "",
            f"### {title}",
            "",
            "| tag | eligible | selected | selected share | target |",
            "|---|---|---|---|---|",
        ]
        lines += [
            f"| {t} | {e[t]} ({100 * e[t] / max(1, len(cands)):.1f}%) | {s[t]} | "
            f"{100 * s[t] / max(1, len(chosen)):.1f}% | {100 * tgt.get(t, 0):.1f}% |"
            for t in keys
        ]
    ic_e, ic_s = Counter(c.n_qual for c in cands), Counter(c.n_qual for c in chosen)
    lines += ["", "### Qualifying instances per image", "", "| n | eligible | selected |", "|---|---|---|"]
    lines += [f"| {k} | {ic_e[k]} | {ic_s[k]} |" for k in sorted(set(ic_e) | set(ic_s))]
    pe, ps = {p for c in cands for p in c.pairs}, {p for c in chosen for p in c.pairs}
    lines += [
        "",
        "### Category pair coverage",
        "",
        f"- distinct category pairs among eligible images: {len(pe)}",
        f"- distinct category pairs among selected images: {len(ps)}",
        f"- distinct category multisets selected: {len({c.cats for c in chosen})}",
        "",
    ]
    return "\n".join(lines)


def assert_disjoint_from_test(test_manifest: Path | None, *splits: list[dict]) -> bool:
    """Check the splits against the committed test manifest. Returns False (and logs) when it does not exist."""
    if test_manifest is None or not Path(test_manifest).is_file():
        log.warning("test manifest %s not found: disjointness against the test split NOT checked", test_manifest)
        return False
    test = json.loads(Path(test_manifest).read_text(encoding="utf-8"))["images"]
    assert_disjoint(test, *splits)
    return True


def run_selection(
    annotations_dir: Path,
    out_dir: Path,
    cfg: SubsetConfig,
    splits: tuple[str, ...] = ("train", "val"),
    test_manifest: Path | None = None,
) -> dict[str, Any]:
    """Select per split, check train/val (and the test manifest, if present) are disjoint, write
    subset_<split>.json and subset_report.md."""
    out_dir.mkdir(parents=True, exist_ok=True)
    results, sections = (
        {},
        [
            "# Subset selection report",
            "",
            "Selected from COCO 2014 instance annotations only. No image was fetched or read.",
            "",
        ],
    )
    for split in splits:
        path = annotations_dir / f"instances_{split}2014.json"
        log.info("loading %s", path)
        with open(path, encoding="utf-8") as fh:
            coco = json.load(fh)
        res = select_split(coco, split, cfg.n_train if split == "train" else cfg.n_val, cfg)
        del coco
        results[split] = res
        sections += [split_report(res), ""]
    if {"train", "val"} <= set(results):
        assert_disjoint(results["train"]["images"], results["val"]["images"])
    assert_disjoint_from_test(test_manifest, *(r["images"] for r in results.values()))
    for split, res in results.items():
        payload = {"meta": res["meta"], "images": res["images"]}
        (out_dir / f"subset_{split}.json").write_text(json.dumps(payload, indent=1), encoding="utf-8", newline="\n")
    (out_dir / "subset_report.md").write_text("\n".join(sections), encoding="utf-8")
    return results


def select_test(
    coco_val: dict[str, Any],
    val_selected: list[dict],
    n: int,
    cfg: SubsetConfig | None = None,
    *,
    seed: int = TEST_SEED,
    salt: str = TEST_SALT,
    allow_short: bool = False,
) -> dict[str, Any]:
    """Random iid test sample from val2014: eligible (same filters as the subset), minus the val subset (by id and
    file name), ordered by a hash of (TEST_SEED, TEST_SALT, id), first n. Deterministic: no global random state.
    Fewer than n eligible images raises unless allow_short."""
    cfg = cfg or SubsetConfig()
    bad = [i["file_name"] for i in coco_val["images"] if "_val2014_" not in i["file_name"]][:3]
    if bad:
        raise ValueError(f"annotations do not look like val2014: {bad}")
    cands, stats = candidates_from_coco(coco_val, cfg)
    val_ids = {i["image_id"] for i in val_selected}
    val_names = {i["file_name"] for i in val_selected}
    pool = [c for c in cands if c.image_id not in val_ids and c.file_name not in val_names]
    pool.sort(key=lambda c: (_h(seed, f"{salt}:{c.image_id}"), c.image_id))
    if len(pool) < n:
        msg = f"only {len(pool)} eligible val2014 images remain for a test set of {n}"
        if not allow_short:
            raise ValueError(msg + " (pass allow_short / --allow-short to accept a smaller test set)")
        log.warning(msg)
    cat_name = stats["cat_name"]
    images = [
        {
            "rank": r,
            "image_id": c.image_id,
            "file_name": c.file_name,
            "width": c.width,
            "height": c.height,
            "categories": sorted({cat_name[x] for x in c.cats}),
            "n_instances": c.n_qual,
        }
        for r, c in enumerate(pool[:n], 1)
    ]
    meta = {
        "split": "test",
        "source": "val2014",
        "selection": "random iid from eligible val2014 minus the val subset",
        "seed": seed,
        "salt": salt,
        "constants": {"TEST_N": TEST_N, "TEST_SEED": TEST_SEED, "TEST_SALT": TEST_SALT},
        "requested": n,
        "selected": len(images),
        "n_eligible": stats["n_eligible"],
        "n_excluded_val": stats["n_eligible"] - len(pool),
        "config": asdict(cfg),
    }
    res = {"meta": meta, "images": images}
    assert_disjoint(val_selected, images)
    return res


def assert_disjoint(*splits: list[dict]) -> None:
    """Every pair of splits (lists of dicts with image_id and file_name) must share no id and no file name."""
    for (i, a), (j, b) in combinations(enumerate(splits), 2):
        ids = {x["image_id"] for x in a} & {x["image_id"] for x in b}
        names = {x["file_name"] for x in a} & {x["file_name"] for x in b}
        if ids or names:
            raise AssertionError(f"splits {i} and {j} overlap: {len(ids)} ids, {len(names)} file names")
