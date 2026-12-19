"""Spatial relation rules on plain data (boxes, mask area, mean depth, class name). No torch, numpy or PIL.

Re-implementation of the rules described in the SADAMB paper
(https://doi.org/10.3390/computers14100413); see docs/DATA_CARD.md for the differences:

* keep objects with score >= min_score whose box covers at most max_box_frac of the image;
* keep the n_big_items largest of those by mask area;
* for every ordered pair (a, b) test, in image coordinates (y grows downwards, larger depth = farther):
    a right of b   centre-x distance / (w_a + w_b) > overlap, centre-y distance / (h_a + h_b) < far,
                   |depth_a - depth_b| < depth_close, and the box of a is shifted right at both edges;
    a below b      the same with x and y exchanged;
    a behind b     depth_a - depth_b > depth_diff and both normalised centre distances < far.
  Each hit also yields the inverse relation for (b, a), so every relation exists in both directions.
* a scene with exactly one eligible object is a 'solo' scene;
* (v2) left/right is not stated for a pair whose boxes are nested (intersection over the smaller box >=
  container_iom): an object lying on a table or inside a bowl is not 'to the right of' it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, NamedTuple

RULE_VERSION = "v3"  # v2: complete-scene gate, n_big_items 4; v1: min_score 0.45, depth_diff 0.8, no container rule

RELATIONS = ("left", "right", "above", "below", "behind", "front")
INVERSE = {"left": "right", "right": "left", "above": "below", "below": "above", "behind": "front", "front": "behind"}
# Sentence phrase for "<a> is <phrase> <b>".
PHRASE = {
    "left": "to the left of",
    "right": "to the right of",
    "above": "above",
    "below": "below",
    "behind": "behind",
    "front": "in front of",
}
# Same-class collapse: relation -> stack kind and the phrase for "<n> <plural> <phrase>".
STACK_KIND = {"left": "h", "right": "h", "above": "v", "below": "v", "behind": "z", "front": "z"}
STACK_PHRASE = {"h": "side by side", "v": "one on top of the other", "z": "one in front of the other"}


@dataclass(frozen=True)
class SceneObject:
    uid: int  # index in the detector output, stable id within an image
    label: str
    box: tuple[float, float, float, float]  # x0, y0, x1, y1 in pixels
    area: float  # mask pixel count (ranking only)
    depth: float | None = None  # mean depth in metres over the mask
    score: float = 1.0


@dataclass(frozen=True)
class RelationParams:
    n_big_items: int = 4
    min_score: float = 0.6
    max_box_frac: float = 0.9  # the original comment says 80% but the code used 0.9; kept configurable
    depth_close: float = 3.8  # max |depth difference| for left/right/above/below
    depth_diff: float = 1.5  # min depth difference for behind/in front
    overlap: float = 0.325  # min normalised centre distance for left/right/above/below
    far: float = 3.2  # max normalised centre distance on the other axis
    container_iom: float = 0.8  # nested boxes (intersection over smaller >= this): no left/right

    @classmethod
    def from_config(cls, cfg: dict[str, Any] | None) -> RelationParams:
        cfg = dict(cfg or {})
        if "depth_diff" not in cfg and "depth_enough_difference" in cfg:
            cfg["depth_diff"] = cfg.pop("depth_enough_difference")
        known = {k: cfg[k] for k in cls.__dataclass_fields__ if k in cfg}
        return cls(**known)


class Relation(NamedTuple):
    subj: int
    rel: str
    obj: int


class Stack(NamedTuple):
    label: str
    kind: str  # 'h', 'v' or 'z'
    uids: tuple[int, ...]


@dataclass
class Scene:
    width: int
    height: int
    used: list[SceneObject]
    n_detected: int
    n_eligible: int
    dropped: list[tuple[int, str, str]] = field(default_factory=list)  # (uid, label, reason)
    relations: list[Relation] = field(default_factory=list)
    stacks: list[Stack] = field(default_factory=list)

    @property
    def n_used(self) -> int:
        return len(self.used)

    @property
    def solo(self) -> bool:
        return self.n_eligible == 1

    @property
    def complete(self) -> bool:
        """True when no detected object was dropped, so counts and class uniqueness are trustworthy."""
        return self.n_detected == self.n_used


def box_area(box: tuple[float, float, float, float]) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def box_iom(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    """Intersection area over the area of the smaller box (shared with subset.geometry_tags)."""
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    smaller = min(box_area(a), box_area(b))
    return iw * ih / smaller if iw > 0 and ih > 0 and smaller > 0 else 0.0


def select_objects(objs: list[SceneObject], width: int, height: int, p: RelationParams) -> Scene:
    """Apply the score filter, the big-box filter and the top-n-by-area cut. Records why objects were dropped."""
    dropped: list[tuple[int, str, str]] = []
    eligible: list[SceneObject] = []
    for o in objs:
        if o.score < p.min_score:
            dropped.append((o.uid, o.label, "low_score"))
        elif box_area(o.box) > p.max_box_frac * width * height:
            dropped.append((o.uid, o.label, "big_box"))
        else:
            eligible.append(o)
    eligible.sort(key=lambda o: (-o.area, o.uid))
    used = eligible[: p.n_big_items]
    dropped += [(o.uid, o.label, "not_top_n") for o in eligible[p.n_big_items :]]
    return Scene(width, height, used, len(objs), len(eligible), sorted(dropped))


def _geom(box: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return cx, cy, abs(box[2] - box[0]), abs(box[3] - box[1])


def _ratio(num: float, den: float) -> float:
    return num / den if den > 0 else float("inf")


def directed_relations(a: SceneObject, b: SceneObject, p: RelationParams) -> list[str]:
    """Relations that hold for the ordered pair as the rules state them: subset of {right, below, behind}.
    The inverse ones (left, above, front) are added by relations_of. Depth rules are skipped when depth is None."""
    ax, ay, aw, ah = _geom(a.box)
    bx, by, bw, bh = _geom(b.box)
    dx = _ratio(abs(ax - bx), aw + bw)
    dy = _ratio(abs(ay - by), ah + bh)
    have_depth = a.depth is not None and b.depth is not None
    dd = abs(a.depth - b.depth) if have_depth else 0.0
    depth_ok = (not have_depth) or dd < p.depth_close
    out = []
    if ax > bx and dx > p.overlap and dy < p.far and depth_ok and a.box[2] > b.box[2] and a.box[0] > b.box[0]:
        out.append("right")
    if ay > by and dy > p.overlap and dx < p.far and depth_ok and a.box[3] > b.box[3] and a.box[1] > b.box[1]:
        out.append("below")
    if have_depth and a.depth - b.depth > p.depth_diff and dx < p.far and dy < p.far:
        out.append("behind")
    return out


def relations_of(objs: list[SceneObject], p: RelationParams) -> list[Relation]:
    """All directed relations between distinct objects, both directions, sorted. Left/right is suppressed for
    nested boxes (container rule, class-agnostic); directed_relations itself is unchanged."""
    found: set[Relation] = set()
    for i, a in enumerate(objs):
        for j, b in enumerate(objs):
            if i == j:
                continue
            nested = box_iom(a.box, b.box) >= p.container_iom
            for rel in directed_relations(a, b, p):
                if nested and rel == "right":
                    continue
                found.add(Relation(a.uid, rel, b.uid))
                found.add(Relation(b.uid, INVERSE[rel], a.uid))
    return sorted(found, key=lambda r: (r.subj, r.obj, RELATIONS.index(r.rel)))


def same_class_stacks(objs: list[SceneObject], relations: list[Relation]) -> list[Stack]:
    """Connected components (size >= 2) of same-class objects linked by one stack kind (h, v or z)."""
    label = {o.uid: o.label for o in objs}
    edges: dict[tuple[str, str], list[tuple[int, int]]] = {}
    for r in relations:
        if label[r.subj] == label[r.obj] and r.subj < r.obj:
            edges.setdefault((label[r.subj], STACK_KIND[r.rel]), []).append((r.subj, r.obj))
    stacks = []
    for (lab, kind), pairs in sorted(edges.items()):
        parent: dict[int, int] = {}

        def find(x: int, parent: dict[int, int] = parent) -> int:
            parent.setdefault(x, x)
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for u, v in pairs:
            parent[find(u)] = find(v)
        groups: dict[int, list[int]] = {}
        for u in list(parent):
            groups.setdefault(find(u), []).append(u)
        for members in sorted(groups.values()):
            if len(members) >= 2:
                stacks.append(Stack(lab, kind, tuple(sorted(members))))
    return stacks


def build_scene(objs: list[SceneObject], width: int, height: int, p: RelationParams) -> Scene:
    scene = select_objects(objs, width, height, p)
    scene.relations = relations_of(scene.used, p)
    scene.stacks = same_class_stacks(scene.used, scene.relations)
    return scene


def scene_to_dict(scene: Scene) -> dict[str, Any]:
    return {
        "width": scene.width,
        "height": scene.height,
        "n_detected": scene.n_detected,
        "n_eligible": scene.n_eligible,
        "n_used": scene.n_used,
        "complete": scene.complete,
        "solo": scene.solo,
        "objects": [
            {
                "uid": o.uid,
                "label": o.label,
                "score": round(o.score, 4),
                "box": [round(v, 1) for v in o.box],
                "mask_area": o.area,
                "depth": None if o.depth is None else round(o.depth, 3),
            }
            for o in scene.used
        ],
        "dropped": [{"uid": u, "label": lab, "reason": why} for u, lab, why in scene.dropped],
        "relations": [[r.subj, r.rel, r.obj] for r in scene.relations],
        "stacks": [{"label": s.label, "kind": s.kind, "uids": list(s.uids)} for s in scene.stacks],
    }
