"""Caption text from a Scene (format v3: lowercase, one sentence per class pair, word budget, non-exhaustive).

  different classes        'a cup is to the right of a bowl.' one sentence per unordered CLASS pair; the subject is
                           the class whose largest instance (mask area) is smaller (ties by name); relations are
                           the union over all instance pairs: 'a cup is to the left of and above a bowl.'
                           An axis stated in both directions across instances is dropped (_class_pair_sentences).
  same class (collapsed)   'cups side by side', 'people one in front of the other' (no count: existential)
  fallback                 no relation or stack sentence: 'there is a cup. there is a bowl.' per distinct used name,
                           largest first (one used object: 'there is a cup.')
Sentences are ordered by anchor class largest area (desc), anchor name, subject name. Identical sentences are merged.
Captions are non-exhaustive: they describe the used objects only (up to n_big_items); other objects may exist.
Every sentence is existential or relates used objects, so a hidden object (any drop reason) cannot make one false.
Scenes with dropped objects are captioned too; `complete` and `n_dropped` go on the record. Only a scene with no
used object yields no caption. `max_words` drops whole trailing sentences, never part of one. Pure functions."""

from __future__ import annotations

from .relations import INVERSE, PHRASE, RELATIONS, STACK_PHRASE, Scene
from .text import display_name, plural, with_article

CAPTION_FORMAT = "v3"  # v2: counted stacks, complete-scene gate. v3: bare-plural stacks, existential fallback

Triple = tuple[str, str, str]  # (subject display name, relation, object display name)
Item = tuple[str, list[Triple]]  # (sentence without final period, triples stated in it)


def _class_pair_sentences(scene: Scene, name: dict[int, str]) -> list[Item]:
    """One sentence per unordered CLASS pair (not per object pair), so a second instance cannot add a reversed
    or duplicate sentence. Subject class = the class whose largest instance is smaller (ties by name); anchor
    classes are ordered by their largest instance (desc), then name. Relations are the union over all instance
    pairs. A union holding both directions of an axis (above+below, left+right, behind+front) arises from
    different instance pairs and would read as a contradiction, so that whole axis is dropped (both sides stay
    true as existential facts but are not stated); a class pair left with no relation gets no sentence."""
    top: dict[str, float] = {}
    for o in scene.used:
        top[name[o.uid]] = max(top.get(name[o.uid], 0.0), o.area)
    rels: dict[tuple[str, str], set[str]] = {}  # (subject class, anchor class) -> relations
    for r in scene.relations:
        s, a = name[r.subj], name[r.obj]
        if s != a and (top[s], s) < (top[a], a):
            rels.setdefault((s, a), set()).add(r.rel)
    items: list[Item] = []
    for s, a in sorted(rels, key=lambda p: (-top[p[1]], p[1], p[0])):
        kept = sorted((r for r in rels[(s, a)] if INVERSE[r] not in rels[(s, a)]), key=RELATIONS.index)
        if kept:
            phrases = " and ".join(PHRASE[r] for r in kept)
            items.append((f"{with_article(s)} is {phrases} {with_article(a)}", [(s, r, a) for r in kept]))
    return items


def caption_items(scene: Scene) -> list[Item]:
    name = {o.uid: display_name(o.label) for o in scene.used}
    items = _class_pair_sentences(scene, name)
    for s in scene.stacks:
        items.append((f"{plural(display_name(s.label))} {STACK_PHRASE[s.kind]}", []))
    if not items:  # existential fallback: one sentence per distinct used name, largest object first
        for o in sorted(scene.used, key=lambda o: (-o.area, o.uid)):
            items.append((f"there is {with_article(name[o.uid])}", []))
    merged: dict[str, list[Triple]] = {}
    for sentence, triples in items:
        merged.setdefault(sentence, triples)
    return list(merged.items())


def apply_budget(items: list[Item], max_words: int | None) -> tuple[list[Item], int]:
    """Keep the longest prefix of whole sentences within max_words. Returns (kept, number dropped)."""
    if max_words is None:
        return items, 0
    kept: list[Item] = []
    total = 0
    for sentence, triples in items:
        total += len(sentence.split())
        if total > max_words:
            break
        kept.append((sentence, triples))
    return kept, len(items) - len(kept)


def caption_sentences(scene: Scene) -> list[str]:
    return [s for s, _ in caption_items(scene)]


def _text(items: list[Item]) -> str:
    return ". ".join(s for s, _ in items) + "." if items else ""


def caption_text(scene: Scene) -> str:
    return _text(caption_items(scene))


def emit_caption(scene: Scene, image_id: str, seed: int, max_words: int | None = None) -> list[dict]:
    """assemble() hook: at most one sample per image; none for a scene without used objects. seed is unused.
    `triples` are exactly the relations stated in the emitted text (display names)."""
    items = caption_items(scene)
    kept, dropped = apply_budget(items, max_words)
    if not kept:
        # nothing fits the budget: no sample, but not silent (assemble counts it as stats["budget_empty"])
        return [{"image_id": image_id, "budget_empty": True}] if items else []
    return [
        {
            "image_id": image_id,
            "caption": _text(kept),
            "n_detected": scene.n_detected,
            "n_used": scene.n_used,
            "n_dropped": len(scene.dropped),
            "complete": scene.complete,
            "triples": [list(t) for _, ts in kept for t in ts],
            "truncated": dropped > 0,
            "n_sentences_dropped": dropped,
        }
    ]
