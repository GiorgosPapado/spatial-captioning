"""Small English helpers (display names, articles, plurals, number words). No third-party dependency.

The original pipeline used the `inflect` package; COCO has only ~80 class names, so a short exception table plus
suffix rules is enough and keeps the unit tests free of extra installs."""
from __future__ import annotations

# COCO class name -> display name used in sentences (singular).
DISPLAY = {"skis": "ski", "scissors": "pair of scissors"}
PLURAL_EXCEPTIONS = {
    "person": "people", "mouse": "mice", "knife": "knives", "sheep": "sheep", "broccoli": "broccoli",
    "ski": "skis", "pair of scissors": "pairs of scissors", "wine glass": "wine glasses",
    "sandwich": "sandwiches", "hair drier": "hair driers", "bus": "buses", "couch": "couches", "bench": "benches",
    "toothbrush": "toothbrushes", "potted plant": "potted plants", "dining table": "dining tables",
}
NUMBER_WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]
VOWELS = "aeiou"


def display_name(label: str) -> str:
    return DISPLAY.get(label.lower(), label.lower())


def article(name: str) -> str:
    """'an' before a vowel letter, else 'a' (the original rule, letter based)."""
    return "an" if name[:1].lower() in VOWELS else "a"


def with_article(name: str) -> str:
    return f"{article(name)} {name}"


def plural(name: str) -> str:
    if name in PLURAL_EXCEPTIONS:
        return PLURAL_EXCEPTIONS[name]
    if name.endswith(("s", "x", "z", "ch", "sh")):
        return name + "es"
    if name.endswith("y") and name[-2:-1] not in VOWELS and len(name) > 1:
        return name[:-1] + "ies"
    return name + "s"


def number_word(n: int) -> str:
    return NUMBER_WORDS[n] if 0 <= n < len(NUMBER_WORDS) else str(n)
