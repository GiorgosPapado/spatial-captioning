"""scripts/drop_report.py on synthetic raw records: reason counts, v3 sweep per n, selection rule, --limit, JSON.
Pure (no models, no data root). Run: pytest tests/test_drop_report.py"""

import importlib.util
import json
from pathlib import Path

from spcap.data.relations import RelationParams

_spec = importlib.util.spec_from_file_location(
    "drop_report", Path(__file__).resolve().parents[1] / "scripts" / "drop_report.py"
)
dr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dr)


def _o(uid, label, box, score=0.9):
    return {
        "uid": uid,
        "label": label,
        "box": list(box),
        "area": (box[2] - box[0]) * (box[3] - box[1]),
        "depth": 3.0,
        "score": score,
    }


def _write(raw_dir, name, objects):
    rec = {"raw_version": 1, "width": 1000, "height": 1000, "depth_stats": {}, "objects": objects, "image_bytes": 1}
    (raw_dir / f"{name}.json").write_text(json.dumps(rec), encoding="utf-8")


def _setup(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    base = [_o(0, "cup", (100, 100, 200, 200)), _o(1, "bowl", (500, 100, 600, 200))]
    _write(raw, "a", base)  # complete
    _write(raw, "b", [*base, _o(2, "chair", (0, 500, 50, 550), score=0.4)])  # other-class low_score
    _write(raw, "c", [*base, _o(2, "cup", (0, 500, 50, 550), score=0.4)])  # same-class low_score
    _write(raw, "d", [*base, _o(2, "chair", (0, 0, 990, 990))])  # other-class big_box
    _write(raw, "e", [_o(0, "cup", (0, 0, 50, 50), score=0.1)])  # nothing used: the only skipped image
    subset = tmp_path / "subset.json"
    images = [{"file_name": f"{n}.jpg"} for n in "abcde"] + [{"file_name": "missing.jpg"}]
    subset.write_text(json.dumps({"images": images}), encoding="utf-8")
    return raw, subset


def test_report_counts_reasons_and_only_zero_object_images_are_skipped(tmp_path):
    raw, subset = _setup(tmp_path)
    rep = dr.build_report(raw, subset, 10, RelationParams(), [4], 50)
    assert rep["n_images"] == 5 and rep["n_missing_raw"] == 1 and rep["images_with_any_drop"] == 4
    assert rep["reasons"]["low_score"] == {"objects": 3, "other_class": 2, "same_class": 1, "images": 3}
    assert rep["reasons"]["big_box"]["images"] == 1 and rep["reasons"]["not_top_n"]["images"] == 0
    (row,) = rep["sweep"]
    assert row["captioned"] == 4 and row["zero_object_residual"] == 1 and row["other_skipped"] == 0
    assert row["skip_rate"] == 0.2 and row["complete_share"] == 0.25  # only image a is complete
    assert rep["chosen_n"] == 4 and ("chair", 2) in [tuple(x) for x in rep["v2_skipped_top_dropped_classes"]]


def test_sweep_not_top_n_shrinks_with_n(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    _write(
        raw,
        "a",
        [
            _o(i, c, (i * 150, 0, i * 150 + 100 - i * 5, 100))
            for i, c in enumerate(["cup", "bowl", "dog", "bus", "cat", "bed"])
        ],
    )
    subset = tmp_path / "s.json"
    subset.write_text(json.dumps({"images": [{"file_name": "a.jpg"}]}), encoding="utf-8")
    rep = dr.build_report(raw, subset, 1, RelationParams(), [4, 5, 6], 50)
    assert [r["not_top_n_objects"] for r in rep["sweep"]] == [2, 1, 0]
    assert [r["complete_share"] for r in rep["sweep"]] == [0.0, 0.0, 1.0]


def test_choose_n_takes_the_smallest_passing_candidate_and_ignores_truncation_and_8():
    def row(n, trunc=0, p95=30, empty=0, other=0):
        return {
            "n_big_items": n,
            "captioned": 100,
            "truncated": trunc,
            "words_p95": p95,
            "budget_empty": empty,
            "other_skipped": other,
        }

    assert dr.choose_n([row(4, trunc=28, p95=47), row(5, trunc=129), row(6, trunc=179), row(8)]) == 4
    assert dr.choose_n([row(4, p95=51), row(5, p95=50), row(6)]) == 5
    assert dr.choose_n([row(4, empty=1), row(5, other=1), row(6)]) == 6
    assert dr.choose_n([row(4, empty=1), row(8)]) is None


def test_limit_takes_first_images_and_main_writes_json(tmp_path, capsys):
    raw, subset = _setup(tmp_path)
    assert dr.build_report(raw, subset, 2, RelationParams(), [4], 50)["n_images"] == 2
    out = tmp_path / "r.json"
    args = ["--raw-dir", str(raw), "--subset", str(subset), "--limit", "5", "--n-big-items", "4,5", "--out", str(out)]
    assert dr.main(args) == 0
    assert json.loads(out.read_text())["n_images"] == 5 and len(json.loads(out.read_text())["sweep"]) == 2
    assert "chosen n" in capsys.readouterr().out
