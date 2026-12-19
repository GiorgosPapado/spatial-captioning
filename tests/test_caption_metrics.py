import json
import math
from pathlib import Path

import pytest

from spcap.data.assemble import INDEX_HEADER
from spcap.data.captions import CAPTION_FORMAT
from spcap.data.relations import RULE_VERSION
from spcap.eval import baselines, evaluate, metrics
from spcap.eval.parse import parse_caption
from spcap.infer import Generation
from tiny_ved import write_records


def rec(i, caption, split="val", complete=True):
    name = f"COCO_{'train' if split == 'train' else 'val'}2014_{i:012d}.jpg"
    triples = [list(t) for t in parse_caption(caption).triples]
    return {
        "image_id": name[:-4], "coco_id": i, "image_file": name, "split": split, "language": "en",
        "rule_version": RULE_VERSION, "caption_format": CAPTION_FORMAT, "caption": caption, "triples": triples,
        "n_dropped": 0 if complete else 2, "complete": complete, "truncated": False, "n_sentences_dropped": 0,
    }  # fmt: skip


def counts_for(pred_text, ref_text):
    ref = parse_caption(ref_text)
    return metrics.image_counts(parse_caption(pred_text), [list(t) for t in ref.triples], ref)


KNOWN = [
    ("a cup is to the left of a bowl.", "a cup is to the left of and above a bowl."),
    ("a cup is to the left of a bowl.", "a cup is to the right of a bowl."),
    ("a dog is behind a chair. a chair is behind a dog.", "a dog is behind a chair."),
]


def test_known_answer_per_relation_macro_and_micro():
    total = metrics.sum_counts(counts_for(p, r) for p, r in KNOWN)
    m = metrics.summarise(total)
    # left: tp1 fp1 -> P .5 R 1; right: only a miss; above: only a miss; behind: tp1 fp1 -> P .5 R 1; below/front absent
    assert (m["rel/left/precision"], m["rel/left/recall"]) == (0.5, 1.0)
    assert m["rel/left/f1"] == pytest.approx(2 / 3)
    assert (m["rel/right/precision"], m["rel/right/recall"], m["rel/right/f1"]) == (0.0, 0.0, 0.0)
    assert m["rel/above/recall"] == 0.0 and m["rel/above/support"] == 1.0
    assert (m["rel/behind/precision"], m["rel/behind/recall"]) == (0.5, 1.0)
    assert m["macro/n_relations"] == 4.0  # below and front have no reference support
    assert m["macro/precision"] == pytest.approx(0.25) and m["macro/recall"] == pytest.approx(0.5)
    assert m["macro/f1"] == pytest.approx(1 / 3)
    assert (m["micro/precision"], m["micro/recall"], m["micro/f1"]) == (0.5, 0.5, 0.5)  # tp2 fp2 fn2


def test_stack_and_object_counts():
    c = counts_for("cups one on top of the other. a cup is above a chair.", "cups side by side.")
    assert c["stack/h"] == [0, 0, 1] and c["stack/v"] == [0, 1, 0] and c["stack/micro"] == [0, 1, 1]
    assert c["objects"] == [1, 1, 0]  # pred mentions cup and chair, the reference only cup
    m = metrics.summarise(c)
    assert m["stack/micro/precision"] == 0.0 and m["objects/precision"] == 0.5 and m["objects/recall"] == 1.0


def test_unparsable_prediction_scores_zero_not_an_error():
    c = counts_for("gibberish.", "a cup is above a bowl.")
    assert c["micro"] == [0, 0, 1]


def test_bootstrap_is_deterministic_for_a_seed_and_collapses_on_identical_images():
    per_image = [counts_for(p, r) for p, r in KNOWN] * 5
    a, b = metrics.bootstrap_ci(per_image, seed=1, n_boot=200), metrics.bootstrap_ci(per_image, seed=1, n_boot=200)
    assert a == b and a != metrics.bootstrap_ci(per_image, seed=2, n_boot=200)
    assert all(lo <= hi for lo, hi in a.values()) and "macro/f1" in a and "rel/left/support" not in a
    same = [counts_for(*KNOWN[0])] * 6
    ci = metrics.bootstrap_ci(same, seed=3, n_boot=50)
    assert ci["rel/left/f1"] == (1.0, 1.0)


def test_bootstrap_interval_contains_the_point_estimate_here():
    per_image = [counts_for(p, r) for p, r in KNOWN] * 10
    point = metrics.summarise(metrics.sum_counts(per_image))["macro/f1"]
    lo, hi = metrics.bootstrap_ci(per_image, seed=0, n_boot=300)["macro/f1"]
    assert lo <= point <= hi and metrics.bootstrap_ci([], seed=0) == {}


def test_bleu_known_answers():
    assert metrics.bleu(["the cat sat on the mat"], ["the cat sat on the mat"])["bleu4"] == pytest.approx(1.0)
    got = metrics.bleu(["a b c d e"], ["a b c d f"])["bleu4"]
    assert got == pytest.approx(0.2**0.25)  # precisions 4/5, 3/4, 2/3, 1/2, no brevity penalty
    assert metrics.bleu(["a b"], ["c d e f"])["bleu4"] == 0.0
    short = metrics.bleu(["a b c d"], ["a b c d e f"])["bleu4"]
    assert short == pytest.approx(math.exp(1 - 6 / 4))  # all precisions 1, brevity penalty only
    with pytest.raises(ValueError):
        metrics.bleu(["a"], [])


# baselines --------------------------------------------------------------------------------------------------------
TRAIN = [
    rec(1, "a cup is above a bowl.", "train"),
    rec(2, "a cup is above a bowl.", "train"),
    rec(3, "a cup is to the left of a bowl.", "train"),
    rec(4, "a chair is behind a dog.", "train"),
]


def test_b0_is_the_most_frequent_train_caption_with_alphabetical_ties():
    assert baselines.fit_b0(TRAIN) == "a cup is above a bowl."
    tie = [rec(1, "a cup is above a bowl.", "train"), rec(2, "a bowl is above a cup.", "train")]
    assert baselines.fit_b0(tie) == "a bowl is above a cup."


def test_b1_predicts_the_top_train_triple_for_each_pair_present():
    prior = baselines.PairPrior().fit(TRAIN)
    assert prior.predict({"bowl", "cup"}) == [("cup", "above", "bowl")]
    assert prior.predict({"cup", "dog"}) == []  # never seen together
    assert prior.predict({"cup", "bowl", "chair", "dog"}) == [("cup", "above", "bowl"), ("chair", "behind", "dog")]
    text = baselines.triples_to_text([("cup", "above", "bowl"), ("chair", "behind", "dog")])
    assert text == "a cup is above a bowl. a chair is behind a dog."


def test_baselines_refuse_anything_but_train_records():
    for bad in ("val", "test", None):
        rows = [*TRAIN, rec(9, "a cup is above a bowl.", "val") | {"split": bad}]
        with pytest.raises(ValueError, match="train"):
            baselines.fit_b0(rows)
        with pytest.raises(ValueError, match="train"):
            baselines.PairPrior().fit(rows)
    with pytest.raises(ValueError):
        baselines.fit_b0([])


# evaluate ---------------------------------------------------------------------------------------------------------
class FakeCaptioner:
    max_new_tokens, num_beams, device, precision = 40, 1, "cpu", "fp32"

    def __init__(self, texts):
        self.texts, self.calls = texts, 0

    def generation_config(self):
        return {"max_length": 20, "num_beams": 1}

    def generate_batched(self, paths, batch_size=8):
        self.calls += 1
        assert all(p.is_file() for p in paths)
        return [Generation(t, t.endswith("cut"), 5) for t in self.texts[: len(paths)]]


def make_split(root: Path, split: str, rows: list[dict]):
    data, images = root / f"{split}_data", root / f"{split}_images"
    data.mkdir(parents=True), images.mkdir(parents=True)
    write_records(data, split, rows)
    for r in rows:
        (images / r["image_file"]).write_bytes(b"x")
    return data, images


def eval_setup(tmp_path, split="val"):
    train_dir, _ = make_split(tmp_path, "train", TRAIN)
    rows = [rec(10 + i, c, split) for i, c in enumerate(["a cup is above a bowl.", "cups side by side."])]
    data, images = make_split(tmp_path, split, rows)
    manifest = tmp_path / "test_manifest.json"
    ids = [{"image_id": r["coco_id"], "file_name": r["image_file"]} for r in (rows if split == "test" else [])]
    ids = ids or [{"image_id": 999, "file_name": "COCO_val2014_000000000999.jpg"}]
    manifest.write_text(json.dumps({"images": ids, "meta": {}}), encoding="utf-8")
    return train_dir, data, images, manifest


def run(tmp_path, split="val", allow_test=False, texts=None, **kw):
    train_dir, data, images, manifest = eval_setup(tmp_path, split)
    (tmp_path / "ckpt").mkdir(exist_ok=True)
    (tmp_path / "ckpt" / "model.safetensors").write_bytes(b"weights")
    cfg = {"seed": 7, "model": {"encoder": "e", "decoder": "d", "max_caption_words": 50}}
    excl = (
        tmp_path / "exclude.json"
    )  # test scoring now requires the dedup list; an empty one keeps these tests on topic
    import hashlib

    meta = {
        "version": "phash64-v1",
        "input_sha256": {"test": hashlib.sha256(manifest.read_bytes()).hexdigest()},
        "n_images": {"test": len(json.loads(manifest.read_text(encoding="utf-8"))["images"])},
    }
    excl.write_text(json.dumps({"meta": meta, "exclude": []}), encoding="utf-8")
    kw.setdefault("exclusions", excl)
    return evaluate.run_evaluation(
        cfg, captioner=FakeCaptioner(texts or ["a cup is above a bowl.", "cups side by side. a cup is cut"]),
        checkpoint=tmp_path / "ckpt", data_dir=data, images_dir=images, train_dir=train_dir, split=split,
        allow_test=allow_test, test_manifest=manifest, out=tmp_path / "out" / "report.json", n_boot=20, effort="medium",
        **kw,
    )  # fmt: skip


def test_report_has_provenance_counts_and_all_three_systems(tmp_path):
    report = run(tmp_path)
    on_disk = json.loads((tmp_path / "out" / "report.json").read_text(encoding="utf-8"))
    assert on_disk["split"] == "val" and on_disk["n_images"] == 2 and on_disk["effort"] == "medium"
    assert on_disk["rule_version"] == RULE_VERSION and on_disk["caption_format"] == CAPTION_FORMAT
    assert on_disk["seed"] == 7 and len(on_disk["data_sha256"]) == 64 and on_disk["n_unparsable"] == 1
    assert on_disk["n_truncated"] == 1 and on_disk["decode"]["max_new_tokens"] == 40
    assert on_disk["model_pins"]["encoder"]["id"] == "e" and "label_note" in on_disk
    assert set(on_disk["systems"]) == {"model", "b0_most_frequent_caption", "b1_class_pair_prior"}
    assert report["systems"]["model"]["metrics"]["rel/above/f1"] == 1.0
    assert on_disk["systems"]["b0_most_frequent_caption"]["caption"] == "a cup is above a bowl."
    assert on_disk["systems"]["model"]["ci95"]["macro/f1"]
    assert on_disk["decode"]["precision"] == "fp32" and on_disk["decode"]["generation_config"]["num_beams"] == 1
    assert on_disk["limit"] is None and len(on_disk["checkpoint_weights_sha256"]) == 64
    assert set(on_disk["headline"]) == set(metrics.HEADLINE)  # macro and micro are co-primary
    assert set(on_disk["paired_difference"]) == {"model-b1_class_pair_prior", "model-b0_most_frequent_caption"}
    assert on_disk["systems"]["b1_class_pair_prior"]["not_comparable"] == ["objects", "stack"]
    assert "prior shift" not in on_disk["split_note"] and "rebalanced" in on_disk["split_note"]
    assert on_disk["train_data_matches_run"] is None  # no run manifest next to this checkpoint


def test_report_flags_a_train_data_fingerprint_that_differs_from_the_runs(tmp_path):
    fake = {"metrics": {"data_fingerprints": {"train": {"manifest_sha256": "x", "captions_sha256": "y"}}}}
    for name, allow in (("strict", False), ("lenient", True)):
        root = tmp_path / name
        root.mkdir()
        (root / "train.manifest.json").write_text(json.dumps(fake), encoding="utf-8")  # next to <root>/ckpt
        if not allow:
            with pytest.raises(ValueError, match="allow-train-data-mismatch"):
                run(root)
        else:
            report = run(root, allow_train_data_mismatch=True)
            assert report["train_data_matches_run"] is False
            assert report["run_train_data_fingerprint"]["manifest_sha256"] == "x"


def test_matching_train_fingerprint_is_recorded_as_a_match(tmp_path):
    from spcap.training.data import data_fingerprint

    train_dir, _ = make_split(tmp_path / "pre", "train", TRAIN)
    fp = data_fingerprint(train_dir)
    assert evaluate.check_run_data(tmp_path / "pre" / "ckpt", fp)["train_data_matches_run"] is None  # no manifest
    (tmp_path / "pre" / "train.manifest.json").write_text(
        json.dumps({"metrics": {"data_fingerprints": {"train": fp}}}), encoding="utf-8"
    )
    assert evaluate.check_run_data(tmp_path / "pre" / "ckpt", fp)["train_data_matches_run"] is True


def test_baselines_are_fitted_on_train_records_only(tmp_path, monkeypatch):
    seen = []
    real = baselines.require_train
    monkeypatch.setattr(baselines, "require_train", lambda rows: (seen.append({r["split"] for r in rows}), real(rows)))
    run(tmp_path)
    assert seen and all(s == {"train"} for s in seen)


def test_train_dir_that_holds_val_or_test_records_is_refused(tmp_path):
    train_dir, data, images, manifest = eval_setup(tmp_path)
    (tmp_path / "model.safetensors").write_bytes(b"weights")
    with pytest.raises(ValueError, match="config.split"):  # the val dir given as --train-data
        evaluate.run_evaluation(
            {"seed": 1}, captioner=FakeCaptioner([]), checkpoint=tmp_path, data_dir=data, images_dir=images,
            train_dir=data, out=tmp_path / "r.json", test_manifest=manifest,
        )  # fmt: skip


def test_test_split_needs_the_explicit_flag_and_is_logged_loudly(tmp_path, caplog):
    with pytest.raises(ValueError, match="--allow-test"):
        run(tmp_path, split="test", allow_test=False)
    assert not (tmp_path / "out" / "report.json").exists()  # nothing was scored or written without the flag
    with caplog.at_level("WARNING"):
        report = run(tmp_path / "ok", split="test", allow_test=True)
    assert report["split"] == "test" and "SCORING THE TEST SPLIT" in caplog.text
    assert len(report["test_manifest_sha256"]) == 64 and report["test_manifest_evidence"]["n_images"] == 2


@pytest.mark.parametrize("bad", [None, "", "dev", "train", 3])
def test_null_unknown_and_train_splits_are_refused(bad):
    with pytest.raises(ValueError):
        evaluate.check_split(bad, allow_test=True)


def test_records_with_a_null_or_other_split_are_refused(tmp_path):
    for i, bad in enumerate((None, "train", "test")):
        d = tmp_path / str(i)
        d.mkdir()
        write_records(d, "val", [rec(1, "a cup is above a bowl.") | {"split": bad}])
        with pytest.raises(ValueError, match="split"):
            evaluate.read_eval_records(d, "val")
    d = tmp_path / "m"
    d.mkdir()
    write_records(d, None, [rec(1, "a cup is above a bowl.")])
    with pytest.raises(ValueError, match="config.split"):
        evaluate.read_eval_records(d, "val")


def test_test_records_must_be_in_the_test_manifest_and_val_must_not(tmp_path):
    train_dir, data, images, manifest = eval_setup(tmp_path / "t", "test")
    manifest.write_text(json.dumps({"images": [], "meta": {}}), encoding="utf-8")
    with pytest.raises(ValueError, match="2 extra, e.g. ids \\[10, 11\\]"):
        evaluate.check_test_manifest(manifest, evaluate.read_eval_records(data, "test"), "test")
    with pytest.raises(ValueError, match="not found"):
        evaluate.check_test_manifest(tmp_path / "missing.json", evaluate.read_eval_records(data, "test"), "test")
    _, vdata, _, vman = eval_setup(tmp_path / "v", "val")
    vman.write_text(
        json.dumps({"images": [{"image_id": 10, "file_name": "x.jpg"}], "meta": {}}), encoding="utf-8"
    )  # a val image id sits in the test manifest
    with pytest.raises(AssertionError):
        evaluate.check_test_manifest(vman, evaluate.read_eval_records(vdata, "val"), "val")


def test_a_reference_that_does_not_parse_back_to_its_triples_is_a_data_bug(tmp_path):
    bad = rec(1, "a cup is above a bowl.") | {"triples": [["cup", "left", "bowl"]]}
    with pytest.raises(ValueError, match="data bug"):
        evaluate.evaluate_records([bad], [Generation("x", False, 1)], TRAIN, seed=1, n_boot=2)


def test_a_repetition_loop_is_not_precision_one():
    loop = " ".join(["a cup is above a bowl."] * 5)
    c = counts_for(loop, "a cup is above a bowl.")
    assert c["micro"] == [1, 4, 0] and c["rel/above"] == [1, 4, 0]  # one hit, four copies are false positives
    m = metrics.summarise(c)
    assert m["micro/precision"] == 0.2 and m["micro/recall"] == 1.0 and m["macro/precision"] == 0.2
    assert counts_for("a cup is above a bowl.", "a cup is above a bowl.")["micro"] == [1, 0, 0]
    # a reference that states the triple twice cannot happen (generator dedupes), but the multiset rule is symmetric
    ref = parse_caption("a cup is above a bowl.")
    assert metrics.image_counts(parse_caption(loop), [["cup", "above", "bowl"]] * 2, ref)["micro"] == [2, 3, 0]


def test_duplicates_are_reported_in_the_system_scores():
    loop = "a cup is above a bowl. a cup is above a bowl. a cup is above a bowl."
    records = [rec(10, "a cup is above a bowl."), rec(11, "a cup is above a bowl.")]
    systems = evaluate.evaluate_records(records, [Generation(loop, False, 9), Generation(records[1]["caption"], False, 3)],
                                        TRAIN, seed=1, n_boot=5)  # fmt: skip
    model = systems["model"]
    assert model["n_duplicate_triples"] == 2 and model["n_duplicate_images"] == 1
    assert model["metrics"]["micro/precision"] == pytest.approx(2 / 4)
    assert systems["b0_most_frequent_caption"]["n_duplicate_triples"] == 0


def test_paired_bootstrap_shares_resamples_and_is_deterministic():
    a = [counts_for(p, r) for p, r in KNOWN] * 6
    b = [counts_for("gibberish.", r) for _, r in KNOWN] * 6
    cis, paired = metrics.bootstrap_systems({"a": a, "b": b}, seed=4, n_boot=100, pairs=[("a", "b")])
    again = metrics.bootstrap_systems({"a": a, "b": b}, seed=4, n_boot=100, pairs=[("a", "b")])
    assert (cis, paired) == again and set(paired["a-b"]) == set(metrics.HEADLINE)
    lo, hi = paired["a-b"]["micro/f1"]
    assert 0 < lo <= hi  # b never scores, so a - b is its own f1 under the same resamples
    assert cis["a"]["micro/f1"] == metrics.bootstrap_ci(a, seed=4, n_boot=100)["micro/f1"]  # same draws as alone
    same_a = metrics.bootstrap_systems({"a": a, "b": a}, seed=4, n_boot=50, pairs=[("a", "b")])[1]
    assert all(iv == (0.0, 0.0) for iv in same_a["a-b"].values())  # identical systems: exactly zero difference
    with pytest.raises(ValueError):
        metrics.bootstrap_systems({"a": a, "b": b[:3]}, seed=1)


def test_report_has_paired_differences_with_diff_and_interval(tmp_path):
    report = run(tmp_path)
    d = report["paired_difference"]["model-b0_most_frequent_caption"]["micro/f1"]
    m = report["systems"]
    assert d["diff"] == pytest.approx(
        m["model"]["metrics"]["micro/f1"] - m["b0_most_frequent_caption"]["metrics"]["micro/f1"]
    )
    assert len(d["ci95"]) == 2


def test_test_split_refuses_limit_and_requires_the_exact_manifest_set(tmp_path):
    with pytest.raises(ValueError, match="--limit is not allowed"):
        run(tmp_path / "a", split="test", allow_test=True, limit=1)
    report = run(tmp_path / "b", split="test", allow_test=True)
    ev = report["test_manifest_evidence"]
    assert ev["n_images"] == 2 and len(ev["ids_sha256"]) == 64 and report["limit"] is None
    train_dir, data, images, manifest = eval_setup(tmp_path / "c", "test")
    records = evaluate.read_eval_records(data, "test")
    entries = json.loads(manifest.read_text(encoding="utf-8"))["images"]
    ghost = {"image_id": 77, "file_name": "COCO_val2014_000000000077.jpg"}
    manifest.write_text(json.dumps({"images": [*entries, ghost], "meta": {}}), encoding="utf-8")
    with pytest.raises(ValueError, match=r"1 missing, e.g. ids \[77\]; 0 extra"):
        evaluate.check_test_manifest(manifest, records, "test")
    manifest.write_text(json.dumps({"images": entries[:1], "meta": {}}), encoding="utf-8")
    with pytest.raises(ValueError, match=r"0 missing.*1 extra, e.g. ids \[11\]"):
        evaluate.check_test_manifest(manifest, records, "test")
    with pytest.raises(ValueError, match="2 records, 1 manifest"):
        evaluate.check_test_manifest(manifest, records, "test")


def _manifest_with_ghost(tmp_path):
    _, data, _, manifest = eval_setup(tmp_path, "test")
    records = evaluate.read_eval_records(data, "test")
    entries = json.loads(manifest.read_text(encoding="utf-8"))["images"]
    ghost = {"image_id": 77, "file_name": "COCO_val2014_000000000077.jpg"}
    manifest.write_text(json.dumps({"images": [*entries, ghost], "meta": {}}), encoding="utf-8")
    return manifest, records, data


def _write_meta_index(data, rows):
    lines = [",".join(INDEX_HEADER)] + [f"{i},3,0,0,0,0,0,1,{n}" for i, n in rows]
    (data / "meta_index.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_a_manifest_image_with_n_samples_zero_in_meta_index_may_be_missing(tmp_path):
    manifest, records, data = _manifest_with_ghost(tmp_path)
    _write_meta_index(data, [("COCO_val2014_000000000077", 0), (records[0]["image_id"], 1)])
    ev = evaluate.check_test_manifest(manifest, records, "test", None, data)
    assert ev["n_images"] == 3 and ev["n_scored"] == 2
    assert ev["n_skipped_no_sample"] == 1 and ev["skipped_ids"] == [77] and len(ev["ids_sha256"]) == 64


def test_a_missing_image_not_in_meta_index_or_with_samples_still_raises(tmp_path):
    manifest, records, data = _manifest_with_ghost(tmp_path)
    _write_meta_index(data, [("COCO_val2014_000000000555", 0)])  # some other image
    with pytest.raises(ValueError, match=r"1 missing, e.g. ids \[77\]"):
        evaluate.check_test_manifest(manifest, records, "test", None, data)
    _write_meta_index(data, [("COCO_val2014_000000000077", 2)])  # listed, but it has samples
    with pytest.raises(ValueError, match=r"1 missing, e.g. ids \[77\]"):
        evaluate.check_test_manifest(manifest, records, "test", None, data)


def test_a_missing_image_without_meta_index_raises(tmp_path):
    manifest, records, data = _manifest_with_ghost(tmp_path)
    with pytest.raises(ValueError, match=r"1 missing, e.g. ids \[77\]"):
        evaluate.check_test_manifest(manifest, records, "test", None, data)


def test_an_extra_record_still_raises_even_with_a_skippable_image(tmp_path):
    manifest, records, data = _manifest_with_ghost(tmp_path)
    _write_meta_index(data, [("COCO_val2014_000000000077", 0)])
    entries = json.loads(manifest.read_text(encoding="utf-8"))["images"]
    manifest.write_text(json.dumps({"images": [entries[0], entries[-1]], "meta": {}}), encoding="utf-8")
    with pytest.raises(ValueError, match=r"1 extra, e.g. ids \[11\]"):
        evaluate.check_test_manifest(manifest, records, "test", None, data)


def test_cli_refuses_limit_with_the_test_split(tmp_path):
    from spcap.cli import main

    argv = ["evaluate", "--checkpoint", str(tmp_path), "--data", "d", "--images", "i", "--train-data", "t"]
    with pytest.raises(ValueError, match="--limit is not allowed"):
        main([*argv, "--out", str(tmp_path / "r.json"), "--split", "test", "--allow-test", "--limit", "5"])


def test_missing_checkpoint_weights_fail_before_anything_is_generated(tmp_path):
    train_dir, data, images, manifest = eval_setup(tmp_path)
    cap = FakeCaptioner(["x"])
    with pytest.raises(FileNotFoundError, match="model.safetensors"):
        evaluate.run_evaluation(
            {"seed": 1}, captioner=cap, checkpoint=tmp_path / "ckpt", data_dir=data, images_dir=images,
            train_dir=train_dir, out=tmp_path / "r.json", test_manifest=manifest,
        )  # fmt: skip
    assert cap.calls == 0


def test_by_completeness_splits_the_images_and_counts_add_up():
    texts = ["a cup is above a bowl.", "a cup is below a bowl.", "a cup is above a bowl."]
    records = [
        rec(1, "a cup is above a bowl.", complete=True),
        rec(2, "a cup is above a bowl.", complete=False),
        rec(3, "a cup is above a bowl.", complete=False),
    ]
    gens = [Generation(t, False, 5) for t in texts]
    systems = evaluate.evaluate_records(records, gens, TRAIN, seed=3, n_boot=20)
    for name in ("model", "b0_most_frequent_caption", "b1_class_pair_prior"):
        part = systems[name]["by_completeness"]
        assert part["complete"]["n_images"] == 1 and part["incomplete"]["n_images"] == 2
        assert part["complete"]["n_images"] + part["incomplete"]["n_images"] == len(records)
    model = systems["model"]["by_completeness"]
    assert model["complete"]["metrics"]["rel/above/f1"] == 1.0
    assert model["incomplete"]["metrics"]["rel/above/recall"] == 0.5  # one of two incomplete images is right
    assert model["incomplete"]["ci95"]  # bootstrapped on the subset
    assert (
        systems["model"]["by_completeness"]
        == evaluate.evaluate_records(records, gens, TRAIN, seed=3, n_boot=20)["model"]["by_completeness"]
    )  # same seed, same intervals


@pytest.mark.parametrize("bad", [{"complete": None}, {"complete": 1}, {"n_dropped": None}, {"n_dropped": True}])
def test_eval_refuses_v3_records_without_valid_completeness_fields(tmp_path, bad):
    row = rec(1, "a cup is above a bowl.") | bad
    write_records(tmp_path, "val", [row])
    with pytest.raises(ValueError, match="complete"):
        evaluate.read_eval_records(tmp_path, "val")


def test_eval_refuses_records_missing_the_completeness_keys(tmp_path):
    row = {k: v for k, v in rec(1, "a cup is above a bowl.").items() if k not in ("complete", "n_dropped")}
    write_records(tmp_path, "val", [row])
    with pytest.raises(ValueError, match="complete"):
        evaluate.read_eval_records(tmp_path, "val")


def test_eval_refuses_v2_records(tmp_path):
    write_records(tmp_path, "val", [rec(1, "a cup is above a bowl.") | {"rule_version": "v2", "caption_format": "v2"}])
    with pytest.raises(ValueError, match="differ from"):
        evaluate.read_eval_records(tmp_path, "val")


def test_by_completeness_with_an_empty_part_when_all_records_are_complete():
    records = [rec(1, "a cup is above a bowl."), rec(2, "a cup is above a bowl.")]
    gens = [Generation("a cup is above a bowl.", False, 5)] * 2
    part = evaluate.evaluate_records(records, gens, TRAIN, seed=3, n_boot=20)["model"]["by_completeness"]
    assert part["complete"]["n_images"] == 2 and part["incomplete"]["n_images"] == 0
    assert not any(part["incomplete"]["ci95"].values())


@pytest.mark.parametrize(
    "bad", [{"complete": True, "n_dropped": 2}, {"complete": False, "n_dropped": 0}, {"n_detected": 5, "n_used": 4}]
)
def test_eval_refuses_inconsistent_completeness(tmp_path, bad):
    write_records(tmp_path, "val", [rec(1, "a cup is above a bowl.") | bad])
    with pytest.raises(ValueError, match="complete|n_dropped"):
        evaluate.read_eval_records(tmp_path, "val")


def test_eval_accepts_consistent_detected_used_counts(tmp_path):
    row = rec(1, "a cup is above a bowl.", complete=False) | {"n_detected": 5, "n_used": 3}
    write_records(tmp_path, "val", [row])
    assert len(evaluate.read_eval_records(tmp_path, "val")) == 1


@pytest.mark.parametrize("key", ["rule_version", "caption_format"])
def test_eval_refuses_a_checkpoint_trained_under_other_label_versions(tmp_path, key):
    (tmp_path / "train.manifest.json").write_text(json.dumps({"config": {key: "v2"}}), encoding="utf-8")
    with pytest.raises(ValueError, match=key):
        evaluate.check_run_versions(tmp_path / "ckpt")
    (tmp_path / "train.manifest.json").write_text(
        json.dumps({"config": {"rule_version": RULE_VERSION}, "metrics": {"caption_format": CAPTION_FORMAT}}),
        encoding="utf-8",
    )
    evaluate.check_run_versions(tmp_path / "ckpt")  # current versions pass
    evaluate.check_run_versions(tmp_path / "other" / "ckpt")  # no manifest: nothing to compare
