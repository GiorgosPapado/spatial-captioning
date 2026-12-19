"""Training data: record validation (split policy, contract), label construction (pad -> -100, first eos kept),
dynamic padding, truncation refusal, deterministic batching. The pure checks run without torch; collation needs it."""

import json

import pytest

from spcap.data.captions import CAPTION_FORMAT
from spcap.data.relations import RULE_VERSION
from spcap.training import data


def _rec(i, split="train", **over):
    rec = {
        "image_id": f"img{i}",
        "coco_id": i,
        "image_file": f"f{i}.jpg",
        "split": split,
        "language": "en",
        "rule_version": RULE_VERSION,
        "caption_format": CAPTION_FORMAT,
        "caption": "a cup is to the left of a bowl.",
    }
    return {**rec, **over}


def _write(tmp_path, rows, manifest_split="train"):
    d = tmp_path / "data"
    d.mkdir(exist_ok=True)
    (d / "captions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (d / "prepare_data.manifest.json").write_text(json.dumps({"config": {"split": manifest_split}}), encoding="utf-8")
    return d


def test_read_split_accepts_clean_records_sorted_by_image_id(tmp_path):
    d = _write(tmp_path, [_rec(2), _rec(1)])
    assert [r["image_id"] for r in data.read_split(d, "train", max_words=50)] == ["img1", "img2"]


@pytest.mark.parametrize("bad", [None, "", "Train", "validation", "dev", 3, "test"])
def test_read_split_rejects_null_unknown_and_test_split_values(tmp_path, bad):
    d = _write(tmp_path, [_rec(1), _rec(2, split=bad)])
    with pytest.raises(ValueError, match="split"):
        data.read_split(d, "train")


def test_read_split_rejects_missing_split_key_and_mismatch_with_request(tmp_path):
    rec = _rec(1)
    del rec["split"]
    with pytest.raises(ValueError, match="split"):
        data.read_split(_write(tmp_path, [rec]), "train")
    with pytest.raises(ValueError, match="'val' was requested"):
        data.read_split(_write(tmp_path, [_rec(1, split="train")], manifest_split="val"), "val")


@pytest.mark.parametrize("split", ["test", None, "other", ""])
def test_training_never_reads_a_split_other_than_train_and_val(tmp_path, split):
    d = _write(tmp_path, [_rec(1, split="test")], manifest_split="test")
    with pytest.raises(ValueError, match="cannot read split"):
        data.read_split(d, split)


def test_read_split_names_the_test_split_when_a_record_carries_it(tmp_path):
    with pytest.raises(ValueError, match="'test' must never be read"):
        data.read_split(_write(tmp_path, [_rec(1, split="test")]), "train")


def test_read_split_rejects_manifest_for_another_split(tmp_path):
    with pytest.raises(ValueError, match="config.split"):
        data.read_split(_write(tmp_path, [_rec(1)], manifest_split="test"), "train")


@pytest.mark.parametrize(
    "over, match",
    [
        ({"rule_version": "v1"}, "re-run prepare-data"),
        ({"caption_format": "v1"}, "re-run prepare-data"),
        ({"caption": ""}, "caption"),
        ({"caption": None}, "caption"),
        ({"language": "el"}, "language"),
        ({"caption": "word " * 51}, "over the budget"),
    ],
)
def test_read_split_rejects_bad_records(tmp_path, over, match):
    with pytest.raises(ValueError, match=match):
        data.read_split(_write(tmp_path, [_rec(1, **over)]), "train", max_words=50)


def test_read_split_rejects_missing_contract_field_and_duplicates_and_empty(tmp_path):
    rec = _rec(1)
    del rec["image_file"]
    with pytest.raises(ValueError, match="missing image_file"):
        data.read_split(_write(tmp_path, [rec]), "train")
    with pytest.raises(ValueError, match="duplicate image_id"):
        data.read_split(_write(tmp_path, [_rec(1), _rec(1, coco_id=9)]), "train")
    with pytest.raises(ValueError, match="no records"):
        data.read_split(_write(tmp_path, []), "train")


def test_read_split_needs_the_prepare_data_manifest(tmp_path):
    d = _write(tmp_path, [_rec(1)])
    (d / "prepare_data.manifest.json").unlink()
    with pytest.raises(FileNotFoundError, match="prepare-data"):
        data.read_split(d, "train")


def test_assert_splits_disjoint_by_id_and_file():
    data.assert_splits_disjoint([_rec(1)], [_rec(2, split="val")])
    with pytest.raises(AssertionError, match="overlap"):
        data.assert_splits_disjoint([_rec(1)], [_rec(1, split="val", image_file="other.jpg")])
    with pytest.raises(AssertionError, match="overlap"):
        data.assert_splits_disjoint([_rec(1)], [_rec(2, split="val", image_file="f1.jpg")])


def test_data_fingerprint_notices_an_edited_caption_file(tmp_path):
    d = _write(tmp_path, [_rec(1)])
    before = data.data_fingerprint(d)
    (d / "captions.jsonl").write_text(json.dumps(_rec(1, caption="there is a cup.")) + "\n", encoding="utf-8")
    after = data.data_fingerprint(d)
    assert (
        after["manifest_sha256"] == before["manifest_sha256"] and after["captions_sha256"] != before["captions_sha256"]
    )


def test_make_batches_depends_only_on_seed_and_epoch():
    a = data.make_batches(7, 3, seed=1, epoch=0)
    assert a == data.make_batches(7, 3, seed=1, epoch=0)
    assert a != data.make_batches(7, 3, seed=1, epoch=1) and a != data.make_batches(7, 3, seed=2, epoch=0)
    assert sorted(i for b in a for i in b) == list(range(7)) and [len(b) for b in a] == [3, 3, 1]
    assert data.make_batches(5, 2, 1, 0, shuffle=False) == [[0, 1], [2, 3], [4]]


def test_check_images_exist_lists_missing(tmp_path):
    (tmp_path / "f1.jpg").write_bytes(b"x")
    data.check_images_exist([_rec(1)], tmp_path)
    with pytest.raises(FileNotFoundError, match="1 of 2 images missing"):
        data.check_images_exist([_rec(1), _rec(2)], tmp_path)


# label construction needs torch -----------------------------------------------------------------------------------


def _items(captions):
    torch = pytest.importorskip("torch")
    return [{"pixel_values": torch.zeros(3, 4, 4), "caption": c, "image_id": str(i)} for i, c in enumerate(captions)]


def test_labels_mask_padding_but_keep_the_first_eos():
    pytest.importorskip("torch")
    from tiny_ved import TinyTokenizer

    tok = TinyTokenizer()
    batch = data.CaptionCollator(tok, 40)(_items(["there is a cup.", "a cup is to the left of a bowl."]))
    labels = batch["labels"].tolist()
    short, long_ = labels
    n_short = len(tok(["there is a cup."], add_special_tokens=False)["input_ids"][0])
    assert short[n_short] == tok.eos_token_id  # the first eos is a real label although pad == eos
    assert short[n_short + 1 :] == [data.IGNORE_INDEX] * (len(short) - n_short - 1)
    assert all(x != data.IGNORE_INDEX for x in long_) and long_[-1] == tok.eos_token_id
    assert sum(x == tok.eos_token_id for x in short) == 1  # exactly one eos label per caption
    assert short[:n_short] == tok(["there is a cup."], add_special_tokens=False)["input_ids"][0]
    assert batch["n_tokens"] == sum(x != data.IGNORE_INDEX for row in labels for x in row) and batch["n_items"] == 2


def test_padding_is_per_batch_not_to_a_global_maximum():
    pytest.importorskip("torch")
    from tiny_ved import TinyTokenizer

    collate = data.CaptionCollator(TinyTokenizer(), 40)
    short_only = collate(_items(["there is a cup.", "cups side by side."]))
    with_long = collate(
        _items(["there is a cup.", "a bottle is behind a chair and a cup is to the right of a bottle."])
    )
    assert short_only["labels"].shape[1] == max(len(c.split()) for c in ["there is a cup .", "cups side by side ."]) + 1
    assert with_long["labels"].shape[1] > short_only["labels"].shape[1]
    assert short_only["pixel_values"].shape[0] == 2


def test_overlong_caption_is_refused_not_truncated():
    pytest.importorskip("torch")
    from tiny_ved import TinyTokenizer

    tok = TinyTokenizer()
    recs = [_rec(1, caption="a cup is to the left of a bowl.")]  # 9 words + '.' + eos = 11 label tokens
    assert data.check_truncation(tok, recs, 11)["longest"] == 11
    with pytest.raises(ValueError, match="nothing is truncated"):
        data.check_truncation(tok, recs, 10)
    with pytest.raises(ValueError, match="over max_target_tokens"):
        data.CaptionCollator(tok, 10)(_items(["a cup is to the left of a bowl."]))


def test_encode_caption_has_no_bos_and_ends_in_eos():
    from tiny_ved import TinyTokenizer

    tok = TinyTokenizer()
    ids = data.encode_caption(tok, "there is a cup.")
    assert ids[-1] == tok.eos_token_id and ids[0] != tok.bos_token_id and len(ids) == 6
