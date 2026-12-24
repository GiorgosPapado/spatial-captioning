import math
import os

import numpy as np
import pytest

from spcap.data.depth import (
    DepthEstimator,
    available_depth_estimators,
    build_depth_estimator,
    mean_depth_over_mask,
    register_depth_estimator,
)

WEIGHTS = os.path.join(os.environ.get("SPATIAL_DATA_ROOT", r"C:\data\spatial"), "weights", "hf")


def test_default_registered_without_ml_stack():
    assert "hf_zoedepth_nyu_kitti" in available_depth_estimators()
    est = build_depth_estimator()  # construction must not import torch
    assert est.name == "hf_zoedepth_nyu_kitti"


def test_unknown_raises_and_custom_backend():
    with pytest.raises(KeyError):
        build_depth_estimator("nope")

    class Dummy(DepthEstimator):
        name = "dummy"

        def predict(self, image):
            return None

    register_depth_estimator("dummy", Dummy)
    assert build_depth_estimator("dummy").predict(None) is None


def test_mean_depth_basic():
    d = np.arange(16, dtype=np.float32).reshape(4, 4)
    m = np.zeros((4, 4), bool)
    m[0, :2] = True
    assert mean_depth_over_mask(d, m) == pytest.approx(0.5)


def test_mean_depth_empty_mask_is_nan():
    d = np.ones((4, 4), np.float32)
    assert math.isnan(mean_depth_over_mask(d, np.zeros((4, 4), bool)))
    assert math.isnan(mean_depth_over_mask(np.zeros((0, 0)), np.zeros((0, 0), bool)))


def test_mean_depth_ignores_nonfinite():
    d = np.array([[1.0, np.nan], [3.0, np.inf]])
    assert mean_depth_over_mask(d, np.ones((2, 2), bool)) == pytest.approx(2.0)
    assert math.isnan(mean_depth_over_mask(d, np.array([[False, True], [False, True]])))


def test_mean_depth_size_mismatch_nearest():
    d = np.full((4, 4), 2.0)
    d[:, 2:] = 6.0
    small = np.array([[True, False], [True, False]])  # left half -> left half of depth after NN upscale
    assert mean_depth_over_mask(d, small) == pytest.approx(2.0)
    big = np.zeros((8, 8), bool)
    big[:, 4:] = True
    assert mean_depth_over_mask(d, big) == pytest.approx(6.0)


def test_mean_depth_bad_ndim():
    with pytest.raises(ValueError):
        mean_depth_over_mask(np.ones(4), np.ones(4, bool))


def test_model_predict_shape_and_units():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    PIL = pytest.importorskip("PIL.Image")
    if not os.path.isdir(os.path.join(WEIGHTS, "models--Intel--zoedepth-nyu-kitti")):
        pytest.skip("weights not downloaded")
    os.environ["HF_HUB_OFFLINE"] = "1"
    rng = np.random.default_rng(0)
    img = PIL.fromarray(rng.integers(0, 255, (100, 140, 3), dtype=np.uint8))
    depth = build_depth_estimator(cache_dir=WEIGHTS, device="cpu").predict(img)
    assert depth.shape == (100, 140) and depth.dtype == np.float32
    assert np.isfinite(depth).all() and depth.min() > 0


def test_shipped_config_pins_the_depth_model_to_a_commit_hash():
    import re

    from spcap.config import load_config

    depth = load_config()["depth"]
    assert depth["model_id"] == "Intel/zoedepth-nyu-kitti" and re.fullmatch(r"[0-9a-f]{40}", depth["revision"])
    est = build_depth_estimator(depth["name"], **{k: v for k, v in depth.items() if k != "name"})
    assert est.revision == depth["revision"]


def test_revision_is_passed_to_both_hub_loaders(monkeypatch):
    """A `revision` in the depth config reaches processor and model loading (fake torch/transformers, no download)."""
    import sys
    import types

    seen = {}

    class _Model:
        def to(self, device):
            return self

        def eval(self):
            return self

    class _Zoe:
        @staticmethod
        def from_pretrained(model_id, **kw):
            seen["model"] = kw
            return _Model()

    class _Proc:
        @staticmethod
        def from_pretrained(model_id, **kw):
            seen["processor"] = kw

    torch = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: False), float16="f16", float32="f32")
    tf = types.SimpleNamespace(AutoImageProcessor=_Proc, ZoeDepthForDepthEstimation=_Zoe)
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", tf)
    est = build_depth_estimator(cache_dir="c", revision="a" * 40)
    est._load()
    assert seen["model"]["revision"] == "a" * 40 and seen["processor"]["revision"] == "a" * 40
    assert build_depth_estimator().revision is None
