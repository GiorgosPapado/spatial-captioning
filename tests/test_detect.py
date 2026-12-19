import pytest

from spcap.data.detect import Detector, available_detectors, build_detector, register_detector


def test_default_detector_registered_without_ml_stack():
    assert "torchvision_maskrcnn_v2" in available_detectors()
    det = build_detector()  # construction must not import torch
    assert det.name == "torchvision_maskrcnn_v2"


def test_unknown_detector_raises():
    with pytest.raises(KeyError):
        build_detector("nope")


def test_register_custom_backend():
    class Dummy(Detector):
        name = "dummy"

        def detect(self, image):
            return []

    register_detector("dummy", Dummy)
    assert build_detector("dummy").detect(None) == []
