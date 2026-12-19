"""Instance-segmentation detector interface. Backends are registered by name (config detector.name).

Only torchvision Mask R-CNN v2 is implemented. Another backend (for example a Hugging Face Mask2Former) can be
added with register_detector once its model-card licence is verified. Heavy imports happen inside methods."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Callable

from .. import constants


@dataclass
class Detection:
    label: str
    score: float
    box_xyxy: tuple[float, float, float, float]
    mask: Any = None   # H x W bool array (numpy) or None


class Detector(ABC):
    name: str = ""
    weights_tag: str | None = None  # pretrained weights identifier; part of the raw cache hash

    @abstractmethod
    def detect(self, image: Any) -> list[Detection]:
        """image: PIL.Image in RGB. Returns detections above the configured score threshold."""


_REGISTRY: dict[str, Callable[..., Detector]] = {}


def register_detector(name: str, factory: Callable[..., Detector]) -> None:
    _REGISTRY[name] = factory


def available_detectors() -> list[str]:
    return sorted(_REGISTRY)


def build_detector(name: str | None = None, **kwargs: Any) -> Detector:
    name = name or constants.DEFAULT_DETECTOR
    if name not in _REGISTRY:
        raise KeyError(f"unknown detector {name!r}; available: {available_detectors()}")
    return _REGISTRY[name](**kwargs)


MASKRCNN_V2_WEIGHTS_TAG = "COCO_V1"


class TorchvisionMaskRCNNV2(Detector):
    """torchvision maskrcnn_resnet50_fpn_v2 with MaskRCNN_ResNet50_FPN_V2_Weights.COCO_V1."""

    name = "torchvision_maskrcnn_v2"
    weights_tag = MASKRCNN_V2_WEIGHTS_TAG

    def __init__(self, score_threshold: float = 0.45, device: str | None = None, mask_threshold: float = 0.5):
        self.score_threshold = score_threshold
        self.mask_threshold = mask_threshold
        self.device = device
        self._model = None
        self._weights = None

    def _load(self) -> None:
        import torch
        from torchvision.models.detection import MaskRCNN_ResNet50_FPN_V2_Weights, maskrcnn_resnet50_fpn_v2

        self._weights = MaskRCNN_ResNet50_FPN_V2_Weights[MASKRCNN_V2_WEIGHTS_TAG]
        self.device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._model = maskrcnn_resnet50_fpn_v2(weights=self._weights).to(self.device).eval()

    def detect(self, image: Any) -> list[Detection]:
        import torch
        from torchvision.transforms.functional import pil_to_tensor

        if self._model is None:
            self._load()
        categories = self._weights.meta["categories"]
        x = self._weights.transforms()(pil_to_tensor(image.convert("RGB"))).to(self.device)
        with torch.no_grad():
            out = self._model([x])[0]
        found = []
        for i in range(len(out["scores"])):
            score = float(out["scores"][i])
            if score < self.score_threshold:
                continue
            mask = (out["masks"][i, 0] > self.mask_threshold).cpu().numpy()
            found.append(
                Detection(categories[int(out["labels"][i])], score, tuple(float(v) for v in out["boxes"][i]), mask)
            )
        return found


register_detector(TorchvisionMaskRCNNV2.name, TorchvisionMaskRCNNV2)
