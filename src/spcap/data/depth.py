"""Metric depth estimator interface. Backends are registered by name (config depth.name).

Default backend: Hugging Face `Intel/zoedepth-nyu-kitti` via transformers ZoeDepthForDepthEstimation. Heavy imports
(torch, transformers) happen inside methods, so this module imports without them.

Processing path (hf_zoedepth_nyu_kitti): ZoeDepthImageProcessor resizes (keep aspect ratio, multiple of 32, target
384x512), rescales to [0,1], normalises with mean/std 0.5 and reflect-pads the input. After the forward pass,
`post_process_depth_estimation(outputs, source_sizes=[(h, w)], target_sizes=[(h, w)])` removes the padding and
interpolates the prediction back to the original image size. No flip test-time augmentation is used.
Output unit: metres (the model is metric; NYU indoor and KITTI outdoor)."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable

DEFAULT_DEPTH_ESTIMATOR = "hf_zoedepth_nyu_kitti"
DEFAULT_MODEL_ID = "Intel/zoedepth-nyu-kitti"


class DepthEstimator(ABC):
    name: str = ""

    @abstractmethod
    def predict(self, image: Any) -> Any:
        """image: PIL.Image in RGB. Returns an H x W float32 numpy array in metres, same size as the image."""


_REGISTRY: dict[str, Callable[..., DepthEstimator]] = {}


def register_depth_estimator(name: str, factory: Callable[..., DepthEstimator]) -> None:
    _REGISTRY[name] = factory


def available_depth_estimators() -> list[str]:
    return sorted(_REGISTRY)


def build_depth_estimator(name: str | None = None, **kwargs: Any) -> DepthEstimator:
    name = name or DEFAULT_DEPTH_ESTIMATOR
    if name not in _REGISTRY:
        raise KeyError(f"unknown depth estimator {name!r}; available: {available_depth_estimators()}")
    return _REGISTRY[name](**kwargs)


def mean_depth_over_mask(depth: Any, mask: Any) -> float:
    """Mean of depth over the True pixels of mask. Returns NaN for an empty mask (never raises on that).

    If mask and depth differ in size, the mask is resized to the depth shape with nearest-neighbour sampling
    (index mapping floor((i + 0.5) * src / dst), pure numpy). Non-finite depth pixels are ignored."""
    import numpy as np

    depth = np.asarray(depth, dtype=np.float64)
    mask = np.asarray(mask).astype(bool)
    if depth.ndim != 2 or mask.ndim != 2:
        raise ValueError("depth and mask must be 2-D")
    if mask.size == 0 or depth.size == 0:
        return float("nan")
    if mask.shape != depth.shape:
        h, w = depth.shape
        rows = np.minimum(((np.arange(h) + 0.5) * mask.shape[0] / h).astype(int), mask.shape[0] - 1)
        cols = np.minimum(((np.arange(w) + 0.5) * mask.shape[1] / w).astype(int), mask.shape[1] - 1)
        mask = mask[np.ix_(rows, cols)]
    vals = depth[mask]
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return float("nan")
    return float(vals.mean())


class HFZoeDepthNYUKITTI(DepthEstimator):
    name = "hf_zoedepth_nyu_kitti"

    def __init__(self, model_id: str = DEFAULT_MODEL_ID, dtype: str = "fp32", device: str | None = None,
                 cache_dir: str | None = None, revision: str | None = None):
        if dtype not in ("fp32", "fp16"):
            raise ValueError("dtype must be fp32 or fp16")
        self.model_id = model_id
        self.dtype = dtype
        self.device = device
        self.cache_dir = cache_dir
        self.revision = revision  # Hub commit hash (depth.revision in the config); None = the repo's default branch
        self._model = None
        self._processor = None

    def _load(self) -> None:
        import torch
        from transformers import AutoImageProcessor, ZoeDepthForDepthEstimation

        self.device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        if self.dtype == "fp16" and not str(self.device).startswith("cuda"):
            raise ValueError("fp16 is only supported on CUDA")
        td = torch.float16 if self.dtype == "fp16" else torch.float32
        self._processor = AutoImageProcessor.from_pretrained(
            self.model_id, cache_dir=self.cache_dir, revision=self.revision
        )
        self._model = (
            ZoeDepthForDepthEstimation.from_pretrained(
                self.model_id, cache_dir=self.cache_dir, revision=self.revision, torch_dtype=td
            )
            .to(self.device)
            .eval()
        )

    def predict(self, image: Any) -> Any:
        import torch

        if self._model is None:
            self._load()
        image = image.convert("RGB")
        w, h = image.size
        inputs = self._processor(images=image, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(self.device, dtype=self._model.dtype)
        with torch.no_grad():
            outputs = self._model(pixel_values=pixel_values)
        post = self._processor.post_process_depth_estimation(outputs, source_sizes=[(h, w)], target_sizes=[(h, w)])
        return post[0]["predicted_depth"].float().cpu().numpy().astype("float32")


register_depth_estimator(HFZoeDepthNYUKITTI.name, HFZoeDepthNYUKITTI)
