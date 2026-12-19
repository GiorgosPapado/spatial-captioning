"""Caption images with a trained VisionEncoderDecoder checkpoint (the `infer` command; evaluate reuses it).

Nothing is loaded at import time: torch and transformers are imported inside the functions. Device is
auto|cpu|cuda: 'auto' takes CUDA when present; 'cuda' without CUDA falls back to the CPU with a logged warning
(inference must keep working on a CPU-only host, slowly). Decoding is greedy by default and uses a FIXED
max_new_tokens derived from the word budget (model.max_caption_words), so a run does not depend on the image. A
generation that ends without an eos token hit that cap: it is flagged `truncated`, never silently kept as complete.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

log = logging.getLogger(__name__)
DEVICES = ("auto", "cpu", "cuda")
TOKENS_PER_WORD = 2.0  # upper bound for GPT-2 BPE on template captions (about 1.4 measured incl. periods)


@dataclass
class Generation:
    text: str
    truncated: bool  # no eos within max_new_tokens
    n_tokens: int  # generated tokens, eos not counted


def max_new_tokens_for(max_words: int, max_target_tokens: int | None = None) -> int:
    """Fixed decode length. HF `max_new_tokens` counts the eos token it generates, so room for eos is added:
    ceil(max_words * TOKENS_PER_WORD) + 1, capped at max_target_tokens when given (the label cap of training, which
    also counts eos: the model never saw longer targets)."""
    if max_words < 1:
        raise ValueError(f"max_caption_words must be at least 1, got {max_words}")
    n = math.ceil(max_words * TOKENS_PER_WORD) + 1
    return min(n, max_target_tokens) if max_target_tokens else n


def decode_rows(rows: Sequence[Sequence[int]], tokenizer: Any) -> list[Generation]:
    """Generated id rows -> Generations. Each row starts with decoder_start_token_id (which may equal eos, as for
    GPT-2: id 50256), so the search for eos starts at position 1. The text is everything before the first eos
    (padding after it is eos too); a row without eos was cut off by max_new_tokens: truncated=True. An immediate eos
    is an empty, not truncated, generation."""
    eos = tokenizer.eos_token_id
    results = []
    for row in rows:
        body = list(row[1:])
        stop = body.index(eos) if eos in body else None
        body = body if stop is None else body[:stop]
        text = tokenizer.batch_decode([body], skip_special_tokens=True)[0].strip()
        results.append(Generation(text, stop is None, len(body)))
    return results


def weights_file(path: Path) -> Path:
    """<checkpoint>/model.safetensors, or FileNotFoundError with the way out."""
    weights = Path(path) / "model.safetensors"
    if not weights.is_file():
        raise FileNotFoundError(
            f"{weights} not found: a checkpoint written by `train` holds model.safetensors; "
            "pass checkpoint_best/ or checkpoint_last/ of a finished run (pickle weights are not loaded)"
        )
    return weights


def resolve_device(name: str = "auto") -> str:
    """'cpu' or 'cuda'. Unknown names raise; 'cuda' without CUDA falls back to 'cpu' with a warning."""
    if name not in DEVICES:
        raise ValueError(f"unknown device {name!r}: use one of {DEVICES}")
    if name == "cpu":
        return "cpu"
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if name == "cuda":
        log.warning("device 'cuda' requested but CUDA is not available: falling back to the CPU (slow)")
    else:
        log.info("device 'auto': no CUDA, using the CPU")
    return "cpu"


class Captioner:
    """A loaded model plus decode settings. Build with from_checkpoint, or directly from components (tests)."""

    def __init__(
        self, model: Any, tokenizer: Any, processor: Any, device: str, max_new_tokens: int, num_beams: int = 1
    ) -> None:
        self.model, self.tokenizer, self.processor = model, tokenizer, processor
        self.device, self.max_new_tokens, self.num_beams = device, int(max_new_tokens), int(num_beams)
        import torch

        self.precision = "fp32"  # inference runs in float32 whatever dtype the checkpoint was saved in
        self.model.to(device=device, dtype=torch.float32)
        self.model.eval()

    def generation_config(self) -> dict[str, Any]:
        """The model's generation_config as a dict (recorded in the evaluation report)."""
        return dict(self.model.generation_config.to_dict())

    @classmethod
    def from_checkpoint(cls, path: Path, device: str, max_new_tokens: int, num_beams: int = 1) -> Captioner:
        path = Path(path)
        if not path.is_dir():
            raise FileNotFoundError(f"checkpoint {path} not found: pass a checkpoint_best/ or checkpoint_last/ dir")
        weights_file(path)
        import torch
        from transformers import AutoImageProcessor, AutoTokenizer, VisionEncoderDecoderModel

        model = VisionEncoderDecoderModel.from_pretrained(path, dtype=torch.float32, use_safetensors=True)
        return cls(
            model,
            AutoTokenizer.from_pretrained(path),
            AutoImageProcessor.from_pretrained(path),
            device,
            max_new_tokens,
            num_beams,
        )

    def generate(self, image_paths: Sequence[Path]) -> list[Generation]:
        """One Generation per image path, greedy (num_beams=1) unless set otherwise."""
        import torch

        from .training.data import load_pixels

        pixels = torch.stack([load_pixels(self.processor, Path(p)) for p in image_paths]).to(self.device)
        try:
            with torch.inference_mode():
                out = self.model.generate(
                    pixel_values=pixels, max_new_tokens=self.max_new_tokens, do_sample=False, num_beams=self.num_beams
                )
        except torch.cuda.OutOfMemoryError as e:
            raise RuntimeError(
                f"CUDA out of memory with a batch of {len(image_paths)} images: use a smaller --batch-size "
                f"(for example {max(1, len(image_paths) // 2)}), or --device cpu"
            ) from e
        return decode_rows(out.cpu().tolist(), self.tokenizer)

    def generate_batched(self, image_paths: Sequence[Path], batch_size: int = 8) -> list[Generation]:
        out: list[Generation] = []
        for i in range(0, len(image_paths), batch_size):
            out.extend(self.generate(image_paths[i : i + batch_size]))
        return out
