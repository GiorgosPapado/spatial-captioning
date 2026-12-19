"""Plain PyTorch training loop: AdamW, bf16/fp16 autocast, per-optimizer-step LR schedule, gradient accumulation,
per-epoch validation with best checkpoint, resumable, deterministic batch order, metrics.json.

Design choices (all on purpose):
* the LR schedule (linear warmup, cosine decay) is a function of the optimizer step and is applied before every
  update; it was one ExponentialLR step per epoch;
* a short last accumulation group is scaled by its real size (group_size), never by 1/grad_accum;
* validation runs after every epoch; the epoch with the strictly lowest val loss is 'best' (save_best is called);
* resume.pt holds tensors, numbers, lists and dicts only and is read with torch.load(weights_only=True); it is
  written to a temp file and renamed, so a crash cannot leave a half-written checkpoint;
* the hash that guards a resume (config_sha256, built in run.py) leaves the run-control keys out.
"""

from __future__ import annotations

import json
import logging
import math
import os
import random
import statistics
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

import torch

from .data import LOSS_VERSION, make_batches  # noqa: F401  (LOSS_VERSION re-exported for callers)

log = logging.getLogger(__name__)
RESUME_VERSION = 1
NONFINITE_VAL_LIMIT = 2  # consecutive non-finite val losses that end the run as failed
TIMING_WARMUP_STEPS = 3  # optimizer steps excluded from the timing statistics
PRECISIONS = ("auto", "bf16", "fp16", "fp32")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    try:
        import numpy as np

        np.random.seed(seed % 2**32)
    except ImportError:
        pass


def py_np_rng_state() -> dict[str, Any]:
    """python and numpy RNG state as plain lists/numbers, so torch.load(weights_only=True) can read it back."""
    ver, internal, gauss = random.getstate()
    out: dict[str, Any] = {"py": [ver, list(internal), gauss], "np": None}
    try:
        import numpy as np

        name, keys, pos, has_gauss, cached = np.random.get_state()
        out["np"] = [name, keys.tolist(), int(pos), int(has_gauss), float(cached)]
    except ImportError:
        pass
    return out


def set_py_np_rng_state(state: dict[str, Any]) -> None:
    ver, internal, gauss = state["py"]
    random.setstate((ver, tuple(internal), gauss))
    if state.get("np") is not None:
        import numpy as np

        name, keys, pos, has_gauss, cached = state["np"]
        np.random.set_state((name, np.array(keys, dtype=np.uint32), pos, has_gauss, cached))


def resolve_device(name: str | None) -> torch.device:
    """'auto' -> cuda if available else cpu (logged); 'cpu'; 'cuda' / 'cuda:N' must exist or this raises with the
    way out. CPU always works."""
    want = (name or "auto").lower()
    if want == "cpu":
        return torch.device("cpu")
    if want == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda", 0)  # torch.cuda.set_device needs an index
        log.warning("train.device is 'auto' and no CUDA device is available: training on CPU (slow)")
        return torch.device("cpu")
    if want != "cuda" and not (want.startswith("cuda:") and want[5:].isdigit()):
        raise ValueError(f"unknown device {name!r}: use auto, cpu, cuda or cuda:N")
    if not torch.cuda.is_available():
        raise RuntimeError(
            f"device {name!r} requested but torch.cuda.is_available() is False (torch {torch.__version__}, built "
            f"for CUDA {torch.version.cuda}). Install a CUDA build of torch that matches the NVIDIA driver, check "
            f"nvidia-smi, or train on the CPU with --device cpu (slow)."
        )
    index = int(want[5:]) if ":" in want else 0
    if index >= torch.cuda.device_count():
        raise RuntimeError(f"device {name!r} requested but only {torch.cuda.device_count()} CUDA device(s) exist")
    return torch.device("cuda", index)


def resolve_precision(name: str, device: torch.device) -> tuple[str, torch.dtype | None]:
    """(name, autocast dtype or None). CPU -> fp32 whatever was asked (logged). 'auto' -> bf16 where the GPU supports
    it, else fp16. An explicit 'bf16' on a GPU without bf16 raises."""
    if name not in PRECISIONS:
        raise ValueError(f"unknown train.precision {name!r}: use one of {PRECISIONS}")
    if device.type != "cuda":
        if name not in ("auto", "fp32"):
            log.warning("precision %s needs a GPU: using fp32 on %s", name, device)
        return "fp32", None
    bf16_ok = torch.cuda.is_bf16_supported(including_emulation=False)  # emulated bf16 would be slow, not "supported"
    if name == "auto":
        name = "bf16" if bf16_ok else "fp16"
    if name == "bf16" and not bf16_ok:
        raise RuntimeError("train.precision is bf16 but this GPU does not support it: set precision to fp16 or fp32")
    return name, {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": None}[name]


def gpu_stats() -> dict[str, float] | None:
    """Temperature (C) and memory used (MiB) of GPU 0 from nvidia-smi; None if unavailable."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=temperature.gpu,memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout.split(",")
        return {"temp_c": float(out[0]), "mem_used_mib": float(out[1])}
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


def lr_factor(step: int, total_steps: int, warmup_steps: int) -> float:
    """LR multiplier for optimizer update number `step` (0-based): linear warmup to 1.0 at step warmup_steps-1,
    then cosine decay towards 0 at total_steps."""
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
    return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))


def warmup_steps_for(tcfg: dict[str, Any], total_steps: int) -> int:
    return max(1, round(float(tcfg.get("warmup_frac", 0.03)) * total_steps))


def steps_per_epoch(n_items: int, batch_size: int, accum: int) -> int:
    """Optimizer updates in one epoch (the last accumulation group may be short)."""
    return math.ceil(math.ceil(n_items / batch_size) / accum)


def group_size(pos: int, n_batches: int, accum: int) -> int:
    """Micro-batches in the accumulation group that holds micro-batch `pos` of an epoch of `n_batches`."""
    return min(accum, n_batches - (pos // accum) * accum)


def caption_loss(model: Any, batch: dict) -> torch.Tensor:
    """VisionEncoderDecoderModel loss: it shifts the labels right itself (decoder_start_token_id first, -100 -> pad)
    and ignores -100 in the cross-entropy. decoder_input_ids must not be passed."""
    return model(pixel_values=batch["pixel_values"], labels=batch["labels"]).loss


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


def _to_device(batch: dict, device: torch.device) -> dict:
    return {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()}


def evaluate_loss(
    model: Any,
    batches: Iterable[dict],
    loss_fn: Callable[[Any, dict], torch.Tensor],
    device: torch.device,
    autocast_dtype: torch.dtype | None,
) -> dict[str, float]:
    """Mean loss over label tokens (each batch weighted by its token count). Loss only, not a quality measure."""
    was_training = model.training
    model.eval()
    total, tokens, items = 0.0, 0, 0
    with torch.no_grad():
        for batch in batches:
            batch = _to_device(batch, device)
            with torch.autocast(device.type, dtype=autocast_dtype, enabled=autocast_dtype is not None):
                loss = loss_fn(model, batch)
            total += float(loss) * batch["n_tokens"]
            tokens += batch["n_tokens"]
            items += batch["n_items"]
    model.train(was_training)
    return {"loss": total / max(tokens, 1), "tokens": tokens, "items": items}


@dataclass
class FitSpec:
    """Everything fit() needs besides the model.

    tcfg keys: epochs, lr, weight_decay, warmup_frac, precision, grad_accum, grad_clip, patience, max_steps,
    save_resume, save_every, resume, gpu_memory_fraction.
    make_loader(index_batches, epoch) yields collated batches; the index lists of an epoch depend only on
    (seed, epoch). validate(model) returns a dict with 'val_loss' (lower is better)."""

    tcfg: dict[str, Any]
    seed: int
    n_items: int
    batch_size: int
    make_loader: Callable[[list[list[int]], int], Iterable[dict]]
    loss_fn: Callable[[Any, dict], torch.Tensor]
    out_dir: Path
    device: torch.device
    config_sha256: str = ""
    data_sha256: str = ""
    exclusions_sha256: str = "none"  # sha256 of the near-duplicate list that shaped val, or "none"
    extra_metrics: dict[str, Any] = field(default_factory=dict)
    validate: Callable[[Any], dict[str, Any]] | None = None
    save_best: Callable[[], None] | None = None
    save_last: Callable[[], None] | None = None


def new_state() -> dict[str, Any]:
    return {
        "step": 0,
        "sched_step": 0,  # optimizer steps that were applied (== step unless fp16 overflow skipped some)
        "epoch": 0,
        "micro_in_epoch": 0,
        "losses": [],
        "lrs": [],
        "step_s": [],
        "data_s": [],
        "items": [],
        "val_history": [],
        "best": None,
        "skipped_steps": 0,
        "stopped_early": False,
        "nonfinite_val": 0,  # consecutive epochs whose val loss was not finite
        "failed": None,  # set to a status string when the run must stop as a failure
    }


@dataclass
class _Group:
    """The accumulation group in progress."""

    loss: float = 0.0
    items: int = 0
    micros: int = 0
    data_s: float = 0.0
    t_start: float = field(default_factory=time.perf_counter)


class Trainer:
    def __init__(self, model: Any, spec: FitSpec):
        t = spec.tcfg
        self.model, self.spec, self.device = model, spec, spec.device
        spec.out_dir.mkdir(parents=True, exist_ok=True)
        seed_everything(spec.seed)
        self.prec_name, self.amp = resolve_precision(str(t.get("precision", "auto")), self.device)
        if self.device.type == "cuda":
            torch.cuda.set_device(self.device)  # the current device is the one the caches, streams and RNG use
            if t.get("gpu_memory_fraction"):
                # Windows lets CUDA spill into shared system memory (silently slow); a cap turns that into an OOM
                torch.cuda.set_per_process_memory_fraction(float(t["gpu_memory_fraction"]), self.device)
        model.to(self.device)
        model.train()
        self.params = [p for p in model.parameters() if p.requires_grad]
        not_fp32 = [n for n, p in model.named_parameters() if p.requires_grad and p.dtype != torch.float32]
        if not_fp32:
            raise ValueError(
                f"{len(not_fp32)} trainable parameters are not float32 (e.g. {not_fp32[:2]}): mixed precision "
                f"keeps fp32 master weights and autocasts; do not load the model in half precision"
            )
        self.base_lr = float(t["lr"])
        self.opt = torch.optim.AdamW(
            self.params,
            lr=self.base_lr,
            weight_decay=float(t.get("weight_decay", 0.01)),
            fused=self.device.type == "cuda",
        )
        self.accum, self.epochs = int(t.get("grad_accum", 1)), int(t["epochs"])
        self.total_steps = self.epochs * steps_per_epoch(spec.n_items, spec.batch_size, self.accum)
        self.warmup = warmup_steps_for(t, self.total_steps)
        self.scaler = torch.amp.GradScaler(self.device.type, enabled=self.prec_name == "fp16")
        self.hit_max_steps = False
        self.max_steps = int(t["max_steps"]) if t.get("max_steps") else None
        self.clip = float(t["grad_clip"]) if t.get("grad_clip") else None
        self.patience = int(t["patience"]) if t.get("patience") else None
        self.st = new_state()
        self.resume_path = spec.out_dir / "resume.pt"
        self.smi_peak = {"temp_c": 0.0, "mem_used_mib": 0.0}
        if t.get("resume"):
            self.load_resume()

    # resume -----------------------------------------------------------------------------------------------------

    def load_resume(self) -> None:
        if not self.resume_path.exists():
            log.warning("--resume given but %s does not exist: starting from scratch", self.resume_path)
            return
        ck = torch.load(self.resume_path, map_location="cpu", weights_only=True)
        if ck.get("resume_version") != RESUME_VERSION:
            raise RuntimeError(
                f"{self.resume_path} has resume_version {ck.get('resume_version')}, expected {RESUME_VERSION}"
            )
        if ck["config_sha256"] != self.spec.config_sha256 or ck["data_sha256"] != self.spec.data_sha256:
            raise RuntimeError(
                f"{self.resume_path} was written with a different config or data manifest: change the run "
                f"directory, or restore the config/data (run-control keys such as --max-steps may differ)"
            )
        if ck.get("exclusions_sha256", "none") != self.spec.exclusions_sha256:
            raise RuntimeError(
                f"{self.resume_path} was written with near-duplicate exclusion list "
                f"{ck.get('exclusions_sha256', 'none')!r} but this run uses {self.spec.exclusions_sha256!r}: the val "
                f"set differs. Restore the original list file, or start a new run directory."
            )
        if ck.get("precision") != self.prec_name or ck.get("device_type") != self.device.type:
            raise RuntimeError(
                f"{self.resume_path} was written with precision {ck.get('precision')!r} on {ck.get('device_type')!r} "
                f"but this run resolves to {self.prec_name!r} on {self.device.type!r}: the optimizer, loss scaler and "
                f"RNG state do not carry over. Resume with the same precision and device (--device), or start a "
                f"new run directory."
            )
        named = dict(self.model.named_parameters())
        with torch.no_grad():
            for k, v in ck["trainable"].items():
                named[k].copy_(v)
        self.opt.load_state_dict(ck["opt"])
        self.scaler.load_state_dict(ck["scaler"])
        self.st = {**new_state(), **ck["state"]}
        if "sched_step" not in ck["state"]:  # resume.pt from before the field existed
            self.st["sched_step"] = self.st["step"] - int(self.st["skipped_steps"])
        torch.set_rng_state(ck["rng_cpu"])
        set_py_np_rng_state(ck["rng_py_np"])
        if ck.get("rng_cuda") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(ck["rng_cuda"])
        log.info(
            "resumed at step %d (epoch %d, micro-batch %d)",
            self.st["step"],
            self.st["epoch"],
            self.st["micro_in_epoch"],
        )

    def save_resume(self) -> None:
        """Tensors, numbers, lists and dicts only (readable with weights_only=True); temp file + rename."""
        ck = {
            "resume_version": RESUME_VERSION,
            "trainable": {n: p.detach().cpu() for n, p in self.model.named_parameters() if p.requires_grad},
            "opt": self.opt.state_dict(),
            "scaler": self.scaler.state_dict(),
            "state": self.st,
            "rng_cpu": torch.get_rng_state(),
            "rng_py_np": py_np_rng_state(),
            "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "config_sha256": self.spec.config_sha256,
            "data_sha256": self.spec.data_sha256,
            "exclusions_sha256": self.spec.exclusions_sha256,
            "precision": self.prec_name,
            "device_type": self.device.type,
        }
        tmp = self.resume_path.with_name(self.resume_path.name + ".tmp")
        try:
            torch.save(ck, tmp)
            os.replace(tmp, self.resume_path)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise

    # one optimizer step -----------------------------------------------------------------------------------------

    def _micro(self, batch: dict, n_batches: int, g: _Group) -> bool:
        """Forward + backward of one micro-batch; True when its accumulation group is complete. The loss is scaled
        by the REAL size of the group, so a short last group is not damped."""
        with torch.autocast(self.device.type, dtype=self.amp, enabled=self.amp is not None):
            loss = self.spec.loss_fn(self.model, batch)
        gsize = group_size(self.st["micro_in_epoch"], n_batches, self.accum)
        self.scaler.scale(loss / gsize).backward()
        g.loss += float(loss.detach()) / gsize
        g.items += batch["n_items"]
        g.micros += 1
        self.st["micro_in_epoch"] += 1
        return g.micros >= gsize

    def _update(self, g: _Group) -> None:
        st = self.st
        lr = self.base_lr * lr_factor(st["sched_step"], self.total_steps, self.warmup)
        for pg in self.opt.param_groups:
            pg["lr"] = lr
        if self.clip:
            self.scaler.unscale_(self.opt)
            torch.nn.utils.clip_grad_norm_(self.params, self.clip)
        scale_before = self.scaler.get_scale()
        self.scaler.step(self.opt)
        self.scaler.update()
        self.opt.zero_grad(set_to_none=True)
        skipped = self.scaler.get_scale() < scale_before  # fp16 overflow: the optimizer step was skipped
        st["skipped_steps"] += skipped
        st["sched_step"] += 0 if skipped else 1  # the LR schedule advances only on a real optimizer step
        _sync(self.device)
        st["step"] += 1
        st["losses"].append(g.loss)
        st["lrs"].append(lr)
        st["step_s"].append(time.perf_counter() - g.t_start)
        st["data_s"].append(g.data_s)
        st["items"].append(g.items)
        if st["step"] % 5 == 0 or st["step"] == 1:
            self._sample_smi()
            log.info("step %d loss %.4f lr %.2e %.2fs/step", st["step"], g.loss, lr, st["step_s"][-1])
        every = int(self.spec.tcfg.get("save_every", 0) or 0)
        if every and st["step"] % every == 0 and self.spec.tcfg.get("save_resume", True):
            self.save_resume()

    def _sample_smi(self) -> None:
        s = gpu_stats()
        if s:
            self.smi_peak["temp_c"] = max(self.smi_peak["temp_c"], s["temp_c"])
            self.smi_peak["mem_used_mib"] = max(self.smi_peak["mem_used_mib"], s["mem_used_mib"])

    # epochs -----------------------------------------------------------------------------------------------------

    def _run_epoch(self) -> bool:
        """One (possibly resumed) epoch. Returns True when the run must stop (max_steps or early stopping)."""
        st, spec = self.st, self.spec
        batches = make_batches(spec.n_items, spec.batch_size, spec.seed, st["epoch"])
        loader = iter(spec.make_loader(batches[st["micro_in_epoch"] :], st["epoch"]))
        g, hit_max = _Group(), False
        while True:
            t0 = time.perf_counter()
            batch = next(loader, None)
            if batch is None:
                break
            batch = _to_device(batch, self.device)
            g.data_s += time.perf_counter() - t0
            if not self._micro(batch, len(batches), g):
                continue
            self._update(g)
            g = _Group()
            if self.max_steps and st["step"] >= self.max_steps:
                hit_max = True
                break
        self.hit_max_steps = hit_max
        if st["micro_in_epoch"] >= len(batches):
            self._end_epoch()
        return hit_max or st["stopped_early"] or bool(st["failed"])

    def _end_epoch(self) -> None:
        st = self.st
        st["epoch"] += 1
        st["micro_in_epoch"] = 0
        if self.spec.validate is not None:
            self._run_validation()
        if self.spec.tcfg.get("save_resume", True):
            self.save_resume()

    def _run_validation(self) -> None:
        st = self.st
        res = dict(self.spec.validate(self.model))  # type: ignore[misc]
        res["epoch"] = st["epoch"]
        st["val_history"].append(res)
        loss = float(res["val_loss"])
        if not math.isfinite(loss):  # never 'best'; a second one in a row means the run has diverged
            st["nonfinite_val"] += 1
            if st["nonfinite_val"] >= NONFINITE_VAL_LIMIT:
                st["failed"] = "nonfinite_val_loss"
                log.error("val loss was not finite in %d epochs in a row: stopping as failed", st["nonfinite_val"])
        elif st["best"] is None or loss < st["best"]["val_loss"]:
            st["nonfinite_val"] = 0
            st["best"] = {"val_loss": loss, "epoch": st["epoch"]}
            if self.spec.save_best is not None:
                self.spec.save_best()
        elif self.patience and st["best"] is not None and st["epoch"] - st["best"]["epoch"] >= self.patience:
            st["stopped_early"] = True
            log.info("early stopping: no val improvement for %d epochs", self.patience)
        log.info("epoch %d val %s best %s", st["epoch"], res, st["best"])
        self.model.train()  # validate may leave eval mode on

    # run --------------------------------------------------------------------------------------------------------

    def fit(self) -> dict[str, Any]:
        st, spec = self.st, self.spec
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        status, t_run = "ok", time.perf_counter()
        try:
            stop = False
            while st["epoch"] < self.epochs and not st["stopped_early"] and not st["failed"] and not stop:
                stop = self._run_epoch()
        except torch.OutOfMemoryError as e:
            status = "oom"
            log.error("CUDA out of memory: %s", str(e).splitlines()[0])
        status = st["failed"] or status
        self._sample_smi()
        metrics = summarize(
            st,
            status=status,
            seed=spec.seed,
            config_sha256=spec.config_sha256,
            data_sha256=spec.data_sha256,
            precision=self.prec_name,
            batch_size=spec.batch_size,
            grad_accum=self.accum,
            total_steps=self.total_steps,
            warmup_steps=self.warmup,
            wall_s=time.perf_counter() - t_run,
            smi_peak=self.smi_peak,
            device=self.device,
            n_trainable=sum(p.numel() for p in self.params),
        )
        metrics.update(spec.extra_metrics)
        metrics.update(
            val_history=st["val_history"],
            best=st["best"],
            selection_metric="val loss (lower is better)",
            # this invocation ended at --max-steps before all epochs were done (a resume continues from there)
            stopped_by_max_steps=self.hit_max_steps and st["epoch"] < self.epochs,
        )
        if status == "ok" and spec.save_last is not None:
            spec.save_last()
        if status == "ok" and spec.tcfg.get("save_resume", True) and st["step"]:
            self.save_resume()
        (spec.out_dir / "metrics.json").write_text(json.dumps(metrics, indent=1), encoding="utf-8", newline="\n")
        return metrics


def fit(model: Any, spec: FitSpec) -> dict[str, Any]:
    """Train and return the metrics dict (also written to out_dir/metrics.json)."""
    return Trainer(model, spec).fit()


def summarize(st: dict[str, Any], *, device: torch.device, smi_peak: dict[str, float], **fixed: Any) -> dict[str, Any]:
    skip = TIMING_WARMUP_STEPS
    steps, items = st["step_s"][skip:], st["items"][skip:]
    m: dict[str, Any] = dict(fixed)
    m.update(
        steps=st["step"],
        epochs_done=st["epoch"],
        stopped_early=st["stopped_early"],
        skipped_steps=st["skipped_steps"],
        items_total=sum(st["items"]),
        loss_first=st["losses"][0] if st["losses"] else None,
        loss_last=st["losses"][-1] if st["losses"] else None,
        losses=st["losses"],
        lrs=st["lrs"],
        step_seconds=st["step_s"],
        data_seconds=st["data_s"],
        items_per_step=st["items"],
        timing_warmup_steps_excluded=skip,
    )
    if steps:
        m.update(
            s_per_step=statistics.fmean(steps),
            items_per_s=sum(items) / sum(steps),
            data_s_per_step=statistics.fmean(st["data_s"][skip:]),
        )
    if device.type == "cuda":
        m.update(
            torch_max_allocated_mib=torch.cuda.max_memory_allocated(device) / 2**20,
            torch_max_reserved_mib=torch.cuda.max_memory_reserved(device) / 2**20,
            nvidia_smi_peak_temp_c=smi_peak["temp_c"],  # GPU 0 only
            # nvidia-smi reports the whole GPU, other processes (desktop, browser) included: not this run's memory
            nvidia_smi_peak_mem_used_mib_all_processes=smi_peak["mem_used_mib"],
        )
    return m
