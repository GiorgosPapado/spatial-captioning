# spatial-captioning

Status: research code. Spatial captioning (ViT-base encoder + GPT-2 decoder (VisionEncoderDecoder)) trained on **rule-based labels, not ground truth**.
The pipeline (select, prepare-data, dedup, train, evaluate, infer) has been run once end to end on a COCO 2014 subset; see Results.

Labels come from a COCO instance-segmentation detector plus a monocular depth estimate plus hand-written
relation rules (left/right, above/below, front/behind). Any metric measures agreement with those rules,
not real-world correctness.

The relation rules re-implement those of the pipeline described in the SADAMB paper (see Citation), with a different
detector, depth backend, thresholds and caption format. These results are not the paper's results.

## Results

One training run (early stop after 6 epochs, best validation loss at epoch 3). Scores are micro relation F1: agreement
with the rule-based triples.

| Split | Model | Class-pair prior (B1) | Most frequent caption (B0) | Stack F1 (model) | Object F1 (model) |
|---|---|---|---|---|---|
| val (rebalanced) | 0.082 (95% CI 0.074 to 0.090) | 0.240 | 0.0 | 0.31 | 0.59 |
| test (random, 999 images scored) | 0.125 (95% CI 0.111 to 0.140) | 0.282 | 0.0 | 0.46 | 0.71 |

**The model loses to the class-pair prior on both splits.** That baseline is given the correct object list, which the
model does not have. The model overfits after epoch 3. The evaluation reports and weights are not in this repository.

## Next steps

See [docs/ROADMAP.md](docs/ROADMAP.md).

## Install

Python 3.12 (3.10+ works for the unit tests). Test-only install, no ML stack:

```bash
pip install -e ".[dev]"
make lint test-unit          # make is optional: python -m ruff check . ; python -m pytest -q -m "not slow and not gpu"
```

Full stack (data assembly, training, inference), pinned to the versions in `constraints.txt`. The PyPI torch wheel
on Windows is CPU-only; for an NVIDIA GPU install with the PyTorch **cu126** index as the primary index (one step; the
`+cu126` local-version wheels win over the plain PyPI ones). If torchvision comes out without `+cu126`, pip took the
CPU wheel from PyPI and the detector fails on GPU, so check both versions and a CUDA `nms`:

```powershell
pip install -c constraints.txt -e ".[dev,ml]" --index-url https://download.pytorch.org/whl/cu126 --extra-index-url https://pypi.org/simple
python -c "import torch, torchvision as tv, torchvision.ops as o; print(torch.__version__, tv.__version__, torch.cuda.is_available()); print(o.nms(torch.rand(2,4,device='cuda'), torch.rand(2,device='cuda'), 0.5))"   # expect 2.14.1+cu126 0.29.1+cu126 True
$env:SPATIAL_DATA_ROOT = "C:\data\spatial"    # annotations/ images/ weights/ work/ manifests/ live here, outside git
python -m spcap info
```

`constraints.txt` pins torchvision 0.29.1 (0.29.0 requires
torch==2.14.0 and cannot resolve with torch 2.14.1). CI installs the CPU wheels. A CPU-only install (`pip install -c constraints.txt -e ".[dev,ml]"`)
is enough for `infer`/`evaluate` and the tests that need torch.

## Pipeline

Every command takes `--help`. Data root defaults below come from `SPATIAL_DATA_ROOT`. Run `select-subset`,
`select-test`, fetch the images, then label each split separately (never one flat image folder).

```powershell
python -m spcap select-subset                       # work\subset_train.json, work\subset_val.json (annotations only)
python -m spcap select-test                         # manifests\test_val2014.json, 1000 random val2014 images, seed 42
# fetch the listed images into images\train2014 and images\val2014 (python scripts\fetch_images.py --root $env:SPATIAL_DATA_ROOT --test-manifest $env:SPATIAL_DATA_ROOT\manifests\test_val2014.json)
python -m spcap prepare-data --images $env:SPATIAL_DATA_ROOT\images\train2014 --subset $env:SPATIAL_DATA_ROOT\work\subset_train.json --split train --out $env:SPATIAL_DATA_ROOT\work\cap_train --limit 50   # gate first (v3: expect 0% skipped, truncation informational)
python -m spcap prepare-data --images ...\train2014 --split train --out ...\work\cap_train
python -m spcap prepare-data --images ...\val2014 --subset ...\work\subset_val.json --split val --out ...\work\cap_val
python -m spcap prepare-data --images ...\val2014 --subset ...\manifests\test_val2014.json --split test --out ...\work\cap_test
python -m spcap dedup --train-images ...\train2014 --train-subset ...\work\subset_train.json --val-images ...\val2014 --val-subset ...\work\subset_val.json
python -m spcap train --data ...\cap_train --images ...\train2014 --val-data ...\cap_val --val-images ...\val2014 --out runs\r1 --device cuda
python -m spcap evaluate --checkpoint runs\r1\checkpoint_best --data ...\cap_val --images ...\val2014 --train-data ...\cap_train --out docs\evaluation\r1_val.json
python -m spcap evaluate --checkpoint runs\r1\checkpoint_best --data ...\cap_test --images ...\val2014 --train-data ...\cap_train --out docs\evaluation\r1_test.json --split test --allow-test   # once, last
python -m spcap infer --checkpoint runs\r1\checkpoint_best some.jpg
```

Notes on the commands (checked against `--help`):

- `prepare-data` needs `--split {train,val,test}`; val and test also need `--subset` (val2014 holds both). It is
  resumable (raw detections cached under `<data_root>\work\raw\<detector>_<depth>`, change `--raw-dir` to move it).
  Rules and captions are re-derived from the raw cache, so a rule change does not need the GPU again.
- **Labels are rule v3 / caption format v3: non-exhaustive.** Captions describe the top 4 used objects only (any drop reason), stacks state no count (counting is not taught), a scene with used objects but no relation gets 'there is a X.' sentences, and only zero-object images are skipped. Records carry `complete` and `n_dropped`; `evaluate` reports `by_completeness`. See `docs/DATA_CARD.md`.
- `dedup` writes `manifests\exclude_near_duplicates.json` (pHash, Hamming distance <= 6 of 64 bits, `--max-distance` in 0..64). The default 6 is untuned, and dedup catches pHash-visible duplicates only: not crops, flips or heavy colour edits. The list records the sha256 of the train/val/test inputs; re-running `select-test` after `dedup` makes train and `evaluate --split test` refuse it until `dedup` is re-run. A split losing more than 20% of its images logs a warning, and the evaluation report records the dropped counts (`exclusion_stats`).
  Run it before the first `train` and before any test scoring: `train` and `evaluate` drop the listed val/test
  images (and warn when the file is missing); `evaluate --split test` refuses to run without it.
- `train` has `--resume`, `--max-steps`, `--device`; it refuses unpinned model revisions (`--allow-unpinned`) and a
  missing test manifest (`--allow-no-test-manifest`). `evaluate --split test` needs `--allow-test` and scores
  the whole split once. `infer` falls back to the CPU with a warning.
- `export-onnx` is still a stub and raises `NotImplementedError`.

## Structure

```
src/spcap/   config.py constants.py log_setup.py lineage.py cli.py infer.py
src/spcap/data/       detect.py depth.py relations.py captions.py subset.py assemble.py dedup.py
src/spcap/training/   data.py loop.py run.py
src/spcap/eval/       parse.py metrics.py baselines.py evaluate.py
configs/default.yaml  tunables; data_root from env SPATIAL_DATA_ROOT
constraints.txt       pinned ML stack (see Install)
docs/                 MODEL_CARD.md DATA_CARD.md EVAL.md
scripts/              fetch_images.py drop_report.py
```

## Licences

- This repository's code: MIT (see `LICENSE`). It ships no images, annotations or weights.
- Third-party models and data keep their own terms. Tags as read from the model and project pages on 2026-12-20:
  - ViT-base (`google/vit-base-patch16-224-in21k`): Apache-2.0.
  - GPT-2 (`openai-community/gpt2`): MIT.
  - ZoeDepth (`Intel/zoedepth-nyu-kitti`): MIT.
  - torchvision: code BSD-3-Clause. Its README says pretrained weights may carry terms derived from their training data,
    and that checking permission for your use is your responsibility.
  - COCO: annotations CC BY 4.0. The COCO Consortium does not own the image copyrights; use of the images must follow
    the Flickr Terms of Use.

## Citation

G. Papadopoulos, P. Drakoulis, A. Ntovas, A. Doumanoglou and D. Zarpalas, "SADAMB: Advancing Spatially-Aware
Vision-Language Modeling Through Datasets, Metrics, and Benchmarks", *Computers* 14(10), 413, 2025.
[doi:10.3390/computers14100413](https://doi.org/10.3390/computers14100413)

## Conventions

No paths, secrets or work at import time. Seeded steps. Data, runs and weights stay out of git.
Anything not run is reported as not run.
