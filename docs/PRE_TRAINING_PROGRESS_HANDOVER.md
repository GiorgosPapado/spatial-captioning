# Progress handover: spatial captioning, before training

Updated 2026-12-22. All work described here is in `main`. This repository's public history starts from a snapshot, so commit IDs and the plan files under `docs/plans/` that this file or older results mention are not part of it. Data card: `docs/DATA_CARD.md`; roadmap: `docs/ROADMAP.md`.

## Where things stand

| Step | State |
|---|---|
| Rules v2, splits, resumable `prepare-data`, training stack, eval, dedup, pins, CI file | Built, reviewed, in `main` (Phases A-E) |
| Caption format v3 (non-exhaustive, class-pair sentences, no counts) | Built, reviewed (no blockers), in `main` |
| Pinned install on the GPU PC | Done and checked (see Environment) |
| Full `prepare-data` (train, val, test) | **Done 2026-12-18.** train 18,569 of 18,570 with samples, val 1,999 of 2,000, test 999 of 1,000 (one image per split has no objects); `budget_empty` 0; truncated 4.6% / 5.3% / 3.0% |
| `dedup` | **Done.** 0 images excluded in all three splits (`manifests/exclude_near_duplicates.json`). The test images had to be copied into `images/val2014`, because `dedup` hashes val and test from one folder |
| Pilot | **Done.** 20 steps 0.47 s each, bf16, 10 GB VRAM in use; kill and `--resume` at step 200 verified. It found a bug: `device: auto` returned `cuda` without an index and `torch.cuda.set_device` refused it (fixed: `cuda:0`) |
| Training `runs/v3_main` | **Done.** Early stop after 6 epochs (3,486 steps, about 30 min); best val loss 0.502 at epoch 3; train loss 0.32 at the end (overfits after epoch 3) |
| `evaluate` on val (`runs/v3_main/eval_val.json`) | **Done.** Model micro relation F1 0.082 (CI 0.074 to 0.090), stack F1 0.31, object F1 0.59. B0 (most frequent caption) 0.0; **B1 class-pair prior 0.240**, which is given the gold object list. The model beats B0 and loses to B1 on every relation |
| `evaluate --split test --allow-test` (`runs/v3_main/eval_test.json`) | **Done once, 2026-12-18, on a clean commit. The held-out run is spent: do not tune against it.** 999 of 1,000 images scored (id 279919 has no eligible object, so `prepare-data` wrote no sample; the report lists it in `skipped_ids`). Model micro relation F1 **0.125** (95% CI 0.111 to 0.140), stack F1 0.46, object F1 0.71. B0 0.0; B1 class-pair prior 0.282 (given the gold object list). Model minus B1 = -0.157 (CI -0.179 to -0.134). Same pattern as val; test is higher than val (0.082), partly because val is a rebalanced subset |

## Why v3 exists (the real-data gate result)

With v2 rules the 50-image gate dropped 47/50 images (94%) as incomplete, and the 400-image sample 366/400 (91.5%): a scene counted as complete only if no detected object was dropped, but COCO images have 3-16 detections and captions keep at most 4. Decision (user): make captions non-exhaustive. Under v3 0/50 and 0/400 images are skipped (only an image with no kept object can be), budget_empty 0, identical hash on rerun. `n_big_items` stays 4: the 400-image sweep gave 4.3/20/31/40% of captions cut by the word budget for n = 4/5/6/8, and a budget cut only omits whole trailing sentences, so truncation is informational. Counting is intentionally no longer taught. spatial-vqa keeps strict v2 and is unchanged.

Pixel checks (one reader, the assistant, not independent): 10 images (8 true) and 12 nested-box stack captions (11 true). Found: one false stack sentence from duplicate boxes (one cat on one car, two 'car' boxes), detector label noise (a walking stick as 'baseball bat', a bouquet as 'potted plant', pork/bread as 'sandwich'). 55 of 220 stack captions have a same-class box nested >= 80% in another, an upper bound on duplicate stacks. Decision: no nested-box filter. All in `docs/DATA_CARD.md`.

## Environment on this PC

- Repo venv `.venv` (gitignored): torch 2.14.1+cu126, torchvision 0.29.1+cu126, transformers 5.22.2 (the pin; the earlier 5.27.1 doubt is closed, the suite passes on it), CUDA `nms` works. RTX 3060 12 GB; other apps sometimes hold most of the GPU memory (it was 11.8 GB used once and the run slowed to 0.7 images/s; at 2.5 images/s with ~5 GB used).
- **torchvision 0.29.1, not the handover's 0.29.0** (0.29.0 needs torch 2.14.0). It works here; the owner has not explicitly confirmed the choice.
- Each new shell needs `SPATIAL_DATA_ROOT`: `$env:SPATIAL_DATA_ROOT = "<data root>"`.
- C: had ~38 GB free on 2026-12-17 (it was ~136 GB earlier): watch it. Checkpoints plus the raw cache grow.
- Data root (`$SPATIAL_DATA_ROOT`): `annotations/`, `images/train2014` (18,570), `images/val2014` (2,000), `images/test2014` (this repo's 1,000 test images **plus 1,001 stale images from spatial-vqa's older split**; only the manifest's files are used), `weights/hf` (ZoeDepth etc., plus the pinned ViT/GPT-2 only after the first training run downloads them), `work/` (subsets, `raw/` detection cache, `cap_*` outputs), `manifests/test_val2014.json` (sha256 `cb6cdb44...`).
- `work/qa_*`, `runs/`, `splits/test_val2014.json` are from spatial-vqa: this repo's test manifest does **not** match that old split (different image set), so the cross-repo sha comparison fails; re-align when back-porting.
- `work/subset_train.json` and `subset_val.json` were **overwritten** by this repo's `select-subset` (deterministic; the regenerated lists name only images already on disk, so contents are very probably identical to the old ones).
- Stale outputs safe to delete: `work/cap_gate*`, `work/cap_gate400*`.

## Resume the labelling run

`prepare-data` is resumable: raw detections are cached per image under `work/raw/torchvision_maskrcnn_v2_hf_zoedepth_nyu_kitti`, rules and captions are re-derived from the cache. It needs ~21,570 raw records (train 18,570 + val 2,000 + test 1,000). Check progress with the number of files in the raw folder; ~7,400 were cached at 2026-12-18 early. ~2.5 images/s, so a few hours. Do not run two copies at once (shared raw dir). To (re)start, in the repo with the venv active:

```powershell
$R = "<data root>"; $env:SPATIAL_DATA_ROOT = $R
python -m spcap prepare-data --images $R\images\train2014 --subset $R\work\subset_train.json --split train --out $R\work\cap_train
python -m spcap prepare-data --images $R\images\val2014 --subset $R\work\subset_val.json --split val --out $R\work\cap_val
python -m spcap prepare-data --images $R\images\test2014 --subset $R\manifests\test_val2014.json --split test --out $R\work\cap_test
```

Each run prints stats. Expect: skipped (no kept object) near 0, `budget_empty` 0, `truncated` ~4% (informational), `raw_computed` 0 on the second pass. Stop and report if `budget_empty` > 0 or the skip rate is not near 0.

## Next steps

Labels, `dedup`, the pilot, training, the val evaluation and the single test evaluation are all done (table above). The model beats the most-frequent-caption baseline and loses to the class-pair prior on both splits. What remains: improve the model on val only. Any new test number is no longer held out. Also open:  the spatial-vqa back-port. The numbered steps below are what was run, kept for rerunning on another machine.

**Val error analysis (2026-12-19, `checkpoint_best`, 1,999 images, 5,380 gold triples; per-image detail in `runs/v3_main/val_error_analysis.json`; test untouched).**
- Loss chain: the model mentions the same two classes as only 23% of gold triples (1,256); exact matches 501 (9%). The gold captions choose their 4 objects by size and the model must guess the same ones (object F1 0.59).
- Given the right pair (1,736 predicted triples): 703 correct (40%), 431 direction-flipped (25%), 602 state an axis the gold caption does not mention (35%). The model predicts 6,843 triples against 5,380 gold.
- Per axis (correct / flipped): left-right 269 / 295 (**at chance**), above-below 273 / 71, behind-front 161 / 65. Not an augmentation bug (training has no flips) and the label rules treat x and y symmetrically. **Hypothesis, untested:** above/below and behind/front follow class habits that the class-pair prior also captures; left/right needs real localisation, which the model has not learned. Test it by comparing the model's above/below accuracy with the prior's on the same pairs.
- Orientation: in 191 cases the model stated a true fact with subject and object swapped; the exact-match scoring counts them as misses (recall 9.3% would be 12.9% if credited). The cause is the v3 format: the subject is the class with the smaller mask, which the model must infer.
- Overfitting: train loss 0.32 against val 0.50 at the end; val loss is best at epoch 3.
- Options, cheapest first: (1) report an orientation-invariant score next to the current one (no retraining); (2) a fixed subject order, for example alphabetical (a label-format change: needs a plan, relabel, retrain, and the test split is then not comparable); (3) lower learning rate or more regularisation; (4) more spatial signal for left/right (higher input resolution, longer training on that relation). Not started; the choice is open.

1. Check the three stats lines above. Then `python -m spcap dedup --train-images $R\images\train2014 --train-subset $R\work\subset_train.json --val-images $R\images\val2014 --val-subset $R\work\subset_val.json` (writes `manifests/exclude_near_duplicates.json`; pHash threshold 6 is untuned: look at the dropped counts, a split losing > 20% warns). Re-run it if `select-test` is ever re-run.
2. Pilot before the real run: 20-step `train --device cuda` with `num_workers` 0 vs 2, kill + `--resume` and compare, record VRAM and s/step (a real Hugging Face download with the pinned ids happens here; the pins were read from the HF API, never verified offline). Use `--device cuda` so a missing GPU fails loudly.
3. Train (`README.md` has the commands), then `evaluate` on val; `evaluate --split test --allow-test` **once, last** (done). A manifest image with no sample (n_samples 0 in the test `meta_index.csv`) is accepted and reported as skipped; any other gap still refuses.
4. Training defaults (15 epochs, batch 16 x accum 2, lr 5e-5, bf16, patience 3) are the handover recipe, untuned; the pilot decides.

## What the code does (behaviour summary)

- **Rules v3** (`relations.py`): `depth_diff` 1.5, `min_score` 0.6, left/right suppressed for nested boxes (`container_iom` 0.8). Subset selection uses the dataclass default `n_big_items` 4, pinned by a test, so the test-pinned subsets and the test manifest are unchanged.
- **Captions v3** (`captions.py`): no completeness gate; one sentence per class pair (subject = the class whose largest instance is smaller, relations unioned over instances, an axis with both directions is not stated); stack sentences are bare plurals ("cups side by side"); 'there is a X.' fallback; word budget drops whole trailing sentences; records carry `complete`, `n_dropped`, `triples`, `truncated`, `n_sentences_dropped`.
- **Splits** (`subset.py`, `cli.py`): `select-test` writes `manifests/test_val2014.json` (1000 images, seed 42); `prepare-data --split` mandatory; disjointness checked against the test manifest; outputs LF-only; lineage inputs hashed.
- **Dedup** (`data/dedup.py`): pHash across splits, priority train > test > val, list bound to the sha256 of its input manifests, `train`/`evaluate` refuse a list built from another test manifest; a changed list is refused on resume. It catches pHash-visible duplicates only (not crops, flips, heavy colour edits).
- **Training** (`src/spcap/training/`): run-control keys outside the config hash, warmup+cosine LR per step (fp16 overflow-skipped steps no longer advance it), per-epoch val, best checkpoint on val loss, early stopping, `weights_only=True` resume, seeded loader, precision/device mismatch refused on resume. Encoder ViT `b4569560a39a0f1af58e3ddaf17facf20ab919b0`, decoder GPT-2 `607a30d783dfa663caf39e06633721c8d4cfcd7e`. `train` refuses to start without the test manifest unless `--allow-no-test-manifest`.
- **Eval** (`src/spcap/eval/`): parser inverts the v3 templates (a counted stack is unparsable); multiset triple P/R/F1; bootstrap CIs; baselines fitted on train only; `by_completeness` (descriptive, confounded with scene simplicity: only ~8.5% of scenes are complete); refuses v2 records and checkpoints trained under another rule/caption version.

## Evidence (2026-12-17, before the public snapshot)

`ruff check .` pass; `git diff --check` clean; `pytest -q -m "not slow and not gpu"` 387 passed in the repo venv (torch 2.14.1+cu126, transformers 5.22.2). Not run: `make` targets (not installed), mypy (not configured). CI status on GitHub was not checked for this update.

## Open items

- Detector weight hashes not recorded; Mask R-CNN weights go to the default torch hub cache, not `<data_root>/weights/torch`; no pinned depth `revision` hash (the key is accepted).
- mypy / a `typecheck` target and `contracts/` undecided. `constraints.txt` leaves pillow, scipy, scikit-learn, pydantic-settings, pyyaml unpinned: replace it with `pip freeze` after a good install.
- **spatial-vqa back-port**: it has none of the rules v2 / splits / resume / dedup / training fixes (and keeps strict v2 captions). The `select-test` manifest sha256 differs from its old split. A formatter reflowed whole files in the earlier commit, so that diff is noisier than the real change.

## Known approximations

- Labels are rule-based detector output, not ground truth: report agreement with the rules, not real-world accuracy. Detector label noise is documented in the data card.
- Raw-cache reuse checks image size and header dimensions, not a sha256.
- Val subset is rebalanced; only the random test split gives the natural-distribution number; B0/B1 baselines are fitted on the rebalanced train subset (prior shift, `EVAL.md`).
- Inference runs in fp32 whatever the training precision; train/eval numerical skew is not measured.
- Not verified: near-duplicates beyond pHash.

## Handover 2026-12-21: image recovery

For whoever continues (another session or PC). **Nothing below has been built or run; every phase is NOT STARTED.** The full plan (decisions 1-15, phases A-7) is kept outside this repository. The sibling spatial-vqa plan is also kept outside it. Paths below are relative to `$SPATIAL_DATA_ROOT` (shared with spatial-vqa). Set it in each shell; never write a host path into a file.

### Current state (MEASURED unless marked)

- COCO 2014 annotations: train 82,783 / val 40,504 images. Eligible after the quality filters: train 35,610 / val 17,289 (`work/subset_report.md`). First failing rule, train: instance_count 23,524, too_crowded 9,441, near_full_image_box 6,246, has_crowd_annotation 6,232, min_resolution 1,730.
- Selected train: 18,570 of 20,000 requested. The greedy skipped 14,119 (multiset cap) + 2,921 (duplicate layout) = 17,040 = 35,610 - 18,570. The pool ran dry because of the caps, not `n_train`.
- Val subset 2,000. Test v1 = 1,000 images (`manifests/test_val2014.json`, seed 42), scored once on 2026-12-18 (spent).
- Shared raw cache `work/raw/torchvision_maskrcnn_v2_hf_zoedepth_nyu_kitti/`: **21,570** per-image JSON files, read 2026-12-21 = 18,570 train + 2,000 val + 1,000 test v1, every id matches the three manifests, none extra. Each file has `objects[{uid,label,box,area,depth,score}]` before any rule. The "18,170" figure that came up in discussion is not in this repo's docs and does not match the folder.
- `v3_main` (rule v3, caption format v3) loses to the class-pair prior B1 on every relation: val F1 0.082 vs 0.240; test 0.125 vs 0.282. Per axis on val: left-right 269 correct / 295 flipped, above-below 273 / 71, behind-front 161 / 65. Whether relation words follow class priors rather than geometry is a hypothesis; Phase A tests it.
- Not measured: how many of the `instance_count` rejects have 7-10 qualifying instances (the ~20k figure is an estimate); the mix after the caps are relaxed; labelling speed (2.5 images/s in this handover vs 2.8 s/image in spatial-vqa's 50-image probe).

### Owner decisions (2026-12-21)

1. `max_instances` 10 for new train images only; `subset.max_instances` stays 6 for val, test v1, test v2.
2. GPU budget unlimited; phases stay resumable and cheapest first.
3. Left/right rule relaxation (Phase 7, rule version `v3-lr1`) is included; v3 stays the definition for val, dev2 and test.
4. `n_train` as large as the filters allow; `person` may exceed the 25% class cap; **no person share cap** (check the histogram after selection).
5. Incremental: the 18,570 base train images stay fixed; new images are added.
6. Test v2 = ONE shared manifest of **2,500** images for both repos, drawn BEFORE the new selection under `max_instances` 6, excluding val and test v1. (The earlier 2,000 is superseded.)
7. For new images the multiset cap and the layout dedup are fully OFF.
8. This repo builds the shared `work/subset_train_mi10.json` and runs the single detect+depth GPU pass from the venv that wrote the existing raw cache (torch 2.14.1, torchvision 0.29.1, transformers 5.22.2). spatial-vqa builds its labels from the same raw records.
9. Val slice of 7-10-object scenes: 500 images, salt `val_mi10`, diagnostic only.
10. The assistant (an AI) is the single judge for the 100-pair left/right hand check (precision bar 0.9). This supersedes the earlier "owner judges". Label every hand-check number "AI single judge, by eye, no inter-rater check"; it is never ground truth.
11. The owner approves each phase; nothing starts until the owner says so. Order: Phases 1-4 (data), then training.
12. **Phase 0 (metric, guards, caption format v4): still undecided.** Recommended default: keep the existing metric, report v3 numbers, defer v4 until Phase 5. It affects reporting only.

### Phases (all NOT STARTED)

| Phase | What | Where | Status |
|---|---|---|---|
| A | Flip probe: `v3_main` on the 1,999 val images, original / hflip / vflip; left-right and above-below swap rates with bootstrap CIs (pre-registered: <= 20% class prior, >= 80% geometry) | CPU or GPU, inference only | NOT STARTED |
| 1 | Pool report (split `instance_count` rejects into too few / too many; dry run at `max_instances` 10 with the caps off) | CPU, annotation only | NOT STARTED |
| 1b | Draw test v2 (2,500, `max_instances` 6) | CPU | NOT STARTED |
| 2 | Incremental selection -> `work/subset_train_mi10.json`, plus the val slice | CPU | NOT STARTED |
| 3 | Fetch new images, held-out dedup (`manifests/exclude_expand_train.json`) | network + CPU (main session fetches) | NOT STARTED |
| 4 | Shared label pass: 200-image pilot, then all new train images, val slice, test v2 | **GPU**, NEEDS-HARDWARE, resumable | NOT STARTED |
| 5 | Train and evaluate, same recipe and seed as `v3_main` | **GPU** | NOT STARTED |
| 6 | Docs (DATA_CARD, EVAL.md, lineage) | CPU | NOT STARTED |
| 7 | Rule relaxation `v3-lr1` (lr_overlap 0.325 -> 0.2; variant b also drops the both-edges condition) | CPU + hand check, then GPU retrain | NOT STARTED |
| 0 | Metric, guards, v4 | decision | UNDECIDED |

### First steps

**Phase A.** Write `scripts/flip_probe.py` (new) plus a test on a synthetic caption pair. Load `runs/v3_main/checkpoint_best`, caption the 1,999 val images (greedy, the recorded decode settings) unflipped, horizontally flipped and vertically flipped, parse with `eval/parse.py`, and for every class pair stated in both the original and flipped output report: hflip left/right swap rate and above/below unchanged rate; vflip above/below swap rate; front/behind unchanged as a control. Bootstrap CIs. Save the generations and write `docs/evaluation/flip-probe-<date>.md`. A vflipped scene is out of distribution, so the vflip result is weaker evidence. No training, no label change. (The CLI has no flip option; the script is new. Unverified: whether `infer.py` can be called on in-memory flipped images.)

**Phase 1.** Add a report option (or script) that reads only the COCO annotations in `annotations/`: split the `instance_count` reject into `too_few_instances` and `too_many_instances` (report only), then dry-run the selection at `max_instances` 10 with `max_per_multiset: null`, `layout_dedup: false`. Output: eligible and selectable counts, class, tag, size and instance-count histograms, `person` share. Accept: at the old config the existing `work/subset_train.json` and `subset_val.json` are reproduced (same sha256, compare read-only) and the counts add up to 82,783 / 40,504. Add the `subset_expand:` config block (leave `subset.max_instances: 6`). Run `ruff check .`, `pytest -q -m "not slow and not gpu"` and `git diff --check` (unverified: `make` targets are not installed on the GPU PC, see Evidence above).

### What must NOT be done

- Never touch or score test v1 or test v2 until the very end (test v1 is already spent; test v2 is scored once, last).
- Never overwrite the shared `work/subset_train.json`, `work/subset_val.json`, `manifests/test_val2014.json` or `manifests/exclude_near_duplicates.json`. New files only.
- Dedup drops **new train images**, never test, val or val-slice images (`SPLIT_PRIORITY` train > test > val would otherwise drop test images).
- No label version mixing: one rule version and one caption format per training set; v3 references stay the primary score for any `v3-lr1` run.
- No concurrent `prepare-data` runs on the shared raw dir. On a raw-hash mismatch, stop; do not delete the shared cache.
- Do not tune against the val slice, test v1 or test v2.

### Cross-repo dependencies

- spatial-vqa reads `work/subset_train_mi10.json` (check its sha256) and the shared raw records; it keeps its own `QA_FORMAT_VERSION`. Same cap values (off) and same `v3-lr1` thresholds in both repos; record the name mapping in both DATA_CARDs (spatial-vqa would call it `RULES_VERSION` 3).
- spatial-vqa approves first; test v2 (2,500) is drawn once and shared. Captions go to a NEW out dir (`work/cap_train_mi10`); the base records must be byte-identical to `work/cap_train`.
- spatial-vqa's venv versions are unknown (unverified).

### Open items

- Phase 0 decision (above). Phase 7 variants and thresholds are the planner's choice, not owner-confirmed.
- Phase 4 stop rule: stop and report if `budget_empty` > 0, any caption is over the token cap (96), truncation on new images > 10%, p95 words > 50, or skip rate > 1%.
- Disk: the 10 GB free stop applies before the fetch; about 4-5 GB for ~27k images is an estimate. C: had ~38 GB free on 2026-12-17 (stale).
- `scripts/flip_probe.py`, `select-test --salt --exclude` and the `subset_expand` code do not exist yet (checked 2026-12-21: not in `scripts/`, and `select-test` in `cli.py` has no such options).

### How to verify

- Raw cache: count files in `work/raw/torchvision_maskrcnn_v2_hf_zoedepth_nyu_kitti/` (21,570 now) and compare ids with the three manifests.
- Counts: `work/subset_report.md`; sha256 of the shared subset and manifest files before and after every phase (must not change).
- Each phase: `ruff check .`, `pytest -q -m "not slow and not gpu"`, `git diff --check`; GPU phases are reported NEEDS-HARDWARE until run.
