# Evaluation plan: spatial-captioning

Status: one run evaluated on val and test (results in the README). No hand-checked set yet.

- Held-out COCO val images only; split manifest must show no overlap with training images.
- Splits: **val** = greedy subset of val2014, labelled **rebalanced** (class cap, per-multiset cap, geometry
  targets; not the natural distribution), used for early stopping and checkpoint choice only. **test** = random iid
  sample of the eligible val2014 images not in the val subset (`manifests/test_val2014.json`, 1000 images, fixed
  constants `TEST_N=1000`, `TEST_SEED=42`, `TEST_SALT="test"` in `data/subset.py`, independent of the config seed and
  recorded in the manifest meta), disjoint from val and train by id and file
  name, scored once; this is the natural-distribution number. Every sample record carries `split`, `image_id`,
  `coco_id`, `image_file`, `language`, `rule_version`, `caption_format`.
- Ground truth: the same rules (measures agreement with rule-based labels, not truth) plus a small hand-checked
  set (not built yet), labels flagged by who produced them.
- Primary metric (`src/spcap/eval/`): the generated caption is parsed back into (subject, relation, object)
  triples by `parse.py` (the inverse of the v3 caption templates (bare-plural stacks, 'there is a X.' fallback; counted stacks are unparsable) over the display-name vocabulary, COCO classes) and
  compared with the record's `triples` (the rule labels actually stated in the reference caption). A triple is right
  only if subject, relation and object all match. Triples are counted as a **multiset**: a sentence repeated N times
  earns one hit and N-1 false positives (so a repetition loop does not score precision 1.0; `n_duplicate_triples`
  and `n_duplicate_images` are reported). Reported with `metrics.py`: per-relation precision/recall/F1 and support;
  **macro and micro are co-primary**: macro = mean over the relations that occur in the references (a relation that
  is only predicted is not in it), micro = all triples pooled (it counts predicted-only relations); both are in the
  report's `headline`. Stack P/R is scored as (class, kind) items (`h` side by side, `v` one on top of the other,
  `z` one in front of the other): v3 references state no count, so a counted stack ("two cups side by side") is
  **unparsable** and counted as such, not ignored. Object-mention P/R is over distinct class names. The `objects`
  metric depends on scene geometry: the 'there is a X.' fallback (which names objects) fires only when the reference has
  no relation or stack sentence, so a scene with relations names only the objects in them. 95% percentile bootstrap CIs over images (1000 resamples, seeded from the config seed) for
  every metric, plus **paired** CIs of the difference model minus B1 and model minus B0 on the headline metrics
  (`paired_difference`; all systems share the same resampled image indices). A ratio with a zero denominator is 0.0
  and the support is shown beside it. This measures agreement with the rules, never real-world accuracy.
- Unparsable output: a generated sentence that matches no template (or names a class outside the vocabulary, or has
  the wrong article) is counted (`n_unparsable_sentences`, `n_images_with_unparsable`, `n_sentences`), never dropped;
  it simply yields no triple, so it lowers recall. Empty generations are counted (`n_empty`). `n_truncated` counts
  generations that hit `max_new_tokens` without eos (decode length = `ceil(2 * model.max_caption_words) + 1`, capped at
  `train.max_target_tokens`: HF counts the generated eos in `max_new_tokens`, and training labels, eos included, never
  exceed that cap; 50 words gives 96; greedy, no sampling). Inference runs in float32 (recorded as
  `decode.precision`), whatever dtype the checkpoint was saved in.
- **`by_completeness`** (per system, next to the overall scores): the same metrics over records with `complete` true
  (nothing was dropped from the scene) and false (some detected object was hidden from the caption). The two
  `n_images` add up to the number of records. v3 captions are non-exhaustive, so recall against the reference is
  over the used objects only. **Descriptive only**: the split is confounded with scene simplicity (only ~8.5% of
  scenes are complete, and they are the simple ones), so a gap is not a causal effect of hidden objects. Same seed as
  the overall CIs. An empty part (for example every record complete) has `n_images` 0 and empty `ci95`.
- Refusals: `read_eval_records` needs `complete == (n_dropped == 0)` and `n_dropped == n_detected - n_used`; a
  checkpoint whose `train.manifest.json` records another `rule_version`/`caption_format` than the current ones is
  refused. **Zero-object images** in the test manifest have no record (no caption), so `evaluate --split test`
  refuses (records must equal the manifest): count them before the held-out run.
- Baselines, both fitted on **train records only** (the code refuses any other split): **B0** the most frequent
  train caption for every image (text-only); **B1** the class-pair prior: given the gold object list (the names of
  the reference caption, information the model does not have) it states the most frequent train triple of each pair
  of classes present. B1 states no stacks and its object score is trivially perfect, so B1's object and stack rows
  are marked `not_comparable` and left out of comparisons. They show how much of the score is text/class statistics
  rather than the picture. **Prior shift:** B0 and B1 are fitted on the *rebalanced* train subset; the test split is
  the natural distribution, so on test they are text-only floors fitted on another distribution, not tuned
  baselines (the report's `split_note` says so).
- Secondary: pure-Python corpus BLEU-4 (lowercased word tokens, one reference, no smoothing). CIDEr is not computed
  (no new dependency; `pycocoevalcap` was declined).
- Commands: `python -m spcap evaluate --checkpoint <run>/checkpoint_best --data <val prepare-data dir> --images <dir>
  --train-data <train prepare-data dir> --out docs/evaluation/<run>.json` (val by default). `--split test` also needs
  `--allow-test`: it is logged loudly, scored once after the checkpoint is final, **refuses `--limit`**, and the
  records must equal the test manifest exactly (same count and ids; the error names missing and extra ids; the
  report records the count and the sha256 of the sorted ids in `test_manifest_evidence`). The one exception: a
  manifest image with no record is allowed only if the test prepare-data `meta_index.csv` lists it with `n_samples`
  0 (it has detections but no eligible object, so no caption record exists); the rule does not depend on the model.
  The evidence then reports `n_images` (manifest minus exclusions, ids_sha256 over these), `n_scored`,
  `n_skipped_no_sample` and `skipped_ids`, so a run reads e.g. 999 scored of 1000. Val records must not be in
  the manifest. A null/unknown split, or a data dir whose manifest names another split, is refused. The checkpoint
  must hold `model.safetensors` (loaded with `use_safetensors=True`); its sha256 is recorded. The train data given
  as `--train-data` is compared with the fingerprint in `<run>/train.manifest.json`; a mismatch stops the run unless
  `--allow-train-data-mismatch` (then recorded as `train_data_matches_run: false`). A CUDA out-of-memory error says
  to use a smaller `--batch-size`. The JSON report holds the model ids and revisions, checkpoint weights sha256, data
  fingerprint and `data_sha256`, test manifest sha256, rule version, caption format, effort level (`--effort`), seed,
  split, `limit`, `n_images`, `n_unparsable`, `n_truncated`, decode settings (incl. `generation_config`, precision),
  library versions (torch, torchvision, transformers) and git commit/dirty flag, plus the three systems.
  `python -m spcap infer --checkpoint <dir> img.jpg ...` prints one JSON line per image; `--device auto|cpu|cuda`
  (cuda without CUDA falls back to the CPU with a warning). Real-checkpoint evaluation is NEEDS-HARDWARE: unit tests
  cover the parser, metrics, baselines and a CPU smoke run on a tiny random model only.
- Training recipe notes (`src/spcap/training/`): checkpoint choice is the epoch with the lowest val loss (rebalanced
  val); the `train` command refuses to run without the test manifest (unless `--allow-no-test-manifest`) and checks
  train/val against its ids and file names. AdamW weight decay (`train.weight_decay`) is applied to every parameter,
  biases and LayerNorm weights included (the original recipe did the same; the usual exclusion is not made), so it
  is part of what the reported numbers depend on.
- Results: one run, scored on val and once on test; numbers are in the README. The JSON reports are not in this
  repository.
