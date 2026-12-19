# Roadmap

Planned work, not results. Nothing here has been run unless the README says so.

## Where things stand

The model loses to the class-pair prior (test micro relation F1 0.125 against 0.282). Left/right is weakest
(F1 0.05 to 0.07 on val), and training overfits after epoch 3. The test split has been used once, so judge every
change below on val, and draw a new test split before reporting a new held-out number.

## Next step: overfit test for left/right

Question: can the model learn left/right from a few hundred images at all? Needs a GPU. Not run yet.

1. Label about 300 train images into a new folder: `python -m spcap prepare-data --images <train images> --split train --limit 300 --out <data root>/work/overfit_train`.
2. Copy `configs/default.yaml` to an untracked `overfit.yaml`. In `train:` set `patience: null`, `weight_decay: 0` and `epochs: 60` (starting values, untuned).
3. Train on those images, keeping the real val set as `--val-data`: `python -m spcap --config overfit.yaml train --data <data root>/work/overfit_train --images <train images> --val-data <val data> --val-images <val images> --out runs/overfit --device cuda`.
4. Score the **training** images. `evaluate` refuses train data, so this needs a short script around `spcap.infer`, `spcap.eval.parse` and `spcap.eval.metrics`.
5. Read the left and right F1 on those images:
   - High: the pipeline can carry the signal. Work on generalisation (more data, regularisation).
   - Low while other relations are high: suspect the input or the model (resolution, position information).
   - All low: suspect a bug in the targets, training or decoding. Fix that first.

## 1. Find the cause

- Compare captions for an image and its mirror, to see whether the model uses the picture for left/right at all.
- Score relations only for object pairs the model named correctly, to separate object errors from relation errors.

## 2. Improve the model (one change at a time)

- Regularise: freeze part of the encoder, lower the decoder learning rate, add image augmentation that keeps
  geometry (colour and blur; a flip must also swap left and right in the text).
- Try a higher input resolution or an encoder that keeps more spatial detail.
- Give the decoder the detected boxes or the depth map as input, and report it as a separate system, since it then
  sees part of what made the labels.
- Route left/right to the relation rules at inference time, as spatial-vqa does, and report it as a hybrid.
- Train on more images once the smaller runs beat the prior.

## 3. Improve the labels and the evaluation

- Build a small hand-checked set, labelled by a person, and report agreement with it next to agreement with rules.
- Re-tune the thresholds for this detector and depth model against that set.
- Measure duplicate detections and wrong class names, the two label defects seen so far.
- Repeat the main run with several seeds and report the spread.

## 4. Make it usable for yourself

- A small local demo: pick a photo, see the caption, the boxes and the depth behind each sentence.
- Implement `export-onnx` and check that CPU output matches PyTorch.
- Pin the depth model revision and record the detector weight hashes.
- Try your own photos. COCO-trained parts may do worse on them, so hand-check before relying on the output.

Check the model and data terms in the README before sharing weights or using this commercially.
