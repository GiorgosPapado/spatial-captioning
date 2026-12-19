# Roadmap

Planned work, not results. Nothing here has been run unless the README says so.

## Where things stand

The model loses to the class-pair prior (test micro relation F1 0.125 against 0.282). Left/right is weakest
(F1 0.05 to 0.07 on val), and training overfits after epoch 3. The test split has been used once, so judge every
change below on val, and draw a new test split before reporting a new held-out number.

## 1. Find the cause

- Overfit a few hundred images. If left/right stays weak there, suspect the pipeline or the targets rather than scale.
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
