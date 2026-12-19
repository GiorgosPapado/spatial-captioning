# Model card: spatial-captioning

Status: one research model trained; weights are not published.

- Task: spatial captioning. Architecture: ViT-base encoder + GPT-2 decoder (VisionEncoderDecoder).
- Training data: rule-based labels (see DATA_CARD.md), not ground truth.
- Intended use: research on reproducing rule-derived spatial relations.
- Out of scope: any real-world spatial reasoning guarantee.
- Base-model licences: ViT-base Apache-2.0, GPT-2 MIT (per their model cards).
- Metrics: agreement with the rule labels, see README 'Results'. Test micro relation F1 0.125, below the class-pair prior (0.282). No accuracy claims.
- Limitations and biases: labels are detector and depth-model output with known noise (see DATA_CARD.md); the model overfits after epoch 3; biases not analysed.
