# Bonus 02: compare with lmms-eval (optional)

lmms-eval is the multimodal counterpart of lm-evaluation-harness: image, video and audio benchmarks
(VQAv2, MMMU, Video-MME, LibriSpeech and many more) behind one command.

1. Wrap Chapter 13's or 15's model in lmms-eval's model interface: a class with a `generate_until`
   method that takes images or video frames and a question.
2. Run one small benchmark both ways, for example a VQAv2 validation subset, against our
   `vqa-mini` scorer pointed at the same questions.
3. Compare answer normalization: lmms-eval applies the official VQA rules (numbers to digits,
   contractions, ten-annotator soft accuracy). Note how much each rule moves the score.

Report both numbers with their settings. A model that looks good on one harness and not the other
is a sign that the answer format, not the model, is being measured.
