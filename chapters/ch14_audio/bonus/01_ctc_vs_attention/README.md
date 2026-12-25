# Bonus 01: CTC versus attention decoding (optional)

The chapter uses CTC: one prediction per frame, then merging. The other classic design is an
**attention decoder** (encoder-decoder, as in Whisper): a small decoder writes the transcript one
token at a time while attending to the encoder's frames. Section 9's speech-in language model is
this design, with a language model as the decoder.

| | CTC | Attention decoder |
|---|---|---|
| Output | one label per frame, merged | one token per step |
| Alignment | built in, monotonic | learned; can skip or repeat words |
| Speed | one pass, very fast | one step per token |
| Needs | at least one frame per output unit | nothing special |
| Strength | robust timing, streaming | uses context, punctuation, spelling |

Try it:

1. Train both on tone speech for the same number of steps. Compare word error rate and the steps
   each needs before the error drops. CTC starts learning at once; the decoder must first learn
   where to look.
2. Combine them, as many production systems do: add a CTC head to the encoder of the speech-in
   model and train with loss = attention loss + 0.3 × CTC loss. The CTC loss teaches the encoder
   alignment early, and the decoder learns faster.
