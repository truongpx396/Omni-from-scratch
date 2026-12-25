# Bonus 01: meaning in the first codebook (optional)

A codec trained only to rebuild sound spreads meaning across all codebooks. A language model then
has to predict fine acoustic detail before it knows what it is saying. Mimi and SpeechTokenizer fix
this with **semantic distillation**: the first codebook's vectors, through a small projection, must
match the features of a speech encoder trained on meaning (WavLM, or Whisper's encoder).

Try it with this curriculum's parts:

1. Load the reused Whisper encoder (Chapter 14) as the teacher, frozen. Its features run at 50
   frames per second; average every 4 to get 12.5.
2. Add `distillation_loss` (exercise ch16.e3) on the first residual level to the codec's loss, with
   weight 0.1 to 1.
3. Compare: train Chapter 14's speech-in model on codes from both codecs, and measure which one it
   learns faster. The distilled first codebook should help.
