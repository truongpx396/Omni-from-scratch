# Bonus 01: carry the learning rate across sizes with muP (optional)

The chapter's sweep used one learning rate for every width. Over a wide range of sizes that
breaks: the best learning rate moves as the model grows. The Maximal Update Parametrization (muP)
fixes that with three changes, measured against a small "base" width:

1. **Hidden weight matrices:** divide the learning rate by width / base width (for Adam).
2. **Output layer:** multiply its output by base width / width (or divide its learning rate).
3. **Attention scores:** divide by the head size instead of its square root.

Try it with this chapter's tools:

1. Sweep the learning rate (0.001 to 0.03, five values) at width 32 and at width 128, the usual
   way. Note how the best value moves.
2. Apply the three changes, and sweep again. With muP, the best value should stay about the same.
3. Use the width-32 value to train width 224 directly, and compare with the chapter's 10x run.

Further reading: "Tensor Programs V" (Yang and others, 2022), and the muP guides that came with
open models such as Cerebras-GPT. Chapter 08's Muon optimizer also transfers well across widths,
because its updates are already normalized.
