# Bonus 01: fitting long videos into a budget (optional)

One minute at 2 frames per second costs about 6,600 tokens (section 2). An hour costs 400,000.
Long-video models combine several ideas to fit:

1. **Fewer frames:** sample 0.5 to 1 frame per second, or choose frames where the picture changes
   (exercise ch15.e2).
2. **Fewer tokens per frame:** compress harder, for example 3 × 3 pixel shuffle, or pool frames in
   time (merge each pair of neighboring frames, as Qwen2-VL does with its 3-D patches).
3. **Smaller pictures:** 224 pixels is enough for many questions; tiles are for reading text.
4. **Sound cheaper than sight:** at 12.5 tokens per second, sound costs a quarter of 2 frames per
   second with 49 tokens each. Sound often tells you *when* to look.
5. **Memory:** summarize each chunk into a few tokens, and keep only the summaries of the past.

Try it: make 60-second synthetic clips with `make_clip(seed, seconds=60)`, and compare accuracy
and tokens for fixed sampling at 1 frame per second against change-based sampling with a cap of 16
frames. Plot accuracy against tokens; the best settings sit on the upper-left edge.
