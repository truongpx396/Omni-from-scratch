# Bonus 01: the depth-transformer Talker (optional)

The chapter's Talker writes K codes per step with the delay pattern. Moshi and Qwen3-Omni use a
**depth transformer** instead: a big temporal transformer reads frames over time and gives one
vector per frame; a small transformer then writes that frame's K codes one after another, each
conditioned on the codes before it.

Build it from the chapter's parts:

1. Temporal model: Chapter 06's blocks over frames; each frame's input is the sum of its K code
   embeddings (as in the chapter's Talker).
2. Depth model: 2 small blocks over K positions; input k is the temporal vector plus the embedding
   of code k − 1; output k predicts code k. Use `flatten_frames` from exercise ch17.e3 to build the
   targets.
3. Compare with the delay-pattern Talker on tone speech: accuracy of codebooks 2 to K, and time per
   frame. The depth model sees each frame's codes exactly, at the cost of K small steps per frame.
