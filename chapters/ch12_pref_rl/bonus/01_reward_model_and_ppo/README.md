# Bonus 01: a reward model and PPO (optional)

The chapter's rewards come from a checker. Most chat tasks have no answer key, so the classic
recipe (InstructGPT) first trains a **reward model** on human preference pairs, then optimizes the
policy against it with **proximal policy optimization (PPO)**.

Build it from the chapter's parts:

1. **Reward model:** Chapter 06's model with its output layer replaced by one number per sequence
   (read at the last token). Train it on the chapter's preference pairs with the Bradley–Terry
   loss: `-logsigmoid(r(chosen) - r(rejected))`. Check its accuracy on held-out pairs.
2. **Value model:** a second copy that predicts the reward still to come at each token. PPO uses
   it instead of GRPO's group mean, which costs a second model in memory.
3. **PPO:** sample one answer per prompt, score it with the reward model, compute per-token
   advantages with generalized advantage estimation, and reuse the chapter's clipped loss and KL
   penalty.

Compare with GRPO on the same budget. You should find PPO slower and more sensitive to settings, and
the reward model easier to hack than the checker: that is why verifiable rewards became popular for
reasoning.
