# Glossary

Every term the curriculum uses, in plain words. Chapters add terms here when they introduce them.

**Batch.** A group of examples processed together in one step. Bigger batches use more memory.

**Boundary artifact.** A checkpoint or dataset you can download at the start of a chapter. It lets
you start that chapter without doing the earlier ones.

**Checkpoint.** A saved copy of a model's weights and training state. You can resume training from
it or use it later.

**Embedding.** A list of numbers that stands for a token. The model learns these numbers.

**Epoch.** One full pass over the training data. Large models often train for less than one epoch.

**Full run.** The real-size version of a chapter's training. It needs the hardware listed in the
chapter.

**Gradient.** For each weight, how much the loss would change if that weight changed a little. Training
moves each weight against its gradient.

**Learning rate.** How big a step the optimizer takes on each update. Too big and training explodes.
Too small and it crawls.

**Logits.** The raw scores a model outputs, one per possible next token. Softmax turns them into
probabilities.

**Loss.** One number that says how wrong the model is. Training tries to make it smaller.

**Optimizer.** The rule that updates the weights from the gradients. AdamW is the usual choice.

**Smoke run.** A tiny version of a chapter's run that finishes in under 10 minutes on a laptop. It
proves the code works, not that the model is good.

**Token.** A small piece of text, such as a word or part of a word. Models read and write tokens.
