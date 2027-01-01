# Glossary

Every term the curriculum uses, in plain words. The chapter in brackets is where it first appears.

**AdamW.** The standard optimizer for transformers. It adapts the step size for each weight and
adds weight decay. [05]

**Advantage.** How much better an answer scored than expected; in group relative policy
optimization, its reward minus its group's mean, divided by the group's spread. [12]

**Alignment stage.** Training only the projector of a multimodal model, with the encoder and the
language model frozen, so image or sound features learn to look like words. [13]

**All-reduce.** A collective that sums (or averages) a tensor across all ranks and gives every rank
the result. [10]

**All-to-all.** A collective where each rank sends a different piece of its data to every other
rank. [10]

**Attention.** A layer that lets each token gather information from other tokens, weighted by how
well they match. [03]

**Autograd.** Automatic differentiation: the machinery that computes every gradient in one backward
pass. [01]

**Backchannel.** A short sound such as "mm-hm" that a listener makes while the other person talks,
to show they follow. [18]

**Barge-in.** The user speaking while the assistant talks; a good assistant stops at once and
listens. [18]

**Barge-in handling.** A server stopping its spoken answer as soon as the user interrupts, by
message or by speaking. [23]

**Base model.** A pretrained model that continues text; it has not been taught to follow
instructions or chat. [11]

**Batch.** A group of examples processed together in one step. Bigger batches use more memory. [01]

**Best of n.** Sampling n answers and keeping the best one by a reward; the gap to a single answer
shows what reinforcement learning could gain. [21]

**bf16 (brain floating point).** A 16-bit number format with the range of normal 32-bit numbers but
fewer digits. GPUs do its math several times faster. [08]

**Binding.** Tying the right attribute to the right object, such as the color to its shape. Small
vision models often get the parts right and the pairing wrong. [13]

**Bitrate.** Bits per second a codec keeps: codebooks per frame × log2(codebook size) × frames per
second. [16]

**Bootstrap interval.** An estimate of a score's uncertainty: resample the test items with
replacement many times and read off the middle 95% of the scores. [22]

**Boundary artifact.** A checkpoint or dataset you can download at the start of a chapter. It lets
you start that chapter without doing the earlier ones.

**Broadcasting.** Combining tensors of different shapes by repeating the smaller one, such as a
column plus a row giving a table. [01]

**Bubble.** The idle time at the start and end of a pipeline-parallel step, while stages wait for
work. [10]

**Byte-pair encoding (BPE).** A tokenizer that starts from bytes and repeatedly merges the most
frequent neighboring pair into a new token. [02]

**Causal mask.** A grid that stops each token from looking at the tokens after it. [03]

**Chain rule.** The rule for gradients of nested formulas: multiply the rates of change along the
way. [01]

**Chat template.** The fixed format that turns a list of messages into one token stream, with
special tokens marking each role. [11]

**Checkpoint.** A saved copy of a model's weights and training state. You can resume training from
it or use it later. [05]

**Chunk.** A piece of text, such as a word with its leading space, that merges never cross. [02]

**Classifier-free guidance (CFG).** Extrapolating a generator's prediction from "no condition"
toward "this condition" by a scale factor, to follow the condition more strictly. [19]

**Code point.** The number that identifies a character, such as 233 for é. [02]

**Codebook.** The learned list of vectors a quantizer snaps to; a vector's code is the index of its
nearest entry. [16]

**Codec (neural).** An autoencoder with a quantizer that turns sound into a few codes per frame and
back. [16]

**Collective.** An operation that every process of a group calls together, such as all-reduce or
all-gather. [10]

**Commitment loss.** A loss that pulls an encoder's outputs toward their codebook entries, so they
do not drift away. [16]

**Compute-optimal training.** Splitting a compute budget between model size and data so the loss is
lowest. The usual rule is about 20 tokens per parameter. [09]

**Config.** A small settings file that a run reads. Any value can be changed from the command
line. [00]

**Connectionist Temporal Classification (CTC).** A loss for sequence labels without alignments: a
model predicts a label or a blank per frame, and every spelling that reads as the target counts.
[14]

**Contamination.** Test data that leaked into training, which inflates scores; found by shared word
sequences. [22]

**Context parallelism.** Splitting a long sequence across devices; attention passes key-value chunks
around a ring. [10]

**Continuous batching.** Letting finished requests leave a running batch and new ones join at once,
so no row idles. [23]

**Cosine decay.** A learning-rate schedule that glides from the peak down to a floor along half a
cosine wave. [05]

**Cross-entropy loss.** The negative log of the probability the model gave to the true answer,
averaged over examples. [01]

**Data parallelism.** Every device holds the whole model and a slice of the batch; gradients are
averaged across devices. [10]

**Dead code.** A codebook entry that no input picks; quantizers restart such entries on real inputs.
[16]

**Decontamination.** Removing training documents that share long word sequences with a test set, so
test scores stay honest. [07]

**Delay pattern.** Shifting codebook k of every frame right by k steps, so a model writes all
codebooks at each step while finer ones still see coarser ones. [17]

**Derivative.** How much a result moves when one input is nudged a little. [01]

**Device mesh.** A grid of devices with named dimensions, such as data and tensor parallel, for
combining strategies. [10]

**Direct preference optimization (DPO).** Training on pairs of a better and a worse answer, raising
the better one relative to a frozen reference model. [12]

**Document mask.** An attention mask that stops tokens from attending across document boundaries in
a packed row. [07]

**Early exit.** Using only a model's first layers, plus its output layer, as a cheap draft model.
[23]

**Embedding table.** A grid with one learned vector per token, or per position. [04]

**Epoch.** One full pass over the training data. Large models often train for less than one epoch.

**Euler method.** Following a velocity field in small fixed steps: x becomes x plus velocity times
step size. [19]

**Evaluation.** Measuring the loss on held-out text the model never trains on. [05]

**Evaluation harness.** Code that loads a model, runs a set of tasks on it, and reports the scores
the same way every time. [22]

**Expert parallelism.** Placing different experts of a mixture-of-experts layer on different
devices, and routing tokens to them with all-to-all. [10]

**Faithfulness.** In Chapter 19, the share of a generated scene's four cells whose content matches
the caption. [19]

**Feed-forward block.** The part of a transformer block that widens each vector, applies a smooth
curve, and narrows it back. [04]

**Finite scalar quantization (FSQ).** Rounding each of a few dimensions to one of a few levels; a
quantizer without a codebook. [16]

**Floating-point operations (FLOPs).** Single multiplies or adds. Training costs about six per
parameter per token. [04]

**Flow matching.** Training a network to predict the velocity that carries noise to data along
straight lines; sampling follows that velocity. [19]

**Frame stacking.** Joining neighboring audio vectors into one wider vector, so a model reads fewer
sound tokens per second. The time version of pixel shuffle. [14]

**Full duplex.** Listening and speaking at the same time, like a phone call. [18]

**Full run.** The real-size version of a chapter's training. It needs the hardware listed in the
chapter.

**Fully sharded data parallel (FSDP).** Data parallelism that also splits the weights, gradients and
optimizer state across devices, gathering weights only when needed. [10]

**Fused kernel.** One GPU program that does several operations in a row, without writing the results
in between to memory. [08]

**Gaussian error linear unit (GELU).** The smooth curve used in transformer feed-forward blocks. [04]

**Gradient.** For each weight, how much the loss would change if that weight changed a little.
Training moves each weight against its gradient. [01]

**Gradient accumulation.** Adding up gradients from several small batches before one update, to get
a big batch's effect with less memory. [05]

**Gradient checkpointing.** Saving memory by recomputing a block's intermediate values during the
backward pass instead of storing them. [08]

**Gradient clipping.** Shrinking all gradients when their total size is too large, so one bad batch
cannot wreck training. [05]

**Group relative policy optimization (GRPO).** Reinforcement learning that samples several answers
per prompt and reinforces those that beat their group's average. [12]

**Grouped-query attention (GQA).** Attention where several query heads share one key head and one
value head. It shrinks the cache used while writing. [06]

**Half duplex.** Taking turns: only one side speaks at a time, like a walkie-talkie. [18]

**Hangover.** In voice detection, the number of quiet frames to wait before deciding that speech has
ended. [18]

**Heap.** A structure that always hands back its largest (or smallest) item quickly. [02]

**Hook.** A small function that does nothing by default, which a later chapter can fill in to
change training without editing it. [05]

**Inner monologue.** A text stream a speech model writes alongside its audio, naming the words it
says, which helps it plan. [18]

**Instruction tuning.** Supervised fine-tuning on conversations, so a base model learns to answer
instead of continue. [11]

**Intelligibility.** How well a speech recognizer can transcribe generated speech; a proxy for
speech quality. [22]

**Interleaving.** Ordering sound and picture tokens by time, in chunks, so a model reads them in the
order they happened. [15]

**Jaccard similarity.** The share of items two sets have in common: shared items divided by all
distinct items. [07]

**Key-value cache.** The stored keys and values of earlier tokens, so writing each new token needs
only one new step of attention. [06]

**Kullback–Leibler divergence (KL).** A measure of how far one probability distribution is from
another; post-training uses it to keep a model near its reference. [12]

**Latent.** A compressed representation of an input, such as the 8 × 8 × 4 numbers an autoencoder
makes from an image. [19]

**Latent attention.** Attention that caches one small vector per token and rebuilds keys and values
from it. DeepSeek calls it multi-head latent attention. [06]

**Layer normalization.** Resetting each vector to mean 0 and spread 1, then rescaling it with
learned weights. [04]

**Learning rate.** How big a step the optimizer takes on each update. Too big and training explodes.
Too small and it crawls. [01]

**Left padding.** Padding prompts at the start, so every prompt in a batch ends at the same
position. [23]

**Load-balance loss.** An extra loss that keeps a mixture-of-experts router from sending most tokens
to a few experts. [06]

**Locality-sensitive hashing (LSH).** Hashing that puts similar items in the same bucket, so only
items in a shared bucket need comparing. [07]

**Log-mel spectrogram.** Sound as a picture: loudness per mel band (rows) over time (columns), on a
log scale. The usual input of speech models. [14]

**Logits.** The raw scores a model outputs, one per possible next token. Softmax turns them into
probabilities. [04]

**Loss.** One number that says how wrong the model is. Training tries to make it smaller.

**Loss masking.** Setting the labels of tokens that should not be learned (such as the user's words)
to −100, so the loss skips them. [11]

**Low-rank adaptation (LoRA).** Fine-tuning a small low-rank change next to each frozen weight
matrix instead of the matrix itself; it can be merged in afterwards. [11]

**Mel scale.** A pitch scale that follows hearing: even below about 1,000 Hz, logarithmic above.
[14]

**Memory map.** Reading a file as if it were an array, without loading it all into memory. [05]

**MinHash.** A short signature of a set: the smallest hash under each of many random hash functions.
Matching entries estimate the Jaccard similarity. [07]

**Mixed precision.** Running most math in a 16-bit format and keeping sensitive parts, such as sums
in the loss, in 32 bits. [08]

**Mixture of transformers (MoT).** Giving each modality its own copy of some layers (such as the
feed-forward layers) while attention stays shared. [20]

**Mixture-of-experts (MoE).** A layer with many feed-forward experts, where a router sends each
token to only a few of them. [06]

**Modality balancing.** Choosing how much of each modality the training steps see, for example with
a sampler that keeps target shares. [20]

**Model FLOPs utilization (MFU).** The share of a device's peak speed spent on the model's own math.
Good GPU runs reach 30% to 50%. [08]

**Multi-head attention (MHA).** Several attention heads running side by side, each looking for
different patterns. [03]

**Multi-layer perceptron (MLP).** Layers of neurons in a row. [01]

**Multi-scale spectral loss.** A loss comparing spectrograms at several window sizes, on plain and
log magnitudes; used to train codecs. [16]

**Multimodal rotary positions (M-RoPE).** Rotary positions with three numbers per token, time, row
and column, so frames and sounds from the same moment share a time. [15]

**Muon.** An optimizer for weight matrices. It makes the momentum update orthogonal, so every
direction gets an equal push. [08]

**Neuron.** A weighted sum of inputs plus a bias, usually passed through a curve such as tanh. [01]

**On-policy.** Data sampled from the model being trained, so it shows the mistakes the model
actually makes. [12]

**Optimizer.** The rule that updates the weights from the gradients. AdamW is the usual choice.

**Packing.** Joining documents end to end and cutting the stream into full rows, so no compute is
wasted on padding. [07]

**pass@1.** The share of programming problems solved by a single attempt, checked by running tests.
[22]

**Patch.** A small square of an image, such as 16 × 16 pixels, flattened into one row of numbers. A
Vision Transformer reads patches like words. [13]

**Pipeline parallelism.** Splitting a model's layers into stages on different devices, fed with
micro-batches. [10]

**Pixel shuffle.** Merging each 2 × 2 block of neighboring patch vectors into one wider vector, so
an image costs four times fewer tokens. [13]

**Placeholder token.** A special token, such as `<|image|>`, that marks where media vectors go in a
prompt. It is expanded to one slot per media token. [13]

**Policy.** In reinforcement learning, the model that chooses actions; for a language model, the one
writing answers. [12]

**Power law.** A curve where each 10x of the input multiplies the output by the same factor. A
straight line on a log-log plot. [09]

**Prefetching.** Preparing the next batches in the background while the model trains on the current
one. [08]

**Prefill.** The first forward pass over the whole prompt, before tokens are written one by one.
[23]

**Pretraining.** Teaching a model to predict the next token on lots of ordinary text. [05]

**Profiler.** A tool that records every operation in a few steps, with its time, so you can see what
is slow. [08]

**Projector.** A small network that maps an encoder's vectors into a language model's space. [13]

**QLoRA.** LoRA on a base model stored in 4 bits, which cuts the memory for the frozen weights about
four times. [11]

**Query, key and value.** The three vectors each token makes in attention: what it looks for, what
it offers as a label, and what it hands over. [03]

**Query-key normalization (QK-norm).** Normalizing queries and keys before attention, which keeps
attention scores from growing too large. [06]

**Rank.** A process's number within a distributed job, from 0 to the world size minus one. [10]

**Reduce-scatter.** A collective that sums tensors across ranks and leaves each rank one slice of
the result. [10]

**Reference model.** A frozen copy of the starting model, used by DPO and GRPO to measure and limit
how far training moves. [12]

**Refusal.** A reply that declines a request; safety training teaches when to refuse and when not
to. [21]

**Report card.** The speedrun's `report.json`: scores per modality, latency, time, cost, and exactly
what ran. [22, 24]

**Residual connection.** Adding a layer's output to its input, so the original signal always has a
direct path. [04]

**Residual vector quantization (RVQ).** Several quantizers in a row, each quantizing what the ones
before it missed. [16]

**Reused component.** A small, openly licensed pretrained part (vision encoder, audio encoder or
speech codec) that the curriculum may use, with a from-scratch alternative. [13]

**Reward hacking.** A model scoring well on the reward as written while missing what was meant. [12]

**RMSNorm.** A simpler layer normalization: divide each vector by its root mean square, then scale.
[06]

**Rollout.** An answer sampled from the policy during reinforcement learning. [12]

**Rotary position embeddings (RoPE).** Encoding position by rotating each query and key by an angle
that grows with the position. [06]

**Sampling.** Picking the next token at random, following the model's probabilities. Greedy,
temperature, top-k and top-p are different ways to do it. [04]

**Scaling efficiency.** Throughput on N devices divided by N times the throughput on one. [10]

**Scaling law.** A fitted power law that predicts the loss of a bigger run from smaller ones. [09]

**Shard.** One of many fixed-size files that together hold a large dataset. [07]

**Short-time Fourier transform (STFT).** The frequency content of short overlapping slices of a
sound, one slice every few milliseconds. [14]

**Smoke run.** A tiny version of a chapter's run that finishes in under 10 minutes on a laptop. It
proves the code works, not that the model is good. [00]

**Softmax.** Turning a list of scores into probabilities that are all positive and add up to 1. [03]

**SpecAugment.** Hiding random time and frequency stripes of a spectrogram during training, so a
speech model does not rely on any single one. [14]

**Special token.** A token that is a signal, not text, such as end-of-text or the place of an
image. [02]

**Speculative decoding.** A draft model guesses several tokens and the main model checks them in one
pass, keeping its own exact output. [23]

**Speedrun.** One command that trains the whole omni model through stages S0 to S6 and writes a
report card. [24]

**Staged curriculum.** Training in stages, freezing some parts while others learn, such as aligning
new connectors before joint training. [20]

**Straight-through estimator.** Passing the gradient across a step that has none, such as rounding
or picking the nearest entry, as if it were the identity. [16]

**Supervised fine-tuning (SFT).** Continuing training on examples of the wanted behavior, such as
conversations. [11]

**Sweep.** A series of runs where one setting changes and everything else stays fixed. [09]

**SwiGLU.** A feed-forward block where one projection, passed through a smooth curve, gates another.
[06]

**Talker.** A small model that turns a language model's hidden states into codec frames: the
speaking half of a Thinker–Talker model. [17]

**Tensor.** A grid of numbers with a shape. [01]

**Tensor parallelism.** Splitting each layer's matrices across devices: column parallel, then row
parallel, with one all-reduce. [10]

**Text regression guard.** A check that fails a training run whose text score drops by more than a
tolerance. [21]

**Thinker.** The language model that reads the input and writes the answer, in a Thinker–Talker
model. [17]

**Tier.** A speedrun budget: smoke (a laptop), baseline (one 24 GB GPU for a day) or pro (8 H100
GPUs for 8 hours). [24]

**Time to first audio.** How long after a question the first sound of the answer plays; the latency
a listener feels. [17]

**Time to first token.** The time from a request to the first generated token. [22]

**Token.** A small piece of text, such as a word or part of a word. Models read and write tokens.
[02]

**torch.compile.** A PyTorch function that traces a model and fuses its operations into faster
kernels. [08]

**Track.** A path through the chapters that fits your hardware: laptop, single-GPU, scale-up, or
practitioner. [00]

**Unicode Transformation Format, 8-bit (UTF-8).** The common way to store text as bytes. [02]

**Variational autoencoder (VAE).** An autoencoder whose middle is a spread of likely points rather
than one point. The vector-quantized kind below keeps the name but uses codes. [16]

**Vector-quantized variational autoencoder (VQ-VAE).** An autoencoder with a vector quantizer in the
middle, so its input becomes a grid of codes. [16]

**Verifiable reward.** A reward that a program computes by checking the answer, such as comparing a
math result with the answer key. [12]

**Vision Transformer (ViT).** A transformer that reads image patches, with no causal mask and
usually a classification token. [13]

**Vision-language model (VLM).** A model that reads images and text and writes text: an encoder, a
projector and a language model. [13]

**Voice activity detection (VAD).** Deciding, frame by frame, whether someone is speaking. [18]

**Warmup.** Starting with a small learning rate and growing it over the first steps. [05]

**Warmup-stable-decay (WSD).** A schedule that warms up, stays at the peak, then drops in the last
part of training. [05]

**Weight decay.** Gently pulling weights toward zero during training, which helps the model
generalize. [05]

**Weight tying.** Using the token embedding table as the output layer too. [04]

**Weight-only quantization.** Storing weights in fewer bits (such as 8 or 4) and turning them back
into floats for each matrix product. [23]

**Word error rate (WER).** The fewest word substitutions, deletions and insertions that turn a
transcript into the reference, divided by the reference's word count. [14]

**World size.** The number of processes in a distributed job. [10]
