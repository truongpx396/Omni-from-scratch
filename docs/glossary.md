# Glossary

Every term the curriculum uses, in plain words. The chapter in brackets is where it first appears.

**AdamW.** The standard optimizer for transformers. It adapts the step size for each weight and adds
weight decay. [05]

**Advantage.** How much better an answer scored than expected; in group relative policy
optimization, its reward minus its group's mean, divided by the group's spread. [12]

**Alignment stage.** Training only the projector of a multimodal model, with the encoder and the
language model frozen, so image or sound features learn to look like words. [13]

**All-gather.** A collective where every rank receives the pieces held by all ranks, joined
together. [10]

**All-reduce.** A collective that sums (or averages) a tensor across all ranks and gives every rank
the result. [10]

**All-to-all.** A collective where each rank sends a different piece of its data to every other
rank. [10]

**Attention.** A layer that lets each token gather information from other tokens, weighted by how
well they match. [03]

**Attention head.** One set of query, key and value projections; multi-head attention runs several
side by side. [03]

**Audio connector.** The audio encoder, frame stacking and projector together: they turn a clip of
sound into vectors for the language model. [14]

**Autocast.** A PyTorch mode that runs each operation in the cheapest precision that is still safe,
such as bf16 for matrix products. [08]

**Autograd (automatic differentiation).** The machinery that computes every gradient in one backward
pass. [01]

**Backchannel.** A short sound such as "mm-hm" that a listener makes while the other person talks,
to show they follow. [18]

**Backward pass.** The sweep from the loss back through the network that computes every gradient
with the chain rule. [01]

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

**Blank.** The extra class in connectionist temporal classification that means "no new character
here". [14]

**Block (transformer block).** Attention followed by a feed-forward network, each with a
normalization and a residual connection; a transformer stacks blocks. [04]

**Bootstrap.** An estimate of a score's uncertainty: resample the test items with replacement many
times and read off the middle 95% of the scores. [22]

**Boundary artifact.** A checkpoint or dataset you can download at the start of a chapter. It lets
you start that chapter without doing the earlier ones.

**Broadcast (collective).** A collective that copies a tensor from one rank to all the others. [10]

**Broadcasting.** Combining tensors of different shapes by repeating the smaller one, such as a
column plus a row giving a table. [01]

**Bubble.** The idle time at the start and end of a pipeline-parallel step, while stages wait for
work. [10]

**Bundle.** A loaded checkpoint with everything needed to use it: the model, its tokenizer, its
config and its kind. [22]

**Byte.** A number from 0 to 255; computers store text as a sequence of bytes. [02]

**Byte-pair encoding (BPE).** A tokenizer that starts from bytes and repeatedly merges the most
frequent neighboring pair into a new token. [02]

**Bytes per token.** How many bytes of text one token covers on average; higher means the tokenizer
compresses better. [02]

**Caption.** A short sentence that describes a picture. [13]

**Causal mask.** A grid that stops each token from looking at the tokens after it. [03]

**Chain rule.** The rule for gradients of nested formulas: multiply the rates of change along the
way. [01]

**Chat template.** The fixed format that turns a list of messages into one token stream, with
special tokens marking each role. [11]

**Checkpoint.** A saved copy of a model's weights and training state. You can resume training from
it or use it later. [05]

**Chosen answer.** In a preference pair, the answer that was ranked better. [12]

**Chunk.** A piece of text, such as a word with its leading space, that merges never cross. [02]

**CIDEr.** A caption score that compares the word sequences of a caption with several reference
captions, weighting rare words more. [22]

**Classification (CLS) token.** An extra learned vector placed in front of the patches; it gathers a
summary of the whole image. [13]

**Classifier-free guidance (CFG).** Extrapolating a generator's prediction from "no condition"
toward "this condition" by a scale factor, to follow the condition more strictly. [19]

**Code.** The index of the codebook entry a vector quantizer picks; codes are the tokens of images
and sound. [16]

**Code point.** The number that identifies a character, such as 233 for é. [02]

**Codebook.** The learned list of vectors a quantizer snaps to; a vector's code is the index of its
nearest entry. [16]

**Codec (neural).** An autoencoder with a quantizer that turns sound into a few codes per frame and
back. [16]

**Codec token.** One code from a neural codec; a speaking model writes these and the codec's decoder
turns them into sound. [17]

**Collective.** An operation that every process of a group calls together, such as all-reduce or
all-gather. [10]

**Column parallel.** A linear layer split by output columns across ranks; each rank computes its
share of the outputs. [10]

**Commitment loss.** A loss that pulls an encoder's outputs toward their codebook entries, so they
do not drift away. [16]

**Completion.** The answer that follows a prompt; in fine-tuning data, the part the model learns to
write. [G]

**Compute-optimal training.** Splitting a compute budget between model size and data so the loss is
lowest. The usual rule is about 20 tokens per parameter. [09]

**Config.** A small settings file that a run reads. Any value can be changed from the command line.
[00]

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

**Dataset card.** A short page about a dataset: where it comes from, its license, its size and how
it was processed. [07]

**Dead code.** A codebook entry that no input picks; quantizers restart such entries on real inputs.
[16]

**Decontamination.** Removing training documents that share long word sequences with a test set, so
test scores stay honest. [07]

**Delay pattern.** Shifting codebook k of every frame right by k steps, so a model writes all
codebooks at each step while finer ones still see coarser ones. [17]

**Derivative.** How much a result moves when one input is nudged a little. [01]

**Device.** Where a tensor lives and is computed: the CPU, an Nvidia graphics card ("cuda") or an
Apple graphics chip ("mps"). [A]

**Device mesh.** A grid of devices with named dimensions, such as data and tensor parallel, for
combining strategies. [10]

**Direct preference optimization (DPO).** Training on pairs of a better and a worse answer, raising
the better one relative to a frozen reference model. [12]

**Document mask.** An attention mask that stops tokens from attending across document boundaries in
a packed row. [07]

**Draft model.** In speculative decoding, the small model that guesses the next few tokens. [23]

**Early exit.** Using only a model's first layers, plus its output layer, as a cheap draft model.
[23]

**Embedding table.** A grid with one learned vector per token, or per position. [04]

**Encoder.** The part of a model that turns an input such as an image or a sound into vectors. [13]

**Epoch.** One full pass over the training data. Large models often train for less than one epoch.

**Euler method.** Following a velocity field in small fixed steps: x becomes x plus velocity times
step size. [19]

**Evaluation.** Measuring the loss on held-out text the model never trains on. [05]

**Evaluation harness.** Code that loads a model, runs a set of tasks on it, and reports the scores
the same way every time. [22]

**Expert.** One of the feed-forward blocks in a mixture-of-experts layer; only a few run for each
token. [06]

**Expert parallelism.** Placing different experts of a mixture-of-experts layer on different
devices, and routing tokens to them with all-to-all. [10]

**Exponential moving average (EMA).** An average that weights recent values more, updated a little
at every step. [16]

**Faithfulness.** In Chapter 19, the share of a generated scene's four cells whose content matches
the caption. [19]

**Feed-forward block.** The part of a transformer block that widens each vector, applies a smooth
curve, and narrows it back. [04]

**Finite scalar quantization (FSQ).** Rounding each of a few dimensions to one of a few levels; a
quantizer without a codebook. [16]

**FlashAttention.** A fast attention kernel for graphics cards that computes the result in tiles and
never stores the full grid of scores. [03]

**Floating-point operations (FLOPs).** Single multiplies or adds. Training costs about six per
parameter per token. [04]

**Flow head.** The small transformer that predicts the flow-matching velocity for image latents from
a caption's hidden states. [19]

**Flow matching.** Training a network to predict the velocity that carries noise to data along
straight lines; sampling follows that velocity. [19]

**Format reward.** A small reward for answering in the expected format, which helps early in
training when few answers are right. [12]

**Fourier transform.** A way to measure how much of each frequency a signal contains. [14]

**Frame.** A short slice of a signal, such as 25 milliseconds of sound or one picture of a video.
[14]

**Frame stacking.** Joining neighboring audio vectors into one wider vector, so a model reads fewer
sound tokens per second. The time version of pixel shuffle. [14]

**Frequency.** How many times a second a sound wave repeats; high frequencies sound bright, low ones
deep. [14]

**Full duplex.** Listening and speaking at the same time, like a phone call. [18]

**Full run.** The real-size version of a chapter's training. It needs the hardware listed in the
chapter.

**Fully sharded data parallel (FSDP).** Data parallelism that also splits the weights, gradients and
optimizer state across devices, gathering weights only when needed. [10]

**Fused kernel.** One GPU program that does several operations in a row, without writing the results
in between to memory. [08]

**Gate.** A second branch whose output scales the main one element by element, so the layer can
switch parts of its signal on or off. [06]

**Gaussian error linear unit (GELU).** The smooth curve used in transformer feed-forward blocks.
[04]

**Generator.** A Python function that hands out items one at a time, so a program never holds the
whole dataset in memory. [07]

**Gradient.** For each weight, how much the loss would change if that weight changed a little.
Training moves each weight against its gradient. [01]

**Gradient accumulation.** Adding up gradients from several small batches before one update, to get
a big batch's effect with less memory. [05]

**Gradient checkpointing.** Saving memory by recomputing a block's intermediate values during the
backward pass instead of storing them. [08]

**Gradient clipping.** Shrinking all gradients when their total size is too large, so one bad batch
cannot wreck training. [05]

**Greedy accuracy.** The share of problems solved when the model always picks its most likely token.
[12]

**Group (GRPO group).** The several answers sampled for one prompt in group relative policy
optimization; each is compared with the group's mean reward. [12]

**Group relative policy optimization (GRPO).** Reinforcement learning that samples several answers
per prompt and reinforces those that beat their group's average. [12]

**Grouped-query attention (GQA).** Attention where several query heads share one key head and one
value head. It shrinks the cache used while writing. [06]

**Half duplex.** Taking turns: only one side speaks at a time, like a walkie-talkie. [18]

**Hangover.** In voice detection, the number of quiet frames to wait before deciding that speech has
ended. [18]

**Hann window.** A smooth bump that fades a frame's edges before the Fourier transform, so cutting
does not create false frequencies. [14]

**Hash.** A short fingerprint computed from data; equal inputs give equal hashes, so duplicates are
easy to find. [07]

**Heap.** A structure that always hands back its largest (or smallest) item quickly. [02]

**Hidden states.** The vectors a transformer computes for each token before its output layer. [17]

**Hook.** A small function that does nothing by default, which a later chapter can fill in to change
training without editing it. [05]

**Image connector.** The encoder, compression and projector together: they turn one image into a
fixed number of vectors for the language model. [13]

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

**Key.** The vector a token makes to say what it offers in attention; queries are compared with
keys. [03]

**Key-value cache.** The stored keys and values of earlier tokens, so writing each new token needs
only one new step of attention. [06]

**Kullback–Leibler divergence (KL).** A measure of how far one probability distribution is from
another; post-training uses it to keep a model near its reference. [12]

**Label.** The token the model should predict at a position; a label of −100 tells the loss to skip
it. [11]

**Language model.** A model that predicts the next token; in a multimodal model, the part that reads
every input and writes the answer. [13]

**Latency.** How long a user waits, such as the time to the first token or the first audio. [22]

**Latent.** A compressed representation of an input, such as the 8 × 8 × 4 numbers an autoencoder
makes from an image. [19]

**Layer.** Several neurons side by side that read the same inputs; networks stack layers. [01]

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

**Logits.** The raw scores a model outputs, one per possible next token. Softmax turns them into
probabilities. [04]

**Log-mel spectrogram.** Sound as a picture: loudness per mel band (rows) over time (columns), on a
log scale. The usual input of speech models. [14]

**Loss.** One number that says how wrong the model is. Training tries to make it smaller.

**Loss masking.** Setting the labels of tokens that should not be learned (such as the user's words)
to −100, so the loss skips them. [11]

**Loss scaler.** A multiplier on the loss that keeps small gradients from rounding to zero in 16-bit
floats. [08]

**Low-rank adaptation (LoRA).** Fine-tuning a small low-rank change next to each frozen weight
matrix instead of the matrix itself; it can be merged in afterwards. [11]

**Mask (attention mask).** A grid that says which tokens may attend to which; blocked pairs get no
attention. [06]

**Maximal Update Parametrization (muP).** A way to scale initialization and learning rates with
width, so the best settings for a small model carry over to a big one. [09]

**Mel filterbank.** A set of filters that sums frequency bins into bands spaced the way people hear.
[14]

**Mel scale.** A pitch scale that follows hearing: even below about 1,000 Hz, logarithmic above.
[14]

**Memory map.** Reading a file as if it were an array, without loading it all into memory. [05]

**Micro-batch.** A slice of a batch; pipelines send micro-batches one after another so every stage
keeps busy. [10]

**MinHash.** A short signature of a set: the smallest hash under each of many random hash functions.
Matching entries estimate the Jaccard similarity. [07]

**Mixed precision.** Running most math in a 16-bit format and keeping sensitive parts, such as sums
in the loss, in 32 bits. [08]

**Mixture of transformers (MoT).** Giving each modality its own copy of some layers (such as the
feed-forward layers) while attention stays shared. [20]

**Mixture weights.** How much of each data source a training run sees, as shares that add up to 1.
[07]

**Mixture-of-experts (MoE).** A layer with many feed-forward experts, where a router sends each
token to only a few of them. [06]

**Modality balancing.** Choosing how much of each modality the training steps see, for example with
a sampler that keeps target shares. [20]

**Model FLOPs utilization (MFU).** The share of a device's peak speed spent on the model's own math.
Good GPU runs reach 30% to 50%. [08]

**Moshi.** A full-duplex speech model that listens and speaks at every step in one transformer, with
a text inner monologue. [18]

**Multi-head attention (MHA).** Several attention heads running side by side, each looking for
different patterns. [03]

**Multi-head latent attention (MLA).** Attention that caches one small vector per token and rebuilds
keys and values from it. DeepSeek introduced it. [06]

**Multi-layer perceptron (MLP).** Layers of neurons in a row. [01]

**Multimodal language model.** A language model that also reads vectors from connectors in place of
placeholder tokens. [13]

**Multimodal rotary positions (M-RoPE).** Rotary positions with three numbers per token, time, row
and column, so frames and sounds from the same moment share a time. [15]

**Multi-scale spectral loss.** A loss comparing spectrograms at several window sizes, on plain and
log magnitudes; used to train codecs. [16]

**Muon.** An optimizer for weight matrices. It makes the momentum update orthogonal, so every
direction gets an equal push. [08]

**Neuron.** A weighted sum of inputs plus a bias, usually passed through a curve such as tanh. [01]

**Newton–Schulz iteration.** A few rounds of a cheap matrix polynomial that push every singular
value close to 1; Muon uses it. [08]

**Non-embedding parameters.** A model's weights without the token table, which is a lookup rather
than compute; scaling laws count these. [09]

**One forward, one backward (1F1B).** A pipeline schedule where each stage alternates one forward
and one backward micro-batch after a short warm-up, which keeps memory low. [10]

**Online softmax.** Computing a softmax piece by piece while keeping a running maximum and sum, so
the whole row never needs to be in memory. [10]

**On-policy.** Data sampled from the model being trained, so it shows the mistakes the model
actually makes. [12]

**Optimizer.** The rule that updates the weights from the gradients. AdamW is the usual choice.

**Orthogonal.** Of a matrix: it rotates or reflects without stretching any direction. [08]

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

**Position.** A token's place in the sequence; a model needs it because attention alone ignores
order. [04]

**Power law.** A curve where each 10x of the input multiplies the output by the same factor. A
straight line on a log-log plot. [09]

**Prefetcher.** A helper that prepares the next batches in a background thread while the model
trains on the current one. [08]

**Prefetching.** Preparing the next batches in the background while the model trains on the current
one. [08]

**Prefill.** The first forward pass over the whole prompt, before tokens are written one by one.
[23]

**Pretraining.** Teaching a model to predict the next token on lots of ordinary text. [05]

**Process group.** The set of processes that call collectives together in a distributed job. [10]

**Profiler.** A tool that records every operation in a few steps, with its time, so you can see what
is slow. [08]

**Projector.** A small network that maps an encoder's vectors into a language model's space. [13]

**Prompt.** The input a model answers: in fine-tuning data, the user's turn. [G]

**QLoRA.** LoRA on a base model stored in 4 bits, which cuts the memory for the frozen weights about
four times. [11]

**Query.** The vector a token makes to say what it looks for in attention. [03]

**Query, key and value.** The three vectors each token makes in attention: what it looks for, what
it offers as a label, and what it hands over. [03]

**Query-key normalization (QK-norm).** Normalizing queries and keys before attention, which keeps
attention scores from growing too large. [06]

**Rank.** A process's number within a distributed job, from 0 to the world size minus one. [10]

**Reduce-scatter.** A collective that sums tensors across ranks and leaves each rank one slice of
the result. [10]

**Reference log.** The loss curve a correct run produces, saved in a chapter's `expected/` folder
for you to compare with. [05]

**Reference model.** A frozen copy of the starting model, used by DPO and GRPO to measure and limit
how far training moves. [12]

**Refusal.** A reply that declines a request; safety training teaches when to refuse and when not
to. [21]

**Regular expression.** A text-matching pattern; tokenizers use one to cut text into chunks before
merging. [02]

**Rejected answer.** In a preference pair, the answer that was ranked worse. [12]

**Report card.** The speedrun's `report.json`: scores per modality, latency, time, cost, and exactly
what ran. [22, 24]

**Residual connection.** Adding a layer's output to its input, so the original signal always has a
direct path. [04]

**Residual (quantization).** What one quantizer missed; the next codebook quantizes it. [16]

**Residual vector quantization (RVQ).** Several quantizers in a row, each quantizing what the ones
before it missed. [16]

**Reused component.** A small, openly licensed pretrained part (vision encoder, audio encoder or
speech codec) that the curriculum may use, with a from-scratch alternative. [13]

**Reward.** A number that scores one answer; reinforcement learning makes high-reward answers more
likely. [12]

**Reward hacking.** A model scoring well on the reward as written while missing what was meant. [12]

**RMSNorm.** A simpler layer normalization: divide each vector by its root mean square, then scale.
[06]

**Role.** Who wrote a chat message: the system, the user or the assistant. [11]

**Rollout.** An answer sampled from the policy during reinforcement learning. [12]

**Rotary position embeddings (RoPE).** Encoding position by rotating each query and key by an angle
that grows with the position. [06]

**Router.** The small layer in a mixture of experts that scores the experts for each token and picks
the top few. [06]

**Row parallel.** A linear layer split by input rows across ranks; the partial results are summed
with an all-reduce. [10]

**Sample (audio).** One measurement of air pressure; audio files store thousands of samples a
second. [14]

**Sampled accuracy.** The share of problems solved when the model samples its tokens, as it does
during rollouts. [12]

**Sampling.** Picking the next token at random, following the model's probabilities. Greedy,
temperature, top-k and top-p are different ways to do it. [04]

**Scaling efficiency.** Throughput on N devices divided by N times the throughput on one. [10]

**Scaling law.** A fitted power law that predicts the loss of a bigger run from smaller ones. [09]

**Shard.** One of many fixed-size files that together hold a large dataset. [07]

**Shingle.** A run of a few consecutive words; two documents that share many shingles are
near-duplicates. [07]

**Short-time Fourier transform (STFT).** The frequency content of short overlapping slices of a
sound, one slice every few milliseconds. [14]

**Signature (MinHash signature).** A short list of numbers that summarizes a document's shingles, so
similar documents can be compared quickly. [07]

**Singular value.** How much a matrix stretches one direction; a matrix is orthogonal when all of
them are 1. [08]

**Smoke run.** A tiny version of a chapter's run that finishes in under 10 minutes on a laptop. It
proves the code works, not that the model is good. [00]

**Softmax.** Turning a list of scores into probabilities that are all positive and add up to 1. [03]

**SpecAugment.** Hiding random time and frequency stripes of a spectrogram during training, so a
speech model does not rely on any single one. [14]

**Special token.** A token that is a signal, not text, such as end-of-text or the place of an image.
[02]

**Spectrogram.** A picture of sound: how much of each frequency there is in each frame. [16]

**Speculative decoding.** A draft model guesses several tokens and the main model checks them in one
pass, keeping its own exact output. [23]

**Speedrun.** One command that trains the whole omni model through stages S0 to S6 and writes a
report card. [24]

**Spoken commands.** A synthetic speech source of short words such as "yes" and "stop", read in the
tone voice. [14]

**Spoken turn.** A user message whose content is audio. [21]

**Staged curriculum.** Training in stages, freezing some parts while others learn, such as aligning
new connectors before joint training. [20]

**State dict.** A dictionary of every weight in a model, by name; saving and loading a model means
saving and loading it. [A]

**State machine.** A program that is always in one of a few named states and moves between them on
events. [18]

**Straight-through estimator.** Passing the gradient across a step that has none, such as rounding
or picking the nearest entry, as if it were the identity. [16]

**Streaming.** Producing output piece by piece as soon as each piece is ready, instead of all at the
end. [17]

**Strided convolution.** A convolution that moves several steps at a time, so its output is shorter
than its input. [14]

**Supervised fine-tuning (SFT).** Continuing training on examples of the wanted behavior, such as
conversations. [11]

**Sweep.** A series of runs where one setting changes and everything else stays fixed. [09]

**SwiGLU.** A feed-forward block where one projection, passed through a smooth curve, gates another.
[06]

**Talker.** A small model that turns a language model's hidden states into codec frames: the
speaking half of a Thinker–Talker model. [17]

**Target model.** In speculative decoding, the big model that checks the draft model's guesses in
one pass. [23]

**Tensor.** A grid of numbers with a shape. [01]

**Tensor parallelism.** Splitting each layer's matrices across devices: column parallel, then row
parallel, with one all-reduce. [10]

**Text regression guard.** A check that fails a training run whose text score drops by more than a
tolerance. [21]

**Thinker.** The language model that reads the input and writes the answer, in a Thinker–Talker
model. [17]

**Thinker–Talker.** A speaking model in two parts: the Thinker writes text, and the Talker turns the
Thinker's hidden states into codec tokens. [17]

**Tier.** A speedrun budget: smoke (a laptop), baseline (one 24 GB GPU for a day) or pro (8 H100
GPUs for 8 hours). [24]

**Tiling.** Cutting a big image into tiles of the encoder's size and encoding each one, plus a small
view of the whole. [13]

**Time to first audio.** How long after a question the first sound of the answer plays; the latency
a listener feels. [17]

**Time to first token.** The time from a request to the first generated token. [22]

**Timestamp.** The time at which a frame or a sound occurs in a clip. [15]

**Token.** A small piece of text, such as a word or part of a word. Models read and write tokens.
[02]

**Token budget.** The most tokens a model may spend on an input, such as a video, before it must
sample or compress. [15]

**Tokenizer.** Anything that turns an input into discrete tokens: byte-pair encoding for text, a
quantizing autoencoder for images and sound. [16]

**Tokens per second.** How many tokens a model must write for one second of sound: frames per second
times codebooks. [16]

**Tone speech.** The curriculum's synthetic speech: each letter is a short tone with its own pitch,
so a laptop can train on it. [14]

**Topological sort.** An order of the steps in a graph where each step comes after everything it
depends on; backpropagation walks it in reverse. [01]

**torch.compile.** A PyTorch function that traces a model and fuses its operations into faster
kernels. [08]

**Track.** A path through the chapters that fits your hardware: laptop, single-GPU, scale-up, or
practitioner. [00]

**Unicode Transformation Format, 8-bit (UTF-8).** The common way to store text as bytes. [02]

**uv.** A fast tool that installs Python and every package at the exact versions the project pins.
[00]

**Value.** The vector a token hands over in attention when its key matches a query. [03]

**Variational autoencoder (VAE).** An autoencoder whose middle is a spread of likely points rather
than one point. The vector-quantized kind below keeps the name but uses codes. [16]

**Vector quantizer.** A layer that replaces each vector with the nearest entry of a codebook and
outputs that entry's index. [16]

**Vector-quantized variational autoencoder (VQ-VAE).** An autoencoder with a vector quantizer in the
middle, so its input becomes a grid of codes. [16]

**Verifiable reward.** A reward that a program computes by checking the answer, such as comparing a
math result with the answer key. [12]

**Video connector.** Chapter 13's image connector run on every sampled frame, joined with
timestamps. [15]

**Vision Transformer (ViT).** A transformer that reads image patches, with no causal mask and
usually a classification token. [13]

**Vision-language model (VLM).** A model that reads images and text and writes text: an encoder, a
projector and a language model. [13]

**Visual question answering (VQA) accuracy.** The share of questions about images answered exactly
right, after normalizing case and punctuation. [13]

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
