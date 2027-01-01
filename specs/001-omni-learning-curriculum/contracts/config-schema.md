# Contract: Stage Config Schema (TOML)

Configs are loaded into typed dataclasses (`omni/core/config.py`). Unknown keys are errors.
Sections a stage does not use are omitted. This example is a full omni SFT config (annotated):

```toml
extends = "../../chapters/ch20_omni/configs/full.toml"   # optional, one level only

[run]
name = "omni-sft-baseline"
seed = 1337
out_dir = "runs"
tier = "baseline"            # smoke | baseline | pro | custom

[data]
mixture = [                  # dataset-card ids with sampling weights (must sum to 1.0)
  { card = "smoltalk-en",       weight = 0.35 },
  { card = "finevision-sub",    weight = 0.30 },
  { card = "spoken-instruct-en", weight = 0.25 },
  { card = "avqa-sub",          weight = 0.10 },
]
seq_len = 4096
pack = true                  # sequence packing with document masks

[model]
arch = "thinker"             # gpt_classic | gpt_modern | thinker | talker | vlm | codec | vq
d_model = 1024
n_layers = 16
n_heads = 16
n_kv_heads = 4               # GQA
ffn = "swiglu"
norm = "rmsnorm"
qk_norm = true
pos = "mrope"                # learned | rope | mrope (time-aligned multimodal RoPE)
moe = { enabled = false, n_experts = 8, top_k = 2 }
vocab_size = 32768

[vision]
encoder = "reused:vision_encoder"    # or "scratch" (new, trained here), "scratch:ch13/vit-tiny"
projector = "mlp2"                   # mlp2 | linear
token_compress = "pixel_shuffle_2x2" # none | pixel_shuffle_2x2
freeze_encoder = true
image_size = 224                     # from-scratch ViT only: image_size, patch_size, width,
patch_size = 16                      #   layers, heads (the reused encoder has its own)
width = 192
layers = 4
heads = 3

[audio]
encoder = "reused:audio_encoder"     # or "scratch" (new, trained here), "scratch:ch14/audio-enc"
frame_rate_hz = 12.5
freeze_encoder = true
sample_rate = 16000
window_seconds = 30.0                # pad every clip to this length; 0 = to the batch's longest
n_mels = 80
width = 256                          # from-scratch encoder only: width, layers, heads
layers = 4
heads = 4

[video]
fps = 2
max_frames = 32

[talker]                     # only for talker / speedrun configs
codec = "reused:speech_codec"        # or "scratch:ch16/rvq-codec"
n_codebooks = 8
pattern = "delay"            # delay | depth
d_model = 512
n_layers = 8

[train]
stage = "sft"                # pretrain | align | omni-pretrain | sft | lora | dpo | grpo | talker | ...
max_steps = 6000
batch_tokens = 262144
grad_accum = 8
grad_checkpointing = false
freeze = ["vision.encoder", "audio.encoder"]
init_from = "artifact:speedrun/baseline/S3"

[optim]
name = "muon+adamw"          # adamw | muon+adamw
lr = 3e-4
muon_lr = 0.02
fused = true                 # fused AdamW kernel (Chapter 08)
weight_decay = 0.1
schedule = "wsd"             # cosine | wsd (warmup-stable-decay)
warmup_steps = 200
grad_clip = 1.0

[precision]
dtype = "bf16"               # fp32 | bf16 | fp16 (with a loss scaler) | auto | fp8 (pro tier, H100 only)
compile = true
attention = "sdpa"           # naive | sdpa

[codec]                      # discrete tokenizers (Chapter 16)
codebook_size = 1024
n_codebooks = 8              # residual codebooks per frame; 1 for an image tokenizer
dim = 64
width = 32
strides = [4, 4, 8, 10]      # 16 kHz / 1280 = 12.5 frames per second
sample_rate = 16000
crop_seconds = 1.28

[lora]                       # low-rank adapters (Chapter 11)
r = 8
alpha = 16.0
targets = "attention"        # attention | all-linear
dropout = 0.0

[dpo]                        # direct preference optimization (Chapter 12)
beta = 0.1
nll_weight = 1.0             # fine-tuning loss on the chosen answers
pairs = 256                  # on-policy pairs sampled before training
samples = 4                  # answers per problem when building pairs

[grpo]                       # group relative policy optimization (Chapter 12)
group_size = 8               # answers per prompt; train.batch_size = prompts per step
max_new_tokens = 16
temperature = 1.0
kl_coef = 0.04
clip = 0.2
format_weight = 0.1          # reward bonus for ending with "#### <number>"

[parallel]
strategy = "single"          # single | ddp | fsdp | fsdp+ep
world_size = 1

[eval]
every_steps = 500
tasks = ["core-mini", "vqa-mini", "wer-librispeech-mini", "avqa-mini"]

[sweep]                      # scaling sweeps only (Chapter 09)
widths = [32, 48, 64, 96, 128]
tokens_per_param = 20.0      # tokens per non-embedding parameter
head_dim = 16
predict_factor = 10.0

[log]
every_steps = 10
backend = "jsonl"            # jsonl (always) | wandb (optional)
```

## Validation rules

- `data.mixture` weights sum to 1.0 ± 1e-6. Every `card` exists in `data/cards/`.
- `n_heads % n_kv_heads == 0`; `d_model % n_heads == 0`.
- `reused:*` values must be in `omni/components.toml`. In an `all_from_scratch` config, any
  `reused:*` value is an error.
- `precision.dtype = "fp8"` requires `run.tier = "pro"` or `custom` and an FP8-capable GPU.
- `precision.dtype = "auto"` resolves per device: bf16 where it is fast (compute capability 8.0+), fp16
  with a loss scaler on other CUDA GPUs (such as the free T4), fp32 on a CPU.
- Smoke configs: the estimated runtime on `laptop-cpu` must be < 10 min (estimator in
  `omni/core/estimate.py`; checked in CI by actually running).
