# Omni-from-Scratch — Open-Source Resource Map

> Links last checked: 2026-12-31 (152 ok, 0 broken)

Curated December 2026. 🆕 = released or updated in 2025–2026. ⭐ = start here.
Items marked 🆕 came partly from web search: check the repo, license, and whether training code is actually released before you depend on one.

---

## 0. Suggested learning path (toward an omni model)

| Stage | Goal | Core resources |
|---|---|---|
| 1. Text LM from scratch | Tokenizer → GPT → pretrain → SFT → RL, end to end | nanoGPT / build-nanogpt → ⭐ **nanochat** → ⭐ **CS336** assignments |
| 2. Scale & systems | Parallelism, kernels, mixed precision, data pipelines | Ultra-Scale Playbook, Scaling Book, TorchTitan / Megatron, OLMo-core |
| 3. Data | Web-scale filtering, dedup, mixing | FineWeb paper + datatrove, DCLM, Dolma / OLMo 3 data, Olmix |
| 4. Vision-language | Encoder + projector + LLM, then native multimodal | ⭐ **nanoVLM**, LLaVA-OneVision, Molmo, FineVision |
| 5. Speech in/out | Audio encoder, codec tokenizer, streaming TTS head, duplex | Moshi/Mimi, Mini-Omni, LLaMA-Omni, GLM-4-Voice, F-Actor |
| 6. Omni | Thinker–Talker or single-stack any-to-any | ⭐ **MiniMind-O** (small, full code), bhaochen/omni, Qwen2.5/3-Omni reports, MiniCPM-o, Ming-Omni |
| 7. Unified generation | Image/video generation inside the same model | Chameleon, Transfusion, BAGEL, Show-o2, Janus-Pro, Emu3.5 |
| 8. Post-training & serving | SFT/DPO/GRPO across modalities, serving | TRL, verl / VeRL-Omni, ms-swift, LLaMA-Factory, vLLM-Omni |

---

## 1. Courses, books, playbooks

| Resource | Why |
|---|---|
| ⭐ [Stanford CS336: Language Modeling from Scratch](https://cs336.stanford.edu) 🆕 (Spring 2026) | Best full course: BPE, Transformer, Triton/FlashAttention, scaling laws, data filtering, RL. Lectures on YouTube; 5 assignments. |
| ⭐ [Karpathy: Neural Networks Zero to Hero](https://github.com/karpathy/nn-zero-to-hero) | Builds intuition from micrograd to GPT. |
| [Karpathy: build-nanogpt](https://github.com/karpathy/build-nanogpt) | Video + code reproducing GPT-2 124M. |
| ⭐ [Raschka: LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch) | Book + notebooks: pretrain, finetune, plus bonus chapters (Llama/Qwen from scratch, DPO, etc.). |
| ⭐ [HF Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook) | DP/TP/PP/CP/EP, ZeRO, comms overlap, with measurements. |
| [HF Smol Training Playbook](https://huggingface.co/spaces/HuggingFaceTB/smol-training-playbook) 🆕 | How SmolLM3 was built: ablations, data mixes, infra, post-training. |
| [How to Scale Your Model (JAX Scaling Book)](https://jax-ml.github.io/scaling-book/) | Roofline analysis, sharding math, transferable to GPUs. |
| [Stas Bekman: ML Engineering](https://github.com/stas00/ml-engineering) | Cluster ops, debugging, instability, storage, networking. |
| [mlabonne/llm-course](https://github.com/mlabonne/llm-course) | Roadmap + notebooks for fine-tuning, quantization, merging. |
| [HF smol-course](https://github.com/huggingface/smol-course) | Hands-on alignment / fine-tuning of small models. |
| [GPU MODE lectures](https://github.com/gpu-mode/lectures) | CUDA/Triton kernels for ML. |

---

## 2. Minimal "from scratch" codebases (read every line)

| Repo | Scope |
|---|---|
| [karpathy/nanoGPT](https://github.com/karpathy/nanoGPT) | Classic ~300-line GPT trainer. |
| ⭐ [karpathy/nanochat](https://github.com/karpathy/nanochat) 🆕 | Full ChatGPT pipeline (tokenizer → pretrain → midtrain → SFT → RL → eval → web UI) for about $100 on 8×H100 in ~4 h (`runs/speedrun.sh`). |
| [karpathy/llm.c](https://github.com/karpathy/llm.c) | GPT-2/3 training in raw C/CUDA. |
| [karpathy/minbpe](https://github.com/karpathy/minbpe) | BPE tokenizer from scratch. |
| [KellerJordan/modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt) | Speedrun records: Muon optimizer, architecture tricks. |
| [jingyaogong/minimind](https://github.com/jingyaogong/minimind) | 26M-param LLM from scratch: pretrain, SFT, LoRA, DPO, RL, MoE, distillation. |
| [jingyaogong/minimind-v](https://github.com/jingyaogong/minimind-v) | Its VLM extension. |
| ⭐ **MiniMind-O** 🆕 — [paper (arXiv 2605.03937)](https://arxiv.org/abs/2605.03937) | ~0.1B speech-native omni model: text, speech, and image in; text and streaming speech out. Releases code, checkpoints, and Parquet training data (T2A, I2T, A2A); training via `train_sft_omni.py`. **The closest template for this project.** |
| [bhaochen/omni](https://github.com/bhaochen/omni) 🆕 | Community multimodal framework: LM, VLM, and speech from scratch with real-time voice/video calls (Omni-O, 113M). |
| ⭐ [huggingface/nanoVLM](https://github.com/huggingface/nanoVLM) | Pure-PyTorch VLM (SigLIP + SmolLM2, 222M–450M); multi-node + image splitting. |
| [huggingface/picotron](https://github.com/huggingface/picotron) | Minimal 4D parallelism, for learning. |
| [lucidrains/transfusion-pytorch](https://github.com/lucidrains/transfusion-pytorch) | Transfusion (AR text + diffusion image) reference implementation. |
| [Lightning-AI/litgpt](https://github.com/Lightning-AI/litgpt) | Readable implementations of 20+ LLMs, plus pretrain/finetune recipes. |

---

## 3. Fully open model recipes (weights, data, code, logs)

| Project | What's open |
|---|---|
| ⭐ **OLMo 2 / OLMo 3** (Ai2) 🆕 — [allenai/OLMo](https://github.com/allenai/OLMo), [OLMo-core](https://github.com/allenai/OLMo-core), [open-instruct](https://github.com/allenai/open-instruct), [dolma](https://github.com/allenai/dolma) | Everything: data (Dolma 3, mid-training mixes), intermediate checkpoints, W&B logs. OLMo 3 report: [arXiv 2512.13961](https://arxiv.org/abs/2512.13961). 2026 follow-up on data mixing: *Olmix*. |
| **SmolLM2 / SmolLM3** (HF) — [huggingface/smollm](https://github.com/huggingface/smollm) | Data (FineWeb-Edu, Stack-Edu, FineMath), configs, post-training recipe. |
| **Molmo / PixMo** (Ai2) — [allenai/molmo](https://github.com/allenai/molmo) | Fully open VLM, including human-collected data not distilled from closed models. |
| **Pythia** — [EleutherAI/pythia](https://github.com/EleutherAI/pythia) | 154 checkpoints per model; useful for interpretability and training dynamics. |
| **LLM360** (Amber, K2) — [llm360.ai](https://www.llm360.ai) | Data, checkpoints, and full logs. |
| **DCLM** — [mlfoundations/dclm](https://github.com/mlfoundations/dclm) | Data-centric benchmark with open baseline models. |
| **Instella-MoE** (AMD) 🆕 — [arXiv 2609.00791](https://arxiv.org/abs/2609.00791) | Checkpoints from every training stage, configs, data mixtures, code. |
| **Tülu 3** (Ai2) | The reference open post-training recipe (SFT → DPO → RLVR). |
| Must-read tech reports | [Llama 3](https://arxiv.org/abs/2407.21783), [DeepSeek-V3](https://arxiv.org/abs/2412.19437), [DeepSeek-R1](https://arxiv.org/abs/2501.12948), [OLMo 2](https://arxiv.org/abs/2501.00656), Qwen3, Kimi K2. |

---

## 4. Pretraining frameworks (scale up)

| Framework | Notes |
|---|---|
| ⭐ [pytorch/torchtitan](https://github.com/pytorch/torchtitan) | PyTorch-native 4D parallel (FSDP2, TP, PP, CP), float8, torch.compile. Clean and hackable. |
| [NVIDIA/Megatron-LM](https://github.com/NVIDIA/Megatron-LM) (Megatron-Core) | The highest-throughput option at scale; MoE, FP8; used by most frontier labs. |
| [NVIDIA/NeMo](https://github.com/NVIDIA/NeMo) | Megatron-based; includes multimodal + **speechlm2** (duplex speech) collections. |
| [allenai/OLMo-core](https://github.com/allenai/OLMo-core) | Production-tested, readable. |
| [deepspeedai/DeepSpeed](https://github.com/deepspeedai/DeepSpeed) | ZeRO, offload. |
| [huggingface/nanotron](https://github.com/huggingface/nanotron) | Used for SmolLM pretraining. |
| [EleutherAI/gpt-neox](https://github.com/EleutherAI/gpt-neox) | Pythia's framework. |
| [AI-Hypercomputer/maxtext](https://github.com/AI-Hypercomputer/maxtext) | JAX, for TPUs. |
| Kernels: [flash-attention](https://github.com/Dao-AILab/flash-attention), [Liger-Kernel](https://github.com/linkedin/Liger-Kernel), [TransformerEngine](https://github.com/NVIDIA/TransformerEngine) (FP8), [torchao](https://github.com/pytorch/ao) | Memory and speed. |

---

## 5. Tokenizers and pretraining data

**Tokenizers:** [minbpe](https://github.com/karpathy/minbpe), [tiktoken](https://github.com/openai/tiktoken), [HF tokenizers](https://github.com/huggingface/tokenizers), [SentencePiece](https://github.com/google/sentencepiece).

**Text corpora:**
- ⭐ [FineWeb / FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb), [FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) (multilingual, including Vietnamese)
- [DCLM-baseline](https://github.com/mlfoundations/dclm), [Dolma](https://github.com/allenai/dolma), Nemotron-CC, RedPajama-V2
- Code: The Stack v2, Stack-Edu. Math: FineMath, OpenWebMath

**Data processing:** ⭐ [datatrove](https://github.com/huggingface/datatrove), [data-juicer](https://github.com/modelscope/data-juicer) (multimodal-aware), [NeMo Curator](https://github.com/NVIDIA-NeMo/Curator) (text, image, video, audio).

---

## 6. Fine-tuning and post-training (SFT, DPO, RL)

| Tool | Best for |
|---|---|
| ⭐ [huggingface/trl](https://github.com/huggingface/trl) + [peft](https://github.com/huggingface/peft) | SFT, DPO, GRPO, reward modeling; supports VLMs. |
| ⭐ [verl](https://github.com/volcengine/verl) 🆕 | Production RL (PPO/GRPO/DAPO…), FSDP2/Megatron + vLLM/SGLang; VLM RL. |
| **VeRL-Omni** 🆕 — [announcement](https://vllm.ai/blog/2026-05-14-verl-omni) | RL for diffusion and omni models (Qwen3-Omni DPO/GSPO), built on verl + vLLM-Omni. Pre-release. |
| [NVIDIA-NeMo/RL](https://github.com/NVIDIA-NeMo/RL) 🆕 | Multimodal RL on Megatron. |
| [THUDM/slime](https://github.com/THUDM/slime) 🆕 | Megatron + SGLang RL (used for GLM-4.5+). |
| [OpenRLHF](https://github.com/OpenRLHF/OpenRLHF) | Ray-based async RL. |
| **Relax** 🆕 — [arXiv 2604.11554](https://arxiv.org/abs/2604.11554) | Async RL engine for omni-modal post-training at scale. |
| ⭐ [modelscope/ms-swift](https://github.com/modelscope/ms-swift) | Fine-tunes 500+ LLMs and 200+ MLLMs, **including omni models** (Qwen-Omni, MiniCPM-o); Megatron backend. |
| [hiyouga/LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) | No-code/low-code SFT/DPO for 100+ models, including audio/vision. |
| [axolotl](https://github.com/axolotl-ai-cloud/axolotl), [unsloth](https://github.com/unslothai/unsloth) | Fast single-node fine-tuning, LoRA/QLoRA. |
| [huggingface/open-r1](https://github.com/huggingface/open-r1) | Open reproduction of DeepSeek-R1 reasoning training. |

---

## 7. Modality components

### 7a. Vision encoders & VLMs
- Encoders: SigLIP / SigLIP2, [open_clip](https://github.com/mlfoundations/open_clip), DINOv2/v3, InternViT
- VLMs with training code: [LLaVA](https://github.com/haotian-liu/LLaVA), ⭐ [LLaVA-NeXT / OneVision](https://github.com/LLaVA-VL/LLaVA-NeXT), [InternVL](https://github.com/OpenGVLab/InternVL), [Cambrian-1](https://github.com/cambrian-mllm/cambrian), [Prismatic VLMs](https://github.com/TRI-ML/prismatic-vlms) (design-space ablations), [Molmo](https://github.com/allenai/molmo)
- Strong open weights to study: [Qwen2.5-VL](https://github.com/QwenLM/Qwen2.5-VL), [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL)

### 7b. Audio encoders, codecs (speech tokenizers), TTS
| Component | Options |
|---|---|
| ASR / audio encoder | [Whisper](https://github.com/openai/whisper) (most omni models use a Whisper-style encoder), BEATs, Qwen-Audio encoder |
| Neural codecs | ⭐ **Mimi** (in [kyutai-labs/moshi](https://github.com/kyutai-labs/moshi), 12.5 Hz, semantic+acoustic), [EnCodec](https://github.com/facebookresearch/encodec), [DAC](https://github.com/descriptinc/descript-audio-codec), [SNAC](https://github.com/hubertsiuzdak/snac), [WavTokenizer](https://github.com/jishengpeng/WavTokenizer), [X-Codec-2.0](https://github.com/zhenye234/X-Codec-2.0), GLM-4-Voice tokenizer, CosyVoice tokenizer |
| Streaming TTS / speech decoders | [CosyVoice](https://github.com/FunAudioLLM/CosyVoice), flow-matching + vocoder heads |

### 7c. Speech LMs & full-duplex dialogue
| Model | Notes |
|---|---|
| ⭐ **Moshi** — [kyutai-labs/moshi](https://github.com/kyutai-labs/moshi), [moshi-finetune](https://github.com/kyutai-labs/moshi-finetune) | The reference full-duplex design (inner monologue, multi-stream). Paper: [2410.00037](https://arxiv.org/abs/2410.00037). |
| [Mini-Omni](https://github.com/gpt-omni/mini-omni) / [Mini-Omni2](https://github.com/gpt-omni/mini-omni2) | Small "talk while thinking" models with training code. |
| [LLaMA-Omni](https://github.com/ictnlp/LLaMA-Omni) | Speech adaptor + streaming speech decoder on Llama. |
| [GLM-4-Voice](https://github.com/THUDM/GLM-4-Voice) | Open tokenizer + decoder + 9B speech LM. |
| [Freeze-Omni](https://github.com/VITA-MLLM/Freeze-Omni) | Frozen-LLM speech-to-speech; cheap to train. |
| [Kimi-Audio](https://github.com/MoonshotAI/Kimi-Audio), [Step-Audio 2](https://github.com/stepfun-ai/Step-Audio2) | Strong open-weight audio foundation models. Training code is limited. |
| [Ultravox](https://github.com/fixie-ai/ultravox) | Simple audio-in LLM with training code. |
| **F-Actor** 🆕 — [MaikeZuefle/f-actor](https://github.com/MaikeZuefle/f-actor) ([2601.11329](https://arxiv.org/abs/2601.11329)) | Instruction-following full-duplex; model + training code. |
| **Raon-Speech** 🆕 (KRAFTON, [2605.23912](https://arxiv.org/abs/2605.23912)) | 9B, full-duplex chat; checkpoints + training/inference pipeline open. |
| **BayLing-Duplex** 🆕 — [BayLing-Models/BayLing-Duplex](https://github.com/BayLing-Models/BayLing-Duplex) ([2606.14528](https://arxiv.org/abs/2606.14528)) | Native full-duplex on GLM-4-Voice with only 4 extra tokens. |
| **SALM-Duplex** (NVIDIA, [2505.15670](https://arxiv.org/abs/2505.15670)) | 12.5 Hz codec; code in NeMo `speechlm2`. |

---

## 8. Omni (any-to-any) models: study these architectures

| Model | Architecture takeaway | Open? |
|---|---|---|
| ⭐ **Qwen2.5-Omni** — [QwenLM/Qwen2.5-Omni](https://github.com/QwenLM/Qwen2.5-Omni) ([2503.20215](https://arxiv.org/abs/2503.20215)) | Thinker–Talker split; TMRoPE for audio-video time alignment; block-wise streaming. | Weights |
| ⭐ **Qwen3-Omni** 🆕 — [QwenLM/Qwen3-Omni](https://github.com/QwenLM/Qwen3-Omni) ([2509.17765](https://arxiv.org/abs/2509.17765)) | MoE Thinker + MoE Talker; Talker decoupled from Thinker text states; multi-codebook codec; 234 ms first packet. 30B-A3B, Apache 2.0. | Weights |
| **Qwen3.5-Omni** 🆕 ([2604.15804](https://arxiv.org/abs/2604.15804)) | Latest report in the line. | Check weights |
| **MiniCPM-o 2.6 / 4.5** 🆕 — [OpenBMB/MiniCPM-o](https://github.com/OpenBMB/MiniCPM-o) | 8–9B edge omni with full-duplex streaming. | Weights + fine-tune scripts |
| **Ming-Omni / Ming-flash-omni 2.0** 🆕 — [inclusionAI/Ming](https://github.com/inclusionAI/Ming) | 100B-total / 6B-active MoE; image, text, video, and audio in; image, text, and audio out. MIT. | Weights |
| **Baichuan-Omni-1.5** — [baichuan-inc/Baichuan-Omni-1.5](https://github.com/baichuan-inc/Baichuan-Omni-1.5) ([2501.15368](https://arxiv.org/abs/2501.15368)) | Detailed multi-stage omni data recipe (interleaved image-audio-text, video-audio-text). | Weights |
| **VITA / VITA-1.5** — [VITA-MLLM/VITA](https://github.com/VITA-MLLM/VITA) | Open omni with training code. | Code + weights |
| **LongCat-Flash-Omni** 🆕 (Meituan) | Large MoE omni, real-time AV interaction. | Weights |
| **MiMo-V2.5** 🆕 (Xiaomi) | MoE with dedicated vision and audio encoders; staged multimodal pretraining. MIT. | Weights |
| **MiniMind-O** 🆕 ([2605.03937](https://arxiv.org/abs/2605.03937)) | Tiny, fully reproducible. | Code + data + weights |
| **AR-Omni** 🆕 ([2601.17761](https://arxiv.org/abs/2601.17761)) | Single unified AR model for any-to-any generation. | Paper |
| **Nexus** ([2503.01879](https://arxiv.org/abs/2503.01879)) | Omni-perceptive, interactive (language, audio, vision). | Paper/code |
| [AnyGPT](https://github.com/OpenMOSS/AnyGPT), [NExT-GPT](https://github.com/NExT-GPT/NExT-GPT) | Earlier any-to-any baselines (discrete tokens vs. LLM + diffusion decoders). | Code |
| Others to scan | HyperCLOVA X 8B Omni, Dynin-Omni, Ex-Omni-2D (2608.10720), OpenOmni | — |

## 9. Unified understanding and generation (image and video output)

| Model | Approach |
|---|---|
| [Chameleon](https://github.com/facebookresearch/chameleon) ([2405.09818](https://arxiv.org/abs/2405.09818)) | Early-fusion, all-discrete tokens; training-stability lessons (QK-norm, z-loss). |
| Transfusion ([2408.11039](https://arxiv.org/abs/2408.11039)) | One transformer, next-token for text + diffusion for images. |
| Mixture-of-Transformers ([2411.04996](https://arxiv.org/abs/2411.04996)) | Modality-specific weights, shared attention; large compute savings. |
| ⭐ [BAGEL](https://github.com/ByteDance-Seed/Bagel) ([2505.14683](https://arxiv.org/abs/2505.14683)) | 7B active / 14B MoT, interleaved pretraining; code + checkpoints. |
| [Janus / Janus-Pro](https://github.com/deepseek-ai/Janus) | Decoupled vision encoders for understanding vs. generation. |
| [Show-o / Show-o2](https://github.com/showlab/Show-o) ([2506.15564](https://arxiv.org/abs/2506.15564)) | AR + flow matching across text, image, video. |
| [Emu3](https://github.com/baaivision/Emu3) / [Emu3.5](https://github.com/baaivision/Emu3.5) 🆕 | Pure next-token prediction over all modalities. |
| LightBagel 🆕 ([2510.22946](https://arxiv.org/abs/2510.22946)) | Fuses off-the-shelf understanding + generation models cheaply; code, weights, data open. |
| **TorchUMM** 🆕 — [AIFrontierLab/TorchUMM](https://github.com/AIFrontierLab/TorchUMM) ([2604.10784](https://arxiv.org/abs/2604.10784)) | One codebase to eval/post-train BAGEL, Show-o, Janus, Emu3.5. |

---

## 10. Multimodal datasets

| Modality | Datasets |
|---|---|
| Image-text pairs | LAION-5B / Re-LAION, DataComp, COYO-700M, PixelProse |
| Interleaved docs | [OBELICS](https://huggingface.co/datasets/HuggingFaceM4/OBELICS), [MINT-1T](https://huggingface.co/collections/mlfoundations/mint-1t) (1T tokens, 3B images, includes PDFs/arXiv), PIN-14M/200M, "2.5 Years in Class" (video-derived textbook) |
| VLM instruction | ⭐ [FineVision](https://huggingface.co/datasets/HuggingFaceM4/FineVision) ([2510.17269](https://arxiv.org/abs/2510.17269)), The Cauldron, LLaVA-OneVision-Data, PixMo, Cambrian-10M |
| Speech (ASR/TTS) | ⭐ Emilia (100k+ h multilingual), LibriHeavy / Libri-Light, GigaSpeech, Common Voice, YODAS, VoxPopuli, WenetSpeech |
| Audio events / captions | AudioSet, WavCaps, AudioCaps, Clotho |
| Spoken dialogue / S2S | VoiceAssistant-400K (Mini-Omni), InstructS2S-200K (LLaMA-Omni), Fisher (duplex turn-taking) |
| Video | InternVid, Panda-70M, LLaVA-Video-178K, ShareGPT4Video |

Note: no large open omni pretraining corpus (interleaved image + audio + video + text) turned up as of late 2026. Most teams build one by aligning ASR transcripts with video frames. This is a likely bottleneck for the project.

---

## 11. Evaluation

- Text: [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness), [lighteval](https://github.com/huggingface/lighteval), [OLMES](https://github.com/allenai/olmes)
- Vision/video: [lmms-eval](https://github.com/EvolvingLMMs-Lab/lmms-eval), [VLMEvalKit](https://github.com/open-compass/VLMEvalKit), Video-MME, MMMU
- Speech/omni: VoiceBench, VoiceAssistant-Eval ([2509.22651](https://arxiv.org/abs/2509.22651)), WavBench 🆕 ([2602.12135](https://arxiv.org/abs/2602.12135)), URO-Bench, OmniBench, Full-Duplex-Bench, Omni2Web 🆕 ([2609.23417](https://arxiv.org/abs/2609.23417))

## 12. Serving and inference

- ⭐ [vLLM-Omni](https://github.com/vllm-project/vllm-omni) 🆕 ([2602.02204](https://arxiv.org/abs/2602.02204)): disaggregated serving for any-to-any models (Qwen-Omni, MiniCPM-o 4.5, Step-Audio2…)
- [vLLM](https://github.com/vllm-project/vllm), [SGLang](https://github.com/sgl-project/sglang), [llama.cpp](https://github.com/ggml-org/llama.cpp) (on-device, has multimodal support)

## 13. Awesome lists (keep watching)

- [macabdul9/Awesome-Omni-Models](https://github.com/macabdul9/Awesome-Omni-Models): any-to-any models
- [OpenEnvision/Awesome-Multimodal-Modeling](https://github.com/OpenEnvision/Awesome-Multimodal-Modeling): MLLM, unified, and native multimodal
- [BradyFU/Awesome-Multimodal-Large-Language-Models](https://github.com/BradyFU/Awesome-Multimodal-Large-Language-Models)
- [Hannibal046/Awesome-LLM](https://github.com/Hannibal046/Awesome-LLM)

---

## 14. Core reading list (in order)

1. Attention Is All You Need (1706.03762) → GPT-2 → Chinchilla scaling laws (2203.15556)
2. Llama 3 Herd (2407.21783), DeepSeek-V3 (2412.19437), OLMo 2 (2501.00656), OLMo 3 (2512.13961)
3. LLaVA-OneVision (2408.03326), Molmo (2409.17146), FineVision (2510.17269)
4. Moshi (2410.00037), Mini-Omni (2408.16725), LLaMA-Omni (2409.06666), GLM-4-Voice (2412.02612)
5. Chameleon (2405.09818), Transfusion (2408.11039), MoT (2411.04996), BAGEL (2505.14683), Janus-Pro (2501.17811), Emu3 (2409.18869)
6. Qwen2.5-Omni (2503.20215) → Qwen3-Omni (2509.17765) → Qwen3.5-Omni (2604.15804); Baichuan-Omni-1.5 (2501.15368); MiniMind-O (2605.03937)
7. DeepSeek-R1 (2501.12948); Relax (2604.11554) for omni RL

---

## 15. Key design decisions to make early (for the spec)

1. **Fusion strategy:** a pretrained LLM plus modality encoders and adapters (LLaVA / Qwen-Omni style, cheapest), or native early fusion from scratch (Chameleon / BAGEL / AR-Omni, most expensive).
2. **Output speech:** a separate Talker over codec tokens (Qwen-Omni), a parallel multi-stream (Moshi), or interleaved text and speech tokens (GLM-4-Voice / Mini-Omni).
3. **Codec choice:** frame rate (12.5 Hz Mimi vs. 25–75 Hz), number of codebooks, semantic distillation. This sets both latency and sequence length.
4. **Duplex:** half-duplex with VAD first, full-duplex later.
5. **Image output:** none, discrete VQ tokens, or diffusion/flow head (Transfusion / BAGEL / Show-o2).
6. **Compute tier:** a 0.1B MiniMind-O-scale model on 1–8 GPUs proves the pipeline before you scale.
