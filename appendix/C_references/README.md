# Appendix C: References by chapter

The full curated list lives in [docs/resources.md](../../docs/resources.md). This page regroups it by chapter. For each
chapter you get the sections it cites, plus one or two places to go deeper.

## How to judge a resource

Before you trust an open-source project or dataset, check four things:

1. **License.** Can you use it the way you plan to? Watch for "non-commercial" terms.
2. **Maintenance.** When was the last change? Are questions answered?
3. **Reproducibility.** Does it publish its configs, logs and data, so you can repeat its numbers?
4. **Readability.** Can you follow the code? A smaller project you understand beats a large one
   you do not.

## Part 0 and Part I: the language backbone

| Chapter | Cited sections | Go deeper |
|---|---|---|
| 00 Setup | [learning path](../../docs/resources.md#0-suggested-learning-path-toward-an-omni-model) | [course list](../../docs/resources.md#1-courses-books-playbooks) |
| 01 Autograd | [courses](../../docs/resources.md#1-courses-books-playbooks), [minimal code](../../docs/resources.md#2-minimal-from-scratch-codebases-read-every-line), [reading list](../../docs/resources.md#14-core-reading-list-in-order) | Karpathy's micrograd video in the course list |
| 02 Tokenization | [courses](../../docs/resources.md#1-courses-books-playbooks), [minimal code](../../docs/resources.md#2-minimal-from-scratch-codebases-read-every-line), [tokenizers and data](../../docs/resources.md#5-tokenizers-and-pretraining-data) | minbpe, tiktoken |
| 03 Attention | [courses](../../docs/resources.md#1-courses-books-playbooks), [minimal code](../../docs/resources.md#2-minimal-from-scratch-codebases-read-every-line), [reading list](../../docs/resources.md#14-core-reading-list-in-order) | "Attention Is All You Need" |
| 04 GPT | [courses](../../docs/resources.md#1-courses-books-playbooks), [minimal code](../../docs/resources.md#2-minimal-from-scratch-codebases-read-every-line), [reading list](../../docs/resources.md#14-core-reading-list-in-order) | nanoGPT, build-nanogpt |
| 05 Pretraining | [courses](../../docs/resources.md#1-courses-books-playbooks), [minimal code](../../docs/resources.md#2-minimal-from-scratch-codebases-read-every-line), [tokenizers and data](../../docs/resources.md#5-tokenizers-and-pretraining-data) | nanochat, modded-nanogpt |
| 06–09 Modern models, data, speed, scaling | [open recipes](../../docs/resources.md#3-fully-open-model-recipes-weights-data-code-logs), [frameworks](../../docs/resources.md#4-pretraining-frameworks-scale-up), [tokenizers and data](../../docs/resources.md#5-tokenizers-and-pretraining-data) | the Ultra-Scale Playbook |
| 10 Distributed training | [frameworks](../../docs/resources.md#4-pretraining-frameworks-scale-up) | picotron, TorchTitan |

## Part II: making it an assistant

| Chapter | Cited sections | Go deeper |
|---|---|---|
| 11 Instruction tuning | [post-training](../../docs/resources.md#6-fine-tuning-and-post-training-sft-dpo-rl), [open recipes](../../docs/resources.md#3-fully-open-model-recipes-weights-data-code-logs) | the Tülu 3 recipe |
| 12 Preferences and rewards | [post-training](../../docs/resources.md#6-fine-tuning-and-post-training-sft-dpo-rl), [reading list](../../docs/resources.md#14-core-reading-list-in-order) | open-r1, verl |

## Parts III to V: perception, generation and omni

| Chapter | Cited sections | Go deeper |
|---|---|---|
| 13–15 Vision, audio, video | [modality components](../../docs/resources.md#7-modality-components), [multimodal datasets](../../docs/resources.md#10-multimodal-datasets) | nanoVLM, LLaVA-OneVision |
| 16–18 Codecs, speech, duplex | [modality components](../../docs/resources.md#7-modality-components), [omni models](../../docs/resources.md#8-omni-any-to-any-models-study-these-architectures) | Moshi and Mimi |
| 19 Image generation | [unified generation](../../docs/resources.md#9-unified-understanding-and-generation-image-and-video-output) | BAGEL, Transfusion |
| 20–21 Omni model and post-training | [omni models](../../docs/resources.md#8-omni-any-to-any-models-study-these-architectures), [post-training](../../docs/resources.md#6-fine-tuning-and-post-training-sft-dpo-rl) | Qwen3-Omni, MiniMind-O |
| 22 Evaluation | [evaluation](../../docs/resources.md#11-evaluation) | lmms-eval |
| 23 Serving | [serving](../../docs/resources.md#12-serving-and-inference) | vLLM-Omni |
| 24 Capstone | [design decisions](../../docs/resources.md#15-key-design-decisions-to-make-early-for-the-spec), [watch lists](../../docs/resources.md#13-awesome-lists-keep-watching) | the omni papers in the reading list |
