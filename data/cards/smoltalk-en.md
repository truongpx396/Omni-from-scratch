+++
id = "smoltalk-en"
modality = ["text"]
source_url = "https://huggingface.co/datasets/HuggingFaceTB/smoltalk"
license = "Apache-2.0"
noncommercial = false
gated = false
alternative = ""
size = { items = 1_000_000, bytes = 0 }
languages = ["en"]
smoke_sample = "data/samples/text/sft_sample.jsonl"
processing = ["keep the messages field of each row", "write one {\"messages\": [...]} object per line to data/smoltalk/train.jsonl", "drop conversations longer than data.seq_len tokens"]
+++

# SmolTalk

About a million synthetic chat conversations that Hugging Face built to fine-tune its SmolLM2
models: everyday chat, rewriting, summarizing, instructions with constraints, math and code.
Chapter 11's full run fine-tunes Chapter 06's model on it.

- **License:** the card declares Apache 2.0 (read from the dataset card on 2026-12-25). SmolTalk's
  own new subsets are Apache 2.0; a few included subsets come from other open datasets, and the
  card points to their original licenses. Check those before redistributing.
- **Smoke run:** the bundled sample is synthetic (`ifeval-mini-dialogues`), so the laptop run needs
  no download.
