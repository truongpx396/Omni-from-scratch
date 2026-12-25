+++
id = "gsm8k"
modality = ["text"]
source_url = "https://huggingface.co/datasets/openai/gsm8k"
license = "MIT"
noncommercial = false
gated = false
alternative = ""
size = { items = 8_792, bytes = 0 }
languages = ["en"]
smoke_sample = ""
processing = ["main config: train.jsonl (7,473) and test.jsonl (1,319), one {\"question\", \"answer\"} per line", "gsm8k_mini.write_dialogues(train.jsonl, train_chat.jsonl) for the warm-up fine-tune"]
+++

# GSM8K

Grade-school math word problems written by people. Each answer works through the steps and ends with
`#### <number>`, so a program can check the final answer: Chapter 12 uses it as a verifiable reward.

- **License:** MIT (read from the dataset card on 2026-12-25).
- **Smoke run:** problems in the same format, made by `omni.eval.tasks.gsm8k_mini.make_item`
  (one step, numbers below 20), because real GSM8K is far too hard for a laptop-sized model.
- **Contamination:** never train on `test.jsonl`; Chapter 07's n-gram check can confirm.
