+++
id = "finevision-sub"
modality = ["image"]
source_url = "https://huggingface.co/datasets/HuggingFaceM4/FineVision"
license = "LicenseRef-per-subset"  # each subset keeps its source license; prompts CC-BY-4.0
noncommercial = true
gated = false
alternative = "captions-open"
size = { items = 0, bytes = 0 }
languages = ["en"]
smoke_sample = ""
processing = []
+++

# FineVision (selected subsets)

FineVision (Hugging Face, 2025) gathers about 200 public vision-language datasets into one format:
captions, charts, documents, science questions and more. It is the best-documented open mixture for
instruction tuning small vision-language models.

- **License:** each of its 185 subsets keeps the license of its source (checked 2026-12-31), and
  Hugging Face licenses its own prompts under CC-BY-4.0. Some subsets are research-only, such as
  IAM Handwriting. So the card as a whole is non-commercial and never a default; the default is
  `captions-open`. To use FineVision, pick subsets and check each one's license in its card.
- **Bundled sample:** none.
