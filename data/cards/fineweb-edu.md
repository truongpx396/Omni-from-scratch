+++
id = "fineweb-edu"
modality = ["text"]
source_url = "https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu"
license = "ODC-By-1.0"
noncommercial = false
gated = false
alternative = ""
size = { items = 1_300_000_000, bytes = 0, tokens = 1_300_000_000_000 }
languages = ["en"]
smoke_sample = "data/samples/text/fineweb_edu_sample.txt"
processing = ["first documents of the sample-10BT config", "one <|eos|> line between documents"]
+++

# FineWeb-Edu

FineWeb-Edu is English web text, filtered for educational value by Hugging Face. The curriculum
uses it to train tokenizers (Chapter 02) and small language models (Chapter 05).

- **License:** Open Data Commons Attribution License (ODC-By) 1.0. You may share and adapt it,
  with attribution. Use is also subject to the terms of the original web pages.
- **Bundled sample:** `data/samples/text/fineweb_edu_sample.txt` holds the first 1,023 documents (5.0 MB)
  from the `sample-10BT` configuration, in their original order. One `<|eos|>` line separates
  documents.
- **Full data:** `omni data fineweb-sample` downloads more on demand.
