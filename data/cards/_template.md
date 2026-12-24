+++
# Dataset card. Copy this file to data/cards/<id>.md and fill every field.
# Schema: specs/001-omni-learning-curriculum/data-model.md §6
id = "example-dataset"
modality = ["text"]            # text | image | audio | video | interleaved | speech-dialogue
source_url = "https://example.com/dataset"
license = "CC-BY-4.0"          # SPDX id where possible
noncommercial = false          # true for NC licenses; such cards can never be a default
gated = false                  # true if users must request access
alternative = ""               # required when noncommercial or gated: an open dataset id
size = { items = 0, bytes = 0 } # add hours = ... for audio, tokens = ... for text
languages = ["en"]             # BCP-47 codes
smoke_sample = "data/samples/text/example.txt"
processing = []                # filtering and dedup steps applied, in order
+++

# Example dataset

One short paragraph: what this data is, why the curriculum uses it, and any known issues.
