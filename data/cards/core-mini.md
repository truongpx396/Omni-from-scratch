+++
id = "core-mini"
modality = ["text"]
source_url = "https://github.com/truongpx396/Omni-from-scratch/blob/main/data/samples/text/core_mini.jsonl"
license = "CC0-1.0"
noncommercial = false
gated = false
alternative = ""
size = { items = 40, bytes = 0 }
languages = ["en"]
smoke_sample = "data/samples/text/core_mini.jsonl"
processing = ["written for this course: a sentence start and four one-word endings", "choices shuffled with random seed 0"]
+++

# core-mini

Forty short multiple-choice questions of general knowledge ("The sun rises in the …"), written for
this course in the style of CORE-like pretraining evaluations. Chapter 22 scores a language model by
which choice it finds most likely; chance is 25%.

- **License:** CC0 1.0: written for this repository.
- **Contamination:** none of the items shares an 8-word sequence with the bundled FineWeb-Edu sample
  (checked in Chapter 22).
