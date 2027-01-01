+++
id = "avqa-sub"
modality = ["video", "audio"]
source_url = "https://mn.cs.tsinghua.edu.cn/avqa/"
license = "LicenseRef-ACM-personal-classroom"  # no profit or commercial use
noncommercial = true
gated = false
alternative = "av-shapes-synthetic"
size = { items = 57_015, bytes = 0 }
languages = ["en"]
smoke_sample = ""
processing = []
+++

# AVQA (subset)

AVQA (Yang and others, 2022) asks questions about real-life videos that need both the picture and
the sound, such as "what is making the sound?". It has 57,015 videos and 57,335 question-answer
pairs. The curriculum plans to use a subset for Chapter 15's full run.

- **License:** the project page (checked 2026-12-31) grants copies "for personal or classroom use"
  only, not "for profit or commercial advantage" (an ACM-style notice), and names no other terms.
  The videos are YouTube clips found through VGG-Sound, so each stays under its uploader's terms.
  The card is therefore non-commercial and never a default; the default is `av-shapes-synthetic`.
- **Bundled sample:** none.
