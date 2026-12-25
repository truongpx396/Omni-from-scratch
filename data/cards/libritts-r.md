+++
id = "libritts-r"
modality = ["audio"]
source_url = "https://huggingface.co/datasets/mythicinfinity/libritts_r"
license = "CC-BY-4.0"
noncommercial = false
gated = false
alternative = ""
size = { items = 375_086, bytes = 0, hours = 585 }
languages = ["en"]
smoke_sample = ""
processing = []
+++

# LibriTTS-R

LibriTTS-R is LibriTTS (585 hours of read English, derived from LibriSpeech) with its audio
restored to studio-like quality by Koizumi and others (2023). Clean audio suits speech generation;
the curriculum uses it for speech-in training at 24 kHz quality (Chapter 14's full run) and for
speech out (Part IV).

- **License:** Creative Commons Attribution 4.0.
- **Bundled sample:** none. Chapter 14's samples come from LibriSpeech, which shares speakers and
  texts with LibriTTS.
