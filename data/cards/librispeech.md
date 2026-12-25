+++
id = "librispeech"
modality = ["audio"]
source_url = "https://www.openslr.org/12"
license = "CC-BY-4.0"
noncommercial = false
gated = false
alternative = ""
size = { items = 292_367, bytes = 0, hours = 1000 }
languages = ["en"]
smoke_sample = "data/samples/audio/transcripts.jsonl"
processing = ["30 shortest dev-clean utterances, via hf-internal-testing/librispeech_asr_dummy", "decoded from FLAC to 16 kHz 16-bit mono WAV", "transcripts lower-cased"]
+++

# LibriSpeech

About 1,000 hours of English read speech from LibriVox audiobooks, with transcripts, by Panayotov
and others (2015). The curriculum uses it to train and test speech recognition (Chapter 14).

- **License:** Creative Commons Attribution 4.0. Credit: V. Panayotov, G. Chen, D. Povey and
  S. Khudanpur, "LibriSpeech: an ASR corpus based on public domain audio books", ICASSP 2015.
- **Bundled sample:** `data/samples/audio/` holds the 30 shortest `dev-clean` utterances (106
  seconds, 3.3 MB) as WAV files, plus `transcripts.jsonl`. `tools/make_samples.py audio`
  recreates them.
- **Full data:** `train-clean-100` (100 hours) for the full run; `dev-clean` and `test-clean` to
  measure word error rate.
