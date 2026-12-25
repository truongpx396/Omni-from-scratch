# Audio samples

The 30 shortest utterances of LibriSpeech `dev-clean` (CC BY 4.0; card: `data/cards/librispeech.md`),
as 16 kHz 16-bit mono WAV files. `transcripts.jsonl` holds one record per clip:
`{"audio": "<file>.wav", "text": "...", "seconds": ..., "speaker": ..., "source": ...}`.
Recreate with `uv run --with soundfile python tools/make_samples.py audio`.
