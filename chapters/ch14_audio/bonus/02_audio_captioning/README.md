# Bonus 02: describe any sound, not just speech (optional)

A speech recognizer writes down words. An **audio captioning** model describes sounds: "a dog barks
while traffic passes". The parts you built carry over: the same log-mel features, the same encoder
(Whisper's encoder hears more than speech), and the same speech-in language model with a different
prompt, `<|audio|>describe:`.

Try it with a small open dataset such as Clotho (Creative Commons licenses per clip; check each
before you share results):

1. Convert clips to 16 kHz WAV files and a `transcripts.jsonl` whose `text` is the caption.
2. Train the speech-in model with `audio.encoder = "reused:audio_encoder"`, frozen.
3. Score with a captioning metric such as word overlap with the reference captions; word error
   rate fits poorly, because many captions describe the same sound well.
