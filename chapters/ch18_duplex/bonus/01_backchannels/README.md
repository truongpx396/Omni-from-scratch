# Bonus 01: backchannels in a duplex model (optional)

Exercise ch18.e2 marks where a listener would say "mm-hm". Teach the duplex model to do it:

1. Give the backchannel its own word token and a short sound in the built-in voice (a 0.15 s low
   tone).
2. Add the sound to the model's track at the marked frames, overlapping the user's speech.
3. Train, then run live: does the model murmur while the user speaks, and still answer after?
4. Measure two things: backchannels per user turn, and whether reply accuracy holds.

This is something a half-duplex machine cannot do: it must stay silent while the user talks.
