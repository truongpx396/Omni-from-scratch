# Bonus 02: styles for built-in voices (optional)

Speech systems control *how* to speak with tokens or instructions in the input: speed, pitch,
emotion. Extend the built-in tone voice and teach a Talker to follow such controls:

1. Speed: exercise ch17.e2 adds a rate word. Train with speeds 0.75, 1 and 1.5 mixed, and check
   that the generated frame count follows the word.
2. Pitch: shift every tone by a factor (0.8 to 1.2) and add a word such as `pitch1.2`.
3. Measure: frame-exact accuracy per style, and whether unseen combinations (fast and high) work.

Keep to synthetic, built-in voices. Style control must never become a way to imitate a real person.
