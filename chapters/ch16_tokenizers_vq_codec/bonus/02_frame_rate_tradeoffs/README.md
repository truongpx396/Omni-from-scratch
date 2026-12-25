# Bonus 02: frame rate trade-offs, measured (optional)

Section 7 compared designs on paper. Measure them:

1. Train three codecs with the same bitrate (about 1 kbps) and the same steps:
   - strides (4, 4, 8, 10): 12.5 frames per second, 8 codebooks of 1,024;
   - strides (4, 4, 4, 10): 25 frames per second, 4 codebooks of 1,024;
   - strides (2, 4, 4, 10): 50 frames per second, 2 codebooks of 1,024.
2. Compare spectral loss on held-out speech. Higher frame rates usually rebuild timing better.
3. Then train Chapter 17's Talker on each. A lower frame rate means fewer steps per second of
   speech, so the Talker trains and speaks faster. Which trade-off wins for your use?
