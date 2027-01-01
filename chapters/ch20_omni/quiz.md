# Chapter 20 quiz: omni design trade-offs

Ten questions on the choices behind an omni model. Write your answer in one or two sentences,
then compare with `solutions/quiz_answers.md`.

1. What does an adapter-based design (encoders + projectors into placeholder tokens) keep safe
   that native early fusion puts at risk, and what does early fusion gain in return?
2. Why does the course train connectors with the language model frozen (stage S2) before joint
   training (S3)?
3. A separate Talker reads the Thinker's hidden states. Name one advantage over interleaving speech
   tokens in the text stream, and one advantage of the interleaved design.
4. Why can one Thinker read both images and video frames with a single image encoder?
5. What do Chapter 15's time-aligned positions add for audio-video input, and why does the omni
   Thinker use them only for batches that carry them?
6. In a mixture of transformers, which layers get one copy per modality in this chapter, which stay
   shared, and why must the shared ones stay shared?
7. Why does a fresh mixture of transformers compute exactly what the shared model computes?
8. Your omni model's text scores fall during joint training. Give two likely causes and their fixes.
9. Why might balancing modalities by batches be unfair, and what would you balance by instead?
10. With one 24 GB GPU for a day, would you choose early fusion or adapters with reused encoders?
    Justify with compute.
