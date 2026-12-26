# Chapter 20 quiz: answer key

1. Adapters keep the language model's text skills and reuse strong pretrained encoders, so little
   compute goes into perception. Early fusion puts every modality in one vocabulary, so the model
   can read and generate any modality the same way, but it must learn perception from scratch and
   needs far more compute.
2. Random connectors feed the language model noise; if it trains on that noise it learns to ignore
   its inputs and may lose text skills. Freezing it lets the connectors learn to speak its language
   first, cheaply.
3. A separate Talker keeps speech generation out of the Thinker's sequence, so text reasoning and
   speech can be trained and sized separately (and the Thinker stays a text model). Interleaving
   lets one model plan speech and text together with no second model, at the cost of longer
   sequences.
4. A video is a sequence of images: the video connector runs the image connector on every frame
   and puts the frame tokens in time order, so both share one encoder and its training.
5. They give each token a time (and row/column) position, so tokens from the same moment of sound
   and picture line up. Image, speech and text batches have no such timeline, so ordinary positions
   are right for them; using the positions only when present lets one model read every batch.
6. The feed-forward layers get one copy per modality; attention, embeddings and norms stay shared.
   Attention must stay shared so tokens of different modalities can still read each other in one
   sequence.
7. Every copy starts as an exact copy of the shared feed-forward layer, so each token gets the same
   output whichever copy it goes through; the copies only drift apart with training.
8. Too little text in the mixture: raise its share. A learning rate too high after unfreezing the
   language model: lower it, or give the language model a smaller rate. (Also: connectors not
   aligned first; align them in S2.)
9. A batch of video clips holds many more tokens than a batch of short questions, so equal batch
   counts give very unequal amounts of learning signal and compute. Balance by tokens (or by
   compute) per modality instead.
10. Adapters with reused encoders: a day on one 24 GB GPU buys about 5 × 10^18 FLOPs, enough for a
    ~0.2B-parameter language model. Early fusion would spend that compute learning perception from
    raw tokens and end up far weaker; adapters spend it on the Thinker and borrow perception.
