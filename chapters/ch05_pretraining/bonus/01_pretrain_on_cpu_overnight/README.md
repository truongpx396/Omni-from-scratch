# Bonus 01: pretrain on a CPU overnight (optional)

No GPU? A laptop can still train a model that writes simple sentences, if you give it a night.

```bash
omni train pretrain --config chapters/ch05_pretraining/configs/smoke.toml \
  train.max_steps=40000 model.d_model=192 model.n_layers=4 model.n_heads=6 \
  data.seq_len=256 eval.every_steps=2000 run.name=ch05-overnight
```

- Use the 5 MB sample, or download more text with `omni data fineweb-sample`.
- Check the log once in a while: `tail runs/ch05-overnight/log.jsonl`.
- In the morning: `omni chat --ckpt runs/ch05-overnight/checkpoints/last`.

Expect a validation loss around 4.0 on the sample. With only 5 MB of text the model starts to
memorize after many steps, so watch for the validation loss rising.
