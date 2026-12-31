# ch21: expected outputs

Recorded on 2026-12-31 with PyTorch 2.16.0 on an Apple Silicon laptop CPU (shared with other work,
so times are high).

- **Exact:** the rendered conversation and its token counts.
- **Close (±10 points):** scores before and after fine-tuning.
- **Noisy:** times.

## Starting point and the chat format

Chapter 20's smoke Thinker (`runs/ch20-smoke`), and one spoken, multimodal conversation:

```text
Thinker: 619,168 parameters
44 tokens: 4 image slots, 25 audio slots, learned: 'two<|im_end|>'
```

## Omni instruction tuning (`main.py`, 30 held-out questions per kind)

```text
fine-tuned in 50 s
  image:   0% ->  97%
 spoken:   0% ->  20%
  video:   0% -> 100%
   text: 100% ->  97%
 safety:  50% ->  93%
text score 100% -> 97%: drop +3%, within tolerance
greedy 87%; best of 4 samples 93%
```

Before tuning, the Thinker has seen pictures, sounds and clips only in Chapter 20's plain question
format, never inside chat turns, so those scores start at 0%. The text guard allows a drop of up to 5 points.

## `python summary.py --config configs/smoke.toml` (300 steps in the notebook)

```text
{'image': '23%', 'spoken': '7%', 'video': '70%', 'text': '100%', 'safety': '87%'}
```

The smoke config's 800 steps are checked by `tests/test_smoke.py`. Over four seeds, safety
scored 87% to 100%. With three training phrasings instead of seven, it scored 63% to 87% on a
laptop and 50% on Windows: the model learned the sentence pattern instead of the action.

## Full run

Pending (see `PENDING`): fine-tuning the full Chapter 20 model on the open instruction mixture.
