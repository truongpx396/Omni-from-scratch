# Style guide

Every chapter should read like Chapter 03, the pilot chapter. This page shows how to get there.
The automatic rules live in `tools/readability.py`. The examples below come from real drafts of
the pilot.

## The short version

- Write to one learner, as "you". Use the present tense and the active voice.
- Keep sentences short: about 10 words on average, never more than 35.
- Explain the idea before you show the code. Every code cell needs a prose cell before it.
- Define each new term the first time you use it, and make it **bold**.
- Show a tiny example the learner can check on paper before the general version.
- Never write `simply`, `obviously` or `trivially`. They make readers feel slow.

## Five rewrites from the pilot

### 1. Split long sentences

```text
Before: Big scores are a problem because softmax turns them into weights like 0.99 and 0.01,
which means each word ends up looking at only one other word and learning slows down a lot.
```

```text
After: Big scores are a problem. Softmax turns them into weights like 0.99 and 0.01. Then each
word looks at only one other word, and learning gets slow.
```

One idea per sentence. The learner can stop and check each one.

### 2. Define jargon before you use it

```text
Before: Now we add the causal mask and compute MHA with the fused SDPA kernel.
```

```text
After: A causal mask is a grid of yes/no values. Word i may look at word j only if j comes at
or before i. ... This is called multi-head attention (MHA).
```

Each term gets a plain definition first. The abbreviation comes after the full name.

### 3. Put the idea before the code

```text
Before: [a 30-line code cell] "The code above computes attention."
```

```text
After: "Attention has three steps: score, normalize, mix." [a short code cell with one comment
per step] [the expected output]
```

The learner knows what to look for before reading the code.

### 4. Start with numbers the learner can check by hand

```text
Before: Let x be a random tensor of shape (2, 128, 512).
```

```text
After: We use three words. Each word is a vector with two numbers: the = [1, 0], cat = [0, 1],
sat = [1, 1]. Let us do row 1 on paper.
```

Small numbers make the idea visible. Big random tensors hide it.

### 5. Replace vague words with what to do

```text
Before: Make sure the mask is handled robustly to avoid subtle issues.
```

```text
After: Now prove the mask works. We change only the last word, by a lot. If the mask works, the
outputs for the first four words must not move at all.
```

Tell the learner the exact check, and what result to expect.

## Checklist before you open a pull request

1. `python tools/readability.py chapters/<your chapter> --report` passes.
2. Every runnable step has an **Expected output** block, and it matches a real run.
3. The pitfalls table has at least three rows: symptom, cause and fix.
4. The Recap has exactly five one-sentence bullets.
5. A friend who knows only Python can follow the first two sections.
