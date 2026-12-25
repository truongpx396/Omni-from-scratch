# GENERATED from chapters/ch11_sft_lora/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch11_sft_lora (see its README for the explanation)."""

import random

WORDS = ["cat", "dog", "sun", "tree", "book", "fish", "bird", "milk", "rain", "door", "ship",
         "road", "star", "moon", "cake", "shoe", "hat", "lamp", "king", "rock"]
NUMBERS = {2: "two", 3: "three", 4: "four"}
KINDS = ("capitals", "repeat", "reverse", "quotes", "first", "last")
SYSTEM = "Follow the instruction exactly."


def make_item(rng, kind=None):
    """One instruction: {"kind", "prompt", "answer", "words", "n"}."""
    kind = kind or rng.choice(KINDS)
    words, n = rng.sample(WORDS, 3), rng.choice(list(NUMBERS))
    w, listed = words[0], " ".join(words)
    prompt = {"capitals": f"Write the word {w} in capital letters.",
              "repeat": f"Say {w} {NUMBERS[n]} times.",
              "reverse": f"Reverse these words: {listed}",
              "quotes": f"Put the word {w} in quotes.",
              "first": f"What is the first word of: {listed}?",
              "last": f"What is the last word of: {listed}?"}[kind]
    answer = {"capitals": w.upper(), "repeat": " ".join([w] * n), "reverse": " ".join(words[::-1]),
              "quotes": f'"{w}"', "first": words[0], "last": words[-1]}[kind]
    return {"kind": kind, "prompt": prompt, "answer": answer, "words": words, "n": n}


def score(response, item):
    """1.0 if the response follows the instruction, else 0.0 (a rule check, as in IFEval)."""
    r, words = response.strip(), item["words"]
    ok = {"capitals": lambda: r.isupper() and r == words[0].upper(),
          "repeat": lambda: r.split() == [words[0]] * item["n"],
          "reverse": lambda: r.split() == words[::-1],
          "quotes": lambda: r == f'"{words[0]}"',
          "first": lambda: r == words[0],
          "last": lambda: r == words[-1]}[item["kind"]]()
    return float(ok)


def make_dialogue(rng):
    """A training conversation: one or two instructions, sometimes after a system message."""
    messages = [{"role": "system", "content": SYSTEM}] if rng.random() < 0.3 else []
    for _ in range(2 if rng.random() < 0.2 else 1):
        item = make_item(rng)
        messages += [{"role": "user", "content": item["prompt"]},
                     {"role": "assistant", "content": item["answer"]}]
    return messages


def eval_items(n=60, seed=999):
    """n held-out instructions, the same every time."""
    rng = random.Random(seed)
    return [make_item(rng, KINDS[i % len(KINDS)]) for i in range(n)]
