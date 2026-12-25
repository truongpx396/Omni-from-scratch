# GENERATED from chapters/ch12_pref_rl/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch12_pref_rl (see its README for the explanation)."""

import json
import random
import re

NAMES = ["Tom", "Ana", "Ben", "Mia", "Sam", "Zoe", "Leo", "Ivy"]
THINGS = ["apples", "books", "coins", "pens", "cards", "eggs"]


def make_item(rng):
    """One word problem: {"prompt", "answer" (worked, ends with #### n), "gold"}."""
    name, things, a, b = rng.choice(NAMES), rng.choice(THINGS), rng.randint(2, 9), rng.randint(1, 9)
    if rng.random() < 0.5:
        q, work, gold = f"{name} has {a} {things} and gets {b} more.", f"{a} + {b}", a + b
    else:
        q, work, gold = f"{name} has {a + b} {things} and gives away {b}.", f"{a + b} - {b}", a
    prompt = f"{q} How many {things} does {name} have now?"
    return {"prompt": prompt, "answer": f"{work} = {gold}. #### {gold}", "gold": gold}


def extract_answer(text):
    """The number after the last '####', as an int (commas allowed), or None."""
    found = re.findall(r"####\s*(-?[\d,]*\d)", text)
    return int(found[-1].replace(",", "")) if found else None


def score(response, item):
    """1.0 if the response's final answer equals the gold answer, else 0.0."""
    return float(extract_answer(response) == item["gold"])


def make_dialogue(rng):
    """A training conversation: a word problem and its worked answer."""
    item = make_item(rng)
    return [{"role": "user", "content": item["prompt"]},
            {"role": "assistant", "content": item["answer"]}]


def from_gsm8k(record):
    """A real GSM8K record {"question", "answer"} as an item."""
    return {"prompt": record["question"], "answer": record["answer"],
            "gold": extract_answer(record["answer"])}


def eval_items(n=200, seed=12345, path=None):
    """n held-out problems: made up from a fixed seed, or the first n of a GSM8K .jsonl file."""
    if path:
        with open(path, encoding="utf-8") as f:
            return [from_gsm8k(json.loads(line)) for line in f if line.strip()][:n]
    rng = random.Random(seed)
    return [make_item(rng) for _ in range(n)]


def write_dialogues(src, dst):
    """Turn a GSM8K .jsonl file into conversations for Chapter 11's fine-tuning data."""
    with open(dst, "w", encoding="utf-8") as out:
        for item in eval_items(10**9, path=src):
            messages = [{"role": "user", "content": item["prompt"]},
                        {"role": "assistant", "content": item["answer"]}]
            out.write(json.dumps({"messages": messages}) + "\n")
