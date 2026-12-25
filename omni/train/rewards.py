# GENERATED from chapters/ch12_pref_rl/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch12_pref_rl (see its README for the explanation)."""

import re

from omni.eval.tasks.gsm8k_mini import extract_answer


def correctness(text, gold):
    """1.0 if the final answer is right."""
    return float(extract_answer(text) == gold)


def format_reward(text):
    """1.0 if the text ends with '#### <number>'."""
    return float(re.search(r"####\s*-?[\d,]*\d\s*$", text) is not None)


def math_reward(text, gold, format_weight=0.1):
    """Correctness plus a small bonus for the answer format."""
    return correctness(text, gold) + format_weight * format_reward(text)


def careless_reward(text, gold):
    """1.0 if the right number appears anywhere: a reward that can be gamed (section 7)."""
    return float(str(gold) in re.findall(r"-?\d+", text))
