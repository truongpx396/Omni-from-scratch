# GENERATED from chapters/ch22_eval/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch22_eval (see its README for the explanation)."""

import subprocess
import sys
import tempfile
from pathlib import Path

import torch

MODEL_KINDS, GROUP = {"text", "chat"}, "text"
PROBLEMS = [
    ("def add(a, b):\n    \"\"\"Return the sum of a and b.\"\"\"\n",
     "assert add(2, 3) == 5\nassert add(-1, 1) == 0"),
    ("def is_even(n):\n    \"\"\"Return True if n is even.\"\"\"\n",
     "assert is_even(4)\nassert not is_even(7)"),
    ("def square(x):\n    \"\"\"Return x times x.\"\"\"\n",
     "assert square(3) == 9\nassert square(-2) == 4"),
    ("def first(items):\n    \"\"\"Return the first element of a list.\"\"\"\n",
     "assert first([4, 5]) == 4\nassert first(['a']) == 'a'"),
    ("def count_vowels(text):\n    \"\"\"Return how many of a, e, i, o, u are in text.\"\"\"\n",
     "assert count_vowels('banana') == 3\nassert count_vowels('xyz') == 0"),
    ("def reverse(text):\n    \"\"\"Return text backwards.\"\"\"\n",
     "assert reverse('abc') == 'cba'\nassert reverse('') == ''"),
    ("def largest(numbers):\n    \"\"\"Return the largest number in a list.\"\"\"\n",
     "assert largest([3, 9, 2]) == 9\nassert largest([-5, -1]) == -1"),
    ("def word_count(text):\n    \"\"\"Return the number of words in text.\"\"\"\n",
     "assert word_count('a b c') == 3\nassert word_count('one') == 1"),
]


def passes(code, tests, timeout=5.0):
    """True if code followed by tests runs without error in a fresh, isolated process."""
    with tempfile.TemporaryDirectory() as folder:
        script = Path(folder) / "attempt.py"
        script.write_text(code + "\n" + tests + "\n", encoding="utf-8")
        try:
            result = subprocess.run([sys.executable, "-I", str(script)], cwd=folder,
                                    capture_output=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return False
        return result.returncode == 0


def body_only(text):
    """Keep the indented lines that continue the function; stop at the first top-level line."""
    kept = []
    for line in text.split("\n"):
        if line.strip() and not line.startswith((" ", "\t")):
            break
        kept.append(line)
    return "\n".join(kept)


@torch.no_grad()
def complete(model, tok, prompt, max_new_tokens=48):
    """Greedy continuation of prompt, cut to the function body."""
    device = next(model.parameters()).device
    cache, out = model.new_cache(), []
    logits, _ = model(torch.tensor([tok.encode(prompt)], device=device), cache=cache)
    for _ in range(max_new_tokens):
        token = int(logits[0, -1].argmax())
        if token == tok.special["<|eos|>"]:
            break
        out.append(token)
        logits, _ = model(torch.tensor([[token]], device=device), cache=cache)
    return body_only(tok.decode(out))


def run(bundle, n=None, timeout=5.0):
    """{"humaneval_mini": pass@1} over the problems."""
    problems = PROBLEMS[:n]
    solved = sum(passes(prompt + complete(bundle.model, bundle.tok, prompt), tests, timeout)
                 for prompt, tests in problems)
    return {"humaneval_mini": solved / len(problems)}
