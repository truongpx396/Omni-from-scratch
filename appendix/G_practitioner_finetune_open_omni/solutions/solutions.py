# ---
# jupyter:
#   jupytext:
#     formats: py:percent
# ---

# %% [markdown]
# # Appendix G solutions
#
# Worked answers to `../exercises/exercises.py`. Each answer comes with a short explanation.

# %% [markdown]
# Setup: we reuse the checks from the exercises file.

# %%
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from exercises import run_checks  # noqa: E402

# %% [markdown]
# ## appG.e1: the prompt-completion format
#
# trl applies the tokenizer's chat template to both parts and masks the prompt's tokens, the same
# split that Chapter 11's `encode_chat` makes by role.

# %%
def to_example(question, answer):
    """{"prompt": [user message], "completion": [assistant message]}."""
    return {"prompt": [{"role": "user", "content": question}],
            "completion": [{"role": "assistant", "content": answer}]}

# %% [markdown]
# ## appG.e2: what LoRA trains
#
# The count does not depend on the model's size beyond the adapted layers' widths, which is why
# LoRA checkpoints are megabytes even for billion-parameter models.

# %%
def lora_parameters(shapes, r):
    """Trainable LoRA parameters for linear layers of the given (in, out) shapes."""
    return sum(r * (d_in + d_out) for d_in, d_out in shapes)

# %% [markdown]
# ## appG.e3: a split with no shared answers
#
# Grouping before splitting is the general rule: split by whatever could leak, such as the
# speaker in speech data, the document in text data, or the answer here.

# %%
def split_by_answer(rows, test_share=0.2):
    """(train rows, test rows) with no answer in both; rows have 'question' and 'answer'."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["answer"]].append(row)
    train, test = [], []
    for answer in sorted(groups):
        (test if len(test) < test_share * len(rows) else train).extend(groups[answer])
    return train, test

# %% [markdown]
# Run the checks on the three answers.

# %%
run_checks(to_example, lora_parameters, split_by_answer)
