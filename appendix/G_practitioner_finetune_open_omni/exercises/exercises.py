# ---
# jupyter:
#   jupytext:
#     formats: py:percent
# ---

# %% [markdown]
# # Appendix G exercises
#
# Fill in each `TODO`, then run this file (in a notebook: run all cells). Each check prints
# "pass" or tells you what is wrong.
# The worked answers live in `../solutions/solutions.py`. Try for 15 minutes before you peek.
# These exercises need no extra libraries.

# %% [markdown]
# ## Exercise appG.e1 (warm-up): the prompt-completion format
#
# Turn a question and its answer into the format trl learns from: a dict with a "prompt" list
# holding the user's message and a "completion" list holding the assistant's.

# %%
def to_example(question, answer):
    """{"prompt": [user message], "completion": [assistant message]}."""
    raise NotImplementedError("TODO: two lists of {'role', 'content'} messages")

# %% [markdown]
# ## Exercise appG.e2 (core): what LoRA trains
#
# Given the (inputs, outputs) shape of every linear layer that gets an adapter, return the number
# of parameters LoRA of rank r trains: r × (inputs + outputs) per layer.

# %%
def lora_parameters(shapes, r):
    """Trainable LoRA parameters for linear layers of the given (in, out) shapes."""
    raise NotImplementedError("TODO: sum r * (d_in + d_out)")

# %% [markdown]
# ## Exercise appG.e3 (stretch): a split with no shared answers
#
# If the same answer appears in training and test sets, a model can score by memory. Split
# examples so that every answer lands in only one set: group by answer, and send each group whole
# to the test set until it holds at least `test_share` of the examples. Return (train, test).

# %%
def split_by_answer(rows, test_share=0.2):
    """(train rows, test rows) with no answer in both; rows have 'question' and 'answer'."""
    raise NotImplementedError("TODO: group by answer; fill the test set group by group")

# %% [markdown]
# ## Checks
#
# Run this cell. It tells you which exercises pass.

# %%
def check_split(fn):
    """No shared answers, nothing lost, and a test set of at least the asked share."""
    rows = [{"question": f"q{i}", "answer": ["up", "down", "left", "right", "go"][i % 5]}
            for i in range(50)]
    train, test = fn(rows, 0.3)
    shared = {r["answer"] for r in train} & {r["answer"] for r in test}
    return not shared and len(train) + len(test) == 50 and len(test) >= 15


def run_checks(e1, e2, e3):
    """Check all three exercises and print a short report."""
    tests = {
        "e1": lambda: e1("opposite of up", "down") == {
            "prompt": [{"role": "user", "content": "opposite of up"}],
            "completion": [{"role": "assistant", "content": "down"}]},
        "e2": lambda: e2([(16, 16), (16, 64), (64, 16)], 4) == 768 and e2([], 8) == 0,
        "e3": lambda: check_split(e3),
    }
    results = {}
    for name, check in tests.items():
        try:
            results[name] = check()
        except NotImplementedError:
            results[name] = None
    for name, ok in results.items():
        print(f"{name}: {'not done yet' if ok is None else 'pass' if ok else 'wrong, try again'}")
    if all(results.values()):
        print("all exercise checks passed")


if __name__ == "__main__":
    run_checks(to_example, lora_parameters, split_by_answer)
