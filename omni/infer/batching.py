# GENERATED from chapters/ch23_inference_serving/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch23_inference_serving (see its README for the explanation)."""

import time

from omni.infer.engine import generate_batch


class Batcher:
    """Collects prompts, runs them in batches of similar length, and returns answers in order."""

    def __init__(self, model, batch_size=8, max_new_tokens=32, stop_id=None):
        self.model, self.batch_size, self.max_new, self.stop = model, batch_size, max_new_tokens, \
            stop_id
        self.waiting = []

    def submit(self, prompt):
        """Queue a prompt (token ids); returns its request number."""
        self.waiting.append(prompt)
        return len(self.waiting) - 1

    def run(self):
        """Answer every waiting prompt; returns (answers in request order, tokens per second)."""
        order = sorted(range(len(self.waiting)), key=lambda i: len(self.waiting[i]))
        answers, start = [None] * len(self.waiting), time.perf_counter()
        for i in range(0, len(order), self.batch_size):
            chunk = order[i:i + self.batch_size]
            outs = generate_batch(self.model, [self.waiting[j] for j in chunk], self.max_new,
                                  self.stop)
            for j, out in zip(chunk, outs, strict=True):
                answers[j] = out
        seconds, self.waiting = time.perf_counter() - start, []
        return answers, sum(len(a) for a in answers) / seconds
