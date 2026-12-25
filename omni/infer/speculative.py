# GENERATED from chapters/ch23_inference_serving/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch23_inference_serving (see its README for the explanation)."""

import torch
import torch.nn as nn


class EarlyExit(nn.Module):
    """A draft model: the target's first n blocks, then its final norm and output layer."""

    def __init__(self, target, n_blocks=1):
        super().__init__()
        self.target, self.n = target, n_blocks

    def forward(self, ids):
        """ids (B, T) -> (logits, None), using only the first n blocks."""
        x = self.target.tok_emb(ids)
        for block in self.target.blocks[:self.n]:
            x = block(x)[0]
        return self.target.head(self.target.norm(x)), None


@torch.no_grad()
def speculative_generate(target, draft, prompt, max_new_tokens, k=4):
    """Greedy decoding of target, sped up by draft guesses; returns (tokens, stats)."""
    device = next(target.parameters()).device
    seq, calls, accepted = list(prompt), 0, 0
    while len(seq) - len(prompt) < max_new_tokens:
        guess = []
        for _ in range(k):  # the draft guesses k tokens, one at a time
            logits = draft(torch.tensor([seq + guess], device=device))[0]
            guess.append(int(logits[0, -1].argmax()))
        logits = target(torch.tensor([seq + guess], device=device))[0][0]  # one target pass
        calls += 1
        choice = logits[len(seq) - 1:].argmax(dim=-1).tolist()  # target's token at each place
        n = next((i for i in range(k) if guess[i] != choice[i]), k)
        accepted += n
        seq += guess[:n] + [choice[n]]  # kept guesses, then the target's own next token
    new = seq[len(prompt):len(prompt) + max_new_tokens]
    return new, {"target_calls": calls, "accepted_per_call": accepted / calls}
