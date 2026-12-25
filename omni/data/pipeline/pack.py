# GENERATED from chapters/ch07_data/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch07_data (see its README for the explanation)."""

import numpy as np
import torch


def pack_documents(token_lists, seq_len):
    """Concatenate documents into rows of seq_len tokens; drop the last partial row.

    Returns (tokens, doc_ids), both (rows, seq_len). doc_ids restart at 0 in every row.
    """
    tokens, owner = [], []
    for d, ids in enumerate(token_lists):
        tokens.extend(ids)
        owner.extend([d] * len(ids))
    n_rows = len(tokens) // seq_len
    tokens = np.array(tokens[: n_rows * seq_len]).reshape(n_rows, seq_len)
    owner = np.array(owner[: n_rows * seq_len]).reshape(n_rows, seq_len)
    return tokens, owner - owner[:, :1]


def document_mask(doc_ids):
    """Bool (T, T) for one row: causal, and only within the same document."""
    same = doc_ids[:, None] == doc_ids[None, :]
    return same & torch.ones_like(same).tril().bool()
