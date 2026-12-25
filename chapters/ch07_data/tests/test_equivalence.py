"""Equivalence tests: packing documents with a document mask changes nothing per document."""

import torch
import torch.nn.functional as F

from omni.data.pipeline.pack import document_mask, pack_documents
from omni.nn.modern.model import ModernConfig, ModernGPT


def test_pack_keeps_every_token_and_labels_documents():
    docs = [[1, 2, 3], [4, 5], [6, 7, 8, 9]]
    tokens, doc_ids = pack_documents(docs, seq_len=4)
    assert tokens.tolist() == [[1, 2, 3, 4], [5, 6, 7, 8]]  # the final partial row is dropped
    assert doc_ids.tolist() == [[0, 0, 0, 1], [0, 1, 1, 1]]  # ids restart in each row


def test_document_mask_is_causal_and_per_document():
    mask = document_mask(torch.tensor([0, 0, 1, 1]))
    assert mask.tolist() == [[True, False, False, False], [True, True, False, False],
                             [False, False, True, False], [False, False, True, True]]


def test_packed_loss_equals_unpacked_loss_per_document():
    torch.manual_seed(0)
    model = ModernGPT(ModernConfig(vocab_size=40, seq_len=64, d_model=32, n_layers=2,
                                   n_heads=4)).eval()
    a, b = torch.randint(0, 40, (1, 9)), torch.randint(0, 40, (1, 11))
    packed = torch.cat([a, b], dim=1)
    doc_ids = torch.tensor([[0] * 9 + [1] * 11])
    with torch.no_grad():
        logits, _ = model(packed, doc_ids=doc_ids)
        alone, _ = model(b)
    loss_packed = F.cross_entropy(logits[0, 9:-1], b[0, 1:])
    loss_alone = F.cross_entropy(alone[0, :-1], b[0, 1:])
    assert torch.allclose(loss_packed, loss_alone, atol=1e-5)
