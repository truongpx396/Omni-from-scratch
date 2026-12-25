"""Reference checks for Chapter 16: quantizers, the codec, its loss and the reused Mimi codec."""

import math

import pytest
import torch

from omni.audio.losses import multi_scale_stft_loss
from omni.tokenizers.codec_scratch import SpeechCodec, bitrate
from omni.tokenizers.fsq import FSQ
from omni.tokenizers.rvq import ResidualVQ
from omni.tokenizers.vq import ImageVQVAE, VectorQuantizer, codebook_usage


def test_straight_through_estimator_passes_gradients_to_the_encoder():
    torch.manual_seed(0)
    model = ImageVQVAE(n_codes=16, dim=8, width=8)
    images = torch.rand(2, 3, 16, 16) * 2 - 1
    model(images, images)[1].backward()
    first = model.encoder[0].weight.grad
    assert first is not None and first.abs().sum() > 0


def test_nearest_entry_and_identity_gradient():
    vq = VectorQuantizer(2, 2).eval()
    vq.codebook.copy_(torch.tensor([[0.0, 0.0], [1.0, 1.0]]))
    z = torch.tensor([[0.9, 0.7], [0.1, -0.2]], requires_grad=True)
    quantized, codes, _ = vq(z)
    quantized.sum().backward()
    assert codes.tolist() == [1, 0] and quantized.tolist() == [[1.0, 1.0], [0.0, 0.0]]
    assert torch.equal(z.grad, torch.ones_like(z))


def test_ema_update_follows_the_formula():
    vq = VectorQuantizer(2, 2, decay=0.9, dead_below=0.0)
    vq.ready.fill_(True)  # skip starting from data
    vq.codebook.copy_(torch.tensor([[0.0, 0.0], [1.0, 1.0]]))
    vq.total.copy_(vq.codebook)
    flat = torch.tensor([[0.2, 0.0], [0.8, 1.2], [1.0, 0.6]])
    vq(flat)  # codes: 0, 1, 1
    count = torch.tensor([0.9 * 1 + 0.1 * 1, 0.9 * 1 + 0.1 * 2])
    total = torch.tensor([[0.9 * 0 + 0.1 * 0.2, 0.0], [0.9 + 0.1 * 1.8, 0.9 + 0.1 * 1.8]])
    assert torch.allclose(vq.count, count)
    assert torch.allclose(vq.codebook, total / count[:, None])


def test_dead_codes_restart_on_inputs():
    vq = VectorQuantizer(4, 2, dead_below=0.5)
    vq.ready.fill_(True)
    vq.codebook.copy_(torch.tensor([[0.0, 0.0], [9.0, 9.0], [8.0, 8.0], [7.0, 7.0]]))
    vq.total.copy_(vq.codebook)
    vq.count.fill_(0.3)  # entries 1-3 are rarely picked
    flat = torch.randn(64, 2) * 0.1
    vq(flat)
    rows = {tuple(r) for r in flat.tolist()}
    assert all(tuple(vq.codebook[i].tolist()) in rows for i in (1, 2, 3))


def test_codebook_usage():
    used, perplexity = codebook_usage(torch.tensor([0, 1, 2, 3]), 8)
    assert used == 0.5 and perplexity == pytest.approx(4.0)


def test_fsq_levels_and_mixed_radix_codes():
    fsq = FSQ((8, 5, 5, 5))
    values, codes = fsq(torch.randn(50000, 4) * 4)
    assert [len(values[:, d].unique()) for d in range(4)] == [8, 5, 5, 5]
    assert codes.min() == 0 and codes.max() == 999 and fsq.codebook_size == 1000
    v, c = fsq(torch.tensor([[-50.0, -50.0, -50.0, -50.0], [50.0, 50.0, 50.0, 50.0]]))
    assert c.tolist() == [0, 999] and v[0].tolist() == [-1.0, -1.0, -1.0, -1.0]


def test_rvq_error_falls_with_each_added_codebook():
    torch.manual_seed(0)
    rvq = ResidualVQ(6, 32, 8)
    data = torch.randn(2048, 8)
    for _ in range(20):
        rvq(data)
    rvq.eval()
    errors = [((rvq(data, k)[0] - data) ** 2).mean().item() for k in range(1, 7)]
    assert all(a > b for a, b in zip(errors, errors[1:], strict=False))
    _, codes, _ = rvq(data[:5])
    assert torch.allclose(rvq.decode(codes), rvq(data[:5])[0], atol=1e-6)


def test_codec_frame_rate_shapes_and_bitrate():
    codec = SpeechCodec(width=8, dim=16, n_codebooks=4, n_codes=64)
    wav = torch.randn(2, 16000 * 2) * 0.1  # 2 seconds
    codes = codec.encode(wav)
    assert codec.frame_rate == 12.5 and codes.shape == (2, 4, 25)
    assert codec.decode(codes).shape == wav.shape
    assert codec(wav, wav)[0].shape == wav.shape
    assert bitrate(8, 1024, 12.5) == 1000.0 and bitrate(4, 64, 12.5) == 4 * 6 * 12.5


def test_multi_scale_stft_loss():
    torch.manual_seed(0)
    x = torch.randn(2, 8000) * 0.1
    assert multi_scale_stft_loss(x, x).item() == pytest.approx(0.0, abs=1e-6)
    silent = multi_scale_stft_loss(torch.zeros_like(x), x)
    assert math.isfinite(silent.item()) and silent > multi_scale_stft_loss(x * 0.9, x)


@pytest.mark.net
def test_reused_mimi_round_trip_shapes():
    pytest.importorskip("transformers")
    from omni.tokenizers.reused_mimi import load_mimi

    mimi = load_mimi(n_codebooks=8)
    codes = mimi.encode(torch.zeros(1, 24000))  # 1 s at 24 kHz
    assert codes.shape[:2] == (1, 8) and codes.shape[2] in (12, 13)
    assert mimi.decode(codes).shape[-1] >= 23000
