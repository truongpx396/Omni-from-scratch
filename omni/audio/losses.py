# GENERATED from chapters/ch16_tokenizers_vq_codec/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch16_tokenizers_vq_codec (see its README for the explanation)."""

import torch


def multi_scale_stft_loss(pred, target, sizes=(256, 512, 1024), floor=1e-3):
    """Mean L1 distance of magnitude and log-magnitude spectrograms at several window sizes."""
    loss = 0.0
    for n in sizes:
        window = torch.hann_window(n, device=pred.device)
        mags = [torch.stft(x, n, n // 4, window=window, return_complex=True).abs()
                for x in (pred, target)]
        loss = loss + (mags[0] - mags[1]).abs().mean()
        loss = loss + ((mags[0] + floor).log() - (mags[1] + floor).log()).abs().mean()
    return loss / len(sizes)
