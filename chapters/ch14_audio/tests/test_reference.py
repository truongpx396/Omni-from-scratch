"""Reference checks for Chapter 14: features, word error rate, the encoders and CTC decoding."""

import json

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from omni.audio.asr import greedy_decode
from omni.audio.encoder import AudioEncoder
from omni.audio.mel import hz_to_mel, log_mel, mel_filterbank, mel_to_hz, stft
from omni.audio.reused_whisper import WhisperEncoder
from omni.audio.speech_lm import AudioConnector
from omni.audio.wer import edit_counts, wer
from omni.data.multimodal.audio_text import (
    ALPHABET,
    ids_to_text,
    make_tone_utterance,
    text_to_ids,
)

# (filter, frequency bin, value): peaks of Whisper-base's published mel filterbank, copied from its
# preprocessor_config.json (revision e37978b90ca9) so this check runs offline.
WHISPER_MEL_PEAKS = [(0, 1, 0.02486259490251541), (10, 10, 0.01990821771323681),
                     (40, 43, 0.014735566452145576), (60, 93, 0.006591092795133591),
                     (79, 192, 0.0031647118739783764)]


@pytest.mark.parametrize("length", [400, 1601, 16000])
def test_stft_matches_torch(length):
    torch.manual_seed(0)
    x = torch.randn(2, length)
    reference = torch.stft(x, 400, 160, window=torch.hann_window(400), return_complex=True)
    assert torch.allclose(stft(x), reference, atol=1e-4)


def test_mel_formulas_on_hand_checked_values():
    assert hz_to_mel(700, "htk") == pytest.approx(781.17, abs=0.01)
    assert hz_to_mel(1000, "htk") == pytest.approx(1000.0, abs=0.05)
    assert hz_to_mel([500, 1000, 6400], "slaney") == pytest.approx([7.5, 15.0, 42.0])
    for scale in ("htk", "slaney"):
        f = np.array([0.0, 300.0, 1000.0, 4000.0, 8000.0])
        assert mel_to_hz(hz_to_mel(f, scale), scale) == pytest.approx(f, abs=1e-6)


def test_mel_filterbank_matches_whisper_on_five_bins():
    bank = mel_filterbank(80, 400, 16000)
    assert bank.shape == (80, 201)
    for f, b, value in WHISPER_MEL_PEAKS:
        assert int(bank[f].argmax()) == b
        assert bank[f, b].item() == pytest.approx(value, rel=1e-6)


def test_log_mel_shape_and_range_at_16_khz():
    torch.manual_seed(0)
    features = log_mel(torch.randn(3, 16000) * 0.1)
    assert features.shape == (3, 80, 100)  # 100 frames per second
    spread = features.amax(dim=(1, 2)) - features.amin(dim=(1, 2))
    assert (spread <= 2.0 + 1e-6).all()  # Whisper's floor: 8 log10 units, divided by 4


@pytest.mark.parametrize(("ref", "hyp", "counts"), [
    ("the cat sat", "the cat sat", (0, 0, 0)),
    ("the cat sat", "the bat sat", (1, 0, 0)),
    ("the cat sat", "the sat", (0, 1, 0)),
    ("the cat sat", "the cat sat down", (0, 0, 1)),
    ("a b c d", "", (0, 4, 0)),
])
def test_edit_counts_on_known_pairs(ref, hyp, counts):
    assert edit_counts(ref.split(), hyp.split()) == counts


def test_wer_over_a_corpus():
    assert wer(["the cat sat", "hello"], ["the bat sat down", "hello"]) == pytest.approx(2 / 4)
    assert wer(["a b"], ["x y z w"]) == pytest.approx(4 / 2)  # insertions can exceed 100%


def test_conv_subsampling_gives_12_5_and_25_frames_per_second():
    eight_seconds = torch.randn(1, 80, 800)
    slow = AudioEncoder(width=32, layers=1, heads=2, downsample=8)
    fast = AudioEncoder(width=32, layers=1, heads=2, downsample=4)
    assert slow(eight_seconds).shape == (1, 100, 32) and slow.frame_rate == 12.5
    assert fast(eight_seconds).shape == (1, 200, 32) and fast.frame_rate == 25.0
    assert slow.out_frames(801) == 101 and fast.out_frames(torch.tensor([3, 800])).tolist() == [1, 200]


def test_ctc_greedy_decoding_merges_repeats_and_drops_blanks():
    spelled = "hh_e_ll_lo__"
    ids = torch.tensor([[0 if c == "_" else ALPHABET.index(c) + 1 for c in spelled]])
    frames = F.one_hot(ids, len(ALPHABET) + 1).float()
    assert greedy_decode(frames, [len(spelled)]) == ["hello"]
    assert greedy_decode(frames, [3]) == ["h"]  # only the first 3 frames are real


def test_character_ids_round_trip():
    assert ids_to_text(text_to_ids("it's ten")) == "it's ten"
    assert 0 not in text_to_ids("abc xyz'")  # 0 is the blank


def test_tone_utterances_are_deterministic_and_speech_sized():
    a, b = make_tone_utterance(5), make_tone_utterance(5)
    assert a["text"] == b["text"] and np.array_equal(a["audio"], b["audio"])
    for seed in range(20):
        u = make_tone_utterance(seed)
        assert 0.3 < len(u["audio"]) / 16000 < 3.5 and set(u["text"]) <= set(ALPHABET)


def test_audio_connector_stacks_frames_to_the_target_rate():
    encoder = AudioEncoder(width=16, layers=1, heads=2, downsample=4)  # 25 frames per second
    connector = AudioConnector(encoder, 32, frame_rate=12.5)
    mel = torch.randn(2, 80, 230)  # 2.3 s -> 58 encoder frames -> 29 tokens
    out = connector(mel)
    assert connector.stack == 2 and out.shape == (2, connector.n_tokens_for(mel), 32)
    assert connector.n_tokens_for(mel) == 29


def test_whisper_encoder_matches_transformers():
    """Same weights, same numbers as the reference WhisperEncoder (small random config)."""
    transformers = pytest.importorskip("transformers")
    from transformers.models.whisper.modeling_whisper import WhisperEncoder as Reference

    config = transformers.WhisperConfig(d_model=32, encoder_layers=2, encoder_attention_heads=4,
                                        encoder_ffn_dim=64, num_mel_bins=80,
                                        max_source_positions=50)
    torch.manual_seed(0)
    reference = Reference(config).eval()
    ours = WhisperEncoder(width=32, layers=2, heads=4, hidden=64, positions=50)
    ours.load_state_dict(reference.state_dict())
    mel = torch.randn(2, 80, 100)
    with torch.no_grad():
        assert torch.allclose(ours(mel), reference(mel).last_hidden_state, atol=1e-5)


@pytest.mark.net
def test_reused_whisper_encoder_gives_512_wide_features_at_50_hz():
    from omni.audio.reused_whisper import load_whisper_encoder

    encoder = load_whisper_encoder()
    with torch.no_grad():
        out = encoder(log_mel(torch.zeros(1, 32000)))
    assert out.shape == (1, 100, 512)


@pytest.mark.net
def test_mel_filterbank_equals_whispers_published_one():
    from huggingface_hub import hf_hub_download

    from omni.audio.reused_whisper import REPO, REVISION

    path = hf_hub_download(REPO, "preprocessor_config.json", revision=REVISION)
    published = torch.tensor(json.load(open(path, encoding="utf-8"))["mel_filters"])
    assert torch.allclose(mel_filterbank(), published.float(), atol=1e-7)
