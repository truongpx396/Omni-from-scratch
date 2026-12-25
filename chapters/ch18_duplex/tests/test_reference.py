"""Reference checks for Chapter 18: detection, turn-taking, two-stream alignment and dialogues."""

from pathlib import Path

import numpy as np
import torch

from omni.audio.mel import read_wav
from omni.audio.turn_taking import (
    INTERRUPTED,
    LISTENING,
    SPEAKING,
    THINKING,
    TurnTaker,
    simulate,
)
from omni.audio.vad import EnergyVAD, frame_db
from omni.data.multimodal.synth_duplex import NO_WORD, WORDS, make_dialogue
from omni.data.multimodal.synth_speech import OPPOSITE, speak
from omni.tokenizers.codec_scratch import SpeechCodec

SAMPLE = Path(__file__).resolve().parents[3] / "data/samples/audio/1272-141231-0013.wav"


def test_vad_finds_speech_start_and_end():
    tone = speak("stop go")  # 0.1 s of silence, then speech, then 0.1 s of silence
    wave = np.concatenate([np.zeros(8000, np.float32), tone, np.zeros(16000, np.float32)])
    (start, end), = EnergyVAD().segments(wave)
    assert abs(start - 0.6) <= 0.04 and abs(end - (0.5 + len(tone) / 16000 - 0.1)) <= 0.25
    clip, _ = read_wav(SAMPLE)
    found = EnergyVAD().segments(torch.cat([torch.zeros(8000), clip, torch.zeros(8000)]))
    assert len(found) == 1 and 0.5 <= found[0][0] < found[0][1] <= 0.5 + len(clip) / 16000


def test_vad_ignores_quiet_noise_and_short_clicks():
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 0.003, 32000).astype(np.float32)  # about -50 dB
    noise[16000:16320] += 0.5  # one 20 ms click
    assert EnergyVAD().segments(noise) == []
    assert frame_db(np.zeros(320)).item() < -150


def test_turn_taking_follows_the_states():
    machine = TurnTaker()
    machine.on_speech_end(1.0)
    machine.on_reply_ready(1.3)
    machine.on_speech_start(1.8)
    machine.on_playback_stopped(1.8)
    assert [s for _, s in machine.history] == [LISTENING, THINKING, SPEAKING, INTERRUPTED,
                                               LISTENING]


def test_interruption_stops_playback_within_200_ms_in_simulation():
    user = np.zeros(16000 * 3, np.float32)
    first, second = speak("yes"), speak("left")
    user[:len(first)] = first
    for cut_in in (1.3, 1.62, 2.0):  # different moments in the answer
        user[16000:] = 0
        user[int(cut_in * 16000):int(cut_in * 16000) + len(second)] = second
        result = simulate(user, EnergyVAD(), think_seconds=0.2, reply_seconds=3.0)
        speech_starts = cut_in + 0.1
        assert result["cut_at"] is not None and 0 <= result["cut_at"] - speech_starts <= 0.2


def test_two_streams_stay_in_lockstep_at_12_5_hz():
    d = make_dialogue(3)
    codec = SpeechCodec(width=8, dim=16, n_codebooks=2, n_codes=32).eval()
    with torch.no_grad():
        user = codec.encode(torch.as_tensor(d["user"])[None])
        model = codec.encode(torch.as_tensor(d["model"])[None])
    assert len(d["user"]) == len(d["model"]) == 75 * 1280
    assert user.shape == model.shape == (1, 2, 75) and len(d["text"]) == 75


def test_dialogues_follow_their_rules():
    for seed in range(40):
        d = make_dialogue(seed)
        assert [WORDS[w] for w in d["text"] if w != NO_WORD] == [t["reply"] for t in d["turns"]]
        for turn in d["turns"]:
            assert d["text"][turn["model_start"]] == WORDS.index(turn["reply"])
            assert turn["reply"] in OPPOSITE.values()
        if d["cut"] is not None:  # the model is silent from the cut until its next answer
            nxt = min([t["model_start"] for t in d["turns"] if t["model_start"] > d["cut"]] + [75])
            assert not d["model"][d["cut"] * 1280:nxt * 1280].any()
