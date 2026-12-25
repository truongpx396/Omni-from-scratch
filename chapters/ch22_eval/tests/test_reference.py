"""Reference checks for Chapter 22: scorers, the sandbox, task wiring, contamination and reports."""

import json

import pytest
import torch
import torch.nn as nn

from omni.core.report import validate_report
from omni.eval.contamination import contaminated_items
from omni.eval.harness import Bundle, run_task
from omni.eval.report import eval_card, full_report, markdown_table
from omni.eval.tasks import core_mini, humaneval_mini, vqa_mini
from omni.tokenizers.bpe import BPETokenizer


class FavoriteTokens(nn.Module):
    """A fake language model that always finds the same two tokens very likely."""

    def __init__(self, vocab, favorites):
        super().__init__()
        self.vocab, self.favorites = vocab, favorites
        self.dummy = nn.Parameter(torch.zeros(1))

    def forward(self, ids, targets=None, cache=None):
        """Logits (B, T, vocab): 5 for the favorites, 0 elsewhere."""
        logits = torch.zeros(*ids.shape, self.vocab)
        logits[..., self.favorites] = 5.0
        return logits, None


def test_choice_logprob_matches_a_hand_computed_value():
    tok = BPETokenizer()  # bytes only: " a" is [32, 97]
    model = FavoriteTokens(tok.vocab_size, [32, 97])
    expected = torch.log_softmax(model(torch.zeros(1, 1, dtype=torch.long))[0][0, 0], -1)[97]
    assert core_mini.choice_logprob(model, tok, "x", "a") == pytest.approx(expected.item())


def test_multiple_choice_accuracy_picks_the_most_likely_choice(tmp_path):
    tok = BPETokenizer()
    items = [{"context": "q", "choices": ["b", "a", "c"], "answer": 1},
             {"context": "q", "choices": ["a", "b", "c"], "answer": 2}]
    path = tmp_path / "items.jsonl"
    path.write_text("\n".join(json.dumps(i) for i in items), encoding="utf-8")
    bundle = Bundle("text", FavoriteTokens(tok.vocab_size, [32, 97]), tok, None, None)
    assert core_mini.run(bundle, path=path) == {"core_mini": 0.5}


def test_code_runs_in_a_separate_process_with_a_time_limit():
    prompt, tests = humaneval_mini.PROBLEMS[0]
    assert humaneval_mini.passes(prompt + "    return a + b", tests)
    assert not humaneval_mini.passes(prompt + "    return a * b", tests)
    assert not humaneval_mini.passes(prompt + "    while True:\n        pass", tests, timeout=1.0)
    assert humaneval_mini.body_only("    return 1\n\ndef other():\n    pass") == "    return 1\n"


def test_vqa_answers_are_normalized():
    assert vqa_mini.normalize_answer("The Two!") == "two"
    assert vqa_mini.normalize_answer("a red  circle.") == "red circle"


def test_cider_lite_on_fixtures():
    refs = [["a red circle at the top left"], ["a blue square at the bottom"]]
    assert vqa_mini.cider_lite(["a red circle at the top left", "a blue square at the bottom"],
                               refs) == pytest.approx(10.0)
    assert vqa_mini.cider_lite(["green", "yellow"], refs) == 0.0
    partial = vqa_mini.cider_lite(["a red circle", "a blue square"], refs)
    assert 0.0 < partial < 10.0


def test_wer_task_wiring_with_a_recognizer():
    from omni.audio.asr import CTCModel
    from omni.audio.encoder import AudioEncoder
    from omni.core.config import Config

    torch.manual_seed(0)
    model = CTCModel(AudioEncoder(80, 32, 1, 2, downsample=4)).eval()
    result = run_task(Bundle("asr", model, None, Config(), None), "wer-librispeech-mini", n=2)
    assert result["group"] == "speech_in" and result["scores"]["wer"] >= 0.0


def test_tasks_that_do_not_fit_or_lack_a_part_are_skipped_with_a_reason(tmp_path):
    text = Bundle("text", None, None, None, None)
    assert "needs a video model" in run_task(text, "avqa-mini")["skipped"]
    assert "needs a image model" in run_task(text, "vqa-mini")["skipped"]
    speaker = Bundle("speech-out", None, None, None, None)
    skipped = run_task(speaker, "tts-intelligibility", asr=tmp_path / "missing")["skipped"]
    assert "speech recognizer" in skipped


def test_contamination_check_finds_planted_leaks_only():
    tests = ["plants make their food through photosynthesis", "the sun rises in the east today"]
    corpus = ["we know plants make their food through photosynthesis in leaves", "unrelated text"]
    assert contaminated_items(tests, corpus, n=5) == [0]
    assert contaminated_items(tests, ["nothing in common here at all"], n=5) == []


RESULTS = {
    "core-mini": {"group": "text", "scores": {"core_mini": 0.3}, "n": 40, "seconds": 0.1},
    "vqa-mini": {"skipped": "needs a image model, not text"},
    "tts-intelligibility": {"group": "speech_out", "scores": {"asr_wer": 0.4}, "n": 20,
                            "seconds": 1.0},
}


def test_report_merge_gives_a_schema_valid_report_card(tmp_path):
    card = eval_card(RESULTS, {"first_token_ms": 12.0, "first_audio_ms": 80.0})
    assert card["scores"]["text"] == {"core_mini": 0.3} and card["scores"]["vision"] == {}
    report = full_report(card, tmp_path, run_id="eval-test")
    assert validate_report(tmp_path / "report.json") == report
    assert report["latency"]["first_audio_ms"] == 80.0
    assert "skipped: needs a image model" in markdown_table(RESULTS)
    with pytest.raises(ValueError, match="first_audio_ms"):
        full_report(eval_card(RESULTS), tmp_path)
