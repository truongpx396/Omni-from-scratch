"""Overfit test for Appendix G: LoRA (plus the output layer) teaches a tiny model four answers."""

import tempfile

import pytest
import torch


@pytest.mark.net
def test_tiny_model_memorizes_four_answers():
    pytest.importorskip("peft")
    pytest.importorskip("trl")
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    model_id = "hf-internal-testing/tiny-random-LlamaForCausalLM"
    tok = AutoTokenizer.from_pretrained(model_id)
    torch.manual_seed(0)
    model = get_peft_model(AutoModelForCausalLM.from_pretrained(model_id), LoraConfig(
        r=16, lora_alpha=32, target_modules="all-linear", task_type="CAUSAL_LM",
        modules_to_save=["lm_head"]))
    pairs = [("opposite of up", "down"), ("opposite of on", "off"), ("repeat go", "go"),
             ("opposite of yes", "no")]
    rows = [{"prompt": [{"role": "user", "content": q}],
             "completion": [{"role": "assistant", "content": a}]} for q, a in pairs] * 8
    config = SFTConfig(output_dir=tempfile.mkdtemp(), max_steps=150,
                       per_device_train_batch_size=8, learning_rate=0.02, save_strategy="no",
                       report_to=[], use_cpu=True)
    result = SFTTrainer(model=model, args=config, train_dataset=Dataset.from_list(rows),
                        processing_class=tok).train()
    assert result.training_loss < 5.0  # from about ln 32,000 = 10.4
