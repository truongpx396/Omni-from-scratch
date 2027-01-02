"""GENERATED from appendix/G_practitioner_finetune_open_omni/main.py (cells tagged `summary`): edit main.py, not this file.

Run: python summary.py --config configs/smoke.toml
"""

def one_gpu(config):
    """The config, set to train on one GPU even when several are visible (Kaggle's T4 x2)."""
    if config.n_gpu > 1:  # reading n_gpu sets up the devices, once
        config._n_gpu = 1  # transformers keeps the GPU count here; there is no public setting
    return config


def main(argv=None):
    """Fine-tune a Hub model with LoRA on spoken-instruction transcripts; report exact match."""
    import argparse
    import random
    import tempfile
    import tomllib

    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    from omni.data.multimodal.synth_speech import instruction_pair

    parser = argparse.ArgumentParser(description="Appendix G: practitioner fine-tuning")
    parser.add_argument("--config", default="configs/smoke.toml", help="path to a TOML config")
    parser.add_argument("--steps", type=int, default=None, help="override train.max_steps")
    args = parser.parse_args(argv)
    with open(args.config, "rb") as f:
        s = tomllib.load(f)
    rows = [({"prompt": [{"role": "user", "content": q}],
              "completion": [{"role": "assistant", "content": a}]})
            for q, a in (instruction_pair(random.Random(i)) for i in range(400))]
    tok = AutoTokenizer.from_pretrained(s["model"]["id"])
    model = get_peft_model(AutoModelForCausalLM.from_pretrained(s["model"]["id"]), LoraConfig(
        r=s["lora"]["r"], lora_alpha=s["lora"]["alpha"], target_modules="all-linear",
        task_type="CAUSAL_LM", modules_to_save=s["lora"].get("modules_to_save")))
    steps = args.steps or s["train"]["max_steps"]
    bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8  # not a T4
    config = SFTConfig(output_dir=tempfile.mkdtemp(), max_steps=steps,
                       per_device_train_batch_size=s["train"]["batch_size"],
                       learning_rate=s["train"]["lr"], save_strategy="no", report_to=[],
                       bf16=bf16, use_cpu=not torch.cuda.is_available())
    result = SFTTrainer(model=model, args=one_gpu(config), train_dataset=Dataset.from_list(rows),
                        processing_class=tok).train()
    print(f"final training loss {result.training_loss:.2f}")


if __name__ == "__main__":
    main()
