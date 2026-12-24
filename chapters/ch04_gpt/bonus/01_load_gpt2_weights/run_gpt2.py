"""Load GPT-2 small's weights into our GPT and let it continue a prompt."""

import torch
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

from omni.nn.gpt import GPT, GPTConfig, load_gpt2_state_dict
from omni.nn.sampling import generate

hf = GPT2LMHeadModel.from_pretrained("gpt2")
tok = GPT2TokenizerFast.from_pretrained("gpt2")
model = GPT(GPTConfig()).eval()
load_gpt2_state_dict(model, hf.state_dict())
torch.manual_seed(0)
ids = torch.tensor([tok.encode("The best way to learn something new is")])
print(tok.decode(generate(model, ids, max_new_tokens=30, top_p=0.9)[0]))
