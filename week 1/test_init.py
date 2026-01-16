import sys
import torch
from transformers import CharTokenizer, Config, GPT

# load shakespeare
with open('shakespeare.txt', 'r', encoding='utf-8') as f:
    text = f.read()

# create tokenizer
tokenizer = CharTokenizer(text)
print(f"vocab size: {tokenizer.vocab_size}", flush=True)

# update config
cfg = Config()
cfg.vocab_size = tokenizer.vocab_size
print(f"config vocab size set to: {cfg.vocab_size}", flush=True)

# create model
device = torch.device("cpu")
torch.manual_seed(42)
model = GPT(cfg).to(device)
print("Model created successfully", flush=True)
