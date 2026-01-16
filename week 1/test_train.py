import torch
import torch.nn.functional as F
from transformers import CharTokenizer, Config, GPT, get_batch, train

device = torch.device("cpu")

# load shakespeare
with open('shakespeare.txt', 'r', encoding='utf-8') as f:
    text = f.read()

# create tokenizer
tokenizer = CharTokenizer(text)
print(f"vocab size: {tokenizer.vocab_size}", flush=True)

# encode
data = torch.tensor(tokenizer.encode(text), dtype=torch.long)

# split
n = int(0.9 * len(data))
train_data = data[:n]
val_data = data[n:]

# config
cfg = Config()
cfg.vocab_size = tokenizer.vocab_size

# create model
torch.manual_seed(42)
model = GPT(cfg).to(device)

# train just 1 epoch
print("Starting training (1 epoch)...", flush=True)
model = train(model, train_data, val_data, cfg, num_epochs=1, batch_size=64, learning_rate=3e-4)
print("Training complete!", flush=True)
