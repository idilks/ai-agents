# decoder-only transformer for character-level text generation on shakespeare

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
import einops


device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
)


@dataclass
class Config:
    # smaller config for laptop training on shakespeare
    d_model: int = 256
    n_heads: int = 4
    d_head: int = 64  # d_model // n_heads
    d_mlp: int = 1024  # 4 * d_model
    n_layers: int = 6
    n_ctx: int = 512  # max sequence length
    vocab_size: int = 256  # will be set based on actual vocab
    dropout: float = 0.1

class MultiHeadAttention(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.n_heads = cfg.n_heads
        self.d_head = cfg.d_head

        # linear projections for Q, K, V
        self.W_Q = nn.Linear(cfg.d_model, cfg.n_heads * cfg.d_head)
        self.W_K = nn.Linear(cfg.d_model, cfg.n_heads * cfg.d_head)
        self.W_V = nn.Linear(cfg.d_model, cfg.n_heads * cfg.d_head)

        # output projection
        self.W_O = nn.Linear(cfg.n_heads * cfg.d_head, cfg.d_model)

        self.dropout = nn.Dropout(cfg.dropout)

        # register causal mask buffer
        self.register_buffer(
            "causal_mask",
            torch.triu(torch.ones(cfg.n_ctx, cfg.n_ctx), diagonal=1).bool()
        )

    def forward(self, x):
        # linear projections and split into heads
        Q = einops.rearrange(self.W_Q(x), 'b t (h d) -> b h t d', h=self.n_heads)
        K = einops.rearrange(self.W_K(x), 'b t (h d) -> b h t d', h=self.n_heads)
        V = einops.rearrange(self.W_V(x), 'b t (h d) -> b h t d', h=self.n_heads)

        # attention scores
        attn_scores = einops.einsum(Q, K, 'b h qt d, b h kt d -> b h qt kt') / math.sqrt(self.d_head)

        # apply causal mask
        T = x.shape[1]
        attn_scores = attn_scores.masked_fill(self.causal_mask[:T, :T], float('-inf'))

        # softmax and dropout
        attn_probs = F.softmax(attn_scores, dim=-1)
        attn_probs = self.dropout(attn_probs)

        # apply attention to values
        out = einops.einsum(attn_probs, V, 'b h qt kt, b h kt d -> b h qt d')

        # concatenate heads
        out = einops.rearrange(out, 'b h t d -> b t (h d)')

        # final projection
        out = self.W_O(out)

        return out


class MLP(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.fc1 = nn.Linear(cfg.d_model, cfg.d_mlp)
        self.fc2 = nn.Linear(cfg.d_mlp, cfg.d_model)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x):
        x = self.fc1(x)
        x = F.gelu(x)
        x = self.fc2(x)
        x = self.dropout(x)
        return x

class TransformerBlock(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = MultiHeadAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.mlp = MLP(cfg)

    def forward(self, x):
        # Pre-LN architecture
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class GPT(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg

        # token and position embeddings
        self.token_embedding = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.position_embedding = nn.Embedding(cfg.n_ctx, cfg.d_model)

        # transformer blocks
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])

        # final layer norm and output projection
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        self.dropout = nn.Dropout(cfg.dropout)

        print(f"model initialized with {sum(p.numel() for p in self.parameters())/1e6:.2f}M parameters")

    def forward(self, idx, targets=None):
        B, T = idx.shape

        # get token and position embeddings
        tok_emb = self.token_embedding(idx)  # (B, T, d_model)
        pos = torch.arange(0, T, dtype=torch.long, device=idx.device)  # (T,)
        pos_emb = self.position_embedding(pos)  # (T, d_model)

        # add embeddings and apply dropout
        x = self.dropout(tok_emb + pos_emb)  # (B, T, d_model)

        # pass through transformer blocks
        for block in self.blocks:
            x = block(x)

        # final layer norm
        x = self.ln_f(x)

        # project to vocabulary
        logits = self.head(x)  # (B, T, vocab_size)

        # compute loss if targets provided
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))

        return logits, loss

    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        """
        Generate text from the model.
        idx: (B, T) array of indices in the current context
        """
        for _ in range(max_new_tokens):
            # crop context to last n_ctx tokens
            idx_cond = idx if idx.size(1) <= self.cfg.n_ctx else idx[:, -self.cfg.n_ctx:]

            # forward pass
            logits, _ = self(idx_cond)

            # get logits for last position and apply temperature
            logits = logits[:, -1, :] / temperature

            # optionally crop to top k
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float('-inf')

            # softmax and sample
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)

            # append to sequence
            idx = torch.cat([idx, idx_next], dim=1)

        return idx


# character-level tokenizer
class CharTokenizer:
    def __init__(self, text):
        chars = sorted(list(set(text)))
        self.vocab_size = len(chars)
        self.char_to_idx = {ch: i for i, ch in enumerate(chars)}
        self.idx_to_char = {i: ch for i, ch in enumerate(chars)}

    def encode(self, text):
        return [self.char_to_idx[ch] for ch in text]

    def decode(self, indices):
        return ''.join([self.idx_to_char[i] for i in indices])


# data loader
def get_batch(data, batch_size, block_size):
    """
    Generate a batch of data for training.
    data: tensor of token indices
    """
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    x, y = x.to(device), y.to(device)
    return x, y


def train(model, train_data, val_data, cfg, num_epochs=10, batch_size=32, learning_rate=3e-4):
    """Train the model."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    for epoch in range(num_epochs):
        model.train()
        total_loss = 0
        num_batches = 0

        # training loop
        for i in range(100):  # 100 batches per epoch
            x, y = get_batch(train_data, batch_size, cfg.n_ctx)

            logits, loss = model(x, y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            num_batches += 1

            if (i + 1) % 10 == 0:
                print(f"  batch {i+1}/100 | loss: {loss.item():.4f}", flush=True)

        avg_train_loss = total_loss / num_batches

        # validation
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for _ in range(20):  # 20 validation batches
                x, y = get_batch(val_data, batch_size, cfg.n_ctx)
                logits, loss = model(x, y)
                val_loss += loss.item()
        avg_val_loss = val_loss / 20

        print(f"epoch {epoch+1}/{num_epochs} | train loss: {avg_train_loss:.4f} | val loss: {avg_val_loss:.4f}")

    return model


if __name__ == "__main__":
    # load shakespeare.txt
    with open('shakespeare.txt', 'r', encoding='utf-8') as f:
        text = f.read()

    # create tokenizer
    tokenizer = CharTokenizer(text)
    print(f"vocab size: {tokenizer.vocab_size}")

    # encode entire text
    data = torch.tensor(tokenizer.encode(text), dtype=torch.long)

    # split into train/val
    n = int(0.9 * len(data))
    train_data = data[:n]
    val_data = data[n:]

    # update config with actual vocab size
    cfg = Config()
    cfg.vocab_size = tokenizer.vocab_size

    # create model
    torch.manual_seed(42)
    model = GPT(cfg).to(device)

    # train
    model = train(model, train_data, val_data, cfg, num_epochs=1, batch_size=64, learning_rate=3e-4)

    # generate sample
    print("\n" + "="*50)
    print("SAMPLE GENERATION:")
    print("="*50 + "\n")

    model.eval()
    prompt = "JULIET:"
    context = torch.tensor(tokenizer.encode(prompt), dtype=torch.long, device=device).unsqueeze(0)
    generated = model.generate(context, max_new_tokens=500, temperature=0.8, top_k=200)
    print(tokenizer.decode(generated[0].tolist()))



