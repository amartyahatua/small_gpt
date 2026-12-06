import urllib.request
import os
import tiktoken
import torch
import torch.nn as nn
from torch.nn import functional as F

# 1. Hyperparameters (Tuned for a ~5,145-token dataset)
batch_size = 16
block_size = 64       # Context window length
max_iters = 600       # Fewer iterations needed on a small text file
eval_interval = 100
learning_rate = 5e-4
device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
n_embd = 128          # Embedding dimension
n_head = 4            # Number of attention heads
n_layer = 4           # Number of Transformer blocks
dropout = 0.2         # Higher dropout prevents overfitting on small text

torch.manual_seed(42)

# 2. Download 'the-verdict.txt' if not already present locally
file_path = "the-verdict.txt"
if not os.path.exists(file_path):
    url = "https://githubusercontent.com"
    urllib.request.urlretrieve(url, file_path)

with open(file_path, "r", encoding="utf-8") as f:
    raw_text = f.read()

# 3. BPE Tokenization via tiktoken
tokenizer = tiktoken.get_encoding("gpt2")
vocab_size = tokenizer.n_vocab  # 50,257 tokens

token_ids = tokenizer.encode(raw_text)
print(f"Total characters: {len(raw_text)} | Total BPE tokens: {len(token_ids)}")

data = torch.tensor(token_ids, dtype=torch.long)
n = int(0.9 * len(data))
train_data, val_data = data[:n], data[n:]

def get_batch(split):
    d = train_data if split == 'train' else val_data
    ix = torch.randint(len(d) - block_size, (batch_size,))
    x = torch.stack([d[i:i+block_size] for i in ix])
    y = torch.stack([d[i+1:i+block_size+1] for i in ix])
    return x.to(device), y.to(device)

# 4. Separate Input Embedding + Positional Encoding Module
class InputPositionalEncoding(nn.Module):
    """Converts token IDs to vectors and adds learned positional encodings."""
    def __init__(self, vocab_size, n_embd, block_size, dropout):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, n_embd)
        self.position_embedding = nn.Embedding(block_size, n_embd)
        self.drop = nn.Dropout(dropout)

    def forward(self, idx):
        B, T = idx.shape
        tok_emb = self.token_embedding(idx)                                # (B, T, n_embd)
        pos_emb = self.position_embedding(torch.arange(T, device=idx.device)) # (T, n_embd)
        return self.drop(tok_emb + pos_emb)

# 5. Causal Multi-Head Self-Attention
class CausalSelfAttention(nn.Module):
    def __init__(self):
        super().__init__()
        assert n_embd % n_head == 0
        self.c_attn = nn.Linear(n_embd, 3 * n_embd, bias=False)
        self.c_proj = nn.Linear(n_embd, n_embd, bias=False)
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)
        self.register_buffer("bias", torch.tril(torch.ones(block_size, block_size))
                                     .view(1, 1, block_size, block_size))

    def forward(self, x):
        B, T, C = x.size()
        q, k, v = self.c_attn(x).split(n_embd, dim=2)

        k = k.view(B, T, n_head, C // n_head).transpose(1, 2)
        q = q.view(B, T, n_head, C // n_head).transpose(1, 2)
        v = v.view(B, T, n_head, C // n_head).transpose(1, 2)

        att = (q @ k.transpose(-2, -1)) * (1.0 / (k.size(-1) ** 0.5))
        att = att.masked_fill(self.bias[:, :, :T, :T] == 0, float('-inf'))
        att = F.softmax(att, dim=-1)
        att = self.attn_dropout(att)

        y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.c_proj(y))

# 6. Feed-Forward & Transformer Block
class FeedForward(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.GELU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = CausalSelfAttention()
        self.ln2 = nn.LayerNorm(n_embd)
        self.ffwd = FeedForward()

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x

# 7. GPT Model receiving Positional-Encoded Embeddings
class GPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_encoder = InputPositionalEncoding(vocab_size, n_embd, block_size, dropout)
        self.blocks = nn.Sequential(*[Block() for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)

        # Weight tying: shares parameters between input token embeddings and output logits
        self.input_encoder.token_embedding.weight = self.lm_head.weight

    def forward(self, idx, targets=None):
        # Step A: Encode tokens + positions before entering Transformer blocks
        x = self.input_encoder(idx)

        # Step B: Pass through Transformer decoder blocks
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            B, T, C = logits.shape
            loss = F.cross_entropy(logits.view(B * T, C), targets.view(B * T))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx

# 8. Train and Generate from a Prompt
model = GPT().to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.1)

for iter in range(max_iters):
    xb, yb = get_batch('train')
    logits, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

    if iter % eval_interval == 0 or iter == max_iters - 1:
        print(f"Step {iter:3d} | Train Loss: {loss.item():.4f}")

# Generate text starting from a prompt in the style of The Verdict
model.eval()
prompt = "I had always thought Jack Gisburn"
start_ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=device)
generated_ids = model.generate(start_ids, max_new_tokens=50)[0].tolist()
print("\nGenerated Text:\n", tokenizer.decode(generated_ids))