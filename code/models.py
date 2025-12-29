import torch.nn as nn
import torch

# Linear Model
class LinearLM(nn.Module):
    def __init__(self, vocab_size, embed_dim):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim)
        self.fc = nn.Linear(embed_dim, vocab_size)

    def forward(self, idx):
        x = self.embed(idx)  
        return self.fc(x)  

# 3-Layer MLP LM
class MLPLM(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_layers=3, activation="relu"):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim)

        layers = []
        dim = embed_dim
        act = nn.ReLU() if activation == "relu" else nn.GELU()

        for _ in range(num_layers):
            layers += [nn.Linear(dim, hidden_dim), act]
            dim = hidden_dim

        layers.append(nn.Linear(dim, embed_dim))
        self.mlp = nn.Sequential(*layers)
        self.out = nn.Linear(embed_dim, vocab_size)

    def forward(self, idx):
        x = self.embed(idx)
        x = self.mlp(x)
        return self.out(x)

# Multi-Head Self-Attention LM
class SelfAttentionLM(nn.Module):
    def __init__(self, vocab_size, embed_dim, num_heads):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim)
        self.pos = nn.Embedding(256, embed_dim)

        self.attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.ff = nn.Sequential(
            nn.Linear(embed_dim, 4*embed_dim),
            nn.ReLU(),
            nn.Linear(4*embed_dim, embed_dim),
        )
        self.out = nn.Linear(embed_dim, vocab_size)

    def forward(self, idx):
        B, T = idx.shape
        pos_ids = torch.arange(T, device=idx.device)
        x = self.embed(idx) + self.pos(pos_ids)[None, :, :]
        x, _ = self.attn(x, x, x)
        x = self.ff(x)
        return self.out(x)

# Mini Transformer Language Model
class TransformerLM(nn.Module):
    def __init__(self, vocab_size, embed_dim, num_layers, num_heads, mlp_ratio=4):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim)
        self.pos = nn.Embedding(256, embed_dim)

        encoder_layers = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=mlp_ratio * embed_dim,
            batch_first=True,
        )
        self.tr = nn.TransformerEncoder(encoder_layers, num_layers)

        self.out = nn.Linear(embed_dim, vocab_size)

    def forward(self, idx):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.embed(idx) + self.pos(pos)[None,:,:]
        x = self.tr(x)
        return self.out(x)