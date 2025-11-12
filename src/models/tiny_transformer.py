import torch
import torch.nn as nn

class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Linear(d_ff, d_model),
        )
    def forward(self, x):
        return self.net(x)

class AttentionProjector(nn.Module):
    def __init__(self, d_model, heads, head_dim):
        super().__init__()
        self.heads = heads
        self.head_dim = head_dim
        self.q = nn.Linear(d_model, heads*head_dim)
        self.k = nn.Linear(d_model, heads*head_dim)
        self.v = nn.Linear(d_model, heads*head_dim)
        self.o = nn.Linear(heads*head_dim, d_model)

    def split(self, x):
        B,T,_ = x.shape
        x = x.view(B, T, self.heads, self.head_dim).transpose(1,2)  # (B,H,T,D)
        return x

    def merge(self, x):
        B,H,T,D = x.shape
        x = x.transpose(1,2).contiguous().view(B, T, H*D)
        return x

class MHA(nn.Module):
    def __init__(self, d_model, heads, head_dim, attn_impl):
        super().__init__()
        self.proj = AttentionProjector(d_model, heads, head_dim)
        self.attn_impl = attn_impl  # function(Q,K,V,mask)->(B,H,T,D)

    def forward(self, x, mask=None):
        Q = self.proj.split(self.proj.q(x))
        K = self.proj.split(self.proj.k(x))
        V = self.proj.split(self.proj.v(x))
        out = self.attn_impl(Q, K, V, mask=mask)
        out = self.proj.o(self.proj.merge(out))
        return out

class Block(nn.Module):
    def __init__(self, d_model, heads, head_dim, d_ff, attn_impl):
        super().__init__()
        self.attn = MHA(d_model, heads, head_dim, attn_impl)
        self.ff = FeedForward(d_model, d_ff)
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)

    def forward(self, x, mask=None):
        x = x + self.attn(self.ln1(x), mask=mask)
        x = x + self.ff(self.ln2(x))
        return x

class TinyTransformer(nn.Module):
    def __init__(self, vocab=200, d_model=128, heads=4, head_dim=32, d_ff=256, layers=2, attn_impl=None):
        super().__init__()
        assert attn_impl is not None, "Provide an attention implementation function"
        self.embed = nn.Embedding(vocab, d_model)
        self.blocks = nn.ModuleList([Block(d_model, heads, head_dim, d_ff, attn_impl) for _ in range(layers)])
        self.ln = nn.LayerNorm(d_model)
        self.out = nn.Linear(d_model, vocab)

    def forward(self, idx, mask=None):
        x = self.embed(idx)  # (B,T,D)
        for b in self.blocks:
            x = b(x, mask=mask)
        x = self.ln(x)
        return self.out(x)
