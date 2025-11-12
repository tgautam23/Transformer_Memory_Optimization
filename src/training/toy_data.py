import torch

def make_toy_batch(batch=8, seq=64, vocab=200, device=None):
    x = torch.randint(1, vocab, (batch, seq), device=device)
    y = torch.roll(x, shifts=-1, dims=1)  # predict next token
    return x, y
