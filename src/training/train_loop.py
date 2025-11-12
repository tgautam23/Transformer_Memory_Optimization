import torch
from torch import nn
from .toy_data import make_toy_batch

def train_steps(model, steps=50, batch=8, seq=64, vocab=200, lr=1e-3, device=None):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    model.train()
    losses = []
    for _ in range(steps):
        x,y = make_toy_batch(batch=batch, seq=seq, vocab=vocab, device=device)
        logits = model(x)
        loss = loss_fn(logits.view(-1, logits.size(-1)), y.view(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return sum(losses)/len(losses)
