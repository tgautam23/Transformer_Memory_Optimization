import torch
import torch.nn as nn
from src.checkpointing.ckpt_blocks import CheckpointedBlock

class Dummy(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(8,8)
    def forward(self, x):
        return torch.relu(self.lin(x))

def test_ckpt_runs_forward_backward():
    x = torch.randn(4,8,requires_grad=True)
    block = Dummy()
    y_ref = block(x).sum()
    y_ref.backward()
    ref_grad = x.grad.clone()

    x.grad.zero_()
    y_ckpt = CheckpointedBlock(block)(x).sum()
    y_ckpt.backward()
    assert torch.allclose(ref_grad, x.grad, atol=1e-5, rtol=1e-5)
