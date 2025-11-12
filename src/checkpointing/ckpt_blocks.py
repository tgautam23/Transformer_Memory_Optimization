import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

# === Exercise 1.3: Activation Checkpointing ===

class CheckpointedBlock(nn.Module):
    def __init__(self, block: nn.Module):
        super().__init__()
        self.block = block

    def forward(self, x, mask=None):
        # TODO: wrap the block call in torch.utils.checkpoint.checkpoint
        # Hint: checkpoint'd function must take only Tensor args; capture mask in a closure.
        raise NotImplementedError
