import torch

def set_seed(seed: int = 0):
    torch.manual_seed(seed)

def rand_tensors(B, T, H, D, device=None, dtype=torch.float32):
    """Generate Q, K, V with shapes (B, H, T, D)."""
    Q = torch.randn(B, H, T, D, device=device, dtype=dtype)
    K = torch.randn(B, H, T, D, device=device, dtype=dtype)
    V = torch.randn(B, H, T, D, device=device, dtype=dtype)
    return Q, K, V
