import torch

# === Exercise 1.2a: Multi-Query Attention (shared K/V across heads) ===

@torch.no_grad()
def mqa_attention(Q, K, V, mask=None):
    """Q: (B,Hq,T,D); K,V: (B,1,T,D) shared. Returns (B,Hq,T,D)."""
    B, Hq, T, D = Q.shape
    # TODO: broadcast K,V over heads and call a memory-light attention (e.g., your flash_attention_cpu)
    # Hint: you can import inside function to avoid circular deps.
    raise NotImplementedError
