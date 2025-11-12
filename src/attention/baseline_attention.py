import torch
import math

# === Exercise 1.0: Naïve scaled dot‑product attention (reference/baseline) ===

@torch.no_grad()
def scaled_dot_product_attention(Q, K, V, mask=None):
    """Q,K,V: (B, H, T, D); mask: optional (B, 1, T, T) add -inf where masked."""
    B, H, T, D = Q.shape
    scale = 1.0 / math.sqrt(D)
    # TODO: implement naive attention with explicit scores and probs
    # Hints:
    # 1) scores = torch.einsum('bhtd,bhsd->bhts', Q, K)
    # 2) apply scale and mask
    # 3) probs = torch.softmax(scores, dim=-1)
    # 4) out   = torch.einsum('bhts,bhsd->bhtd', probs, V)
    raise NotImplementedError
