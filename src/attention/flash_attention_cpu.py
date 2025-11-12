import torch
import math

# === Exercise 1.1: CPU pedagogical FlashAttention (tiling + online softmax) ===

@torch.no_grad()
def flash_attention_cpu(Q, K, V, block_size: int = 128, mask=None):
    """Q,K,V: (B, H, T, D); returns (B,H,T,D)."""
    B, H, T, D = Q.shape
    scale = 1.0 / math.sqrt(D)
    out = torch.zeros_like(Q)

    # TODO: implement tiled online softmax without materializing T x T
    # Pseudocode per (b,h,t):
    # m = -inf; l = 0; y = zeros(D)
    # for s in range(0, T, block_size):
    #   Kb = K[b,h,s:s+bs]; Vb = V[b,h,s:s+bs]
    #   scores = (Q[b,h,t] @ Kb.T) * scale
    #   if mask: apply for indices [t, s:s+bs]
    #   m_new = max(m, scores.max())
    #   l = l*exp(m-m_new) + exp(scores - m_new).sum()
    #   y = y*exp(m-m_new) + (exp(scores - m_new).unsqueeze(1)*Vb).sum(dim=0)
    #   m = m_new
    # out[b,h,t] = y / l
    raise NotImplementedError
