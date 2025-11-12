import torch

# === Exercise 1.2b: Grouped Query Attention (GQA) ===

@torch.no_grad()
def gqa_attention(Q, K, V, groups: int, mask=None):
    """Q: (B,H,T,D); K,V: (B,G,T,D); returns (B,H,T,D) with H%G==0."""
    B, H, T, D = Q.shape
    assert H % groups == 0, "H must be divisible by groups"
    heads_per_group = H // groups
    # TODO: For each group g, attend Q[:, g*heads:(g+1)*heads] to K[:, g], V[:, g] then concat
    raise NotImplementedError
