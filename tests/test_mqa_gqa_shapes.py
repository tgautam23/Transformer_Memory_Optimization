import torch
from src.core.tensor_utils import set_seed, rand_tensors
from src.attention.mqa import mqa_attention
from src.attention.gqa import gqa_attention

def test_mqa_output_shape():
    Q,K,V = rand_tensors(2,64,8,32)
    K_mqa = K.mean(dim=1, keepdim=True)
    V_mqa = V.mean(dim=1, keepdim=True)
    out = mqa_attention(Q,K_mqa,V_mqa)
    assert out.shape == Q.shape

def test_gqa_output_shape():
    B,T,H,D = 2,64,8,32
    Q,K,V = rand_tensors(B,T,H,D)
    G = 4
    K_gqa = K.view(B,G,H//G,T,D).mean(dim=2)
    V_gqa = V.view(B,G,H//G,T,D).mean(dim=2)
    out = gqa_attention(Q,K_gqa,V_gqa,groups=G)
    assert out.shape == Q.shape
