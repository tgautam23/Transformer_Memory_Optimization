import torch
import pytest
from src.core.tensor_utils import set_seed, rand_tensors
from src.attention.baseline_attention import scaled_dot_product_attention
from src.attention.flash_attention_cpu import flash_attention_cpu

@pytest.mark.parametrize("T,D,block", [(128,32,64),(256,64,64)])
def test_flash_matches_baseline(T, D, block):
    set_seed(0)
    Q,K,V = rand_tensors(2,T,4,D)
    base = scaled_dot_product_attention(Q,K,V)
    flash = flash_attention_cpu(Q,K,V,block_size=block)
    assert torch.allclose(base, flash, atol=1e-5, rtol=1e-5)
