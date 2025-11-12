import argparse
import torch
from src.core.tensor_utils import set_seed, rand_tensors
from src.core.measure import measure
from src.attention.baseline_attention import scaled_dot_product_attention
from src.attention.flash_attention_cpu import flash_attention_cpu

parser = argparse.ArgumentParser()
parser.add_argument('--batch', type=int, default=2)
parser.add_argument('--seq', type=int, default=512)
parser.add_argument('--heads', type=int, default=4)
parser.add_argument('--d', type=int, default=64)
parser.add_argument('--block', type=int, default=128)
args = parser.parse_args()

B,H,T,D = args.batch, args.heads, args.seq, args.d
set_seed(0)
Q,K,V = rand_tensors(B,T,H,D)

print("Baseline attention...")
with measure():
    out_base = scaled_dot_product_attention(Q,K,V)

print("Flash-style (CPU) attention...")
with measure():
    out_flash = flash_attention_cpu(Q,K,V,block_size=args.block)

max_abs = (out_base - out_flash).abs().max().item()
print(f"max_abs_diff: {max_abs:.3e}")
