import argparse
import torch
from src.core.tensor_utils import set_seed, rand_tensors
from src.core.measure import measure
from src.attention.baseline_attention import scaled_dot_product_attention
from src.attention.mqa import mqa_attention
from src.attention.gqa import gqa_attention

parser = argparse.ArgumentParser()
parser.add_argument('--batch', type=int, default=2)
parser.add_argument('--seq', type=int, default=512)
parser.add_argument('--heads', type=int, default=8)
parser.add_argument('--d', type=int, default=64)
parser.add_argument('--gqa-groups', type=int, default=4)
args = parser.parse_args()

B,H,T,D = args.batch, args.heads, args.seq, args.d
set_seed(0)
Q,K,V = rand_tensors(B,T,H,D)

print("Baseline MHA (per-head K,V)...")
with measure():
    out_mha = scaled_dot_product_attention(Q,K,V)

print("MQA (shared K,V across heads)...")
K_mqa = K.mean(dim=1, keepdim=True)  # placeholder projection
V_mqa = V.mean(dim=1, keepdim=True)
with measure():
    out_mqa = mqa_attention(Q, K_mqa, V_mqa)

print(f"MQA diff vs MHA: {(out_mqa - out_mha).abs().max().item():.3e}")

print("GQA (grouped K,V)...")
G = args.gqa_groups
K_gqa = K.view(B,G, H//G, T, D).mean(dim=2)  # (B,G,T,D)
V_gqa = V.view(B,G, H//G, T, D).mean(dim=2)
with measure():
    out_gqa = gqa_attention(Q, K_gqa, V_gqa, groups=G)

print(f"GQA diff vs MHA: {(out_gqa - out_mha).abs().max().item():.3e}")
