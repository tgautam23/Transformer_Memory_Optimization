import argparse
import torch
from src.core.measure import measure
from src.models.tiny_transformer import TinyTransformer
from src.training.train_loop import train_steps
from src.checkpointing.ckpt_blocks import CheckpointedBlock
from src.attention.baseline_attention import scaled_dot_product_attention

def attn_wrapper(Q,K,V,mask=None):
    return scaled_dot_product_attention(Q,K,V,mask=mask)

parser = argparse.ArgumentParser()
parser.add_argument('--layers', type=int, default=4)
parser.add_argument('--seq', type=int, default=256)
parser.add_argument('--d', type=int, default=128)
parser.add_argument('--heads', type=int, default=4)
parser.add_argument('--head-dim', type=int, default=32)
parser.add_argument('--dff', type=int, default=256)
parser.add_argument('--batch', type=int, default=8)
args = parser.parse_args()

print("Training baseline (no checkpointing)...")
base = TinyTransformer(d_model=args.d, heads=args.heads, head_dim=args.head_dim, d_ff=args.dff, layers=args.layers, attn_impl=attn_wrapper)
with measure():
    base_loss = train_steps(base, steps=20, batch=args.batch, seq=args.seq)
print(f"Baseline loss: {base_loss:.4f}")

print("Training with checkpointing...")
# TODO: rebuild model, replacing every block with CheckpointedBlock(block)
print(">> Implement CheckpointedBlock and swap it into TinyTransformer to run this part.")
