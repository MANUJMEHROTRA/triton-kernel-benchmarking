"""Tune tile sizes inside the real model.

An isolated GEMM benchmark lies at decode shapes: one 22 MB weight matrix fits in the L4's 48 MB L2,
so it reports >1 TB/s. Inside the model ~2.8 GB of weights stream past each step and nothing is cached.
"""
import os, sys, time, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tkb import kernels as K
from tkb.model import Qwen2
m = Qwen2("fp8-fused+flash+graph", 1)
ids = torch.randint(1000, 100000, (1, 2048), device="cuda")

def decode_ms(ctx=1024, n=40):
    m.graphs = {}
    t = m.prefill(ids[:, :ctx]).argmax(-1, keepdim=True)
    for _ in range(3): t = m.decode(t)
    torch.cuda.synchronize(); s = time.perf_counter()
    for _ in range(n): t = m.decode(t)
    torch.cuda.synchronize(); return (time.perf_counter() - s) / n * 1e3
def prefill_ms(L=2048, n=4):
    m.prefill(ids[:, :L]); torch.cuda.synchronize(); s = time.perf_counter()
    for _ in range(n): m.prefill(ids[:, :L])
    torch.cuda.synchronize(); return (time.perf_counter() - s) / n * 1e3
def sweep(table, key, cands, f):
    r = []
    for c in cands:
        table[key] = c
        try: r.append((f(), c))
        except Exception as e: print(c, type(e).__name__)
    r.sort(); table[key] = r[0][1]
    print(key, "best->worst", [(round(a, 2), c) for a, c in r], flush=True)

G, A = K.GEMM_CONFIGS, K.ATTN_CONFIGS
sweep(G, "decode", [(16, n, k, w) for n in (16, 32, 64, 128) for k in (64, 128, 256) for w in (2, 4, 8) if n * k <= 128 * 128], decode_ms)
sweep(A, "decode", [(16, n, w) for n in (32, 64, 128, 256) for w in (2, 4, 8)], decode_ms)
sweep(G, "prefill", [(128, 64, 64, 4), (128, 64, 64, 8), (64, 128, 64, 4), (64, 64, 64, 4), (64, 128, 128, 4), (128, 64, 128, 8), (64, 64, 128, 4), (128, 128, 64, 8)], prefill_ms)
sweep(A, "prefill", [(b, n, w) for b in (32, 64, 128) for n in (32, 64, 128) for w in (4, 8)], prefill_ms)
