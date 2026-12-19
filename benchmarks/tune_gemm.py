"""Sweep tile sizes for the fused GEMM / SwiGLU / attention kernels at decode and prefill shapes."""
import itertools, os, sys, time, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tkb import kernels as K

def rnd(*s, dt=torch.bfloat16): return torch.randn(*s, device="cuda", dtype=torch.bfloat16).to(dt)
class L: pass
def lin(N, Kf):
    l = L(); l.w8 = rnd(N, Kf, dt=K.FP8); l.sw = torch.ones(N, device="cuda"); l.bias = None; return l
def gpu_ms(f, n=50):
    for _ in range(3): f()
    ts = []
    for _ in range(5):
        torch.cuda.synchronize(); t = time.perf_counter()
        for _ in range(n): f()
        torch.cuda.synchronize(); ts.append((time.perf_counter() - t) / n * 1e3)
    return min(ts)
if __name__ == "__main__":
    g, u, d = lin(11008, 2048), lin(11008, 2048), lin(2048, 11008)
    for mode, Ms in (("decode", (1, 16)), ("prefill", (512, 2048))):
        BMs = (16,) if mode == "decode" else (32, 64, 128)
        out = []
        for cfg in itertools.product(BMs, (32, 64, 128, 256), (32, 64, 128, 256), (4, 8)):
            if 11008 % cfg[2]: continue          # K must divide evenly for down_proj
            if cfg[0] * cfg[1] * cfg[2] > 128 * 128 * 128: continue
            K.GEMM_CONFIGS[mode] = cfg
            try:
                r = []
                for M in Ms:
                    xa, xb, s = rnd(M, 2048, dt=K.FP8), rnd(M, 11008, dt=K.FP8), torch.ones(M, device="cuda")
                    n = 50 if M <= 16 else 8
                    r += [gpu_ms(lambda: K.swiglu_fp8_fused(xa, s, g, u), n), gpu_ms(lambda: K.linear_fp8_fused(xb, s, d), n)]
                out.append((sum(r), cfg, [round(v, 4) for v in r]))
            except Exception as e:
                print(cfg, type(e).__name__, str(e)[:80])
        out.sort()
        print(mode, "columns: swiglu, down for M in", Ms)
        for o in out[:6] + out[-1:]: print("  ", o[1], o[2], flush=True)
