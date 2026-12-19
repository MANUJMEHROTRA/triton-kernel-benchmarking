"""python benchmarks/bench_engine.py VARIANT BATCH  (one process per config: clean memory + compile state)"""
import json, os, sys, time, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import *
from tkb.model import Qwen2
from torch.profiler import profile, ProfilerActivity

name, B = sys.argv[1], int(sys.argv[2])
m = Qwen2(name, B)

def run(ids, n_out):
    ts = [time.perf_counter()]
    t = m.prefill(ids.cuda()).argmax(-1, keepdim=True); t.cpu(); ts.append(time.perf_counter())
    for _ in range(n_out - 1):
        t = m.decode(t); t.cpu(); ts.append(time.perf_counter())
    return ts

def kernel_stats(f, n):
    """GPU kernels executed, launch calls made by the CPU, and GPU-busy time, per call of f."""
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
        for _ in range(n): f()
        torch.cuda.synchronize()
    path = f"/tmp/trace_{os.getpid()}.json"; p.export_chrome_trace(path)
    ev = json.load(open(path))["traceEvents"]; os.remove(path)
    k = [e for e in ev if e.get("cat") == "kernel"]
    launches = [e for e in ev if e.get("cat") in ("cuda_runtime", "cuda_driver") and "Launch" in e["name"]]
    return dict(kernels=len(k) / n, launches=len(launches) / n, gpu_busy_ms=sum(e["dur"] for e in k) / n / 1e3)

for L in (LENS if B == 1 else (1024,)):
    run(prompts(B, L), 8); run(prompts(B, L), 8)          # warm-up: JIT, autotune, graph capture
    torch.cuda.reset_peak_memory_stats()
    runs = [run(prompts(B, L, s), N_OUT) for s in range(REPS)]
    extra = dict(peak_mem_gb=torch.cuda.max_memory_allocated() / 1e9)
    if B == 1:
        ids = prompts(B, L).cuda()
        extra["prefill"] = kernel_stats(lambda: m.prefill(ids), 3)
        tok = [m.prefill(ids).argmax(-1, keepdim=True)]
        def d(): tok[0] = m.decode(tok[0]).clone()
        d(); extra["decode"] = kernel_stats(d, 10)
    s = summarise(name, B, L, runs, **extra)
    if B == 1: print("      ", {k: {a: round(b, 2) for a, b in extra[k].items()} for k in ("prefill", "decode")}, flush=True)
