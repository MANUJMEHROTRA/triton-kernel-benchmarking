"""KPI definitions shared by every engine, so the numbers are comparable.

TTFT        prompt token ids on the host -> first output token id on the host (prefill + sampling)
prefill t/s B * prompt_len / TTFT
ITL         gap between consecutive output tokens reaching the host
TPOT        mean ITL = (t_last - t_first) / (n_out - 1)
decode t/s  B / TPOT
total t/s   B * n_out / end-to-end time (output throughput)
"""
import json, os, statistics as st
import torch

N_OUT, REPS, LENS = 128, 5, (512, 1024, 2048)
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "bench.jsonl")

def prompts(B, L, seed=0):
    return torch.randint(1000, 100000, (B, L), generator=torch.Generator().manual_seed(seed))

def summarise(engine, B, L, runs, **extra):
    """runs: list of timestamp lists [t_submit, t_tok1, ..., t_tokN] in seconds."""
    ttft = st.median(r[1] - r[0] for r in runs)
    itl = sorted(b - a for r in runs for a, b in zip(r[1:], r[2:]))
    tpot = st.median((r[-1] - r[1]) / (len(r) - 2) for r in runs)
    e2e = st.median(r[-1] - r[0] for r in runs)
    d = dict(engine=engine, batch=B, prompt=L, n_out=len(runs[0]) - 1, reps=len(runs),
             ttft_ms=ttft * 1e3, prefill_tps=B * L / ttft, tpot_ms=tpot * 1e3,
             itl_p50_ms=itl[len(itl) // 2] * 1e3, itl_p99_ms=itl[int(len(itl) * .99)] * 1e3,
             decode_tps=B / tpot, e2e_s=e2e, total_tps=B * (len(runs[0]) - 1) / e2e, **extra)
    with open(OUT, "a") as f: f.write(json.dumps(d) + "\n")
    print(f"{engine:24s} B={B:<3d} pp{L:<5d} TTFT {d['ttft_ms']:8.1f}ms ({d['prefill_tps']:7.0f} t/s) "
          f"TPOT {d['tpot_ms']:6.2f}ms p99 {d['itl_p99_ms']:6.2f} decode {d['decode_tps']:6.1f} t/s total {d['total_tps']:6.1f} t/s", flush=True)
    return d
