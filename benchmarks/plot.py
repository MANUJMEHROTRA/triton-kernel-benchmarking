"""Build results/*.png and results/summary.md.  python benchmarks/plot.py [file.jsonl]

Default is results/bench_clean.jsonl: runs that had the GPU to themselves. Benchmarks append to results/bench.jsonl.
"""
import json, os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
D = {}
for line in open(sys.argv[1] if len(sys.argv) > 1 else f"{R}/bench_clean.jsonl"):
    d = json.loads(line); D[d["engine"], d["batch"], d["prompt"]] = d      # last run wins
INK, SUB, GRID = "#191919", "#666666", "#e7e7e7"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
plt.rcParams.update({"font.size": 11, "text.color": INK, "axes.labelcolor": SUB, "xtick.color": SUB,
    "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c2c2c2",
    "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True, "savefig.dpi": 180, "savefig.bbox": "tight"})
LAB = {"bf16-eager": "BF16, plain PyTorch", "bf16-compile": "BF16, torch.compile",
       "fp8-unfused": "FP8, one kernel per op", "fp8-unfused+flash": "FP8 + FlashAttention",
       "fp8-unfused+flash+graph": "FP8 + FlashAttention + CUDA graph",
       "fp8-fused": "FP8 + fused kernels", "fp8-fused+flash": "FP8 + fused + FlashAttention",
       "fp8-fused+flash+graph": "FP8 + fused + Flash + CUDA graph",
       "vllm-bf16-O2": "vLLM BF16 (default)", "vllm-fp8-O0": "vLLM FP8, eager",
       "vllm-fp8-graph": "vLLM FP8, CUDA graphs only", "vllm-fp8-O2": "vLLM FP8 (default: compile+fuse+graph)"}

def title(fig, t, sub, y=1.0):
    h = fig.get_figheight()      # offsets in inches, so spacing is the same at every figure size
    fig.text(0.01, y + .32 / h, t, fontsize=15, weight="bold"); fig.text(0.01, y + .08 / h, sub, fontsize=10.5, color=SUB)

def hbars(ax, names, vals, fmt, colors, xlabel):
    y = range(len(names))[::-1]
    ax.barh(y, vals, height=.62, color=colors); ax.set_yticks(list(y), names); ax.grid(axis="y", visible=False)
    for i, v in zip(y, vals): ax.text(v + max(vals) * .012, i, fmt.format(v), va="center", fontsize=10.5)
    ax.set_xlim(0, max(vals) * 1.13); ax.set_title(xlabel, loc="left", fontsize=11, color=SUB); ax.tick_params(length=0)

# 1. ladder
ladder = [e for e in ["bf16-eager", "fp8-unfused", "fp8-fused", "fp8-fused+flash", "fp8-fused+flash+graph"] if (e, 1, 2048) in D]
fig, ax = plt.subplots(1, 2, figsize=(11.5, 3.2), sharey=True)
for a, k, t in zip(ax, ("ttft_ms", "tpot_ms"), ("Time to first token (ms), 2048-token prompt", "Time per output token (ms)")):
    hbars(a, [LAB[e] for e in ladder], [D[e, 1, 2048][k] for e in ladder], "{:.0f}" if k == "ttft_ms" else "{:.1f}", BLUE, t)
title(fig, "Same model, same GPU: what each change buys", "Qwen2.5-3B-Instruct, batch 1, NVIDIA L4. Lower is better.")
fig.tight_layout(); fig.savefig(f"{R}/1_ladder.png")

# 2. where a decode step goes
es = [e for e in ["bf16-eager", "fp8-unfused", "fp8-unfused+flash", "fp8-unfused+flash+graph", "fp8-fused", "fp8-fused+flash", "fp8-fused+flash+graph"] if (e, 1, 1024) in D]
fig, a = plt.subplots(figsize=(10, 3.9)); y = list(range(len(es)))[::-1]
busy = [min(D[e, 1, 1024]["decode"]["gpu_busy_ms"], D[e, 1, 1024]["tpot_ms"]) for e in es]
idle = [D[e, 1, 1024]["tpot_ms"] - b for e, b in zip(es, busy)]
a.barh(y, busy, height=.62, color=BLUE, edgecolor="white", linewidth=1.5, label="GPU running kernels")
a.barh(y, idle, left=busy, height=.62, color=ORANGE, edgecolor="white", linewidth=1.5, label="GPU idle (mostly waiting for the CPU to launch)")
for i, e, b, w in zip(y, es, busy, idle):
    k = D[e, 1, 1024]["decode"]; a.text(b + w + .4, i, f"{b+w:.1f} ms  ·  {k['kernels']:.0f} kernels, {k['launches']:.0f} launch{'es' if k['launches'] > 1 else ''}", va="center", fontsize=10)
a.set_yticks(y, [LAB[e] for e in es]); a.grid(axis="y", visible=False); a.tick_params(length=0); a.set_xlim(0, 56)
a.set_xlabel("ms per decode step"); a.legend(frameon=False, loc="upper center", bbox_to_anchor=(.35, -.16), ncol=2)
title(fig, "Where one decode step goes", "Batch 1, 1024-token context, NVIDIA L4. Per-step time vs. profiler kernel time.", .97)
fig.tight_layout(); fig.savefig(f"{R}/2_decode_step.png")

# 3. prefill scaling
fig, a = plt.subplots(figsize=(8, 4.2)); L = (512, 1024, 2048)
for e, c in (("bf16-eager", BLUE), ("fp8-unfused", ORANGE), ("fp8-fused", AQUA), ("fp8-fused+flash", YELLOW)):
    v = [D[e, 1, l]["prefill_tps"] for l in L]; a.plot(L, v, color=c, lw=2, marker="o", ms=8, mec="white", mew=1.5, label=LAB[e])
    if e != "fp8-unfused":       # sits on top of the BF16 line at pp2048
        a.annotate(f"{v[-1]/1e3:.1f}k", (2048, v[-1]), xytext=(9, -5 if e == "bf16-eager" else 3), textcoords="offset points", va="center", fontsize=10)
a.set_xticks(L, ["pp512", "pp1024", "pp2048"]); a.set_ylim(0); a.set_xlim(430, 2250); a.grid(axis="x", visible=False)
a.yaxis.set_major_formatter(lambda v, _: f"{v/1e3:.0f}k"); a.set_ylabel("prompt tokens / s"); a.tick_params(length=0)
a.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, -.1), ncol=2)
title(fig, "Without FlashAttention, prefill throughput drops fast", "Prefill throughput, batch 1, NVIDIA L4. Higher is better.", .97)
fig.tight_layout(); fig.savefig(f"{R}/3_prefill.png")

# 4. vLLM ladder
es = [e for e in ["vllm-bf16-O2", "vllm-fp8-O0", "vllm-fp8-graph", "vllm-fp8-O2", "fp8-fused+flash+graph"] if (e, 1, 1024) in D and (e, 16, 1024) in D]
if es:
    fig, ax = plt.subplots(1, 3, figsize=(14, 3), sharey=True); col = [AQUA if e.startswith("vllm") else BLUE for e in es]
    names = [LAB[e] if e.startswith("vllm") else "Custom optimization (fused Triton)" for e in es]
    hbars(ax[0], names, [D[e, 1, 1024]["ttft_ms"] for e in es], "{:.0f}", col, "TTFT (ms), batch 1, lower is better")
    hbars(ax[1], names, [D[e, 1, 1024]["tpot_ms"] for e in es], "{:.1f}", col, "TPOT (ms), batch 1, lower is better")
    hbars(ax[2], names, [D[e, 16, 1024]["total_tps"] for e in es], "{:.0f}", col, "Output tokens/s, batch 16, higher is better")
    title(fig, "The same levers inside vLLM", "Qwen2.5-3B-Instruct, pp1024 / 128 output tokens, NVIDIA L4.")
    fig.tight_layout(); fig.savefig(f"{R}/4_vllm.png")

# 5. vLLM scaling
es = [("vllm-bf16-O2", BLUE), ("vllm-fp8-O0", ORANGE), ("vllm-fp8-O2", AQUA), ("fp8-fused+flash+graph", YELLOW)]
nm = {"fp8-fused+flash+graph": "Custom optimization (fused Triton)", "vllm-fp8-O2": "vLLM FP8 (default)"}
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for a, key, xs, t in ((ax[0], "ttft_ms", L, "TTFT (ms) by prompt length, batch 1, lower is better"),
                      (ax[1], "total_tps", (1, 4, 16, 32), "Output tokens/s by batch size, pp1024, higher is better")):
    for e, c in es:
        pts = [(i, D[k][key]) for i, x in enumerate(xs) if (k := (e, 1, x) if a is ax[0] else (e, x, 1024)) in D]
        a.plot(*zip(*pts), color=c, lw=2, marker="o", ms=8, mec="white", mew=1.5, label=nm.get(e, LAB[e]))
    a.set_xticks(range(len(xs)), [f"pp{x}" if a is ax[0] else str(x) for x in xs]); a.set_ylim(0)
    a.grid(axis="x", visible=False); a.tick_params(length=0); a.set_title(t, loc="left", fontsize=11, color=SUB)
fig.legend(*ax[0].get_legend_handles_labels(), frameon=False, loc="upper center", bbox_to_anchor=(.5, .02), ncol=4)
title(fig, "vLLM and custom optimization across prompt lengths and batch sizes", "Qwen2.5-3B-Instruct, 128 output tokens, NVIDIA L4.")
fig.tight_layout(); fig.savefig(f"{R}/5_vllm_scaling.png")

# 6. batch 1 vs batch 16
es = ["bf16-eager", "fp8-unfused", "fp8-fused", "fp8-fused+flash+graph", "vllm-fp8-O2"]
nm = {**LAB, "bf16-eager": "Naive BF16", "fp8-fused+flash+graph": "Custom optimization (fused + Flash + graph)", "vllm-fp8-O2": "vLLM FP8 (default)"}
fig, ax = plt.subplots(1, 2, figsize=(12, 3.2), sharey=True, sharex=True)
for a, b in zip(ax, (1, 16)):
    hbars(a, [nm[e] for e in es], [D[e, b, 1024]["tpot_ms"] for e in es], "{:.1f}", BLUE, f"Time per token (ms), batch {b}")
ax[0].set_xlim(0, 92)
title(fig, "Naive is OK for one user. It falls apart at 16.", "Qwen2.5-3B-Instruct, 1024-token prompts, NVIDIA L4. Lower is better.")
fig.tight_layout(); fig.savefig(f"{R}/6_batch.png")

# tables
with open(f"{R}/summary.md", "w") as f:
    f.write("### Batch 1\n\n| engine | prompt | TTFT ms | prefill tok/s | TPOT ms | ITL p99 ms | decode tok/s | kernels / launches per decode step | GPU busy ms / step |\n|---|---|---|---|---|---|---|---|---|\n")
    for e in LAB:
        for l in L:
            d = D.get((e, 1, l))
            if d:
                k = d.get("decode"); ks = f"{k['kernels']:.0f} / {k['launches']:.0f} | {k['gpu_busy_ms']:.1f}" if k else "– | –"
                f.write(f"| {e} | {l} | {d['ttft_ms']:.1f} | {d['prefill_tps']:.0f} | {d['tpot_ms']:.2f} | {d['itl_p99_ms']:.2f} | {d['decode_tps']:.1f} | {ks} |\n")
    f.write("\n### Batched, pp1024 + 128 output tokens\n\n| engine | batch | TTFT ms | TPOT ms | decode tok/s | output tok/s (end to end) |\n|---|---|---|---|---|---|\n")
    for e in LAB:
        for b in (1, 4, 16, 32):
            d = D.get((e, b, 1024))
            if d: f.write(f"| {e} | {b} | {d['ttft_ms']:.0f} | {d['tpot_ms']:.2f} | {d['decode_tps']:.0f} | {d['total_tps']:.0f} |\n")
