# Fused Triton kernels for an FP8 LLM: a quick ablation

Qwen2.5-3B-Instruct on one NVIDIA L4 (24 GB, 300 GB/s, 72 W). Each optimisation is a switch, so each speedup has one cause.
FP8 here is hardware FP8: Triton emits `mma...e4m3.e4m3` on this GPU.

![ladder](results/1_ladder.png)

| batch 1 | TTFT pp512 | TTFT pp1024 | TTFT pp2048 | TPOT (pp2048) | launches / decode step |
|---|---|---|---|---|---|
| BF16, plain PyTorch | 83 ms | 218 ms | 587 ms | 32.9 ms | 1924 |
| FP8, one kernel per op | 64 ms | 188 ms | 572 ms | 38.5 ms | 2680 |
| FP8 + fused kernels | 46 ms | 147 ms | 457 ms | 20.7 ms | 624 |
| FP8 + fused + FlashAttention | 34 ms | 75 ms | 160 ms | 15.9 ms | 372 |
| ... + CUDA graph for decode | 35 ms | 75 ms | 160 ms | 15.6 ms | 1 |
| vLLM 0.35 FP8, default | 50 ms | 95 ms | 195 ms | 16.9 ms | – |

Every run, with p99 and batch sizes up to 32: [results/summary.md](results/summary.md).

## What each step teaches

**1. FP8 alone is not a speedup.** The matmul is about 2x faster, but quantize/dequantize add kernels. Decode got *slower* (32.9 → 38.5 ms),
and the GPU sat idle for about 45% of each step waiting for the CPU.

![decode step](results/2_decode_step.png)

**2. Fusion removes launches and memory round trips.** See [tkb/kernels.py](tkb/kernels.py):

| fused kernel | replaces |
|---|---|
| `_norm_quant` | RMSNorm, absmax, quantize |
| `_gemm_fused` | FP8 matmul, dequantize, bias, residual add |
| `_swiglu_fused` | gate matmul, up matmul, SiLU, multiply (one shared load of x) |
| `_rope_cache` | split QKV, RoPE, write KV cache |

What does *not* fuse: quantizing the MLP output needs the max of a whole row, and one GEMM tile only sees part of it.

**3. FlashAttention matters most for prefill.** It never writes the T x S score matrix to memory. At pp2048 it cuts TTFT 2.9x on top of fusion.
In decode, one program serves all 8 query heads that share a KV head, so K and V are read once rather than 8 times.

![prefill](results/3_prefill.png)

**4. CUDA graphs and fusion fix overlapping problems.** A graph replays the whole decode step from one launch.
Without fusion it saves 13.6 ms per token (32.6 → 19.0); after fusion only 0.3 ms. Fusion still wins because it also cuts GPU time (18.7 → 15.1 ms).

**5. Decode is then limited by memory bandwidth.** Each token reads ~3.4 GB of weights, so 300 GB/s gives a floor of ~11.3 ms. We are at 14.7-15.6 ms.

**6. Tune inside the model.** An isolated decode GEMM reported over 1 TB/s because its weights fit in the 48 MB L2 cache.
Inside the model, `BLOCK_K` 64 → 256 made decode ~20% faster (`benchmarks/tune_in_model.py`).

## Comparison with vLLM 0.35

Same checkpoints, same prompts, same GPU, same KPI definitions.

![vllm](results/4_vllm.png)

**Single request (batch 1)**

| | TTFT pp512 | TTFT pp1024 | TTFT pp2048 | TPOT (pp1024) | ITL p99 (pp1024) | decode tok/s (pp1024) |
|---|---|---|---|---|---|---|
| vLLM BF16, default | 61 ms | 126 ms | 241 ms | 25.7 ms | 26.1 ms | 39 |
| vLLM FP8, eager | 50 ms | 99 ms | 211 ms | 21.8 ms | 23.3 ms | 46 |
| vLLM FP8, CUDA graphs only | 53 ms | 101 ms | 212 ms | 17.5 ms | 18.6 ms | 57 |
| vLLM FP8, default | 50 ms | 95 ms | 195 ms | 16.7 ms | 17.9 ms | 60 |
| **Custom optimization (FP8 + fused + Flash + graph)** | **35 ms** | **75 ms** | **160 ms** | **15.1 ms** | **16.1 ms** | **66** |

**Batched (pp1024, 128 output tokens): output tokens/s end to end**

| | batch 1 | batch 4 | batch 16 | batch 32 | TTFT at batch 16 |
|---|---|---|---|---|---|
| vLLM BF16, default | 38 | 131 | 357 | 495 | 2.0 s |
| vLLM FP8, eager | 45 | 157 | 449 | 608 | 1.7 s |
| vLLM FP8, CUDA graphs only | 55 | 186 | 459 | 620 | 1.7 s |
| vLLM FP8, default | 58 | 198 | **495** | **678** | **1.5 s** |
| Custom optimization | **64** | **228** | 488 | 426 | 2.0 s |

![vllm scaling](results/5_vllm_scaling.png)

* **One request at a time:** this engine is faster, with 18-29% lower TTFT and 10% lower TPOT (pp1024). It has no scheduler, sampling or paged KV cache, so it also does less work.
* **Batch 16:** throughput is a tie (488 vs 495 tok/s). This engine decodes faster (TPOT 17.2 vs 20.4 ms) but its prefill is slower (2.0 vs 1.5 s).
* **Batch 32:** vLLM is far ahead (678 vs 426 tok/s). This engine gets slower than at batch 16, mostly in prefill (TTFT 6.4 vs 3.0 s). We have not profiled why.
* **Inside vLLM:** FP8 instead of BF16, both at default settings, gives 35% lower TPOT. Going from eager to CUDA graphs gives 20%.
* vLLM already merges q/k/v and gate/up in eager mode, so "eager" is not "unfused". The default level (O2) was measured as a bundle: we did not check which of its fusion passes fired.

For serving, use vLLM. The point of this engine is to show where the speed comes from.

## Correctness

WikiText-2 perplexity (16 x 1024 tokens): HF BF16 8.38, this engine BF16 8.39, FP8 8.46. All FlashAttention variants checked give identical tokens batched and unbatched.
The naive-attention variants do not always (55-78% token match over 32 greedy steps). Rounding differences between batch shapes are the likely cause, but we did not confirm it.

## KPIs and caveats

* **TTFT**: prompt ids on host → first token on host. **TPOT**: (last − first) / (n − 1). **Prefill tok/s**: prompt tokens / TTFT. **Output tok/s**: end to end.
* Random-token prompts, 128 output tokens, greedy, median of 5 runs, warm-up excluded, vLLM prefix cache off.
* Triton's Python launcher is slower than PyTorch's C++ dispatch, which inflates the cost of unfused kernels.
* Run benchmarks one at a time. When two overlapped on this GPU, vLLM's TPOT doubled (17 → 36 ms). Those runs are excluded: charts and tables use `results/bench_clean.jsonl`, while new runs append to `results/bench.jsonl`.
* `bf16-compile` is not a fair picture of `torch.compile`: it runs naive attention over a padded static cache, which is very slow at large batches.

## Run

```bash
python -m venv .venv && .venv/bin/pip install vllm matplotlib
hf download RedHatAI/Qwen2.5-3B-Instruct-FP8-dynamic && hf download Qwen/Qwen2.5-3B-Instruct
./run_all.sh            # or: verify | engine | vllm
.venv/bin/python benchmarks/plot.py results/bench.jsonl   # no argument = the published runs
```
