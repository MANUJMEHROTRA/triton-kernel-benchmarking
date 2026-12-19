# Post 1: the kernels (attach results/1_ladder.png and results/2_decode_step.png)

I quantized a 3B model to FP8 and it generated tokens slower.

Qwen2.5-3B on a single NVIDIA L4. The FP8 matmuls really were about 2x faster. But time per token went from 32.9 ms to 38.5 ms.

The profiler showed why. Quantizing adds small steps around every matmul: find the max, scale, cast, multiply, scale back. Run as separate GPU kernels, that came to 2,680 launches per token, and the GPU sat idle almost half the time waiting for the CPU to send the next one.

So I rewrote the hot path in Triton, one change at a time:

1. Fused kernels. Norm + quantize became one kernel. So did matmul + dequantize + residual add, and the two MLP matmuls + activation. Intermediates stay in registers instead of going out to memory and back.
→ 38.5 to 20.7 ms per token

2. FlashAttention. Compute attention tile by tile and never write the full score matrix to memory.
→ time to first token on a 2,048-token prompt: 457 to 160 ms

End to end against plain BF16 PyTorch:
• Time to first token: 587 → 160 ms (3.7x)
• Time per token: 32.9 → 15.6 ms (2.1x), including a small gain from CUDA graphs
• Perplexity: 8.39 → 8.46

Same GPU, and the model's quality barely moved. What changed was how often we launched work and how often we touched memory.

My takeaway: a faster data type only pays off once the kernels around it are fused.

Next post: CUDA graphs, and what happens when you flip the same switches in vLLM.

Code and full numbers: https://github.com/MANUJMEHROTRA/triton-kernel-benchmarking

#LLMInference #Triton #PyTorch #GPU

---

# Post 2: custom kernels vs vLLM (attach results/6_batch.png)

I beat vLLM with 5 custom GPU kernels.

Then I went from 1 user to 16, and found out why people use vLLM.

I took Qwen2.5-3B on a single L4 and moved it to FP8. The math got 2x faster.

The model got slower. 32 ms per token became 38.

The GPU wasn't slow. It was bored. It sat idle 45% of the time, waiting for the CPU to launch 2,680 tiny kernels for every single token.

So I fused them in Triton. 38 ms → 18 ms.

Looked like a win. Then I tried 16 requests at once.

18 ms → 64 ms.

Same kernels, totally different bottleneck. With 1 user, launches were the problem. With 16, it was the KV cache: my attention was making 8 copies of it, per user, per token.

I wrote a FlashAttention kernel that reads the cache in place, and replayed the whole step as one CUDA graph.

64 ms → 17 ms.

Final score against vLLM defaults:

1 user: 15.1 vs 16.7 ms per token. I win.
16 users: 488 vs 495 tokens/sec. Tie.
First token at 16 users: 2.0 vs 1.5 sec. vLLM wins.

And vLLM does that while running a real scheduler. Mine has none.

Batch 1 shows you how fast your kernels are. Batch 16 shows you if your system works.

What's the most misleading benchmark you've trusted?

#LLMInference #vLLM #Triton

---
First comment (keep the link out of the post):
Code, kernels and every number: https://github.com/MANUJMEHROTRA/triton-kernel-benchmarking
