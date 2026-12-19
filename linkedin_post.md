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

# Post 2: custom kernels vs vLLM (attach results/6_batch.png, then results/4_vllm.png)

vLLM (or any serving engine) is not automatically the fastest way to serve a model.

While learning Triton, I wrote 5 custom kernels that beat vLLM at 1 request per batch. Then I sent 16 requests, and the throughput lead was gone. At 32, vLLM was way ahead.

We usually pick an inference engine and assume the GPU is already at its limit. I wanted to check that on a small setup: Qwen2.5-3B, FP8, one NVIDIA L4.

I started with plain PyTorch and changed one thing at a time. TPOT below is for batch 1, 1,024-token prompts.

𝟭. 𝗡𝗮𝗶𝘃𝗲 𝗕𝗙𝟭𝟲: 31.8 ms
Plain PyTorch, no tricks.

𝟮. 𝗙𝗣𝟴, 𝗼𝗻𝗲 𝗸𝗲𝗿𝗻𝗲𝗹 𝗽𝗲𝗿 𝗼𝗽: 38.3 ms
It got slower! The FP8 matmul is ~2x faster, but every quantize and dequantize became its own kernel. 2,680 launches per token, and the GPU sat idle 45% of the time.

𝟯. 𝗙𝘂𝘀𝗲𝗱 𝗸𝗲𝗿𝗻𝗲𝗹𝘀: 18.5 ms
This is what I fused in Triton:
• RMSNorm + absmax + FP8 quantize
• FP8 matmul + dequantize + bias + residual add (Q, K, V also merged into one matmul)
• SwiGLU: gate matmul + up matmul + SiLU + multiply
• QKV split + RoPE + KV cache write
Launches dropped from 2,680 to 624.

𝟰. 𝗙𝗹𝗮𝘀𝗵𝗔𝘁𝘁𝗲𝗻𝘁𝗶𝗼𝗻: 15.4 ms
The 5th kernel. It works tile by tile and never stores the full score matrix. TTFT also halved, 147 → 75 ms.

𝟱. 𝗖𝗨𝗗𝗔 𝗴𝗿𝗮𝗽𝗵: 15.1 ms
The whole decode step replays from 1 launch. Small gain, because fusion had already fixed the launch problem. On unfused kernels, the same trick gave 32.6 → 19 ms.

Then I moved to batch 16, and the bottleneck changed.

Batch 1 is a launch problem. Batch 16 is a memory problem.

Weights are read once and shared by all 16 requests, but the KV cache isn't shared. My naive attention also copied it 8x to match the query heads (GQA), so with fused kernels alone TPOT went from 18.5 to 64.4 ms. Reading the cache in place inside the attention kernel fixed that: 17.2 ms.

𝗖𝘂𝘀𝘁𝗼𝗺 𝗸𝗲𝗿𝗻𝗲𝗹𝘀 𝘃𝘀 𝘃𝗟𝗟𝗠 𝟬.𝟯𝟱 𝗱𝗲𝗳𝗮𝘂𝗹𝘁𝘀
• Batch 1 TTFT: 75 vs 95 ms (mine wins)
• Batch 1 TPOT: 15.1 vs 16.7 ms (mine wins)
• Batch 16 throughput: 488 vs 495 tok/s (basically a tie)
• Batch 16 TTFT: 2.0 vs 1.5 s (vLLM wins)
• Batch 32 throughput: 426 vs 678 tok/s (vLLM wins by a big margin)

At 32, my prefill is the weak spot: TTFT is 6.4 s vs 3.0 s. That's what I want to look at next.

And mine has no scheduler, no sampling and no paged KV cache. vLLM does all that, ties at 16 and pulls away at 32. That's the impressive part.

So for one user, there is speed left on the table. For real traffic, I'd still use vLLM.

And if you only benchmark at batch 1, you may be fixing the wrong bottleneck.

Here is my work: https://github.com/MANUJMEHROTRA/triton-kernel-benchmarking

#LLMInference #vLLM #Triton
