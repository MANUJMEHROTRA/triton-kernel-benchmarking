"""Triton kernels for FP8 Qwen2.5 inference.

Two families live here on purpose:

  *  UNFUSED: one kernel per mathematical op (absmax, quantize, gemm, dequantize).
  *  FUSED:   the same maths, with neighbouring ops folded into one kernel so that
              intermediates stay in registers instead of going through GPU memory.

FP8 scheme (matches the compressed-tensors checkpoint, so it is the same maths as vLLM):
  weights      e4m3, one scale per OUTPUT channel   W[n, k] ~= w8[n, k] * sw[n]
  activations  e4m3, one scale per TOKEN (dynamic)  X[m, k] ~= x8[m, k] * sx[m]
  => Y[m, n] = (x8 @ w8.T)[m, n] * sx[m] * sw[n] + bias[n]

Shapes: M = tokens (batch * seq), K = input features, N = output features.
"""
import torch
import triton
import triton.language as tl

E4M3_MAX = 448.0
FP8 = torch.float8_e4m3fn


def next_pow2(n):
    return 1 << (n - 1).bit_length()


# --------------------------------------------------------------------------- #
# UNFUSED: four launches and three round trips through memory per linear layer
# --------------------------------------------------------------------------- #
@triton.jit
def _absmax_scale(x_ptr, s_ptr, K, BLOCK_K: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_K)
    x = tl.load(x_ptr + row * K + offs, mask=offs < K, other=0.0).to(tl.float32)
    s = tl.maximum(tl.max(tl.abs(x), axis=0), 1e-8) / 448.0
    tl.store(s_ptr + row, s)


@triton.jit
def _quantize(x_ptr, s_ptr, x8_ptr, K, BLOCK_K: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_K)
    x = tl.load(x_ptr + row * K + offs, mask=offs < K, other=0.0).to(tl.float32)
    s = tl.load(s_ptr + row)
    tl.store(x8_ptr + row * K + offs, (x / s).to(tl.float8e4nv), mask=offs < K)


@triton.jit
def _gemm_raw(x8_ptr, w8_ptr, acc_ptr, M, N, K,
              BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    offs_m = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    mask_m, mask_n = offs_m < M, offs_n < N
    x_ptrs = x8_ptr + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = w8_ptr + offs_n[:, None] * K + offs_k[None, :]
    acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    for _ in range(0, K, BLOCK_K):      # K is a multiple of BLOCK_K for every Qwen2.5-3B layer
        x = tl.load(x_ptrs, mask=mask_m[:, None], other=0.0)
        w = tl.load(w_ptrs, mask=mask_n[:, None], other=0.0)
        acc = tl.dot(x, w.T, acc)
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K
    tl.store(acc_ptr + offs_m[:, None] * N + offs_n[None, :], acc,
             mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _dequantize(acc_ptr, sx_ptr, sw_ptr, bias_ptr, y_ptr, N,
                HAS_BIAS: tl.constexpr, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    y = tl.load(acc_ptr + row * N + offs, mask=mask, other=0.0)
    y = y * tl.load(sx_ptr + row) * tl.load(sw_ptr + offs, mask=mask, other=0.0)
    if HAS_BIAS:
        y += tl.load(bias_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(y_ptr + row * N + offs, y.to(tl.bfloat16), mask=mask)


def linear_fp8_unfused(x, lin):
    M, K = x.shape
    N = lin.w8.shape[0]
    bk, bn = next_pow2(K), next_pow2(N)
    sx = torch.empty(M, device=x.device, dtype=torch.float32)
    x8 = torch.empty(M, K, device=x.device, dtype=FP8)
    acc = torch.empty(M, N, device=x.device, dtype=torch.float32)
    y = torch.empty(M, N, device=x.device, dtype=torch.bfloat16)
    _absmax_scale[(M,)](x, sx, K, BLOCK_K=bk, num_warps=8)
    _quantize[(M,)](x, sx, x8, K, BLOCK_K=bk, num_warps=8)
    BM, BN, BK, nw = gemm_config(M)
    _gemm_raw[(triton.cdiv(M, BM), triton.cdiv(N, BN))](
        x8, lin.w8, acc, M, N, K, BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK, num_warps=nw)
    _dequantize[(M,)](acc, sx, lin.sw, lin.bias, y, N,
                      HAS_BIAS=lin.bias is not None, BLOCK_N=bn, num_warps=8)
    return y


# --------------------------------------------------------------------------- #
# FUSED
# --------------------------------------------------------------------------- #
@triton.jit
def _norm_quant(x_ptr, g_ptr, x8_ptr, s_ptr, K, eps,
                HAS_NORM: tl.constexpr, BLOCK_K: tl.constexpr):
    """[RMSNorm] + absmax + quantize. x is read once; the normalised row never touches memory."""
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_K)
    mask = offs < K
    x = tl.load(x_ptr + row * K + offs, mask=mask, other=0.0).to(tl.float32)
    if HAS_NORM:
        g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        x = x * tl.rsqrt(tl.sum(x * x, axis=0) / K + eps) * g
    s = tl.maximum(tl.max(tl.abs(x), axis=0), 1e-8) / 448.0
    tl.store(x8_ptr + row * K + offs, (x / s).to(tl.float8e4nv), mask=mask)
    tl.store(s_ptr + row, s)


@triton.jit
def _gemm_fused(x8_ptr, sx_ptr, w8_ptr, sw_ptr, bias_ptr, res_ptr, y_ptr, M, N, K,
                HAS_BIAS: tl.constexpr, HAS_RES: tl.constexpr,
                BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    """FP8 GEMM + dequantize + bias + residual add. The FP32 accumulator stays in registers."""
    offs_m = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    mask_m, mask_n = offs_m < M, offs_n < N
    x_ptrs = x8_ptr + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = w8_ptr + offs_n[:, None] * K + offs_k[None, :]
    acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    for _ in range(0, K, BLOCK_K):
        x = tl.load(x_ptrs, mask=mask_m[:, None], other=0.0)
        w = tl.load(w_ptrs, mask=mask_n[:, None], other=0.0)
        acc = tl.dot(x, w.T, acc)
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K
    acc *= tl.load(sx_ptr + offs_m, mask=mask_m, other=0.0)[:, None]
    acc *= tl.load(sw_ptr + offs_n, mask=mask_n, other=0.0)[None, :]
    if HAS_BIAS:
        acc += tl.load(bias_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)[None, :]
    mask = mask_m[:, None] & mask_n[None, :]
    offs = offs_m[:, None] * N + offs_n[None, :]
    if HAS_RES:
        acc += tl.load(res_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(y_ptr + offs, acc.to(tl.bfloat16), mask=mask)


@triton.jit
def _swiglu_fused(x8_ptr, sx_ptr, wg_ptr, sg_ptr, wu_ptr, su_ptr, y_ptr, M, N, K,
                  BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    """silu(gate_proj(x)) * up_proj(x): two GEMMs sharing one load of x, plus the activation."""
    offs_m = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    mask_m, mask_n = offs_m < M, offs_n < N
    x_ptrs = x8_ptr + offs_m[:, None] * K + offs_k[None, :]
    w_offs = offs_n[:, None] * K + offs_k[None, :]
    g_ptrs, u_ptrs = wg_ptr + w_offs, wu_ptr + w_offs
    gate = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    up = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    for _ in range(0, K, BLOCK_K):
        x = tl.load(x_ptrs, mask=mask_m[:, None], other=0.0)
        g = tl.load(g_ptrs, mask=mask_n[:, None], other=0.0)
        u = tl.load(u_ptrs, mask=mask_n[:, None], other=0.0)
        gate = tl.dot(x, g.T, gate)
        up = tl.dot(x, u.T, up)
        x_ptrs += BLOCK_K
        g_ptrs += BLOCK_K
        u_ptrs += BLOCK_K
    sx = tl.load(sx_ptr + offs_m, mask=mask_m, other=0.0)[:, None]
    gate *= sx * tl.load(sg_ptr + offs_n, mask=mask_n, other=0.0)[None, :]
    up *= sx * tl.load(su_ptr + offs_n, mask=mask_n, other=0.0)[None, :]
    y = gate * tl.sigmoid(gate) * up
    tl.store(y_ptr + offs_m[:, None] * N + offs_n[None, :], y.to(tl.bfloat16),
             mask=mask_m[:, None] & mask_n[None, :])


def gemm_config(M):
    """(BLOCK_M, BLOCK_N, BLOCK_K, num_warps); chosen with benchmarks/tune_in_model.py."""
    if M <= 16:
        return GEMM_CONFIGS["decode"]
    return GEMM_CONFIGS["prefill"]


GEMM_CONFIGS = {"decode": (16, 32, 256, 4), "prefill": (128, 64, 64, 4)}


def norm_quant(x, gamma=None, eps=1e-6):
    M, K = x.shape
    x8 = torch.empty(M, K, device=x.device, dtype=FP8)
    sx = torch.empty(M, device=x.device, dtype=torch.float32)
    _norm_quant[(M,)](x, gamma, x8, sx, K, eps, HAS_NORM=gamma is not None,
                      BLOCK_K=next_pow2(K), num_warps=8)
    return x8, sx


def linear_fp8_fused(x8, sx, lin, residual=None):
    M, K = x8.shape
    N = lin.w8.shape[0]
    BM, BN, BK, nw = gemm_config(M)
    y = torch.empty(M, N, device=x8.device, dtype=torch.bfloat16)
    _gemm_fused[(triton.cdiv(M, BM), triton.cdiv(N, BN))](
        x8, sx, lin.w8, lin.sw, lin.bias, residual, y, M, N, K,
        HAS_BIAS=lin.bias is not None, HAS_RES=residual is not None,
        BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK, num_warps=nw)
    return y


def swiglu_fp8_fused(x8, sx, gate, up):
    M, K = x8.shape
    N = gate.w8.shape[0]
    BM, BN, BK, nw = gemm_config(M)
    y = torch.empty(M, N, device=x8.device, dtype=torch.bfloat16)
    _swiglu_fused[(triton.cdiv(M, BM), triton.cdiv(N, BN))](
        x8, sx, gate.w8, gate.sw, up.w8, up.sw, y, M, N, K,
        BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK, num_warps=nw)
    return y


# --------------------------------------------------------------------------- #
# RoPE + KV-cache write, and FlashAttention
# --------------------------------------------------------------------------- #
@triton.jit
def _rope_cache(qkv_ptr, cos_ptr, sin_ptr, pos_ptr, q_ptr, k_ptr, v_ptr, T, S,
                H: tl.constexpr, HK: tl.constexpr, D: tl.constexpr):
    """Split the fused QKV projection, rotate Q and K, write K and V straight into the cache."""
    b, t = tl.program_id(0), tl.program_id(1)
    HALF: tl.constexpr = D // 2
    p = tl.load(pos_ptr) + t                      # from GPU memory, so a CUDA graph can replay it
    ih = tl.arange(0, HALF)
    cos = tl.load(cos_ptr + p * HALF + ih)[None, :]
    sin = tl.load(sin_ptr + p * HALF + ih)[None, :]
    src = qkv_ptr + (b * T + t) * (H + 2 * HK) * D

    oq = tl.arange(0, H)[:, None] * D + ih[None, :]
    a, c = tl.load(src + oq).to(tl.float32), tl.load(src + oq + HALF).to(tl.float32)
    dst = q_ptr + (b * T + t) * H * D
    tl.store(dst + oq, (a * cos - c * sin).to(tl.bfloat16))
    tl.store(dst + oq + HALF, (c * cos + a * sin).to(tl.bfloat16))

    ok = tl.arange(0, HK)[:, None] * D + ih[None, :]
    oc = (b * HK + tl.arange(0, HK)[:, None]) * S * D + p * D + ih[None, :]
    src += H * D
    a, c = tl.load(src + ok).to(tl.float32), tl.load(src + ok + HALF).to(tl.float32)
    tl.store(k_ptr + oc, (a * cos - c * sin).to(tl.bfloat16))
    tl.store(k_ptr + oc + HALF, (c * cos + a * sin).to(tl.bfloat16))
    src += HK * D
    tl.store(v_ptr + oc, tl.load(src + ok))
    tl.store(v_ptr + oc + HALF, tl.load(src + ok + HALF))


@triton.jit
def _flash_attention(q_ptr, k_ptr, v_ptr, pos_ptr, o_ptr, T, S, sm_scale,
                     H: tl.constexpr, HK: tl.constexpr, D: tl.constexpr, DECODE: tl.constexpr,
                     BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    """Online-softmax attention over a static KV cache, grouped-query aware.

    The (T x S) score matrix is never materialised: each program walks the KV cache in BLOCK_N
    tiles and keeps a running max `m`, running denominator `l` and running output `acc`.

    Prefill: one program = one query head and BLOCK_M consecutive tokens, causal mask.
    Decode:  one program = one KV head, and the BLOCK_M rows are the H/HK query heads that
             share it, so each K/V tile is read once instead of H/HK (= 8) times.
    """
    G: tl.constexpr = H // HK
    b = tl.program_id(0)
    h = tl.program_id(1)
    pos = tl.load(pos_ptr)
    rows = tl.program_id(2) * BLOCK_M + tl.arange(0, BLOCK_M)
    if DECODE:
        hk = h
        row_mask = rows < G
        q_offs = (b * H + h * G + rows) * D
        end = pos + 1
    else:
        hk = h // G
        row_mask = rows < T
        q_offs = ((b * T + rows) * H + h) * D
        end = pos + tl.minimum((tl.program_id(2) + 1) * BLOCK_M, T)
    offs_d = tl.arange(0, D)
    offs_n = tl.arange(0, BLOCK_N)
    q = tl.load(q_ptr + q_offs[:, None] + offs_d[None, :], mask=row_mask[:, None], other=0.0)
    q = (q.to(tl.float32) * sm_scale).to(tl.bfloat16)
    base = (b * HK + hk) * S * D

    m = tl.full((BLOCK_M,), -float("inf"), tl.float32)
    l = tl.zeros((BLOCK_M,), tl.float32)
    acc = tl.zeros((BLOCK_M, D), tl.float32)
    for start in range(0, end, BLOCK_N):
        n = start + offs_n
        offs = base + n[:, None] * D + offs_d[None, :]
        valid = n < end
        k = tl.load(k_ptr + offs, mask=valid[:, None], other=0.0)
        s = tl.dot(q, k.T)
        if DECODE:
            s = tl.where(valid[None, :], s, -float("inf"))
        else:
            s = tl.where(n[None, :] <= pos + rows[:, None], s, -float("inf"))
        m_new = tl.maximum(m, tl.max(s, axis=1))
        p = tl.exp(s - m_new[:, None])
        alpha = tl.exp(m - m_new)                   # rescales what earlier tiles contributed
        v = tl.load(v_ptr + offs, mask=valid[:, None], other=0.0)
        acc = tl.dot(p.to(tl.bfloat16), v, acc * alpha[:, None])
        l = l * alpha + tl.sum(p, axis=1)
        m = m_new
    tl.store(o_ptr + q_offs[:, None] + offs_d[None, :], (acc / l[:, None]).to(tl.bfloat16),
             mask=row_mask[:, None])


def rope_cache(qkv, cos, sin, pos, kc, vc, B, T, H, HK, D):
    q = torch.empty(B * T, H * D, device=qkv.device, dtype=torch.bfloat16)
    _rope_cache[(B, T)](qkv, cos, sin, pos, q, kc, vc, T, kc.shape[2], H=H, HK=HK, D=D, num_warps=4)
    return q


ATTN_CONFIGS = {"decode": (16, 64, 4), "prefill": (128, 32, 4)}


def flash_attention(q, kc, vc, pos, B, T, H, HK, D):
    """q: (B*T, H*D); kc/vc: (B, HK, S, D); pos: 1-element int32 GPU tensor (tokens already cached)."""
    o = torch.empty_like(q)
    decode = T == 1
    BM, BN, nw = ATTN_CONFIGS["decode" if decode else "prefill"]
    grid = (B, HK, 1) if decode else (B, H, triton.cdiv(T, BM))
    _flash_attention[grid](q, kc, vc, pos, o, T, kc.shape[2], D ** -0.5,
                           H=H, HK=HK, D=D, DECODE=decode, BLOCK_M=BM, BLOCK_N=BN, num_warps=nw)
    return o
