"""A minimal Qwen2.5 inference engine in which every optimisation is an independent switch."""
import glob
import json
import os
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from safetensors import safe_open

from . import kernels as K

MODELS = {"bf16": "Qwen/Qwen2.5-3B-Instruct", "fp8": "RedHatAI/Qwen2.5-3B-Instruct-FP8-dynamic"}


@dataclass(frozen=True)
class Variant:
    name: str
    weights: str            # "bf16" | "fp8"
    fused: bool = False     # fused Triton kernels instead of one kernel per op
    flash: bool = False     # Triton FlashAttention instead of materialised softmax(QK^T)V
    graph: bool = False     # replay decode as a CUDA graph
    compile: bool = False   # torch.compile the layer stack


VARIANTS = {v.name: v for v in [
    Variant("bf16-eager", "bf16"),
    Variant("bf16-compile", "bf16", compile=True),
    Variant("fp8-unfused", "fp8"),
    Variant("fp8-unfused+flash", "fp8", flash=True),
    Variant("fp8-unfused+flash+graph", "fp8", flash=True, graph=True),
    Variant("fp8-fused", "fp8", fused=True),
    Variant("fp8-fused+flash", "fp8", fused=True, flash=True),
    Variant("fp8-fused+flash+graph", "fp8", fused=True, flash=True, graph=True),
]}


class Linear:
    """Holds either w (bf16) or w8 + per-output-channel scale sw."""
    def __init__(self, get, name):
        w = get(name + ".weight")
        self.bias = get(name + ".bias")
        self.w = self.w8 = self.sw = None
        if w.dtype == K.FP8:
            self.w8, self.sw = w, get(name + ".weight_scale").float().flatten()
        else:
            self.w = w.to(torch.bfloat16)

    @staticmethod
    def concat(lins):
        """Stack projections that share an input. Lossless: weight scales are per output channel."""
        out = object.__new__(Linear)
        out.w = None
        out.w8 = torch.cat([l.w8 for l in lins])
        out.sw = torch.cat([l.sw for l in lins])
        out.bias = torch.cat([l.bias for l in lins])
        return out


class Layer:
    pass


def rotate(x, cos, sin):
    a, b = x.chunk(2, dim=-1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1)


class Qwen2:
    def __init__(self, variant, max_batch=1, max_len=2304, device="cuda"):
        self.v = VARIANTS[variant] if isinstance(variant, str) else variant
        self.device = device
        path = model_path(MODELS[self.v.weights])
        self.cfg = c = json.load(open(os.path.join(path, "config.json")))
        self.H, self.HK = c["num_attention_heads"], c["num_key_value_heads"]
        self.D = c["hidden_size"] // self.H
        self.eps = c["rms_norm_eps"]
        self._load(path)
        self.max_len = max_len
        self.alloc_cache(max_batch)
        inv = 1.0 / c["rope_theta"] ** (torch.arange(0, self.D, 2, device=device).float() / self.D)
        ang = torch.arange(max_len, device=device).float()[:, None] * inv[None]
        self.cos, self.sin = ang.cos(), ang.sin()
        self.graphs = {}
        self._decode_layers = self._layers
        if self.v.compile:
            self._mark_static()
            self._decode_layers = torch.compile(self._layers, mode="reduce-overhead")
            self._prefill_layers = torch.compile(self._layers)
        else:
            self._prefill_layers = self._layers

    def _load(self, path):
        T = {}
        for f in sorted(glob.glob(os.path.join(path, "*.safetensors"))):
            with safe_open(f, "pt", device=self.device) as s:
                for k in s.keys():
                    if k != "lm_head.weight":       # tied to the embedding
                        T[k] = s.get_tensor(k)
        get = T.get
        self.embed = get("model.embed_tokens.weight").to(torch.bfloat16)
        self.norm = get("model.norm.weight").to(torch.bfloat16)
        self.layers = []
        for i in range(self.cfg["num_hidden_layers"]):
            p, l = f"model.layers.{i}.", Layer()
            l.n1 = get(p + "input_layernorm.weight").to(torch.bfloat16)
            l.n2 = get(p + "post_attention_layernorm.weight").to(torch.bfloat16)
            q, k, v = (Linear(get, p + f"self_attn.{n}_proj") for n in "qkv")
            if self.v.fused:
                l.qkv = Linear.concat([q, k, v])
            else:
                l.q, l.k, l.v = q, k, v
            l.o = Linear(get, p + "self_attn.o_proj")
            l.gate, l.up, l.down = (Linear(get, p + f"mlp.{n}_proj") for n in ("gate", "up", "down"))
            self.layers.append(l)

    def alloc_cache(self, B):
        self.graphs = {}
        self.kc = self.vc = None
        shape = (len(self.layers), B, self.HK, self.max_len, self.D)
        self.kc = torch.zeros(shape, device=self.device, dtype=torch.bfloat16)
        self.vc = torch.zeros(shape, device=self.device, dtype=torch.bfloat16)
        self.pos = torch.zeros(1, device=self.device, dtype=torch.int32)   # read by the kernels
        self.B = B

    def _mark_static(self):
        """Tell torch.compile that weights and cache never move. Without this it silently skips
        CUDA graphs ("mutated inputs") and would otherwise re-copy every weight on each step."""
        ts = [self.kc, self.vc, self.pos, self.embed, self.norm, self.cos, self.sin]
        for l in self.layers:
            for a in vars(l).values():
                ts += [a] if torch.is_tensor(a) else [t for t in vars(a).values() if t is not None]
        for t in ts:
            torch._dynamo.mark_static_address(t)

    # ---- reference building blocks: one op at a time ---- #
    def _linear(self, x, lin):
        return F.linear(x, lin.w, lin.bias) if lin.w is not None else K.linear_fp8_unfused(x, lin)

    def _rmsnorm(self, x, g):
        h = x.float()
        return (g * h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + self.eps)).to(torch.bfloat16)

    def _attention(self, q, kc, vc, B, T, end, mask):
        """softmax(QK^T)V with the whole T x S score matrix in memory."""
        G = self.H // self.HK
        k = kc[:, :, :end].repeat_interleave(G, 1)
        v = vc[:, :, :end].repeat_interleave(G, 1)
        s = q @ k.transpose(-1, -2) * self.D ** -0.5
        if mask is not None:
            s = s + mask
        p = s.float().softmax(-1).to(torch.bfloat16)
        return (p @ v).transpose(1, 2).reshape(B * T, -1)

    # ---- the two layer implementations ---- #
    def _layer_unfused(self, l, i, x, B, T, start, end, cos, sin, mask):
        H, HK, D = self.H, self.HK, self.D
        h = self._rmsnorm(x, l.n1)
        q = self._linear(h, l.q).view(B, T, H, D).transpose(1, 2)
        k = self._linear(h, l.k).view(B, T, HK, D).transpose(1, 2)
        v = self._linear(h, l.v).view(B, T, HK, D).transpose(1, 2)
        q, k = rotate(q, cos, sin).to(torch.bfloat16), rotate(k, cos, sin).to(torch.bfloat16)
        kc, vc = self.kc[i], self.vc[i]
        if start is None:            # torch.compile path: position is a tensor, shapes are static
            kc.index_copy_(2, self.pos.long(), k)
            vc.index_copy_(2, self.pos.long(), v)
        else:
            kc[:, :, start:end] = k
            vc[:, :, start:end] = v
        if self.v.flash:
            q = q.transpose(1, 2).reshape(B * T, H * D)
            o = K.flash_attention(q, kc, vc, self.pos, B, T, H, HK, D)
        else:
            o = self._attention(q, kc, vc, B, T, end, mask)
        x = x + self._linear(o, l.o)
        h = self._rmsnorm(x, l.n2)
        h = F.silu(self._linear(h, l.gate)) * self._linear(h, l.up)
        return x + self._linear(h, l.down)

    def _layer_fused(self, l, i, x, B, T, start, end, cos, sin, mask):
        H, HK, D = self.H, self.HK, self.D
        x8, sx = K.norm_quant(x, l.n1, self.eps)
        qkv = K.linear_fp8_fused(x8, sx, l.qkv)
        q = K.rope_cache(qkv, self.cos, self.sin, self.pos, self.kc[i], self.vc[i], B, T, H, HK, D)
        if self.v.flash:
            o = K.flash_attention(q, self.kc[i], self.vc[i], self.pos, B, T, H, HK, D)
        else:
            q = q.view(B, T, H, D).transpose(1, 2)
            o = self._attention(q, self.kc[i], self.vc[i], B, T, end, mask)
        x8, sx = K.norm_quant(o)
        x = K.linear_fp8_fused(x8, sx, l.o, residual=x)
        x8, sx = K.norm_quant(x, l.n2, self.eps)
        h = K.swiglu_fp8_fused(x8, sx, l.gate, l.up)
        x8, sx = K.norm_quant(h)      # needs the max over the full row, so it cannot join the GEMM
        return K.linear_fp8_fused(x8, sx, l.down, residual=x)

    def _layers(self, ids, start, end, mask, all_logits=False):
        B, T = ids.shape
        x = F.embedding(ids, self.embed).view(B * T, -1)
        cos = sin = None
        if not self.v.fused:
            idx = self.pos + torch.arange(T, device=self.device)
            cos, sin = self.cos[idx], self.sin[idx]
        layer = self._layer_fused if self.v.fused else self._layer_unfused
        for i, l in enumerate(self.layers):
            x = layer(l, i, x, B, T, start, end, cos, sin, mask)
        if not all_logits:
            x = x.view(B, T, -1)[:, -1]
        return F.linear(self._rmsnorm(x, self.norm), self.embed)

    # ---- public API ---- #
    def _causal_mask(self, T):
        if self.v.flash:
            return None
        return torch.full((T, T), float("-inf"), device=self.device, dtype=torch.bfloat16).triu(1)

    @torch.inference_mode()
    def prefill(self, ids, all_logits=False):
        """ids: (B, T). Fills the cache from position 0. Returns logits."""
        B, T = ids.shape
        assert B == self.B and T < self.max_len
        self.pos.zero_()
        f = self._layers if all_logits else self._prefill_layers
        logits = f(ids, 0, T, self._causal_mask(T), all_logits)
        self.pos.fill_(T)
        self.n = T
        return logits

    @torch.inference_mode()
    def decode(self, tok):
        """tok: (B, 1). Returns the next greedy token, (B, 1)."""
        if self.v.graph:
            g = self.graphs.get("decode") or self._capture()
            g["tok"].copy_(tok)
            g["graph"].replay()
            self.n += 1
            return g["out"]
        if self.v.compile:
            torch.compiler.cudagraph_mark_step_begin()
            valid = torch.arange(self.max_len, device=self.device) <= self.pos
            mask = torch.where(valid, 0.0, float("-inf")).to(torch.bfloat16)
            logits = self._decode_layers(tok, None, self.max_len, mask)
        else:
            logits = self._layers(tok, self.n, self.n + 1, None)
        out = logits.argmax(-1, keepdim=True)
        self.pos += 1
        self.n += 1
        return out

    def _capture(self):
        """Record one decode step. Every pointer is frozen; only `tok` and `pos` contents change."""
        tok = torch.zeros(self.B, 1, dtype=torch.long, device=self.device)
        saved = self.pos.clone()

        def step():
            out = self._layers(tok, None, None, None).argmax(-1, keepdim=True)
            self.pos.add_(1)
            return out
        step()                       # JIT-compile every kernel before capturing
        self.pos.copy_(saved)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out = step()
        self.pos.copy_(saved)
        self.graphs["decode"] = {"graph": g, "tok": tok, "out": out}
        return self.graphs["decode"]


def model_path(repo):
    from huggingface_hub import snapshot_download
    return snapshot_download(repo, local_files_only=True,
                             allow_patterns=["*.json", "*.safetensors", "*.txt"])
