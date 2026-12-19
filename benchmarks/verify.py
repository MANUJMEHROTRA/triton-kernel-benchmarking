"""Correctness gate: every variant must match a reference before it is worth timing.

1. perplexity on WikiText-2 vs the HF transformers BF16 model
2. greedy decode must agree with re-running prefill on the full sequence (tests cache/RoPE/graph)
"""
import gc, json, sys, urllib.request, os
import torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tkb.model import Qwen2, VARIANTS, MODELS, model_path
from transformers import AutoTokenizer, AutoModelForCausalLM

URL = "https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/test.txt"
N_CHUNKS, L = 16, 1024
tok = AutoTokenizer.from_pretrained(model_path(MODELS["bf16"]))
text = urllib.request.urlopen(URL).read().decode()
ids = tok(text, return_tensors="pt").input_ids[0][: N_CHUNKS * L].view(N_CHUNKS, L).cuda()

def nll(logits, x):
    return F.cross_entropy(logits[:-1].float(), x[1:]).item()

res = {}
with torch.inference_mode():
    hf = AutoModelForCausalLM.from_pretrained(model_path(MODELS["bf16"]), dtype=torch.bfloat16).cuda()
    ref = [hf(x[None]).logits[0] for x in ids]
    res["hf-bf16"] = {"ppl": float(torch.tensor([nll(r, x) for r, x in zip(ref, ids)]).mean().exp())}
    ref_top = [r.argmax(-1) for r in ref]
    del hf, ref; gc.collect(); torch.cuda.empty_cache()
    print("hf-bf16", res["hf-bf16"], flush=True)
    for name in sys.argv[1:] or VARIANTS:
        m = Qwen2(name, 1)
        ls, agree = [], []
        for x, t in zip(ids, ref_top):
            g = m.prefill(x[None], all_logits=True).view(L, -1)
            ls.append(nll(g, x)); agree.append((g.argmax(-1) == t).float().mean().item())
        # decode consistency: 48 greedy steps, then recompute all of them in one prefill
        p = ids[0][:300][None]
        t = m.prefill(p).argmax(-1, keepdim=True); seq = [t.clone()]
        for _ in range(48):
            t = m.decode(t); seq.append(t.clone())
        s = torch.cat(seq, 1)
        full = m.prefill(torch.cat([p, s[:, :-1]], 1), all_logits=True).view(-1, m.embed.shape[0])[299:]
        # batching: 4 different prompts together must produce the same 32 tokens as one at a time
        def gen(p):
            m.alloc_cache(p.shape[0]); t = m.prefill(p).argmax(-1, keepdim=True); o = [t.clone()]
            for _ in range(31): t = m.decode(t); o.append(t.clone())
            return torch.cat(o, 1)
        bp = ids[4:8, :200]
        same = 1.0 if m.v.compile else (gen(bp) == torch.cat([gen(q[None]) for q in bp])).float().mean().item()
        res[name] = {"batch_eq_single": None if m.v.compile else same, "ppl": float(torch.tensor(ls).mean().exp()),
                     "top1_agree_hf_bf16": sum(agree) / len(agree),
                     "decode_eq_prefill": (full.argmax(-1) == s[0]).float().mean().item()}
        print(name, res[name], flush=True)
        del m; gc.collect(); torch.cuda.empty_cache()
json.dump(res, open("results/verify.json", "w"), indent=1)
