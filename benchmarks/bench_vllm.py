"""python benchmarks/bench_vllm.py {bf16|fp8} {O0|graph|O2} [batches]

O0     no compile, no fusion, no CUDA graphs (= --enforce-eager)
graph  O0 + CUDA graphs for decode: isolates "stop paying CPU launch cost"
O2     vLLM default: torch.compile + fusion passes (norm+quant, act+quant) + CUDA graphs
"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import *

def main():
    from vllm import LLM, SamplingParams
    from tkb.model import MODELS, model_path
    w, opt = sys.argv[1], sys.argv[2]
    batches = [int(b) for b in (sys.argv[3] if len(sys.argv) > 3 else "1,4,16,32").split(",")]
    kw = {"O0": dict(enforce_eager=True, optimization_level=0),
          "graph": dict(optimization_level=0, compilation_config={"cudagraph_mode": "FULL_DECODE_ONLY"}),
          "O2": dict(optimization_level=2)}[opt]
    llm = LLM(model_path(MODELS[w]), max_model_len=2304, max_num_seqs=32, max_num_batched_tokens=32 * 1024 + 64,
              enable_prefix_caching=False, gpu_memory_utilization=0.85, seed=0, **kw)
    eng, name, uid = llm.llm_engine, f"vllm-{w}-{opt}", [0]

    def run(p, n_out):
        sp = SamplingParams(temperature=0, max_tokens=n_out, ignore_eos=True, detokenize=False)
        p = [{"prompt_token_ids": x} for x in p.tolist()]
        seen, ts = {}, [time.perf_counter()]
        for x in p:
            eng.add_request(str(uid[0]), x, sp); uid[0] += 1
        while eng.has_unfinished_requests():
            for o in eng.step(): seen[o.request_id] = len(o.outputs[0].token_ids)
            now = time.perf_counter()
            # i-th timestamp = moment the slowest request in the batch has its i-th token
            while len(seen) == len(p) and len(ts) - 1 < min(seen.values()): ts.append(now)
        assert len(ts) == n_out + 1
        return ts

    for B in batches:
        for L in (LENS if B == 1 else (1024,)):
            run(prompts(B, L), 8); run(prompts(B, L), 8)
            summarise(name, B, L, [run(prompts(B, L, s), N_OUT) for s in range(REPS)])

if __name__ == "__main__":
    main()
