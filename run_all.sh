#!/usr/bin/env bash
# Reproduce everything: ./run_all.sh [verify|engine|vllm|all]
set -u; cd "$(dirname "$0")"; export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface} PY=.venv/bin/python
what=${1:-all}; mkdir -p results/logs
V="bf16-eager bf16-compile fp8-unfused fp8-unfused+flash fp8-unfused+flash+graph fp8-fused fp8-fused+flash fp8-fused+flash+graph"
[[ $what =~ verify|all ]] && $PY benchmarks/verify.py 2>&1 | tee results/logs/verify.log
[[ $what =~ engine|all ]] && for v in $V; do for b in ${BATCHES:-1 4 16 32}; do
  $PY benchmarks/bench_engine.py $v $b 2>&1 | tee results/logs/$v-b$b.log | grep -E "TTFT|prefill|Error|skipping"; done; done
[[ $what =~ vllm|all ]] && for c in "bf16 O2" "fp8 O0" "fp8 graph" "fp8 O2"; do
  $PY benchmarks/bench_vllm.py $c 2>&1 | tee "results/logs/vllm-${c// /-}.log" | grep -E "TTFT|Error"; done
true
