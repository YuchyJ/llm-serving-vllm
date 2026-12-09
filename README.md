# LLM Serving with vLLM — Distributed Inference on 8×H200

Notes and tooling from running production LLM inference with [vLLM](https://github.com/vllm-project/vllm) on an 8×H200 GPU cluster: how the serving stack is laid out, what actually moved the latency numbers, and how cold start was cut from **60 minutes to 10**.

> This repository documents a production system I operate at work. It contains my own notes and generic benchmarking tooling — no employer code, configs, or model weights.

## The problem

Internal agent workloads need low-latency LLM responses at high concurrency, on models too large for a single GPU. The serving layer has to handle tensor-parallel inference across 8 H200s, continuous batching for mixed-length requests, and fast recovery when a node restarts — a one-hour cold start meant an hour of degraded service after every deploy or failure.

## Serving layout

```mermaid
flowchart LR
    A[Agent applications] --> B[LiteLLM gateway]
    B --> C[vLLM engine<br/>tensor parallel ×8]
    C --> D[(H200 ×8)]
    B --> E[Langfuse tracing]
    C --> F[Metrics: TTFT, TPOT,<br/>queue depth, KV cache]
```

- **vLLM** with tensor parallelism across 8×H200, PagedAttention for KV-cache efficiency, continuous batching.
- **LiteLLM gateway** in front: one OpenAI-compatible endpoint for all internal callers, with routing, rate limits, and fallbacks.
- **Langfuse** tracing on every request so latency regressions are attributable to a prompt, a model, or the engine.

## Cold start: 60 → 10 minutes

The hour-long startup was dominated by weight loading and CUDA graph capture on every restart. What fixed it:

1. **Pre-staged weights** on local NVMe per node, so startup never waits on network fetches.
2. **Warmup overlap**: engine initialization, tokenizer loading, and health-check registration run concurrently instead of serially.
3. **CUDA graph tuning**: capture only the batch sizes the workload actually hits, instead of the full default set.
4. **Readiness gating**: the gateway only routes traffic once a real warmup request completes, so "up" means actually serving.

## Benchmarking

`scripts/bench_throughput.py` is a small load generator for an OpenAI-compatible endpoint. It reports time-to-first-token (TTFT), time-per-output-token (TPOT), and end-to-end latency percentiles under configurable concurrency — the three numbers that decide whether a serving change helped.

```bash
python scripts/bench_throughput.py --base-url http://localhost:8000/v1 \
    --model your-model --concurrency 32 --requests 200
```

## Lessons worth writing down

- **Queue depth is the metric that lies least.** GPU utilization looks fine right up until requests start timing out; watch queueing delay and KV-cache pressure instead.
- **Batch-size distribution beats peak throughput.** Tuning for the batch sizes your traffic actually produces matters more than headline tokens/second.
- **Cold start is an availability feature.** Every minute of startup is a minute of reduced capacity during deploys and failures; budget engineering time for it.

## Tech stack

vLLM · PyTorch · Kubernetes · LiteLLM · Langfuse · Python

## About

Built by [Yuchy Jiang](https://github.com/YuchyJ), AI Engineer / Data Scientist. Rice MSDS '25 · Fudan Applied Math '24.
