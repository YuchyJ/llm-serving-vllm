"""Latency/throughput benchmark for an OpenAI-compatible LLM endpoint.

Measures time-to-first-token (TTFT), time-per-output-token (TPOT), and
end-to-end latency percentiles under concurrent streaming requests.

Usage:
    python bench_throughput.py --base-url http://localhost:8000/v1 \
        --model your-model --concurrency 32 --requests 200
"""

import argparse
import asyncio
import json
import statistics
import time

import aiohttp

PROMPTS = [
    "Explain how paged attention manages the KV cache.",
    "Write a haiku about distributed systems.",
    "Summarize the trade-offs between tensor and pipeline parallelism.",
    "List three ways to reduce LLM inference latency.",
]


async def one_request(session, url, model, prompt, max_tokens):
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "stream": True,
    }
    start = time.perf_counter()
    first_token_at = None
    n_tokens = 0
    async with session.post(url, json=payload) as resp:
        resp.raise_for_status()
        async for raw in resp.content:
            line = raw.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            chunk = json.loads(data)
            delta = chunk["choices"][0].get("delta", {})
            if delta.get("content"):
                if first_token_at is None:
                    first_token_at = time.perf_counter()
                n_tokens += 1
    end = time.perf_counter()
    ttft = (first_token_at - start) if first_token_at else float("nan")
    tpot = ((end - first_token_at) / max(n_tokens - 1, 1)) if first_token_at else float("nan")
    return {"ttft_s": ttft, "tpot_s": tpot, "latency_s": end - start, "tokens": n_tokens}


def pct(values, q):
    values = sorted(values)
    idx = min(len(values) - 1, int(q * len(values)))
    return values[idx]


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", required=True, help="e.g. http://localhost:8000/v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--requests", type=int, default=100)
    parser.add_argument("--max-tokens", type=int, default=128)
    args = parser.parse_args()

    url = args.base_url.rstrip("/") + "/chat/completions"
    semaphore = asyncio.Semaphore(args.concurrency)

    async with aiohttp.ClientSession() as session:
        async def guarded(i):
            async with semaphore:
                return await one_request(session, url, args.model,
                                         PROMPTS[i % len(PROMPTS)], args.max_tokens)

        wall_start = time.perf_counter()
        results = await asyncio.gather(*(guarded(i) for i in range(args.requests)))
        wall = time.perf_counter() - wall_start

    total_tokens = sum(r["tokens"] for r in results)
    print(f"requests: {len(results)}  concurrency: {args.concurrency}")
    print(f"throughput: {total_tokens / wall:.1f} tokens/s")
    for key in ("ttft_s", "tpot_s", "latency_s"):
        vals = [r[key] for r in results]
        print(f"{key}: p50={pct(vals, 0.5):.3f}s  p95={pct(vals, 0.95):.3f}s  "
              f"mean={statistics.mean(vals):.3f}s")


if __name__ == "__main__":
    asyncio.run(main())
