import argparse
import asyncio
import json
import os
import re
import time
import uuid
import httpx
import numpy as np
import pandas as pd

API_URL = "http://127.0.0.1:8000/v1/chat/completions"
METRICS_URL = "http://127.0.0.1:8000/metrics"
MODEL_NAME = "eval-model"
REPORT_FILE = "/mnt/workspace/vllm-agent-serving/reports/phase3_engines.json"


def build_agent_system_prompt() -> str:
    """构造约 2,200 tokens 的企业级 Agent System Prompt 与工具定义。"""
    header = (
        "You are an Enterprise AI Operations & Incident Response Agent. "
        "Follow every compliance policy strictly before invoking any tool. "
        "All actions must be auditable, deterministic, and backed by telemetry evidence.\n\n"
        "=== REGISTERED TOOL DEFINITIONS ===\n"
    )
    tools = []
    for i in range(1, 19):
        tools.append(
            f"Tool_{i:02d}: service_ops_handler_{i:02d}\n"
            f"  Description: Execute diagnostic query, latency profiling, KV-cache inspection, "
            f"circuit-breaker verification, or auto-scaling audit for cluster tier {i}.\n"
            f"  Parameters: cluster_id (str, required), namespace (str, required), "
            f"window_minutes (int, 1-1440), include_p99_trace (bool), dry_run (bool).\n"
            f"  SLA Policy: Reject requests exceeding 500ms P99 TTFT or 5% preemption rate; "
            f"escalate severity-1 anomalies immediately to the SRE on-call queue.\n"
        )
    return header + "\n".join(tools)


def build_rag_branches() -> list[str]:
    """构造 4 条各约 600 tokens 的差异化业务上下文分支（形成树状前缀结构）。"""
    domains = [
        ("FinTech-Payment-Gateway", "payment-core", "high-throughput settlement and fraud detection"),
        ("Cloud-Inference-Cluster", "gpu-serving", "multi-tenant LLM serving with prefix-aware routing"),
        ("ECommerce-Search-Ranking", "search-rec", "real-time query rewriting and vector reranking"),
        ("IoT-Telemetry-Pipeline", "edge-ingest", "time-series anomaly detection across 50k sensors"),
    ]
    branches = []
    for name, ns, desc in domains:
        lines = [f"\n=== RETRIEVED DOMAIN CONTEXT: {name} ({ns}) ===", f"Focus: {desc}."]
        for k in range(1, 13):
            lines.append(
                f"[Incident-Record-{k:02d}] Service {name} node-{k:02d} reported KV utilization "
                f"{70 + (k % 25)}%, waiting queue depth {k * 3}, P99 TTFT {120 + k * 15}ms, "
                f"and token generation rate {850 - k * 12} tok/s during peak traffic window."
            )
        branches.append("\n".join(lines))
    return branches


AGENT_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "incident_summary": {"type": "string"},
        "severity": {"type": "string", "enum": ["P0", "P1", "P2", "P3"]},
        "root_cause_hypothesis": {"type": "string"},
        "confidence": {"type": "number"},
        "recommended_tools": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "tool_name": {"type": "string"},
                    "target_cluster": {"type": "string"},
                    "dry_run": {"type": "boolean"},
                },
                "required": ["tool_name", "target_cluster", "dry_run"],
                "additionalProperties": False,
            },
        },
        "requires_human_approval": {"type": "boolean"},
    },
    "required": [
        "incident_summary",
        "severity",
        "root_cause_hypothesis",
        "confidence",
        "recommended_tools",
        "requires_human_approval",
    ],
    "additionalProperties": False,
}


async def scrape_cache_metrics(client: httpx.AsyncClient) -> dict:
    """采集引擎 /metrics 中的前缀缓存相关指标（兼容 vLLM V1 与 SGLang 命名）。"""
    out = {}
    try:
        r = await client.get(METRICS_URL, timeout=5.0)
        if r.status_code != 200:
            return out
        for line in r.text.splitlines():
            if line.startswith("#") or not line.strip():
                continue
            low = line.lower()
            if any(k in low for k in ["prefix_cache", "cache_hit", "cached_tokens", "prompt_tokens_total"]):
                parts = line.split()
                if len(parts) >= 2:
                    key = re.sub(r"\{.*?\}", "", parts[0])
                    try:
                        out[key] = out.get(key, 0.0) + float(parts[-1])
                    except ValueError:
                        pass
    except Exception:
        pass
    return out


def compute_hit_rate(before: dict, after: dict, engine: str):
    """根据测试前后 /metrics 差值计算真实前缀缓存命中率 (%)。"""
    # vLLM V1: prefix_cache_hits_total / prefix_cache_queries_total
    for hit_k, query_k in [
        ("vllm:prefix_cache_hits_total", "vllm:prefix_cache_queries_total"),
        ("vllm:prefix_cache_hits", "vllm:prefix_cache_queries"),
        ("vllm:gpu_prefix_cache_hits_total", "vllm:gpu_prefix_cache_queries_total"),
    ]:
        if hit_k in after and query_k in after:
            dh = after[hit_k] - before.get(hit_k, 0.0)
            dq = after[query_k] - before.get(query_k, 0.0)
            if dq > 0:
                return round(dh / dq * 100.0, 2)

    # SGLang: cached_tokens / prompt_tokens 或实时 gauge cache_hit_rate
    for hit_k, query_k in [
        ("sglang:cached_tokens_total", "sglang:prompt_tokens_total"),
        ("sglang:num_cached_tokens_total", "sglang:num_prompt_tokens_total"),
    ]:
        if hit_k in after and query_k in after:
            dh = after[hit_k] - before.get(hit_k, 0.0)
            dq = after[query_k] - before.get(query_k, 0.0)
            if dq > 0:
                return round(dh / dq * 100.0, 2)

    for gauge_k in ["sglang:cache_hit_rate", "vllm:gpu_prefix_cache_hit_rate"]:
        if gauge_k in after and after[gauge_k] > 0:
            val = after[gauge_k]
            return round(val * 100.0 if val <= 1.0 else val, 2)
    return None


async def send_stream_req(
    client: httpx.AsyncClient,
    system_text: str,
    user_text: str,
    max_tokens: int = 192,
    response_format: dict | None = None,
):
    payload = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "system", "content": system_text},
            {"role": "user", "content": user_text},
        ],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if response_format is not None:
        payload["response_format"] = response_format

    t0 = time.perf_counter()
    token_times = []
    chunks = []
    prompt_tokens = 0
    out_tokens = 0

    async with client.stream("POST", API_URL, json=payload) as resp:
        resp.raise_for_status()
        async for line in resp.aiter_lines():
            if not line.startswith("data: "):
                continue
            data_str = line[6:].strip()
            if data_str == "[DONE]":
                break
            obj = json.loads(data_str)
            usage = obj.get("usage")
            if usage:
                if usage.get("prompt_tokens"):
                    prompt_tokens = usage["prompt_tokens"]
                if usage.get("completion_tokens"):
                    out_tokens = usage["completion_tokens"]
            choices = obj.get("choices") or []
            if choices:
                content = (choices[0].get("delta") or {}).get("content")
                if content:
                    token_times.append(time.perf_counter())
                    chunks.append(content)

    end_t = time.perf_counter()
    if out_tokens == 0:
        out_tokens = max(len(chunks), 1)
    first_t = token_times[0] if token_times else end_t
    ttft_ms = (first_t - t0) * 1000.0
    tpot_ms = ((end_t - first_t) / max(out_tokens - 1, 1)) * 1000.0
    itls_ms = [
        (token_times[i] - token_times[i - 1]) * 1000.0
        for i in range(1, len(token_times))
    ]
    return {
        "prompt_tokens": prompt_tokens,
        "out_tokens": out_tokens,
        "ttft_ms": ttft_ms,
        "tpot_ms": tpot_ms,
        "itls_ms": itls_ms,
        "total_s": end_t - t0,
        "text": "".join(chunks),
    }


def summarize_batch(results: list[dict], wall_s: float) -> dict:
    ttfts = [r["ttft_ms"] for r in results]
    tpots = [r["tpot_ms"] for r in results]
    all_itls = [x for r in results for x in r["itls_ms"]]
    total_out = sum(r["out_tokens"] for r in results)
    avg_in = float(np.mean([r["prompt_tokens"] for r in results]))
    return {
        "requests": len(results),
        "avg_prompt_tokens": round(avg_in, 1),
        "total_output_tokens": total_out,
        "wall_time_s": round(wall_s, 3),
        "qps": round(len(results) / wall_s, 2),
        "output_tps": round(total_out / wall_s, 2),
        "mean_ttft_ms": round(float(np.mean(ttfts)), 2),
        "p50_ttft_ms": round(float(np.percentile(ttfts, 50)), 2),
        "p99_ttft_ms": round(float(np.percentile(ttfts, 99)), 2),
        "mean_tpot_ms": round(float(np.mean(tpots)), 2),
        "p50_itl_ms": round(float(np.percentile(all_itls, 50)), 2) if all_itls else 0.0,
        "p95_itl_ms": round(float(np.percentile(all_itls, 95)), 2) if all_itls else 0.0,
        "p99_itl_ms": round(float(np.percentile(all_itls, 99)), 2) if all_itls else 0.0,
    }


def check_valid_agent_json(text: str) -> bool:
    try:
        obj = json.loads(text.strip())
        req_keys = set(AGENT_JSON_SCHEMA["required"])
        return isinstance(obj, dict) and req_keys.issubset(obj.keys())
    except Exception:
        return False


async def run_engine_benchmark(engine: str):
    sys_root = build_agent_system_prompt()
    branches = build_rag_branches()

    async with httpx.AsyncClient(timeout=180.0) as client:
        # 0. Warmup（消除首次 CUDA Graph / Grammar 编译抖动）
        print(f"[{engine}] Warmup 中...")
        await send_stream_req(client, "You are a helpful assistant.", "Say hello.", max_tokens=16)

        # =====================================================================
        # 测试 1：控制变量冷启动 Prefill（C=8，注入唯一 Salt 强制 0% 缓存命中）
        # =====================================================================
        print(f"[{engine}] 运行测试 1/3: Cold Prefill (C=8, ~2.9K input tokens)...")
        m_before_cold = await scrape_cache_metrics(client)
        t0 = time.perf_counter()
        cold_tasks = []
        for i in range(8):
            salt = f"[COLD_NONCE_{uuid.uuid4().hex}]\n"
            sys_txt = salt + sys_root + branches[i % 4]
            user_txt = f"Query #{i}: Summarize the top 3 latency risks for node-{(i % 12) + 1:02d}."
            cold_tasks.append(send_stream_req(client, sys_txt, user_txt, max_tokens=160))
        cold_res = await asyncio.gather(*cold_tasks)
        cold_wall = time.perf_counter() - t0
        m_after_cold = await scrape_cache_metrics(client)
        cold_stats = summarize_batch(cold_res, cold_wall)
        cold_stats["cache_hit_rate_pct"] = compute_hit_rate(m_before_cold, m_after_cold, engine)

        # =====================================================================
        # 测试 2：树状多分支 Agent 热缓存对决（先预热 4 条分支，再 16 并发复用）
        # =====================================================================
        print(f"[{engine}] 运行测试 2/3: Warm Tree-Prefix Agent (C=16, 4 branches × 4 queries)...")
        # 预热 4 条树分支（模拟真实多轮 Agent 会话的上一轮历史已入驻缓存）
        for b_idx, branch_txt in enumerate(branches):
            await send_stream_req(
                client, sys_root + branch_txt, f"Init session for branch {b_idx}.", max_tokens=8
            )

        m_before_warm = await scrape_cache_metrics(client)
        t0 = time.perf_counter()
        warm_tasks = []
        for i in range(16):
            b_idx = i % 4
            sys_txt = sys_root + branches[b_idx]
            user_txt = (
                f"Turn-2 Analysis #{i}: Based on Incident-Record-{(i % 12) + 1:02d}, "
                f"propose a concrete mitigation plan and specify which tool to call first."
            )
            warm_tasks.append(send_stream_req(client, sys_txt, user_txt, max_tokens=160))
        warm_res = await asyncio.gather(*warm_tasks)
        warm_wall = time.perf_counter() - t0
        m_after_warm = await scrape_cache_metrics(client)
        warm_stats = summarize_batch(warm_res, warm_wall)
        warm_stats["cache_hit_rate_pct"] = compute_hit_rate(m_before_warm, m_after_warm, engine)
        warm_stats["ttft_speedup_vs_cold"] = round(
            cold_stats["mean_ttft_ms"] / max(warm_stats["mean_ttft_ms"], 1e-3), 2
        )

        # =====================================================================
        # 测试 3：自由输出 vs. Strict JSON Schema 约束解码（C=16）
        # =====================================================================
        print(f"[{engine}] 运行测试 3/3: Unconstrained vs. Strict JSON Schema (C=16)...")
        json_sys = (
            "You are an SRE incident triage agent. Output an action plan strictly as JSON "
            "with fields: incident_summary, severity (P0-P3), root_cause_hypothesis, "
            "confidence (0-1), recommended_tools (array), requires_human_approval (bool)."
        )
        json_queries = [
            f"Alert #{i}: Cluster prod-a10-{i:02d} shows KV cache at {88 + (i % 11)}%, "
            f"preemptions={i * 4}, P99 TTFT={450 + i * 30}ms. Diagnose and plan tool calls."
            for i in range(16)
        ]

        # 3a. 自由输出（仅靠 Prompt 约束）
        t0 = time.perf_counter()
        free_res = await asyncio.gather(*[
            send_stream_req(client, json_sys, q, max_tokens=384, response_format=None)
            for q in json_queries
        ])
        free_wall = time.perf_counter() - t0
        free_stats = summarize_batch(free_res, free_wall)
        free_valid = sum(check_valid_agent_json(r["text"]) for r in free_res)
        free_stats["valid_json_pct"] = round(free_valid / len(free_res) * 100.0, 1)

        # 3b. Strict JSON Schema 约束解码（先做 1 次编译预热，再测 16 并发稳态性能）
        rf = {
            "type": "json_schema",
            "json_schema": {
                "name": "agent_action_plan",
                "schema": AGENT_JSON_SCHEMA,
                "strict": True,
            },
        }
        t_compile = time.perf_counter()
        await send_stream_req(client, json_sys, json_queries[0], max_tokens=64, response_format=rf)
        first_schema_compile_ms = round((time.perf_counter() - t_compile) * 1000.0, 2)

        t0 = time.perf_counter()
        guided_res = await asyncio.gather(*[
            send_stream_req(client, json_sys, q, max_tokens=384, response_format=rf)
            for q in json_queries
        ])
        guided_wall = time.perf_counter() - t0
        guided_stats = summarize_batch(guided_res, guided_wall)
        guided_valid = sum(check_valid_agent_json(r["text"]) for r in guided_res)
        guided_stats["valid_json_pct"] = round(guided_valid / len(guided_res) * 100.0, 1)
        guided_stats["first_schema_warmup_ms"] = first_schema_compile_ms
        guided_stats["throughput_retention_pct"] = round(
            guided_stats["output_tps"] / max(free_stats["output_tps"], 1e-3) * 100.0, 1
        )

    record = {
        "engine": engine,
        "model": "Qwen2.5-7B-Instruct-AWQ",
        "cold_prefill_c8": cold_stats,
        "warm_tree_agent_c16": warm_stats,
        "json_unconstrained_c16": free_stats,
        "json_guided_c16": guided_stats,
        "raw_metrics_snapshot": {
            "warm_before": m_before_warm,
            "warm_after": m_after_warm,
        },
    }

    all_data = {}
    if os.path.exists(REPORT_FILE):
        with open(REPORT_FILE, "r", encoding="utf-8") as f:
            all_data = json.load(f)
    all_data[engine] = record
    os.makedirs(os.path.dirname(REPORT_FILE), exist_ok=True)
    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        json.dump(all_data, f, ensure_ascii=False, indent=2)

    print(f"\n>>> [{engine}] 阶段三全部 3 项场景评测完成！")
    print(f"    1) Cold Prefill (C=8)  : Mean TTFT={cold_stats['mean_ttft_ms']}ms | P99 TTFT={cold_stats['p99_ttft_ms']}ms | TPS={cold_stats['output_tps']}")
    print(f"    2) Warm Agent   (C=16) : Mean TTFT={warm_stats['mean_ttft_ms']}ms (加速 {warm_stats['ttft_speedup_vs_cold']}×) | P99 TTFT={warm_stats['p99_ttft_ms']}ms | TPS={warm_stats['output_tps']} | HitRate={warm_stats['cache_hit_rate_pct']}%")
    print(f"    3) JSON Free    (C=16) : Valid={free_stats['valid_json_pct']}% | TPS={free_stats['output_tps']} | Mean TPOT={free_stats['mean_tpot_ms']}ms")
    print(f"    4) JSON Guided  (C=16) : Valid={guided_stats['valid_json_pct']}% | TPS={guided_stats['output_tps']} (留存 {guided_stats['throughput_retention_pct']}%) | Mean TPOT={guided_stats['mean_tpot_ms']}ms\n")


def summarize():
    with open(REPORT_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)

    rows = []
    for eng in ["vLLM-V1", "SGLang"]:
        if eng not in data:
            continue
        r = data[eng]
        c = r["cold_prefill_c8"]
        w = r["warm_tree_agent_c16"]
        jf = r["json_unconstrained_c16"]
        jg = r["json_guided_c16"]
        rows.append({
            "Engine": eng,
            "Cold_TTFT(ms)": c["mean_ttft_ms"],
            "Warm_TTFT(ms)": w["mean_ttft_ms"],
            "TTFT_Speedup": f"{w['ttft_speedup_vs_cold']}x",
            "Warm_P99_TTFT": w["p99_ttft_ms"],
            "Warm_TPS": w["output_tps"],
            "HitRate(%)": w["cache_hit_rate_pct"] if w["cache_hit_rate_pct"] is not None else "N/A",
            "JSON_Valid(F->G)": f"{jf['valid_json_pct']}%->{jg['valid_json_pct']}%",
            "JSON_TPS(F->G)": f"{jf['output_tps']}->{jg['output_tps']}",
            "Warm_P99_ITL(ms)": w["p99_itl_ms"],
        })

    df = pd.DataFrame(rows)
    print("\n================ 阶段三：vLLM V1 vs. SGLang 架构级场景对比汇总表 ================")
    print(df.to_string(index=False))
    print("==================================================================================\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", type=str)
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()

    if args.summarize:
        summarize()
    else:
        asyncio.run(run_engine_benchmark(args.engine))
