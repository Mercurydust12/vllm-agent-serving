import argparse
import asyncio
import json
import os
import random
import re
import time
from collections import Counter

import httpx
import numpy as np
import pandas as pd

GATEWAY_URL = "http://127.0.0.1:8080"
WORKER_URLS = ["http://127.0.0.1:8001", "http://127.0.0.1:8002"]
MODEL_NAME = "eval-model"
PROD_KEY = "sk-prod-agent-2026"
LIMITED_KEY = "sk-limited-demo"
REPORT_FILE = "/mnt/workspace/vllm-agent-serving/reports/phase5_gateway.json"


def parse_kv_capacity(log_file: str) -> int:
    if log_file and os.path.exists(log_file):
        with open(log_file, "r", encoding="utf-8", errors="ignore") as f:
            m = re.search(r"GPU KV cache size:\s*([\d,]+)\s*tokens", f.read(), re.IGNORECASE)
            if m:
                return int(m.group(1).replace(",", ""))
    return 44000


def build_tenant_system_prompt(strategy_salt: str, tenant_id: int) -> str:
    """为每个租户构造唯一且约 2,150 tokens 的企业知识库 + 工具定义前缀。"""
    lines = [
        f"=== TENANT_SESSION_NAMESPACE: {strategy_salt}-ORG-{tenant_id:03d} ===",
        f"You are the dedicated Enterprise Operations Agent for Organization-{tenant_id:03d}.",
        "Strict adherence to tenant isolation, SLA governance, and deterministic diagnostics is required.",
    ]
    for k in range(1, 33):
        lines.append(
            f"[Org-{tenant_id:03d}-SOP-{k:02d}] Microservice cluster-{tenant_id:02d}-tier-{k:02d} "
            f"enforces P99 TTFT < {180 + (tenant_id + k) % 90}ms, KV cache ceiling 88%, "
            f"circuit-breaker threshold 3 errors, and prefix-aware affinity routing key "
            f"tenant_{tenant_id:03d}_shard_{k:02d}_policy_v2."
        )
    return "\n".join(lines)


async def scrape_worker_prefix_metrics(client: httpx.AsyncClient, worker_url: str) -> dict:
    out = {"hits": 0.0, "queries": 0.0}
    resp = await client.get(f"{worker_url}/metrics", timeout=5.0)
    resp.raise_for_status()
    raw = {}
    for line in resp.text.splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) >= 2:
            k = re.sub(r"\{.*?\}", "", parts[0])
            try:
                raw[k] = raw.get(k, 0.0) + float(parts[-1])
            except ValueError:
                pass
    for hk, qk in [
        ("vllm:prefix_cache_hits_total", "vllm:prefix_cache_queries_total"),
        ("vllm:prefix_cache_hits", "vllm:prefix_cache_queries"),
        ("vllm:gpu_prefix_cache_hits_total", "vllm:gpu_prefix_cache_queries_total"),
    ]:
        if hk in raw and qk in raw:
            out["hits"] = raw[hk]
            out["queries"] = raw[qk]
            break
    return out


async def run_governance_tests(client: httpx.AsyncClient) -> dict:
    """验证网关 401 鉴权、429 令牌桶限流与后端巡检接口。"""
    # 1. 非法 Key -> 预期 401
    r_unauth = await client.post(
        f"{GATEWAY_URL}/v1/chat/completions",
        headers={"Authorization": "Bearer sk-invalid-key"},
        json={"model": MODEL_NAME, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 4},
    )

    # 2. 限流 Key 连续突发 5 次（配额 capacity=3）-> 预期前 3 次 200，后续出现 429
    rl_codes = []
    for _ in range(5):
        r = await client.post(
            f"{GATEWAY_URL}/v1/chat/completions",
            headers={"Authorization": f"Bearer {LIMITED_KEY}", "X-Routing-Strategy": "round_robin"},
            json={"model": MODEL_NAME, "messages": [{"role": "user", "content": "ping"}], "max_tokens": 4},
        )
        rl_codes.append(r.status_code)

    # 3. 检查健康与后台巡检状态
    r_health = await client.get(f"{GATEWAY_URL}/healthz")
    r_admin = await client.get(f"{GATEWAY_URL}/admin/backends")

    gov = {
        "auth_401_passed": r_unauth.status_code == 401,
        "auth_status_code": r_unauth.status_code,
        "ratelimit_429_passed": (429 in rl_codes) and (200 in rl_codes),
        "ratelimit_status_sequence": rl_codes,
        "healthz": r_health.json(),
        "backends_snapshot": r_admin.json().get("backends", []),
    }
    print(f"[治理自检] 401 鉴权拦截: {'PASS' if gov['auth_401_passed'] else 'FAIL'} ({r_unauth.status_code}) | "
          f"429 令牌桶限流: {'PASS' if gov['ratelimit_429_passed'] else 'FAIL'} ({rl_codes})")
    return gov


async def send_via_gateway(
    client: httpx.AsyncClient,
    strategy: str,
    sys_prompt: str,
    user_prompt: str,
    max_tokens: int = 80,
):
    headers = {
        "Authorization": f"Bearer {PROD_KEY}",
        "X-Routing-Strategy": strategy,
    }
    payload = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    t0 = time.perf_counter()
    first_t = None
    prompt_tokens = 0
    out_tokens = 0
    routed_backend = "unknown"

    async with client.stream("POST", f"{GATEWAY_URL}/v1/chat/completions", headers=headers, json=payload) as resp:
        resp.raise_for_status()
        routed_backend = resp.headers.get("X-Routed-Backend", "unknown")
        async for line in resp.aiter_lines():
            if not line.startswith("data: "):
                continue
            data_str = line[6:].strip()
            if data_str == "[DONE]":
                break
            obj = json.loads(data_str)
            usage = obj.get("usage")
            if usage:
                prompt_tokens = usage.get("prompt_tokens") or prompt_tokens
                out_tokens = usage.get("completion_tokens") or out_tokens
            choices = obj.get("choices") or []
            if choices:
                content = (choices[0].get("delta") or {}).get("content")
                if content and first_t is None:
                    first_t = time.perf_counter()

    end_t = time.perf_counter()
    if out_tokens == 0:
        out_tokens = 1
    ttft_ms = ((first_t or end_t) - t0) * 1000.0
    tpot_ms = ((end_t - (first_t or end_t)) / max(out_tokens - 1, 1)) * 1000.0
    return {
        "backend": routed_backend,
        "prompt_tokens": prompt_tokens,
        "out_tokens": out_tokens,
        "ttft_ms": ttft_ms,
        "tpot_ms": tpot_ms,
        "e2e_s": end_t - t0,
    }


async def run_routing_strategy(
    client: httpx.AsyncClient,
    strategy: str,
    n_tenants: int,
    n_turns: int,
    concurrency: int,
):
    """运行多租户 4 轮并发对话压测，精确记录每轮 TTFT、集群吞吐与双副本前缀缓存命中率。"""
    salt = f"{strategy.upper()}_RUN"
    tenant_prompts = {tid: build_tenant_system_prompt(salt, tid) for tid in range(n_tenants)}

    # 固定随机种子生成完全一致的跨轮到达序列（公平 A/B 对比）
    rng = random.Random(42)
    wave_orders = []
    for _ in range(n_turns):
        order = list(range(n_tenants))
        rng.shuffle(order)
        wave_orders.append(order)

    # 记录开始前两台 Worker 的缓存基准计数
    w_before = [await scrape_worker_prefix_metrics(client, u) for u in WORKER_URLS]

    sem = asyncio.Semaphore(concurrency)
    per_turn_stats = []
    steady_results = []
    all_results = []
    backend_counts = Counter()

    t_steady_start = None
    t_total_start = time.perf_counter()

    for turn_idx, order in enumerate(wave_orders, start=1):
        if turn_idx == 2:
            # 在进入稳态多轮（Turn 2~4）时额外快照一次，精确分离冷启动与稳态命中率
            w_steady_before = [await scrape_worker_prefix_metrics(client, u) for u in WORKER_URLS]
            t_steady_start = time.perf_counter()

        async def run_one(tid: int):
            user_q = (
                f"Turn-{turn_idx} query for Org-{tid:03d}: Identify the top 2 SLA bottlenecks "
                f"in tier-{(tid + turn_idx) % 30 + 1:02d} and give concise remediation steps."
            )
            async with sem:
                return await send_via_gateway(client, strategy, tenant_prompts[tid], user_q, max_tokens=80)

        t_w = time.perf_counter()
        wave_res = await asyncio.gather(*[run_one(tid) for tid in order])
        wave_wall = time.perf_counter() - t_w

        ttfts = [r["ttft_ms"] for r in wave_res]
        out_toks = sum(r["out_tokens"] for r in wave_res)
        per_turn_stats.append({
            "turn": turn_idx,
            "mean_ttft_ms": round(float(np.mean(ttfts)), 2),
            "p95_ttft_ms": round(float(np.percentile(ttfts, 95)), 2),
            "p99_ttft_ms": round(float(np.percentile(ttfts, 99)), 2),
            "wave_tps": round(out_toks / wave_wall, 2),
            "wall_s": round(wave_wall, 2),
        })
        for r in wave_res:
            backend_counts[r["backend"]] += 1
        all_results.extend(wave_res)
        if turn_idx >= 2:
            steady_results.extend(wave_res)

        print(f"  [{strategy}] Turn {turn_idx}/{n_turns}: Mean TTFT={per_turn_stats[-1]['mean_ttft_ms']}ms | "
              f"P99 TTFT={per_turn_stats[-1]['p99_ttft_ms']}ms | Wave TPS={per_turn_stats[-1]['wave_tps']}")

    total_wall = time.perf_counter() - t_total_start
    steady_wall = time.perf_counter() - t_steady_start
    w_after = [await scrape_worker_prefix_metrics(client, u) for u in WORKER_URLS]

    # 计算两台 Worker 在稳态多轮（Turn 2~4）以及全程的前缀缓存命中率
    def calc_hit(before_list, after_list):
        per_w = []
        tot_h, tot_q = 0.0, 0.0
        for idx, (b, a) in enumerate(zip(before_list, after_list), start=1):
            dh = max(0.0, a["hits"] - b["hits"])
            dq = max(0.0, a["queries"] - b["queries"])
            tot_h += dh
            tot_q += dq
            per_w.append({
                "worker": f"worker-{idx}({WORKER_URLS[idx-1].split(':')[-1]})",
                "hit_rate_pct": round(dh / dq * 100.0, 2) if dq > 0 else 0.0,
                "cached_tokens": int(dh),
                "query_tokens": int(dq),
            })
        cluster_hr = round(tot_h / tot_q * 100.0, 2) if tot_q > 0 else 0.0
        return cluster_hr, per_w

    overall_hr, _ = calc_hit(w_before, w_after)
    steady_hr, steady_per_worker = calc_hit(w_steady_before, w_after)

    steady_ttfts = [r["ttft_ms"] for r in steady_results]
    steady_out = sum(r["out_tokens"] for r in steady_results)
    avg_prompt_tok = float(np.mean([r["prompt_tokens"] for r in all_results]))

    return {
        "strategy": strategy,
        "n_tenants": n_tenants,
        "n_turns": n_turns,
        "avg_prompt_tokens": round(avg_prompt_tok, 1),
        "working_set_tokens_est": int(round(avg_prompt_tok * n_tenants)),
        "total_requests": len(all_results),
        "total_wall_s": round(total_wall, 2),
        "steady_wall_s": round(steady_wall, 2),
        "steady_output_tps": round(steady_out / steady_wall, 2),
        "steady_qps": round(len(steady_results) / steady_wall, 2),
        "steady_mean_ttft_ms": round(float(np.mean(steady_ttfts)), 2),
        "steady_p50_ttft_ms": round(float(np.percentile(steady_ttfts, 50)), 2),
        "steady_p95_ttft_ms": round(float(np.percentile(steady_ttfts, 95)), 2),
        "steady_p99_ttft_ms": round(float(np.percentile(steady_ttfts, 99)), 2),
        "overall_hit_rate_pct": overall_hr,
        "steady_hit_rate_pct": steady_hr,
        "steady_per_worker_cache": steady_per_worker,
        "backend_request_distribution": dict(backend_counts),
        "per_turn": per_turn_stats,
    }


async def main(worker1_log: str):
    kv_per_worker = parse_kv_capacity(worker1_log)
    # 动态构造处于 C_worker < Working_Set < 2 * C_worker 区间的多租户工作集
    # 每租户前缀约 2,150 tokens，目标总工作集 ≈ 1.35 * kv_per_worker（限制在 16~34 租户间保证压测时长）
    n_tenants = max(16, min(34, int(round(kv_per_worker * 1.35 / 2150))))
    print(f">>> 单副本 KV Cache 容量: {kv_per_worker:,} tokens | 集群总容量: {kv_per_worker * 2:,} tokens")
    print(f">>> 动态配置多租户数: {n_tenants} (工作集 ≈ {n_tenants * 2150:,} tokens, 处于单机溢出/集群可容纳甜点区)\n")

    limits = httpx.Limits(max_connections=200, max_keepalive_connections=100)
    async with httpx.AsyncClient(timeout=180.0, limits=limits) as client:
        # 1. 网关治理验收
        gov = await run_governance_tests(client)

        # 2. 对照组：Round-Robin 轮询路由
        print("\n>>> [1/2] 开始压测对照组: Round-Robin (无状态轮询)...")
        rr_res = await run_routing_strategy(client, "round_robin", n_tenants=n_tenants, n_turns=4, concurrency=10)

        # 3. 实验组：Prefix-Aware 前缀亲和路由
        print("\n>>> [2/2] 开始压测实验组: Prefix-Aware (Rendezvous 一致性哈希 + 过载兜底)...")
        pa_res = await run_routing_strategy(client, "prefix_aware", n_tenants=n_tenants, n_turns=4, concurrency=10)

    report = {
        "cluster_config": {
            "num_workers": 2,
            "kv_capacity_per_worker": kv_per_worker,
            "kv_capacity_cluster": kv_per_worker * 2,
            "n_tenants": n_tenants,
        },
        "governance_tests": gov,
        "round_robin": rr_res,
        "prefix_aware": pa_res,
    }
    os.makedirs(os.path.dirname(REPORT_FILE), exist_ok=True)
    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    # 输出对比总表
    rows = []
    for k, label in [("round_robin", "Round-Robin (Baseline)"), ("prefix_aware", "Prefix-Aware (Ours)")]:
        r = report[k]
        rows.append({
            "Routing_Strategy": label,
            "WorkingSet(tok)": f"{r['working_set_tokens_est']:,}",
            "Steady_HitRate(%)": r["steady_hit_rate_pct"],
            "Mean_TTFT(ms)": r["steady_mean_ttft_ms"],
            "P95_TTFT(ms)": r["steady_p95_ttft_ms"],
            "P99_TTFT(ms)": r["steady_p99_ttft_ms"],
            "Steady_TPS": r["steady_output_tps"],
            "Steady_QPS": r["steady_qps"],
        })
    df = pd.DataFrame(rows)
    print("\n================ 阶段五：双副本集群路由策略对比汇总表 (Turns 2-4 稳态) ================")
    print(df.to_string(index=False))
    ttft_drop = (1.0 - pa_res["steady_p99_ttft_ms"] / max(rr_res["steady_p99_ttft_ms"], 1e-3)) * 100.0
    tps_gain = (pa_res["steady_output_tps"] / max(rr_res["steady_output_tps"], 1e-3) - 1.0) * 100.0
    print(f">>> 核心收益: 稳态命中率 {rr_res['steady_hit_rate_pct']}% -> {pa_res['steady_hit_rate_pct']}% | "
          f"P99 TTFT 降低 {ttft_drop:.1f}% | 集群吞吐提升 +{tps_gain:.1f}%")
    print("======================================================================================\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker1-log", type=str, default="")
    args = parser.parse_args()
    asyncio.run(main(args.worker1_log))
