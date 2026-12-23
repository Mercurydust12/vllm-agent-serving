import argparse
import asyncio
import json
import os
import re
import time

import httpx
import numpy as np
import pandas as pd

GATEWAY_URL = "http://127.0.0.1:8080"
MODEL_NAME = "eval-model"
PROD_KEY = "sk-prod-agent-2026"
REPORT_FILE = "/mnt/workspace/vllm-agent-serving/reports/phase6_poisson_goodput.json"

# 生产级交互式 Agent SLA 门槛
SLA_TTFT_MS = 500.0
SLA_TPOT_MS = 35.0
ARRIVAL_RATES_QPS = [1.5, 2.5, 3.5, 4.5, 6.0]
DURATION_PER_RATE_S = 20.0
OUTPUT_MAX_TOKENS = 64


def parse_kv_capacity(log_file: str) -> int:
    if log_file and os.path.exists(log_file):
        with open(log_file, "r", encoding="utf-8", errors="ignore") as f:
            m = re.search(r"GPU KV cache size:\s*([\d,]+)\s*tokens", f.read(), re.IGNORECASE)
            if m:
                return int(m.group(1).replace(",", ""))
    return 44032


def build_tenant_prompt(strategy_salt: str, tenant_id: int) -> str:
    """构造约 2,150 tokens 的租户专属系统上下文。"""
    lines = [
        f"=== POISSON_SLA_TENANT: {strategy_salt}-ORG-{tenant_id:03d} ===",
        f"You are the production SRE copilot for Tenant-{tenant_id:03d}. Answer concisely.",
    ]
    for k in range(1, 33):
        lines.append(
            f"[Tenant-{tenant_id:03d}-Rule-{k:02d}] Service mesh prod-tier-{k:02d} enforces "
            f"TTFT <= 500ms, TPOT <= 35ms, KV watermark 85%, circuit-breaker recovery 15s, "
            f"and affinity partition key org_{tenant_id:03d}_bucket_{k:02d}_rev3."
        )
    return "\n".join(lines)


async def send_one_stream(
    client: httpx.AsyncClient,
    strategy: str,
    sys_prompt: str,
    user_prompt: str,
    max_tokens: int = OUTPUT_MAX_TOKENS,
) -> dict:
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
    out_tokens = 0
    try:
        async with client.stream("POST", f"{GATEWAY_URL}/v1/chat/completions", headers=headers, json=payload) as resp:
            if resp.status_code != 200:
                return {"ok": False, "status": resp.status_code, "ttft_ms": 99999.0, "tpot_ms": 99999.0, "out_tokens": 0}
            async for line in resp.aiter_lines():
                if not line.startswith("data: "):
                    continue
                data_str = line[6:].strip()
                if data_str == "[DONE]":
                    break
                obj = json.loads(data_str)
                usage = obj.get("usage")
                if usage and usage.get("completion_tokens"):
                    out_tokens = usage["completion_tokens"]
                choices = obj.get("choices") or []
                if choices and (choices[0].get("delta") or {}).get("content"):
                    if first_t is None:
                        first_t = time.perf_counter()
        end_t = time.perf_counter()
        out_tokens = max(out_tokens, 1)
        ttft_ms = ((first_t or end_t) - t0) * 1000.0
        tpot_ms = ((end_t - (first_t or end_t)) / max(out_tokens - 1, 1)) * 1000.0
        sla_ok = (ttft_ms <= SLA_TTFT_MS) and (tpot_ms <= SLA_TPOT_MS)
        return {
            "ok": True,
            "sla_ok": sla_ok,
            "ttft_ms": ttft_ms,
            "tpot_ms": tpot_ms,
            "e2e_ms": (end_t - t0) * 1000.0,
            "out_tokens": out_tokens,
        }
    except Exception:
        return {"ok": False, "sla_ok": False, "ttft_ms": 99999.0, "tpot_ms": 99999.0, "e2e_ms": 99999.0, "out_tokens": 0}


async def warmup_tenants(client: httpx.AsyncClient, strategy: str, prompts: dict[int, str]):
    """预热全部租户前缀，确保泊松压测反映真实稳态服务能力而非冷启动噪声。"""
    sem = asyncio.Semaphore(8)

    async def _warm(tid: int):
        async with sem:
            await send_one_stream(client, strategy, prompts[tid], f"Warmup tenant {tid}.", max_tokens=8)

    await asyncio.gather(*[_warm(t) for t in prompts])


async def run_poisson_point(
    client: httpx.AsyncClient,
    strategy: str,
    prompts: dict[int, str],
    rate_qps: float,
    duration_s: float,
    seed: int,
) -> dict:
    """真正开环（Open-Loop）泊松流量注入：按指数间隔发射请求，不阻塞上游到达节奏。"""
    rng = np.random.default_rng(seed)
    tids = list(prompts.keys())

    # 预先生成固定可复现的到达时间表，保证两种路由策略面对完全一致的突发分布
    schedule = []
    t_acc = 0.0
    req_idx = 0
    while t_acc < duration_s:
        gap = float(rng.exponential(1.0 / rate_qps))
        t_acc += gap
        if t_acc >= duration_s:
            break
        tid = int(tids[int(rng.integers(0, len(tids)))])
        schedule.append((t_acc, req_idx, tid))
        req_idx += 1

    tasks = []
    t_start = time.perf_counter()
    for target_t, idx, tid in schedule:
        wait = target_t - (time.perf_counter() - t_start)
        if wait > 0:
            await asyncio.sleep(wait)
        q = f"Poisson req #{idx} for Tenant-{tid:03d}: List 2 priority actions for tier-{(idx % 20) + 1:02d}."
        tasks.append(asyncio.create_task(send_one_stream(client, strategy, prompts[tid], q)))

    results = await asyncio.gather(*tasks)
    wall_s = time.perf_counter() - t_start

    ok_res = [r for r in results if r["ok"]]
    sla_passed = sum(1 for r in ok_res if r["sla_ok"])
    total_reqs = len(results)
    ttfts = [r["ttft_ms"] for r in ok_res] if ok_res else [99999.0]
    tpots = [r["tpot_ms"] for r in ok_res] if ok_res else [99999.0]
    total_out = sum(r["out_tokens"] for r in ok_res)

    return {
        "offered_qps": rate_qps,
        "total_requests": total_reqs,
        "completed_requests": len(ok_res),
        "wall_s": round(wall_s, 2),
        "achieved_qps": round(len(ok_res) / wall_s, 2),
        "goodput_qps": round(sla_passed / wall_s, 2),
        "sla_attainment_pct": round(sla_passed / max(total_reqs, 1) * 100.0, 1),
        "output_tps": round(total_out / wall_s, 2),
        "p50_ttft_ms": round(float(np.percentile(ttfts, 50)), 2),
        "p95_ttft_ms": round(float(np.percentile(ttfts, 95)), 2),
        "p99_ttft_ms": round(float(np.percentile(ttfts, 99)), 2),
        "p50_tpot_ms": round(float(np.percentile(tpots, 50)), 2),
        "p99_tpot_ms": round(float(np.percentile(tpots, 99)), 2),
    }


async def main(worker1_log: str):
    kv_per_worker = parse_kv_capacity(worker1_log)
    n_tenants = max(18, min(30, int(round(kv_per_worker * 1.30 / 2150))))
    print(f">>> 单副本 KV 容量: {kv_per_worker:,} tok | 泊松压测租户数: {n_tenants} (工作集 ≈ {n_tenants * 2150:,} tok)")
    print(f">>> SLA 约束: TTFT <= {SLA_TTFT_MS}ms 且 TPOT <= {SLA_TPOT_MS}ms | 扫描到达率: {ARRIVAL_RATES_QPS} QPS\n")

    limits = httpx.Limits(max_connections=300, max_keepalive_connections=150)
    results_by_strat = {}

    async with httpx.AsyncClient(timeout=180.0, limits=limits) as client:
        for strategy in ["round_robin", "prefix_aware"]:
            print(f"================ 开始泊松扫频: {strategy} ================")
            prompts = {tid: build_tenant_prompt(strategy.upper(), tid) for tid in range(n_tenants)}
            await warmup_tenants(client, strategy, prompts)
            await asyncio.sleep(1.5)

            points = []
            for idx, rate in enumerate(ARRIVAL_RATES_QPS):
                pt = await run_poisson_point(
                    client, strategy, prompts, rate_qps=rate, duration_s=DURATION_PER_RATE_S, seed=42 + idx
                )
                points.append(pt)
                print(
                    f"  [{strategy}] λ={rate:.1f} QPS | Reqs={pt['total_requests']:3d} | "
                    f"P99 TTFT={pt['p99_ttft_ms']:7.1f}ms | P99 TPOT={pt['p99_tpot_ms']:5.1f}ms | "
                    f"SLA达标={pt['sla_attainment_pct']:5.1f}% | Goodput={pt['goodput_qps']:.2f} req/s"
                )
                # 组间短暂排空，防止上一档尾队列污染下一档
                await asyncio.sleep(2.5)
            results_by_strat[strategy] = points

    report = {
        "sla_config": {
            "ttft_ms_max": SLA_TTFT_MS,
            "tpot_ms_max": SLA_TPOT_MS,
            "duration_per_rate_s": DURATION_PER_RATE_S,
            "n_tenants": n_tenants,
            "kv_per_worker": kv_per_worker,
        },
        "round_robin": results_by_strat["round_robin"],
        "prefix_aware": results_by_strat["prefix_aware"],
    }
    os.makedirs(os.path.dirname(REPORT_FILE), exist_ok=True)
    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    rows = []
    for r_pt, p_pt in zip(results_by_strat["round_robin"], results_by_strat["prefix_aware"]):
        rows.append({
            "Offered_QPS": r_pt["offered_qps"],
            "RR_P99_TTFT(ms)": r_pt["p99_ttft_ms"],
            "PA_P99_TTFT(ms)": p_pt["p99_ttft_ms"],
            "RR_SLA(%)": r_pt["sla_attainment_pct"],
            "PA_SLA(%)": p_pt["sla_attainment_pct"],
            "RR_Goodput": r_pt["goodput_qps"],
            "PA_Goodput": p_pt["goodput_qps"],
        })
    df = pd.DataFrame(rows)
    rr_peak = max(x["goodput_qps"] for x in results_by_strat["round_robin"])
    pa_peak = max(x["goodput_qps"] for x in results_by_strat["prefix_aware"])
    print("\n================ 阶段六(6A)：开环泊松到达 SLA Goodput 容量测绘汇总表 ================")
    print(df.to_string(index=False))
    print(f">>> Peak SLA Goodput: Round-Robin = {rr_peak:.2f} req/s  vs.  Prefix-Aware = {pa_peak:.2f} req/s ({pa_peak / max(rr_peak, 0.01):.2f}x)")
    print("======================================================================================\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker1-log", type=str, default="")
    args = parser.parse_args()
    asyncio.run(main(args.worker1_log))
