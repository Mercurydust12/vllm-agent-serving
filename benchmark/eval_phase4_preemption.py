import argparse
import asyncio
import json
import os
import re
import sys
import time
import uuid
import httpx
import numpy as np
import pandas as pd

sys.path.insert(0, "/mnt/workspace/vllm-agent-serving/benchmark")
from metrics_scraper import AsyncMetricsScraper

API_URL = "http://127.0.0.1:8000/v1/chat/completions"
METRICS_URL = "http://127.0.0.1:8000/metrics"
MODEL_NAME = "eval-model"
REPORT_FILE = "/mnt/workspace/vllm-agent-serving/reports/phase4_preemption.json"


def parse_kv_capacity(log_file: str):
    if not log_file or not os.path.exists(log_file):
        return None
    with open(log_file, "r", encoding="utf-8", errors="ignore") as f:
        m = re.search(r"GPU KV cache size:\s*([\d,]+)\s*tokens", f.read(), re.IGNORECASE)
    return int(m.group(1).replace(",", "")) if m else None


def make_unique_text(target_words: int, prefix_tag: str) -> str:
    """生成带唯一随机盐的文本，避免触发 Prefix Cache 掩盖真实显存压力。"""
    salt = f"[{prefix_tag}:{uuid.uuid4().hex}] "
    unit = (
        "Analyze distributed LLM inference scheduling, PagedAttention block allocation, "
        "memory bandwidth bottlenecks, preemption recovery overhead, and chunked prefill trade-offs. "
    )
    repeats = max(1, target_words // 18)
    return salt + (unit * repeats)


async def send_req(
    client: httpx.AsyncClient,
    req_type: str,
    prompt: str,
    max_tokens: int,
    delay_s: float = 0.0,
    use_ignore_eos: bool = True,
):
    if delay_s > 0:
        await asyncio.sleep(delay_s)

    payload = {
        "model": MODEL_NAME,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if use_ignore_eos:
        payload["ignore_eos"] = True

    t0 = time.perf_counter()
    token_times = []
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
                prompt_tokens = usage.get("prompt_tokens") or prompt_tokens
                out_tokens = usage.get("completion_tokens") or out_tokens
            choices = obj.get("choices") or []
            if choices:
                content = (choices[0].get("delta") or {}).get("content")
                if content:
                    token_times.append(time.perf_counter())

    end_t = time.perf_counter()
    if out_tokens == 0:
        out_tokens = max(len(token_times), 1)
    first_t = token_times[0] if token_times else end_t
    ttft_ms = (first_t - t0) * 1000.0
    tpot_ms = ((end_t - first_t) / max(out_tokens - 1, 1)) * 1000.0
    itls_ms = [
        (token_times[i] - token_times[i - 1]) * 1000.0
        for i in range(1, len(token_times))
    ]
    return {
        "req_type": req_type,
        "prompt_tokens": prompt_tokens,
        "out_tokens": out_tokens,
        "ttft_ms": ttft_ms,
        "tpot_ms": tpot_ms,
        "e2e_s": end_t - t0,
        "itls_ms": itls_ms,
    }


async def run_stress(tag: str, log_file: str):
    csv_path = f"/mnt/workspace/vllm-agent-serving/reports/phase4_metrics_{tag}.csv"
    kv_cap = parse_kv_capacity(log_file)

    limits = httpx.Limits(max_connections=200, max_keepalive_connections=100)
    async with httpx.AsyncClient(timeout=300.0, limits=limits) as client:
        # 1. Warmup 并探测服务端是否支持 ignore_eos
        use_ignore_eos = True
        try:
            await send_req(client, "warmup", "Hello, reply briefly.", max_tokens=16, use_ignore_eos=True)
        except Exception:
            use_ignore_eos = False
            await send_req(client, "warmup", "Hello, reply briefly.", max_tokens=16, use_ignore_eos=False)
        print(f"[{tag}] Warmup 完成 | KV Cache 容量: {kv_cap} tokens | ignore_eos={use_ignore_eos}")

        # 2. 启动 0.5s 粒度异步 /metrics 采集器
        scraper = AsyncMetricsScraper(METRICS_URL, csv_path, interval_s=0.5)
        scraper.start()
        await asyncio.sleep(1.0)

        # 3. 构造高并发长短混合负载（共 52 条请求）
        #    - 8 条实时交互探针 (t=0.0s, ~150 in / 512 out)：全程观察解码流畅度
        #    - 40 条长输出后台请求 (t=0.5s, ~480 in / 960 out)：在解码中段撑爆失控配置的 KV Cache
        #    - 4 条超长大象文档 (t=3.0/5.5/8.0/10.5s, ~4500 in / 32 out)：制造队头阻塞冲击
        tasks = []
        for i in range(8):
            p = make_unique_text(100, f"PROBE-{i}") + "Write a comprehensive engineering guide on LLM serving."
            tasks.append(send_req(client, "interactive_probe", p, max_tokens=512, delay_s=0.0, use_ignore_eos=use_ignore_eos))

        for i in range(40):
            p = make_unique_text(350, f"HEAVY-{i}") + "Provide a thorough, multi-section technical monograph."
            tasks.append(send_req(client, "heavy_decode", p, max_tokens=960, delay_s=0.5, use_ignore_eos=use_ignore_eos))

        for i in range(4):
            p = make_unique_text(3400, f"ELEPHANT-{i}") + "Summarize the key architecture risks in one sentence."
            tasks.append(send_req(client, "elephant_prefill", p, max_tokens=32, delay_s=3.0 + i * 2.5, use_ignore_eos=False))

        print(f"[{tag}] 开始注入混合压力负载 (8 Probes + 40 Heavy Decode + 4 Elephant 4.5K Prefills)...")
        t_wall = time.perf_counter()
        results = await asyncio.gather(*tasks)
        wall_s = time.perf_counter() - t_wall

        # 多采 2 秒收尾状态
        await asyncio.sleep(2.0)
        ts_records = await scraper.stop_and_save()

    # 汇总指标
    all_itls = [x for r in results for x in r["itls_ms"]]
    probe_itls = [x for r in results if r["req_type"] == "interactive_probe" for x in r["itls_ms"]]
    all_ttfts = [r["ttft_ms"] for r in results]
    all_e2e = [r["e2e_s"] for r in results]
    total_out = sum(r["out_tokens"] for r in results)

    peak_kv_pct = max((x["kv_cache_pct"] for x in ts_records), default=0.0)
    peak_running = max((x["running"] for x in ts_records), default=0)
    peak_waiting = max((x["waiting"] for x in ts_records), default=0)
    total_preemptions = max((x["preemptions_delta"] for x in ts_records), default=0)

    record = {
        "tag": tag,
        "kv_cache_tokens": kv_cap,
        "metrics_csv": csv_path,
        "total_requests": len(results),
        "total_output_tokens": total_out,
        "wall_time_s": round(wall_s, 2),
        "effective_output_tps": round(total_out / wall_s, 2),
        "peak_kv_cache_pct": round(peak_kv_pct, 2),
        "peak_running": peak_running,
        "peak_waiting": peak_waiting,
        "total_preemptions": total_preemptions,
        "all_p50_itl_ms": round(float(np.percentile(all_itls, 50)), 2) if all_itls else 0.0,
        "all_p95_itl_ms": round(float(np.percentile(all_itls, 95)), 2) if all_itls else 0.0,
        "all_p99_itl_ms": round(float(np.percentile(all_itls, 99)), 2) if all_itls else 0.0,
        "all_max_itl_ms": round(float(np.max(all_itls)), 2) if all_itls else 0.0,
        "probe_p99_itl_ms": round(float(np.percentile(probe_itls, 99)), 2) if probe_itls else 0.0,
        "probe_max_itl_ms": round(float(np.max(probe_itls)), 2) if probe_itls else 0.0,
        "mean_ttft_ms": round(float(np.mean(all_ttfts)), 2),
        "p99_e2e_s": round(float(np.percentile(all_e2e, 99)), 2),
    }

    all_data = {}
    if os.path.exists(REPORT_FILE):
        with open(REPORT_FILE, "r", encoding="utf-8") as f:
            all_data = json.load(f)
    all_data[tag] = record
    os.makedirs(os.path.dirname(REPORT_FILE), exist_ok=True)
    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        json.dump(all_data, f, ensure_ascii=False, indent=2)

    print(f"\n>>> [{tag}] 压测与监控采集完成:")
    print(f"    KV 峰值: {peak_kv_pct:.1f}% | 抢占重算 (Preemptions): {total_preemptions} 次 | Running/Waiting 峰值: {peak_running}/{peak_waiting}")
    print(f"    全局 ITL: P50={record['all_p50_itl_ms']}ms | P95={record['all_p95_itl_ms']}ms | P99={record['all_p99_itl_ms']}ms | Max={record['all_max_itl_ms']}ms")
    print(f"    探针 ITL: P99={record['probe_p99_itl_ms']}ms | Max={record['probe_max_itl_ms']}ms")
    print(f"    总耗时  : {wall_s:.2f}s | 有效输出吞吐: {record['effective_output_tps']} tok/s\n")


def summarize():
    with open(REPORT_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)
    rows = []
    for k in ["chaos_baseline", "tuned_chunked"]:
        if k not in data:
            continue
        r = data[k]
        rows.append({
            "Config": k,
            "KV_Cap": r["kv_cache_tokens"],
            "Peak_KV(%)": r["peak_kv_cache_pct"],
            "Preemptions": r["total_preemptions"],
            "Peak_Run/Wait": f"{r['peak_running']}/{r['peak_waiting']}",
            "P95_ITL(ms)": r["all_p95_itl_ms"],
            "P99_ITL(ms)": r["all_p99_itl_ms"],
            "Max_ITL(ms)": r["all_max_itl_ms"],
            "Probe_P99_ITL": r["probe_p99_itl_ms"],
            "Eff_TPS": r["effective_output_tps"],
        })
    df = pd.DataFrame(rows)
    print("\n================ 阶段四：KV Cache 抢占排障与调度调优对比汇总表 ================")
    print(df.to_string(index=False))
    print("================================================================================\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", type=str)
    parser.add_argument("--log-file", type=str)
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()

    if args.summarize:
        summarize()
    else:
        asyncio.run(run_stress(args.tag, args.log_file))
