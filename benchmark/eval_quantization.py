import argparse
import asyncio
import glob
import json
import os
import random
import re
import time
import httpx
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

API_URL = "http://127.0.0.1:8000/v1/chat/completions"
MODEL_NAME = "eval-model"
REPORT_FILE = "/mnt/workspace/vllm-agent-serving/reports/phase2_quantization.json"
CHART_FILE = "/mnt/workspace/vllm-agent-serving/reports/phase2_quantization.png"
GSM8K_CACHE = "/mnt/workspace/vllm-agent-serving/benchmark/gsm8k_test.parquet"
PHASE1_FILE = "/mnt/workspace/vllm-agent-serving/reports/phase1_baseline_hf.json"

BENCH_PROMPT = (
    "请详细解释大语言模型推理中的 KV Cache 原理，以及为什么在长上下文和高并发场景下，"
    "显存带宽和显存容量会成为推理瓶颈？请分点清晰阐述。"
)


def get_safetensors_gb(model_path: str) -> float:
    files = glob.glob(os.path.join(model_path, "*.safetensors"))
    return round(sum(os.path.getsize(f) for f in files) / (1024 ** 3), 2)


def parse_vllm_log(log_file: str) -> dict:
    info = {"weight_vram_gb": None, "kv_cache_tokens": None}
    if not log_file or not os.path.exists(log_file):
        return info
    with open(log_file, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()
    m_mem = re.search(r"Model loading took\s+([\d.]+)\s+GiB", text, re.IGNORECASE)
    if m_mem:
        info["weight_vram_gb"] = round(float(m_mem.group(1)), 2)
    m_kv = re.search(r"GPU KV cache size:\s*([\d,]+)\s*tokens", text, re.IGNORECASE)
    if m_kv:
        info["kv_cache_tokens"] = int(m_kv.group(1).replace(",", ""))
    return info


def load_eval_dataset(n_samples: int = 50):
    """优先拉取标准 GSM8K 测试集；若网络受限自动降级为固定种子的多步数学推理题库。"""
    if not os.path.exists(GSM8K_CACHE):
        url = "https://hf-mirror.com/datasets/openai/gsm8k/resolve/main/main/test-00000-of-00001.parquet"
        try:
            print("正在从 hf-mirror 拉取 GSM8K 标准测试集...")
            with httpx.Client(timeout=30.0, follow_redirects=True) as client:
                r = client.get(url)
                r.raise_for_status()
                with open(GSM8K_CACHE, "wb") as f:
                    f.write(r.content)
        except Exception as e:
            print(f"GSM8K 拉取失败 ({e})，自动启用本地多步数学推理测试集...")

    if os.path.exists(GSM8K_CACHE):
        df = pd.read_parquet(GSM8K_CACHE).head(n_samples)
        samples = []
        for _, row in df.iterrows():
            m = re.search(r"####\s*([-+]?[\d,]+\.?\d*)", str(row["answer"]))
            if m:
                ans = float(m.group(1).replace(",", ""))
                samples.append((row["question"], ans))
        return "GSM8K", samples

    # 本地确定性多步应用题兜底
    rng = random.Random(42)
    samples = []
    for _ in range(n_samples):
        a, b, c, d = rng.randint(5, 25), rng.randint(3, 12), rng.randint(2, 8), rng.randint(10, 60)
        q = (
            f"A store sells notebooks for ${a} each and pens for ${c} each. "
            f"Alice buys {b} notebooks and {b + 2} pens, then receives a ${d} discount coupon. "
            f"If she splits the final bill equally with her friend, how much does each person pay?"
        )
        ans = (a * b + c * (b + 2) - d) / 2.0
        samples.append((q, ans))
    return "Synthetic-Math50", samples


def extract_number(text: str):
    m = re.search(r"####\s*\$?\s*([-+]?[\d,]+\.?\d*)", text)
    if m:
        try:
            return float(m.group(1).replace(",", ""))
        except ValueError:
            pass
    nums = re.findall(r"[-+]?\d[\d,]*\.?\d*", text)
    if nums:
        try:
            return float(nums[-1].replace(",", ""))
        except ValueError:
            pass
    return None


async def stream_request(client: httpx.AsyncClient, prompt: str, max_tokens: int = 256):
    payload = {
        "model": MODEL_NAME,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    t0 = time.perf_counter()
    first_token_t = None
    out_tokens = 0
    chunks = []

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
            if usage and usage.get("completion_tokens"):
                out_tokens = usage["completion_tokens"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                content = delta.get("content")
                if content:
                    if first_token_t is None:
                        first_token_t = time.perf_counter()
                    chunks.append(content)

    end_t = time.perf_counter()
    if out_tokens == 0:
        out_tokens = max(len(chunks), 1)
    ttft_s = (first_token_t - t0) if first_token_t else (end_t - t0)
    total_s = end_t - t0
    tpot_ms = ((end_t - first_token_t) / max(out_tokens - 1, 1) * 1000) if first_token_t else 0.0
    return {
        "ttft_ms": ttft_s * 1000,
        "tpot_ms": tpot_ms,
        "total_s": total_s,
        "out_tokens": out_tokens,
        "text": "".join(chunks),
    }


async def run_concurrency_bench(client: httpx.AsyncClient, concurrency: int, max_tokens: int = 256):
    t0 = time.perf_counter()
    results = await asyncio.gather(*[
        stream_request(client, BENCH_PROMPT, max_tokens=max_tokens)
        for _ in range(concurrency)
    ])
    elapsed = time.perf_counter() - t0
    total_tokens = sum(r["out_tokens"] for r in results)
    ttfts = [r["ttft_ms"] for r in results]
    tpots = [r["tpot_ms"] for r in results]
    return {
        "concurrency": concurrency,
        "elapsed_s": round(elapsed, 2),
        "qps": round(concurrency / elapsed, 2),
        "total_tps": round(total_tokens / elapsed, 2),
        "avg_ttft_ms": round(float(np.mean(ttfts)), 2),
        "p99_ttft_ms": round(float(np.percentile(ttfts, 99)), 2),
        "avg_tpot_ms": round(float(np.mean(tpots)), 2),
    }


async def run_accuracy_eval(client: httpx.AsyncClient, n_samples: int = 50):
    dataset_name, samples = load_eval_dataset(n_samples)
    sem = asyncio.Semaphore(16)

    async def eval_one(q: str, gold: float):
        prompt = (
            "Solve the following math problem step by step. "
            "At the very end of your response, output ONLY the final numeric answer "
            "formatted as '#### <number>'.\n\n"
            f"Question: {q}"
        )
        async with sem:
            res = await stream_request(client, prompt, max_tokens=512)
        pred = extract_number(res["text"])
        return pred is not None and abs(pred - gold) < 1e-2

    flags = await asyncio.gather(*[eval_one(q, g) for q, g in samples])
    correct = sum(flags)
    acc = round(correct / len(samples) * 100, 2)
    return {"dataset": dataset_name, "samples": len(samples), "correct": correct, "accuracy_pct": acc}


async def evaluate_model(tag: str, model_path: str, log_file: str):
    log_info = parse_vllm_log(log_file)
    disk_gb = get_safetensors_gb(model_path)
    weight_gb = log_info["weight_vram_gb"] or disk_gb

    async with httpx.AsyncClient(timeout=180.0) as client:
        # Warmup
        await stream_request(client, "你好，请用一句话介绍自己。", max_tokens=32)

        # 1. 单请求流式
        single = await stream_request(client, BENCH_PROMPT, max_tokens=256)
        single_tps = round(single["out_tokens"] / single["total_s"], 2)

        # 2. 并发 8 & 并发 16 吞吐压测
        c8 = await run_concurrency_bench(client, concurrency=8, max_tokens=256)
        c16 = await run_concurrency_bench(client, concurrency=16, max_tokens=256)

        # 3. GSM8K 50 题准确率评测
        acc = await run_accuracy_eval(client, n_samples=50)

    record = {
        "tag": tag,
        "model_path": model_path,
        "disk_weight_gb": disk_gb,
        "weight_vram_gb": weight_gb,
        "kv_cache_tokens": log_info["kv_cache_tokens"],
        "single_stream": {
            "ttft_ms": round(single["ttft_ms"], 2),
            "tpot_ms": round(single["tpot_ms"], 2),
            "tokens_per_s": single_tps,
            "out_tokens": single["out_tokens"],
        },
        "concurrency_8": c8,
        "concurrency_16": c16,
        "accuracy": acc,
    }

    all_data = {}
    if os.path.exists(REPORT_FILE):
        with open(REPORT_FILE, "r", encoding="utf-8") as f:
            all_data = json.load(f)
    all_data[tag] = record
    os.makedirs(os.path.dirname(REPORT_FILE), exist_ok=True)
    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        json.dump(all_data, f, ensure_ascii=False, indent=2)

    print(f"\n>>> [{tag}] 评测完成:")
    print(f"    权重显存: {weight_gb} GiB | 可用 KV Cache: {log_info['kv_cache_tokens']} tokens")
    print(f"    单请求  : TTFT={record['single_stream']['ttft_ms']}ms | TPOT={record['single_stream']['tpot_ms']}ms | {single_tps} tok/s")
    print(f"    并发 8  : 总吞吐={c8['total_tps']} tok/s | QPS={c8['qps']} | P99 TTFT={c8['p99_ttft_ms']}ms")
    print(f"    并发 16 : 总吞吐={c16['total_tps']} tok/s | QPS={c16['qps']} | P99 TTFT={c16['p99_ttft_ms']}ms")
    print(f"    准确率  : {acc['dataset']} -> {acc['correct']}/{acc['samples']} ({acc['accuracy_pct']}%)\n")


def summarize():
    with open(REPORT_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)

    order = ["vLLM-BF16", "vLLM-GPTQ-Int8", "vLLM-GPTQ-Int4", "vLLM-AWQ-Int4"]
    rows = []

    if os.path.exists(PHASE1_FILE):
        with open(PHASE1_FILE, "r", encoding="utf-8") as f:
            p1 = json.load(f)
        b8 = next((x for x in p1["static_batch"] if x["batch_size"] == 8), {})
        rows.append({
            "Engine/Quant": "HF-BF16 (Phase1)",
            "Weight(GB)": p1["static_vram_gb"],
            "KV_Cap(tok)": "-",
            "Single(tok/s)": p1["single_stream"]["tokens_per_s"],
            "TTFT_1(ms)": p1["single_stream"]["ttft_ms"],
            "C8_TPS": b8.get("total_tokens_per_s", "-"),
            "C16_TPS": "-",
            "Acc(%)": "-",
        })

    tags_plot, weight_plot, c16_plot, single_plot, acc_plot = [], [], [], [], []
    for tag in order:
        if tag not in data:
            continue
        r = data[tag]
        kv_str = f"{r['kv_cache_tokens']:,}" if r["kv_cache_tokens"] else "N/A"
        rows.append({
            "Engine/Quant": tag,
            "Weight(GB)": r["weight_vram_gb"],
            "KV_Cap(tok)": kv_str,
            "Single(tok/s)": r["single_stream"]["tokens_per_s"],
            "TTFT_1(ms)": r["single_stream"]["ttft_ms"],
            "C8_TPS": r["concurrency_8"]["total_tps"],
            "C16_TPS": r["concurrency_16"]["total_tps"],
            "Acc(%)": f"{r['accuracy']['accuracy_pct']}%",
        })
        tags_plot.append(tag.replace("vLLM-", ""))
        weight_plot.append(r["weight_vram_gb"])
        single_plot.append(r["single_stream"]["tokens_per_s"])
        c16_plot.append(r["concurrency_16"]["total_tps"])
        acc_plot.append(r["accuracy"]["accuracy_pct"])

    df = pd.DataFrame(rows)
    print("\n================ 阶段二：量化三维评测汇总表 (A10 24GB) ================")
    print(df.to_string(index=False))
    print("=======================================================================\n")

    # 绘制三合一英文图（避免缺中文字体出现方框）
    if tags_plot:
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
        colors = ["#4C72B0", "#55A868", "#C44E52", "#8172B2"]

        axes[0].bar(tags_plot, weight_plot, color=colors[:len(tags_plot)])
        axes[0].set_title("Model Weight VRAM (GiB, Lower=Better)")
        axes[0].set_ylabel("GiB")
        for i, v in enumerate(weight_plot):
            axes[0].text(i, v + 0.3, f"{v}G", ha="center", fontweight="bold")

        x = np.arange(len(tags_plot))
        w = 0.35
        axes[1].bar(x - w/2, single_plot, width=w, label="Single-Req", color="#4C72B0")
        axes[1].bar(x + w/2, c16_plot, width=w, label="Conc=16 Total", color="#DD8452")
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(tags_plot)
        axes[1].set_title("Throughput (Tokens/s, Higher=Better)")
        axes[1].set_ylabel("Tokens/s")
        axes[1].legend()
        for i, v in enumerate(c16_plot):
            axes[1].text(i + w/2, v + 10, f"{int(v)}", ha="center", fontsize=9)

        axes[2].bar(tags_plot, acc_plot, color=colors[:len(tags_plot)])
        axes[2].set_ylim(0, 105)
        axes[2].set_title("Math Accuracy (%, Higher=Better)")
        axes[2].set_ylabel("Accuracy (%)")
        for i, v in enumerate(acc_plot):
            axes[2].text(i, v + 1.5, f"{v}%", ha="center", fontweight="bold")

        plt.suptitle("Phase 2: Qwen2.5-7B Quantization Trade-off on NVIDIA A10 (vLLM)", fontsize=13)
        plt.tight_layout()
        plt.savefig(CHART_FILE, dpi=150)
        print(f"对比图表已保存至: {CHART_FILE}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", type=str)
    parser.add_argument("--model-path", type=str)
    parser.add_argument("--log-file", type=str)
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()

    if args.summarize:
        summarize()
    else:
        asyncio.run(evaluate_model(args.tag, args.model_path, args.log_file))
