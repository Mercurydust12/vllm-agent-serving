import json
import os
import time
import threading
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

MODEL_PATH = "/mnt/workspace/models/Qwen2.5-7B-Instruct"
REPORT_PATH = "/mnt/workspace/vllm-agent-serving/reports/phase1_baseline_hf.json"
MAX_NEW_TOKENS = 256

PROMPT = (
    "请详细解释大语言模型推理中的 KV Cache 原理，以及为什么在长上下文和高并发场景下，"
    "显存带宽和显存容量会成为推理瓶颈？请分点清晰阐述。"
)

def build_prompt(tokenizer, text: str) -> str:
    messages = [{"role": "user", "content": text}]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )

def load_model(model_path: str):
    # 兼容新旧版本 transformers 的 dtype 参数
    try:
        return AutoModelForCausalLM.from_pretrained(
            model_path, dtype=torch.bfloat16, device_map="auto"
        )
    except TypeError:
        return AutoModelForCausalLM.from_pretrained(
            model_path, torch_dtype=torch.bfloat16, device_map="auto"
        )

def main():
    print(f"正在加载模型: {MODEL_PATH} ...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    torch.cuda.reset_peak_memory_stats()
    t_load = time.perf_counter()
    model = load_model(MODEL_PATH)
    model.eval()
    load_time = time.perf_counter() - t_load
    base_vram = torch.cuda.memory_allocated() / (1024 ** 3)
    print(f"加载完成 | 耗时: {load_time:.2f}s | 静态权重显存: {base_vram:.2f} GB\n")

    formatted = build_prompt(tokenizer, PROMPT)

    # 1. Warmup（消除首次 CUDA Kernel 初始化抖动）
    print("正在执行 Warmup...")
    warm_inputs = tokenizer([formatted], return_tensors="pt").to(model.device)
    with torch.no_grad():
        _ = model.generate(**warm_inputs, max_new_tokens=16, do_sample=False)
    torch.cuda.synchronize()

    # 2. 单请求流式测试（精确统计 TTFT / TPOT）
    streamer = TextIteratorStreamer(
        tokenizer, skip_prompt=True, skip_special_tokens=True
    )
    inputs = tokenizer([formatted], return_tensors="pt").to(model.device)
    input_tokens = inputs["input_ids"].shape[1]

    gen_error = []
    def run_generate():
        try:
            with torch.no_grad():
                model.generate(
                    **inputs,
                    max_new_tokens=MAX_NEW_TOKENS,
                    do_sample=False,
                    streamer=streamer,
                )
        except Exception as e:
            gen_error.append(e)
            streamer.end()

    torch.cuda.reset_peak_memory_stats()
    start_time = time.perf_counter()
    thread = threading.Thread(target=run_generate)
    thread.start()

    first_token_time = None
    chunks = []
    for text_chunk in streamer:
        if text_chunk and first_token_time is None:
            first_token_time = time.perf_counter()
        chunks.append(text_chunk)

    thread.join()
    end_time = time.perf_counter()
    if gen_error:
        raise gen_error[0]

    full_output = "".join(chunks)
    out_tokens = len(tokenizer.encode(full_output, add_special_tokens=False))
    ttft_s = (first_token_time - start_time) if first_token_time else (end_time - start_time)
    total_s = end_time - start_time
    tpot_ms = ((total_s - ttft_s) / max(out_tokens - 1, 1)) * 1000
    single_tps = out_tokens / total_s
    single_peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 3)

    print("\n=== [基线 1] 原生 Transformers 单请求流式指标 ===")
    print(f"输入 / 输出 Token : {input_tokens} / {out_tokens}")
    print(f"TTFT (首字延迟)   : {ttft_s * 1000:.2f} ms")
    print(f"TPOT (平均每字)   : {tpot_ms:.2f} ms/token")
    print(f"单请求吞吐量      : {single_tps:.2f} tokens/s")
    print(f"单请求总耗时      : {total_s:.2f} s")
    print(f"峰值显存占用      : {single_peak_vram:.2f} GB\n")

    # 3. 静态 Batch 并发测试
    print("=== [基线 2] 原生 Transformers 静态 Batch 测试 ===")
    batch_results = []
    for bs in [1, 4, 8]:
        prompts = [formatted] * bs
        batch_inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
        in_len = batch_inputs["input_ids"].shape[1]

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            outputs = model.generate(
                **batch_inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False
            )
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0

        gen_per_req = outputs.shape[1] - in_len
        total_new_tokens = gen_per_req * bs
        agg_tps = total_new_tokens / elapsed
        qps = bs / elapsed
        bs_peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 3)

        print(
            f"Batch={bs:<2d} | 总耗时: {elapsed:6.2f}s | QPS: {qps:5.2f} | "
            f"总吞吐: {agg_tps:6.2f} tokens/s | 峰值显存: {bs_peak_vram:.2f} GB"
        )
        batch_results.append({
            "batch_size": bs,
            "elapsed_s": round(elapsed, 3),
            "qps": round(qps, 3),
            "total_tokens_per_s": round(agg_tps, 2),
            "peak_vram_gb": round(bs_peak_vram, 2),
        })

    # 保存结构化基线数据
    report = {
        "engine": "transformers_bf16",
        "model": "Qwen2.5-7B-Instruct",
        "gpu": torch.cuda.get_device_name(0),
        "load_time_s": round(load_time, 2),
        "static_vram_gb": round(base_vram, 2),
        "single_stream": {
            "input_tokens": input_tokens,
            "output_tokens": out_tokens,
            "ttft_ms": round(ttft_s * 1000, 2),
            "tpot_ms": round(tpot_ms, 2),
            "tokens_per_s": round(single_tps, 2),
            "total_s": round(total_s, 2),
            "peak_vram_gb": round(single_peak_vram, 2),
        },
        "static_batch": batch_results,
    }
    os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\n基线数据已落盘: {REPORT_PATH}")

if __name__ == "__main__":
    main()
