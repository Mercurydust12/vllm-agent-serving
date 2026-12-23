import argparse
import asyncio
import json
import time
import httpx


async def probe_eas(endpoint: str, token: str, model: str):
    url = endpoint.rstrip("/") + "/v1/chat/completions"
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    sys_prompt = "You are a production SRE assistant. " + ("Policy rule verified. " * 250)

    async with httpx.AsyncClient(timeout=120.0) as client:
        for turn in [1, 2, 3]:
            payload = {
                "model": model,
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": f"Turn {turn}: Explain Prefix Caching in one sentence."},
                ],
                "max_tokens": 64,
                "temperature": 0.0,
                "stream": True,
            }
            t0 = time.perf_counter()
            first_t = None
            chunks = 0
            async with client.stream("POST", url, headers=headers, json=payload) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    data_str = line[6:].strip()
                    if data_str == "[DONE]":
                        break
                    obj = json.loads(data_str)
                    if (obj.get("choices") or [{}])[0].get("delta", {}).get("content"):
                        chunks += 1
                        if first_t is None:
                            first_t = time.perf_counter()
            end_t = time.perf_counter()
            ttft = ((first_t or end_t) - t0) * 1000.0
            tpot = ((end_t - (first_t or end_t)) / max(chunks - 1, 1)) * 1000.0
            print(f"[PAI-EAS Turn {turn}] HTTP 200 | TTFT={ttft:.1f}ms | TPOT={tpot:.1f}ms | Chunks={chunks}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--endpoint", required=True, help="PAI-EAS 公网或 VPC 调用地址（不含 /v1）")
    p.add_argument("--token", required=True, help="PAI-EAS 服务 Token")
    p.add_argument("--model", required=True, help="通过 /v1/models 查到的模型名")
    args = p.parse_args()
    asyncio.run(probe_eas(args.endpoint, args.token, args.model))
