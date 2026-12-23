import asyncio
import csv
import os
import re
import time
import httpx


def parse_prometheus_text(text: str) -> dict[str, float]:
    """解析 Prometheus 文本格式，聚合同名指标（兼容 vLLM V0/V1 指标命名）。"""
    parsed: dict[str, float] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        metric_name = re.sub(r"\{.*?\}", "", parts[0])
        try:
            val = float(parts[-1])
        except ValueError:
            continue
        parsed[metric_name] = parsed.get(metric_name, 0.0) + val
    return parsed


def extract_core_metrics(raw: dict[str, float]) -> dict[str, float]:
    def first_match(candidates: list[str], default: float = 0.0) -> float:
        for k in candidates:
            if k in raw:
                return raw[k]
        return default

    kv_raw = first_match([
        "vllm:kv_cache_usage_perc",
        "vllm:gpu_cache_usage_perc",
    ])
    # vLLM 内部 _perc 指标实际为 0.0~1.0 比例值，统一换算为 0~100%
    kv_pct = kv_raw * 100.0 if kv_raw <= 1.05 else kv_raw

    running = first_match(["vllm:num_requests_running"])
    waiting = first_match(["vllm:num_requests_waiting"])
    preemptions = first_match([
        "vllm:num_preemptions_total",
        "vllm:num_preemptions",
    ])
    hits = first_match([
        "vllm:prefix_cache_hits_total",
        "vllm:prefix_cache_hits",
        "vllm:gpu_prefix_cache_hits_total",
    ])
    queries = first_match([
        "vllm:prefix_cache_queries_total",
        "vllm:prefix_cache_queries",
        "vllm:gpu_prefix_cache_queries_total",
    ])
    return {
        "kv_cache_pct": round(kv_pct, 2),
        "running": int(round(running)),
        "waiting": int(round(waiting)),
        "preemptions_total": int(round(preemptions)),
        "prefix_hits": hits,
        "prefix_queries": queries,
    }


class AsyncMetricsScraper:
    def __init__(self, metrics_url: str, csv_path: str, interval_s: float = 0.5):
        self.metrics_url = metrics_url
        self.csv_path = csv_path
        self.interval_s = interval_s
        self.records: list[dict] = []
        self._stop_event = asyncio.Event()
        self._task: asyncio.Task | None = None
        self._t0: float = 0.0
        self._base_preemptions: int | None = None

    async def _loop(self):
        async with httpx.AsyncClient(timeout=3.0) as client:
            while not self._stop_event.is_set():
                now = time.perf_counter()
                try:
                    resp = await client.get(self.metrics_url)
                    if resp.status_code == 200:
                        raw = parse_prometheus_text(resp.text)
                        m = extract_core_metrics(raw)
                        if self._base_preemptions is None:
                            self._base_preemptions = m["preemptions_total"]
                        self.records.append({
                            "elapsed_s": round(now - self._t0, 2),
                            "kv_cache_pct": m["kv_cache_pct"],
                            "running": m["running"],
                            "waiting": m["waiting"],
                            "preemptions_delta": m["preemptions_total"] - self._base_preemptions,
                        })
                except Exception:
                    pass
                try:
                    await asyncio.wait_for(self._stop_event.wait(), timeout=self.interval_s)
                except asyncio.TimeoutError:
                    pass

    def start(self):
        self._t0 = time.perf_counter()
        self._stop_event.clear()
        self._task = asyncio.create_task(self._loop())

    async def stop_and_save(self) -> list[dict]:
        self._stop_event.set()
        if self._task:
            await self._task
        os.makedirs(os.path.dirname(self.csv_path), exist_ok=True)
        fieldnames = ["elapsed_s", "kv_cache_pct", "running", "waiting", "preemptions_delta"]
        with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(self.records)
        return self.records
