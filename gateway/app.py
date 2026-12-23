import asyncio
import hashlib
import json
import os
import re
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field

import httpx
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, generate_latest

# =========================================================================
# 1. 网关配置（支持环境变量覆盖，便于阶段六 Docker / PAI-EAS 复用）
# =========================================================================
BACKEND_URLS = [
    u.strip().rstrip("/")
    for u in os.getenv("BACKEND_URLS", "http://127.0.0.1:8001,http://127.0.0.1:8002").split(",")
    if u.strip()
]
DEFAULT_STRATEGY = os.getenv("ROUTING_STRATEGY", "prefix_aware")
OVERLOAD_WAITING_THRESHOLD = int(os.getenv("OVERLOAD_WAITING_THRESHOLD", "24"))
OVERLOAD_KV_THRESHOLD = float(os.getenv("OVERLOAD_KV_THRESHOLD", "92.0"))
CB_FAILURE_THRESHOLD = int(os.getenv("CB_FAILURE_THRESHOLD", "3"))
CB_RECOVERY_SECONDS = float(os.getenv("CB_RECOVERY_SECONDS", "15.0"))

# 预设 API Keys 与对应令牌桶配额（capacity, refill_per_sec）
API_KEY_QUOTAS = {
    "sk-prod-agent-2026": (200.0, 100.0),   # 压测与生产主 Key
    "sk-limited-demo": (3.0, 0.2),          # 限流测试专用 Key（突发仅 3 次，触发 429）
}

# =========================================================================
# 2. 网关侧 Prometheus 指标
# =========================================================================
GW_REQUESTS = Counter(
    "gateway_requests_total",
    "Total gateway inference requests",
    ["strategy", "backend", "status"],
)
GW_AUTH_REJECTS = Counter("gateway_auth_rejections_total", "Total 401 auth rejections")
GW_RATELIMIT_REJECTS = Counter("gateway_ratelimit_rejections_total", "Total 429 rate-limit rejections")
GW_FAILOVERS = Counter("gateway_failovers_total", "Total circuit-breaker or overload failovers", ["reason"])
GW_BACKEND_KV = Gauge("gateway_backend_kv_cache_pct", "Observed backend KV cache usage %", ["backend"])
GW_BACKEND_HEALTHY = Gauge("gateway_backend_healthy", "Backend health status (1=up, 0=down)", ["backend"])


@dataclass
class TokenBucket:
    capacity: float
    refill_rate: float
    tokens: float = field(init=False)
    last_ts: float = field(default_factory=time.monotonic)

    def __post_init__(self):
        self.tokens = self.capacity

    def allow(self, cost: float = 1.0) -> bool:
        now = time.monotonic()
        elapsed = now - self.last_ts
        self.last_ts = now
        self.tokens = min(self.capacity, self.tokens + elapsed * self.refill_rate)
        if self.tokens >= cost:
            self.tokens -= cost
            return True
        return False


@dataclass
class BackendState:
    url: str
    name: str
    healthy: bool = True
    running: int = 0
    waiting: int = 0
    kv_cache_pct: float = 0.0
    consecutive_failures: int = 0
    circuit_open_until: float = 0.0
    routed_requests: int = 0

    def is_available(self) -> bool:
        now = time.monotonic()
        if now < self.circuit_open_until:
            return False
        return self.healthy

    def is_overloaded(self) -> bool:
        return (
            self.waiting >= OVERLOAD_WAITING_THRESHOLD
            or self.kv_cache_pct >= OVERLOAD_KV_THRESHOLD
        )

    def record_success(self):
        self.consecutive_failures = 0
        self.circuit_open_until = 0.0

    def record_failure(self):
        self.consecutive_failures += 1
        if self.consecutive_failures >= CB_FAILURE_THRESHOLD:
            self.circuit_open_until = time.monotonic() + CB_RECOVERY_SECONDS


class GatewayRuntime:
    def __init__(self, urls: list[str]):
        self.backends = [
            BackendState(url=u, name=f"worker-{idx + 1}({u.split(':')[-1]})")
            for idx, u in enumerate(urls)
        ]
        self.buckets = {
            k: TokenBucket(cap, rate) for k, (cap, rate) in API_KEY_QUOTAS.items()
        }
        self._rr_cursor = 0
        self._rr_lock = asyncio.Lock()
        self.client: httpx.AsyncClient | None = None
        self._poll_task: asyncio.Task | None = None

    async def start(self):
        limits = httpx.Limits(max_connections=300, max_keepalive_connections=150)
        self.client = httpx.AsyncClient(timeout=httpx.Timeout(180.0, connect=5.0), limits=limits)
        self._poll_task = asyncio.create_task(self._poll_backends_loop())

    async def stop(self):
        if self._poll_task:
            self._poll_task.cancel()
            try:
                await self._poll_task
            except asyncio.CancelledError:
                pass
        if self.client:
            await self.client.aclose()

    async def _poll_backends_loop(self):
        """每 0.5s 异步巡检各 vLLM 副本的 /metrics，实时维护健康度与负载水位。"""
        while True:
            for b in self.backends:
                try:
                    resp = await self.client.get(f"{b.url}/metrics", timeout=2.0)
                    if resp.status_code == 200:
                        b.healthy = True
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
                        kv = raw.get("vllm:kv_cache_usage_perc", raw.get("vllm:gpu_cache_usage_perc", 0.0))
                        b.kv_cache_pct = round(kv * 100.0 if kv <= 1.05 else kv, 2)
                        b.running = int(round(raw.get("vllm:num_requests_running", 0.0)))
                        b.waiting = int(round(raw.get("vllm:num_requests_waiting", 0.0)))
                    else:
                        b.healthy = False
                except Exception:
                    b.healthy = False
                GW_BACKEND_KV.labels(backend=b.name).set(b.kv_cache_pct)
                GW_BACKEND_HEALTHY.labels(backend=b.name).set(1.0 if b.is_available() else 0.0)
            await asyncio.sleep(0.5)

    @staticmethod
    def extract_prefix_key(body: dict) -> str:
        """提取稳定的对话前缀指纹（优先取 System Prompt，保证同租户/多轮会话命中同一副本）。"""
        messages = body.get("messages") or []
        if messages:
            sys_parts = [str(m.get("content", "")) for m in messages if m.get("role") == "system"]
            if sys_parts:
                raw_prefix = "\n".join(sys_parts)[:2048]
            else:
                raw_prefix = str(messages[0].get("content", ""))[:2048]
            return hashlib.blake2b(raw_prefix.encode("utf-8"), digest_size=16).hexdigest()
        prompt = str(body.get("prompt", ""))[:2048]
        return hashlib.blake2b(prompt.encode("utf-8"), digest_size=16).hexdigest()

    @staticmethod
    def _rendezvous_order(prefix_key: str, candidates: list[BackendState]) -> list[BackendState]:
        """最高随机权重哈希（Rendezvous / HRW Hashing）：节点扩缩容或宕机时最小化缓存失效。"""
        scored = []
        for b in candidates:
            h = hashlib.blake2b(f"{prefix_key}::{b.url}".encode("utf-8"), digest_size=8).digest()
            score = int.from_bytes(h, "big")
            scored.append((score, b))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [b for _, b in scored]

    async def select_backends(self, strategy: str, body: dict) -> tuple[list[BackendState], str]:
        available = [b for b in self.backends if b.is_available()]
        if not available:
            # 全部处于熔断或离线时，尝试兜底放行所有节点做探测
            available = list(self.backends)

        if strategy == "round_robin":
            async with self._rr_lock:
                idx = self._rr_cursor % len(available)
                self._rr_cursor += 1
            ordered = available[idx:] + available[:idx]
            return ordered, "round_robin"

        # 默认 prefix_aware：Rendezvous 一致性哈希 + 过载背压兜底
        prefix_key = self.extract_prefix_key(body)
        hrw_ordered = self._rendezvous_order(prefix_key, available)
        primary = hrw_ordered[0]
        if primary.is_overloaded() and len(hrw_ordered) > 1:
            non_overloaded = [b for b in hrw_ordered[1:] if not b.is_overloaded()]
            if non_overloaded:
                non_overloaded.sort(key=lambda b: (b.waiting, b.kv_cache_pct))
                GW_FAILOVERS.labels(reason="overload_shedding").inc()
                return non_overloaded + [primary], "prefix_aware_shed"
        return hrw_ordered, "prefix_aware"


runtime = GatewayRuntime(BACKEND_URLS)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    await runtime.start()
    yield
    await runtime.stop()


app = FastAPI(title="Enterprise vLLM Prefix-Aware Gateway", version="1.0.0", lifespan=lifespan)


def authenticate_and_limit(authorization: str | None, x_api_key: str | None):
    key = x_api_key
    if not key and authorization and authorization.lower().startswith("bearer "):
        key = authorization[7:].strip()
    if not key or key not in runtime.buckets:
        GW_AUTH_REJECTS.inc()
        raise HTTPException(status_code=401, detail="Invalid or missing API Key")
    if not runtime.buckets[key].allow():
        GW_RATELIMIT_REJECTS.inc()
        raise HTTPException(status_code=429, detail="Rate limit exceeded (Token Bucket)")
    return key


@app.get("/healthz")
async def healthz():
    up = sum(1 for b in runtime.backends if b.is_available())
    return {
        "status": "ok" if up > 0 else "degraded",
        "healthy_backends": up,
        "total_backends": len(runtime.backends),
    }


@app.get("/admin/backends")
async def admin_backends():
    return {
        "default_strategy": DEFAULT_STRATEGY,
        "backends": [
            {
                "name": b.name,
                "url": b.url,
                "available": b.is_available(),
                "healthy": b.healthy,
                "running": b.running,
                "waiting": b.waiting,
                "kv_cache_pct": b.kv_cache_pct,
                "consecutive_failures": b.consecutive_failures,
                "routed_requests": b.routed_requests,
            }
            for b in runtime.backends
        ],
    }


@app.get("/metrics")
async def gateway_metrics():
    return PlainTextResponse(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/v1/chat/completions")
async def proxy_chat_completions(
    request: Request,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None),
    x_routing_strategy: str | None = Header(default=None),
):
    authenticate_and_limit(authorization, x_api_key)
    body = await request.json()
    strategy = (x_routing_strategy or DEFAULT_STRATEGY).strip().lower()
    is_stream = bool(body.get("stream", False))

    candidates, effective_mode = await runtime.select_backends(strategy, body)
    last_err = None

    for attempt, backend in enumerate(candidates):
        if attempt > 0:
            GW_FAILOVERS.labels(reason="circuit_retry").inc()
        target_url = f"{backend.url}/v1/chat/completions"
        try:
            if is_stream:
                req = runtime.client.build_request("POST", target_url, json=body)
                upstream_resp = await runtime.client.send(req, stream=True)
                if upstream_resp.status_code >= 500:
                    err_txt = (await upstream_resp.aread()).decode("utf-8", errors="ignore")
                    await upstream_resp.aclose()
                    backend.record_failure()
                    last_err = f"{backend.name} returned {upstream_resp.status_code}: {err_txt[:120]}"
                    continue

                backend.record_success()
                backend.routed_requests += 1
                GW_REQUESTS.labels(strategy=effective_mode, backend=backend.name, status=str(upstream_resp.status_code)).inc()

                async def sse_passthrough():
                    try:
                        async for chunk in upstream_resp.aiter_bytes():
                            yield chunk
                    finally:
                        await upstream_resp.aclose()

                return StreamingResponse(
                    sse_passthrough(),
                    status_code=upstream_resp.status_code,
                    media_type="text/event-stream",
                    headers={
                        "X-Routed-Backend": backend.name,
                        "X-Routing-Strategy": effective_mode,
                        "Cache-Control": "no-cache",
                    },
                )
            else:
                upstream_resp = await runtime.client.post(target_url, json=body)
                if upstream_resp.status_code >= 500:
                    backend.record_failure()
                    last_err = f"{backend.name} returned {upstream_resp.status_code}"
                    continue
                backend.record_success()
                backend.routed_requests += 1
                GW_REQUESTS.labels(strategy=effective_mode, backend=backend.name, status=str(upstream_resp.status_code)).inc()
                return JSONResponse(
                    content=upstream_resp.json(),
                    status_code=upstream_resp.status_code,
                    headers={
                        "X-Routed-Backend": backend.name,
                        "X-Routing-Strategy": effective_mode,
                    },
                )
        except Exception as e:
            backend.record_failure()
            last_err = f"{backend.name} exception: {e}"
            continue

    GW_REQUESTS.labels(strategy=effective_mode, backend="none", status="503").inc()
    raise HTTPException(status_code=503, detail=f"All vLLM backends unavailable. Last error: {last_err}")
