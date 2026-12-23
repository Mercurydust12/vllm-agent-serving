#!/usr/bin/env bash
set -e

MODEL_PATH="/mnt/workspace/models/Qwen2.5-7B-Instruct-AWQ"
VLLM_PY="/mnt/workspace/venvs/env_vllm/bin/python"
VLLM_BIN="/mnt/workspace/venvs/env_vllm/bin/vllm"
UVICORN_BIN="/mnt/workspace/venvs/env_vllm/bin/uvicorn"

LOG_DIR="/mnt/workspace/vllm-agent-serving/reports/logs"
mkdir -p "$LOG_DIR"

cleanup_all() {
  pkill -f "uvicorn gateway.app:app" 2>/dev/null || true
  pkill -f "vllm serve" 2>/dev/null || true
  pkill -f "VLLM::EngineCore" 2>/dev/null || true
  sleep 3
  pkill -9 -f "uvicorn gateway.app:app" 2>/dev/null || true
  pkill -9 -f "vllm serve" 2>/dev/null || true
  pkill -9 -f "VLLM::EngineCore" 2>/dev/null || true
  sleep 2
}
trap cleanup_all EXIT

wait_url() {
  local name="$1"
  local url="$2"
  local pid="$3"
  local log_file="$4"
  for i in $(seq 1 90); do
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "[ERROR] ${name} 进程异常退出，最后 35 行日志："
      tail -n 35 "$log_file"
      exit 1
    fi
    if curl -sf "$url" > /dev/null; then
      echo ">>> ${name} 已就绪 (耗时约 $((i*2))s)"
      return 0
    fi
    sleep 2
  done
  echo "[ERROR] ${name} 启动超时，最后 35 行日志："
  tail -n 35 "$log_file"
  exit 1
}

cleanup_all

# 1. 启动副本 1 (port 8001, 独占 40% 显存)
echo "============================================================"
echo ">>> [1/3] 正在启动 vLLM Worker-1 (port 8001, mem=0.40)..."
echo "============================================================"
LOG_W1="$LOG_DIR/phase5_worker1.log"
VLLM_USE_MODELSCOPE=False "$VLLM_BIN" serve "$MODEL_PATH" \
  --served-model-name eval-model \
  --host 127.0.0.1 \
  --port 8001 \
  --max-model-len 4096 \
  --gpu-memory-utilization 0.40 \
  --max-num-seqs 24 \
  --enable-prefix-caching \
  > "$LOG_W1" 2>&1 &
wait_url "Worker-1(8001)" "http://127.0.0.1:8001/health" "$!" "$LOG_W1"

# 2. 启动副本 2 (port 8002, 独占 40% 显存；等副本 1 稳态后再拉起，彻底防启动期峰值 OOM)
echo "============================================================"
echo ">>> [2/3] 正在启动 vLLM Worker-2 (port 8002, mem=0.40)..."
echo "============================================================"
LOG_W2="$LOG_DIR/phase5_worker2.log"
VLLM_USE_MODELSCOPE=False "$VLLM_BIN" serve "$MODEL_PATH" \
  --served-model-name eval-model \
  --host 127.0.0.1 \
  --port 8002 \
  --max-model-len 4096 \
  --gpu-memory-utilization 0.40 \
  --max-num-seqs 24 \
  --enable-prefix-caching \
  > "$LOG_W2" 2>&1 &
wait_url "Worker-2(8002)" "http://127.0.0.1:8002/health" "$!" "$LOG_W2"

# 3. 启动企业级 FastAPI 智能网关 (port 8080)
echo "============================================================"
echo ">>> [3/3] 正在启动 FastAPI Prefix-Aware Gateway (port 8080)..."
echo "============================================================"
LOG_GW="$LOG_DIR/phase5_gateway.log"
cd /mnt/workspace/vllm-agent-serving
BACKEND_URLS="http://127.0.0.1:8001,http://127.0.0.1:8002" \
  "$UVICORN_BIN" gateway.app:app --host 127.0.0.1 --port 8080 \
  > "$LOG_GW" 2>&1 &
wait_url "FastAPI-Gateway(8080)" "http://127.0.0.1:8080/healthz" "$!" "$LOG_GW"

# 稍等 2 秒让网关完成首次后端 /metrics 巡检
sleep 2

# 4. 运行企业治理自检 + 路由 A/B 对比压测 + 绘制学术四联图
"$VLLM_PY" /mnt/workspace/vllm-agent-serving/benchmark/eval_phase5_gateway.py --worker1-log "$LOG_W1"
"$VLLM_PY" /mnt/workspace/vllm-agent-serving/benchmark/plot_phase5_academic.py
