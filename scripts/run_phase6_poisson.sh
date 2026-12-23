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
  local name="$1" url="$2" pid="$3" log_file="$4"
  for i in $(seq 1 90); do
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "[ERROR] ${name} 异常退出："; tail -n 30 "$log_file"; exit 1
    fi
    if curl -sf "$url" > /dev/null; then
      echo ">>> ${name} 已就绪 (耗时约 $((i*2))s)"; return 0
    fi
    sleep 2
  done
  echo "[ERROR] ${name} 启动超时"; tail -n 30 "$log_file"; exit 1
}

cleanup_all

LOG_W1="$LOG_DIR/phase6_worker1.log"
VLLM_USE_MODELSCOPE=False "$VLLM_BIN" serve "$MODEL_PATH" \
  --served-model-name eval-model --host 127.0.0.1 --port 8001 \
  --max-model-len 4096 --gpu-memory-utilization 0.40 --max-num-seqs 24 \
  --enable-prefix-caching > "$LOG_W1" 2>&1 &
wait_url "Worker-1(8001)" "http://127.0.0.1:8001/health" "$!" "$LOG_W1"

LOG_W2="$LOG_DIR/phase6_worker2.log"
VLLM_USE_MODELSCOPE=False "$VLLM_BIN" serve "$MODEL_PATH" \
  --served-model-name eval-model --host 127.0.0.1 --port 8002 \
  --max-model-len 4096 --gpu-memory-utilization 0.40 --max-num-seqs 24 \
  --enable-prefix-caching > "$LOG_W2" 2>&1 &
wait_url "Worker-2(8002)" "http://127.0.0.1:8002/health" "$!" "$LOG_W2"

LOG_GW="$LOG_DIR/phase6_gateway.log"
cd /mnt/workspace/vllm-agent-serving
BACKEND_URLS="http://127.0.0.1:8001,http://127.0.0.1:8002" \
  "$UVICORN_BIN" gateway.app:app --host 127.0.0.1 --port 8080 > "$LOG_GW" 2>&1 &
wait_url "FastAPI-Gateway(8080)" "http://127.0.0.1:8080/healthz" "$!" "$LOG_GW"

sleep 2
"$VLLM_PY" /mnt/workspace/vllm-agent-serving/benchmark/eval_phase6_poisson.py --worker1-log "$LOG_W1"
"$VLLM_PY" /mnt/workspace/vllm-agent-serving/benchmark/plot_phase6_academic.py
