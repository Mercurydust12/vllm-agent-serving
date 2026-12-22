#!/usr/bin/env bash
set -e

MODEL_PATH="/mnt/workspace/models/Qwen2.5-7B-Instruct-AWQ"
REPORT_FILE="/mnt/workspace/vllm-agent-serving/reports/phase3_engines.json"
VLLM_PY="/mnt/workspace/venvs/env_vllm/bin/python"
VLLM_BIN="/mnt/workspace/venvs/env_vllm/bin/vllm"
SGLANG_PY="/mnt/workspace/venvs/env_sglang/bin/python"

mkdir -p /mnt/workspace/vllm-agent-serving/reports/logs

cleanup_all() {
  pkill -f "vllm serve" 2>/dev/null || true
  pkill -f "VLLM::EngineCore" 2>/dev/null || true
  pkill -f "sglang.launch_server" 2>/dev/null || true
  pkill -f "sglang::" 2>/dev/null || true
  sleep 3
  pkill -9 -f "vllm serve" 2>/dev/null || true
  pkill -9 -f "VLLM::EngineCore" 2>/dev/null || true
  pkill -9 -f "sglang.launch_server" 2>/dev/null || true
  pkill -9 -f "sglang::" 2>/dev/null || true
  sleep 2
}

is_done() {
  local tag="$1"
  [ -f "$REPORT_FILE" ] && REPORT_FILE="$REPORT_FILE" TAG="$tag" "$VLLM_PY" -c \
    'import json, os, sys; d = json.load(open(os.environ["REPORT_FILE"], encoding="utf-8")); sys.exit(0 if os.environ["TAG"] in d else 1)' \
    2>/dev/null
}

wait_ready() {
  local name="$1"
  local pid="$2"
  local log_file="$3"
  for i in $(seq 1 180); do
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "[ERROR] ${name} 进程异常退出，最后 40 行日志如下："
      tail -n 40 "$log_file"
      exit 1
    fi
    if curl -sf http://127.0.0.1:8000/v1/models > /dev/null; then
      echo ">>> ${name} 服务已就绪 (耗时约 $((i*2))s)，开始评测..."
      return 0
    fi
    sleep 2
  done
  echo "[ERROR] ${name} 启动超时，最后 40 行日志如下："
  tail -n 40 "$log_file"
  cleanup_all
  exit 1
}

# =====================================================================
# 1. 评测 vLLM V1
# =====================================================================
if is_done "vLLM-V1"; then
  echo ">>> [跳过] vLLM-V1 已完成阶段三评测。"
else
  echo "============================================================"
  echo ">>> 正在启动 vLLM V1 (AWQ, max_len=8192, Prefix Caching ON)..."
  echo "============================================================"
  cleanup_all
  LOG_VLLM="/mnt/workspace/vllm-agent-serving/reports/logs/phase3_vllm.log"
  VLLM_USE_MODELSCOPE=False "$VLLM_BIN" serve "$MODEL_PATH" \
    --served-model-name eval-model \
    --host 127.0.0.1 \
    --port 8000 \
    --max-model-len 8192 \
    --gpu-memory-utilization 0.85 \
    --max-num-batched-tokens 4096 \
    --enable-prefix-caching \
    > "$LOG_VLLM" 2>&1 &
  wait_ready "vLLM-V1" "$!" "$LOG_VLLM"

  "$VLLM_PY" /mnt/workspace/vllm-agent-serving/benchmark/eval_phase3_engines.py --engine "vLLM-V1"
  cleanup_all
fi

# =====================================================================
# 2. 评测 SGLang (RadixAttention)
# =====================================================================
if is_done "SGLang"; then
  echo ">>> [跳过] SGLang 已完成阶段三评测。"
else
  echo "============================================================"
  echo ">>> 正在启动 SGLang (AWQ, max_len=8192, RadixAttention ON)..."
  echo "============================================================"
  cleanup_all
  LOG_SGL="/mnt/workspace/vllm-agent-serving/reports/logs/phase3_sglang.log"
  SGLANG_USE_MODELSCOPE=False "$SGLANG_PY" -m sglang.launch_server \
    --model-path "$MODEL_PATH" \
    --served-model-name eval-model \
    --host 127.0.0.1 \
    --port 8000 \
    --context-length 8192 \
    --mem-fraction-static 0.85 \
    --chunked-prefill-size 4096 \
    --disable-prefill-cuda-graph \
    --disable-flashinfer-autotune \
    --enable-metrics \
    > "$LOG_SGL" 2>&1 &
  wait_ready "SGLang" "$!" "$LOG_SGL"

  "$VLLM_PY" /mnt/workspace/vllm-agent-serving/benchmark/eval_phase3_engines.py --engine "SGLang"
  cleanup_all
fi

"$VLLM_PY" /mnt/workspace/vllm-agent-serving/benchmark/eval_phase3_engines.py --summarize
"$VLLM_PY" /mnt/workspace/vllm-agent-serving/benchmark/plot_phase3_academic.py
