#!/usr/bin/env bash
set -e

source /mnt/workspace/venvs/env_vllm/bin/activate
export VLLM_USE_MODELSCOPE=False
mkdir -p /mnt/workspace/vllm-agent-serving/reports/logs

REPORT_FILE="/mnt/workspace/vllm-agent-serving/reports/phase2_quantization.json"

MODELS=(
  "vLLM-BF16|/mnt/workspace/models/Qwen2.5-7B-Instruct"
  "vLLM-GPTQ-Int8|/mnt/workspace/models/Qwen2.5-7B-Instruct-GPTQ-Int8"
  "vLLM-GPTQ-Int4|/mnt/workspace/models/Qwen2.5-7B-Instruct-GPTQ-Int4"
  "vLLM-AWQ-Int4|/mnt/workspace/models/Qwen2.5-7B-Instruct-AWQ"
)

cleanup_vllm() {
  pkill -f "vllm serve" 2>/dev/null || true
  pkill -f "VLLM::EngineCore" 2>/dev/null || true
  sleep 3
  pkill -9 -f "vllm serve" 2>/dev/null || true
  pkill -9 -f "VLLM::EngineCore" 2>/dev/null || true
  sleep 2
}

for item in "${MODELS[@]}"; do
  IFS='|' read -r TAG MODEL_PATH <<< "$item"
  LOG_FILE="/mnt/workspace/vllm-agent-serving/reports/logs/${TAG}.log"

  # 断点续跑：已在 JSON 中完成评测的模型直接跳过
  if [ -f "$REPORT_FILE" ] && REPORT_FILE="$REPORT_FILE" TAG="$TAG" python -c \
    'import json, os, sys; d = json.load(open(os.environ["REPORT_FILE"], encoding="utf-8")); sys.exit(0 if os.environ["TAG"] in d else 1)' \
    2>/dev/null; then
    echo ">>> [跳过] ${TAG} 已完成评测，直接继续下一个模型。"
    continue
  fi

  echo "============================================================"
  echo ">>> 正在启动 ${TAG} (${MODEL_PATH})..."
  echo "============================================================"
  cleanup_vllm

  vllm serve "$MODEL_PATH" \
    --served-model-name eval-model \
    --host 127.0.0.1 \
    --port 8000 \
    --max-model-len 4096 \
    --gpu-memory-utilization 0.85 \
    > "$LOG_FILE" 2>&1 &
  SERVER_PID=$!

  READY=0
  for i in $(seq 1 90); do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      echo "[ERROR] ${TAG} 启动进程异常退出，最后 30 行日志如下："
      tail -n 30 "$LOG_FILE"
      exit 1
    fi
    if curl -sf http://127.0.0.1:8000/health > /dev/null; then
      READY=1
      echo ">>> ${TAG} 服务已就绪 (耗时约 $((i*2))s)，开始三维评测..."
      break
    fi
    sleep 2
  done

  if [ "$READY" -ne 1 ]; then
    echo "[ERROR] ${TAG} 启动超时，最后 30 行日志如下："
    tail -n 30 "$LOG_FILE"
    cleanup_vllm
    exit 1
  fi

  python /mnt/workspace/vllm-agent-serving/benchmark/eval_quantization.py \
    --tag "$TAG" \
    --model-path "$MODEL_PATH" \
    --log-file "$LOG_FILE"

  cleanup_vllm
done

python /mnt/workspace/vllm-agent-serving/benchmark/eval_quantization.py --summarize
