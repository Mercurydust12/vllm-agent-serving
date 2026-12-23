#!/usr/bin/env bash
set -e

MODEL_PATH="/mnt/workspace/models/Qwen2.5-7B-Instruct-AWQ"
VLLM_PY="/mnt/workspace/venvs/env_vllm/bin/python"
VLLM_BIN="/mnt/workspace/venvs/env_vllm/bin/vllm"
REPORT_FILE="/mnt/workspace/vllm-agent-serving/reports/phase4_preemption.json"

mkdir -p /mnt/workspace/vllm-agent-serving/reports/logs

cleanup_vllm() {
  pkill -f "vllm serve" 2>/dev/null || true
  pkill -f "VLLM::EngineCore" 2>/dev/null || true
  sleep 3
  pkill -9 -f "vllm serve" 2>/dev/null || true
  pkill -9 -f "VLLM::EngineCore" 2>/dev/null || true
  sleep 2
}

wait_ready() {
  local name="$1"
  local pid="$2"
  local log_file="$3"
  for i in $(seq 1 90); do
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "[ERROR] ${name} 启动失败，最后 35 行日志："
      tail -n 35 "$log_file"
      exit 1
    fi
    if curl -sf http://127.0.0.1:8000/health > /dev/null; then
      echo ">>> ${name} 已就绪 (耗时约 $((i*2))s)"
      return 0
    fi
    sleep 2
  done
  echo "[ERROR] ${name} 启动超时，最后 35 行日志："
  tail -n 35 "$log_file"
  cleanup_vllm
  exit 1
}

# 1. 对照组：故障态（高并发放行 seqs=128 + 大块 Prefill batched_tokens=8192）
echo "============================================================"
echo ">>> [1/2] 启动故障态对照组 (chaos_baseline: seqs=128, chunk=8192)..."
echo "============================================================"
cleanup_vllm
LOG_CHAOS="/mnt/workspace/vllm-agent-serving/reports/logs/phase4_chaos.log"
VLLM_USE_MODELSCOPE=False "$VLLM_BIN" serve "$MODEL_PATH" \
  --served-model-name eval-model \
  --host 127.0.0.1 \
  --port 8000 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.42 \
  --max-num-seqs 128 \
  --max-num-batched-tokens 8192 \
  > "$LOG_CHAOS" 2>&1 &
wait_ready "chaos_baseline" "$!" "$LOG_CHAOS"

"$VLLM_PY" /mnt/workspace/vllm-agent-serving/benchmark/eval_phase4_preemption.py \
  --tag "chaos_baseline" --log-file "$LOG_CHAOS"
cleanup_vllm

# 2. 调优组：修复态（准入限流 seqs=20 + 细粒度 Chunked Prefill batched_tokens=512）
echo "============================================================"
echo ">>> [2/2] 启动调优修复组 (tuned_chunked: seqs=20, chunk=512)..."
echo "============================================================"
LOG_TUNED="/mnt/workspace/vllm-agent-serving/reports/logs/phase4_tuned.log"
VLLM_USE_MODELSCOPE=False "$VLLM_BIN" serve "$MODEL_PATH" \
  --served-model-name eval-model \
  --host 127.0.0.1 \
  --port 8000 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.42 \
  --max-num-seqs 20 \
  --max-num-batched-tokens 512 \
  > "$LOG_TUNED" 2>&1 &
wait_ready "tuned_chunked" "$!" "$LOG_TUNED"

"$VLLM_PY" /mnt/workspace/vllm-agent-serving/benchmark/eval_phase4_preemption.py \
  --tag "tuned_chunked" --log-file "$LOG_TUNED"
cleanup_vllm

# 3. 输出对比汇总表并绘制学术四联诊断图
"$VLLM_PY" /mnt/workspace/vllm-agent-serving/benchmark/eval_phase4_preemption.py --summarize
"$VLLM_PY" /mnt/workspace/vllm-agent-serving/benchmark/plot_phase4_academic.py
