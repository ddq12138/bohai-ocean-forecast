#!/usr/bin/env bash
# 一键启动本地 LLM 栈（vLLM + bohai 服务）。只需在开机后跑一次。
set -u
CUDA_VISIBLE_DEVICES=0 nohup /home/g/miniconda3/envs/vllm/bin/vllm serve \
  /media/g/新加卷/models/Qwen2.5-7B-AWQ --port 8000 \
  --max-model-len 8192 --gpu-memory-utilization 0.60 \
  --served-model-name Qwen2.5-7B-AWQ --quantization awq \
  --enable-auto-tool-choice --tool-call-parser hermes --disable-log-requests \
  >> /home/g/yr/llm/vllm-tools.log 2>&1 &
echo "等待 vLLM..."; for i in $(seq 1 80); do curl -s --max-time 3 http://127.0.0.1:8000/v1/models 2>/dev/null | grep -q Qwen2.5 && break; sleep 3; done
cd /home/g/yr/bohai-ocean-forecast/forecast_system
LLM_PROVIDER=custom LLM_BASE_URL=http://127.0.0.1:8000/v1 \
LLM_MODEL=Qwen2.5-7B-AWQ LLM_API_KEY=EMPTY \
nohup /home/g/yr/venv/bin/python -m uvicorn service.api:app --host 0.0.0.0 --port 8080 \
  --log-level warning >> /home/g/yr/bohai-api.log 2>&1 &
echo "等待 bohai 服务..."; for i in $(seq 1 30); do curl -s --max-time 2 http://127.0.0.1:8080/health >/dev/null 2>&1 && break; sleep 2; done
echo "✅ 就绪：vLLM :8000  |  bohai :8080"
