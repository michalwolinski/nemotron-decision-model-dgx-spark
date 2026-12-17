#!/usr/bin/env bash
# Starts (or stops) the vLLM server for one checkpoint. Only touches the container it names itself.
#   serve.sh start nvfp4|bf16 [extra vllm flags]    serve.sh stop
set -euo pipefail
NAME=nd-vllm
ROOT="$HOME/nemotron-decision"
IMAGE=vllm/vllm-openai:nemotron-3.5-decision-8b
case "$1" in
  stop) docker rm -f $NAME >/dev/null 2>&1 || true; exit 0 ;;
  start)
    case "$2" in
      nvfp4) DIR=NVIDIA-Nemotron-3.5-Decision-8B-NVFP4; DT="" ;;
      bf16)  DIR=NVIDIA-Nemotron-3.5-Decision-8B-BF16;  DT="--dtype bfloat16" ;;
      *) echo "unknown checkpoint $2"; exit 1 ;;
    esac
    shift 2
    docker rm -f $NAME >/dev/null 2>&1 || true
    docker run -d --name $NAME --gpus all --shm-size=1g -p 127.0.0.1:8000:8000 -v "$ROOT/models/$DIR:/model:ro" \
      "$IMAGE" /model --served-model-name "$DIR" --host 0.0.0.0 --port 8000 --max-model-len 32768 --max-num-batched-tokens 32768 --gpu-memory-utilization 0.25 $DT "$@" >/dev/null
    for i in $(seq 1 120); do
      if [ -z "$(docker ps -q -f name=$NAME)" ]; then docker logs $NAME 2>&1 | grep -E 'ValueError|Error' | tail -3; echo 'container exited'; exit 1; fi
      if curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:8000/health 2>/dev/null | grep -q 200; then echo "up after $((i*5)) s"; exit 0; fi
      sleep 5
    done
    docker logs --tail 40 $NAME; exit 1 ;;
esac
