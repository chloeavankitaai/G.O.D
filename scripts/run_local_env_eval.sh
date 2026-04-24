#!/usr/bin/env bash
set -euo pipefail

IMAGE_NAME="validator-env"
DOCKERFILE="dockerfiles/validator-env.dockerfile"
LOG_FILE="/tmp/eval_gin_rummy.log"
HF_CACHE="/mnt/hf_cache"
SGLANG_LORA_CACHE="/tmp/sglang_lora"
GPU_ID="${GPU_ID:-0}"

# --- Parse flags ---
REBUILD=false
for arg in "$@"; do
  case $arg in
    --rebuild) REBUILD=true ;;
  esac
done

cd "$(dirname "$0")/.."

# --- Build image ---
if [[ "$REBUILD" == "true" ]] || ! docker image inspect "$IMAGE_NAME" &>/dev/null; then
  echo "==> Building $IMAGE_NAME..."
  docker build -f "$DOCKERFILE" -t "$IMAGE_NAME" .
else
  echo "==> Image $IMAGE_NAME already exists (use --rebuild to force rebuild)"
fi

# --- Clean up leftover eval containers ---
echo "==> Cleaning up any leftover eval containers..."
docker ps -a --format "{{.Names}}" | grep -E "\-sglang$|\-env\-[0-9]+$|\-env$" | xargs -r docker rm -f || true

# --- Run eval ---
echo "==> Starting evaluation (logs -> $LOG_FILE)"
echo "==> Watch logs with: tail -f $LOG_FILE"
echo ""

docker run --rm \
  --gpus "\"device=${GPU_ID}\"" \
  -e PYTHONUNBUFFERED=1 \
  -v /var/run/docker.sock:/var/run/docker.sock \
  -v "${HF_CACHE}:${HF_CACHE}" \
  -v "${SGLANG_LORA_CACHE}:${SGLANG_LORA_CACHE}" \
  -v "$(pwd):/app" \
  --network host \
  "$IMAGE_NAME" \
  python -m scripts.local_environment_eval 2>&1 | tee "$LOG_FILE"
