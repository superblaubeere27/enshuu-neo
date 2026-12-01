#!/usr/bin/env bash
set -euo pipefail

MTR_CHECKPOINT="${MTR_CHECKPOINT:-/app/models/best_mtr.pt}"
DECISION_CHECKPOINT="${DECISION_CHECKPOINT:-/app/models/best_decision.pt}"
TRANSPORT="${TRANSPORT:-tcp}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-19420}"
SOCKET_PATH="${SOCKET_PATH:-/tmp/enshuu_infer.sock}"
DEVICE="${DEVICE:-cuda}"
MAX_BATCH="${MAX_BATCH:-16}"
STATS_EVERY="${STATS_EVERY:-200}"

ARGS=(
    --mtr-checkpoint "$MTR_CHECKPOINT"
    --transport "$TRANSPORT"
    --host "$HOST"
    --port "$PORT"
    --socket-path "$SOCKET_PATH"
    --device "$DEVICE"
    --max-batch "$MAX_BATCH"
    --stats-every "$STATS_EVERY"
)

if [[ -n "$DECISION_CHECKPOINT" && -s "$DECISION_CHECKPOINT" ]]; then
    ARGS+=(--decision-checkpoint "$DECISION_CHECKPOINT")
else
    ARGS+=(--decision-checkpoint "")
fi

if [[ "${PER_CONNECTION_STATE:-0}" == "1" ]]; then
    ARGS+=(--per-connection-state)
fi

exec python3 -u /app/inference_service.py "${ARGS[@]}" "$@"
