#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

IMAGE_TAG="${IMAGE_TAG:-enshuu-neo-inference:latest}"
MTR_CHECKPOINT="${MTR_CHECKPOINT:-}"
DECISION_CHECKPOINT="${DECISION_CHECKPOINT:-}"
NO_CACHE=0

usage() {
    cat <<'EOF'
Usage: ./build_inference_docker.sh [OPTIONS]

Automatically selects the best MTR model checkpoint (lowest val_metrics['minADE6@5s'])
and builds a CUDA-enabled Docker image for the Enshuu-Neo inference service with the
model baked into the image.

Options:
  -t, --tag <image:tag>             Docker image tag (default: enshuu-neo-inference:latest)
  --mtr-checkpoint <rel-path>       Override automatic best MTR checkpoint selection
  --decision-checkpoint <rel-path>  Override decision checkpoint (default: checkpoints_decision_v2/best_decision.pt)
  --no-cache                        Pass --no-cache to docker build
  -h, --help                        Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        -t|--tag)
            IMAGE_TAG="$2"
            shift 2
            ;;
        --mtr-checkpoint)
            MTR_CHECKPOINT="$2"
            shift 2
            ;;
        --decision-checkpoint)
            DECISION_CHECKPOINT="$2"
            shift 2
            ;;
        --no-cache)
            NO_CACHE=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "ERROR: Unknown argument: $1" >&2
            usage >&2
            exit 1
            ;;
    esac
done

if ! command -v docker >/dev/null 2>&1; then
    echo "ERROR: 'docker' not found in PATH." >&2
    exit 1
fi

resolve_python() {
    local cand
    for cand in \
        "${ENSHUU_PYTHON:-}" \
        "$SCRIPT_DIR/.venv/bin/python3" \
        "/nix/store/0r6k8xa2kgqyp3r4v2w7yrb80ma2iawm-python3-3.13.12/bin/python3"
    do
        if [[ -n "$cand" && -x "$cand" ]]; then
            printf '%s\n' "$cand"
            return 0
        fi
    done

    for cand in /nix/store/*-python3-3.13*/bin/python3; do
        if [[ -x "$cand" ]]; then
            printf '%s\n' "$cand"
            return 0
        fi
    done

    for cand in python3.13 python3; do
        if command -v "$cand" >/dev/null 2>&1; then
            command -v "$cand"
            return 0
        fi
    done

    return 1
}

append_ld_dir() {
    local dir="$1"
    [[ -d "$dir" ]] || return 0
    case ":${LD_LIBRARY_PATH:-}:" in
        *":$dir:"*) ;;
        *) LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}$dir" ;;
    esac
}

ensure_nix_lib() {
    local soname="$1"
    local match
    for match in /nix/store/*/lib/"$soname"; do
        case "$match" in
            *-static*|*-dev*|*/*/*/lib/*) continue ;;
        esac
        if [[ -e "$match" ]]; then
            append_ld_dir "$(dirname "$match")"
            return 0
        fi
    done
}

select_best_checkpoints() {
    local py_bin
    py_bin="$(resolve_python || true)"
    if [[ -z "$py_bin" ]]; then
        return 1
    fi

    local venv_site="$SCRIPT_DIR/.venv/lib/python3.13/site-packages"
    if [[ -d "$venv_site" ]]; then
        export PYTHONPATH="$SCRIPT_DIR:$venv_site${PYTHONPATH:+:$PYTHONPATH}"
    else
        export PYTHONPATH="$SCRIPT_DIR${PYTHONPATH:+:$PYTHONPATH}"
    fi
    append_ld_dir "/run/opengl-driver/lib"
    ensure_nix_lib "libstdc++.so.6"
    ensure_nix_lib "libz.so.1"
    ensure_nix_lib "libzstd.so.1"
    export LD_LIBRARY_PATH

    "$py_bin" - <<'PY'
import glob
import os
import sys
import torch

best_mtr = None
best_ade = float("inf")
best_info = None

for path in sorted(glob.glob("checkpoints*/best_model.pt")):
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
    except Exception:
        continue
    cfg = ckpt.get("config")
    vm = ckpt.get("val_metrics")
    if not isinstance(cfg, dict) or not isinstance(vm, dict):
        continue
    ade = vm.get("minADE6@5s")
    if ade is None:
        continue
    if float(ade) < best_ade:
        best_ade = float(ade)
        best_mtr = path
        best_info = (
            ckpt.get("epoch"),
            cfg.get("num_modes"),
            float(ade),
            float(vm.get("minFDE6@5s", float("nan"))),
            float(vm.get("beh_macro_f1", float("nan"))),
        )

if best_mtr is None:
    sys.exit(1)

target_k = best_info[1]
best_dec = None
fallback_dec = None
for dpath in sorted(glob.glob("checkpoints_decision*/best_decision.pt")):
    if fallback_dec is None:
        fallback_dec = dpath
    try:
        dckpt = torch.load(dpath, map_location="cpu", weights_only=False)
        dcfg = dckpt.get("config", {})
        if isinstance(dcfg, dict) and dcfg.get("num_modes") == target_k:
            best_dec = dpath
            break
    except Exception:
        continue

chosen_dec = best_dec or fallback_dec or ""
print(f"MTR={best_mtr}")
print(f"DEC={chosen_dec}")
print(
    f"INFO=epoch={best_info[0]} K={best_info[1]} "
    f"minADE@5s={best_info[2]:.4f} minFDE@5s={best_info[3]:.4f} behF1={best_info[4]:.4f}"
)
PY
}

AUTO_INFO=""
if [[ -z "$MTR_CHECKPOINT" || -z "$DECISION_CHECKPOINT" ]]; then
    if AUTO_OUT="$(select_best_checkpoints 2>/dev/null)"; then
        AUTO_MTR="$(printf '%s\n' "$AUTO_OUT" | sed -n 's/^MTR=//p')"
        AUTO_DEC="$(printf '%s\n' "$AUTO_OUT" | sed -n 's/^DEC=//p')"
        AUTO_INFO="$(printf '%s\n' "$AUTO_OUT" | sed -n 's/^INFO=//p')"
        [[ -z "$MTR_CHECKPOINT" ]] && MTR_CHECKPOINT="$AUTO_MTR"
        [[ -z "$DECISION_CHECKPOINT" ]] && DECISION_CHECKPOINT="$AUTO_DEC"
    fi
fi

# Fallback defaults if torch inspection was unavailable
if [[ -z "$MTR_CHECKPOINT" ]]; then
    for cand in \
        "checkpoints_mtr_v2_k8_bridge_20ep/best_model.pt" \
        "checkpoints_mtr_v2_feat_20ep/best_model.pt" \
        "checkpoints_mtr_v2_feat_5ep/best_model.pt"
    do
        if [[ -f "$cand" ]]; then
            MTR_CHECKPOINT="$cand"
            break
        fi
    done
fi

if [[ -z "$DECISION_CHECKPOINT" && -f "checkpoints_decision_v2/best_decision.pt" ]]; then
    DECISION_CHECKPOINT="checkpoints_decision_v2/best_decision.pt"
fi

if [[ -z "$MTR_CHECKPOINT" || ! -f "$MTR_CHECKPOINT" ]]; then
    echo "ERROR: MTR checkpoint not found: ${MTR_CHECKPOINT:-<none>}" >&2
    echo "Hint: Pass your model file explicitly via --mtr-checkpoint <relative-path.pt>" >&2
    exit 1
fi

DECISION_LABEL="$DECISION_CHECKPOINT"
if [[ -z "$DECISION_CHECKPOINT" ]]; then
    DECISION_CHECKPOINT="docker/.keep"
    DECISION_LABEL="<none>"
elif [[ ! -f "$DECISION_CHECKPOINT" ]]; then
    echo "ERROR: Decision checkpoint not found: $DECISION_CHECKPOINT" >&2
    exit 1
fi

# Normalize relative paths (strip leading ./)
MTR_CHECKPOINT="${MTR_CHECKPOINT#./}"
DECISION_CHECKPOINT="${DECISION_CHECKPOINT#./}"

echo "============================================================"
echo "Building Enshuu-Neo CUDA Inference Docker Image"
echo "  Image tag:           $IMAGE_TAG"
echo "  MTR checkpoint:      $MTR_CHECKPOINT"
if [[ -n "$AUTO_INFO" ]]; then
echo "  MTR metrics:         $AUTO_INFO"
fi
echo "  Decision checkpoint: $DECISION_LABEL"
echo "============================================================"

BUILD_ARGS=(
    -f "$SCRIPT_DIR/Dockerfile.inference"
    -t "$IMAGE_TAG"
    --build-arg "MTR_CHECKPOINT_SRC=$MTR_CHECKPOINT"
    --build-arg "DECISION_CHECKPOINT_SRC=$DECISION_CHECKPOINT"
)

if [[ "$NO_CACHE" == "1" ]]; then
    BUILD_ARGS+=(--no-cache)
fi

DOCKER_BUILDKIT=1 docker build "${BUILD_ARGS[@]}" "$SCRIPT_DIR"

echo ""
echo "Build complete: $IMAGE_TAG"
echo ""
echo "Run with CUDA (CDI, e.g. NixOS):"
echo "  docker run --rm --device nvidia.com/gpu=all -p 19420:19420 $IMAGE_TAG"
echo ""
echo "Run with CUDA (NVIDIA Container Toolkit):"
echo "  docker run --rm --gpus all -p 19420:19420 $IMAGE_TAG"
