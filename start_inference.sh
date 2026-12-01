#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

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

    echo "ERROR: No executable Python 3 interpreter found (set ENSHUU_PYTHON to override)." >&2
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
    local preferred_dir="$1"
    local soname="$2"
    if [[ -e "$preferred_dir/$soname" ]]; then
        append_ld_dir "$preferred_dir"
        return 0
    fi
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

PYTHON_BIN="$(resolve_python)"

VENV_SITE="$SCRIPT_DIR/.venv/lib/python3.13/site-packages"
if [[ -d "$VENV_SITE" ]]; then
    export PYTHONPATH="$SCRIPT_DIR:$VENV_SITE${PYTHONPATH:+:$PYTHONPATH}"
else
    export PYTHONPATH="$SCRIPT_DIR${PYTHONPATH:+:$PYTHONPATH}"
fi

append_ld_dir "/run/opengl-driver/lib"
ensure_nix_lib "/nix/store/myhwfdgqm39yms5clinafii9i1nmq43h-gcc-16.2.0-lib/lib" "libstdc++.so.6"
ensure_nix_lib "/nix/store/61a1nwx3w6rqyaisj5rn1sal1981apm7-zlib-1.3.2/lib" "libz.so.1"
ensure_nix_lib "/nix/store/2a69456iqj6rzzc2ys7l2yypsv1w6l5m-zstd-1.5.7/lib" "libzstd.so.1"
export LD_LIBRARY_PATH

if [[ -f "$SCRIPT_DIR/checkpoints_mtr_v2_feat_20ep/best_model.pt" ]]; then
    DEFAULT_MTR="checkpoints_mtr_v2_feat_20ep/best_model.pt"
else
    DEFAULT_MTR="checkpoints_mtr_v2_feat_5ep/best_model.pt"
fi

MTR_CHECKPOINT="${MTR_CHECKPOINT:-$DEFAULT_MTR}"
DECISION_CHECKPOINT="${DECISION_CHECKPOINT:-checkpoints_decision_v2/best_decision.pt}"
TRANSPORT="${TRANSPORT:-tcp}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-19420}"

exec "$PYTHON_BIN" -u "$SCRIPT_DIR/inference_service.py" \
    --mtr-checkpoint "$MTR_CHECKPOINT" \
    --decision-checkpoint "$DECISION_CHECKPOINT" \
    --transport "$TRANSPORT" \
    --host "$HOST" \
    --port "$PORT" \
    "$@"
