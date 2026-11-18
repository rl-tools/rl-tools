#!/usr/bin/env bash
# Browser (WASM/WebGPU) build of this page's simulation into static/hyperdrone/blob/tasks/target_frame. Requires an activated emsdk and shares the HyperDrone demo's toolchain, dependencies and flags (src/rl/environments/hyperdrone/web/toolchain.sh).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../../.." && pwd)"
BUILD_DIR="$REPO_ROOT/static/hyperdrone/blob/tasks/target_frame"

JOBS=5
while [[ "$#" -gt 0 ]]; do
    case "$1" in
        --help)
            echo "Usage: build.sh [-jN | -j N]  (parallel jobs for CMake, Emscripten and Binaryen, default 5)"
            exit 0
            ;;
        -j*)
            if [[ "$1" == -j ]]; then
                shift
                JOBS="${1:-}"
            else
                JOBS="${1#-j}"
            fi
            if [[ ! "$JOBS" =~ ^[1-9][0-9]*$ ]]; then
                echo "Job count must be a positive integer: use -jN or -j N." >&2
                exit 1
            fi
            ;;
        *)
            echo "Unknown argument: $1. Use --help." >&2
            exit 1
            ;;
    esac
    shift
done

source "$REPO_ROOT/src/rl/environments/hyperdrone/web/toolchain.sh"

em++ "${WEB_FLAGS[@]}" \
    -sEXPORTED_FUNCTIONS=_target_frame_run,_target_frame_scenes,_target_frame_api_version,_main \
    "$SCRIPT_DIR/target_frame_web.cpp" \
    "${WEB_INPUTS[@]}" \
    -o "$BUILD_DIR/target_frame_web.js"

echo "Built $BUILD_DIR/target_frame_web.js"
