#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BACKEND="${INKLING_BACKEND:-auto}"

use_rocm=false
if [[ "${BACKEND}" == "rocm" ]]; then
  if [[ ! -r /dev/kfd || ! -w /dev/kfd ]]; then
    echo "Error: /dev/kfd is not readable/writable by $(whoami). Run:" >&2
    echo "  sudo usermod -aG render \$USER   # persistent (log out & back in)" >&2
    echo "  sudo setfacl -m u:\$USER:rw /dev/kfd   # immediate (until reboot)" >&2
    exit 1
  fi
  use_rocm=true
elif [[ "${BACKEND}" == "auto" ]]; then
  if [[ -r /dev/kfd && -w /dev/kfd && -x "${SCRIPT_DIR}/llama.cpp-rocm/llama-server" ]]; then
    use_rocm=true
  else
    echo "Note: /dev/kfd not accessible; using Vulkan. To enable ROCm:" >&2
    echo "  sudo usermod -aG render \$USER (then re-login) or sudo setfacl -m u:\$USER:rw /dev/kfd" >&2
  fi
elif [[ "${BACKEND}" != "vulkan" ]]; then
  echo "Error: INKLING_BACKEND must be 'auto', 'rocm', or 'vulkan' (got '${BACKEND}')" >&2
  exit 1
fi

if [[ "${use_rocm}" == true ]]; then
  BIN_DIR="${SCRIPT_DIR}/llama.cpp-rocm"
  export LD_LIBRARY_PATH="${BIN_DIR}:${LD_LIBRARY_PATH:-}"
  DEVICE="$("${BIN_DIR}/llama-server" --list-devices 2>/dev/null | awk -F: '/6750|Navi 22|gfx1031/{gsub(/^[ \t]+/, "", $1); print $1; exit}')"
  DEVICE="${DEVICE:-ROCm0}"
  NCMOE=8
  EXTRA_BACKEND_ARGS=(--no-mmproj-offload)
  echo "Starting Inkling 2 Mini on ROCm (${DEVICE}) + DSpark..." >&2
else
  BIN_DIR="${SCRIPT_DIR}/llama.cpp"
  export LD_LIBRARY_PATH="${BIN_DIR}:${LD_LIBRARY_PATH:-}"
  DEVICE="Vulkan0"
  NCMOE=8
  EXTRA_BACKEND_ARGS=()
  echo "Starting Inkling 2 Mini on Vulkan (${DEVICE}) + DSpark..." >&2
fi

exec "${BIN_DIR}/llama-server" \
  --model "${SCRIPT_DIR}/models/Inkling-2-Mini-UD-Q3_K_XL.gguf" \
  --mmproj "${SCRIPT_DIR}/models/mmproj-F16.gguf" \
  --model-draft "${SCRIPT_DIR}/models/dspark-Inkling-2-Mini-Q8_0.gguf" \
  --spec-type draft-dspark \
  --spec-draft-n-max 2 \
  --n-gpu-layers-draft 99 \
  --device "${DEVICE}" \
  --fit off \
  --n-gpu-layers 99 \
  --n-cpu-moe "${NCMOE}" \
  "${EXTRA_BACKEND_ARGS[@]}" \
  --ctx-size 32768 \
  --flash-attn on \
  --cache-type-k q8_0 \
  --cache-type-v q8_0 \
  --cache-ram auto \
  --temp 1.0 \
  --top-p 1.0 \
  --top-k 0 \
  --min-p 0.0 \
  --jinja \
  --host 127.0.0.1 \
  --port 8088 \
  "$@"
