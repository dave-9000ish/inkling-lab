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
  EXTRA_BACKEND_ARGS=(--no-mmproj-offload)
  echo "Starting Clef-Flash on ROCm (${DEVICE})..." >&2
else
  BIN_DIR="${SCRIPT_DIR}/llama.cpp"
  export LD_LIBRARY_PATH="${BIN_DIR}:${LD_LIBRARY_PATH:-}"
  DEVICE="Vulkan0"
  EXTRA_BACKEND_ARGS=()
  echo "Starting Clef-Flash on Vulkan (${DEVICE})..." >&2
fi

exec "${BIN_DIR}/llama-server" \
  --model "${SCRIPT_DIR}/models/clef-flash/Clef-Flash-Q4_K_M.gguf" \
  --mmproj "${SCRIPT_DIR}/models/clef-flash/mmproj-Clef-Flash-Q8_0.gguf" \
  --device "${DEVICE}" \
  --fit off \
  --n-gpu-layers 99 \
  "${EXTRA_BACKEND_ARGS[@]}" \
  --ctx-size 8192 \
  --batch-size 4096 \
  --ubatch-size 4096 \
  --flash-attn on \
  --host 127.0.0.1 \
  --port 8091 \
  "$@"
