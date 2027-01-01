#!/usr/bin/env bash
# Starts qwen4_fast for a tetnic on the same computer. The first time it also sets everything up:
# the authors' finished program and the weights that fit your card (a download of many gigabytes).
#
#   start/qwen4_fast.sh
#
#   PORT=8130            door for the tetnic       NAME=qwen4-fast   model name, the same as in your tetnic
#   HELPER=on|off        the DFlash2 helper        DRY=1             only print the command
# Anything you add goes to the server as it is.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$here/engines/qwen4_fast"
py="$HOME/.qwen4_fast/venv/bin/python"
args=(tools/serve.py --port "${PORT:-8130}" --model-id "${NAME:-qwen4-fast}")
[ "${HELPER:-on}" = off ] && args+=(--mode nospec)
if [ "${DRY:-0}" = 1 ]; then printf '%q ' "$py" "${args[@]}" "$@"; echo; exit 0; fi
if [ ! -f "$HOME/.qwen4_fast/.tetnic-lab-ready" ]; then
  command -v nvidia-smi >/dev/null || { echo "no NVIDIA card found. Without one, start/veltra.sh is the right choice." >&2; exit 1; }
  [ -x "$py" ] || python3 -m venv "$HOME/.qwen4_fast/venv"
  # Before deploy.sh: otherwise it fetches tokenizers 1.0, and the server stops right at the start
  "$HOME/.qwen4_fast/venv/bin/pip" install "tokenizers<1" jinja2 huggingface_hub hf-xet
  ./deploy.sh --skip-run
  touch "$HOME/.qwen4_fast/.tetnic-lab-ready"
fi
echo "for your tetnic: http://127.0.0.1:${PORT:-8130}/v1/chat/completions, model name ${NAME:-qwen4-fast}"
exec "$py" "${args[@]}" "$@"
