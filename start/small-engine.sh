#!/usr/bin/env bash
# Starts the small engine for a tetnic on the same computer, on a Mac or on Linux.
#
#   start/small-engine.sh lfm   <folder with the model file, or the file itself>
#   start/small-engine.sh dory  <the same>
#
# The tetnic finds it by itself: it looks at 127.0.0.1:8113. Settings, if you want to choose yourself:
#   CTX=12288      longest conversation, in tokens       CHATS=4          conversations kept in memory (at most)
#   IDLE=15        minutes until it sleeps, 0 = never    BACKEND=auto     auto, cpu or metal
#   PORT=8113      door for the tetnic                   DRY=1            only print the command
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ $# -eq 2 ] && { [ "$1" = lfm ] || [ "$1" = dory ]; } || { sed -n '2,11p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
bin="$here/engines/small/build/doryd-$1"
[ -x "$bin" ] || { echo "not built yet: see engines/small/README.md" >&2; exit 1; }
file="$2"
if [ -d "$file" ]; then
  for f in "$file"/*.gguf; do case "$1:$(basename "$f")" in lfm:LFM3*|dory:*Dory*) file="$f"; break;; esac; done
fi
[ -f "$file" ] || { echo "no fitting .gguf file in $2" >&2; exit 1; }
args=(--gguf "$file" --endpoint "tcp://127.0.0.1:${PORT:-8113}" --backend "${BACKEND:-auto}" --ctx "${CTX:-12288}" --max-sessions "${CHATS:-4}" --idle-minutes "${IDLE:-15}")
if [ "${DRY:-0}" = 1 ]; then printf '%q ' "$bin" "${args[@]}"; echo; exit 0; fi
exec "$bin" "${args[@]}"
