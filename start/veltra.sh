#!/usr/bin/env bash
# Starts Veltra for a tetnic on the same computer, with settings that fit the processor.
#
#   start/veltra.sh models/qwen4-35b-a3b.vlt
#
# It looks at the processor and the free memory, chooses, and prints what it chose. To choose yourself, set any of these:
#   PORT=8131     door for the tetnic          HOST=127.0.0.1   leave it, so that only this computer gets in
#   THREADS=8     real cores to use            CTX=81920        longest conversation, in tokens
#   MAX_OUT=16384 longest answer               HELPER=file|off  EAGLE-3 helper; default: *.e3 next to the model
#   MTP=on|off    the model's own helper       SPLIT=on|off     each memory area's cores read their own half
#   DRY=1         only print the command
# Anything after the model goes to veltra-server as it is.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
bin="${VELTRA_BIN:-$here/engines/veltra/build/veltra-server}"
[ $# -ge 1 ] || { sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
model="$1"; shift
[ -x "$bin" ] || { echo "veltra-server isn't built yet: see 1b in README.md" >&2; exit 1; }
[ -f "$model" ] || { echo "no such model file: $model" >&2; exit 1; }

# One line per real core of the first processor: "cpu area". Second threads of a core are left out.
cores="$(lscpu -p=CPU,CORE,SOCKET,NODE | awk -F, '!/^#/ && !($3","$2 in s) {s[$3","$2]=1; if (f=="") f=$3; if ($3==f) print $1, ($4==""?0:$4)}')"
ncores="$(wc -l <<<"$cores")"
areas="$(awk '{print $2}' <<<"$cores" | sort -un | wc -l)"
free_kb="$(awk '/MemAvailable/{print $2}' /proc/meminfo)"
size_kb="$(( $(stat -Lc %s "$model") / 1024 ))"

split="${SPLIT:-auto}"
if [ "$split" = auto ]; then
  # Two memory areas, and room for the model plus half of it again (and a little to spare)
  if [ "$areas" -ge 2 ] && [ "$free_kb" -gt $(( size_kb * 8 / 5 )) ]; then split=on; else split=off; fi
fi
if [ "$split" = on ]; then
  [ "$areas" -ge 2 ] || { echo "SPLIT=on needs a processor with two memory areas; this one has $areas" >&2; exit 1; }
  # The first two areas, without the last core of each: that one stays free for everything else
  pin="$(awk '{c[$2]=c[$2]" "$1; if (!($2 in o)) {o[$2]=n++; k[n-1]=$2}} END {for (i=0;i<2;i++) {m=split(c[k[i]],a," "); for (j=1;j<m;j++) printf "%s%s", (q++?",":""), a[j]}}' <<<"$cores")"
  n="$(tr ',' '\n' <<<"$pin" | wc -l)"
  threads="${THREADS:-$n}"
  [ "$threads" = "$n" ] || { echo "with SPLIT=on THREADS follows from the cores ($n); leave it out, or use SPLIT=off" >&2; exit 1; }
  export VELTRA_NUMA_SPLIT=1 VELTRA_PIN="$pin" VELTRA_PREFILL_THREADS="$threads"
else
  threads="${THREADS:-$ncores}"
fi

helper="${HELPER:-}"
if [ -z "$helper" ]; then for f in "$(dirname "$model")"/*.e3; do [ -f "$f" ] && { helper="$f"; break; }; done; fi
args=(--model "$model" --host "${HOST:-127.0.0.1}" --port "${PORT:-8131}" --threads "$threads" --ctx "${CTX:-81920}"
      --max-tokens-cap "${MAX_OUT:-16384}" --split-reasoning --no-browser)
mtp=off
if [ -n "$helper" ] && [ "$helper" != off ]; then
  [ -f "$helper" ] || { echo "no such helper file: $helper" >&2; exit 1; }
  args+=(--eagle3-draft "$helper")
  # Measured: the second helper made an 8-core Ryzen faster and a split Xeon slower
  mtp="${MTP:-$([ "$split" = on ] && echo off || echo on)}"
  [ "$mtp" = on ] && args+=(--mtp --adaptive-draft)
else
  helper=none; args+=(--no-spec)
fi

echo "processor: $ncores real cores in $areas memory area(s); using $threads threads, split $split${VELTRA_PIN:+ (cores $VELTRA_PIN)}"
echo "helper: $helper, the model's own helper: $mtp"
echo "for your tetnic: http://${HOST:-127.0.0.1}:${PORT:-8131}/v1/chat/completions"
if [ "${DRY:-0}" = 1 ]; then printf '%q ' "$bin" "${args[@]}" "$@"; echo; exit 0; fi
exec "$bin" "${args[@]}" "$@"
