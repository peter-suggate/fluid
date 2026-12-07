#!/usr/bin/env bash
# Lane G: an xctrace capture (Metal Application + GPU, launched, timing mode) of one play-harness run.
#   tools/games/xt/capture.sh <name> <tree> KEY=VALUE...
# <tree> is the source tree played: "repo" (this checkout) or a folder under ~/code/me/fluid-scratch/games (a snapshot
# from tools/games/snapshot.sh). KEY=VALUEs go to the harness (SCENE, PLAN, TICKS, PIPELINE, ...).
# HARNESS (default game-play.mts) is a file in tools/games. LIMIT is the recording limit in seconds (420).
# Output: ~/code/me/fluid-scratch/games/xt/<name>/ with run.log, record.log and the two tables the reducers read
# (metal-gpu-intervals.ndjson, metal-application-encoders-list.ndjson); an existing <name> is refused.
# Reduce with tools/games/xt/reduce.mts, overlap.mts, gaps.mts, split.mts ... <out dir>.
# rc 76/77/78 from the GPU runner is an invalid run: stop all GPU work, report it, never rerun.
set -u
REPO=$(cd "$(dirname "$0")/../../.." && pwd)
G=$HOME/code/me/fluid-scratch/games; name=${1:?name}; tree=${2:?tree}; shift 2
[ "$tree" = repo ] && R=$REPO/ || R=$G/$tree/
[ -d "$R" ] || { echo "capture.sh: no tree $R"; exit 2; }
out=$G/xt/$name
[ -e "$out" ] && { echo "capture.sh: $out exists; pick a new name (nothing is deleted)"; exit 2; }
mkdir -p "$out"
{ echo '#!/bin/sh'; echo "cd '$REPO'"
  echo "export R='$R' FLUID_WEBGPU_DAWN_FEATURES=use_user_defined_labels_in_backend"
  [ -e "$R/node_modules/webgpu/index.js" ] && echo "export WEBGPU_NODE_MODULE='$R/node_modules/webgpu/index.js'"
  for kv in "$@"; do printf 'export %q\n' "$kv"; done
  echo "exec $(command -v node) --import tsx '$REPO/tools/games/${HARNESS:-game-play.mts}' > '$out/run.log' 2>&1"; } > "$out/worker.sh"
chmod +x "$out/worker.sh"
tmpl="$(xcode-select -p)/../Applications/Instruments.app/Contents/Packages/Base.instrdst/Contents/Templates/Blank.tracetemplate"
cd "$REPO"
tools/gpu/fluid-gpu-run.sh timing xcrun xctrace record --template "$tmpl" --instrument "Metal Application" --instrument GPU \
  --output "$out/run.trace" --no-prompt --time-limit "${LIMIT:-420}s" --launch -- "$out/worker.sh" > "$out/record.log" 2>&1
rc=$?; echo "$name record rc=$rc"
case $rc in 76|77|78) echo "INVALID RUN rc $rc: stop all GPU work, report it, never rerun"; exit $rc;; esac
for t in metal-gpu-intervals metal-application-encoders-list; do
  xcrun xctrace export --input "$out/run.trace" --xpath "/trace-toc/run[@number=\"1\"]/data/table[@schema=\"$t\"]" --output "$out/$t.xml" \
    && node --import tsx tools/xctrace-trace-tables.ts "$out/$t.xml" > "$out/$t.ndjson" && rm "$out/$t.xml"
done
grep -E "^(SPLIT|REPORT|GATE)" "$out/run.log" | cut -c1-400
