#!/usr/bin/env bash
# Lane B: the galleon flood probe on the GPU (galleon-flood.test.ts: intact rest, then holed for HOLED_STEPS steps),
# in a fresh snapshot of REV. TAG names the output folder under ~/code/me/fluid-scratch/games/broadside.
set -u
REPO=$(cd "$(dirname "$0")/../../.." && pwd)
TAG=${TAG:?set TAG}; REV=${REV:-HEAD}; OUT=$HOME/code/me/fluid-scratch/games/broadside/$TAG; S=$OUT/repo
[ -e "$OUT" ] && { echo "flood.sh: $OUT exists; pick a new TAG (nothing is deleted)"; exit 2; }
mkdir -p "$S" && git -C "$REPO" archive "$REV" | tar -x -C "$S" && ln -s "$REPO/node_modules" "$S/node_modules" || exit 2
since=$(date '+%Y-%m-%d %H:%M:%S')
(cd "$S" && env WEBGPU_NODE_MODULE="$S/node_modules/webgpu/index.js" HOLED_STEPS="${HOLED_STEPS:-600}" \
  "$REPO/tools/gpu/fluid-gpu-run.sh" check node --import tsx --test --test-concurrency=1 lib/games/broadside/verification/galleon-flood.test.ts > "$OUT/run.log" 2>&1)
rc=$?; echo "rc $rc"
case $rc in 76|77|78) echo "INVALID RUN rc $rc: stop all GPU work, report it, never rerun"; exit $rc;; esac
"$REPO/tools/games/broadside/metal-aborts.sh" "$since"
grep -E 'balance rest|intact t (1|2)\.00|holed  t ([0-9]+)\.00|^# (pass|fail)|not ok|Error' "$OUT/run.log"
exit $rc
