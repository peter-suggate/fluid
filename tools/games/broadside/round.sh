#!/usr/bin/env bash
# Lane B: one played Broadside round on the GPU, in a fresh snapshot of REV, through the shared play harness.
#   TAG=mid-sink SHOTS=560,660,760,860 tools/games/broadside/round.sh
# Env: TAG (required, names the output folder), REV (HEAD), TREE (play this existing source tree instead of a snapshot of
#   REV, e.g. a peer's clone; it needs its own node_modules link), MODE (check | timing), PLAN (broadside; see plans.mts),
#   TICKS (1800), HARNESS (the shared harness, repo-relative). Anything else the harness reads (SHOTS, FINAL_SHOT,
#   PIPELINE, ...) passes through from the caller's environment.
# Output (snapshot, run.log, pictures) goes to ~/code/me/fluid-scratch/games/broadside/$TAG; an existing TAG is refused.
# rc 76/77/78 from the GPU runner is an invalid run: stop all GPU work, report it, never rerun.
set -u
REPO=$(cd "$(dirname "$0")/../../.." && pwd)
TAG=${TAG:?set TAG}; REV=${REV:-HEAD}; MODE=${MODE:-check}; PLAN=${PLAN:-broadside}; TICKS=${TICKS:-1800}
HARNESS=${HARNESS:-tools/games/game-play.mts}
OUT=$HOME/code/me/fluid-scratch/games/broadside/$TAG; S=${TREE:-$OUT/repo}
[ -e "$OUT" ] && { echo "round.sh: $OUT exists; pick a new TAG (nothing is deleted)"; exit 2; }
if [ -n "${TREE:-}" ]; then mkdir -p "$OUT"; SRC="tree $TREE"
else mkdir -p "$S" && git -C "$REPO" archive "$REV" | tar -x -C "$S" && ln -s "$REPO/node_modules" "$S/node_modules" || exit 2; SRC=$(git -C "$REPO" rev-parse --short "$REV"); fi
[ -f "$S/$HARNESS" ] || { echo "round.sh: no harness $HARNESS in $S"; exit 2; }
echo "round $TAG: $SRC plan $PLAN $MODE $TICKS ticks${SHOTS:+ shots $SHOTS}" | tee "$OUT/run.txt"
since=$(date '+%Y-%m-%d %H:%M:%S')
(cd "$S" && env WEBGPU_NODE_MODULE="$S/node_modules/webgpu/index.js" SCENE=broadside PLAN="$PLAN" TICKS="$TICKS" \
  PLANS_MODULE="$S/tools/games/broadside/plans.mts" R="$S/" OUT="$OUT/out" \
  "$REPO/tools/gpu/fluid-gpu-run.sh" "$MODE" node --import tsx "$S/$HARNESS" > "$OUT/run.log" 2>&1)
rc=$?
echo "rc $rc" | tee -a "$OUT/run.txt"
case $rc in 76|77|78) echo "INVALID RUN rc $rc: stop all GPU work, report it, never rerun" | tee -a "$OUT/run.txt"; exit $rc;; esac
"$REPO/tools/games/broadside/metal-aborts.sh" "$since" | tee -a "$OUT/run.txt"
grep -E 'FAIL|failure|Error|"gpuErrors"' "$OUT/run.log" | cut -c1-300 | head -5
grep -o '"message":"[^"]*"' "$OUT/run.log" | sort -u | head -3
exit $rc
