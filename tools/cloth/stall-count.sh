#!/bin/bash
# The net's Newton line-search stalls on the Duck Net net probe (check mode, one run):
#   tools/cloth/stall-count.sh [steps=1000] [tree=this checkout] [out.log]
# Prints the probe's "net stalls" record: stalled = Newton iterations whose line search accepted no trial (alpha 0),
# per1000 = those per 1000 steps, stalledSteps / stepsPer1000 = steps with any, iterations = Newton iterations run,
# at = the steps. Runs are nondeterministic (the detector grid's entry order), so compare two runs a side.
# The probe's billows assertions fail past step 156 (expected for a long run); the record prints before them.
STEPS=${1:-1000}
TREE=${2:-$(cd "$(dirname "$0")/../.." && pwd)}
OUT=${3:-/dev/stdout}
export WEBGPU_NODE_MODULE=${WEBGPU_NODE_MODULE:-$HOME/code/me/fluid/node_modules/webgpu/index.js}
cd "$TREE" || exit 2
LOG=$(mktemp -t stall-count)
DUCK_NET_PROBE_STALLS=1 DUCK_NET_PROBE_ONLY=net DUCK_NET_PROBE_STEPS=$STEPS \
  "$HOME/code/me/fluid/tools/gpu/fluid-gpu-run.sh" check node --import tsx --test --test-name-pattern billows \
  lib/games/duck-net/verification/net-coupling.test.ts > "$LOG" 2>&1
rc=$?
{ grep -h "net stalls\|fluid-gpu-run:" "$LOG"; echo "stall-count: rc $rc, full log $LOG"; } > "$OUT"
case $rc in 76|77|78) echo "stall-count: INVALID GPU RUN (rc $rc): stop all GPU work and reset the GPU" >> "$OUT";; esac
exit $rc
