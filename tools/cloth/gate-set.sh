#!/usr/bin/env bash
# The cloth gate set (lane N): every cloth GPU certification and regression file, once, in check mode under the GPU
# hold, one file at a time. Run it before landing anything on the cloth contact or solver path.
#
#   tools/cloth/gate-set.sh [tree] [out.log]
#
# tree: the checkout to test (default: this repository); out.log: the full TAP log (default: a temp file). Prints the
# TAP summary and any failing tests. Exit status: the test run's; 76/77/78 are fluid-gpu-run's invalid-run codes (a
# GPU abort or contention): the run proves nothing, so stop GPU work and report it, never rerun.
set -u
here=$(cd "$(dirname "$0")/../.." && pwd)
tree=${1:-$here}; log=${2:-$(mktemp -t cloth-gates).log}
export WEBGPU_NODE_MODULE=${WEBGPU_NODE_MODULE:-$here/node_modules/webgpu/index.js}
files=(
  tests/cloth-contact-gates.test.ts tests/cloth-contact-ladder.test.ts tests/cloth-ladder.test.ts tests/cloth-bridson-2002.test.ts
  tests/cloth-contact-gpu.test.ts tests/cloth-contact-linearization.test.ts tests/cloth-multigrid-assembly.test.ts tests/cloth-multigrid.test.ts
  tests/cloth-gpu-solver.test.ts tests/cloth-newton.test.ts tests/cloth-system.test.ts tests/cloth-analytic.test.ts tests/cloth-pair-geometry.test.ts
  tests/cloth-contact-body.test.ts tests/cloth-external.test.ts
)
for f in "${files[@]}"; do [ -f "$tree/$f" ] || { echo "gate-set: $tree has no $f" >&2; exit 2; }; done
(cd "$tree" && env CLOTH_CONTACT_GATES=${CLOTH_CONTACT_GATES:-drop,drape,twist} \
  "$here/tools/gpu/fluid-gpu-run.sh" check node --import tsx --test --test-concurrency=1 "${files[@]}" > "$log" 2>&1)
rc=$?
echo "gate-set: rc $rc, log $log"
grep -E "^# (tests|pass|fail|skipped|todo)" "$log"
grep -E "^not ok" "$log" | head -20
case $rc in 76|77|78) echo "gate-set: INVALID GPU RUN (rc $rc): stop all GPU work and report; do not rerun" >&2;; esac
exit $rc
