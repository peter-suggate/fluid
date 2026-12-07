#!/usr/bin/env bash
# Lane G: a fixed source tree to play: `git archive` of REV into ~/code/me/fluid-scratch/games/<name>, with this
# checkout's node_modules linked. Pass the folder as R=... to game-play.mts (or as <tree> to xt/capture.sh).
#   tools/games/snapshot.sh g-head23 [REV]
# An existing <name> is refused (nothing is deleted).
set -u
REPO=$(cd "$(dirname "$0")/../.." && pwd); name=${1:?name}; REV=${2:-HEAD}
S=$HOME/code/me/fluid-scratch/games/$name
[ -e "$S" ] && { echo "snapshot.sh: $S exists"; exit 2; }
mkdir -p "$S" && git -C "$REPO" archive "$REV" | tar -x -C "$S" && ln -s "$REPO/node_modules" "$S/node_modules" || exit 2
echo "$S: $(git -C "$REPO" rev-parse --short "$REV")" | tee "$S/.snapshot-rev"
