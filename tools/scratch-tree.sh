#!/bin/bash
# Make a lightweight scratch copy of the repo for an experiment or A/B tree.
#
#   tools/scratch-tree.sh <dest> [rev]
#
# Symlinks the large read-only folders (node_modules, public, assets, rust, native) back to this checkout.
# Without [rev] it clones the working tree's source folders, top-level files and docs
# (APFS clones: unchanged files share blocks, so a copy costs almost nothing until edited).
# With [rev] it exports that commit's source folders and top-level files via git archive (about
# 60 MB) and also symlinks docs. Linked folders are shared with main: treat them as read-only.
#
# Lanes: use this instead of `cp -R` of the whole repo (1.7 GB a copy). At lane end, archive
# each copy you made (a diff against main) and delete it; see the coordinator's brief.
set -euo pipefail
dest=${1:?usage: tools/scratch-tree.sh <dest> [rev]}
rev=${2:-}
main=$(cd "$(dirname "$0")/.." && pwd)
src_dirs=(lib tools tests app components worker shape-lab advance-lab)
link_dirs=(node_modules public assets rust native)
clone_dirs=(docs)
[ -e "$dest" ] && { echo "scratch-tree: $dest already exists" >&2; exit 1; }
mkdir -p "$dest"
dest=$(cd "$dest" && pwd)
if [ -n "$rev" ]; then
  top=$(git -C "$main" ls-tree --name-only "$rev" | while read -r f; do
    if [ "$(git -C "$main" cat-file -t "$rev:$f")" = blob ]; then echo "$f"; fi; done)
  # shellcheck disable=SC2086
  git -C "$main" archive "$rev" -- "${src_dirs[@]}" $top | tar -x -C "$dest"
  link_dirs+=("${clone_dirs[@]}")
else
  src_dirs+=("${clone_dirs[@]}")
  for d in "${src_dirs[@]}"; do [ -d "$main/$d" ] && cp -Rc "$main/$d" "$dest/"; done
  for f in "$main"/*; do [ -f "$f" ] && cp -c "$f" "$dest/"; done
fi
for d in "${link_dirs[@]}"; do [ -e "$main/$d" ] && [ ! -e "$dest/$d" ] && ln -s "$main/$d" "$dest/$d"; done
echo "scratch-tree: $dest ($(du -sh "$dest" | cut -f1))${rev:+ at $rev}"
