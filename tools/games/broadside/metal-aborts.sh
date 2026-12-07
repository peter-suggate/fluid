#!/usr/bin/env bash
# Lane B: count Metal command-buffer aborts (00000206) in the system log since $1 ("YYYY-MM-DD HH:MM:SS").
# Dawn hides them, so a GPU run is valid only if this prints 0 for its window; exit 1 when any are found.
# The log tool's own invocations echo the search text, so the log process is excluded.
since=${1:?usage: metal-aborts.sh "YYYY-MM-DD HH:MM:SS"}
n=$(/usr/bin/log show --start "$since" --predicate 'process != "log" AND (eventMessage CONTAINS "00000206" OR eventMessage CONTAINS "command buffer was aborted")' --style compact 2>/dev/null | grep -c -E '00000206|command buffer was aborted')
echo "metal aborts since $since: $n"
[ "$n" = 0 ]
