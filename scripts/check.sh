#!/usr/bin/env bash
# All checks of the repository on this computer: scripts/check.sh [quick]
#
# `quick` leaves out the tests that compute on a GPU. On Windows the others stop at the
# first error of a display driver. A computer with several GPUs should name the one for the
# tests in LOKI_GPU_ADAPTER, best not the one that draws the screen.
set -u
cd "$(dirname "$0")/.."
logs=$(mktemp -d)
failed=0

step() { # NAME COMMAND...
    local name=$1 begin=$SECONDS
    shift
    if "$@" >"$logs/${name// /-}" 2>&1; then
        echo "ok      $name ($((SECONDS - begin)) s)"
    else
        echo "FAILED  $name ($((SECONDS - begin)) s)"
        grep -E "^(error|warning)|panicked at|FAILED|NOT FORMATTED" -A6 "$logs/${name// /-}" | head -40
        return 1
    fi
}

driver_errors() { # SINCE
    command -v powershell >/dev/null || return 0
    powershell -NoProfile -Command "Get-WinEvent -FilterHashtable @{LogName='System'; StartTime=[datetime]::Parse('$1')} -ErrorAction SilentlyContinue | Where-Object ProviderName -match '^(Display|nvlddmkm|amd|igfx)' | Group-Object ProviderName | ForEach-Object { \$_.Name + ' x' + \$_.Count }"
}

pages() {
    command -v node >/dev/null || { echo "no node, skipped"; return 0; }
    local page
    for page in crates/loki-serve/src/page/*.js; do node --check "$page" || return 1; done
}

step format cargo fmt --all --check || failed=1
step pages pages || failed=1
step build cargo test --release --locked --workspace --no-run || exit 1

# The engine is the only crate whose tests need a GPU, and takes the longest.
step crates cargo test --release --locked --workspace --exclude loki-engine --no-fail-fast &
crates=$!
if [ "${1:-}" != quick ]; then
    for suite in --lib $(ls crates/loki-engine/tests/*.rs | sed 's/.*\/\(.*\)\.rs/--test=\1/'); do
        since=$(date '+%Y-%m-%dT%H:%M:%S')
        step "engine ${suite#--test=}" cargo test --release --locked -p loki-engine --features fixtures "$suite" || failed=1
        errors=$(driver_errors "$since")
        if [ -n "$errors" ]; then
            echo "STOPPED: errors of the display driver: $errors"
            failed=1
            break
        fi
    done
fi
wait $crates || failed=1
[ $failed = 0 ] && echo "all checks passed" || echo "the logs are in $logs"
exit $failed
