#!/usr/bin/env bash
set -euo pipefail
exec 9>accuracy230/queue.lock
flock -n 9
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
test "$(tail -1 accuracy230/check.log)" = "checks passed"
test "$(tail -1 accuracy230/audit.log)" = "audit complete"
sha256sum --quiet -c accuracy230/code.sha256
ready_flux() {
    local pid="$1" attempt=0 log=accuracy230/flux.log
    until grep -qx 'flux complete' "$log"; do
        if [[ -r "/proc/$pid/cmdline" ]] && grep -aq 'fetch.py' "/proc/$pid/cmdline"; then
            sleep 30
        else
            ((attempt+=1))
            if ((attempt>3)); then return 1; fi
            log="accuracy230/retry$attempt.log"
            env/bin/python -u b230_239.py fetch >"$log" 2>&1 || sleep 60
        fi
    done
}
failed=0
for mode in main cal flux; do
    test ! -e "accuracy230/$mode"
    test ! -e "accuracy230/$mode.log"
    echo "$(date -u) waiting $mode"
    if [[ "$mode" == flux ]]; then ready_flux "$1"; fi
    while tmux has-session -t =cvpr-age79 2>/dev/null ||
          tmux has-session -t =cvpr-compare79 2>/dev/null ||
          pgrep -f '^/home/elicer/cvpr39-venv/bin/python' >/dev/null ||
          ! env/bin/python -c 'import torch,sys; f,t=torch.cuda.mem_get_info(); sys.exit(f<0.90*t)'; do
        sleep 60
    done
    sha256sum --quiet -c accuracy230/code.sha256
    echo "$(date -u) starting $mode"
    if env/bin/python -u b230_239.py "$mode" >"accuracy230/$mode.log" 2>&1 &&
       test "$(tail -1 "accuracy230/$mode.log")" = "all complete" &&
       test "$(find "accuracy230/$mode" -name report.json | wc -l)" -eq 8; then
        echo "$(date -u) complete $mode"
    else
        echo "$(date -u) FAILED $mode"
        failed=1
    fi
done
exit "$failed"
