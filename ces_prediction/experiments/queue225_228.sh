#!/usr/bin/env bash
set -euo pipefail
exec 9>queue225_228.lock
flock -n 9
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
test "$(tail -1 check225_228_A1.log)" = "checks passed"
sha256sum -c queue225_228.sha256
echo "$(date -u) waiting for B224"
until grep -q ' completed 224$' queue222_224.log; do
    if flock -n queue222_224.lock true && ! grep -q ' completed 224$' queue222_224.log; then
        echo "B224 incomplete and queue inactive"
        exit 1
    fi
    sleep 60
done
for prior in 222 223 224; do
    test "$(tail -1 "run$prior.log")" = "all complete"
    test "$(find "gpu$prior" -name report.json | wc -l)" -eq 8
done
failed=0
for batch in 225 226 227 228; do
    test ! -e "gpu$batch"
    test ! -e "run$batch.log"
    echo "$(date -u) waiting $batch"
    while pgrep -f '^/home/elicer/cvpr39-venv/bin/python' >/dev/null ||
          ! env/bin/python -c 'import torch,sys; f,t=torch.cuda.mem_get_info(); sys.exit(f<0.90*t)'; do
        sleep 60
    done
    sha256sum --quiet -c queue225_228.sha256
    echo "$(date -u) starting $batch"
    if env/bin/python -u b225_228.py "$batch" >"run$batch.log" 2>&1 &&
       test "$(tail -1 "run$batch.log")" = "all complete" &&
       test "$(find "gpu$batch" -name report.json | wc -l)" -eq 8; then
        echo "$(date -u) completed $batch"
    else
        echo "$(date -u) FAILED $batch"
        failed=1
    fi
done
exit "$failed"
