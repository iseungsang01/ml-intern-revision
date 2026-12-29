#!/usr/bin/env bash
set -euo pipefail
exec 9>queue222_224.lock
flock -n 9
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for log in run217 run219 run220_A4 audit221_218 audit221_219 audit221_220_A4; do
    tail -1 "$log.log" | grep -Eq '^(all complete|complete( [0-9.]+)*)$'
done
test "$(tail -1 check222_224.log)" = "checks passed"
sha256sum -c queue222_224.sha256
for batch in 222 223 224; do
    test ! -e "gpu$batch"
    test ! -e "run$batch.log"
    echo "$(date -u) waiting $batch"
    while tmux has-session -t =cvpr-age76 2>/dev/null ||
          pgrep -f '^/home/elicer/cvpr39-venv/bin/python' >/dev/null ||
          ! env/bin/python -c 'import torch,sys; f,t=torch.cuda.mem_get_info(); sys.exit(f<0.90*t)'; do
        sleep 60
    done
    sha256sum --quiet -c queue222_224.sha256
    echo "$(date -u) starting $batch"
    env/bin/python -u b222_224.py "$batch" >"run$batch.log" 2>&1
    test "$(tail -1 "run$batch.log")" = "all complete"
    test "$(find "gpu$batch" -name report.json | wc -l)" -eq 8
    echo "$(date -u) completed $batch"
done
