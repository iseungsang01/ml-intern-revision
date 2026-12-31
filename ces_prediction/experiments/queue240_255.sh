#!/usr/bin/env bash
set -euo pipefail
exec 9>accuracy240/queue.lock
flock -n 9
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
test "$(tail -1 accuracy240/check.log)" = "checks passed"
sha256sum --quiet -c accuracy240/code.sha256
echo "$(date -u) waiting B232-B239"
flock accuracy230/queue.lock true
for mode in main cal flux; do
    grep -q " complete $mode$" accuracy230/queue.log
    test "$(tail -1 "accuracy230/$mode.log")" = "all complete"
    test "$(find "accuracy230/$mode" -name report.json | wc -l)" -eq 8
done
echo "$(date -u) waiting GPU"
while pgrep -f '^/home/elicer/cvpr39-venv/bin/python' >/dev/null ||
      ! env/bin/python -c 'import torch,sys; f,t=torch.cuda.mem_get_info(); sys.exit(f<.90*t)'; do
    sleep 60
done
sha256sum --quiet -c accuracy240/code.sha256
test ! -e accuracy240/train.log
echo "$(date -u) starting B240-B255"
env/bin/python -u b240_255.py train >accuracy240/train.log 2>&1
test "$(tail -1 accuracy240/train.log)" = "all complete"
test "$(grep -c '^done ' accuracy240/train.log)" -eq 680
test "$(find accuracy240 -name report.json | wc -l)" -eq 8
echo "$(date -u) completed B240-B255"
