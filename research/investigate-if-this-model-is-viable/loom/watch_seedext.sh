#!/bin/bash
for i in $(seq 1 240); do
  if ! pgrep -f 'bench_seede''xt[.]py' > /dev/null 2>&1; then
    sleep 2
    echo "=== seedext finished ==="
    grep -vE 'USDT|UserWarning' /home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom/seedext.log | tail -8
    exit 0
  fi
  sleep 5
done
echo "=== watcher timeout ==="
