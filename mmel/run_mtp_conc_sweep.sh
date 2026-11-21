#!/usr/bin/env bash
# GLM MTP-at-concurrency sweep: c1/c8/c16/c32. Client agg tok/s + engine accept-len + gen-tput.
set -uo pipefail
cd $HOME/AI
C_CNAME=vllm-glm52-mtp-conc
for C in 1 8 16 32; do
  echo "########## CONC=$C ##########"
  # warm the bs bucket first (absorbs the SKIP_WARMUP mid-stream verify-recipe compile)
  python3 mmel/conc_mtp_driver.py --conc "$C" --secs 22 --warmup 22 >/dev/null 2>&1
  # measure
  python3 mmel/conc_mtp_driver.py --conc "$C" --secs 60 --warmup 16 2>/dev/null
  echo "--- engine gen-throughput + running (last 5) ---"
  docker logs --since 70s "$C_CNAME" 2>&1 | grep -E 'Avg generation throughput' | tail -5
  echo "--- accept-len (last 4) ---"
  docker logs --since 70s "$C_CNAME" 2>&1 | grep -E 'Mean acceptance length' | sed -E 's/.*(Mean acceptance length: [0-9.]+).*(Accepted throughput: [0-9.]+ tokens.s).*/\1 | \2/' | tail -4
  echo ""
done
echo "########## SWEEP DONE ##########"
