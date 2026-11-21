#!/usr/bin/env bash
# CLEAN GLM MTP-at-concurrency re-measure: thorough per-bucket warmup (kills the SKIP_WARMUP
# mid-stream compile contamination), then report the ENGINE's authoritative gen-throughput
# PLATEAU MEDIAN at Running=C (not the client chunk-counter, not the peak).
set -uo pipefail
cd $HOME/AI
CN="${1:-vllm-glm52-mtp-conc}"
for C in 1 8 16 32; do
  echo "########## CONC=$C ##########"
  # WARM: long enough to compile every recipe this bucket touches (verify bs=C*4)
  python3 mmel/conc_mtp_driver.py --conc "$C" --secs 70 --warmup 70 >/dev/null 2>&1
  # MEASURE: sustain load; the engine logs gen-throughput every 10s — we take the steady median
  python3 mmel/conc_mtp_driver.py --conc "$C" --secs 85 --warmup 10 2>/dev/null | sed -n 's/^/  [client] /p'
  echo "  --- ENGINE gen-throughput @ Running=$C (steady median, the authoritative agg) ---"
  docker logs --since 90s "$CN" 2>&1 | grep 'Avg generation throughput' | grep "Running: $C reqs" \
    | grep -oP 'generation throughput: \K[0-9.]+' \
    | python3 -c "import sys,statistics as s; v=[float(x) for x in sys.stdin]; v=v[1:] if len(v)>4 else v; print(f'  ENGINE_AGG_TOKS median={s.median(v):.1f}  max={max(v):.1f}  n_steady={len(v)}') if v else print('  (no steady Running=C lines)')"
  echo "  --- accept-len (steady median) ---"
  docker logs --since 90s "$CN" 2>&1 | grep 'Mean acceptance length' | grep -oP 'Mean acceptance length: \K[0-9.]+' \
    | python3 -c "import sys,statistics as s; v=[float(x) for x in sys.stdin]; print(f'  ACCEPT_LEN median={s.median(v):.2f}  n={len(v)}') if v else print('  (no accept lines)')"
  echo ""
done
echo "########## CLEAN SWEEP DONE ##########"
