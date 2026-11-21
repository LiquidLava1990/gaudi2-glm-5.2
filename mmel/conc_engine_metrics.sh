#!/usr/bin/env bash
# Extract the engine's own aggregate generation throughput + MTP accept-len from the
# container log over the LAST N metrics lines (the steady window of a sustained drive).
C="${1:-vllm-glm52-mtp-conc}"; N="${2:-12}"
echo "=== last $N engine throughput lines ($C) ==="
docker logs "$C" 2>&1 | grep -E 'Avg generation throughput' | tail -"$N"
echo "=== last $N SpecDecoding accept lines ==="
docker logs "$C" 2>&1 | grep -E 'Mean acceptance length' | tail -"$N"
echo "=== last step-timer lines ==="
docker logs "$C" 2>&1 | grep -iE 'step.timer|gap_med|step_ms' | tail -6
