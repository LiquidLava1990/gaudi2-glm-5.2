#!/usr/bin/env bash
# build_chain.sh — build route2_chain (the CHAINING harness) + ensure libsynfence.so.
# OFF-CARD compile is fine for the .o + selftest; the linked binary needs libSynapse
# (in-container vllm-gaudi:next). Mirrors build.sh's libSynapse discovery.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${HERE}"
CC="${CC:-cc}"
CFLAGS="-O2 -Wall -Wextra -std=c11"

# 1) libsynfence.so (the P1 interposer) — rebuild so it's always fresh.
echo "=== [1/2] libsynfence.so ==="
${CC} ${CFLAGS} -fPIC -shared -o libsynfence.so syn_fence_count.c -ldl -lpthread || { echo FAIL synfence; exit 1; }
echo "OK -> libsynfence.so"

# locate libSynapse.so
SYN_LIB_DIR=""
for d in /usr/lib/habanalabs /usr/lib/x86_64-linux-gnu /usr/local/lib /tmp/hl_check; do
  if [[ -f "${d}/libSynapse.so" ]]; then SYN_LIB_DIR="${d}"; break; fi
done

echo "=== [2/3] route2_chain (same-type chain) ==="
echo "  libSynapse dir: ${SYN_LIB_DIR:-<not found>}"
${CC} ${CFLAGS} -c route2_chain.c -o route2_chain.o || { echo FAIL compile; exit 1; }
if [[ -n "${SYN_LIB_DIR}" ]]; then
  ${CC} ${CFLAGS} route2_chain.c -lm \
    -L "${SYN_LIB_DIR}" -lSynapse -Wl,-rpath,"${SYN_LIB_DIR}" \
    -o route2_chain || { echo "FAIL link (object route2_chain.o built; link on box)"; exit 1; }
  echo "OK -> route2_chain (linked libSynapse @ ${SYN_LIB_DIR})"
else
  echo "NOTE: libSynapse.so not found here; built route2_chain.o only (link in-container)."
fi

echo "=== [3/3] route2_chain_multi (MULTI-TYPE chain) ==="
${CC} ${CFLAGS} -c route2_chain_multi.c -o route2_chain_multi.o || { echo FAIL compile multi; exit 1; }
if [[ -n "${SYN_LIB_DIR}" ]]; then
  ${CC} ${CFLAGS} route2_chain_multi.c -lm \
    -L "${SYN_LIB_DIR}" -lSynapse -Wl,-rpath,"${SYN_LIB_DIR}" \
    -o route2_chain_multi || { echo "FAIL link multi (object route2_chain_multi.o built; link on box)"; exit 1; }
  echo "OK -> route2_chain_multi (linked libSynapse @ ${SYN_LIB_DIR})"
else
  echo "NOTE: libSynapse.so not found here; built route2_chain_multi.o only (link in-container)."
fi
echo
ls -la libsynfence.so route2_chain route2_chain.o route2_chain_multi route2_chain_multi.o 2>/dev/null
