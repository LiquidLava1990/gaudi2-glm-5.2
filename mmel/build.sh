#!/usr/bin/env bash
# =============================================================================
# build.sh — MMEL W3 (route-2 single-island proof) build. OFF-CARD (CPU only).
#
# Builds two artifacts:
#   1. libsynfence.so   — the LD_PRELOAD host-fence interposer (NO Habana libs;
#                          only needs -ldl -lpthread). Always builds anywhere.
#   2. w3_route2         — the standalone route-2 harness, linking libSynapse.so.
#                          Needs libSynapse.so present (the dev image / the box).
#                          If libSynapse.so is absent, only the object is built
#                          and a note is printed (the .o proves the source is
#                          correct; link on the box).
#
# Run inside the dev image (CPU-only, no --runtime=habana), e.g.:
#   docker run --rm -v $HOME/AI/mmel:/work -w /work vllm-gaudi:next bash build.sh
# or directly on the box (libSynapse.so is in /usr/lib/habanalabs).
# =============================================================================
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${HERE}"

CC="${CC:-cc}"
CFLAGS="-O2 -Wall -Wextra -std=c11"

echo "=== [1/2] libsynfence.so (LD_PRELOAD host-fence interposer) ==="
set -x
${CC} ${CFLAGS} -fPIC -shared -o libsynfence.so syn_fence_count.c -ldl -lpthread
RC1=$?
set +x
if [[ ${RC1} -ne 0 ]]; then echo "FAILED building libsynfence.so"; exit ${RC1}; fi
echo "OK -> ${HERE}/libsynfence.so"
echo

# locate libSynapse.so (the dev image / the box) for the standalone harness.
SYN_LIB_DIR=""
for d in /usr/lib/habanalabs /usr/lib/x86_64-linux-gnu /usr/local/lib /tmp/hl_check; do
  if [[ -f "${d}/libSynapse.so" ]]; then SYN_LIB_DIR="${d}"; break; fi
done
if [[ -z "${SYN_LIB_DIR}" ]]; then
  FOUND="$(find / -name libSynapse.so 2>/dev/null | head -1)"
  [[ -n "${FOUND}" ]] && SYN_LIB_DIR="$(dirname "${FOUND}")"
fi

echo "=== [2/2] w3_route2 (standalone route-2 harness) ==="
echo "  libSynapse dir: ${SYN_LIB_DIR:-<not found>}"
# always compile the object first (proves the source compiles even with no libSynapse)
set -x
${CC} ${CFLAGS} -c w3_route2.c -o w3_route2.o
RC2=$?
set +x
if [[ ${RC2} -ne 0 ]]; then echo "FAILED compiling w3_route2.c"; exit ${RC2}; fi

if [[ -n "${SYN_LIB_DIR}" ]]; then
  set -x
  ${CC} ${CFLAGS} w3_route2.c -lm \
    -L "${SYN_LIB_DIR}" -lSynapse -Wl,-rpath,"${SYN_LIB_DIR}" \
    -o w3_route2
  RC3=$?
  set +x
  if [[ ${RC3} -eq 0 ]]; then
    echo "OK -> ${HERE}/w3_route2  (linked libSynapse @ ${SYN_LIB_DIR})"
  else
    echo "FAILED linking w3_route2 (rc=${RC3}); the object w3_route2.o is built — link on the box."
    exit ${RC3}
  fi
else
  echo "NOTE: libSynapse.so not found here; built w3_route2.o only."
  echo "      On the box, link with:"
  echo "        ${CC} ${CFLAGS} w3_route2.c -lm -L/usr/lib/habanalabs -lSynapse \\"
  echo "          -Wl,-rpath,/usr/lib/habanalabs -o w3_route2"
fi

echo
echo "=== artifacts ==="
ls -la libsynfence.so w3_route2 w3_route2.o 2>/dev/null
echo
echo "Next: ON THE BOX, capture the recipe + run the proof — see RUN_ONCARD_W3.md"
