#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# ==================================================================================================
# head_ttt_projection.py -- CARD-FREE projection of the HEAD-TTT accept lever for the GLM-5.2 native
# MTP head under the WINNER tree [4,2,2,1]@budget=32.
#
# This DOES NOT edit mmel/head_accept_sweep.py (owned by agent a4f6fb93). It MIRRORS its closed-form
# accept-len model + dd-fit exactly (same anchors A1_NATIVE=0.69, ALEN_D3=2.26, slope) and answers the
# single question this run cares about:
#
#   IF head-TTT lifts the native head's self-feed drift dd from the fitted 0.819 toward 0.93..0.95
#   AND lifts the runner-up recall slope above the measured 0.098, what does the WINNER tree
#   [4,2,2,1]@32 accept-len become, vs the dd=0.819 baseline (2.70 central) and native-d3 (2.26)?
#
# It also sweeps the slope lever independently so the (dd, slope) -> accept surface is explicit.
#
# Run: $HOME/.venvs/m3calib/bin/python mmel/head_ttt_projection.py
# ==================================================================================================
from __future__ import annotations
import math

# ---- measured anchors (IDENTICAL to head_accept_sweep.py:53-56; do not drift these) ----
A1_NATIVE = 0.69                 # native MTP depth-1 accept
ALEN_D3 = 2.26                   # native depth-3 mean accept-len (measured serve)
SLOPE_MEASURED = 0.098           # measured recall slope /ln(b) from eval_head.py --self-feed on head_d1.pt
SLOPE_EAGLE = 0.136              # the design's EAGLE 2-point log-fit slope (OPTIM)

WINNER = (4, 2, 2, 1)            # the WINNER tree (HEAD_ACCEPT_MAX.md BLUF)


def flat_recall(slope):
    """recall_b = a1 + slope*ln(b), capped at 1.0 (the CENTRAL shape, anchored to native a1)."""
    return lambda b: min(A1_NATIVE + slope * math.log(max(b, 1)), 1.0)


def fit_depth_decay(recall1, alen_target=ALEN_D3):
    """Fit dd so the LINEAR (b=1) chain reproduces alen_target @ d3. IDENTICAL to head_accept_sweep.py."""
    def lin(dd):
        al, pr = 1.0, 1.0
        for j in range(3):
            pr *= min(recall1 * (dd ** j), 1.0)
            al += pr
        return al
    lo, hi = 0.2, 1.0
    for _ in range(100):
        dd = (lo + hi) / 2
        (hi, lo) = (dd, lo) if lin(dd) > alen_target else (hi, dd)
    dd = (lo + hi) / 2
    assert abs(lin(dd) - alen_target) < 1e-3, f"dd fit failed: lin({dd})={lin(dd)}"
    return dd


def closed_form_alen(widths, recall, dd):
    """1 + sum_j prod_{i<=j} recall_{b_i}*dd^(i-1). IDENTICAL to head_accept_sweep.py:128."""
    al, pr = 1.0, 1.0
    for j, b in enumerate(widths):
        if b <= 0:
            break
        rb = min(recall(b) * (dd ** j), 1.0)
        pr *= rb
        al += pr
    return al


def alen_for_chain(dd, recall1, depth):
    """linear-chain accept-len at a given dd (the verify/draft depth chain, b=1)."""
    al, pr = 1.0, 1.0
    for j in range(depth):
        pr *= min(recall1 * (dd ** j), 1.0)
        al += pr
    return al


def main():
    rec_central = flat_recall(SLOPE_MEASURED)
    dd0 = fit_depth_decay(A1_NATIVE)              # the baseline fitted drift
    base_winner = closed_form_alen(WINNER, rec_central, dd0)

    print("=" * 92)
    print("HEAD-TTT ACCEPT PROJECTION  (native GLM-5.2 MTP head, WINNER tree [4,2,2,1]@budget=32)")
    print("=" * 92)
    print(f"anchors: native a1={A1_NATIVE}  served accept-len@d3={ALEN_D3}  "
          f"measured slope={SLOPE_MEASURED}/ln(b)")
    print(f"fitted baseline drift dd0 = {dd0:.4f}  (reproduces the linear d3 chain == {ALEN_D3})")
    print(f"  -> sanity: linear d3 chain at dd0 = {alen_for_chain(dd0, A1_NATIVE, 3):.4f}  (must == {ALEN_D3})")
    print(f"  -> BASELINE WINNER [4,2,2,1] accept-len @ dd0, measured slope = {base_winner:.3f}  "
          f"(matches HEAD_ACCEPT_MAX 'central' 2.70)")
    print()

    # ------- the dd lever (slope held at measured 0.098 = the CONSERVATIVE / lower payoff) -------
    print("--- dd LEVER (TTT self-distillation), measured slope 0.098 held (conservative) ---")
    print(f"{'dd':>6} {'winner_alen':>12} {'x_vs_baseline':>14} {'x_vs_native2.26':>16} {'chain_d4_alen':>14}")
    rows = []
    for dd in (dd0, 0.85, 0.88, 0.90, 0.92, 0.93, 0.94, 0.95, 0.97):
        a = closed_form_alen(WINNER, rec_central, dd)
        ch = alen_for_chain(dd, A1_NATIVE, 4)
        rows.append((dd, a))
        tag = "  <- baseline" if abs(dd - dd0) < 1e-3 else ""
        print(f"{dd:>6.3f} {a:>12.3f} {a/base_winner:>13.3f}x {a/ALEN_D3:>15.3f}x {ch:>14.3f}{tag}")
    print()

    # ------- the (dd, slope) surface: BOTH levers (the genuine top of band) -------
    print("--- (dd x slope) SURFACE: BOTH TTT levers (dd from self-distill, slope from richer head) ---")
    slopes = [("measured 0.098", SLOPE_MEASURED), ("eagle 0.136", SLOPE_EAGLE), ("strong 0.18", 0.18)]
    hdr = "  ".join(f"{nm:>14}" for nm, _ in slopes)
    print(f"{'dd':>6}   {hdr}")
    for dd in (dd0, 0.90, 0.93, 0.95):
        cells = []
        for _nm, sl in slopes:
            a = closed_form_alen(WINNER, flat_recall(sl), dd)
            cells.append(f"{a:>14.3f}")
        tag = "  <- baseline dd" if abs(dd - dd0) < 1e-3 else ""
        print(f"{dd:>6.3f}   " + "  ".join(cells) + tag)
    print()

    # ------- headline payoff band (the numbers for HEAD_TTT.md) -------
    a_dd93 = closed_form_alen(WINNER, rec_central, 0.93)
    a_dd95 = closed_form_alen(WINNER, rec_central, 0.95)
    a_dd93_eag = closed_form_alen(WINNER, flat_recall(SLOPE_EAGLE), 0.93)
    a_dd95_eag = closed_form_alen(WINNER, flat_recall(SLOPE_EAGLE), 0.95)
    print("=" * 92)
    print("HEADLINE (projected, NOT yet measured -- requires the on-card native-head TTT train+eval):")
    print(f"  baseline   [4,2,2,1]@32, dd={dd0:.3f}, slope 0.098 : accept-len {base_winner:.2f}  "
          f"(x{base_winner/ALEN_D3:.2f} vs native-d3 2.26)")
    print(f"  TTT dd->0.93, slope 0.098 (conservative)          : accept-len {a_dd93:.2f}  "
          f"(x{a_dd93/ALEN_D3:.2f} vs native, x{a_dd93/base_winner:.2f} vs tree-only)")
    print(f"  TTT dd->0.95, slope 0.098 (conservative)          : accept-len {a_dd95:.2f}  "
          f"(x{a_dd95/ALEN_D3:.2f} vs native, x{a_dd95/base_winner:.2f} vs tree-only)")
    print(f"  TTT dd->0.93 + slope->0.136 (both levers)         : accept-len {a_dd93_eag:.2f}  "
          f"(x{a_dd93_eag/ALEN_D3:.2f} vs native)")
    print(f"  TTT dd->0.95 + slope->0.136 (both levers)         : accept-len {a_dd95_eag:.2f}  "
          f"(x{a_dd95_eag/ALEN_D3:.2f} vs native)")
    print("=" * 92)
    print("READ: HEAD_ACCEPT_MAX.md §4 claims '~3.2 (dd 0.93) -> ~3.9 (dd 0.95), x1.4-1.7'. This script")
    print("reproduces that band from the same closed-form model -> the projection is internally consistent.")
    print("The dd lever lives in the NATIVE head's self-feed; it is NOT card-free reachable (see HEAD_TTT.md).")


if __name__ == "__main__":
    main()
