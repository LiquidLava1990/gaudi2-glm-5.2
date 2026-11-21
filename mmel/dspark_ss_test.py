#!/usr/bin/env python3
"""
DSpark-style confidence-scheduled spec-decode for GLM-5.2 / Gaudi-2 — CPU test harness.

DESIGN: the decisive question is "does verifying a *small confidence-scheduled* block
(instead of the full B=45 tree) beat base 15.8 tok/s?". The ALGORITHM is hardware-
independent and validated here on CPU; only TWO numbers must come from the box.

CPU-VALIDATED HERE (run self_test()):
  confident_prefix_length() : DSpark's draft-block truncation (verbatim logic, draft_ops.py)
  tau(B,p)                  : E[accepted tokens] for a chain, per-token accept prob p
  throughput(B)             : tok/s for a given verify-length B
  optimal_B()               : DSpark's hardware-aware scheduler = argmax_B throughput(B)
  predict_from_anchors()    : brackets the answer from our 2 measured points (bs1=63ms, bs45=213ms)

MUST BE MEASURED ON-CARD (the 2 unknowns; everything else is decided):
  A. step_ms[B] : tree-verify STEP time (draft+verify+sample) at chain-budget B in {1,2,4,8,16,32}
  B. accept[B]  : running_mean_accept_len at each B
  Then: optimal_B(step_ms, accept) -> max tok/s. If > 15.8 => SPEC WINS (was a scheduling bug, not a wall).

ON-CARD PROTOCOL (see measure_protocol()).
"""
import math

BASE_TOK_S = 15.8           # GLM-5.2 SS champion (bs=1)
TV1_MS     = 1000.0/BASE_TOK_S   # 63.3 ms  = base decode step = T_verify(bs=1)
TV45_MS    = 213.0          # measured: union clean step at bs=45 (drafting ~free) = T_verify(45)

# ---------- DSpark's confidence truncation (verbatim from deepspec/eval/dspark/draft_ops.py) ----------
def confident_prefix_length(confidence_logits, block_size, threshold):
    """confidence_logits: list of per-position logits. Truncate at first below sigmoid(thr)."""
    if threshold <= 0.0:
        return int(block_size)
    sig = [1/(1+math.exp(-x)) for x in confidence_logits[:block_size]]
    for i, s in enumerate(sig):
        if s < threshold:
            return i
    return int(block_size)

# ---------- accept model: chain, per-token accept prob p -> E[accepted]+bonus ----------
def tau(B, p):
    if p >= 1.0: return 1.0 + B
    if p <= 0.0: return 1.0
    return 1.0 + p*(1.0 - p**B)/(1.0 - p)

# ---------- throughput for verify-length B, given a step-time function ----------
def throughput(B, step_ms_fn, p):
    return 1000.0 * tau(B, p) / step_ms_fn(B)   # tok/s

def optimal_B(step_ms_fn, p, max_B=32):
    best = (0.0, 0)
    for B in range(1, max_B+1):
        t = throughput(B, step_ms_fn, p)
        if t > best[0]: best = (t, B)
    return best  # (tok_s, B)

# ---------- step-time models fit to our 2 anchors (T_verify only; add draft separately) ----------
def _b_affine(B): a_b=(TV45_MS-TV1_MS)/44.0; return (TV1_MS-a_b)+a_b*B          # launch-bound (optimistic)
def _b_power(B):  al=math.log(TV45_MS/TV1_MS)/math.log(45); return TV1_MS*(B**al)  # compute-bound (pessimistic)

def predict_from_anchors(p=0.68, draft_frac=0.30):
    """draft_frac = drafter cost as fraction of a base step (DSpark cheap head ~0.2-0.35; our MTP ~1.2)."""
    out = {}
    for name, Tv in [("optimistic(launch-bound)", _b_affine), ("pessimistic(compute-bound)", _b_power)]:
        step = lambda B: draft_frac*TV1_MS + Tv(B)
        tok_s, B = optimal_B(step, p)
        out[name] = (tok_s, B, tok_s/BASE_TOK_S)
    return out

# ---------- consume ON-CARD measurements -> the real verdict ----------
def verdict_from_measured(step_ms, accept):
    """step_ms,accept: dict {B: value}. Uses MEASURED step (already includes real draft+verify)."""
    best = (0.0, 0)
    rows = []
    for B in sorted(step_ms):
        ts = 1000.0*accept[B]/step_ms[B]
        rows.append((B, step_ms[B], accept[B], ts, ts/BASE_TOK_S))
        if ts > best[0]: best = (ts, B)
    win = best[0] > BASE_TOK_S
    return rows, best, win

def measure_protocol():
    return """
ON-CARD MEASUREMENT (turns this prediction into yes/no; ~3-4 serves of our FIXED tree-verify):
  For B in {2,4,8,16}  (chain = widths of all 1s, depth B; budget B):
    MODEL_ENV_EXTRA="-e HPU_TREE_VERIFY_KVCOMMIT=scratch-commit -e HPU_TREE_WIDTHS=<B ones> \\
                     -e HPU_TREE_BUDGET=<B> -e HPU_STEP_TIMER=1 -e HPU_STEP_TIMER_N=30" \\
      ./containers.sh on glm52-mtp-tree-fix
    -> record  exec_med (ms)  and  running_mean_accept_len  ==> step_ms[B], accept[B]
  Base (no spec): HPU_TREE_VERIFY=0  -> 15.8 tok/s anchor (B=1, accept=1).
  Then: rows,best,win = verdict_from_measured(step_ms, accept).  win == (best tok/s > 15.8).
  (The cheap drafter is the 2nd lever: if our MTP-draft makes step too big, the WIN needs a
   trained DSpark Markov head — but this sweep first proves whether ANY B beats base.)
"""

def self_test():
    f=0
    # truncation
    assert confident_prefix_length([3,3,3,3], 4, 0.0)==4
    assert confident_prefix_length([3,3,-5,3], 4, 0.5)==2      # pos2 sigmoid<0.5 -> truncate at 2
    assert confident_prefix_length([3,3,3,3], 4, 0.9)==4       # all >0.9 -> full
    assert confident_prefix_length([-5,3,3,3], 4, 0.5)==0
    # tau
    assert abs(tau(8,0.0)-1.0)<1e-9 and abs(tau(5,1.0)-6.0)<1e-9
    assert tau(8,0.7) > tau(4,0.7) > tau(2,0.7)               # monotone in B
    assert tau(8,0.75) > tau(8,0.6)                            # monotone in p
    # optimal_B must NOT pick the full 45 under our curves, and must beat base in optimistic
    o = predict_from_anchors(p=0.68, draft_frac=0.30)
    assert o["optimistic(launch-bound)"][1] <= 12              # picks a SMALL block, not 45
    assert o["optimistic(launch-bound)"][2] > 1.3              # optimistic is a clear win
    # measured-path sanity: a flat-ish curve that wins
    rows,best,win = verdict_from_measured({1:63,4:80,8:100,16:150},{1:1.0,4:2.6,8:3.0,16:3.3})
    assert win and best[1] in (4,8)
    print("  self_test: ALL PASS (truncation, tau, scheduler, measured-path)")
    return f==0

if __name__ == "__main__":
    print("="*74); print("DSpark-style confidence-scheduled SS — CPU test harness"); print("="*74)
    self_test()
    print(f"\nanchors: base {BASE_TOK_S} tok/s (bs1 {TV1_MS:.1f}ms), bs45 {TV45_MS:.0f}ms")
    print("\nPREDICTION from our 2 anchors (brackets the unknown verify curve):")
    for draft_frac, lbl in [(0.25,"cheap DSpark Markov head"), (1.20,"our EXISTING MTP head (expensive)")]:
        print(f"  drafter = {lbl} (~{draft_frac:.2f}x step):")
        for name,(ts,B,x) in predict_from_anchors(p=0.68, draft_frac=draft_frac).items():
            tag = "WIN" if x>1.0 else "loss"
            print(f"    {name:28s}: best {ts:5.1f} tok/s @ verify-len B={B:2d}  = {x:.2f}x base   [{tag}]")
    print("\n  => decision rests on (a) the real verify curve, (b) the drafter cost.")
    print("     cheap drafter -> 1.3-2.4x ; our MTP drafter -> marginal. Both need the on-card curve to pin.")
    print(measure_protocol())
