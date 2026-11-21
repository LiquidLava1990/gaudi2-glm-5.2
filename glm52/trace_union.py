#!/usr/bin/env python3
# UNION-interval split: the summed per-op ms double-counts overlapping spans / parallel engines, so it
# can't be read additively against the wall. This computes NON-OVERLAPPING union busy-time on the wall
# timeline for: (1) real device COMPUTE kernels, (2) host-sync (synchronizeEvent), (3) D2H copies,
# (4) all-reduce. Then it splits the wall into device-busy vs host-stall, and counts ops per step.
import json, collections, sys

trace = sys.argv[1]
NS = float(sys.argv[2]) if len(sys.argv) > 2 else 21.0
d = json.load(open(trace))
ev = d.get('traceEvents', []) if isinstance(d, dict) else d

# Real compute kernels: actual TPC/MME work (exclude pure markers like synchronizeEvent/eventRecord/
# enqueue/profiling/allocate which are host-side or instantaneous bookkeeping).
COMPUTE = ('fused_kernel', 'gemm', 'gather_fwd', 'mult_fwd', 'bitonic', 'scatter_fwd', 'index_',
           'softmax', 'silu', 'rope', 'norm', 'add_fwd', 'sub_fwd', 'div_fwd', 'cast', 'convert',
           'matmul', 'bmm', 'dot', 'reduce_fwd', 'exp_fwd', 'sigmoid', 'memset', 'attn', 'sdpa',
           'flash', 'embedding', 'gelu', 'swiglu', 'dequant', 'mma')

def collect(pred):
    iv = []
    for e in ev:
        if not isinstance(e, dict) or e.get('ph') != 'X':
            continue
        nm = e.get('name', '?').lower(); cat = str(e.get('cat', '')).lower()
        dur = e.get('dur', 0) or 0; ts = e.get('ts', 0) or 0
        if dur <= 0:
            continue
        if pred(nm, cat):
            iv.append((ts, ts + dur))
    return iv

def union_ms(iv):
    if not iv:
        return 0.0
    iv.sort()
    tot = 0.0; cs, ce = iv[0]
    for s, e in iv[1:]:
        if s > ce:
            tot += ce - cs; cs, ce = s, e
        else:
            ce = max(ce, e)
    tot += ce - cs
    return tot / 1000.0

isdev = lambda nm, cat: any(k in cat for k in ('kernel', 'hpu', 'gpu', 'device')) and 'runtime' not in cat
compute = lambda nm, cat: isdev(nm, cat) and any(k in nm for k in COMPUTE)
syncev  = lambda nm, cat: 'synchronizeevent' in nm or (isdev(nm, cat) and 'synchronize' in nm)
d2h     = lambda nm, cat: 'd2h' in nm or 'dtoh' in nm or ('copy' in nm and 'd2h' in nm)
d2h2    = lambda nm, cat: 'copy_hpu_lazy_d2h' in nm
allred  = lambda nm, cat: 'allreduce' in nm or 'all_reduce' in nm

# wall
tmin = min((e.get('ts', 0) for e in ev if isinstance(e, dict) and e.get('ph') == 'X'), default=0)
tmax = max(((e.get('ts', 0) + (e.get('dur', 0) or 0)) for e in ev if isinstance(e, dict) and e.get('ph') == 'X'), default=0)
wall = (tmax - tmin) / 1000.0

u_comp = union_ms(collect(compute))
u_sync = union_ms(collect(syncev))
u_d2h  = union_ms(collect(d2h2))
u_ar   = union_ms(collect(allred))
# device-busy = union of ALL device spans (compute + markers that occupy the accel timeline)
u_devall = union_ms(collect(isdev))

print(f"=== UNION-interval split over {NS:.0f} captured steps (wall = {wall:.1f}ms = {wall/NS:.1f} ms/step) ===")
print(f"{'union ms':>10} {'ms/step':>8} {'% wall':>7}  bucket")
for nm, v in [("ALL device-timeline spans", u_devall), ("  real COMPUTE kernels", u_comp),
              ("  synchronizeEvent (host-wait fences)", u_sync), ("  D2H copies (copy_hpu_lazy_D2H)", u_d2h),
              ("  hcclAllReduce", u_ar)]:
    print(f"{v:10.1f} {v/NS:8.2f} {100*v/wall if wall else 0:6.1f}%  {nm}")
print()
print("INTERPRETATION:")
print(f"  device COMPUTE union = {u_comp/NS:.1f} ms/step  (true on-device GEMM/MoE/gather work, serial)")
print(f"  host-stall (wall - device-compute) = {(wall-u_comp)/NS:.1f} ms/step  (sync fences + D2H + dispatch gaps)")
print(f"  of which synchronizeEvent fences (union) = {u_sync/NS:.1f} ms/step, D2H copies = {u_d2h/NS:.1f} ms/step")
