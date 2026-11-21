#!/usr/bin/env python3
# Deeper split of the decode Kineto trace for the MTP step. Run INSIDE the container:
#   docker exec vllm-glm52-mtp-bsgt1 python3 /opt/hpu-moe-ext/../trace_split.py <trace.json> <nsteps>
# (or copy this into the container path). Buckets:
#   - device-op table (ranked, ms/step, calls/step) -> the on-device cost (verify + drafts + dequant + AR)
#   - CPU-op table (host work) -> dispatch / rebuild / python
#   - host-sync hunt: every d2h/memcpy/.cpu()/synchronize/item/tolist with its ms + count
#   - all-reduce / collective count + ms (the latency-bound TP comms)
#   - gather / index_select count (the routed-MoE gather)
#   - the WALL: min start -> max end of the captured window, vs sum(device) and sum(cpu), to see overlap
import json, collections, sys

trace = sys.argv[1]
NS = float(sys.argv[2]) if len(sys.argv) > 2 else 20.0
d = json.load(open(trace))
ev = d.get('traceEvents', []) if isinstance(d, dict) else d

dev = collections.defaultdict(lambda: [0.0, 0])
cpu = collections.defaultdict(lambda: [0.0, 0])
sync = collections.defaultdict(lambda: [0.0, 0])
coll = collections.defaultdict(lambda: [0.0, 0])
gath = collections.defaultdict(lambda: [0.0, 0])
devtot = cputot = 0.0
tmin = float('inf'); tmax = 0.0
dev_span_min = float('inf'); dev_span_max = 0.0

for e in ev:
    if not isinstance(e, dict) or e.get('ph') != 'X':
        continue
    nm = e.get('name', '?'); cat = str(e.get('cat', '')).lower()
    dur = e.get('dur', 0) or 0; ts = e.get('ts', 0) or 0
    low = nm.lower()
    isdev = any(k in cat for k in ('kernel', 'hpu', 'gpu', 'device')) and 'runtime' not in cat
    tmin = min(tmin, ts); tmax = max(tmax, ts + dur)
    if isdev:
        dev[nm][0] += dur; dev[nm][1] += 1; devtot += dur
        dev_span_min = min(dev_span_min, ts); dev_span_max = max(dev_span_max, ts + dur)
    else:
        cpu[nm][0] += dur; cpu[nm][1] += 1; cputot += dur
    if any(k in low for k in ('memcpy', 'dtoh', 'd2h', '_to_copy', 'copy_', 'synchronize',
                              'tolist', 'item', '_local_scalar', '.cpu', 'htod', 'h2d')):
        sync[nm][0] += dur; sync[nm][1] += 1
    if any(k in low for k in ('allreduce', 'all_reduce', 'reduce_scatter', 'all_gather',
                              'allgather', 'hccl', 'collective', 'nccl', 'broadcast')):
        coll[nm][0] += dur; coll[nm][1] += 1
    if any(k in low for k in ('gather', 'index_select', 'index', 'scatter', 'embedding')):
        gath[nm][0] += dur; gath[nm][1] += 1


def table(title, dd, tot, n=18):
    print(f"\n=== {title} ===")
    print(f'{"ms":>9} {"ms/step":>8} {"%":>6} {"calls":>7} {"c/step":>7}  op')
    for nm, (us, c) in sorted(dd.items(), key=lambda x: -x[1][0])[:n]:
        print(f'{us/1000:9.1f} {us/1000/NS:8.2f} {100*us/tot if tot else 0:5.1f}% {c:7d} {c/NS:7.1f}  {nm[:52]}')


wall = (tmax - tmin) / 1000.0
devspan = (dev_span_max - dev_span_min) / 1000.0
print(f"WINDOW wall = {wall:.1f}ms over {NS:.0f} steps = {wall/NS:.1f} ms/step (captured)")
print(f"sum(device-op) = {devtot/1000:.1f}ms = {devtot/1000/NS:.1f} ms/step | device-span = {devspan:.1f}ms = {devspan/NS:.1f} ms/step")
print(f"sum(cpu-op)    = {cputot/1000:.1f}ms = {cputot/1000/NS:.1f} ms/step (host; overlaps device if pipelined)")
table("DEVICE ops (verify+drafts+dequant+AR live here)", dev, devtot)
table("CPU/host ops (dispatch/rebuild/python)", cpu, cputot)
table("HOST-SYNC (d2h/memcpy/.cpu/synchronize/item/tolist — the sampler tax)", sync, max(sum(v[0] for v in sync.values()), 1))
table("COLLECTIVES (all-reduce/all-gather/hccl — latency-bound TP comms)", coll, max(sum(v[0] for v in coll.values()), 1))
table("GATHER/INDEX/SCATTER/EMBED (routed-MoE gather + index ops)", gath, max(sum(v[0] for v in gath.values()), 1))
