import json, sys, collections
def union(iv):
    iv=sorted(iv); tot=0; cs=ce=None
    for s,e in iv:
        if cs is None: cs,ce=s,e
        elif s<=ce: ce=max(ce,e)
        else: tot+=ce-cs; cs,ce=s,e
    if cs is not None: tot+=ce-cs
    return tot
p=sys.argv[1]; d=json.load(open(p)); ev=d.get("traceEvents",[])
pidname={}; 
for e in ev:
    if e.get("ph")=="M" and e.get("name")=="process_name": pidname[e["pid"]]=str(e.get("args",{}).get("name",""))
dev=[pid for pid,n in pidname.items() if "device:HPU" in n]
host=[pid for pid,n in pidname.items() if "Worker" in n or "VLLM" in n]
def spans(pids):
    iv=[]; argmax=0
    for e in ev:
        if e.get("pid") in pids and e.get("ph")=="X" and "dur" in e:
            iv.append((e["ts"],e["ts"]+e["dur"]))
            if "argmax" in e.get("name","").lower(): argmax+=1
    if not iv: return None
    lo=min(a for a,_ in iv); hi=max(b for _,b in iv)
    return dict(active=union(iv)/1000, window=(hi-lo)/1000, argmax=argmax, n=len(iv))
dv=spans(dev); hs=spans(host)
print("DEVICE pid", dev, dv)
print("HOST   pid", host, hs)
if dv and hs:
    print(f"\n  device-active        = {dv['active']:.0f} ms")
    print(f"  device-WINDOW span   = {dv['window']:.0f} ms   -> duty-cycle (what trace_mix computed) = {100*dv['active']/dv['window']:.1f}%")
    print(f"  HOST-WALL span       = {hs['window']:.0f} ms   -> REAL wall-util = device-active/host-wall = {100*dv['active']/hs['window']:.1f}%")
    print(f"  host argmax (fwds)   = {hs['argmax']}   -> device burst rate = {dv['argmax']/(dv['active']/1000):.1f} fwd/s vs serve rate = {hs['argmax']/(hs['window']/1000):.2f} fwd/s")
