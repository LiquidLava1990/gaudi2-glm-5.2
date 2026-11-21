import json, sys, collections
d=json.load(open(sys.argv[1])); ev=d.get("traceEvents",[])
pidname={}
for e in ev:
    if e.get("ph")=="M" and e.get("name")=="process_name": pidname[e["pid"]]=str(e.get("args",{}).get("name",""))
host=[pid for pid,n in pidname.items() if "Worker" in n or "VLLM" in n]
# also the synapse runtime pid (the one with synchronizeEvent/ExecuteCachedGraph)
def famh(n):
    for key in ["ExecuteCachedGraph","synchronizeEvent","enqueueWith","eventRecord","streamWaitEvent",
                "empty_hpu_lazy","copy_","as_strided","argmax","getRecipeDebugInfo","getDeviceId","hcclAllReduce","mark_step"]:
        if key.lower() in n.lower(): return key
    return n[:22]
# pick pid with the most events (the busy host/runtime pid)
cnt_by_pid=collections.Counter()
for e in ev:
    if e.get("ph")=="X": cnt_by_pid[e["pid"]]+=1
print("event counts by pid:", {f"{p}:{pidname.get(p,'?')[:18]}":c for p,c in cnt_by_pid.most_common(4)})
NFWD=39
for tgt in cnt_by_pid:
    if pidname.get(tgt,"") and ("HPU" in pidname[tgt]): continue  # skip device
    dur=collections.Counter(); cnt=collections.Counter(); ivall=[]
    for e in ev:
        if e.get("pid")==tgt and e.get("ph")=="X" and "dur" in e:
            f=famh(e.get("name","")); dur[f]+=e["dur"]; cnt[f]+=1; ivall.append((e["ts"],e["ts"]+e["dur"]))
    if not ivall or sum(dur.values())<1000: continue
    nm=pidname.get(tgt,"?")[:20]
    print(f"\n=== pid {tgt} ({nm}) — per-forward (÷{NFWD}) ===")
    for f,t in dur.most_common(9):
        print(f"   {t/1000/NFWD:7.2f} ms/fwd  x{cnt[f]//NFWD:<6d} {f}   (total {t/1000:.0f}ms x{cnt[f]})")
