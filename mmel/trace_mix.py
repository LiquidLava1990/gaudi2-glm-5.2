import json, sys, collections
def fam(n):
    if n.startswith("fused_kernel"): return "int4_dequant"
    if n.startswith("GEMM") or n.startswith("BatchGemm"): return "GEMM"
    if n.startswith("gather"): return "gather"
    if "Dma" in n or "emcpy" in n or "pdma" in n: return "DMA"
    if "hccl" in n: return "collective"
    if "bitonic" in n or "arg_max" in n or "reduce" in n: return "sampler/topk"
    return "other"
def union(iv):
    iv=sorted(iv); tot=0; cs=ce=None
    for s,e in iv:
        if cs is None: cs,ce=s,e
        elif s<=ce: ce=max(ce,e)
        else: tot+=ce-cs; cs,ce=s,e
    if cs is not None: tot+=ce-cs
    return tot
for p in sys.argv[1:]:
    try: d=json.load(open(p))
    except Exception as ex: print(f"{p}: {ex}"); continue
    ev=d.get("traceEvents",[]); devpid=None
    for e in ev:
        if e.get("ph")=="M" and e.get("name")=="process_name" and "device:HPU" in str(e.get("args",{}).get("name","")): devpid=e["pid"]; break
    dur=collections.Counter(); iv=[]; argmax=0
    for e in ev:
        if e.get("pid")==devpid and e.get("ph")=="X" and "dur" in e:
            dur[fam(e["name"])]+=e["dur"]; iv.append((e["ts"],e["ts"]+e["dur"]))
            if "arg_max" in e["name"]: argmax+=1
    if not iv: print(f"{p.split('/')[-2]}: no device events"); continue
    span=max(b for _,b in iv)-min(a for a,_ in iv); busy=union(iv); tot=sum(dur.values())
    nm=p.split('/')[-2]
    print(f"{nm:24s} win={span/1000:6.1f}ms BUSY={100*busy/span:4.1f}%  | "
          + " ".join(f"{k}={100*dur[k]/tot:4.1f}%" for k in ['int4_dequant','gather','GEMM','collective','sampler/topk','DMA'])
          + f"  argmax_ev={argmax}")
