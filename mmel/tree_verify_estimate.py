#!/usr/bin/env python3
"""
CARD-FREE tree-verify acceptance + tok/s estimator for the GLM-5.2 NATIVE MTP head.
Every number grounded in the REAL dump /mnt/data1/recipe_cache/mtp_dump_aux (101 shards,
206,855 positions: the target model's per-position top-32 distribution along GLM-5.2's OWN
greedy generations) + the measured serve anchors.

MEASURED ANCHORS (sources in repo):
  a1_native = 0.69          native MTP depth-1 accept            (head_factory/glm52/config.train*.json "native ~0.69")
  alen_native_d3 = 2.26     native depth-3 mean-accept-len       (models/glm52.env, measured serve)
  EAGLE pos-1 recall: top1=0.288, top8=0.57   (only measured DRAFT top-b shape) (TTT_TUNE_DESIGN.md)
  device: step 68.8ms@bs1 (fence-bound), device-busy floor 14.7ms, K tokens FREE on device to ~32
          (SINGLE_STREAM_IDLE_ANALYSIS.md); served native-d3 ~16 tok/s => spec cycle 2.26/16=141ms.

DRAFT TOP-b RECALL MODEL (honest):
  EAGLE's measured recall grows ~LOGARITHMICALLY in b: recall_b = r1 + s*ln(b), s=(0.57-0.288)/ln8=0.136.
  i.e. the head's 2nd/3rd guesses catch the truth only SLOWLY (+9.4pp at b=2, +28pp at b=8 over top-1).
  The NATIVE head is BETTER at top-1 (0.69 vs 0.288) but therefore has LESS multiplicative headroom
  (recall<=1). We carry the SAME measured marginal-gain SHAPE (the head's runner-up ranking ability) and
  apply it as ADDITIVE pp-gain to native a1, capped at the target's own cum_b ceiling and at 1.0. This is
  conservative-to-central; we also report an OPTIMISTIC variant (native keeps the full EAGLE *ratio*).
"""
import torch, glob, math, json
import torch.nn.functional as Fn

DUMP='/mnt/data1/recipe_cache/mtp_dump_aux'
A1=0.69; ALEN_D3=2.26
EAGLE_R1,EAGLE_R8=0.288,0.57
S_LOG=(EAGLE_R8-EAGLE_R1)/math.log(8)     # 0.136 measured marginal-recall slope in ln(b)

# device / cost model
STEP_BS1=68.8e-3
DEV_FLOOR=14.7e-3
MME_PER_TOK=(0.45e-3)/31.0                 # +0.45ms over T:1->32 (idle-analysis verify table)
SPEC_CYCLE_NATIVE=ALEN_D3/16.0            # 141ms measured native-d3 spec cycle (T=4)
STOCK_PER_TOK=(SPEC_CYCLE_NATIVE-STEP_BS1)/3.0   # stock per-extra-token cost (draft fwd+host), T:1->4
ENG_DRAFT_PER_NODE=0.05e-3                 # head fwd + lm_head per tree node in the engine (small)

def load_dump(n=101):
    fs=sorted(glob.glob(f'{DUMP}/*.pt'))[:n]; P=[]
    for f in fs:
        d=torch.load(f,map_location='cpu',weights_only=False)
        P.append(Fn.softmax(d['topk_logits'].float(),dim=-1))
    return torch.cat(P)

def main():
    P=load_dump(); N=P.shape[0]; cum=P.cumsum(-1).clamp(0,1); t1=P[:,0]
    cum_b={b: float(cum[:,b-1].mean()) for b in range(1,33)}   # target ceiling cum mass
    print(f"[dump] positions={N} mean_target_top1={float(t1.mean()):.4f} "
          f"top1>0.9={float((t1>0.9).float().mean()):.3f} top1<0.5={float((t1<0.5).float().mean()):.3f}")
    print(f"[dump] target cum mass: b1={cum_b[1]:.3f} b2={cum_b[2]:.3f} b4={cum_b[4]:.3f} "
          f"b8={cum_b[8]:.3f} b16={cum_b[16]:.3f}  (perfect-head recall ceiling)")

    # ---- native depth-1 top-b recall, two variants ----
    def recall_central(b):   # additive measured pp-gain, capped by target ceiling & 1.0
        gain = S_LOG*math.log(b)        # measured marginal recall over top-1
        return min(A1+gain, cum_b[b], 1.0)
    def recall_optim(b):     # native keeps full EAGLE multiplicative ratio (recall_b/recall_1), capped
        ratio = (EAGLE_R1+S_LOG*math.log(b))/EAGLE_R1
        return min(A1*ratio, cum_b[b], 1.0)
    for nm,fn in [('CENTRAL',recall_central),('OPTIM',recall_optim)]:
        print(f"[recall-{nm}] "+" ".join(f"b{b}={fn(b):.3f}" for b in [1,2,3,4,6,8]))

    # ---- depth decay: fit dd so LINEAR (b=1) chain reproduces 2.26 @ d3 (per chosen recall fn) ----
    def fit_dd(recall):
        def lin(dd):
            al=1.0;pr=1.0
            for j in range(3):
                aj=min(recall(1)*(dd**j),1.0); pr*=aj; al+=pr
            return al
        lo,hi=0.2,1.0
        for _ in range(80):
            dd=(lo+hi)/2
            if lin(dd)>ALEN_D3: hi=dd
            else: lo=dd
        return (lo+hi)/2

    def tree_alen(recall, dd, b, depth, decay_branch=True):
        # greedy verify: at depth j the unique target-argmax is among the b drafts w.p. recall_b(depth j).
        # depth decay multiplies the head's lock; we decay the WHOLE recall_b toward 1/V (chance) by dd^j on
        # the part above chance. Simplest faithful: scale (recall_b - 0) by dd^j (head degrades uniformly).
        al=1.0; pr=1.0
        for j in range(depth):
            rb=recall(b)*(dd**j) if decay_branch else recall(b)
            rb=min(rb,1.0); pr*=rb; al+=pr
        return al

    def full_T(b,depth): return sum(b**i for i in range(depth+1))
    def tps_stock(al,T): return al/(STEP_BS1+STOCK_PER_TOK*(T-1))
    def tps_eng(al,T):   return al/(DEV_FLOOR+MME_PER_TOK*T+ENG_DRAFT_PER_NODE*(T-1))

    for nm,recall in [('CENTRAL',recall_central),('OPTIM',recall_optim)]:
        dd=fit_dd(recall)
        lin_a=[min(recall(1)*(dd**j),1.0) for j in range(6)]
        print(f"\n############### {nm} MODEL  (dd={dd:.3f}, linear a=[{','.join(f'{x:.3f}' for x in lin_a[:5])}], "
              f"linear alen_d3={tree_alen(recall,dd,1,3):.3f}) ###############")
        print(f"{'b':>2}{'d':>3}{'T':>6}{'acc_len':>9}{'gain×':>7}{'tps_stk':>8}{'tps_eng':>8}")
        rows=[]
        for b in [1,2,3,4,6,8]:
            for d in [2,3,4,5,6]:
                T=full_T(b,d)
                if T>96: continue
                al=tree_alen(recall,dd,b,d)
                rows.append((b,d,T,al,tps_stock(al,T),tps_eng(al,T)))
                print(f"{b:>2}{d:>3}{T:>6}{al:>9.3f}{al/ALEN_D3:>7.2f}{tps_stock(al,T):>8.1f}{tps_eng(al,T):>8.1f}")
        be=max(rows,key=lambda r:r[5]); bs=max(rows,key=lambda r:r[4])
        print(f"[KNEE-eng] b={be[0]} d={be[1]} T={be[2]} acc_len={be[3]:.3f} gain×{be[3]/ALEN_D3:.2f} -> {be[5]:.1f} tok/s")
        print(f"[KNEE-stk] b={bs[0]} d={bs[1]} T={bs[2]} acc_len={bs[3]:.3f} -> {bs[4]:.1f} tok/s")
        print("  pruned budgets (best acc_len with full-T<=budget):")
        for bud in [8,16,32,48,64]:
            cand=[r for r in rows if r[2]<=bud]
            if not cand: continue
            bb=max(cand,key=lambda r:r[3])
            print(f"    T<={bud:>2}: (b{bb[0]},d{bb[1]}) acc_len={bb[3]:.3f} gain×{bb[3]/ALEN_D3:.2f} "
                  f"tps_eng={tps_eng(bb[3],bud):.1f} tps_stk={tps_stock(bb[3],bud):.1f}")

    # ---- absolute ceiling: perfect head (recall_b = target cum_b, no decay) ----
    print("\n############### CEILING — perfect head (recall_b=target cum_b, NO depth decay) ###############")
    def ceil_alen(b,depth):
        al=1.0;pr=1.0
        for _ in range(depth): pr*=cum_b[min(b,32)]; al+=pr
        return al
    for b in [1,2,4,8]:
        s=" ".join(f"d{d}:{ceil_alen(b,d):.2f}" for d in [3,5,8])
        print(f"  b={b}: {s}")

if __name__=='__main__': main()
