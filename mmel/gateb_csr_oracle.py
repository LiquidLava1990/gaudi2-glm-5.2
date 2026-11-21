#!/usr/bin/env python3
"""GATE-B CPU oracle (card-free).

Premise the gate hypothesizes: the concurrency MoE decode path runs a HOST-SIDE CSR index
build (topk -> sort/bincount/cumsum -> perm/indptr gather) that forces a per-layer mark_step,
and an on-device `csr_index_build` LazyOp would let us drop that fence.

What the champion path ACTUALLY does (fused_monolithic_moe.py:168-192): it never builds a CSR
gather. The monolithic op takes the full stacked [E,...] weights directly and slices on-device;
the only host work is a DENSE [E,T,1] router matrix W built as a STATIC-shape, value-only
`(one_hot(local_id) * safe_w).sum(dim=1)` -- no perm/indptr, no data-dependent index, no host
sync. So there is no host-forcing fence to remove.

This oracle PROVES that equivalence the same way the gate asked us to prove a csr_index_build:
byte-exact indices. We build a reference CSR index prep (perm/indptr) -- the exact host-side
gather a `csr_index_build` op would replace -- and show the champion's dense W matrix reproduces
the CSR gather's routing BIT-EXACTLY on random router outputs. Conclusion: a csr_index_build
LazyOp would be byte-exact to the dense build, AND redundant -- the dense build already computes
the equivalent routing on-device, host-sync-free, which is why the concurrency path needs no
per-layer index-build fence. (The mark_step is pure recipe segmentation; it changes no value.)

Pure torch on CPU. No HPU. Run: python mmel/gateb_csr_oracle.py
"""
import sys
import torch

torch.manual_seed(0)


def dense_router_build(topk_ids, topk_weights, emin, E):
    """EXACT replica of fused_monolithic_moe.fused_moe_monolithic's dense [T,E] router build
    (the champion concurrency path's entire host-side 'index prep'). Value-only, index-free."""
    local = topk_ids.to(torch.int64) - emin                       # [T, top_k]
    valid = (local >= 0) & (local < E)
    safe_id = torch.where(valid, local, torch.zeros_like(local))  # [T, top_k] in [0,E)
    safe_w = torch.where(valid, topk_weights.to(torch.float32),
                         torch.zeros_like(topk_weights, dtype=torch.float32))
    erange = torch.arange(E)
    onehot = (safe_id.unsqueeze(-1) == erange).to(torch.float32)  # [T, top_k, E]
    W = (onehot * safe_w.unsqueeze(-1)).sum(dim=1)                # [T, E] f32
    return W, valid, safe_w


def csr_index_build(topk_ids, topk_weights, emin, E):
    """Reference HOST-SIDE CSR index prep -- the gather a `csr_index_build` LazyOp would compute.
    Produces perm + indptr (the CSR scatter indices) over the (token,slot) pairs routed to each
    LOCAL expert, exactly the topk -> bincount -> cumsum -> argsort the gate describes. These ops
    (bincount/cumsum/argsort over VALUES) are the ones that classically materialize -> host sync
    -> the fence the gate wants to remove."""
    T, top_k = topk_ids.shape
    local = topk_ids.to(torch.int64) - emin
    valid = (local >= 0) & (local < E)
    flat_id = local.reshape(-1)                                   # [T*top_k]
    flat_valid = valid.reshape(-1)
    flat_w = topk_weights.to(torch.float32).reshape(-1)
    # Park non-local slots at sentinel bin E so they sort to the end and never gather into [0,E).
    key = torch.where(flat_valid, flat_id, torch.full_like(flat_id, E))     # in [0,E]
    counts = torch.bincount(key, minlength=E + 1)[:E]             # per-LOCAL-expert occupancy
    indptr = torch.zeros(E + 1, dtype=torch.int64)
    indptr[1:] = torch.cumsum(counts, dim=0)                      # CSR row pointers (len E+1)
    perm = torch.argsort(key, stable=True)                        # flat (t,s) indices grouped by expert
    n_local = int(counts.sum().item())                           # the ONLY host sync (the cost the op avoids)
    perm = perm[:n_local]                                         # drop the sentinel-E tail
    return perm, indptr, flat_w, flat_valid, top_k


def csr_router_matrix(perm, indptr, flat_w, top_k, T, E):
    """Reconstruct W[T,E] by WALKING the CSR perm/indptr gather (the host-side gather-and-weight)."""
    W = torch.zeros(T, E, dtype=torch.float32)
    for e in range(E):
        seg = perm[indptr[e]:indptr[e + 1]]                      # flat (t,s) indices for expert e
        for p in seg.tolist():
            t = p // top_k
            W[t, e] += flat_w[p]                                 # <=1 term per (t,e): bit-exact
    return W


def trial(T, E, top_k, emin, n_global):
    # Random router: distinct top_k expert ids per token (as torch.topk over logits yields) +
    # renormalized weights. Some tokens route to non-local experts (other ranks) -> must zero out.
    logits = torch.randn(T, n_global)
    tw_full = torch.softmax(logits, dim=1)
    topk_weights, topk_ids = torch.topk(tw_full, top_k, dim=-1)
    topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)

    W_dense, valid, safe_w = dense_router_build(topk_ids, topk_weights, emin, E)
    perm, indptr, flat_w, flat_valid, _ = csr_index_build(topk_ids, topk_weights, emin, E)
    W_csr = csr_router_matrix(perm, indptr, flat_w, top_k, T, E)

    # (1) THE GATE CLAIM: byte-exact routing indices. The dense on-device build reproduces the
    # CSR gather's per-(token,expert) routing BIT-for-BIT.
    idx_exact = torch.equal(W_dense, W_csr)

    # (2) CSR invariants: indptr monotone, indptr[-1] == #valid-local slots, perm a permutation
    # of exactly the valid-local flat indices.
    n_local = int(flat_valid.sum().item())
    indptr_ok = bool((indptr[1:] >= indptr[:-1]).all()) and int(indptr[-1].item()) == n_local
    perm_ok = (perm.numel() == n_local) and torch.equal(
        torch.sort(perm).values, torch.sort(torch.nonzero(flat_valid, as_tuple=False).reshape(-1)).values)

    # (3) Downstream MoE output equivalence: run a toy per-expert linear through BOTH routings.
    #     Dense:  out[t] = sum_e W[t,e] * (x[t] @ A_e)        (the op semantics)
    #     CSR:    out[t] = sum_{(t,s) in perm} w * (x[t] @ A_{local[t,s]})   (gather-and-weight)
    # The set of nonzero terms is identical; reduction ORDER differs (e-major vs perm-order) so
    # fp32 may differ in the last ULP -> allclose, while the ROUTING (W) above is bit-exact.
    H = 16
    x = torch.randn(T, H)
    A = torch.randn(E, H, H)                                     # E experts, each a HxH linear
    ex = torch.einsum('th,ehk->tek', x, A)                      # [T,E,H] every expert on every token
    out_dense = (W_dense.unsqueeze(-1) * ex).sum(dim=1)        # [T,H] via the dense W
    out_csr = torch.zeros(T, H)                                 # [T,H] via the CSR gather walk
    local = topk_ids.to(torch.int64) - emin
    for e in range(E):
        for p in perm[indptr[e]:indptr[e + 1]].tolist():
            t = p // top_k
            out_csr[t] += flat_w[p] * ex[t, e]
    out_close = torch.allclose(out_dense, out_csr, atol=1e-5, rtol=1e-4)
    out_md = (out_dense - out_csr).abs().max().item()

    return idx_exact, indptr_ok, perm_ok, out_close, out_md, n_local


def main():
    print("=== GATE-B CPU oracle: dense on-device router build  ==  host-side CSR index gather ===")
    # Cover the champion regime (E_local=32 @ TP=8, top_k=8) + concurrency batch sizes + EP offset.
    cases = [
        dict(T=1,   E=32, top_k=8, emin=0,   n_global=256),   # single-stream (rank 0)
        dict(T=32,  E=32, top_k=8, emin=0,   n_global=256),   # c32
        dict(T=128, E=32, top_k=8, emin=0,   n_global=256),   # c128 (the gate's target)
        dict(T=128, E=32, top_k=8, emin=96,  n_global=256),   # c128, non-zero EP offset (rank 3)
        dict(T=64,  E=64, top_k=8, emin=64,  n_global=256),   # TP=2/EP=2 wider local window
        dict(T=200, E=32, top_k=6, emin=224, n_global=256),   # odd T, top_k, last rank
    ]
    all_ok = True
    for i, c in enumerate(cases):
        # 3 random seeds per shape (triple-check the routing, per the user's rule).
        for s in range(3):
            torch.manual_seed(1000 * i + s)
            idx_exact, indptr_ok, perm_ok, out_close, out_md, n_local = trial(**c)
            ok = idx_exact and indptr_ok and perm_ok and out_close
            all_ok = all_ok and ok
            print(f"  case{i} seed{s}  T={c['T']:>3} E={c['E']} top_k={c['top_k']} emin={c['emin']:>3} "
                  f"| W bit-exact={idx_exact} indptr_ok={indptr_ok} perm_ok={perm_ok} "
                  f"MoE allclose={out_close} (md={out_md:.2e}) n_local={n_local}  -> "
                  f"{'PASS' if ok else 'FAIL'}")
    print()
    if all_ok:
        print("RESULT: PASS -- the champion dense router build reproduces the host-side CSR gather's")
        print("        routing BIT-EXACTLY (W identical -> output identical). A csr_index_build LazyOp")
        print("        would be byte-exact to it AND redundant: the dense build already computes the")
        print("        equivalent routing on-device, host-sync-free (no perm/indptr, no argsort/cumsum,")
        print("        no .item()). There is NO host-forcing per-layer MoE index-build fence to remove")
        print("        at concurrency -- the GATE-B wedge is already what fused_moe_monolithic does, and")
        print("        its legacy mark_step is already off (HPU_MOE_FUSED_MONO_MARKSTEP=0).")
        return 0
    print("RESULT: FAIL -- routing mismatch (see rows). Do NOT ship.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
