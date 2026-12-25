"""Operator-only reference kernel for moe_routing; never exposed to rollout workspaces.

Written for the task in TIRx-lite (tirx_kernels 0.1.3 has no router kernel; the math is DeepSeek-V3's MoE
gate, FlashInfer's fused_topk_deepseek). One warp routes one token without shared memory: lane l holds expert
32 g + l of every group g, so that
- a butterfly over (largest, second largest) gives every lane the two best scores of each group;
- every lane ranks the eight group scores and drops its experts of the four lowest groups;
- eight rounds each take the best remaining expert of the warp by a butterfly over (score, id), the lower id
  winning a tie, and broadcast its probability from the lane that holds it.
sigmoid(x) = 1 / (1 + 2^(-x log2 e)) with ex2.approx.ftz and an IEEE division.
"""
import tirx_kernels.tirx_lite as txl

T = 32768
E = 256
G = 8
KG = 4
K = 8
WARPS = 8
FACTOR = 2.5
NEG_LOG2E = -1.4426950408889634
NEG_INF = -3.0e38


def exchange(value, lane_xor, ty):
    peer = txl.local_scalar("uint32")
    txl.ptx.shfl_sync.bfly.b32(peer, txl.reinterpret(value, ty="uint32"), txl.uint32(lane_xor), txl.uint32(31),
                               txl.uint32(0xFFFFFFFF))
    return txl.reinterpret(peer, ty=ty)


@txl.kernel()
def moe_routing(LOGITS: txl.Tensor((T, E), "float32"), BIAS: txl.Tensor((E,), "float32"),
                OUT: txl.Tensor((T, 2, K), "int32")):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=T // WARPS, block=WARPS * 32))
    token = txl.cta_id() * WARPS + txl.warp_id()
    lane = txl.lane_id()

    p = txl.alloc_local([G], "float32")
    s = txl.alloc_local([G], "float32")
    group_score = txl.alloc_local([G], "float32")
    for g in range(G):
        x = txl.local_scalar("float32")
        bias = txl.local_scalar("float32")
        txl.ptx.ld.global_.f32(x, LOGITS.ptr_to([token, g * 32 + lane]))
        txl.ptx.ld.global_.f32(bias, BIAS.ptr_to([g * 32 + lane]))
        txl.ptx.mul.f32(x, x, txl.float32(NEG_LOG2E))
        txl.ptx.ex2.approx.ftz.f32(x, x)
        txl.ptx.add.f32(x, x, txl.float32(1.0))
        txl.ptx.div.rn.f32(p[g], txl.float32(1.0), x)
        txl.ptx.add.f32(s[g], p[g], bias)
        high = txl.local_scalar("float32", init=s[g])
        low = txl.local_scalar("float32", init=txl.float32(NEG_INF))
        for lane_xor in (1, 2, 4, 8, 16):
            peer_high = txl.local_scalar("float32", init=exchange(high, lane_xor, "float32"))
            peer_low = txl.local_scalar("float32", init=exchange(low, lane_xor, "float32"))
            txl.assign(low, txl.max(txl.min(high, peer_high), txl.max(low, peer_low)))
            txl.assign(high, txl.max(high, peer_high))
        txl.ptx.add.f32(group_score[g], high, low)

    for g in range(G):
        ahead = txl.local_scalar("int32", init=txl.int32(0))
        for other in range(G):
            if other != g:
                first = group_score[other] >= group_score[g] if other < g else group_score[other] > group_score[g]
                txl.assign(ahead, ahead + txl.if_then_else(first, txl.int32(1), txl.int32(0)))
        txl.assign(s[g], txl.if_then_else(ahead < KG - 1, s[g], txl.float32(NEG_INF)))

    ids = txl.alloc_local([K], "int32")
    weights = txl.alloc_local([K], "float32")
    total = txl.local_scalar("float32", init=txl.float32(0.0))
    for k in range(K):
        best = txl.local_scalar("float32", init=s[0])
        expert = txl.local_scalar("int32", init=lane)
        for g in range(1, G):
            better = txl.local_scalar("bool", init=s[g] > best)
            txl.assign(expert, txl.if_then_else(better, g * 32 + lane, expert))
            txl.assign(best, txl.if_then_else(better, s[g], best))
        for lane_xor in (1, 2, 4, 8, 16):
            peer = txl.local_scalar("float32", init=exchange(best, lane_xor, "float32"))
            peer_expert = txl.local_scalar("int32", init=exchange(expert, lane_xor, "int32"))
            better = txl.local_scalar("bool", init=txl.Or(peer > best, txl.And(peer == best, peer_expert < expert)))
            txl.assign(expert, txl.if_then_else(better, peer_expert, expert))
            txl.assign(best, txl.if_then_else(better, peer, best))
        mine = txl.local_scalar("float32", init=txl.float32(0.0))
        for g in range(G):
            taken = txl.local_scalar("bool", init=expert == g * 32 + lane)
            txl.assign(mine, txl.if_then_else(taken, p[g], mine))
            txl.assign(s[g], txl.if_then_else(taken, txl.float32(NEG_INF), s[g]))
        chosen = txl.local_scalar("uint32")
        txl.ptx.shfl_sync.idx.b32(chosen, txl.reinterpret(mine, ty="uint32"), txl.cast(expert % 32, "uint32"),
                                  txl.uint32(31), txl.uint32(0xFFFFFFFF))
        txl.assign(ids[k], expert)
        txl.assign(weights[k], txl.reinterpret(chosen, ty="float32"))
        txl.ptx.add.f32(total, total, weights[k])

    scale = txl.local_scalar("float32")
    txl.ptx.div.rn.f32(scale, txl.float32(FACTOR), total)
    for k in range(K):
        txl.ptx.mul.f32(weights[k], weights[k], scale)
    for half in range(2):
        with txl.if_(lane == half), txl.then_():
            txl.ptx.st.global_.v4.b32(OUT.ptr_to([token, 0, half * 4]),
                                      *[txl.reinterpret(ids[half * 4 + i], ty="uint32") for i in range(4)])
            txl.ptx.st.global_.v4.b32(OUT.ptr_to([token, 1, half * 4]),
                                      *[txl.reinterpret(weights[half * 4 + i], ty="uint32") for i in range(4)])
