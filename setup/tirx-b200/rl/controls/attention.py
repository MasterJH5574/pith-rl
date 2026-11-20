"""Operator-only correctness fixture; never exposed to rollout workspaces."""
import tirx_kernels.tirx_lite as txl

@txl.kernel()
def attention(Q:txl.Tensor((128,64),"bfloat16"),K:txl.Tensor((128,64),"bfloat16"),
              V:txl.Tensor((128,64),"bfloat16"),O:txl.Tensor((128,64),"bfloat16")):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=128, block=64))
    row=txl.cta_id()
    col=txl.thread_id()
    scores=txl.alloc_local((17,),'float32')
    maximum=txl.alloc_local((1,),'float32')
    total=txl.alloc_local((1,),'float32')
    acc=txl.alloc_local((1,),'float32')
    bits=txl.alloc_local((2,),'uint16')
    vals=txl.alloc_local((2,),'float32')
    txl.assign(maximum[0],txl.float32(-3.0e38))
    with txl.serial(17) as offset:
        txl.assign(scores[offset],txl.float32(-3.0e38))
        with txl.if_(row>=offset),txl.then_():
            txl.assign(scores[offset],txl.float32(0))
            with txl.serial(64) as d:
                txl.ptx['ld.global.u16'](bits[0],Q.ptr_to([row,d]))
                txl.ptx['ld.global.u16'](bits[1],K.ptr_to([row-offset,d]))
                txl.ptx.cvt.f32.bf16(vals[0],bits[0])
                txl.ptx.cvt.f32.bf16(vals[1],bits[1])
                txl.ptx.fma.rn.f32(scores[offset],vals[0],vals[1],scores[offset])
            txl.assign(scores[offset],scores[offset]*txl.float32(0.125))
        txl.assign(maximum[0],txl.max(maximum[0],scores[offset]))
    txl.assign(total[0],txl.float32(0))
    txl.assign(acc[0],txl.float32(0))
    with txl.serial(17) as offset:
        with txl.if_(row>=offset),txl.then_():
            txl.assign(vals[0],(scores[offset]-maximum[0])*txl.float32(1.4426950408889634))
            txl.ptx.ex2.approx.ftz.f32(vals[0],vals[0])
            txl.assign(total[0],total[0]+vals[0])
            txl.ptx['ld.global.u16'](bits[0],V.ptr_to([row-offset,col]))
            txl.ptx.cvt.f32.bf16(vals[1],bits[0])
            txl.ptx.fma.rn.f32(acc[0],vals[0],vals[1],acc[0])
    txl.assign(acc[0],acc[0]/total[0])
    txl.ptx.cvt.rn.bf16.f32(bits[0],acc[0])
    txl.ptx['st.global.u16'](O.ptr_to([row,col]),bits[0])
