# Public kernel catalogue

One row per kernel source file of the installed `tirx_kernels` package, generated from the sources.
Paths are relative to `/opt/tirx-docs/tirx-wiki/references/repos/tirx-kernels/`;
the package is also installed under `/opt/venv/lib/python3.12/site-packages/`.
Columns: the file's size in lines; the PTX instruction families its source spells; the CUDA
architectures its KERNEL_META lists, or else the sm_* targets its source names; where it defines its
kernels (`inline`: a decorated module-level function, `factory`: a kernel traced inside a function,
`none`: no kernel definition in the file); the first line of its docstring, or else its KERNEL_META.

| path | lines | instructions | arch | kernels | description |
|---|---|---|---|---|---|
| tirx_kernels/attention/flash_attention2.py | 1240 | mma.sync, ldmatrix, cp.async, shfl | sm_120a | factory | FlashAttention-2-style tensor-core GQA prefill attention over packed variable-length |
| tirx_kernels/dense_attention/rubin_dense_prefill.py | 2298 | tcgen05.mma, tcgen05.ld/st, TMA, bulk copy, mbarrier | sm_107a | factory | Dense BF16 prefill with tiled online softmax and split-work reduction. |
| tirx_kernels/dense_attention/rubin_paged_decode.py | 4576 | mma.sync, ldmatrix, TMA, mbarrier, shfl | sm_107a | factory | Paged GQA decode with split-KV partial-result reduction. |
| tirx_kernels/dsa_indexer/rubin_dsa_indexer.py | 2034 | mma.sync, tcgen05.mma, tcgen05.ld/st, ldmatrix, TMA, bulk copy, mbarrier, shfl | sm_107a | factory | Signed DSA scoring with stable top-k selection. |
| tirx_kernels/flash_next/_flash_next_tp4/ag_kernel.py | 69 | - | - | factory | - |
| tirx_kernels/flash_next/_flash_next_tp4/ar_kernel.py | 111 | - | - | factory | - |
| tirx_kernels/flash_next/_flash_next_tp4/hc_mma_pw.py | 511 | - | - | factory | Head contraction adapted from the vLLM CuTe DSL split-K kernel. |
| tirx_kernels/flash_next/_flash_next_tp4/moe_kernels.py | 111 | - | - | factory | - |
| tirx_kernels/flash_next/_flash_next_tp4/runtime/vllm_cute_hc_fma.py | 313 | - | - | factory | Flash-Next vllm cute hc fma. |
| tirx_kernels/flash_next/_flash_next_tp4/runtime/vllm_cute_hc_mma.py | 503 | - | - | factory | Flash-Next vllm cute hc mma. |
| tirx_kernels/flash_next/rubin_flash_next_tp4.py | 47 | - | sm_107a | none | Experimental four-rank Flash-Next decode and MTP verification step. |
| tirx_kernels/gemm/_fp16_bf16_gemm_sm120.py | 1471 | mma.sync, ldmatrix, stmatrix, TMA, bulk copy, mbarrier | sm_120, sm_120a | factory | SM120 path of ``fp16_bf16_gemm``: TMA loads and mma.sync, FP16 or BF16. |
| tirx_kernels/gemm/allgather_gemm.py | 1422 | tcgen05.mma, tcgen05.ld/st, TMA, bulk copy, mbarrier, shfl | sm_100a | factory | Tensor-parallel AllGather + FP16 GEMM for SM100. |
| tirx_kernels/gemm/fp16_bf16_gemm.py | 1008 | tcgen05.mma, tcgen05.ld/st, TMA, bulk copy, mbarrier | sm_100a, sm_103a, sm_107a, sm_110a, sm_120a | factory | KERNEL_META name: fp16_bf16_gemm, category: gemm |
| tirx_kernels/gemm/gemm_reduce_scatter.py | 1523 | tcgen05.mma, tcgen05.ld/st, TMA, bulk copy, mbarrier | sm_100a | factory | Direct TP1/TP4 port of the fused persistent dynamic-multimem GemmRS kernel. |
| tirx_kernels/gemm/nvfp4_gemm.py | 1281 | tcgen05.mma, tcgen05.ld/st, tcgen05.cp, stmatrix, TMA, bulk copy, mbarrier | sm_100a, sm_103a, sm_107a | factory | KERNEL_META name: nvfp4_gemm, category: gemm |
| tirx_kernels/kda/kda_backward_packed.py | 13186 | tcgen05.mma, tcgen05.ld/st, ldmatrix, stmatrix, TMA, bulk copy, mbarrier, shfl | sm_100a | factory | Native TIRx SM100a KDA backward for the packed Kimi K3 workload portfolio. |
| tirx_kernels/kda/kda_decode_multishape.py | 6483 | bulk copy, mbarrier, shfl | sm_100a | factory | Native TIRx SM100a recurrent Kimi Delta Attention (KDA) decode, every official shape. |
| tirx_kernels/kda/kda_forward_portfolio_multishape.py | 4398 | mma.sync, tcgen05.mma, tcgen05.ld/st, ldmatrix, stmatrix, TMA, bulk copy, mbarrier, shfl | sm_100a | factory | KDA forward: fixed split kernels and a packed-varlen fused kernel. |
| tirx_kernels/mla/mla_dsv4_multishape.py | 5902 | tcgen05.mma, tcgen05.ld/st, tcgen05.cp, cp.async, TMA, bulk copy, mbarrier, shfl | sm_100a | factory | Native TIRx SM100a DeepSeek-V4 sparse MLA, every official shape. |
| tirx_kernels/moe/alphamoe_fp8_blockscale_qwen3next.py | 3246 | tcgen05.mma, tcgen05.ld/st, TMA, bulk copy, mbarrier, shfl | sm_100a | factory | Native TIRx Alpha-MoE FP8 block-scale megakernel for SM100 (Qwen3-Next TP4). |
| tirx_kernels/msa/msa_decode_multishape.py | 9998 | tcgen05.mma, tcgen05.ld/st, TMA, mbarrier, shfl | sm_100a | factory | Native TIRx SM100a MiniMax sparse-attention (MSA) decode, every official shape. |
| tirx_kernels/msa/msa_prefill_multishape.py | 4730 | tcgen05.mma, tcgen05.ld/st, cp.async, TMA, bulk copy, mbarrier, shfl | sm_100a | factory | Native TIRx SM100a MiniMax sparse-attention (MSA) prefill, all official shapes. |
| tirx_kernels/norm/rmsnorm.py | 362 | shfl | sm_100a, sm_103a, sm_107a | factory | Persistent SM100 RMSNorm expressed as one traced tirx-lite device body. |
| tirx_kernels/ported/cudnn/amax/dense_blockscaled_gemm_persistent_amax.py | 2041 | tcgen05.mma, tcgen05.ld/st, tcgen05.cp, stmatrix, TMA, bulk copy, mbarrier | sm_100a, sm_103a, sm_107a | factory | Persistent SM100 block-scaled GEMM with an FP32 absolute-maximum output. |
| tirx_kernels/ported/cudnn/bsa/_block_sparse_attention_backward_sm100_blk128/kernel.py | 1243 | tcgen05.mma, tcgen05.ld/st, cp.async, TMA, bulk copy, mbarrier, shfl | - | factory | Source-shaped SM100 blk128 block-sparse-attention backward kernels. |
| tirx_kernels/ported/cudnn/bsa/_block_sparse_attention_backward_sm100_blk64/kernel.py | 1049 | tcgen05.mma, tcgen05.ld/st, cp.async, TMA, bulk copy, mbarrier, shfl | - | factory | Source-shaped SM100 blk64 block-sparse-attention backward kernels. |
| tirx_kernels/ported/cudnn/bsa/_block_sparse_attention_forward_sm100_blk64/kernel.py | 494 | cp.async, shfl | - | factory | SM100 blk64 block-sparse attention forward device programs. |
| tirx_kernels/ported/cudnn/bsa/_block_sparse_attention_forward_sm100_blk64/source_kernel.py | 1156 | tcgen05.mma, tcgen05.ld/st, TMA, bulk copy, mbarrier | - | factory | Source-shaped SM100 blk64 BSA producer. |
| tirx_kernels/ported/cudnn/bsa/block_sparse_attention_backward_sm100_blk128.py | 140 | - | sm_100a, sm_103a, sm_107a | none | SM100 blk128 block-sparse attention backward three-kernel program. |
| tirx_kernels/ported/cudnn/bsa/block_sparse_attention_backward_sm100_blk64.py | 148 | - | sm_100a, sm_103a, sm_107a | none | SM100 blk64 block-sparse attention backward three-kernel program. |
| tirx_kernels/ported/cudnn/bsa/block_sparse_attention_forward_combine_sm100_blk64.py | 934 | cp.async, shfl | sm_100a, sm_103a, sm_107a | factory | SM100 blk64 split-attention forward combine. |
| tirx_kernels/ported/cudnn/bsa/block_sparse_attention_forward_sm100_blk128.py | 2038 | tcgen05.mma, tcgen05.ld/st, TMA, bulk copy, mbarrier | sm_100a, sm_103a, sm_107a | factory | SM100 blk128 block-sparse attention forward pass. |
| tirx_kernels/ported/cudnn/bsa/block_sparse_attention_forward_sm100_blk64.py | 142 | - | sm_100a, sm_103a, sm_107a | none | Block-sparse attention forward pass using the cuDNN Frontend SM100 blk64 path. |
| tirx_kernels/ported/cudnn/csa/compressor_fwd_sm100.py | 641 | - | sm_100a, sm_103a, sm_107a | factory | SM100 CSA compressor forward kernel. |
| tirx_kernels/ported/cudnn/dglu/_moe_blockscaled_grouped_gemm_dglu_dbias/kernel.py | 2919 | tcgen05.mma, tcgen05.ld/st, tcgen05.cp, TMA, bulk copy, mbarrier, shfl | - | factory | MoE block-scaled grouped GEMM with a fused dGLU backward epilogue. |
| tirx_kernels/ported/cudnn/dglu/_moe_grouped_gemm_dglu_dbias/kernel.py | 2185 | tcgen05.mma, tcgen05.ld/st, TMA, bulk copy, mbarrier, shfl | - | factory | MoE BF16 grouped GEMM with a fused dGLU backward epilogue. |
| tirx_kernels/ported/cudnn/dglu/moe_blockscaled_grouped_gemm_dglu_dbias.py | 172 | - | sm_100a, sm_103a, sm_107a | none | MoE block-scaled grouped GEMM with a fused dGLU backward epilogue. |
| tirx_kernels/ported/cudnn/dglu/moe_grouped_gemm_dglu_dbias.py | 163 | - | sm_100a, sm_103a, sm_107a | none | MoE BF16 grouped GEMM with a fused dGLU backward epilogue. |
| tirx_kernels/ported/cudnn/dsa/_sparse_attention_backward/kernel.py | 1840 | tcgen05.mma, tcgen05.ld/st, stmatrix, cp.async, TMA, bulk copy, mbarrier, shfl | - | factory | Device kernels for the DSA sparse attention backward pass. |
| tirx_kernels/ported/cudnn/dsa/sparse_attention_backward.py | 161 | - | sm_100a, sm_103a, sm_107a | none | DeepSeek Sparse Attention backward pass for SM100. |
| tirx_kernels/ported/cudnn/dsrelu/dense_blockscaled_gemm_persistent_dsrelu_quant.py | 2476 | tcgen05.mma, tcgen05.ld/st, tcgen05.cp, TMA, bulk copy, mbarrier | sm_100a, sm_103a, sm_107a | factory | Persistent SM100 block-scaled GEMM with dSReLU and probability reduction. |
| tirx_kernels/ported/cudnn/flex_attention/_flex_attention_backward_sm100/kernel.py | 1998 | tcgen05.mma, tcgen05.ld/st, cp.async, TMA, bulk copy, mbarrier, shfl | - | factory | Source-shaped SM100 arbitrary-mask Flex Attention backward kernels. |
| tirx_kernels/ported/cudnn/flex_attention/_flex_attention_backward_sm100/kernel_2cta.py | 1914 | tcgen05.mma, TMA, bulk copy, mbarrier | - | factory | CTA-group-two SM100 Flex Attention backward specializations. |
| tirx_kernels/ported/cudnn/flex_attention/flex_attention_backward_sm100.py | 532 | - | sm_100a | none | SM100 arbitrary-mask Flex Attention backward main kernel. |
| tirx_kernels/ported/cudnn/flex_attention/forward_hd256_sm100.py | 2333 | tcgen05.mma, tcgen05.ld/st, TMA, bulk copy, mbarrier | sm_100a, sm_103a | factory | SM100/SM103 FlexAttention forward specialized for Dqk=Dv=256. |
| tirx_kernels/ported/cudnn/flex_attention/forward_sm103.py | 3456 | tcgen05.mma, tcgen05.ld/st, TMA, bulk copy, mbarrier | sm_103a | factory | SM103 generic arbitrary interval-mask FlexAttention forward pass. |
| tirx_kernels/ported/cudnn/linear_attention/gdn2_bprop_f16.py | 4599 | mma.sync, tcgen05.mma, tcgen05.ld/st, ldmatrix, stmatrix, TMA, bulk copy, mbarrier, shfl | sm_100a, sm_103a, sm_107a | factory | Blackwell BF16 Gated Delta Net v2 backward kernel. |
| tirx_kernels/ported/cudnn/linear_attention/gdn2_prefill_f16.py | 3413 | mma.sync, tcgen05.mma, tcgen05.ld/st, ldmatrix, stmatrix, TMA, bulk copy, mbarrier, shfl | sm_100a, sm_103a, sm_107a, sm_110a | factory | Blackwell FP16/BF16 Gated DeltaNet v2 prefill kernels. |
| tirx_kernels/ported/cudnn/linear_attention/gdn2_recompute_f16.py | 2952 | mma.sync, tcgen05.mma, tcgen05.ld/st, ldmatrix, stmatrix, TMA, bulk copy, mbarrier, shfl | sm_100a, sm_103a, sm_107a, sm_110a | factory | Blackwell FP16/BF16 Gated DeltaNet v2 state-recompute kernels. |
| tirx_kernels/ported/cudnn/linear_attention/gdn_bprop_f16.py | 4531 | mma.sync, tcgen05.mma, tcgen05.ld/st, ldmatrix, stmatrix, cp.async, TMA, bulk copy, mbarrier, shfl | sm_100a, sm_103a, sm_107a | factory | Blackwell FP16/BF16 Gated Delta Net backward TIRx port. |
| tirx_kernels/ported/cudnn/linear_attention/gdn_prefill_f16.py | 3514 | mma.sync, tcgen05.mma, tcgen05.ld/st, ldmatrix, stmatrix, cp.async, TMA, bulk copy, mbarrier, shfl | sm_100a, sm_103a, sm_107a, sm_110a | factory | Blackwell FP16/BF16 Gated DeltaNet (v1) prefill kernels. |
| tirx_kernels/ported/cudnn/linear_attention/gdn_recompute_f16.py | 3279 | mma.sync, tcgen05.mma, tcgen05.ld/st, ldmatrix, stmatrix, cp.async, TMA, bulk copy, mbarrier, shfl | sm_100a, sm_103a, sm_107a, sm_110a | factory | Blackwell FP16/BF16 Gated DeltaNet (v1) state-recompute kernels. |
| tirx_kernels/ported/cudnn/linear_attention/kda_bprop_f16.py | 4132 | mma.sync, tcgen05.mma, tcgen05.ld/st, ldmatrix, stmatrix, TMA, bulk copy, mbarrier, shfl | sm_100a, sm_103a, sm_107a, sm_110a | factory | Blackwell BF16 Kimi Delta Attention backward kernel. |
| tirx_kernels/ported/cudnn/proj_rope_mxfp8/gemm_proj_rope_mxfp8_bf16in.py | 981 | tcgen05.mma, tcgen05.ld/st, TMA, mbarrier, shfl | sm_100a, sm_103a, sm_107a | factory | BF16 projection GEMM with YARN RoPE and dual-direction MXFP8 outputs. |
| tirx_kernels/ported/cudnn/proj_rope_mxfp8/gemm_proj_rope_mxfp8_mxfp8in.py | 1096 | tcgen05.mma, tcgen05.ld/st, tcgen05.cp, TMA, mbarrier, shfl | sm_100a, sm_103a, sm_107a | factory | MXFP8 projection GEMM with YARN RoPE and dual-direction MXFP8 outputs. |
| tirx_kernels/ported/cudnn/srelu/dense_blockscaled_gemm_persistent_srelu_quant.py | 3470 | tcgen05.mma, tcgen05.ld/st, tcgen05.cp, TMA, bulk copy, mbarrier | sm_100a, sm_103a, sm_107a | factory | Persistent SM100 block-scaled GEMM with sReLU, probability, and amax. |
| tirx_kernels/ported/cudnn/swiglu/dense_blockscaled_gemm_persistent_swiglu_interleaved_quant.py | 2863 | tcgen05.mma, tcgen05.ld/st, tcgen05.cp, stmatrix, TMA, bulk copy, mbarrier | sm_100a, sm_103a, sm_107a | factory | Persistent SM100 block-scaled GEMM with interleaved SwiGLU quantization. |
| tirx_kernels/ported/cudnn/swiglu/dense_gemm_persistent_swiglu.py | 1861 | tcgen05.mma, tcgen05.ld/st, stmatrix, TMA, bulk copy, mbarrier | sm_100a, sm_103a, sm_107a | factory | Persistent SM100 dense GEMM with AB12 and interleaved SwiGLU outputs. |
| tirx_kernels/ported/deepep/combine.py | 1045 | bulk copy, mbarrier, shfl | sm_100a | factory | DeepEP V2 elastic combine (single-domain NVLink path) ported to TIRx. |
| tirx_kernels/ported/deepep/dispatch.py | 1365 | bulk copy, mbarrier, shfl | sm_100a | factory | DeepEP V2 elastic dispatch (single-domain NVLink path) ported to TIRx. |
| tirx_kernels/ported/deepgemm/_sglang_cutedsl/cutedsl_fp8_paged_mqa_logits.py | 1646 | - | - | factory | CuTe DSL FP8 paged MQA logits kernel for Blackwell (SM100). |
| tirx_kernels/ported/deepgemm/_sm100_fp8_fp4_gemm_1d1d/kernel.py | 1839 | tcgen05.mma, tcgen05.ld/st, tcgen05.cp, stmatrix, TMA, bulk copy, mbarrier, shfl | - | factory | The kernel body: eight warps, five barrier families, one persistent walk. |
| tirx_kernels/ported/deepgemm/_sm100_fp8_fp4_mega_moe/kernel.py | 4435 | tcgen05.mma, tcgen05.ld/st, tcgen05.cp, stmatrix, TMA, bulk copy, mbarrier | - | factory | The MegaMoE dispatch, GEMM, and combine megakernel. |
| tirx_kernels/ported/deepgemm/fp8_bmm.py | 255 | - | sm_100a, sm_103a, sm_107a | none | Batched FP8 GEMM -- `GemmType::Batched`. |
| tirx_kernels/ported/deepgemm/fp8_gemm_1d1d.py | 286 | - | sm_100a, sm_103a, sm_107a | none | Dense FP8/FP4 GEMM -- `GemmType::Normal` instantiation. |
| tirx_kernels/ported/deepgemm/k_grouped_fp8_gemm_contiguous.py | 336 | - | sm_100a, sm_103a, sm_107a | none | K-grouped contiguous FP8 GEMM -- `KGroupedContiguous[WithPsumLayout]`. |
| tirx_kernels/ported/deepgemm/m_grouped_fp8_gemm_contiguous.py | 323 | - | sm_100a, sm_103a, sm_107a | none | M-grouped contiguous FP8/FP4 GEMM -- `MGroupedContiguous[WithPsumLayout]`. |
| tirx_kernels/ported/deepgemm/m_grouped_fp8_gemm_masked.py | 273 | - | sm_100a, sm_103a, sm_107a | none | M-grouped masked FP8/FP4 GEMM -- `GemmType::MGroupedMasked`. |
| tirx_kernels/ported/deepgemm/mqa_logits_fp4.py | 1360 | tcgen05.mma, tcgen05.ld/st, tcgen05.cp, TMA, mbarrier | sm_100a, sm_103a, sm_107a | factory | TIRx port of DeepGEMM's MQA logits kernel, FP4 variant. |
| tirx_kernels/ported/deepgemm/mqa_logits_fp8.py | 1118 | tcgen05.mma, tcgen05.ld/st, TMA, mbarrier | sm_100a, sm_103a, sm_107a | factory | TIRx port of DeepGEMM's MQA logits kernel, FP8 variant. |
| tirx_kernels/ported/deepgemm/paged_mqa_logits_fp4.py | 1924 | tcgen05.mma, tcgen05.ld/st, tcgen05.cp, TMA, mbarrier, shfl | sm_100a, sm_103a, sm_107a | factory | KERNEL_META name: deepgemm_sm100_fp4_paged_mqa_logits, category: ported.deepgemm |
| tirx_kernels/ported/deepgemm/paged_mqa_logits_fp8.py | 1931 | tcgen05.mma, tcgen05.ld/st, TMA, mbarrier, shfl | sm_100a, sm_103a, sm_107a | factory | KERNEL_META name: deepgemm_sm100_fp8_paged_mqa_logits, category: ported.deepgemm |
| tirx_kernels/ported/deepgemm/sm100_fp8_fp4_mega_moe.py | 442 | - | sm_100a, sm_103a, sm_107a | none | Fused MoE megakernel (MegaMoE) -- fp8 activations, fp4 weights, SM100. |
| tirx_kernels/ported/deepgemm/tf32_hc_prenorm_gemm.py | 1220 | tcgen05.mma, tcgen05.ld/st, ldmatrix, TMA, bulk copy, mbarrier, shfl | sm_100a, sm_103a, sm_107a | factory | KERNEL_META name: deepgemm_sm100_tf32_hc_prenorm_gemm, category: ported.deepgemm |
| tirx_kernels/ported/fastcu/nvfp4_gemm_gb300.py | 1544 | tcgen05.mma, tcgen05.ld/st, tcgen05.cp, TMA, mbarrier | sm_103a | factory | GB300 NVFP4 GEMM port of fast.cu ``gb300/nvfp4/gemm9.cuh``. |
| tirx_kernels/ported/flashattention/flash_attention4.py | 2013 | tcgen05.mma, tcgen05.ld/st, TMA, bulk copy, mbarrier | sm_100a, sm_103a, sm_107a, sm_110a | factory | FlashAttention-4 with K-owned launch, roles, storage, and synchronization. |
| tirx_kernels/ported/flashattention/flash_attention4_fp4.py | 2176 | tcgen05.mma, tcgen05.ld/st, tcgen05.cp, TMA, bulk copy, mbarrier | sm_103a | factory | Block-scaled FP4/MXFP8 FlashAttention-4 forward (SM103) with K-owned launch, roles, |
| tirx_kernels/ported/flashattention/flash_attention4_tileop.py | 1728 | tcgen05.mma, tcgen05.ld/st, TMA, bulk copy, mbarrier | sm_100a | inline, factory | FlashAttention-4 in native TIRx TVMScript and CUDA tile operations. |
| tirx_kernels/ported/flashattention/flash_attention_backward.py | 1755 | tcgen05.mma, tcgen05.ld/st, TMA, bulk copy, mbarrier, shfl | sm_100a, sm_103a, sm_107a, sm_110a | factory | SM100 two-CTA FlashAttention backward in the ``tirx_kernels.tirx_lite`` DSL. |
| tirx_kernels/ported/flashinfer/activation/act_and_mul.py | 450 | - | sm_100a, sm_103a, sm_107a, sm_110a, sm_120a | factory | FlashInfer ``act_and_mul_kernel`` port. |
| tirx_kernels/ported/flashinfer/activation/silu_and_mul_nvfp4_experts_quantize.py | 693 | - | sm_100a, sm_103a, sm_107a | factory | FlashInfer ``cvt_fp16_to_fp4_expert`` port. |
| tirx_kernels/ported/flashinfer/cascade/merge_state.py | 460 | - | sm_100a, sm_103a, sm_107a, sm_110a | factory | FlashInfer ``MergeStateKernel`` port. |
| tirx_kernels/ported/flashinfer/fused_moe/blockscaled_contiguous_gather_grouped_gemm_swiglu_fusion_rubin.py | 1520 | tcgen05.mma, tcgen05.ld/st, tcgen05.cp, cp.async, TMA, bulk copy, mbarrier | sm_107a | factory | SM107 gathered grouped block-scaled GEMM with fused SwiGLU and FP4 output. |
| tirx_kernels/ported/flashinfer/gdn_decode/gdn_decode_bf16_ilp4.py | 1386 | shfl | sm_100a, sm_103a, sm_107a | factory | Integration scaffold for FlashInfer's SM100 BF16 ILP4 GDN decode kernel. |
| tirx_kernels/ported/flashinfer/gdn_decode/gdn_decode_bf16_wide_vec_mtp.py | 1499 | shfl | sm_100a, sm_103a, sm_107a | factory | SM100 BF16 wide-vector multi-token GDN decode kernel. |
| tirx_kernels/ported/flashinfer/gdn_decode/gdn_decode_bf16_wide_vec_t1.py | 1130 | shfl | sm_100a, sm_103a, sm_107a | factory | SM100 BF16 wide-vector single-token GDN decode kernel. |
| tirx_kernels/ported/flashinfer/gdn_decode/gdn_decode_fp32_mtp_warp.py | 1794 | shfl | sm_100a, sm_103a, sm_107a | factory | Integration scaffold for FlashInfer's SM100 FP32-state MTP warp kernel. |
| tirx_kernels/ported/flashinfer/gdn_prefill/gdn_cp_prefill_sm100.py | 4593 | mma.sync, tcgen05.mma, tcgen05.ld/st, ldmatrix, stmatrix, TMA, bulk copy, mbarrier, shfl | sm_100a, sm_103a, sm_107a | factory | FlashInfer SM100 chunk-parallel delta-rule prefill port. |
| tirx_kernels/ported/flashinfer/gdn_prefill/gdn_prefill_sm100.py | 1977 | mma.sync, tcgen05.mma, tcgen05.ld/st, ldmatrix, stmatrix, cp.async, TMA, bulk copy, mbarrier, shfl | sm_100a, sm_103a, sm_107a | factory | SM100a FP16 GDN prefill transcribed from FlashInfer's frozen CuTeDSL kernel. |
| tirx_kernels/ported/flashinfer/gemm/bmm_fp8_rubin.py | 1149 | tcgen05.mma, tcgen05.ld/st, TMA, bulk copy, mbarrier | sm_107a | factory | SM107 FP8 batched GEMM transcribed from FlashInfer's CuTeDSL kernel. |
| tirx_kernels/ported/flashinfer/gemm/dense_blockscaled_gemm_sm107.py | 2038 | tcgen05.mma, tcgen05.ld/st, tcgen05.cp, stmatrix, TMA, bulk copy, mbarrier | sm_107a | factory | SM107 dense block-scaled FP4 GEMM transcribed from FlashInfer CuTeDSL. |
| tirx_kernels/ported/flashinfer/gemm/grouped_gemm_masked_rubin.py | 2610 | tcgen05.mma, tcgen05.ld/st, tcgen05.cp, stmatrix, TMA, bulk copy, mbarrier | sm_107a | factory | SM107 masked grouped block-scaled GEMM transcribed from FlashInfer CuTeDSL. |
| tirx_kernels/ported/flashinfer/kda/recurrent_kda_decode_grouped.py | 1202 | shfl | sm_100a, sm_103a, sm_107a | factory | TIRx port of FlashInfer's grouped-CTA recurrent-KDA decode kernel. |
| tirx_kernels/ported/flashinfer/kda/recurrent_kda_decode_one_warp.py | 1088 | mbarrier, shfl | sm_100a, sm_103a, sm_107a, sm_110a | factory | TIRx port of FlashInfer's one-warp recurrent-KDA decode kernel. |
| tirx_kernels/ported/flashinfer/mamba/selective_state_update_mtp_horizontal.py | 1629 | mbarrier, shfl | sm_100a, sm_103a, sm_107a, sm_110a | factory | TIRx port of FlashInfer's selective-state-update MTP horizontal kernel. |
| tirx_kernels/ported/flashinfer/mamba/selective_state_update_mtp_simple.py | 2107 | cp.async, shfl | sm_100a, sm_103a, sm_107a, sm_110a | factory | TIRx port of FlashInfer's selective-state-update MTP simple kernel. |
| tirx_kernels/ported/flashinfer/mamba/selective_state_update_mtp_vertical.py | 1350 | TMA, mbarrier, shfl | sm_100a, sm_103a, sm_107a, sm_110a | factory | TIRx port of FlashInfer's selective-state-update MTP vertical kernel. |
| tirx_kernels/ported/flashinfer/mamba/selective_state_update_stp_horizontal.py | 1127 | TMA, bulk copy, mbarrier, shfl | sm_100a, sm_103a, sm_107a | factory | Integration scaffold for FlashInfer's STP producer-consumer horizontal kernel. |
| tirx_kernels/ported/flashinfer/mamba/selective_state_update_stp_simple.py | 1480 | shfl | sm_100a, sm_103a, sm_107a | factory | TIRx port of FlashInfer's selective-state-update STP simple kernel. |
| tirx_kernels/ported/flashinfer/mamba/selective_state_update_stp_vertical.py | 1273 | TMA, bulk copy, mbarrier, shfl | sm_100a, sm_103a, sm_107a | factory | TIRx port of FlashInfer's STP producer-consumer vertical kernel. |
| tirx_kernels/ported/flashinfer/norm/add_rmsnorm_fp4quant.py | 1853 | cp.async, mbarrier | sm_100a, sm_103a, sm_107a | factory | FlashInfer CuTe-DSL fused add/RMSNorm with packed FP4 quantization. |
| tirx_kernels/ported/flashinfer/norm/fused_add_rmsnorm.py | 1269 | cp.async, mbarrier | sm_100a | factory | FlashInfer CuTe-DSL fused add RMSNorm family. |
| tirx_kernels/ported/flashinfer/norm/fused_add_rmsnorm_quant.py | 1589 | cp.async, mbarrier | sm_100a, sm_103a, sm_107a | factory | FlashInfer CuTe-DSL fused add RMSNorm with FP8 quantization. |
| tirx_kernels/ported/flashinfer/norm/fused_dit_layernorm.py | 1606 | shfl | sm_100a, sm_103a, sm_107a | factory | FlashInfer fused DIT LayerNorm port. |
| tirx_kernels/ported/flashinfer/norm/layernorm.py | 935 | shfl | sm_100a, sm_103a, sm_107a, sm_110a | factory | FlashInfer CuTe-DSL LayerNorm port. |
| tirx_kernels/ported/flashinfer/norm/qk_rmsnorm.py | 1161 | cp.async, shfl | sm_100a, sm_103a, sm_107a, sm_110a | factory | FlashInfer CuTe-DSL 3-D QK RMSNorm and Gemma RMSNorm port. |
| tirx_kernels/ported/flashinfer/norm/rmsnorm.py | 1398 | cp.async, mbarrier, shfl | sm_100a, sm_103a, sm_107a, sm_110a, sm_120a | factory | FlashInfer CuTe-DSL 2-D RMSNorm and Gemma RMSNorm port. |
| tirx_kernels/ported/flashinfer/norm/rmsnorm_fp4quant.py | 1440 | cp.async, mbarrier, shfl | sm_100a, sm_103a, sm_107a | factory | FlashInfer CuTe-DSL RMSNorm with packed FP4 quantization. |
| tirx_kernels/ported/flashinfer/norm/rmsnorm_quant.py | 1921 | cp.async, mbarrier, shfl | sm_100a, sm_103a, sm_107a | factory | FlashInfer CuTe-DSL 2-D RMSNorm with FP8 quantization. |
| tirx_kernels/ported/flashinfer/quantization/mxfp4_quantize.py | 1233 | shfl | sm_100a, sm_103a, sm_107a, sm_110a | factory | FlashInfer CuTe-DSL ``mxfp4_quantize`` port. |
| tirx_kernels/ported/flashinfer/quantization/mxfp8_quantize.py | 673 | - | sm_100a, sm_103a, sm_107a | factory | FlashInfer CuTe-DSL ``mxfp8_quantize`` port. |
| tirx_kernels/ported/flashinfer/quantization/nvfp4_quantize.py | 694 | - | sm_100a, sm_103a, sm_107a | factory | FlashInfer CuTe-DSL ``nvfp4_quantize`` port. |
| tirx_kernels/ported/flashinfer/quantization/nvfp4_quantize_per_token.py | 515 | - | sm_100a, sm_103a, sm_107a | factory | FlashInfer CuTe-DSL ``nvfp4_quantize_per_token`` port. |
| tirx_kernels/ported/flashinfer/topk/fast_topk_clusters.py | 1459 | shfl | sm_100a, sm_103a, sm_107a, sm_110a | factory | FlashInfer clustered exact top-k port. |
| tirx_kernels/ported/flashinfer/topk/filtered_topk.py | 1510 | - | sm_100a, sm_103a, sm_107a, sm_110a | factory | FlashInfer filtered top-k port. |
| tirx_kernels/ported/flashinfer/topk/radix_topk_multi_cta.py | 1455 | shfl | sm_100a, sm_103a, sm_107a | factory | FlashInfer radix top-k multi-CTA port. |
| tirx_kernels/ported/flashinfer/topk/radix_topk_single_cta.py | 1511 | shfl | sm_100a, sm_103a, sm_107a | factory | FlashInfer radix top-k single-CTA port. |
| tirx_kernels/ported/flashinfer/topk/stable_sort_topk_by_value.py | 880 | - | sm_100a, sm_103a, sm_107a | factory | FlashInfer stable top-k value-sort port. |
| tirx_kernels/ported/flashmla/flash_mla_sparse_fwd.py | 337 | - | sm_100a, sm_103a, sm_107a | none | TIRx entry for FlashMLA's sparse prefill Python API. |
| tirx_kernels/ported/flashmla/sparse_decode_head64.py | 3255 | tcgen05.mma, tcgen05.ld/st, tcgen05.cp, TMA, bulk copy, mbarrier, shfl | sm_100a, sm_103a, sm_107a | factory | KERNEL_META name: sparse_flashmla_decode_head64, category: ported.flashmla |
| tirx_kernels/ported/flashmla/sparse_prefill_head128_phase1.py | 1718 | tcgen05.mma, tcgen05.ld/st, tcgen05.cp, TMA, mbarrier | sm_100a, sm_103a, sm_107a | factory | KERNEL_META name: sparse_flashmla_prefill_head128_phase1, category: ported.flashmla |
| tirx_kernels/ported/flashmla/sparse_prefill_head128_small_topk_phase1.py | 1622 | tcgen05.mma, tcgen05.ld/st, tcgen05.cp, TMA, bulk copy, mbarrier | sm_100a, sm_103a, sm_107a | factory | KERNEL_META name: sparse_flashmla_prefill_head128_small_topk_phase1, category: ported.flashmla |
| tirx_kernels/ported/flashmla/sparse_prefill_head64_phase1.py | 1644 | tcgen05.mma, tcgen05.ld/st, tcgen05.cp, cp.async, TMA, mbarrier | sm_100a, sm_103a, sm_107a | factory | KERNEL_META name: sparse_flashmla_prefill_head64_phase1, category: ported.flashmla |
| tirx_kernels/ported/msa/sparse_atten_fwd.py | 3625 | tcgen05.mma, tcgen05.ld/st, TMA, bulk copy, mbarrier, shfl | sm_100a, sm_103a, sm_107a | factory | MSA sparse attention forward, split-partial form. |
| tirx_kernels/ported/msa/sparse_atten_fwd_combine.py | 1663 | cp.async, shfl | sm_100a, sm_103a, sm_107a | factory | MSA sparse attention forward combine, the split-reduction half of the pair. |
| tirx_kernels/ported/msa/sparse_atten_fwd_nvfp4_kv.py | 4174 | tcgen05.mma, tcgen05.ld/st, TMA, bulk copy, mbarrier, shfl | sm_100a, sm_103a, sm_107a | factory | MSA sparse attention forward over NVFP4 K/V, split-partial form. |
| tirx_kernels/ported/msa/sparse_prepare_flat_schedule.py | 1013 | shfl | sm_100a, sm_103a, sm_107a, sm_110a | inline | MSA sparse-attention flat-schedule preparation. |
| tirx_kernels/ported/msa/sparse_prepare_fwd_split_atomic.py | 845 | - | sm_100a, sm_103a, sm_107a | inline | MSA sparse-attention forward split-slot preparation. |
| tirx_kernels/qsa/_qsa_prefill/incumbent.py | 4460 | mma.sync, tcgen05.mma, tcgen05.ld/st, ldmatrix, TMA, bulk copy, mbarrier, shfl | sm_107a | factory | - |
| tirx_kernels/qsa/rubin_qsa_prefill.py | 4551 | mma.sync, tcgen05.mma, tcgen05.ld/st, ldmatrix, TMA, bulk copy, mbarrier, shfl | sm_107a | factory | Grouped QSA prefill with index projection, selection and sparse attention. |
| tirx_kernels/tirx_lite/examples/exp_via_ex2.py | 21 | - | - | inline | e^x through the PTX ex2 instruction: out[i] = exp(inp[i]). |
| tirx_kernels/tirx_lite/examples/global_load_store.py | 20 | - | - | inline | Global loads and stores at ptr_to addresses: out[r, c] = inp[r, c] + 1. |
| tirx_kernels/tirx_lite/examples/serial_loop.py | 20 | - | - | inline | A runtime loop: each thread walks its row in steps of the block size, out[r, c] = c. |
| tirx_kernels/tirx_lite/examples/shared_memory_reverse.py | 25 | - | - | inline | A shared-memory buffer: each CTA reverses its block of 128 values. |
| tirx_kernels/tirx_lite/examples/warp_shuffle_sum.py | 23 | shfl | - | inline | A warp-wide sum with butterfly shuffles: out[w] = inp[32 * w] + ... + inp[32 * w + 31]. |
| tirx_kernels/vsa/vsa_multishape.py | 3085 | tcgen05.mma, tcgen05.ld/st, TMA, bulk copy, mbarrier | sm_100a | factory | Native TIRx SM100a Video Sparse Attention (VSA) forward, all official shapes. |
