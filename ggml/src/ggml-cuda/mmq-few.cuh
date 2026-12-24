#pragma once

#include "common-context.cuh"

#include "mm.cuh"

// ids != nullptr: MUL_MAT_ID. dst is the MUL_MAT or MUL_MAT_ID node, it holds the src1 precision requested by the graph.
bool ggml_cuda_should_use_mmq_few(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst, int cc);

// fusion: only the scalar weight scale of an NVFP4 or F8_E4M3 src0 (x_scale) and the requested src1 precision of the MUL_MAT, applied in the write-back.
void ggml_cuda_mul_mat_q_few(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion = nullptr);

// Patch 0045 + 0052: Bit-exact intra-graph Q8_1 activation cache for quantize_mmq_few_q8_1 (CUDA-Graph safe).
void ggml_cuda_mmq_few_q8_1_cache_reset(int device);
void ggml_cuda_mmq_few_q8_1_cache_invalidate_ptr(int device, const void * ptr, size_t size);
int4 * ggml_cuda_mmq_few_alloc_prequant_d4_slot(int device, const ggml_tensor * dst, cudaStream_t stream);
