#include "common-context.cuh"

void ggml_cuda_op_top_k_mask(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_top_k_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// Patch 0049: Dual-output bitonic top_k_rows (writes both I32 row indices AND F16 mask in one pass!)
void ggml_cuda_op_top_k_rows_dual(ggml_backend_cuda_context & ctx, ggml_tensor * dst_i32, ggml_tensor * dst_f16);
