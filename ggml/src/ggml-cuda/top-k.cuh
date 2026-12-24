#include "common-context.cuh"

void ggml_cuda_top_k_radix(ggml_cuda_pool & pool, const float * src0_d, int * dst_d, int ncols, int64_t nrows, int k, cudaStream_t stream);
void ggml_cuda_top_k_apply_expand(ggml_cuda_pool & pool, float * src0_d, int * dst_d, const int32_t * m_bounds_d, size_t m_nb1, int ncols, int64_t nrows, int k, cudaStream_t stream);
void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
