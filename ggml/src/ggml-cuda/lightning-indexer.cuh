#include "common-context.cuh"

void ggml_cuda_lightning_indexer(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_lightning_indexer_supported(int device, const ggml_tensor * dst);

// Patch 0049: 100% exact fused LIGHTNING_INDEXER + TOP_K dynamic threshold pruning (eliminates score HBM2e write + TOP_K reads!)
bool ggml_cuda_lightning_indexer_top_k_fused_supported(int device, const ggml_tensor * li_dst, const ggml_tensor * top_k_dst);
void ggml_cuda_lightning_indexer_top_k_fused(ggml_backend_cuda_context & ctx, ggml_tensor * li_dst, ggml_tensor * top_k_dst);
