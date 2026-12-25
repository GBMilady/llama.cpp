#pragma once

#include "ggml.h"

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Patch 0108/0109/0110/0111: Dynamic Accelerate BNNSGraph MIL 1.3 AMX compiler & runtime
// (macOS 15.0+ public SDK; pre-shipped libBNNS.dylib symbols resolved via dlsym when present).
// Opt-in via GGML_BLAS_BNNS_GRAPH=1:
//   - Default: FP16 AMX across ALL M>=1 using static {1..4, 16, 32, 64, 128, 256} buckets
//     (zero-pads M in [5..15] -> 16 to bypass BNNSGraph's 5.0x row-repack L1D miss dead zone!)
//   - GGML_BLAS_BNNS_GRAPH_INT8=1     : 2.0x smaller INT8 IR (constexpr_affine_dequantize + OptPref=IRSize)
//   - GGML_BLAS_BNNS_GRAPH_FP32=1     : FP32 mode
//   - GGML_BLAS_BNNS_GRAPH_DYNBATCH=1 : single [?, K] IR switched via BNNSGraphContextSetBatchSize_v2
//                                       (also auto-pads M in [5..15] -> 16 for 2.8-5.0x speedup!)

bool   ggml_bnns_graph_available(void);
bool   ggml_bnns_graph_enabled(void);
bool   ggml_bnns_graph_eligible(const struct ggml_tensor * op);
size_t ggml_bnns_graph_last_ir_bytes(void);

// Execute C[M, N] = X[M, K] * W[N, K]^T via cached BNNSGraph (FP16 default or FP32).
// Returns true on verified rc == 0 execution; false cleanly to fall back to AMX / cblas_sgemm.
bool ggml_bnns_graph_mul_mat_f32(
    const struct ggml_tensor * src0,
    const float              * x_f32,
    float                    * y_f32,
    int64_t                    M);

// Execute fused Transformer SwiGLU FFN: Y[M, D] = (silu(X * Wg^T) * (X * Wu^T)) * Wd^T
// via a single compiled 4-op BNNSGraph IR (0 W GPU, 0 W ANE).
bool ggml_bnns_graph_swiglu_f32(
    const struct ggml_tensor * w_gate,
    const struct ggml_tensor * w_up,
    const struct ggml_tensor * w_down,
    const float              * x_f32,
    float                    * y_f32,
    int64_t                    M);

#ifdef __cplusplus
}
#endif
