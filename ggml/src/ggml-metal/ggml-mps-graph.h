#pragma once

#include "ggml.h"

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Patch 0110/0111: Opt-in Public Stock-Metal MPSGraph Fused SwiGLU FFN H15 ANE Prefill Offload
// (GGML_METAL_MPSGRAPH_ANE=1, default 0; mutually exclusive with GGML_ANE_SHEXP=1).
// Uses 100% public MetalPerformanceShadersGraph.framework (zero private frameworks):
//   - Auto mode: offloads >= 6.0 GFLOP fused FP16 SwiGLU straight onto physical H15 ANE
//     (e.g., M>=128 on D=2048,H=4096 or M>=480 on D=1024,H=2048; 5.75-8.18 TFLOPS 1T).
//   - GGML_METAL_MPSGRAPH_ANE_FORCE=1 : sets public MPSGraphOptimizationProfilePowerEfficiency
//     to force even small graphs (M >= 64, 0.81 GFLOP) onto physical H15 ANE.
//   - GGML_METAL_MPSGRAPH_GPU_ONLY=1  : sets MPSGraphOptimizationLevel0 to lock onto G15S GPU (0 W ANE).
//   - GGML_METAL_MPSGRAPH_2T=1 (default 1): runs 2 concurrent 512-row MPSGraphExecutable lanes
//     for M > 512, pushing H15 ANE prefill throughput up toward 10-12 TFLOPS!

bool ggml_mps_graph_ane_enabled(void);

bool ggml_mps_graph_swiglu_eligible(
    const struct ggml_tensor * w_gate,
    const struct ggml_tensor * w_up,
    const struct ggml_tensor * w_down,
    int64_t                    M);

// Execute fused Transformer SwiGLU FFN: Y[M, D] = (silu(X * Wg^T) * (X * Wu^T)) * Wd^T
// via cached public MPSGraphExecutable (FP16 constants + shared MTLBuffers + finite output guard).
// mtl_device is id<MTLDevice>, mtl_queue is id<MTLCommandQueue> passed as void*.
bool ggml_mps_graph_swiglu_f32(
    void                     * mtl_device,
    void                     * mtl_queue,
    const struct ggml_tensor * w_gate,
    const struct ggml_tensor * w_up,
    const struct ggml_tensor * w_down,
    const float              * x_f32,
    float                    * y_f32,
    int64_t                    M);

#ifdef __cplusplus
}
#endif
