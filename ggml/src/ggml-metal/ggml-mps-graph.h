#pragma once

#include "ggml.h"

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Patch 0110: Opt-in Public Stock-Metal MPSGraph Fused SwiGLU FFN H15 ANE Prefill Offload
// (GGML_METAL_MPSGRAPH_ANE=1, default 0; mutually exclusive with GGML_ANE_SHEXP=1).
// Uses 100% public MetalPerformanceShadersGraph.framework (zero private frameworks):
// on Apple Silicon, MPSGraph automatically offloads >=6.0 GFLOP (e.g., M>=512 on D=1024,H=2048)
// fused FP16 SwiGLU graphs straight onto physical H15 ANE (~7.89 TFLOPS, 0 AGX GPU compute).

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
