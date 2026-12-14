#pragma once

#include "common.cuh"

// Exact 2-Stage Bit-Plane Q8_0 LM Head for CUDA (sm_75+, optimized for sm_80/89/90/120).
// Splits Q8_0 weights into coalesced (d, hi4) [18 B/blk, 1.89x smaller] + lo4 [16 B/blk],
// prunes >99.9% of vocab rows via exact IEEE-754 round-up upper bounds, and evaluates exact
// Q8_0 on every surviving row within `margin` (default 12.0f -> exact for all p >= 6e-6 & argmax).
// 100% CUDA Graph compatible (zero allocations or host syncs during steady-state replay).
// Controlled by LLAMA_CUDA_BITPLANE_LMHEAD (default 1; set 0 to disable) and LLAMA_CUDA_BITPLANE_MARGIN.
bool ggml_cuda_try_bitplane_q8_lmhead(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst);
