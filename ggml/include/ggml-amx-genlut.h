#pragma once

// ggml-amx-genlut.h — Apple Silicon bare-metal AMX GENLUT Zoo:
//   - Mode 12 (u4->f16) + FMA16: Q4_0, Q4_K
//   - Mode 14 (u5->f16) + FMA16: Q5_0, Q5_K (zero-padding 320B/8K)
//   - Mode  8 (u2->f16) + FMA16: Q2_K, TQ2_0 (512 weights/load)
//   - Mode 11 (u4->f32) + FMA32: exact FP32-accumulated Q4_0/Q4_K outlier/precision path
// Pure userland CPU/AMX, 0% GPU.

#include "ggml.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__APPLE__) && defined(__aarch64__)

// Returns true if AMX GENLUT acceleration is enabled (default ON; disable via GGML_AMX_GENLUT=0).
GGML_API bool ggml_amx_genlut_available(void);

// Returns true if the given quantized ggml_type is supported by AMX GENLUT.
GGML_API bool ggml_amx_genlut_type_supported(enum ggml_type type);

// Standalone multi-threaded (GCD) Q4_0 / Q4_K MUL_MAT for a single 2D plane:
//   dst[m * dst_stride + n] = sum_k src1[m * src1_stride + k] * dequant(src0_plane[n, k])
// src0_plane_data points to the start of the 2D Q4_0/Q4_K weight plane (row stride src0_nb1 bytes).
// n_threads <= 0 auto-selects P+E cores (up to 12); n_threads == 1 runs inline on caller thread.
// Returns true on success; returns false cleanly on unsupported shapes/non-finite inputs/OOM.
GGML_API bool ggml_amx_genlut_mul_mat_plane_f32(
    enum ggml_type src0_type,
    const void * src0_plane_data,
    size_t src0_nb1,
    int64_t K,
    int64_t N,
    const float * src1_f32,
    int64_t src1_row_stride_elems,
    float * dst_f32,
    int64_t dst_row_stride_elems,
    int64_t M,
    int n_threads);

// Convenience wrapper for 2D/3D/4D GGML_OP_MUL_MAT (used by ggml-blas and standalone callers).
GGML_API bool ggml_amx_genlut_mul_mat_f32(
    const struct ggml_tensor * dst,
    int n_threads);

// Cooperative ggml-cpu threadpool hooks (zero circular dep on ggml-cpu, zero nested threadpools).
// 1. All threads call ggml_amx_genlut_cpu_eligible(dst) identically.
// 2. ith == 0 calls ggml_amx_genlut_cpu_begin(pool_key, dst); then barrier.
// 3. All threads call ggml_amx_genlut_cpu_pack(pool_key, dst, ith, nth); then barrier.
// 4. All threads call ggml_amx_genlut_cpu_compute(pool_key, dst, ith, nth); then barrier.
// 5. ith == 0 calls ggml_amx_genlut_cpu_end(pool_key); returns whether compute succeeded.
GGML_API bool ggml_amx_genlut_cpu_eligible(const struct ggml_tensor * dst);
GGML_API bool ggml_amx_genlut_cpu_begin(const void * pool_key, const struct ggml_tensor * dst);
GGML_API void ggml_amx_genlut_cpu_pack(const void * pool_key, const struct ggml_tensor * dst, int ith, int nth);
GGML_API bool ggml_amx_genlut_cpu_compute(const void * pool_key, struct ggml_tensor * dst, int ith, int nth);
GGML_API void ggml_amx_genlut_cpu_end(const void * pool_key);

// Evict any cached repacked weight slabs overlapping [buf_base, buf_base + buf_size).
GGML_API void ggml_amx_genlut_unregister_buffer(const void * buf_base, size_t buf_size);

// Clear the entire repacked weight cache.
GGML_API void ggml_amx_genlut_clear_cache(void);

// Log cumulative AMX GENLUT counters to stderr (also emitted at process exit when GGML_AMX_GENLUT_STATS=1).
GGML_API void ggml_amx_genlut_log_stats(void);

#else

static inline bool ggml_amx_genlut_available(void) { return false; }
static inline bool ggml_amx_genlut_type_supported(enum ggml_type type) { GGML_UNUSED(type); return false; }

static inline bool ggml_amx_genlut_mul_mat_plane_f32(
    enum ggml_type src0_type, const void * src0_plane_data, size_t src0_nb1,
    int64_t K, int64_t N, const float * src1_f32, int64_t src1_row_stride_elems,
    float * dst_f32, int64_t dst_row_stride_elems, int64_t M, int n_threads) {
    GGML_UNUSED(src0_type); GGML_UNUSED(src0_plane_data); GGML_UNUSED(src0_nb1);
    GGML_UNUSED(K); GGML_UNUSED(N); GGML_UNUSED(src1_f32);
    GGML_UNUSED(src1_row_stride_elems); GGML_UNUSED(dst_f32);
    GGML_UNUSED(dst_row_stride_elems); GGML_UNUSED(M); GGML_UNUSED(n_threads);
    return false;
}

static inline bool ggml_amx_genlut_mul_mat_f32(const struct ggml_tensor * dst, int n_threads) {
    GGML_UNUSED(dst); GGML_UNUSED(n_threads);
    return false;
}

static inline bool ggml_amx_genlut_cpu_eligible(const struct ggml_tensor * dst) { GGML_UNUSED(dst); return false; }
static inline bool ggml_amx_genlut_cpu_begin(const void * pool_key, const struct ggml_tensor * dst) {
    GGML_UNUSED(pool_key); GGML_UNUSED(dst); return false;
}
static inline void ggml_amx_genlut_cpu_pack(const void * pool_key, const struct ggml_tensor * dst, int ith, int nth) {
    GGML_UNUSED(pool_key); GGML_UNUSED(dst); GGML_UNUSED(ith); GGML_UNUSED(nth);
}
static inline bool ggml_amx_genlut_cpu_compute(const void * pool_key, struct ggml_tensor * dst, int ith, int nth) {
    GGML_UNUSED(pool_key); GGML_UNUSED(dst); GGML_UNUSED(ith); GGML_UNUSED(nth); return false;
}
static inline void ggml_amx_genlut_cpu_end(const void * pool_key) { GGML_UNUSED(pool_key); }
static inline void ggml_amx_genlut_unregister_buffer(const void * buf_base, size_t buf_size) {
    GGML_UNUSED(buf_base); GGML_UNUSED(buf_size);
}
static inline void ggml_amx_genlut_clear_cache(void) {}
static inline void ggml_amx_genlut_log_stats(void) {}

#endif

#ifdef __cplusplus
}
#endif
