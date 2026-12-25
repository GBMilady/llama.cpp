// ggml-amx-genlut.cpp — Apple Silicon bare-metal AMX Zoo:
//   - Mode 12 (u4->f16) + FMA16: exact Q4_0 / Q4_K
//   - Mode 14 (u5->f16) + FMA16: exact Q5_0 / Q5_K (zero-padding 320B / 8 K-steps)
//   - Mode  8 (u2->f16) + FMA16: exact Q2_K / TQ2_0 (512 weights per 128B load)
//   - Mode 11 (u4->f32) + FMA32: exact FP32-accumulated Q4_0 / Q4_K outlier & precision path
//   - AMX_MAC16 (i16->i32) + NEON SMMLA shadow co-issue: exact Q8_0
//   - AMX_MATFP (BF16->FP32, op=21, 32x32=2,048 ops/inst): native BF16 full-K accumulation
//   - AMX_MATINT (s8xs8->s16, op=20, 32x64=4,096 ops/inst): opt-in zero-overflow Q4_0 (K=32)
// Pure userland CPU/AMX, 0% GPU.

#if defined(__APPLE__) && defined(__aarch64__)

#include "ggml-amx-genlut.h"
#include "ggml-impl.h"
#include "ggml-quants.h"

#include <arm_neon.h>
#include <dispatch/dispatch.h>
#include <sys/sysctl.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <list>
#include <memory>
#include <mutex>
#include <unordered_map>

namespace {

// ---------------------------------------------------------------------------
// Configuration & Telemetry
// ---------------------------------------------------------------------------
struct AmxCfg {
    bool    enabled      = true;
    bool    force_f32    = false;
    bool    vec_m1       = true;
    bool    enable_q8    = true;
    bool    enable_bf16  = true;  // Native AMX_MATFP BF16->FP32 (32x32=2,048 ops/inst, full-K Z accum)
    bool    q4_matint    = false; // Opt-in signed AMX_MATINT s8xs8->s16 (32x64=4,096 ops/inst) for Q4_0
    bool    smmla_hybrid = true;  // Exp Patch B (M5): P-Everest AMX_MAC16 + NEON SMMLA shadow co-issue
    size_t  max_bytes    = 512ULL * 1024ULL * 1024ULL;
    int64_t min_m        = 8;
    int64_t blas_max_m   = 1024;
    bool    log_stats    = false;
};

static bool has_arm_i8mm() {
    static const bool avail = []() {
        int32_t val = 0;
        size_t len = sizeof(val);
        if (sysctlbyname("hw.optional.arm.FEAT_I8MM", &val, &len, nullptr, 0) == 0) {
            return val != 0;
        }
        return false;
    }();
    return avail;
}

static const AmxCfg & get_cfg() {
    static const AmxCfg cfg = []() {
        AmxCfg c;
        c.smmla_hybrid = has_arm_i8mm();
        if (const char * v = std::getenv("GGML_AMX_GENLUT")) {
            if (v[0] != '\0') c.enabled = (std::atoi(v) != 0);
        }
        if (const char * v = std::getenv("GGML_AMX_GENLUT_F32")) {
            if (v[0] != '\0') c.force_f32 = (std::atoi(v) != 0);
        }
        if (const char * v = std::getenv("GGML_AMX_GENLUT_VEC_M1")) {
            if (v[0] != '\0') c.vec_m1 = (std::atoi(v) != 0);
        }
        if (const char * v = std::getenv("GGML_AMX_GENLUT_Q8")) {
            if (v[0] != '\0') c.enable_q8 = (std::atoi(v) != 0);
        }
        if (const char * v = std::getenv("GGML_AMX_GENLUT_BF16")) {
            if (v[0] != '\0') c.enable_bf16 = (std::atoi(v) != 0);
        }
        if (const char * v = std::getenv("GGML_AMX_Q4_MATINT")) {
            if (v[0] != '\0') c.q4_matint = (std::atoi(v) != 0);
        }
        if (const char * v = std::getenv("GGML_AMX_SMMLA_HYBRID")) {
            if (v[0] != '\0') c.smmla_hybrid = (std::atoi(v) != 0) && has_arm_i8mm();
        }
        if (const char * v = std::getenv("GGML_AMX_GENLUT_CACHE_MB")) {
            if (v[0] != '\0') {
                long mb = std::atol(v);
                if (mb < 0) mb = 0;
                if (mb > 4096) mb = 4096;
                c.max_bytes = (size_t) mb * 1024ULL * 1024ULL;
            }
        }
        if (const char * v = std::getenv("GGML_AMX_GENLUT_MIN_M")) {
            if (v[0] != '\0') {
                int m = std::atoi(v);
                if (m >= 1 && m <= 256) c.min_m = m;
            }
        }
        if (const char * v = std::getenv("GGML_AMX_GENLUT_BLAS_MAX_M")) {
            if (v[0] != '\0') {
                int m = std::atoi(v);
                if (m >= 32 && m <= 65536) c.blas_max_m = m;
            }
        }
        if (const char * v = std::getenv("GGML_AMX_GENLUT_STATS")) {
            if (v[0] != '\0') c.log_stats = (std::atoi(v) != 0);
        }
        return c;
    }();
    return cfg;
}

struct AmxStats {
    std::atomic<uint64_t> calls{0};
    std::atomic<uint64_t> calls_f32{0};
    std::atomic<uint64_t> cache_hits{0};
    std::atomic<uint64_t> cache_misses{0};
    std::atomic<uint64_t> evictions{0};
    std::atomic<uint64_t> fallbacks{0};
    std::atomic<uint64_t> repack_us{0};

    ~AmxStats() {
        if (get_cfg().log_stats && calls.load(std::memory_order_relaxed) > 0) {
            ggml_amx_genlut_log_stats();
        }
    }
};

static AmxStats & get_stats() {
    static AmxStats s;
    return s;
}

static inline uint64_t now_us() {
    using clock = std::chrono::steady_clock;
    return (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(
        clock::now().time_since_epoch()).count();
}

// ---------------------------------------------------------------------------
// Apple Silicon AMX inline assembly helpers
// ---------------------------------------------------------------------------
static inline void amx_set(void) {
    __asm__ volatile("nop\n\tnop\n\tnop\n\t.word 0x00201220\n\t" : : : "memory");
}
static inline void amx_clr(void) {
    __asm__ volatile("nop\n\tnop\n\tnop\n\t.word 0x00201221\n\t" : : : "memory");
}
static inline void amx_ldx(uint64_t op) {
    register uint64_t r0 __asm__("x0") = op;
    __asm__ volatile(".word 0x00201000" : : "r"(r0) : "memory");
}
static inline void amx_ldy(uint64_t op) {
    register uint64_t r0 __asm__("x0") = op;
    __asm__ volatile(".word 0x00201020" : : "r"(r0) : "memory");
}
static inline void amx_stz(uint64_t op) {
    register uint64_t r0 __asm__("x0") = op;
    __asm__ volatile(".word 0x002010a0" : : "r"(r0) : "memory");
}
static inline void amx_fma32(uint64_t op) {
    register uint64_t r0 __asm__("x0") = op;
    __asm__ volatile(".word 0x00201180" : : "r"(r0) : "memory");
}
static inline void amx_fma16(uint64_t op) {
    register uint64_t r0 __asm__("x0") = op;
    __asm__ volatile(".word 0x002011e0" : : "r"(r0) : "memory");
}
// Patch 0101: AMX_MAC16 (op=14, bit62=1 -> INT16xINT16->INT32, 32x32=2,048 ops/inst)
//             & AMX_MATINT (op=20, bit50=1 -> UINT8xUINT8->UINT16, 32x64=4,096 ops/inst)
static inline void amx_mac16(uint64_t op) {
    register uint64_t r0 __asm__("x0") = op;
    __asm__ volatile(".word 0x002011c0" : : "r"(r0) : "memory");
}
static inline void amx_matint(uint64_t op) {
    register uint64_t r0 __asm__("x0") = op;
    __asm__ volatile(".word 0x00201280" : : "r"(r0) : "memory");
}
// AMX_MATFP (op=21, bits[45:42]=1 -> BF16xBF16->FP32, 32x32=2,048 ops/inst)
static inline void amx_matfp(uint64_t op) {
    register uint64_t r0 __asm__("x0") = op;
    __asm__ volatile(".word 0x002012a0" : : "r"(r0) : "memory");
}
static inline void amx_genlut(uint64_t op) {
    register uint64_t r0 __asm__("x0") = op;
    __asm__ volatile(".word 0x002012c0" : : "r"(r0) : "memory");
}

static inline uint64_t op_ldst_xy(const void * ptr, uint64_t reg, int pair) {
    return ((uint64_t) (uintptr_t) ptr & ((1ULL << 56) - 1ULL))
         | ((reg & 7ULL) << 56)
         | (pair ? (1ULL << 62) : 0ULL);
}
static inline uint64_t op_ldst_z(const void * ptr, uint64_t row) {
    return ((uint64_t) (uintptr_t) ptr & ((1ULL << 56) - 1ULL))
         | ((row & 63ULL) << 56);
}
static inline uint64_t op_genlut_x(uint64_t mode, uint64_t table_yreg, uint64_t dst_xreg, uint64_t src_x_byte_off) {
    uint64_t v = 0;
    v |= (table_yreg & 7ULL) << 60;
    v |= (1ULL << 59);              // table in Y
    v |= (mode & 15ULL) << 53;      // 8=u2->f16, 11=u4->f32, 12=u4->f16, 14=u5->f16
    v |= (dst_xreg & 7ULL) << 20;   // dst in X
    v |= (src_x_byte_off & 511ULL); // src in X
    return v;
}
static inline uint64_t op_fma16_mat(uint64_t y_off, uint64_t x_off, uint64_t z_row, int skip_z) {
    uint64_t v = 0;
    v |= (y_off & 511ULL);
    v |= (x_off & 511ULL) << 10;
    v |= (z_row & 63ULL) << 20;
    if (skip_z) v |= (1ULL << 27);
    return v;
}
// Patch 0098: AMX_FMA16 Vector Mode (bit 63 = 1): Z[z_row][j] += Y[y_off][j] * X[x_off][j] (j=0..31)
static inline uint64_t op_fma16_vec(uint64_t y_off, uint64_t x_off, uint64_t z_row, int skip_z) {
    uint64_t v = (1ULL << 63);
    v |= (y_off & 511ULL);
    v |= (x_off & 511ULL) << 10;
    v |= (z_row & 63ULL) << 20;
    if (skip_z) v |= (1ULL << 27);
    return v;
}
static inline uint64_t op_fma32_mat(uint64_t y_off, uint64_t x_off, uint64_t z_row, int skip_z) {
    uint64_t v = 0;
    v |= (y_off & 511ULL);
    v |= (x_off & 511ULL) << 10;
    v |= (z_row & 63ULL) << 20;
    if (skip_z) v |= (1ULL << 27);
    return v;
}
// AMX_MAC16 i16 x i16 -> i32 (bit 62 = 1): Z[2*m + (col & 1)][col >> 1] += Y[m] * X[col]
static inline uint64_t op_mac16_i32(uint64_t y_off, uint64_t x_off, int skip_z) {
    uint64_t v = (1ULL << 62);
    v |= (y_off & 511ULL);
    v |= (x_off & 511ULL) << 10;
    if (skip_z) v |= (1ULL << 27);
    return v;
}
// AMX_MATFP BF16 x BF16 -> FP32 (bits[45:42]=1, bits[28:27]=0 Y_SHUFFLE!)
// Z[2*m + (col & 1)][col >> 1] += bf16(Y[m]) * bf16(X[col]) (32x32 FP32 interleaved!)
static inline uint64_t op_matfp_bf16(uint64_t y_off, uint64_t x_off) {
    uint64_t v = (1ULL << 42);
    v |= (y_off & 511ULL);
    v |= (x_off & 511ULL) << 10;
    return v;
}
// AMX_MATINT s8 x s8 -> s16 (bit50=8b, bit27=interleaved 32x64 Z, bit63=X_SGN, bit26=Y_SGN)
// Z[2*m + (col & 1)][col >> 1] += int16(s8(Y[m]) * s8(X[col])) (32x64 = 4,096 ops/inst!)
static inline uint64_t op_matint_s8_s16(uint64_t y_off, uint64_t x_off) {
    uint64_t v = (1ULL << 50) | (1ULL << 27) | (1ULL << 63) | (1ULL << 26);
    v |= (y_off & 511ULL);
    v |= (x_off & 511ULL) << 10;
    return v;
}
// 2-instruction full 4KB Z-register zero via FMA16 (skip_z|skip_x|skip_y, zero memory traffic)
static inline void amx_zero_z_all(void) {
    amx_fma16((0ULL << 20) | (1ULL << 27) | (1ULL << 28) | (1ULL << 29));
    amx_fma16((1ULL << 20) | (1ULL << 27) | (1ULL << 28) | (1ULL << 29));
}

static inline uint16_t f32_to_bf16_rne(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return (uint16_t) ((u >> 16) | 0x0040u); // quiet NaN
    }
    const uint32_t rounding_bias = 0x00007FFFu + ((u >> 16) & 1u);
    return (uint16_t) ((u + rounding_bias) >> 16);
}

static inline float fp16_bits_to_f32(uint16_t u) {
    __fp16 h;
    std::memcpy(&h, &u, sizeof(h));
    return (float) h;
}

static inline void get_scale_min_k4_local(int j, const uint8_t * q, uint8_t * d, uint8_t * m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >>  4) | ((q[j - 0] >> 6) << 4);
    }
}

static inline void pack_u5(uint8_t * buf, int idx, uint32_t val) {
    const int bitpos  = idx * 5;
    const int bytepos = bitpos >> 3;
    const int shift   = bitpos & 7;
    if (shift <= 3) {
        const uint8_t mask = (uint8_t) (31u << shift);
        buf[bytepos] = (uint8_t) ((buf[bytepos] & ~mask) | ((val & 31u) << shift));
    } else {
        uint32_t w = (uint32_t) buf[bytepos] | ((uint32_t) buf[bytepos + 1] << 8);
        w = (w & ~(31u << shift)) | ((val & 31u) << shift);
        buf[bytepos]     = (uint8_t) (w & 0xFFu);
        buf[bytepos + 1] = (uint8_t) ((w >> 8) & 0xFFu);
    }
}

static void * aligned_alloc_zero(size_t align, size_t bytes) {
    if (bytes == 0) return nullptr;
    void * ptr = nullptr;
    if (posix_memalign(&ptr, align, bytes) != 0 || !ptr) {
        return nullptr;
    }
    std::memset(ptr, 0, bytes);
    return ptr;
}

static inline bool type_supported(enum ggml_type t) {
    switch (t) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_TQ2_0:
            return true;
        case GGML_TYPE_Q8_0:
            return get_cfg().enable_q8;
        case GGML_TYPE_BF16:
            return get_cfg().enable_bf16;
        default:
            return false;
    }
}

// ---------------------------------------------------------------------------
// Content fingerprint (~300 ns) so same-address buffer reuse never hits stale weights
// ---------------------------------------------------------------------------
static uint64_t fnv1a_mix(uint64_t h, const uint8_t * p, size_t n) {
    for (size_t i = 0; i < n; i++) {
        h ^= (uint64_t) p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static uint64_t tensor_fingerprint(const void * data, size_t total_bytes) {
    const uint8_t * p = (const uint8_t *) data;
    uint64_t h = 14695981039346656037ULL;
    h ^= (uint64_t) total_bytes;
    h *= 1099511628211ULL;

    if (total_bytes <= 1024) {
        return fnv1a_mix(h, p, total_bytes);
    }
    h = fnv1a_mix(h, p, 256);
    h = fnv1a_mix(h, p + (total_bytes / 2) - 128, 256);
    h = fnv1a_mix(h, p + total_bytes - 256, 256);

    const size_t n_samples = 32;
    const size_t stride = (total_bytes - 8) / n_samples;
    for (size_t i = 0; i < n_samples; i++) {
        uint64_t w = 0;
        std::memcpy(&w, p + i * stride, sizeof(w));
        h ^= w;
        h *= 1099511628211ULL;
    }
    return h;
}

// ---------------------------------------------------------------------------
// Repacked Quantized Slab Layout (all 6 types + FP32 exact mode for Q4_0/Q4_K)
//   Per (64-col tile nt, k_sub-element sub-block kb):
//     [0 .. w_bytes-1]: packed indices (u2: 16B/K, u4: 32B/K, u5: 40B/K)
//     [w_bytes .. +scale_bytes]: per-row d_sub[64] (f16=128B or f32=256B)
//     [w_bytes+scale_bytes ..]:  per-row m_sub[64] (if has_min)
// ---------------------------------------------------------------------------
enum AmxMode : uint8_t {
    AMX_MODE_U4_F16     = 0, // Mode 12 + FMA16 (Q4_0, Q4_K)
    AMX_MODE_U5_F16     = 1, // Mode 14 + FMA16 (Q5_0, Q5_K)
    AMX_MODE_U2_F16     = 2, // Mode  8 + FMA16 (Q2_K, TQ2_0)
    AMX_MODE_U4_F32     = 3, // Mode 11 + FMA32 (Q4_0, Q4_K exact FP32 / extreme scale)
    AMX_MODE_I8_MAC16   = 4, // Patch 0101: AMX_MAC16 (op=14, bit62=1, i16xi16->i32) exact Q8_0
    AMX_MODE_BF16_MATFP = 5, // AMX_MATFP (op=21, BF16->FP32, full-K Z accum)
    AMX_MODE_Q4_MATINT  = 6, // AMX_MATINT (op=20, s8xs8->s16, 32x64=4,096 ops/inst) Q4_0
};

struct RepackedSlab {
    enum ggml_type type        = GGML_TYPE_COUNT;
    AmxMode        mode        = AMX_MODE_U4_F16;
    int            N           = 0;
    int            K           = 0;
    int            nb_n        = 0;
    int            k_sub       = 32;
    int            nb_k        = 0;
    bool           has_min     = false;
    bool           f32_scales  = false;
    size_t         w_bytes     = 0;
    size_t         slab_bytes  = 0;
    size_t         alloc_bytes = 0;
    uintptr_t      raw_base    = 0;
    size_t         raw_bytes   = 0;
    uint8_t      * data        = nullptr;

    ~RepackedSlab() {
        std::free(data);
    }
};

static std::shared_ptr<const RepackedSlab> repack_q4_K(
    const void * src, size_t src_nb1, int N, int K, bool use_f32
) {
    auto r = std::make_shared<RepackedSlab>();
    r->type        = GGML_TYPE_Q4_K;
    r->mode        = use_f32 ? AMX_MODE_U4_F32 : AMX_MODE_U4_F16;
    r->N           = N;
    r->K           = K;
    r->nb_n        = (N + 63) / 64;
    r->k_sub       = 32;
    r->nb_k        = K / 32;
    r->has_min     = true;
    r->f32_scales  = use_f32;
    r->w_bytes     = 1024;
    r->slab_bytes  = use_f32 ? 1536 : 1280; // 1024 + 2*(256 or 128)
    r->alloc_bytes = (size_t) r->nb_n * (size_t) r->nb_k * r->slab_bytes;
    r->raw_base    = (uintptr_t) src;
    r->raw_bytes   = (size_t) N * src_nb1;
    r->data        = (uint8_t *) aligned_alloc_zero(128, r->alloc_bytes);
    if (!r->data) return nullptr;

    const uint8_t * base = (const uint8_t *) src;
    const int n_sb_per_row = K / QK_K;

    for (int nt = 0; nt < r->nb_n; nt++) {
        for (int sb = 0; sb < n_sb_per_row; sb++) {
            for (int c = 0; c < 64; c++) {
                const int row = nt * 64 + c;
                if (row >= N) continue;
                const block_q4_K * row_blks = (const block_q4_K *) (base + (size_t) row * src_nb1);
                const block_q4_K & blk = row_blks[sb];
                const float d    = fp16_bits_to_f32(blk.d);
                const float dmin = fp16_bits_to_f32(blk.dmin);
                if (!std::isfinite(d) || !std::isfinite(dmin)) return nullptr;

                int is = 0;
                const uint8_t * qptr = blk.qs;
                const int byte_col = c >> 1;
                const int shift    = (c & 1) ? 4 : 0;

                for (int pair = 0; pair < 4; pair++) {
                    uint8_t sc1, m1, sc2, m2;
                    get_scale_min_k4_local(is + 0, blk.scales, &sc1, &m1);
                    get_scale_min_k4_local(is + 1, blk.scales, &sc2, &m2);

                    const float ds1 = d    * (float) sc1;
                    const float ms1 = dmin * (float) m1;
                    const float ds2 = d    * (float) sc2;
                    const float ms2 = dmin * (float) m2;
                    if (!std::isfinite(ds1) || !std::isfinite(ms1) ||
                        !std::isfinite(ds2) || !std::isfinite(ms2)) {
                        return nullptr;
                    }
                    if (!use_f32 &&
                        (std::fabs(ds1) > 65504.0f || std::fabs(ms1) > 65504.0f ||
                         std::fabs(ds2) > 65504.0f || std::fabs(ms2) > 65504.0f)) {
                        // Automatically promote to exact FP32 Mode 11 + FMA32!
                        return repack_q4_K(src, src_nb1, N, K, true);
                    }

                    const int kb1 = sb * 8 + pair * 2;
                    const int kb2 = kb1 + 1;
                    uint8_t * s1 = r->data + ((size_t) nt * (size_t) r->nb_k + (size_t) kb1) * r->slab_bytes;
                    uint8_t * s2 = r->data + ((size_t) nt * (size_t) r->nb_k + (size_t) kb2) * r->slab_bytes;

                    if (use_f32) {
                        ((float *) (s1 + 1024))[c] = ds1;
                        ((float *) (s1 + 1280))[c] = ms1;
                        ((float *) (s2 + 1024))[c] = ds2;
                        ((float *) (s2 + 1280))[c] = ms2;
                    } else {
                        ((__fp16 *) (s1 + 1024))[c] = (__fp16) ds1;
                        ((__fp16 *) (s1 + 1152))[c] = (__fp16) ms1;
                        ((__fp16 *) (s2 + 1024))[c] = (__fp16) ds2;
                        ((__fp16 *) (s2 + 1152))[c] = (__fp16) ms2;
                    }

                    for (int l = 0; l < 32; l++) {
                        s1[l * 32 + byte_col] |= (uint8_t) ((qptr[l] & 0x0F) << shift);
                        s2[l * 32 + byte_col] |= (uint8_t) ((qptr[l] >> 4)   << shift);
                    }
                    qptr += 32;
                    is += 2;
                }
            }
        }
    }
    return r;
}

static std::shared_ptr<const RepackedSlab> repack_q4_0(
    const void * src, size_t src_nb1, int N, int K, bool use_f32
) {
    auto r = std::make_shared<RepackedSlab>();
    r->type        = GGML_TYPE_Q4_0;
    r->mode        = use_f32 ? AMX_MODE_U4_F32 : AMX_MODE_U4_F16;
    r->N           = N;
    r->K           = K;
    r->nb_n        = (N + 63) / 64;
    r->k_sub       = 32;
    r->nb_k        = K / 32;
    r->has_min     = false;
    r->f32_scales  = use_f32;
    r->w_bytes     = 1024;
    r->slab_bytes  = use_f32 ? 1280 : 1152;
    r->alloc_bytes = (size_t) r->nb_n * (size_t) r->nb_k * r->slab_bytes;
    r->raw_base    = (uintptr_t) src;
    r->raw_bytes   = (size_t) N * src_nb1;
    r->data        = (uint8_t *) aligned_alloc_zero(128, r->alloc_bytes);
    if (!r->data) return nullptr;

    const uint8_t * base = (const uint8_t *) src;
    for (int nt = 0; nt < r->nb_n; nt++) {
        for (int kb = 0; kb < r->nb_k; kb++) {
            uint8_t * s = r->data + ((size_t) nt * (size_t) r->nb_k + (size_t) kb) * r->slab_bytes;
            for (int c = 0; c < 64; c++) {
                const int row = nt * 64 + c;
                if (row >= N) continue;
                const block_q4_0 * row_blks = (const block_q4_0 *) (base + (size_t) row * src_nb1);
                const block_q4_0 & blk = row_blks[kb];
                const float d = fp16_bits_to_f32(blk.d);
                if (!std::isfinite(d)) return nullptr;
                if (!use_f32 && std::fabs(d) > 65504.0f) {
                    return repack_q4_0(src, src_nb1, N, K, true);
                }
                if (use_f32) ((float *)  (s + 1024))[c] = d;
                else         ((__fp16 *) (s + 1024))[c] = (__fp16) d;
                const int byte_col = c >> 1;
                const int shift    = (c & 1) ? 4 : 0;
                for (int l = 0; l < 16; l++) {
                    s[ l       * 32 + byte_col] |= (uint8_t) ((blk.qs[l] & 0x0F) << shift);
                    s[(l + 16) * 32 + byte_col] |= (uint8_t) ((blk.qs[l] >> 4)   << shift);
                }
            }
        }
    }
    return r;
}

static std::shared_ptr<const RepackedSlab> repack_q4_0_matint(
    const void * src, size_t src_nb1, int N, int K
) {
    auto r = std::make_shared<RepackedSlab>();
    r->type        = GGML_TYPE_Q4_0;
    r->mode        = AMX_MODE_Q4_MATINT;
    r->N           = N;
    r->K           = K;
    r->nb_n        = (N + 63) / 64;
    r->k_sub       = 32;
    r->nb_k        = K / 32;
    r->has_min     = false;
    r->f32_scales  = true;
    r->w_bytes     = 2048; // 32_K * 64_N * int8_t
    r->slab_bytes  = 2304; // 2048 + 256 B float d[64] (exact 128B multiple)
    r->alloc_bytes = (size_t) r->nb_n * (size_t) r->nb_k * r->slab_bytes;
    r->raw_base    = (uintptr_t) src;
    r->raw_bytes   = (size_t) N * src_nb1;
    r->data        = (uint8_t *) aligned_alloc_zero(128, r->alloc_bytes);
    if (!r->data) return nullptr;

    const uint8_t * base = (const uint8_t *) src;
    for (int nt = 0; nt < r->nb_n; nt++) {
        for (int kb = 0; kb < r->nb_k; kb++) {
            uint8_t * s  = r->data + ((size_t) nt * (size_t) r->nb_k + (size_t) kb) * r->slab_bytes;
            int8_t  * wd = (int8_t *) s;
            float   * dd = (float *) (s + 2048);
            for (int c = 0; c < 64; c++) {
                const int row = nt * 64 + c;
                if (row >= N) continue;
                const block_q4_0 * row_blks = (const block_q4_0 *) (base + (size_t) row * src_nb1);
                const block_q4_0 & blk = row_blks[kb];
                const float d = fp16_bits_to_f32(blk.d);
                if (!std::isfinite(d)) return nullptr;
                dd[c] = d;
                for (int l = 0; l < 16; l++) {
                    wd[ l       * 64 + c] = (int8_t) ((int) (blk.qs[l] & 0x0F) - 8);
                    wd[(l + 16) * 64 + c] = (int8_t) ((int) (blk.qs[l] >> 4)   - 8);
                }
            }
        }
    }
    return r;
}

static std::shared_ptr<const RepackedSlab> repack_q5_0(
    const void * src, size_t src_nb1, int N, int K
) {
    auto r = std::make_shared<RepackedSlab>();
    r->type        = GGML_TYPE_Q5_0;
    r->mode        = AMX_MODE_U5_F16;
    r->N           = N;
    r->K           = K;
    r->nb_n        = (N + 63) / 64;
    r->k_sub       = 32;
    r->nb_k        = K / 32;
    r->has_min     = false;
    r->f32_scales  = false;
    r->w_bytes     = 1280; // 32 * 40 B (zero padding!)
    r->slab_bytes  = 1408; // 1280 + 128 d_h (exact 128B multiple)
    r->alloc_bytes = (size_t) r->nb_n * (size_t) r->nb_k * r->slab_bytes;
    r->raw_base    = (uintptr_t) src;
    r->raw_bytes   = (size_t) N * src_nb1;
    r->data        = (uint8_t *) aligned_alloc_zero(128, r->alloc_bytes);
    if (!r->data) return nullptr;

    const uint8_t * base = (const uint8_t *) src;
    for (int nt = 0; nt < r->nb_n; nt++) {
        for (int kb = 0; kb < r->nb_k; kb++) {
            uint8_t * s = r->data + ((size_t) nt * (size_t) r->nb_k + (size_t) kb) * r->slab_bytes;
            for (int c = 0; c < 64; c++) {
                const int row = nt * 64 + c;
                if (row >= N) continue;
                const block_q5_0 * row_blks = (const block_q5_0 *) (base + (size_t) row * src_nb1);
                const block_q5_0 & blk = row_blks[kb];
                const float d = fp16_bits_to_f32(blk.d);
                if (!std::isfinite(d) || std::fabs(d) > 65504.0f) return nullptr;
                ((__fp16 *) (s + 1280))[c] = (__fp16) d;

                uint32_t qh = 0;
                std::memcpy(&qh, blk.qh, sizeof(qh));
                for (int j = 0; j < 16; j++) {
                    const uint32_t xh0 = ((qh >> (j +  0)) << 4) & 0x10u;
                    const uint32_t xh1 = ((qh >> (j + 12))     ) & 0x10u;
                    const uint32_t v0  = (uint32_t) (blk.qs[j] & 0x0F) | xh0;
                    const uint32_t v1  = (uint32_t) (blk.qs[j] >>   4) | xh1;
                    pack_u5(s +  j       * 40, c, v0);
                    pack_u5(s + (j + 16) * 40, c, v1);
                }
            }
        }
    }
    return r;
}

static std::shared_ptr<const RepackedSlab> repack_q5_K(
    const void * src, size_t src_nb1, int N, int K
) {
    auto r = std::make_shared<RepackedSlab>();
    r->type        = GGML_TYPE_Q5_K;
    r->mode        = AMX_MODE_U5_F16;
    r->N           = N;
    r->K           = K;
    r->nb_n        = (N + 63) / 64;
    r->k_sub       = 32;
    r->nb_k        = K / 32;
    r->has_min     = true;
    r->f32_scales  = false;
    r->w_bytes     = 1280; // 32 * 40 B
    r->slab_bytes  = 1536; // 1280 + 128 d_h + 128 m_h
    r->alloc_bytes = (size_t) r->nb_n * (size_t) r->nb_k * r->slab_bytes;
    r->raw_base    = (uintptr_t) src;
    r->raw_bytes   = (size_t) N * src_nb1;
    r->data        = (uint8_t *) aligned_alloc_zero(128, r->alloc_bytes);
    if (!r->data) return nullptr;

    const uint8_t * base = (const uint8_t *) src;
    const int n_sb_per_row = K / QK_K;

    for (int nt = 0; nt < r->nb_n; nt++) {
        for (int sb = 0; sb < n_sb_per_row; sb++) {
            for (int c = 0; c < 64; c++) {
                const int row = nt * 64 + c;
                if (row >= N) continue;
                const block_q5_K * row_blks = (const block_q5_K *) (base + (size_t) row * src_nb1);
                const block_q5_K & blk = row_blks[sb];
                const float d    = fp16_bits_to_f32(blk.d);
                const float dmin = fp16_bits_to_f32(blk.dmin);
                if (!std::isfinite(d) || !std::isfinite(dmin)) return nullptr;

                int is = 0;
                const uint8_t * ql = blk.qs;
                const uint8_t * qh = blk.qh;
                uint8_t u1 = 1, u2 = 2;

                for (int pair = 0; pair < 4; pair++) {
                    uint8_t sc1, m1, sc2, m2;
                    get_scale_min_k4_local(is + 0, blk.scales, &sc1, &m1);
                    get_scale_min_k4_local(is + 1, blk.scales, &sc2, &m2);
                    const float ds1 = d    * (float) sc1;
                    const float ms1 = dmin * (float) m1;
                    const float ds2 = d    * (float) sc2;
                    const float ms2 = dmin * (float) m2;
                    if (!std::isfinite(ds1) || !std::isfinite(ms1) ||
                        !std::isfinite(ds2) || !std::isfinite(ms2) ||
                        std::fabs(ds1) > 65504.0f || std::fabs(ms1) > 65504.0f ||
                        std::fabs(ds2) > 65504.0f || std::fabs(ms2) > 65504.0f) {
                        return nullptr;
                    }

                    uint8_t * s1 = r->data + ((size_t) nt * (size_t) r->nb_k + (size_t) (sb * 8 + pair * 2))     * r->slab_bytes;
                    uint8_t * s2 = r->data + ((size_t) nt * (size_t) r->nb_k + (size_t) (sb * 8 + pair * 2 + 1)) * r->slab_bytes;
                    ((__fp16 *) (s1 + 1280))[c] = (__fp16) ds1;
                    ((__fp16 *) (s1 + 1408))[c] = (__fp16) ms1;
                    ((__fp16 *) (s2 + 1280))[c] = (__fp16) ds2;
                    ((__fp16 *) (s2 + 1408))[c] = (__fp16) ms2;

                    for (int l = 0; l < 32; l++) {
                        const uint32_t v1 = (uint32_t) (ql[l] & 0x0F) + ((qh[l] & u1) ? 16u : 0u);
                        const uint32_t v2 = (uint32_t) (ql[l] >>   4) + ((qh[l] & u2) ? 16u : 0u);
                        pack_u5(s1 + l * 40, c, v1);
                        pack_u5(s2 + l * 40, c, v2);
                    }
                    ql += 32;
                    is += 2;
                    u1 <<= 2;
                    u2 <<= 2;
                }
            }
        }
    }
    return r;
}

static std::shared_ptr<const RepackedSlab> repack_q2_K(
    const void * src, size_t src_nb1, int N, int K
) {
    auto r = std::make_shared<RepackedSlab>();
    r->type        = GGML_TYPE_Q2_K;
    r->mode        = AMX_MODE_U2_F16;
    r->N           = N;
    r->K           = K;
    r->nb_n        = (N + 63) / 64;
    r->k_sub       = 16;
    r->nb_k        = K / 16;
    r->has_min     = true;
    r->f32_scales  = false;
    r->w_bytes     = 256; // 16 * 16 B
    r->slab_bytes  = 512; // 256 + 128 d_h + 128 m_h
    r->alloc_bytes = (size_t) r->nb_n * (size_t) r->nb_k * r->slab_bytes;
    r->raw_base    = (uintptr_t) src;
    r->raw_bytes   = (size_t) N * src_nb1;
    r->data        = (uint8_t *) aligned_alloc_zero(128, r->alloc_bytes);
    if (!r->data) return nullptr;

    const uint8_t * base = (const uint8_t *) src;
    const int n_sb_per_row = K / QK_K;

    for (int nt = 0; nt < r->nb_n; nt++) {
        for (int sb = 0; sb < n_sb_per_row; sb++) {
            for (int c = 0; c < 64; c++) {
                const int row = nt * 64 + c;
                if (row >= N) continue;
                const block_q2_K * row_blks = (const block_q2_K *) (base + (size_t) row * src_nb1);
                const block_q2_K & blk = row_blks[sb];
                const float d    = fp16_bits_to_f32(blk.d);
                const float dmin = fp16_bits_to_f32(blk.dmin);
                if (!std::isfinite(d) || !std::isfinite(dmin)) return nullptr;

                const int byte_col = c >> 2;
                const int shift_c  = (c & 3) * 2;
                const uint8_t * q = blk.qs;
                int is = 0;
                for (int n = 0; n < QK_K; n += 128) {
                    int shift = 0;
                    for (int j = 0; j < 4; j++) {
                        for (int half = 0; half < 2; half++) {
                            const uint8_t sc = blk.scales[is];
                            const float ds = d    * (float) (sc & 0x0F);
                            const float ms = dmin * (float) (sc >> 4);
                            if (!std::isfinite(ds) || !std::isfinite(ms) ||
                                std::fabs(ds) > 65504.0f || std::fabs(ms) > 65504.0f) {
                                return nullptr;
                            }
                            uint8_t * s = r->data + ((size_t) nt * (size_t) r->nb_k + (size_t) (sb * 16 + is)) * r->slab_bytes;
                            ((__fp16 *) (s + 256))[c] = (__fp16) ds;
                            ((__fp16 *) (s + 384))[c] = (__fp16) ms;
                            for (int l = 0; l < 16; l++) {
                                const uint8_t v = (q[half * 16 + l] >> shift) & 3u;
                                s[l * 16 + byte_col] |= (uint8_t) (v << shift_c);
                            }
                            is++;
                        }
                        shift += 2;
                    }
                    q += 32;
                }
            }
        }
    }
    return r;
}

static std::shared_ptr<const RepackedSlab> repack_tq2_0(
    const void * src, size_t src_nb1, int N, int K
) {
    auto r = std::make_shared<RepackedSlab>();
    r->type        = GGML_TYPE_TQ2_0;
    r->mode        = AMX_MODE_U2_F16;
    r->N           = N;
    r->K           = K;
    r->nb_n        = (N + 63) / 64;
    r->k_sub       = 256;
    r->nb_k        = K / 256;
    r->has_min     = false;
    r->f32_scales  = false;
    r->w_bytes     = 4096; // 256 * 16 B
    r->slab_bytes  = 4224; // 4096 + 128 d_h (multiple of 128 B)
    r->alloc_bytes = (size_t) r->nb_n * (size_t) r->nb_k * r->slab_bytes;
    r->raw_base    = (uintptr_t) src;
    r->raw_bytes   = (size_t) N * src_nb1;
    r->data        = (uint8_t *) aligned_alloc_zero(128, r->alloc_bytes);
    if (!r->data) return nullptr;

    const uint8_t * base = (const uint8_t *) src;
    for (int nt = 0; nt < r->nb_n; nt++) {
        for (int sb = 0; sb < r->nb_k; sb++) {
            uint8_t * s = r->data + ((size_t) nt * (size_t) r->nb_k + (size_t) sb) * r->slab_bytes;
            for (int c = 0; c < 64; c++) {
                const int row = nt * 64 + c;
                if (row >= N) continue;
                const block_tq2_0 * row_blks = (const block_tq2_0 *) (base + (size_t) row * src_nb1);
                const block_tq2_0 & blk = row_blks[sb];
                const float d = fp16_bits_to_f32(blk.d);
                if (!std::isfinite(d) || std::fabs(d) > 65504.0f) return nullptr;
                ((__fp16 *) (s + 4096))[c] = (__fp16) d;

                const int byte_col = c >> 2;
                const int shift_c  = (c & 3) * 2;
                int k = 0;
                for (size_t j = 0; j < sizeof(blk.qs); j += 32) {
                    for (int l = 0; l < 4; l++) {
                        for (int m = 0; m < 32; m++) {
                            const uint8_t q = (blk.qs[j + m] >> (l * 2)) & 3u;
                            s[k * 16 + byte_col] |= (uint8_t) (q << shift_c);
                            k++;
                        }
                    }
                }
            }
        }
    }
    return r;
}

// Repack Q8_0 -> [nb_n(32-col)][nb_k(32-K)] {
//   int16_t w_i16[32_K][32_N]              (2048 B, offset 0)    — for AMX_MAC16
//   float   d[32]                          ( 128 B, offset 2048) — per-col FP32 scales
//   int8_t  w_smmla[16_npairs][4_k8][2x8]  (1024 B, offset 2176) — for NEON SMMLA shadow co-issue
// }
static std::shared_ptr<RepackedSlab> repack_q8_0(
    const void * src, size_t src_nb1, int N, int K
) {
    auto r = std::make_shared<RepackedSlab>();
    r->type        = GGML_TYPE_Q8_0;
    r->mode        = AMX_MODE_I8_MAC16;
    r->N           = N;
    r->K           = K;
    r->nb_n        = (N + 31) / 32;
    r->k_sub       = 32;
    r->nb_k        = K / 32;
    r->has_min     = false;
    r->f32_scales  = true;
    r->w_bytes     = 2048; // 32 K * 32 N * 2 B (int16_t)
    r->slab_bytes  = 3200; // 2048 + 128 B float d[32] + 1024 B SMMLA int8 (64 B aligned)
    r->alloc_bytes = (size_t) r->nb_n * (size_t) r->nb_k * r->slab_bytes;
    r->raw_base    = (uintptr_t) src;
    r->raw_bytes   = (size_t) N * src_nb1;
    r->data        = (uint8_t *) aligned_alloc_zero(128, r->alloc_bytes);
    if (!r->data) return nullptr;

    const uint8_t * base = (const uint8_t *) src;
    for (int nt = 0; nt < r->nb_n; nt++) {
        for (int kb = 0; kb < r->nb_k; kb++) {
            uint8_t * s   = r->data + ((size_t) nt * (size_t) r->nb_k + (size_t) kb) * r->slab_bytes;
            int16_t * wd  = (int16_t *) s;
            float   * dd  = (float *) (s + 2048);
            int8_t  * ws  = (int8_t *) (s + 2176);
            for (int c = 0; c < 32; c++) {
                const int row = nt * 32 + c;
                if (row >= N) continue;
                const block_q8_0 * row_blks = (const block_q8_0 *) (base + (size_t) row * src_nb1);
                const block_q8_0 & blk = row_blks[kb];
                const float d = fp16_bits_to_f32(blk.d);
                if (!std::isfinite(d)) return nullptr;
                dd[c] = d;
                const int np = c >> 1;
                const int ni = c & 1;
                for (int k = 0; k < 32; k++) {
                    wd[k * 32 + c] = (int16_t) blk.qs[k];
                    // SMMLA layout: [np=0..15][k8=0..3][ni=0..1][l=0..7] -> 16B per vld1q_s8
                    ws[(np * 4 + (k >> 3)) * 16 + ni * 8 + (k & 7)] = blk.qs[k];
                }
            }
        }
    }
    return r;
}

// Repack BF16 -> [nb_n(32-col)][K_pad(mult of 4)][32_N] uint16_t (256 B per 4 K-steps = 2x 128B-pair AMX_LDX!)
static std::shared_ptr<const RepackedSlab> repack_bf16(
    const void * src, size_t src_nb1, int N, int K
) {
    auto r = std::make_shared<RepackedSlab>();
    const int k_pad = (K + 3) & ~3;
    r->type        = GGML_TYPE_BF16;
    r->mode        = AMX_MODE_BF16_MATFP;
    r->N           = N;
    r->K           = K;
    r->nb_n        = (N + 31) / 32;
    r->k_sub       = 4;
    r->nb_k        = k_pad / 4;
    r->has_min     = false;
    r->f32_scales  = false;
    r->w_bytes     = 256; // 4 K-steps * 32 N * 2 B
    r->slab_bytes  = 256; // exact 2x 128B-pair!
    r->alloc_bytes = (size_t) r->nb_n * (size_t) r->nb_k * r->slab_bytes;
    r->raw_base    = (uintptr_t) src;
    r->raw_bytes   = (size_t) N * src_nb1;
    r->data        = (uint8_t *) aligned_alloc_zero(128, r->alloc_bytes);
    if (!r->data) return nullptr;

    const uint8_t * base = (const uint8_t *) src;
    for (int nt = 0; nt < r->nb_n; nt++) {
        uint16_t * tile = (uint16_t *) (r->data + (size_t) nt * (size_t) r->nb_k * r->slab_bytes);
        for (int c = 0; c < 32; c++) {
            const int row = nt * 32 + c;
            if (row >= N) continue;
            const uint16_t * src_row = (const uint16_t *) (base + (size_t) row * src_nb1);
            for (int k = 0; k < K; k++) {
                const uint16_t w = src_row[k];
                if ((w & 0x7F80u) == 0x7F80u) return nullptr; // NaN/Inf -> safe CPU reference fallback
                tile[(size_t) k * 32 + (size_t) c] = w;
            }
        }
    }
    return r;
}

static std::shared_ptr<const RepackedSlab> repack_dispatch(
    enum ggml_type type, const void * raw, size_t nb1, int N, int K
) {
    const auto & cfg = get_cfg();
    switch (type) {
        case GGML_TYPE_Q4_K:  return repack_q4_K (raw, nb1, N, K, cfg.force_f32);
        case GGML_TYPE_Q4_0:  return cfg.q4_matint && !cfg.force_f32
                                     ? repack_q4_0_matint(raw, nb1, N, K)
                                     : repack_q4_0(raw, nb1, N, K, cfg.force_f32);
        case GGML_TYPE_Q5_0:  return repack_q5_0 (raw, nb1, N, K);
        case GGML_TYPE_Q5_K:  return repack_q5_K (raw, nb1, N, K);
        case GGML_TYPE_Q2_K:  return repack_q2_K (raw, nb1, N, K);
        case GGML_TYPE_TQ2_0: return repack_tq2_0(raw, nb1, N, K);
        case GGML_TYPE_Q8_0:  return repack_q8_0 (raw, nb1, N, K);
        case GGML_TYPE_BF16:  return repack_bf16 (raw, nb1, N, K);
        default: return nullptr;
    }
}

// ---------------------------------------------------------------------------
// Bounded LRU Weight Cache (single mutex, never held during repack/AMX!)
// ---------------------------------------------------------------------------
struct CacheKey {
    uintptr_t      ptr;
    enum ggml_type type;
    int            K;
    int            N;
    size_t         nb1;
    uint64_t       fingerprint;
    uint8_t        flags;

    bool operator==(const CacheKey & o) const {
        return ptr == o.ptr && type == o.type && K == o.K && N == o.N &&
               nb1 == o.nb1 && fingerprint == o.fingerprint && flags == o.flags;
    }
};

struct CacheKeyHash {
    size_t operator()(const CacheKey & k) const noexcept {
        uint64_t h = (uint64_t) k.ptr ^ (k.fingerprint * 0x9e3779b97f4a7c15ULL);
        h ^= ((uint64_t) k.K << 32) ^ (uint64_t) k.N ^ ((uint64_t) k.type << 56) ^ (uint64_t) k.nb1 ^ (uint64_t) k.flags;
        return (size_t) h;
    }
};

struct CacheState {
    std::mutex mtx;
    struct Entry {
        CacheKey key;
        std::shared_ptr<const RepackedSlab> val;
    };
    std::list<Entry> lru;
    std::unordered_map<CacheKey, std::list<Entry>::iterator, CacheKeyHash> map;
    size_t total_bytes = 0;
};

static CacheState & get_cache() {
    static CacheState c;
    return c;
}

static std::shared_ptr<const RepackedSlab> get_or_repack_weight(
    enum ggml_type type, const void * raw, size_t nb1, int N, int K
) {
    const size_t raw_bytes = (size_t) N * nb1;
    const uint64_t fp = tensor_fingerprint(raw, raw_bytes);
    const auto & cfg = get_cfg();
    const uint8_t cflags = (uint8_t) ((cfg.force_f32 ? 1u : 0u) | (cfg.q4_matint ? 2u : 0u));
    const CacheKey key { (uintptr_t) raw, type, K, N, nb1, fp, cflags };

    auto & cache = get_cache();
    const size_t max_bytes = get_cfg().max_bytes;

    if (max_bytes > 0) {
        std::lock_guard<std::mutex> lock(cache.mtx);
        auto it = cache.map.find(key);
        if (it != cache.map.end()) {
            cache.lru.splice(cache.lru.begin(), cache.lru, it->second);
            get_stats().cache_hits.fetch_add(1, std::memory_order_relaxed);
            return it->second->val;
        }
    }

    get_stats().cache_misses.fetch_add(1, std::memory_order_relaxed);
    const uint64_t t0 = now_us();
    auto repacked = repack_dispatch(type, raw, nb1, N, K);
    get_stats().repack_us.fetch_add(now_us() - t0, std::memory_order_relaxed);
    if (!repacked) return nullptr;

    if (max_bytes > 0 && repacked->alloc_bytes <= max_bytes) {
        std::lock_guard<std::mutex> lock(cache.mtx);
        for (auto it = cache.lru.begin(); it != cache.lru.end(); ) {
            if (it->key.ptr == key.ptr && !(it->key == key)) {
                cache.total_bytes -= it->val->alloc_bytes;
                cache.map.erase(it->key);
                it = cache.lru.erase(it);
                get_stats().evictions.fetch_add(1, std::memory_order_relaxed);
            } else {
                ++it;
            }
        }

        auto existing = cache.map.find(key);
        if (existing != cache.map.end()) {
            cache.lru.splice(cache.lru.begin(), cache.lru, existing->second);
            return existing->second->val;
        }

        while (!cache.lru.empty() && cache.total_bytes + repacked->alloc_bytes > max_bytes) {
            auto & back = cache.lru.back();
            cache.total_bytes -= back.val->alloc_bytes;
            cache.map.erase(back.key);
            cache.lru.pop_back();
            get_stats().evictions.fetch_add(1, std::memory_order_relaxed);
        }

        cache.lru.push_front(CacheState::Entry { key, repacked });
        cache.map[key] = cache.lru.begin();
        cache.total_bytes += repacked->alloc_bytes;
    }

    return repacked;
}

// ---------------------------------------------------------------------------
// Activation Packing (128B-aligned for 128B-pair AMX_LDY streaming!)
// ---------------------------------------------------------------------------
enum ActKind : uint8_t {
    ACT_F16    = 0,
    ACT_F32    = 1,
    ACT_I16_Q8 = 2,
    ACT_BF16   = 3,
    ACT_I8_Q4  = 4,
};

static inline ActKind act_kind_for_mode(AmxMode mode) {
    switch (mode) {
        case AMX_MODE_U4_F32:     return ACT_F32;
        case AMX_MODE_I8_MAC16:   return ACT_I16_Q8;
        case AMX_MODE_BF16_MATFP: return ACT_BF16;
        case AMX_MODE_Q4_MATINT:  return ACT_I8_Q4;
        default:                  return ACT_F16;
    }
}

struct PackedAct {
    uint16_t * X_T_f16    = nullptr; // FP16, int16 (Q8_0), or BF16 (MATFP)
    float    * X_T_f32    = nullptr;
    int8_t   * X_smmla_i8 = nullptr; // SMMLA (Q8_0) or MATINT s8 (Q4_0)
    float    * X_sc       = nullptr;
    float    * X_sc_i8    = nullptr;
    float    * X_sum      = nullptr;
    size_t     cap_x_f16  = 0; // bytes
    size_t     cap_x_f32  = 0; // bytes
    size_t     cap_x_i8   = 0; // bytes
    size_t     cap_meta   = 0; // floats
    int        K          = 0;
    int        n_mt       = 0;
    int        nb_k       = 0;
    int        k_sub      = 32;
    ActKind    kind       = ACT_F16;

    bool ensure(int M, int K_in, int ks, AmxMode mode) {
        K     = K_in;
        k_sub = ks;
        kind  = act_kind_for_mode(mode);
        nb_k  = (kind == ACT_BF16) ? ((K_in + 3) / 4) : (K_in / ks);
        n_mt  = (kind == ACT_F32) ? ((M + 15) / 16) : ((M + 31) / 32);

        const size_t n_tiles = (size_t) n_mt * (size_t) nb_k;
        const size_t meta_n  = (kind == ACT_BF16) ? 0 : (n_tiles * (kind == ACT_F32 ? 16ULL : 32ULL));

        if (kind == ACT_F32) {
            const size_t need_bytes = n_tiles * (size_t) ks * 16ULL * sizeof(float);
            if (need_bytes > cap_x_f32 || !X_T_f32) {
                std::free(X_T_f32);
                X_T_f32 = (float *) aligned_alloc_zero(128, need_bytes);
                if (!X_T_f32) { cap_x_f32 = 0; return false; }
                cap_x_f32 = need_bytes;
            }
        } else if (kind == ACT_I8_Q4) {
            const size_t need_i8 = n_tiles * (size_t) ks * 32ULL;
            if (need_i8 > cap_x_i8 || !X_smmla_i8) {
                std::free(X_smmla_i8);
                X_smmla_i8 = (int8_t *) aligned_alloc_zero(128, need_i8);
                if (!X_smmla_i8) { cap_x_i8 = 0; return false; }
                cap_x_i8 = need_i8;
            }
        } else {
            const size_t need_bytes = n_tiles * (size_t) ks * 32ULL * sizeof(uint16_t);
            if (need_bytes > cap_x_f16 || !X_T_f16) {
                std::free(X_T_f16);
                X_T_f16 = (uint16_t *) aligned_alloc_zero(128, need_bytes);
                if (!X_T_f16) { cap_x_f16 = 0; return false; }
                cap_x_f16 = need_bytes;
            }
            if (kind == ACT_I16_Q8) {
                const size_t need_i8 = n_tiles * (size_t) ks * 32ULL;
                if (need_i8 > cap_x_i8 || !X_smmla_i8) {
                    std::free(X_smmla_i8);
                    X_smmla_i8 = (int8_t *) aligned_alloc_zero(128, need_i8);
                    if (!X_smmla_i8) { cap_x_i8 = 0; return false; }
                    cap_x_i8 = need_i8;
                }
            }
        }

        if (meta_n > 0 && (meta_n > cap_meta || !X_sc || !X_sum || !X_sc_i8)) {
            std::free(X_sc);    X_sc    = nullptr;
            std::free(X_sc_i8); X_sc_i8 = nullptr;
            std::free(X_sum);   X_sum   = nullptr;
            X_sc    = (float *) aligned_alloc_zero(128, meta_n * sizeof(float));
            X_sc_i8 = (float *) aligned_alloc_zero(128, meta_n * sizeof(float));
            X_sum   = (float *) aligned_alloc_zero(128, meta_n * sizeof(float));
            if (!X_sc || !X_sc_i8 || !X_sum) {
                std::free(X_sc);    X_sc    = nullptr;
                std::free(X_sc_i8); X_sc_i8 = nullptr;
                std::free(X_sum);   X_sum   = nullptr;
                cap_meta = 0;
                return false;
            }
            cap_meta = meta_n;
        }
        return true;
    }

    ~PackedAct() {
        std::free(X_T_f16);
        std::free(X_T_f32);
        std::free(X_smmla_i8);
        std::free(X_sc);
        std::free(X_sc_i8);
        std::free(X_sum);
    }
};

static bool pack_activations_range(
    const float * X, int64_t src1_stride, int M,
    PackedAct & act, size_t idx_start, size_t idx_end
) {
    const int nb_k = act.nb_k;
    const int ks   = act.k_sub;

    if (act.kind == ACT_BF16) {
        const int K = act.K;
        for (size_t idx = idx_start; idx < idx_end; idx++) {
            const int mt = (int) (idx / (size_t) nb_k);
            const int kb = (int) (idx % (size_t) nb_k);
            const int m0 = mt * 32;
            const int mc = (M - m0 > 32) ? 32 : (M - m0);
            const int k0 = kb * 4;
            const int kc = (K - k0 > 4) ? 4 : (K - k0);

            uint16_t * xt = act.X_T_f16 + idx * 128ULL; // 4 K-steps * 32 M
            if (mc < 32 || kc < 4) {
                std::memset(xt, 0, 128ULL * sizeof(uint16_t));
            }
            for (int m = 0; m < mc; m++) {
                const float * xr = X + (size_t) (m0 + m) * (size_t) src1_stride + (size_t) k0;
                if (kc == 4) {
                    uint32x4_t u = vld1q_u32((const uint32_t *) xr);
                    // Fast finite check: all 4 exponents < 0xFF (no NaN/Inf)
                    uint32x4_t exp_bits = vandq_u32(u, vdupq_n_u32(0x7F800000u));
                    if (vmaxvq_u32(exp_bits) == 0x7F800000u) return false;
                    uint32x4_t bias = vaddq_u32(vdupq_n_u32(0x00007FFFu), vandq_u32(vshrq_n_u32(u, 16), vdupq_n_u32(1u)));
                    uint16x4_t b4   = vmovn_u32(vshrq_n_u32(vaddq_u32(u, bias), 16));
                    xt[0 * 32 + m] = vget_lane_u16(b4, 0);
                    xt[1 * 32 + m] = vget_lane_u16(b4, 1);
                    xt[2 * 32 + m] = vget_lane_u16(b4, 2);
                    xt[3 * 32 + m] = vget_lane_u16(b4, 3);
                } else {
                    for (int s = 0; s < kc; s++) {
                        if (!std::isfinite(xr[s])) return false;
                        xt[(size_t) s * 32 + (size_t) m] = f32_to_bf16_rne(xr[s]);
                    }
                }
            }
        }
        return true;
    }

    if (act.kind == ACT_I8_Q4) {
        // Symmetric int8 [-127, +127] activation quant for AMX_MATINT s8xs8->s16 (K=32, max |sum|=32,512 <= 32,767)
        for (size_t idx = idx_start; idx < idx_end; idx++) {
            const int mt = (int) (idx / (size_t) nb_k);
            const int kb = (int) (idx % (size_t) nb_k);
            const int m0 = mt * 32;
            const int mc = (M - m0 > 32) ? 32 : (M - m0);

            int8_t * xt = act.X_smmla_i8 + idx * 32ULL * 32ULL;
            float  * sc = act.X_sc + idx * 32ULL;
            if (mc < 32) {
                std::memset(xt, 0, 32ULL * 32ULL);
            }
            for (int m = 0; m < mc; m++) {
                const float * xr = X + (size_t) (m0 + m) * (size_t) src1_stride + (size_t) kb * 32ULL;
                float32x4_t vmax = vdupq_n_f32(0.0f);
                for (int l = 0; l < 32; l += 4) {
                    vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(xr + l)));
                }
                const float amax = vmaxvq_f32(vmax);
                if (!std::isfinite(amax)) return false;
                if (amax == 0.0f) {
                    sc[m] = 0.0f;
                    for (int l = 0; l < 32; l++) xt[l * 32 + m] = 0;
                } else {
                    const float inv = 127.0f / amax;
                    sc[m] = amax / 127.0f;
                    const float32x4_t vinv = vdupq_n_f32(inv);
                    const int32x4_t   vlo  = vdupq_n_s32(-127);
                    const int32x4_t   vhi  = vdupq_n_s32( 127);
                    for (int l = 0; l < 32; l += 4) {
                        int32x4_t v8 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xr + l), vinv)), vlo), vhi);
                        xt[(l + 0) * 32 + m] = (int8_t) vgetq_lane_s32(v8, 0);
                        xt[(l + 1) * 32 + m] = (int8_t) vgetq_lane_s32(v8, 1);
                        xt[(l + 2) * 32 + m] = (int8_t) vgetq_lane_s32(v8, 2);
                        xt[(l + 3) * 32 + m] = (int8_t) vgetq_lane_s32(v8, 3);
                    }
                }
            }
        }
        return true;
    }

    if (act.kind == ACT_I16_Q8) {
        // Patch 0101 + Exp Patch B (M5): Symmetric 12-bit int16 activation quantization for AMX_MAC16
        // AND parallel 2x8 int8 packing for P-Everest NEON SMMLA shadow co-issue!
        const bool do_smmla = get_cfg().smmla_hybrid && (act.X_smmla_i8 != nullptr);
        for (size_t idx = idx_start; idx < idx_end; idx++) {
            const int mt = (int) (idx / (size_t) nb_k);
            const int kb = (int) (idx % (size_t) nb_k);
            const int m0 = mt * 32;
            const int mc = (M - m0 > 32) ? 32 : (M - m0);

            int16_t * xt   = (int16_t *) (act.X_T_f16 + idx * (size_t) ks * 32);
            int8_t  * xs   = do_smmla ? (act.X_smmla_i8 + idx * (size_t) ks * 32) : nullptr;
            float   * sc   = act.X_sc    + idx * 32;
            float   * sci8 = act.X_sc_i8 + idx * 32;
            if (mc < 32) {
                std::memset(xt, 0, (size_t) ks * 32 * sizeof(int16_t));
                if (xs) std::memset(xs, 0, (size_t) ks * 32);
            }
            for (int m = 0; m < mc; m++) {
                const float * xr = X + (size_t) (m0 + m) * (size_t) src1_stride + (size_t) kb * (size_t) ks;
                float32x4_t vmax = vdupq_n_f32(0.0f);
                for (int l = 0; l < ks; l += 4) {
                    vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(xr + l)));
                }
                const float amax = vmaxvq_f32(vmax);
                if (!std::isfinite(amax)) return false;
                if (amax == 0.0f) {
                    sc[m] = 0.0f;
                    sci8[m] = 0.0f;
                    for (int l = 0; l < ks; l++) xt[l * 32 + m] = 0;
                    if (xs) {
                        const int mp = m >> 1, mi = m & 1;
                        for (int k8 = 0; k8 < 4; ++k8) std::memset(xs + (mp * 4 + k8) * 16 + mi * 8, 0, 8);
                    }
                } else {
                    const float inv = 4095.0f / amax;
                    sc[m] = amax / 4095.0f;
                    const float inv8 = 127.0f / amax;
                    sci8[m] = amax / 127.0f;
                    const float32x4_t vinv  = vdupq_n_f32(inv);
                    const float32x4_t vinv8 = vdupq_n_f32(inv8);
                    const int32x4_t   vlo   = vdupq_n_s32(-4095);
                    const int32x4_t   vhi   = vdupq_n_s32( 4095);
                    const int32x4_t   vlo8  = vdupq_n_s32(-127);
                    const int32x4_t   vhi8  = vdupq_n_s32( 127);
                    const int mp = m >> 1, mi = m & 1;
                    for (int l = 0; l < ks; l += 4) {
                        float32x4_t xv = vld1q_f32(xr + l);
                        int32x4_t vi = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(xv, vinv)), vlo), vhi);
                        xt[(l + 0) * 32 + m] = (int16_t) vgetq_lane_s32(vi, 0);
                        xt[(l + 1) * 32 + m] = (int16_t) vgetq_lane_s32(vi, 1);
                        xt[(l + 2) * 32 + m] = (int16_t) vgetq_lane_s32(vi, 2);
                        xt[(l + 3) * 32 + m] = (int16_t) vgetq_lane_s32(vi, 3);
                        if (xs) {
                            int32x4_t v8 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(xv, vinv8)), vlo8), vhi8);
                            int8_t * dst8 = xs + (mp * 4 + (l >> 3)) * 16 + mi * 8 + (l & 7);
                            dst8[0] = (int8_t) vgetq_lane_s32(v8, 0);
                            dst8[1] = (int8_t) vgetq_lane_s32(v8, 1);
                            dst8[2] = (int8_t) vgetq_lane_s32(v8, 2);
                            dst8[3] = (int8_t) vgetq_lane_s32(v8, 3);
                        }
                    }
                }
            }
        }
        return true;
    }

    if (act.kind == ACT_F32) {
        for (size_t idx = idx_start; idx < idx_end; idx++) {
            const int mt = (int) (idx / (size_t) nb_k);
            const int kb = (int) (idx % (size_t) nb_k);
            const int m0 = mt * 16;
            const int mc = (M - m0 > 16) ? 16 : (M - m0);

            float * xt = act.X_T_f32 + idx * (size_t) ks * 16;
            float * sm = act.X_sum   + idx * 16;
            if (mc < 16) {
                std::memset(xt, 0, (size_t) ks * 16 * sizeof(float));
            }
            for (int m = 0; m < mc; m++) {
                const float * xr = X + (size_t) (m0 + m) * (size_t) src1_stride + (size_t) kb * (size_t) ks;
                float32x4_t vmax = vdupq_n_f32(0.0f);
                float32x4_t vsum = vdupq_n_f32(0.0f);
                for (int l = 0; l < ks; l += 4) {
                    float32x4_t v = vld1q_f32(xr + l);
                    vmax = vmaxq_f32(vmax, vabsq_f32(v));
                    vsum = vaddq_f32(vsum, v);
                    xt[(l + 0) * 16 + m] = xr[l + 0];
                    xt[(l + 1) * 16 + m] = xr[l + 1];
                    xt[(l + 2) * 16 + m] = xr[l + 2];
                    xt[(l + 3) * 16 + m] = xr[l + 3];
                }
                const float amax = vmaxvq_f32(vmax);
                const float rsum = vaddvq_f32(vsum);
                if (!std::isfinite(amax) || !std::isfinite(rsum)) return false;
                sm[m] = rsum;
            }
        }
        return true;
    }

    for (size_t idx = idx_start; idx < idx_end; idx++) {
        const int mt = (int) (idx / (size_t) nb_k);
        const int kb = (int) (idx % (size_t) nb_k);
        const int m0 = mt * 32;
        const int mc = (M - m0 > 32) ? 32 : (M - m0);

        uint16_t * xt = act.X_T_f16 + idx * (size_t) ks * 32;
        float    * sc = act.X_sc    + idx * 32;
        float    * sm = act.X_sum   + idx * 32;

        if (mc == 1) {
            const float * xr = X + (size_t) m0 * (size_t) src1_stride + (size_t) kb * (size_t) ks;
            float32x4_t vmax = vdupq_n_f32(0.0f);
            float32x4_t vsum = vdupq_n_f32(0.0f);
            for (int l = 0; l < ks; l += 4) {
                float32x4_t v = vld1q_f32(xr + l);
                vmax = vmaxq_f32(vmax, vabsq_f32(v));
                vsum = vaddq_f32(vsum, v);
            }
            const float amax = vmaxvq_f32(vmax);
            const float rsum = vaddvq_f32(vsum);
            if (!std::isfinite(amax) || !std::isfinite(rsum)) {
                return false;
            }
            sm[0] = rsum;
            float scale, inv;
            if (amax == 0.0f) {
                scale = 0.0f;
                inv   = 0.0f;
            } else if (amax >= 0.0625f && amax <= 8.0f) {
                scale = 1.0f;
                inv   = 1.0f;
            } else {
                scale = amax * 0.125f;
                inv   = 8.0f / amax;
            }
            sc[0] = scale;
            const float32x4_t vinv = vdupq_n_f32(inv);
            // Pre-splat all 32 lanes of each K-row ONCE so M=1 AMX_FMA16 Vector Mode
            // loads Y0..Y3 directly with zero per-tile stack broadcast / store-forward stalls.
            // Matrix Mode (mc==1) only reads lane 0 (Z[0..1]), so lanes 1..31 are harmless.
            for (int l = 0; l < ks; l += 4) {
                float32x4_t vx = vld1q_f32(xr + l);
                float16x4_t h4 = vcvt_f16_f32(scale == 1.0f ? vx : vmulq_f32(vx, vinv));
                uint16_t tmp[4];
                vst1_u16(tmp, vreinterpret_u16_f16(h4));
                for (int j = 0; j < 4; j++) {
                    uint16x8_t sv = vdupq_n_u16(tmp[j]);
                    uint16_t * dst = xt + (size_t) (l + j) * 32;
                    vst1q_u16(dst +  0, sv);
                    vst1q_u16(dst +  8, sv);
                    vst1q_u16(dst + 16, sv);
                    vst1q_u16(dst + 24, sv);
                }
            }
            continue;
        }
        if (mc < 32) {
            std::memset(xt, 0, (size_t) ks * 32 * sizeof(uint16_t));
        }
        for (int m = 0; m < mc; m++) {
            const float * xr = X + (size_t) (m0 + m) * (size_t) src1_stride + (size_t) kb * (size_t) ks;
            float32x4_t vmax = vdupq_n_f32(0.0f);
            float32x4_t vsum = vdupq_n_f32(0.0f);
            for (int l = 0; l < ks; l += 4) {
                float32x4_t v = vld1q_f32(xr + l);
                vmax = vmaxq_f32(vmax, vabsq_f32(v));
                vsum = vaddq_f32(vsum, v);
            }
            const float amax = vmaxvq_f32(vmax);
            const float rsum = vaddvq_f32(vsum);
            if (!std::isfinite(amax) || !std::isfinite(rsum)) {
                return false;
            }
            sm[m] = rsum;
            // Keep |x_norm| <= 8.0 so even Q5_K (32 * 8 * 31 = 7936) and TQ2_0 (256 * 8 * 1 = 2048) never overflow FP16!
            float scale, inv;
            if (amax == 0.0f) {
                scale = 0.0f;
                inv   = 0.0f;
            } else if (amax >= 0.0625f && amax <= 8.0f) {
                scale = 1.0f;
                inv   = 1.0f;
            } else {
                scale = amax * 0.125f;
                inv   = 8.0f / amax;
            }
            sc[m] = scale;
            const float32x4_t vinv = vdupq_n_f32(inv);
            for (int l = 0; l < ks; l += 4) {
                float32x4_t vx = vld1q_f32(xr + l);
                float16x4_t h4 = vcvt_f16_f32(scale == 1.0f ? vx : vmulq_f32(vx, vinv));
                uint16_t tmp[4];
                vst1_u16(tmp, vreinterpret_u16_f16(h4));
                xt[(l + 0) * 32 + m] = tmp[0];
                xt[(l + 1) * 32 + m] = tmp[1];
                xt[(l + 2) * 32 + m] = tmp[2];
                xt[(l + 3) * 32 + m] = tmp[3];
            }
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Worker A: Overlapped AMX GENLUT (Modes 8 / 12 / 14) + FMA16 || NEON FMLAL
// ---------------------------------------------------------------------------
static void amx_genlut_f16_worker(
    const RepackedSlab & W,
    const PackedAct    & act,
    int M, int nt_start, int nt_end,
    float * Y, int64_t ldY
) {
    alignas(128) uint16_t lut_buf[32];
    std::memset(lut_buf, 0, sizeof(lut_buf));
    switch (W.type) {
        case GGML_TYPE_Q4_0:
            for (int i = 0; i < 16; i++) { __fp16 h = (__fp16) (float) (i - 8);  std::memcpy(&lut_buf[i], &h, 2); }
            break;
        case GGML_TYPE_Q4_K:
            for (int i = 0; i < 16; i++) { __fp16 h = (__fp16) (float) i;        std::memcpy(&lut_buf[i], &h, 2); }
            break;
        case GGML_TYPE_Q5_0:
            for (int i = 0; i < 32; i++) { __fp16 h = (__fp16) (float) (i - 16); std::memcpy(&lut_buf[i], &h, 2); }
            break;
        case GGML_TYPE_Q5_K:
            for (int i = 0; i < 32; i++) { __fp16 h = (__fp16) (float) i;        std::memcpy(&lut_buf[i], &h, 2); }
            break;
        case GGML_TYPE_Q2_K:
            for (int i = 0; i < 4;  i++) { __fp16 h = (__fp16) (float) i;        std::memcpy(&lut_buf[i], &h, 2); }
            break;
        case GGML_TYPE_TQ2_0:
            for (int i = 0; i < 4;  i++) { __fp16 h = (__fp16) (float) (i - 1);  std::memcpy(&lut_buf[i], &h, 2); }
            break;
        default:
            return;
    }

    // Mode 12 (u4 -> f16) ops
    const uint64_t gl4_lo[4] = {
        op_genlut_x(12, 7, 0, 128 +  0), op_genlut_x(12, 7, 4, 128 + 32),
        op_genlut_x(12, 7, 0, 128 + 64), op_genlut_x(12, 7, 4, 128 + 96),
    };
    const uint64_t gl4_hi[4] = {
        op_genlut_x(12, 7, 1, 128 + 16), op_genlut_x(12, 7, 5, 128 + 48),
        op_genlut_x(12, 7, 1, 128 + 80), op_genlut_x(12, 7, 5, 128 + 112),
    };
    // Mode 14 (u5 -> f16) ops (320B = 8 K-steps across X2..X6, zero padding!)
    uint64_t gl5_lo[8], gl5_hi[8];
    // Mode 8 (u2 -> f16) ops (128B = 8 K-steps in X2:X3, 512 weights per load!)
    uint64_t gl2_lo[8], gl2_hi[8];
    for (int s = 0; s < 8; s++) {
        gl5_lo[s] = op_genlut_x(14, 7, 0, 128 + (uint64_t) s * 40 +  0);
        gl5_hi[s] = op_genlut_x(14, 7, 1, 128 + (uint64_t) s * 40 + 20);
        const uint64_t dlo = (s & 1) ? 4 : 0;
        const uint64_t dhi = (s & 1) ? 5 : 1;
        gl2_lo[s] = op_genlut_x(8,  7, dlo, 128 + (uint64_t) s * 16 + 0);
        gl2_hi[s] = op_genlut_x(8,  7, dhi, 128 + (uint64_t) s * 16 + 8);
    }

    const int    nb_k     = W.nb_k;
    const int    ks       = W.k_sub;
    const size_t sb_bytes = W.slab_bytes;
    const size_t w_off    = W.w_bytes;
    alignas(128) float  acc[32][64];
    alignas(128) __fp16 ztmp[2][32 * 64];

    amx_set();
    amx_ldy(op_ldst_xy(lut_buf, 7, 0));

    for (int nt = nt_start; nt < nt_end; nt++) {
        const uint8_t * w_nt  = W.data + (size_t) nt * (size_t) nb_k * sb_bytes;
        const int       col0  = nt * 64;
        const int       ncols = (col0 + 64 <= W.N) ? 64 : (W.N - col0);

        for (int mt = 0; mt < act.n_mt; mt++) {
            const int m0 = mt * 32;
            const int mc = (M - m0 > 32) ? 32 : (M - m0);
            std::memset(acc, 0, sizeof(float) * (size_t) mc * 64);

            auto drain_prev = [&](int kb_prev) {
                const uint8_t * slab_p = w_nt + (size_t) kb_prev * sb_bytes;
                const __fp16  * dh     = (const __fp16 *) (slab_p + w_off);
                const size_t    ab_p   = (size_t) mt * (size_t) nb_k + (size_t) kb_prev;
                const float   * xsc    = act.X_sc + ab_p * 32;
                const __fp16  * zp     = ztmp[kb_prev & 1];

                float16x8_t d_h[8];
                for (int i = 0; i < 8; i++) d_h[i] = vld1q_f16(dh + i * 8);

                if (W.has_min) {
                    const __fp16 * mh  = (const __fp16 *) (slab_p + w_off + 128);
                    const float  * xsm = act.X_sum + ab_p * 32;
                    float16x8_t m_h[8];
                    for (int i = 0; i < 8; i++) m_h[i] = vld1q_f16(mh + i * 8);
                    for (int m = 0; m < mc; m++) {
                        float * am = acc[m];
                        const __fp16 * zm = zp + (size_t) m * 64;
                        const float sc_m = xsc[m];
                        const float sm_m = xsm[m];
                        if (sc_m == 1.0f && std::fabs(sm_m) <= 512.0f) {
                            const float16x8_t vsmh = vdupq_n_f16((__fp16) sm_m);
                            for (int i = 0; i < 8; i++) {
                                float16x8_t zh = vld1q_f16(zm + i * 8);
                                float32x4_t a0 = vld1q_f32(am + i * 8);
                                float32x4_t a1 = vld1q_f32(am + i * 8 + 4);
                                a0 = vfmlalq_low_f16 (a0, zh,   d_h[i]);
                                a1 = vfmlalq_high_f16(a1, zh,   d_h[i]);
                                a0 = vfmlslq_low_f16 (a0, vsmh, m_h[i]);
                                a1 = vfmlslq_high_f16(a1, vsmh, m_h[i]);
                                vst1q_f32(am + i * 8,     a0);
                                vst1q_f32(am + i * 8 + 4, a1);
                            }
                        } else {
                            const float32x4_t vsc = vdupq_n_f32(sc_m);
                            const float32x4_t vsm = vdupq_n_f32(sm_m);
                            for (int i = 0; i < 8; i++) {
                                float16x8_t zh = vld1q_f16(zm + i * 8);
                                float32x4_t z0 = vmulq_f32(vcvt_f32_f16(vget_low_f16(zh)),  vsc);
                                float32x4_t z1 = vmulq_f32(vcvt_f32_f16(vget_high_f16(zh)), vsc);
                                float32x4_t a0 = vld1q_f32(am + i * 8);
                                float32x4_t a1 = vld1q_f32(am + i * 8 + 4);
                                a0 = vfmaq_f32(a0, z0,  vcvt_f32_f16(vget_low_f16(d_h[i])));
                                a1 = vfmaq_f32(a1, z1,  vcvt_f32_f16(vget_high_f16(d_h[i])));
                                a0 = vfmsq_f32(a0, vsm, vcvt_f32_f16(vget_low_f16(m_h[i])));
                                a1 = vfmsq_f32(a1, vsm, vcvt_f32_f16(vget_high_f16(m_h[i])));
                                vst1q_f32(am + i * 8,     a0);
                                vst1q_f32(am + i * 8 + 4, a1);
                            }
                        }
                    }
                } else {
                    for (int m = 0; m < mc; m++) {
                        float * am = acc[m];
                        const __fp16 * zm = zp + (size_t) m * 64;
                        const float sc_m = xsc[m];
                        if (sc_m == 1.0f) {
                            for (int i = 0; i < 8; i++) {
                                float16x8_t zh = vld1q_f16(zm + i * 8);
                                float32x4_t a0 = vld1q_f32(am + i * 8);
                                float32x4_t a1 = vld1q_f32(am + i * 8 + 4);
                                a0 = vfmlalq_low_f16 (a0, zh, d_h[i]);
                                a1 = vfmlalq_high_f16(a1, zh, d_h[i]);
                                vst1q_f32(am + i * 8,     a0);
                                vst1q_f32(am + i * 8 + 4, a1);
                            }
                        } else {
                            const float32x4_t vsc = vdupq_n_f32(sc_m);
                            for (int i = 0; i < 8; i++) {
                                float16x8_t zh = vld1q_f16(zm + i * 8);
                                float32x4_t z0 = vmulq_f32(vcvt_f32_f16(vget_low_f16(zh)),  vsc);
                                float32x4_t z1 = vmulq_f32(vcvt_f32_f16(vget_high_f16(zh)), vsc);
                                float32x4_t a0 = vld1q_f32(am + i * 8);
                                float32x4_t a1 = vld1q_f32(am + i * 8 + 4);
                                a0 = vfmaq_f32(a0, z0, vcvt_f32_f16(vget_low_f16(d_h[i])));
                                a1 = vfmaq_f32(a1, z1, vcvt_f32_f16(vget_high_f16(d_h[i])));
                                vst1q_f32(am + i * 8,     a0);
                                vst1q_f32(am + i * 8 + 4, a1);
                            }
                        }
                    }
                }
            };

            for (int kb = 0; kb < nb_k; kb++) {
                const uint8_t  * slab = w_nt + (size_t) kb * sb_bytes;
                const uint8_t  * wp   = slab;
                const size_t     ab   = (size_t) mt * (size_t) nb_k + (size_t) kb;
                const uint16_t * xp   = act.X_T_f16 + ab * (size_t) ks * 32;

                if (kb + 1 < nb_k) {
                    __builtin_prefetch(slab + sb_bytes, 0, 1);
                    if (sb_bytes >= 1024) __builtin_prefetch(slab + sb_bytes + 640, 0, 1);
                }

                if (W.mode == AMX_MODE_U4_F16) {
                    for (int kk = 0; kk < 32; kk += 4) {
                        const int first = (kk == 0);
                        amx_ldx(op_ldst_xy(wp, 2, 1)); wp += 128;
                        amx_ldy(op_ldst_xy(xp,      0, 1));
                        amx_ldy(op_ldst_xy(xp + 64, 2, 1));
                        xp += 128;
                        for (int s = 0; s < 4; s++) {
                            const uint64_t xlo = (s & 1) ? 4 * 64 : 0;
                            const uint64_t xhi = (s & 1) ? 5 * 64 : 64;
                            amx_genlut(gl4_lo[s]);
                            amx_genlut(gl4_hi[s]);
                            amx_fma16(op_fma16_mat((uint64_t) s * 64, xlo, 0, first && s == 0));
                            amx_fma16(op_fma16_mat((uint64_t) s * 64, xhi, 1, first && s == 0));
                        }
                    }
                } else if (W.mode == AMX_MODE_U5_F16) {
                    for (int kk = 0; kk < 32; kk += 8) {
                        const int first = (kk == 0);
                        amx_ldx(op_ldst_xy(wp,       2, 1));
                        amx_ldx(op_ldst_xy(wp + 128, 4, 1));
                        amx_ldx(op_ldst_xy(wp + 256, 6, 0));
                        wp += 320;
                        amx_ldy(op_ldst_xy(xp,      0, 1));
                        amx_ldy(op_ldst_xy(xp + 64, 2, 1));
                        xp += 128;
                        for (int s = 0; s < 4; s++) {
                            amx_genlut(gl5_lo[s]);
                            amx_genlut(gl5_hi[s]);
                            amx_fma16(op_fma16_mat((uint64_t) s * 64, 0,  0, first && s == 0));
                            amx_fma16(op_fma16_mat((uint64_t) s * 64, 64, 1, first && s == 0));
                        }
                        amx_ldy(op_ldst_xy(xp,      0, 1));
                        amx_ldy(op_ldst_xy(xp + 64, 2, 1));
                        xp += 128;
                        for (int s = 4; s < 8; s++) {
                            amx_genlut(gl5_lo[s]);
                            amx_genlut(gl5_hi[s]);
                            amx_fma16(op_fma16_mat((uint64_t) (s - 4) * 64, 0,  0, 0));
                            amx_fma16(op_fma16_mat((uint64_t) (s - 4) * 64, 64, 1, 0));
                        }
                    }
                } else { // AMX_MODE_U2_F16 (Q2_K k_sub=16, TQ2_0 k_sub=256)
                    for (int kk = 0; kk < ks; kk += 8) {
                        const int first = (kk == 0);
                        amx_ldx(op_ldst_xy(wp, 2, 1)); wp += 128;
                        amx_ldy(op_ldst_xy(xp,      0, 1));
                        amx_ldy(op_ldst_xy(xp + 64, 2, 1));
                        xp += 128;
                        for (int s = 0; s < 4; s++) {
                            const uint64_t xlo = (s & 1) ? 4 * 64 : 0;
                            const uint64_t xhi = (s & 1) ? 5 * 64 : 64;
                            amx_genlut(gl2_lo[s]);
                            amx_genlut(gl2_hi[s]);
                            amx_fma16(op_fma16_mat((uint64_t) s * 64, xlo, 0, first && s == 0));
                            amx_fma16(op_fma16_mat((uint64_t) s * 64, xhi, 1, first && s == 0));
                        }
                        amx_ldy(op_ldst_xy(xp,      0, 1));
                        amx_ldy(op_ldst_xy(xp + 64, 2, 1));
                        xp += 128;
                        for (int s = 4; s < 8; s++) {
                            const uint64_t xlo = (s & 1) ? 4 * 64 : 0;
                            const uint64_t xhi = (s & 1) ? 5 * 64 : 64;
                            amx_genlut(gl2_lo[s]);
                            amx_genlut(gl2_hi[s]);
                            amx_fma16(op_fma16_mat((uint64_t) (s - 4) * 64, xlo, 0, 0));
                            amx_fma16(op_fma16_mat((uint64_t) (s - 4) * 64, xhi, 1, 0));
                        }
                    }
                }

                if (kb > 0) drain_prev(kb - 1);

                __fp16 * dst_z = ztmp[kb & 1];
                for (int m = 0; m < mc; m++) {
                    amx_stz(op_ldst_z(dst_z + (size_t) m * 64,      (uint64_t) (2 * m)));
                    amx_stz(op_ldst_z(dst_z + (size_t) m * 64 + 32, (uint64_t) (2 * m + 1)));
                }
            }

            if (nb_k > 0) drain_prev(nb_k - 1);

            for (int m = 0; m < mc; m++) {
                std::memcpy(Y + (size_t) (m0 + m) * (size_t) ldY + (size_t) col0,
                            acc[m], (size_t) ncols * sizeof(float));
            }
        }
    }
    amx_clr();
}

// ---------------------------------------------------------------------------
// Worker B: Mode 11 (u4 -> f32) + AMX_FMA32 Exact FP32 Worker (0 FP16 drift!)
// ---------------------------------------------------------------------------
static void amx_genlut_f32_worker(
    const RepackedSlab & W,
    const PackedAct    & act,
    int M, int nt_start, int nt_end,
    float * Y, int64_t ldY
) {
    alignas(128) float lut_f32[16];
    for (int i = 0; i < 16; i++) {
        lut_f32[i] = W.has_min ? (float) i : (float) (i - 8);
    }

    uint64_t gl[4][4];
    for (int s = 0; s < 4; s++) {
        gl[s][0] = op_genlut_x(11, 7, 0, 128 + (uint64_t) s * 32 +  0);
        gl[s][1] = op_genlut_x(11, 7, 1, 128 + (uint64_t) s * 32 +  8);
        gl[s][2] = op_genlut_x(11, 7, 4, 128 + (uint64_t) s * 32 + 16);
        gl[s][3] = op_genlut_x(11, 7, 5, 128 + (uint64_t) s * 32 + 24);
    }

    const int    nb_k     = W.nb_k;
    const size_t sb_bytes = W.slab_bytes;
    alignas(128) float acc[16][64];
    alignas(128) float ztmp[2][16 * 64];

    amx_set();
    amx_ldy(op_ldst_xy(lut_f32, 7, 0));

    for (int nt = nt_start; nt < nt_end; nt++) {
        const uint8_t * w_nt  = W.data + (size_t) nt * (size_t) nb_k * sb_bytes;
        const int       col0  = nt * 64;
        const int       ncols = (col0 + 64 <= W.N) ? 64 : (W.N - col0);

        for (int mt = 0; mt < act.n_mt; mt++) {
            const int m0 = mt * 16;
            const int mc = (M - m0 > 16) ? 16 : (M - m0);
            std::memset(acc, 0, sizeof(float) * (size_t) mc * 64);

            auto drain_prev = [&](int kb_prev) {
                const uint8_t * slab_p = w_nt + (size_t) kb_prev * sb_bytes;
                const float   * dp     = (const float *) (slab_p + 1024);
                const float   * zp     = ztmp[kb_prev & 1];
                if (W.has_min) {
                    const float * mp  = (const float *) (slab_p + 1280);
                    const float * xsm = act.X_sum + ((size_t) mt * (size_t) nb_k + (size_t) kb_prev) * 16;
                    for (int m = 0; m < mc; m++) {
                        float * am = acc[m];
                        const float * zm = zp + (size_t) m * 64;
                        const float32x4_t vsm = vdupq_n_f32(xsm[m]);
                        for (int c = 0; c < 64; c += 4) {
                            float32x4_t a = vld1q_f32(am + c);
                            a = vfmaq_f32(a, vld1q_f32(zm + c), vld1q_f32(dp + c));
                            a = vfmsq_f32(a, vsm, vld1q_f32(mp + c));
                            vst1q_f32(am + c, a);
                        }
                    }
                } else {
                    for (int m = 0; m < mc; m++) {
                        float * am = acc[m];
                        const float * zm = zp + (size_t) m * 64;
                        for (int c = 0; c < 64; c += 4) {
                            float32x4_t a = vld1q_f32(am + c);
                            a = vfmaq_f32(a, vld1q_f32(zm + c), vld1q_f32(dp + c));
                            vst1q_f32(am + c, a);
                        }
                    }
                }
            };

            for (int kb = 0; kb < nb_k; kb++) {
                const uint8_t * wp = w_nt + (size_t) kb * sb_bytes;
                const float   * xp = act.X_T_f32 + ((size_t) mt * (size_t) nb_k + (size_t) kb) * 32 * 16;

                for (int kk = 0; kk < 32; kk += 4) {
                    const int first = (kk == 0);
                    amx_ldx(op_ldst_xy(wp, 2, 1)); wp += 128;
                    amx_ldy(op_ldst_xy(xp,      0, 1));
                    amx_ldy(op_ldst_xy(xp + 32, 2, 1));
                    xp += 64;
                    for (int s = 0; s < 4; s++) {
                        const int sk = (first && s == 0);
                        amx_genlut(gl[s][0]); amx_genlut(gl[s][1]);
                        amx_genlut(gl[s][2]); amx_genlut(gl[s][3]);
                        amx_fma32(op_fma32_mat((uint64_t) s * 64, 0 * 64, 0, sk));
                        amx_fma32(op_fma32_mat((uint64_t) s * 64, 1 * 64, 1, sk));
                        amx_fma32(op_fma32_mat((uint64_t) s * 64, 4 * 64, 2, sk));
                        amx_fma32(op_fma32_mat((uint64_t) s * 64, 5 * 64, 3, sk));
                    }
                }

                if (kb > 0) drain_prev(kb - 1);

                float * dst_z = ztmp[kb & 1];
                for (int m = 0; m < mc; m++) {
                    amx_stz(op_ldst_z(dst_z + (size_t) m * 64 +  0, (uint64_t) (4 * m + 0)));
                    amx_stz(op_ldst_z(dst_z + (size_t) m * 64 + 16, (uint64_t) (4 * m + 1)));
                    amx_stz(op_ldst_z(dst_z + (size_t) m * 64 + 32, (uint64_t) (4 * m + 2)));
                    amx_stz(op_ldst_z(dst_z + (size_t) m * 64 + 48, (uint64_t) (4 * m + 3)));
                }
            }

            if (nb_k > 0) drain_prev(nb_k - 1);

            for (int m = 0; m < mc; m++) {
                std::memcpy(Y + (size_t) (m0 + m) * (size_t) ldY + (size_t) col0,
                            acc[m], (size_t) ncols * sizeof(float));
            }
        }
    }
    amx_clr();
}

// ---------------------------------------------------------------------------
// Worker A-M1: 4-Tile (256-Col) Batched AMX_FMA16 Vector Mode (bit 63 = 1) for M == 1
// Shares Y0..Y3 loads across 4 independent 64-col tiles (4x fewer amx_ldy,
// 8 independent Z-rows Z[0..7], zero stack broadcast stalls, exact same
// RepackedSlab across all 6 quants with 0 extra weight RAM!).
// ---------------------------------------------------------------------------
static void amx_genlut_f16_m1_vec_worker(
    const RepackedSlab & W,
    const PackedAct    & act,
    int nt_start, int nt_end,
    float * Y
) {
    alignas(128) uint16_t lut_buf[32];
    std::memset(lut_buf, 0, sizeof(lut_buf));
    switch (W.type) {
        case GGML_TYPE_Q4_0:
            for (int i = 0; i < 16; i++) { __fp16 h = (__fp16) (float) (i - 8);  std::memcpy(&lut_buf[i], &h, 2); }
            break;
        case GGML_TYPE_Q4_K:
            for (int i = 0; i < 16; i++) { __fp16 h = (__fp16) (float) i;        std::memcpy(&lut_buf[i], &h, 2); }
            break;
        case GGML_TYPE_Q5_0:
            for (int i = 0; i < 32; i++) { __fp16 h = (__fp16) (float) (i - 16); std::memcpy(&lut_buf[i], &h, 2); }
            break;
        case GGML_TYPE_Q5_K:
            for (int i = 0; i < 32; i++) { __fp16 h = (__fp16) (float) i;        std::memcpy(&lut_buf[i], &h, 2); }
            break;
        case GGML_TYPE_Q2_K:
            for (int i = 0; i < 4;  i++) { __fp16 h = (__fp16) (float) i;        std::memcpy(&lut_buf[i], &h, 2); }
            break;
        case GGML_TYPE_TQ2_0:
            for (int i = 0; i < 4;  i++) { __fp16 h = (__fp16) (float) (i - 1);  std::memcpy(&lut_buf[i], &h, 2); }
            break;
        default:
            return;
    }

    const uint64_t gl4_lo[4] = {
        op_genlut_x(12, 7, 0, 128 +  0), op_genlut_x(12, 7, 4, 128 + 32),
        op_genlut_x(12, 7, 0, 128 + 64), op_genlut_x(12, 7, 4, 128 + 96),
    };
    const uint64_t gl4_hi[4] = {
        op_genlut_x(12, 7, 1, 128 + 16), op_genlut_x(12, 7, 5, 128 + 48),
        op_genlut_x(12, 7, 1, 128 + 80), op_genlut_x(12, 7, 5, 128 + 112),
    };
    uint64_t gl5_lo[8], gl5_hi[8], gl2_lo[8], gl2_hi[8];
    for (int s = 0; s < 8; s++) {
        gl5_lo[s] = op_genlut_x(14, 7, 0, 128 + (uint64_t) s * 40 +  0);
        gl5_hi[s] = op_genlut_x(14, 7, 1, 128 + (uint64_t) s * 40 + 20);
        const uint64_t dlo = (s & 1) ? 4 : 0;
        const uint64_t dhi = (s & 1) ? 5 : 1;
        gl2_lo[s] = op_genlut_x(8,  7, dlo, 128 + (uint64_t) s * 16 + 0);
        gl2_hi[s] = op_genlut_x(8,  7, dhi, 128 + (uint64_t) s * 16 + 8);
    }

    const int    nb_k     = W.nb_k;
    const int    ks       = W.k_sub;
    const size_t sb_bytes = W.slab_bytes;
    const size_t w_off    = W.w_bytes;
    const size_t nt_bytes = (size_t) nb_k * sb_bytes;

    alignas(128) float  acc[4][64];
    alignas(128) __fp16 ztmp[2][4][64];

    amx_set();
    amx_ldy(op_ldst_xy(lut_buf, 7, 0));

    for (int nt0 = nt_start; nt0 < nt_end; nt0 += 4) {
        const int ng = (nt0 + 4 <= nt_end) ? 4 : (nt_end - nt0);
        const uint8_t * w_base[4];
        for (int t = 0; t < ng; t++) {
            w_base[t] = W.data + (size_t) (nt0 + t) * nt_bytes;
            std::memset(acc[t], 0, sizeof(acc[t]));
        }

        auto drain_prev = [&](int kb_prev) {
            const float sc0 = act.X_sc[(size_t) kb_prev * 32];
            const float sm0 = act.X_sum[(size_t) kb_prev * 32];
            for (int t = 0; t < ng; t++) {
                const uint8_t * slab_p = w_base[t] + (size_t) kb_prev * sb_bytes;
                const __fp16  * dh     = (const __fp16 *) (slab_p + w_off);
                const __fp16  * zp     = ztmp[kb_prev & 1][t];
                float         * at     = acc[t];
                if (W.has_min) {
                    const __fp16 * mh = (const __fp16 *) (slab_p + w_off + 128);
                    if (sc0 == 1.0f && std::fabs(sm0) <= 512.0f) {
                        const float16x8_t vsmh = vdupq_n_f16((__fp16) sm0);
                        for (int i = 0; i < 8; i++) {
                            float16x8_t zh = vld1q_f16(zp + i * 8);
                            float16x8_t dv = vld1q_f16(dh + i * 8);
                            float16x8_t mv = vld1q_f16(mh + i * 8);
                            float32x4_t a0 = vld1q_f32(at + i * 8);
                            float32x4_t a1 = vld1q_f32(at + i * 8 + 4);
                            a0 = vfmlalq_low_f16 (a0, zh,   dv);
                            a1 = vfmlalq_high_f16(a1, zh,   dv);
                            a0 = vfmlslq_low_f16 (a0, vsmh, mv);
                            a1 = vfmlslq_high_f16(a1, vsmh, mv);
                            vst1q_f32(at + i * 8,     a0);
                            vst1q_f32(at + i * 8 + 4, a1);
                        }
                    } else {
                        const float32x4_t vsc = vdupq_n_f32(sc0);
                        const float32x4_t vsm = vdupq_n_f32(sm0);
                        for (int i = 0; i < 8; i++) {
                            float16x8_t zh = vld1q_f16(zp + i * 8);
                            float16x8_t dv = vld1q_f16(dh + i * 8);
                            float16x8_t mv = vld1q_f16(mh + i * 8);
                            float32x4_t z0 = vmulq_f32(vcvt_f32_f16(vget_low_f16(zh)),  vsc);
                            float32x4_t z1 = vmulq_f32(vcvt_f32_f16(vget_high_f16(zh)), vsc);
                            float32x4_t a0 = vld1q_f32(at + i * 8);
                            float32x4_t a1 = vld1q_f32(at + i * 8 + 4);
                            a0 = vfmaq_f32(a0, z0,  vcvt_f32_f16(vget_low_f16(dv)));
                            a1 = vfmaq_f32(a1, z1,  vcvt_f32_f16(vget_high_f16(dv)));
                            a0 = vfmsq_f32(a0, vsm, vcvt_f32_f16(vget_low_f16(mv)));
                            a1 = vfmsq_f32(a1, vsm, vcvt_f32_f16(vget_high_f16(mv)));
                            vst1q_f32(at + i * 8,     a0);
                            vst1q_f32(at + i * 8 + 4, a1);
                        }
                    }
                } else {
                    if (sc0 == 1.0f) {
                        for (int i = 0; i < 8; i++) {
                            float16x8_t zh = vld1q_f16(zp + i * 8);
                            float16x8_t dv = vld1q_f16(dh + i * 8);
                            float32x4_t a0 = vld1q_f32(at + i * 8);
                            float32x4_t a1 = vld1q_f32(at + i * 8 + 4);
                            a0 = vfmlalq_low_f16 (a0, zh, dv);
                            a1 = vfmlalq_high_f16(a1, zh, dv);
                            vst1q_f32(at + i * 8,     a0);
                            vst1q_f32(at + i * 8 + 4, a1);
                        }
                    } else {
                        const float32x4_t vsc = vdupq_n_f32(sc0);
                        for (int i = 0; i < 8; i++) {
                            float16x8_t zh = vld1q_f16(zp + i * 8);
                            float16x8_t dv = vld1q_f16(dh + i * 8);
                            float32x4_t z0 = vmulq_f32(vcvt_f32_f16(vget_low_f16(zh)),  vsc);
                            float32x4_t z1 = vmulq_f32(vcvt_f32_f16(vget_high_f16(zh)), vsc);
                            float32x4_t a0 = vld1q_f32(at + i * 8);
                            float32x4_t a1 = vld1q_f32(at + i * 8 + 4);
                            a0 = vfmaq_f32(a0, z0, vcvt_f32_f16(vget_low_f16(dv)));
                            a1 = vfmaq_f32(a1, z1, vcvt_f32_f16(vget_high_f16(dv)));
                            vst1q_f32(at + i * 8,     a0);
                            vst1q_f32(at + i * 8 + 4, a1);
                        }
                    }
                }
            }
        };

        for (int kb = 0; kb < nb_k; kb++) {
            const uint8_t  * wp[4];
            for (int t = 0; t < ng; t++) {
                wp[t] = w_base[t] + (size_t) kb * sb_bytes;
                if (kb + 1 < nb_k) {
                    __builtin_prefetch(wp[t] + sb_bytes, 0, 1);
                }
            }
            const uint16_t * xp = act.X_T_f16 + (size_t) kb * (size_t) ks * 32;

            if (W.mode == AMX_MODE_U4_F16) {
                for (int kk = 0; kk < 32; kk += 4) {
                    const int first = (kk == 0);
                    amx_ldy(op_ldst_xy(xp,      0, 1));
                    amx_ldy(op_ldst_xy(xp + 64, 2, 1));
                    xp += 128;
                    for (int t = 0; t < ng; t++) {
                        amx_ldx(op_ldst_xy(wp[t], 2, 1)); wp[t] += 128;
                        const uint64_t z0 = (uint64_t) (2 * t + 0);
                        const uint64_t z1 = (uint64_t) (2 * t + 1);
                        for (int s = 0; s < 4; s++) {
                            const uint64_t xlo = (s & 1) ? 4 * 64 : 0;
                            const uint64_t xhi = (s & 1) ? 5 * 64 : 64;
                            amx_genlut(gl4_lo[s]);
                            amx_genlut(gl4_hi[s]);
                            amx_fma16(op_fma16_vec((uint64_t) s * 64, xlo, z0, first && s == 0));
                            amx_fma16(op_fma16_vec((uint64_t) s * 64, xhi, z1, first && s == 0));
                        }
                    }
                }
            } else if (W.mode == AMX_MODE_U5_F16) {
                for (int kk = 0; kk < 32; kk += 8) {
                    const int first = (kk == 0);
                    amx_ldy(op_ldst_xy(xp,      0, 1));
                    amx_ldy(op_ldst_xy(xp + 64, 2, 1));
                    xp += 128;
                    for (int t = 0; t < ng; t++) {
                        amx_ldx(op_ldst_xy(wp[t],       2, 1));
                        amx_ldx(op_ldst_xy(wp[t] + 128, 4, 1));
                        const uint64_t z0 = (uint64_t) (2 * t + 0);
                        const uint64_t z1 = (uint64_t) (2 * t + 1);
                        for (int s = 0; s < 4; s++) {
                            amx_genlut(gl5_lo[s]);
                            amx_genlut(gl5_hi[s]);
                            amx_fma16(op_fma16_vec((uint64_t) s * 64, 0,  z0, first && s == 0));
                            amx_fma16(op_fma16_vec((uint64_t) s * 64, 64, z1, first && s == 0));
                        }
                    }
                    amx_ldy(op_ldst_xy(xp,      0, 1));
                    amx_ldy(op_ldst_xy(xp + 64, 2, 1));
                    xp += 128;
                    for (int t = 0; t < ng; t++) {
                        amx_ldx(op_ldst_xy(wp[t] + 128, 4, 1));
                        amx_ldx(op_ldst_xy(wp[t] + 256, 6, 0));
                        wp[t] += 320;
                        const uint64_t z0 = (uint64_t) (2 * t + 0);
                        const uint64_t z1 = (uint64_t) (2 * t + 1);
                        for (int s = 4; s < 8; s++) {
                            amx_genlut(gl5_lo[s]);
                            amx_genlut(gl5_hi[s]);
                            amx_fma16(op_fma16_vec((uint64_t) (s - 4) * 64, 0,  z0, 0));
                            amx_fma16(op_fma16_vec((uint64_t) (s - 4) * 64, 64, z1, 0));
                        }
                    }
                }
            } else { // AMX_MODE_U2_F16
                for (int kk = 0; kk < ks; kk += 8) {
                    const int first = (kk == 0);
                    amx_ldy(op_ldst_xy(xp,      0, 1));
                    amx_ldy(op_ldst_xy(xp + 64, 2, 1));
                    xp += 128;
                    for (int t = 0; t < ng; t++) {
                        amx_ldx(op_ldst_xy(wp[t], 2, 1));
                        const uint64_t z0 = (uint64_t) (2 * t + 0);
                        const uint64_t z1 = (uint64_t) (2 * t + 1);
                        for (int s = 0; s < 4; s++) {
                            const uint64_t xlo = (s & 1) ? 4 * 64 : 0;
                            const uint64_t xhi = (s & 1) ? 5 * 64 : 64;
                            amx_genlut(gl2_lo[s]);
                            amx_genlut(gl2_hi[s]);
                            amx_fma16(op_fma16_vec((uint64_t) s * 64, xlo, z0, first && s == 0));
                            amx_fma16(op_fma16_vec((uint64_t) s * 64, xhi, z1, first && s == 0));
                        }
                    }
                    amx_ldy(op_ldst_xy(xp,      0, 1));
                    amx_ldy(op_ldst_xy(xp + 64, 2, 1));
                    xp += 128;
                    for (int t = 0; t < ng; t++) {
                        amx_ldx(op_ldst_xy(wp[t], 2, 1)); wp[t] += 128;
                        const uint64_t z0 = (uint64_t) (2 * t + 0);
                        const uint64_t z1 = (uint64_t) (2 * t + 1);
                        for (int s = 4; s < 8; s++) {
                            const uint64_t xlo = (s & 1) ? 4 * 64 : 0;
                            const uint64_t xhi = (s & 1) ? 5 * 64 : 64;
                            amx_genlut(gl2_lo[s]);
                            amx_genlut(gl2_hi[s]);
                            amx_fma16(op_fma16_vec((uint64_t) (s - 4) * 64, xlo, z0, 0));
                            amx_fma16(op_fma16_vec((uint64_t) (s - 4) * 64, xhi, z1, 0));
                        }
                    }
                }
            }

            if (kb > 0) drain_prev(kb - 1);

            for (int t = 0; t < ng; t++) {
                amx_stz(op_ldst_z(ztmp[kb & 1][t] +  0, (uint64_t) (2 * t + 0)));
                amx_stz(op_ldst_z(ztmp[kb & 1][t] + 32, (uint64_t) (2 * t + 1)));
            }
        }

        if (nb_k > 0) drain_prev(nb_k - 1);
        for (int t = 0; t < ng; t++) {
            const int col0  = (nt0 + t) * 64;
            const int ncols = (col0 + 64 <= W.N) ? 64 : (W.N - col0);
            std::memcpy(Y + (size_t) col0, acc[t], (size_t) ncols * sizeof(float));
        }
    }
    amx_clr();
}

// ---------------------------------------------------------------------------
// Worker C (Patch 0101 + Exp Patch B M5): AMX_MAC16 (INT16xINT16->INT32)
// + Same-Core P-Everest NEON SMMLA (vmmlaq_s32) Shadow Co-Issue (4 AMX : 1 SMMLA!)
// ---------------------------------------------------------------------------
__attribute__((noinline, target("i8mm")))
static void amx_mac16_i8_shadow_5tiles(
    const RepackedSlab & W,
    const PackedAct    & act,
    int M, int nt,
    float * Y, int64_t ldY,
    float   (&acc)[32][32],
    int32_t (&ztmp)[2][64][16]
) {
    const int    nb_k     = W.nb_k;
    const size_t sb_bytes = W.slab_bytes;
    const int nt_s    = nt + 4;
    const int col0_s  = nt_s * 32;
    const int ncols_s = (col0_s + 32 <= W.N) ? 32 : (W.N - col0_s);
    const uint8_t * w_s_base = W.data + (size_t) nt_s * (size_t) nb_k * sb_bytes;
    alignas(128) float acc_s[32][32];

    for (int mt = 0; mt < act.n_mt; mt++) {
        const int m0 = mt * 32;
        const int mc = (M - m0 > 32) ? 32 : (M - m0);
        const int n_mp = (mc + 1) / 2;
        std::memset(acc_s, 0, sizeof(float) * (size_t) mc * 32);

        for (int gi = 0; gi < 4; gi++) {
            const int nt_a    = nt + gi;
            const uint8_t * w_nt = W.data + (size_t) nt_a * (size_t) nb_k * sb_bytes;
            const int col0_a  = nt_a * 32;
            const int ncols_a = (col0_a + 32 <= W.N) ? 32 : (W.N - col0_a);
            std::memset(acc, 0, sizeof(float) * (size_t) mc * 32);

            // SMMLA computes 4 col-pairs (8 cols) of nt_s in the shadow of AMX tile nt_a!
            const int np0 = gi * 4;
            const int np1 = np0 + 4;

            auto drain_prev = [&](int kb_prev) {
                const uint8_t * slab_p = w_nt + (size_t) kb_prev * sb_bytes;
                const float   * df     = (const float *) (slab_p + 2048);
                const size_t    ab_p   = (size_t) mt * (size_t) nb_k + (size_t) kb_prev;
                const float   * xsc    = act.X_sc + ab_p * 32;

                float32x4_t d_v[8];
                for (int i = 0; i < 8; i++) d_v[i] = vld1q_f32(df + i * 4);
                for (int m = 0; m < mc; m++) {
                    const float sc_m = xsc[m];
                    if (sc_m == 0.0f) continue;
                    const float32x4_t vsc = vdupq_n_f32(sc_m);
                    const int32_t * ze = ztmp[kb_prev & 1][2 * m + 0];
                    const int32_t * zo = ztmp[kb_prev & 1][2 * m + 1];
                    float * am = acc[m];
                    for (int g = 0; g < 4; g++) {
                        int32x4_t ev = vld1q_s32(ze + g * 4);
                        int32x4_t od = vld1q_s32(zo + g * 4);
                        int32x4_t c0 = vzip1q_s32(ev, od);
                        int32x4_t c1 = vzip2q_s32(ev, od);
                        float32x4_t f0 = vmulq_f32(vcvtq_f32_s32(c0), vsc);
                        float32x4_t f1 = vmulq_f32(vcvtq_f32_s32(c1), vsc);
                        vst1q_f32(am + g * 8 + 0, vfmaq_f32(vld1q_f32(am + g * 8 + 0), f0, d_v[g * 2 + 0]));
                        vst1q_f32(am + g * 8 + 4, vfmaq_f32(vld1q_f32(am + g * 8 + 4), f1, d_v[g * 2 + 1]));
                    }
                }
            };

            for (int kb = 0; kb < nb_k; kb++) {
                const uint8_t * slab   = w_nt     + (size_t) kb * sb_bytes;
                const uint8_t * slab_s = w_s_base + (size_t) kb * sb_bytes;
                const uint8_t * wp     = slab;
                const int8_t  * ws     = (const int8_t *) (slab_s + 2176);
                const float   * dfs    = (const float *)  (slab_s + 2048);
                const size_t    ab     = (size_t) mt * (size_t) nb_k + (size_t) kb;
                const uint16_t * xp    = act.X_T_f16    + ab * 32ULL * 32ULL;
                const int8_t   * xs    = act.X_smmla_i8 + ab * 32ULL * 32ULL;
                const float    * xsci8 = act.X_sc_i8    + ab * 32ULL;

                if (kb + 1 < nb_k) {
                    __builtin_prefetch(slab + sb_bytes, 0, 1);
                    __builtin_prefetch(slab_s + sb_bytes + 2176, 0, 1);
                }

                // Interleave AMX_MAC16 (8 groups of 4 K-steps) with NEON SMMLA (2 row-pairs per group!)
                for (int grp = 0; grp < 8; grp++) {
                    const int first = (grp == 0);
                    amx_ldx(op_ldst_xy(wp,       0, 1));
                    amx_ldx(op_ldst_xy(wp + 128, 2, 1));
                    wp += 256;
                    amx_ldy(op_ldst_xy(xp,       0, 1));
                    amx_ldy(op_ldst_xy(xp + 64,  2, 1));
                    xp += 128;

                    const int mp_base = grp * 2;
                    amx_mac16(op_mac16_i32(0 * 64, 0 * 64, first));
                    amx_mac16(op_mac16_i32(1 * 64, 1 * 64, 0));
                    if (mp_base < n_mp) {
                        const int8_t * xmp = xs + mp_base * 64;
                        int8x16_t xa0 = vld1q_s8(xmp +  0);
                        int8x16_t xa1 = vld1q_s8(xmp + 16);
                        int8x16_t xa2 = vld1q_s8(xmp + 32);
                        int8x16_t xa3 = vld1q_s8(xmp + 48);
                        const float sc0 = xsci8[mp_base * 2 + 0];
                        const float sc1 = (mp_base * 2 + 1 < mc) ? xsci8[mp_base * 2 + 1] : 0.0f;
                        for (int np = np0; np < np1; np++) {
                            const int8_t * wnp = ws + np * 64;
                            int32x4_t c = vdupq_n_s32(0);
                            c = vmmlaq_s32(c, xa0, vld1q_s8(wnp +  0));
                            c = vmmlaq_s32(c, xa1, vld1q_s8(wnp + 16));
                            c = vmmlaq_s32(c, xa2, vld1q_s8(wnp + 32));
                            c = vmmlaq_s32(c, xa3, vld1q_s8(wnp + 48));
                            acc_s[mp_base * 2 + 0][np * 2 + 0] += (float) vgetq_lane_s32(c, 0) * sc0 * dfs[np * 2 + 0];
                            acc_s[mp_base * 2 + 0][np * 2 + 1] += (float) vgetq_lane_s32(c, 1) * sc0 * dfs[np * 2 + 1];
                            if (mp_base * 2 + 1 < mc) {
                                acc_s[mp_base * 2 + 1][np * 2 + 0] += (float) vgetq_lane_s32(c, 2) * sc1 * dfs[np * 2 + 0];
                                acc_s[mp_base * 2 + 1][np * 2 + 1] += (float) vgetq_lane_s32(c, 3) * sc1 * dfs[np * 2 + 1];
                            }
                        }
                    }
                    amx_mac16(op_mac16_i32(2 * 64, 2 * 64, 0));
                    amx_mac16(op_mac16_i32(3 * 64, 3 * 64, 0));
                    if (mp_base + 1 < n_mp) {
                        const int mp2 = mp_base + 1;
                        const int8_t * xmp = xs + mp2 * 64;
                        int8x16_t xa0 = vld1q_s8(xmp +  0);
                        int8x16_t xa1 = vld1q_s8(xmp + 16);
                        int8x16_t xa2 = vld1q_s8(xmp + 32);
                        int8x16_t xa3 = vld1q_s8(xmp + 48);
                        const float sc0 = xsci8[mp2 * 2 + 0];
                        const float sc1 = (mp2 * 2 + 1 < mc) ? xsci8[mp2 * 2 + 1] : 0.0f;
                        for (int np = np0; np < np1; np++) {
                            const int8_t * wnp = ws + np * 64;
                            int32x4_t c = vdupq_n_s32(0);
                            c = vmmlaq_s32(c, xa0, vld1q_s8(wnp +  0));
                            c = vmmlaq_s32(c, xa1, vld1q_s8(wnp + 16));
                            c = vmmlaq_s32(c, xa2, vld1q_s8(wnp + 32));
                            c = vmmlaq_s32(c, xa3, vld1q_s8(wnp + 48));
                            acc_s[mp2 * 2 + 0][np * 2 + 0] += (float) vgetq_lane_s32(c, 0) * sc0 * dfs[np * 2 + 0];
                            acc_s[mp2 * 2 + 0][np * 2 + 1] += (float) vgetq_lane_s32(c, 1) * sc0 * dfs[np * 2 + 1];
                            if (mp2 * 2 + 1 < mc) {
                                acc_s[mp2 * 2 + 1][np * 2 + 0] += (float) vgetq_lane_s32(c, 2) * sc1 * dfs[np * 2 + 0];
                                acc_s[mp2 * 2 + 1][np * 2 + 1] += (float) vgetq_lane_s32(c, 3) * sc1 * dfs[np * 2 + 1];
                            }
                        }
                    }
                }

                if (kb > 0) drain_prev(kb - 1);

                for (int m = 0; m < mc; m++) {
                    amx_stz(op_ldst_z(ztmp[kb & 1][2 * m + 0], (uint64_t) (2 * m + 0)));
                    amx_stz(op_ldst_z(ztmp[kb & 1][2 * m + 1], (uint64_t) (2 * m + 1)));
                }
            }

            if (nb_k > 0) drain_prev(nb_k - 1);
            for (int m = 0; m < mc; m++) {
                std::memcpy(Y + (size_t) (m0 + m) * (size_t) ldY + (size_t) col0_a,
                            acc[m], (size_t) ncols_a * sizeof(float));
            }
        }
        for (int m = 0; m < mc; m++) {
            std::memcpy(Y + (size_t) (m0 + m) * (size_t) ldY + (size_t) col0_s,
                        acc_s[m], (size_t) ncols_s * sizeof(float));
        }
    }
}

static void amx_mac16_i8_worker(
    const RepackedSlab & W,
    const PackedAct    & act,
    int M, int nt_start, int nt_end,
    float * Y, int64_t ldY
) {
    const int    nb_k     = W.nb_k;
    const size_t sb_bytes = W.slab_bytes;
    alignas(128) float   acc[32][32];
    alignas(128) int32_t ztmp[2][64][16];

    const bool use_smmla = get_cfg().smmla_hybrid && (act.X_smmla_i8 != nullptr);

    amx_set();
    int nt = nt_start;
    while (nt < nt_end) {
        if (use_smmla && (nt_end - nt) >= 5) {
            amx_mac16_i8_shadow_5tiles(W, act, M, nt, Y, ldY, acc, ztmp);
            nt += 5;
            continue;
        }
        const uint8_t * w_nt  = W.data + (size_t) nt * (size_t) nb_k * sb_bytes;
        const int       col0  = nt * 32;
        const int       ncols = (col0 + 32 <= W.N) ? 32 : (W.N - col0);

        for (int mt = 0; mt < act.n_mt; mt++) {
            const int m0 = mt * 32;
            const int mc = (M - m0 > 32) ? 32 : (M - m0);
            std::memset(acc, 0, sizeof(float) * (size_t) mc * 32);

            auto drain_prev = [&](int kb_prev) {
                const uint8_t * slab_p = w_nt + (size_t) kb_prev * sb_bytes;
                const float   * df     = (const float *) (slab_p + 2048);
                const size_t    ab_p   = (size_t) mt * (size_t) nb_k + (size_t) kb_prev;
                const float   * xsc    = act.X_sc + ab_p * 32;

                float32x4_t d_v[8];
                for (int i = 0; i < 8; i++) d_v[i] = vld1q_f32(df + i * 4);

                for (int m = 0; m < mc; m++) {
                    const float sc_m = xsc[m];
                    if (sc_m == 0.0f) continue;
                    const float32x4_t vsc = vdupq_n_f32(sc_m);
                    const int32_t * ze = ztmp[kb_prev & 1][2 * m + 0]; // even cols 0,2,...,30
                    const int32_t * zo = ztmp[kb_prev & 1][2 * m + 1]; // odd  cols 1,3,...,31
                    float * am = acc[m];
                    for (int g = 0; g < 4; g++) {
                        int32x4_t ev = vld1q_s32(ze + g * 4);
                        int32x4_t od = vld1q_s32(zo + g * 4);
                        int32x4_t c0 = vzip1q_s32(ev, od); // cols 8*g + 0..3
                        int32x4_t c1 = vzip2q_s32(ev, od); // cols 8*g + 4..7
                        float32x4_t f0 = vmulq_f32(vcvtq_f32_s32(c0), vsc);
                        float32x4_t f1 = vmulq_f32(vcvtq_f32_s32(c1), vsc);
                        vst1q_f32(am + g * 8 + 0, vfmaq_f32(vld1q_f32(am + g * 8 + 0), f0, d_v[g * 2 + 0]));
                        vst1q_f32(am + g * 8 + 4, vfmaq_f32(vld1q_f32(am + g * 8 + 4), f1, d_v[g * 2 + 1]));
                    }
                }
            };

            for (int kb = 0; kb < nb_k; kb++) {
                const uint8_t * slab = w_nt + (size_t) kb * sb_bytes;
                const uint8_t * wp   = slab;
                const size_t    ab   = (size_t) mt * (size_t) nb_k + (size_t) kb;
                const uint16_t * xp  = act.X_T_f16 + ab * 32ULL * 32ULL;

                if (kb + 1 < nb_k) {
                    __builtin_prefetch(slab + sb_bytes, 0, 1);
                    __builtin_prefetch(slab + sb_bytes + 1024, 0, 1);
                }

                for (int kk = 0; kk < 32; kk += 4) {
                    const int first = (kk == 0);
                    amx_ldx(op_ldst_xy(wp,       0, 1));
                    amx_ldx(op_ldst_xy(wp + 128, 2, 1));
                    wp += 256;
                    amx_ldy(op_ldst_xy(xp,       0, 1));
                    amx_ldy(op_ldst_xy(xp + 64,  2, 1));
                    xp += 128;
                    amx_mac16(op_mac16_i32(0 * 64, 0 * 64, first));
                    amx_mac16(op_mac16_i32(1 * 64, 1 * 64, 0));
                    amx_mac16(op_mac16_i32(2 * 64, 2 * 64, 0));
                    amx_mac16(op_mac16_i32(3 * 64, 3 * 64, 0));
                }

                if (kb > 0) drain_prev(kb - 1);

                for (int m = 0; m < mc; m++) {
                    amx_stz(op_ldst_z(ztmp[kb & 1][2 * m + 0], (uint64_t) (2 * m + 0)));
                    amx_stz(op_ldst_z(ztmp[kb & 1][2 * m + 1], (uint64_t) (2 * m + 1)));
                }
            }

            if (nb_k > 0) drain_prev(nb_k - 1);

            for (int m = 0; m < mc; m++) {
                std::memcpy(Y + (size_t) (m0 + m) * (size_t) ldY + (size_t) col0,
                            acc[m], (size_t) ncols * sizeof(float));
            }
        }
        nt++;
    }
    amx_clr();
}

// ---------------------------------------------------------------------------
// Worker D: Bare-Metal AMX_MATFP BF16 -> FP32 (32x32 = 2,048 ops/inst)
// Full-K FP32 Z-accumulator (ZERO amx_stz / drain inside K loop, 100% 128B-pair LDX/LDY!)
// ---------------------------------------------------------------------------
static void amx_matfp_bf16_worker(
    const RepackedSlab & W,
    const PackedAct    & act,
    int M, int nt_start, int nt_end,
    float * Y, int64_t ldY
) {
    const int    nb_k     = W.nb_k; // K_pad / 4
    const size_t tile_b   = (size_t) nb_k * 256ULL;
    alignas(128) float ztmp[64][16];
    alignas(128) float row_out[32];

    amx_set();
    // L2-blocked loop order: mt outer, nt inner across the worker's chunk (<=4 nt tiles = <=1 MiB weights).
    // Keeps X[mt] (~256 KiB) 100% L2-resident across all nt tiles AND eliminates >16 MiB L2 thrash at M=2304+!
    for (int mt = 0; mt < act.n_mt; mt++) {
        const int m0 = mt * 32;
        const int mc = (M - m0 > 32) ? 32 : (M - m0);
        const uint8_t * xp_mt = (const uint8_t *) (act.X_T_f16 + (size_t) mt * (size_t) nb_k * 128ULL);

        for (int nt = nt_start; nt < nt_end; nt++) {
            const uint8_t * wp    = W.data + (size_t) nt * tile_b;
            const uint8_t * xp    = xp_mt;
            const int       col0  = nt * 32;
            const int       ncols = (col0 + 32 <= W.N) ? 32 : (W.N - col0);

            amx_zero_z_all();
            for (int kb = 0; kb < nb_k; kb++) {
                if (kb + 2 < nb_k) {
                    __builtin_prefetch(wp + 512, 0, 1);
                    __builtin_prefetch(xp + 512, 0, 1);
                }
                amx_ldx(op_ldst_xy(wp,       0, 1));
                amx_ldx(op_ldst_xy(wp + 128, 2, 1));
                wp += 256;
                amx_ldy(op_ldst_xy(xp,       0, 1));
                amx_ldy(op_ldst_xy(xp + 128, 2, 1));
                xp += 256;

                amx_matfp(op_matfp_bf16(0 * 64, 0 * 64));
                amx_matfp(op_matfp_bf16(1 * 64, 1 * 64));
                amx_matfp(op_matfp_bf16(2 * 64, 2 * 64));
                amx_matfp(op_matfp_bf16(3 * 64, 3 * 64));
            }

            for (int m = 0; m < mc; m++) {
                amx_stz(op_ldst_z(ztmp[2 * m + 0], (uint64_t) (2 * m + 0)));
                amx_stz(op_ldst_z(ztmp[2 * m + 1], (uint64_t) (2 * m + 1)));
            }

            for (int m = 0; m < mc; m++) {
                const float * ze = ztmp[2 * m + 0];
                const float * zo = ztmp[2 * m + 1];
                float * dst = (ncols == 32) ? (Y + (size_t) (m0 + m) * (size_t) ldY + (size_t) col0) : row_out;
                for (int g = 0; g < 4; g++) {
                    float32x4_t ev = vld1q_f32(ze + g * 4);
                    float32x4_t od = vld1q_f32(zo + g * 4);
                    vst1q_f32(dst + g * 8 + 0, vzip1q_f32(ev, od));
                    vst1q_f32(dst + g * 8 + 4, vzip2q_f32(ev, od));
                }
                if (ncols != 32) {
                    std::memcpy(Y + (size_t) (m0 + m) * (size_t) ldY + (size_t) col0,
                                row_out, (size_t) ncols * sizeof(float));
                }
            }
        }
    }
    amx_clr();
}

// ---------------------------------------------------------------------------
// Worker E: Signed AMX_MATINT s8 x s8 -> s16 (32x64 = 4,096 ops/inst)
// Mathematically exact zero-overflow Q4_0 (K=32: max |sum| = 32 * 8 * 127 = 32,512 <= 32,767!)
// ---------------------------------------------------------------------------
static void amx_matint_q4_worker(
    const RepackedSlab & W,
    const PackedAct    & act,
    int M, int nt_start, int nt_end,
    float * Y, int64_t ldY
) {
    const int    nb_k     = W.nb_k;
    const size_t sb_bytes = W.slab_bytes;
    alignas(128) float   acc[32][64];
    alignas(128) int16_t ztmp[2][64][32];

    amx_set();
    for (int nt = nt_start; nt < nt_end; nt++) {
        const uint8_t * w_nt  = W.data + (size_t) nt * (size_t) nb_k * sb_bytes;
        const int       col0  = nt * 64;
        const int       ncols = (col0 + 64 <= W.N) ? 64 : (W.N - col0);

        for (int mt = 0; mt < act.n_mt; mt++) {
            const int m0 = mt * 32;
            const int mc = (M - m0 > 32) ? 32 : (M - m0);
            std::memset(acc, 0, sizeof(float) * (size_t) mc * 64);

            auto drain_prev = [&](int kb_prev) {
                const uint8_t * slab_p = w_nt + (size_t) kb_prev * sb_bytes;
                const float   * df     = (const float *) (slab_p + 2048);
                const size_t    ab_p   = (size_t) mt * (size_t) nb_k + (size_t) kb_prev;
                const float   * xsc    = act.X_sc + ab_p * 32ULL;

                float32x4_t d_v[16];
                for (int i = 0; i < 16; i++) d_v[i] = vld1q_f32(df + i * 4);

                for (int m = 0; m < mc; m++) {
                    const float sc_m = xsc[m];
                    if (sc_m == 0.0f) continue;
                    const float32x4_t vsc = vdupq_n_f32(sc_m);
                    const int16_t * ze = ztmp[kb_prev & 1][2 * m + 0];
                    const int16_t * zo = ztmp[kb_prev & 1][2 * m + 1];
                    float * am = acc[m];
                    for (int g = 0; g < 4; g++) {
                        int16x8_t ev = vld1q_s16(ze + g * 8);
                        int16x8_t od = vld1q_s16(zo + g * 8);
                        int16x8_t c0 = vzip1q_s16(ev, od); // cols 16*g + 0..7
                        int16x8_t c1 = vzip2q_s16(ev, od); // cols 16*g + 8..15
                        float32x4_t f0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16 (c0))), vsc);
                        float32x4_t f1 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(c0))), vsc);
                        float32x4_t f2 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16 (c1))), vsc);
                        float32x4_t f3 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(c1))), vsc);
                        vst1q_f32(am + g * 16 +  0, vfmaq_f32(vld1q_f32(am + g * 16 +  0), f0, d_v[g * 4 + 0]));
                        vst1q_f32(am + g * 16 +  4, vfmaq_f32(vld1q_f32(am + g * 16 +  4), f1, d_v[g * 4 + 1]));
                        vst1q_f32(am + g * 16 +  8, vfmaq_f32(vld1q_f32(am + g * 16 +  8), f2, d_v[g * 4 + 2]));
                        vst1q_f32(am + g * 16 + 12, vfmaq_f32(vld1q_f32(am + g * 16 + 12), f3, d_v[g * 4 + 3]));
                    }
                }
            };

            for (int kb = 0; kb < nb_k; kb++) {
                const uint8_t * slab = w_nt + (size_t) kb * sb_bytes;
                const uint8_t * wp   = slab;
                const size_t    ab   = (size_t) mt * (size_t) nb_k + (size_t) kb;
                const int8_t  * xp   = act.X_smmla_i8 + ab * 32ULL * 32ULL;

                if (kb + 1 < nb_k) {
                    __builtin_prefetch(slab + sb_bytes, 0, 1);
                    __builtin_prefetch(slab + sb_bytes + 1024, 0, 1);
                }

                amx_zero_z_all();
                for (int kk = 0; kk < 32; kk += 4) {
                    amx_ldx(op_ldst_xy(wp,       0, 1));
                    amx_ldx(op_ldst_xy(wp + 128, 2, 1));
                    wp += 256;
                    amx_ldy(op_ldst_xy(xp,       0, 1)); // 4 K-steps * 32 B = 128 B in 1 pair load!
                    xp += 128;
                    amx_matint(op_matint_s8_s16( 0,   0));
                    amx_matint(op_matint_s8_s16(32,  64));
                    amx_matint(op_matint_s8_s16(64, 128));
                    amx_matint(op_matint_s8_s16(96, 192));
                }

                if (kb > 0) drain_prev(kb - 1);

                for (int m = 0; m < mc; m++) {
                    amx_stz(op_ldst_z(ztmp[kb & 1][2 * m + 0], (uint64_t) (2 * m + 0)));
                    amx_stz(op_ldst_z(ztmp[kb & 1][2 * m + 1], (uint64_t) (2 * m + 1)));
                }
            }

            if (nb_k > 0) drain_prev(nb_k - 1);

            for (int m = 0; m < mc; m++) {
                std::memcpy(Y + (size_t) (m0 + m) * (size_t) ldY + (size_t) col0,
                            acc[m], (size_t) ncols * sizeof(float));
            }
        }
    }
    amx_clr();
}

static inline void amx_genlut_worker_dispatch(
    const RepackedSlab & W, const PackedAct & act,
    int M, int nt0, int nt1, float * Y, int64_t ldY
) {
    if (W.mode == AMX_MODE_BF16_MATFP) {
        amx_matfp_bf16_worker(W, act, M, nt0, nt1, Y, ldY);
    } else if (W.mode == AMX_MODE_Q4_MATINT) {
        amx_matint_q4_worker(W, act, M, nt0, nt1, Y, ldY);
    } else if (W.mode == AMX_MODE_I8_MAC16) {
        amx_mac16_i8_worker(W, act, M, nt0, nt1, Y, ldY);
    } else if (W.mode == AMX_MODE_U4_F32) {
        amx_genlut_f32_worker(W, act, M, nt0, nt1, Y, ldY);
    } else if (M == 1 && get_cfg().vec_m1) {
        amx_genlut_f16_m1_vec_worker(W, act, nt0, nt1, Y);
    } else {
        amx_genlut_f16_worker(W, act, M, nt0, nt1, Y, ldY);
    }
}

static bool shape_supported(enum ggml_type type, int64_t K, int64_t N, int64_t M) {
    if (!type_supported(type)) return false;
    if (M < 1) return false;
    if (type == GGML_TYPE_BF16) {
        if (K < 32 || N < 32) return false;
    } else if (type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q5_0 || type == GGML_TYPE_Q8_0) {
        if (N < 64 || K < 64 || (K % 32) != 0) return false;
    } else {
        if (N < 64 || K < QK_K || (K % QK_K) != 0) return false;
    }
    if (K > (1LL << 26) || N > (1LL << 26) || M > (1LL << 24)) return false;
    return true;
}

// ---------------------------------------------------------------------------
// Cooperative ggml-cpu Per-Threadpool Scratch Slots (fixed static array -> never moves!)
// ---------------------------------------------------------------------------
static constexpr int kMaxCpuSlots = 8;

struct CpuSlot {
    const void                          * pool_key = nullptr;
    bool                                  in_use   = false;
    uint64_t                              last_use = 0;
    std::shared_ptr<const RepackedSlab>   repacked;
    PackedAct                             act;
    std::atomic<bool>                     finite_ok{true};
    std::atomic<int>                      next_nt{0};
    bool                                  ready    = false;
};

struct CpuSlotTable {
    std::mutex mtx;
    CpuSlot    slots[kMaxCpuSlots];
    uint64_t   tick = 0;
};

static CpuSlotTable & get_cpu_slots() {
    static CpuSlotTable tbl;
    return tbl;
}

static CpuSlot * find_cpu_slot(const void * pool_key) {
    auto & tbl = get_cpu_slots();
    std::lock_guard<std::mutex> lock(tbl.mtx);
    for (int i = 0; i < kMaxCpuSlots; i++) {
        if (tbl.slots[i].in_use && tbl.slots[i].pool_key == pool_key) {
            return &tbl.slots[i];
        }
    }
    return nullptr;
}

} // namespace

// ---------------------------------------------------------------------------
// Public C API
// ---------------------------------------------------------------------------
extern "C" {

bool ggml_amx_genlut_available(void) {
    return get_cfg().enabled;
}

bool ggml_amx_genlut_type_supported(enum ggml_type type) {
    return type_supported(type);
}

bool ggml_amx_genlut_mul_mat_plane_f32(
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
    int n_threads
) {
    if (!get_cfg().enabled) return false;
    if (!src0_plane_data || !src1_f32 || !dst_f32) return false;
    if (!shape_supported(src0_type, K, N, M)) return false;
    const size_t min_row_bytes = ggml_row_size(src0_type, K);
    if (src0_nb1 < min_row_bytes) return false;
    if (src1_row_stride_elems < K || dst_row_stride_elems < N) return false;

    auto W = get_or_repack_weight(src0_type, src0_plane_data, src0_nb1, (int) N, (int) K);
    if (!W) {
        get_stats().fallbacks.fetch_add(1, std::memory_order_relaxed);
        return false;
    }

    PackedAct act;
    if (!act.ensure((int) M, (int) K, W->k_sub, W->mode)) {
        get_stats().fallbacks.fetch_add(1, std::memory_order_relaxed);
        return false;
    }

    const size_t total_act_tiles = (size_t) act.n_mt * (size_t) act.nb_k;
    int nt_use = (n_threads <= 0) ? 12 : n_threads;
    if (nt_use > 12) nt_use = 12;
    if (nt_use > W->nb_n) nt_use = W->nb_n;
    if (nt_use < 1) nt_use = 1;

    if (nt_use == 1) {
        if (!pack_activations_range(src1_f32, src1_row_stride_elems, (int) M, act, 0, total_act_tiles)) {
            get_stats().fallbacks.fetch_add(1, std::memory_order_relaxed);
            return false;
        }
        amx_genlut_worker_dispatch(*W, act, (int) M, 0, W->nb_n, dst_f32, dst_row_stride_elems);
    } else {
        dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
        if (total_act_tiles >= 64) {
            struct PackCtx {
                const float       * X;
                int64_t             stride;
                int                 M;
                PackedAct         * act;
                size_t              total;
                int                 n_t;
                std::atomic<bool>   ok;
            };
            int pack_t = std::min(nt_use, (int) std::min<size_t>(total_act_tiles / 16, 12));
            if (pack_t < 1) pack_t = 1;
            PackCtx pctx { src1_f32, src1_row_stride_elems, (int) M, &act, total_act_tiles, pack_t, true };
            dispatch_apply_f((size_t) pack_t, q, &pctx, [](void * raw, size_t tid) {
                PackCtx * c = (PackCtx *) raw;
                const size_t a = (tid * c->total) / (size_t) c->n_t;
                const size_t b = ((tid + 1) * c->total) / (size_t) c->n_t;
                if (!pack_activations_range(c->X, c->stride, c->M, *c->act, a, b)) {
                    c->ok.store(false, std::memory_order_relaxed);
                }
            });
            if (!pctx.ok.load(std::memory_order_acquire)) {
                get_stats().fallbacks.fetch_add(1, std::memory_order_relaxed);
                return false;
            }
        } else {
            if (!pack_activations_range(src1_f32, src1_row_stride_elems, (int) M, act, 0, total_act_tiles)) {
                get_stats().fallbacks.fetch_add(1, std::memory_order_relaxed);
                return false;
            }
        }

        struct GemmCtx {
            const RepackedSlab * W;
            const PackedAct    * act;
            int                  M;
            int                  chunk;
            float              * Y;
            int64_t              ldY;
            std::atomic<int>     next_nt;
        };
        const int base_chunk = (W->mode == AMX_MODE_I8_MAC16 && get_cfg().smmla_hybrid) ? 5 : 4;
        const int chunk = (W->nb_n >= nt_use * base_chunk) ? base_chunk : 1;
        GemmCtx gctx { W.get(), &act, (int) M, chunk, dst_f32, dst_row_stride_elems, 0 };
        dispatch_apply_f((size_t) nt_use, q, &gctx, [](void * raw, size_t) {
            GemmCtx * c = (GemmCtx *) raw;
            const int nb_n = c->W->nb_n;
            while (true) {
                const int a = c->next_nt.fetch_add(c->chunk, std::memory_order_relaxed);
                if (a >= nb_n) break;
                const int b = std::min(a + c->chunk, nb_n);
                amx_genlut_worker_dispatch(*c->W, *c->act, c->M, a, b, c->Y, c->ldY);
            }
        });
    }

    get_stats().calls.fetch_add(1, std::memory_order_relaxed);
    if (W->mode == AMX_MODE_U4_F32) {
        get_stats().calls_f32.fetch_add(1, std::memory_order_relaxed);
    }
    return true;
}

bool ggml_amx_genlut_mul_mat_f32(const struct ggml_tensor * dst, int n_threads) {
    if (!get_cfg().enabled || !dst || !dst->src[0] || !dst->src[1]) return false;
    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];

    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) return false;
    if (src0->nb[0] != ggml_type_size(src0->type)) return false;
    if (src1->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float)) return false;
    if ((src1->nb[1] % sizeof(float)) != 0 || (dst->nb[1] % sizeof(float)) != 0) return false;

    const int64_t K = src0->ne[0];
    const int64_t N = src0->ne[1];
    const int64_t M = src1->ne[1];
    if (!shape_supported(src0->type, K, N, M)) return false;
    const int64_t eff_blas_max_m = (src0->type == GGML_TYPE_BF16)
        ? std::max<int64_t>(get_cfg().blas_max_m, 16384)
        : get_cfg().blas_max_m;
    if (M > eff_blas_max_m) return false;
    if (src0->ne[2] == 0 || src0->ne[3] == 0) return false;
    if ((src1->ne[2] % src0->ne[2]) != 0 || (src1->ne[3] % src0->ne[3]) != 0) return false;

    const int64_t r2 = src1->ne[2] / src0->ne[2];
    const int64_t r3 = src1->ne[3] / src0->ne[3];
    const int64_t src1_stride = (int64_t) (src1->nb[1] / sizeof(float));
    const int64_t dst_stride  = (int64_t) (dst->nb[1]  / sizeof(float));

    for (int64_t i13 = 0; i13 < src1->ne[3]; i13++) {
        for (int64_t i12 = 0; i12 < src1->ne[2]; i12++) {
            const int64_t i03 = i13 / r3;
            const int64_t i02 = i12 / r2;
            const void  * w_ptr = (const char *) src0->data + i02 * src0->nb[2] + i03 * src0->nb[3];
            const float * x_ptr = (const float *) ((const char *) src1->data + i12 * src1->nb[2] + i13 * src1->nb[3]);
                  float * y_ptr = (float *)       ((char *)       dst->data  + i12 * dst->nb[2]  + i13 * dst->nb[3]);
            if (!ggml_amx_genlut_mul_mat_plane_f32(
                    src0->type, w_ptr, src0->nb[1], K, N,
                    x_ptr, src1_stride, y_ptr, dst_stride, M, n_threads)) {
                return false;
            }
        }
    }
    return true;
}

bool ggml_amx_genlut_cpu_eligible(const struct ggml_tensor * dst) {
    if (!get_cfg().enabled || !dst || !dst->src[0] || !dst->src[1]) return false;
    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];

    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1) return false;
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) return false;
    if (src0->nb[0] != ggml_type_size(src0->type)) return false;
    if (src1->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float)) return false;
    if ((src1->nb[1] % sizeof(float)) != 0 || (dst->nb[1] % sizeof(float)) != 0) return false;

    const int64_t K = src0->ne[0];
    const int64_t N = src0->ne[1];
    const int64_t M = src1->ne[1];
    // Q5_K/Q5_0 beat NEON at M>=4; Q4_0/Q4_K/Q2_K/TQ2_0/BF16 at M>=8; Q8_0 AMX_MAC16 at M>=16.
    int64_t eff_min_m = get_cfg().min_m;
    if (src0->type == GGML_TYPE_Q5_K || src0->type == GGML_TYPE_Q5_0) {
        eff_min_m = std::min<int64_t>(eff_min_m, 4);
    } else if (src0->type == GGML_TYPE_Q8_0) {
        eff_min_m = std::max<int64_t>(eff_min_m, 16);
    } else if (src0->type == GGML_TYPE_BF16) {
        eff_min_m = std::min<int64_t>(eff_min_m, 8);
    }
    if (M < eff_min_m) return false;
    if (!shape_supported(src0->type, K, N, M)) return false;
    if (src0->nb[1] < ggml_row_size(src0->type, K)) return false;
    return true;
}

bool ggml_amx_genlut_cpu_begin(const void * pool_key, const struct ggml_tensor * dst) {
    if (!pool_key || !dst || !dst->src[0] || !dst->src[1]) return false;
    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];
    const int64_t K = src0->ne[0];
    const int64_t N = src0->ne[1];
    const int64_t M = src1->ne[1];

    // Repack/lookup BEFORE acquiring g_slots_mtx (disjoint lock scopes!)
    auto W = get_or_repack_weight(src0->type, src0->data, src0->nb[1], (int) N, (int) K);

    auto & tbl = get_cpu_slots();
    std::lock_guard<std::mutex> lock(tbl.mtx);
    CpuSlot * slot = nullptr;
    CpuSlot * lru_idle = nullptr;
    for (int i = 0; i < kMaxCpuSlots; i++) {
        if (tbl.slots[i].pool_key == pool_key) {
            slot = &tbl.slots[i];
            break;
        }
        if (!tbl.slots[i].in_use) {
            if (!lru_idle || tbl.slots[i].last_use < lru_idle->last_use) {
                lru_idle = &tbl.slots[i];
            }
        }
    }
    if (!slot) slot = lru_idle;
    if (!slot) {
        get_stats().fallbacks.fetch_add(1, std::memory_order_relaxed);
        return false;
    }

    slot->pool_key = pool_key;
    slot->in_use   = true;
    slot->last_use = ++tbl.tick;
    slot->finite_ok.store(true, std::memory_order_relaxed);
    slot->next_nt.store(0, std::memory_order_relaxed);
    slot->repacked = std::move(W);
    slot->ready    = (slot->repacked != nullptr) &&
                     slot->act.ensure((int) M, (int) K, slot->repacked->k_sub, slot->repacked->mode);
    if (!slot->ready) {
        slot->repacked.reset();
        get_stats().fallbacks.fetch_add(1, std::memory_order_relaxed);
    }
    return slot->ready;
}

void ggml_amx_genlut_cpu_pack(const void * pool_key, const struct ggml_tensor * dst, int ith, int nth) {
    CpuSlot * slot = find_cpu_slot(pool_key);
    if (!slot || !slot->ready) return;

    const struct ggml_tensor * src1 = dst->src[1];
    const int M = (int) src1->ne[1];
    const int64_t src1_stride = (int64_t) (src1->nb[1] / sizeof(float));

    const size_t total_tiles = (size_t) slot->act.n_mt * (size_t) slot->act.nb_k;
    const size_t a = ((size_t) ith * total_tiles) / (size_t) nth;
    const size_t b = ((size_t) (ith + 1) * total_tiles) / (size_t) nth;
    if (a < b) {
        if (!pack_activations_range((const float *) src1->data, src1_stride, M, slot->act, a, b)) {
            slot->finite_ok.store(false, std::memory_order_relaxed);
        }
    }
}

bool ggml_amx_genlut_cpu_compute(const void * pool_key, struct ggml_tensor * dst, int ith, int nth) {
    CpuSlot * slot = find_cpu_slot(pool_key);
    if (!slot || !slot->ready) return false;
    if (!slot->finite_ok.load(std::memory_order_acquire)) {
        if (ith == 0) get_stats().fallbacks.fetch_add(1, std::memory_order_relaxed);
        return false;
    }

    const RepackedSlab & W = *slot->repacked;
    const int M = (int) dst->src[1]->ne[1];
    const int64_t dst_stride = (int64_t) (dst->nb[1] / sizeof(float));

    // Dynamic lock-free work-stealing across heterogeneous P+E clusters (prevents P-cores stalling on E-cores!)
    const int base_chunk = (W.mode == AMX_MODE_I8_MAC16 && get_cfg().smmla_hybrid) ? 5 : 4;
    const int chunk = (W.nb_n >= nth * base_chunk) ? base_chunk : 1;
    while (true) {
        const int nt0 = slot->next_nt.fetch_add(chunk, std::memory_order_relaxed);
        if (nt0 >= W.nb_n) break;
        const int nt1 = std::min(nt0 + chunk, W.nb_n);
        amx_genlut_worker_dispatch(W, slot->act, M, nt0, nt1, (float *) dst->data, dst_stride);
    }
    if (ith == 0) {
        get_stats().calls.fetch_add(1, std::memory_order_relaxed);
        if (W.mode == AMX_MODE_U4_F32) {
            get_stats().calls_f32.fetch_add(1, std::memory_order_relaxed);
        }
    }
    return true;
}

void ggml_amx_genlut_cpu_end(const void * pool_key) {
    auto & tbl = get_cpu_slots();
    std::lock_guard<std::mutex> lock(tbl.mtx);
    for (int i = 0; i < kMaxCpuSlots; i++) {
        if (tbl.slots[i].in_use && tbl.slots[i].pool_key == pool_key) {
            tbl.slots[i].repacked.reset();
            tbl.slots[i].ready  = false;
            tbl.slots[i].in_use = false;
            break;
        }
    }
}

void ggml_amx_genlut_unregister_buffer(const void * buf_base, size_t buf_size) {
    if (!buf_base || buf_size == 0) return;
    const uintptr_t b0 = (uintptr_t) buf_base;
    const uintptr_t b1 = (b0 <= UINTPTR_MAX - buf_size) ? (b0 + buf_size) : UINTPTR_MAX;

    auto & cache = get_cache();
    std::lock_guard<std::mutex> lock(cache.mtx);
    for (auto it = cache.lru.begin(); it != cache.lru.end(); ) {
        const uintptr_t e0 = it->val->raw_base;
        const size_t    es = it->val->raw_bytes;
        const uintptr_t e1 = (e0 <= UINTPTR_MAX - es) ? (e0 + es) : UINTPTR_MAX;
        if (e0 < b1 && b0 < e1) {
            cache.total_bytes -= it->val->alloc_bytes;
            cache.map.erase(it->key);
            it = cache.lru.erase(it);
            get_stats().evictions.fetch_add(1, std::memory_order_relaxed);
        } else {
            ++it;
        }
    }
}

void ggml_amx_genlut_clear_cache(void) {
    auto & cache = get_cache();
    std::lock_guard<std::mutex> lock(cache.mtx);
    cache.map.clear();
    cache.lru.clear();
    cache.total_bytes = 0;
}

void ggml_amx_genlut_log_stats(void) {
    const auto & s = get_stats();
    size_t cached_bytes = 0;
    size_t cached_entries = 0;
    {
        auto & cache = get_cache();
        std::lock_guard<std::mutex> lock(cache.mtx);
        cached_bytes   = cache.total_bytes;
        cached_entries = cache.lru.size();
    }
    std::fprintf(stderr,
        "[ggml-amx-genlut] calls=%llu (f32=%llu) hits=%llu misses=%llu evictions=%llu fallbacks=%llu | "
        "repack=%.1f ms | cache=%zu entries (%.1f MiB)\n",
        (unsigned long long) s.calls.load(std::memory_order_relaxed),
        (unsigned long long) s.calls_f32.load(std::memory_order_relaxed),
        (unsigned long long) s.cache_hits.load(std::memory_order_relaxed),
        (unsigned long long) s.cache_misses.load(std::memory_order_relaxed),
        (unsigned long long) s.evictions.load(std::memory_order_relaxed),
        (unsigned long long) s.fallbacks.load(std::memory_order_relaxed),
        (double) s.repack_us.load(std::memory_order_relaxed) / 1000.0,
        cached_entries,
        (double) cached_bytes / (1024.0 * 1024.0));
}

} // extern "C"

#endif // defined(__APPLE__) && defined(__aarch64__)
