// ggml-amx-genlut.cpp — Apple Silicon bare-metal AMX GENLUT (Mode 12: u4->f16) + FMA16
// exact Q4_0 / Q4_K matrix multiplication accelerator (0% GPU, pure userland CPU/AMX).

#if defined(__APPLE__) && defined(__aarch64__)

#include "ggml-amx-genlut.h"
#include "ggml-impl.h"
#include "ggml-quants.h"

#include <arm_neon.h>
#include <dispatch/dispatch.h>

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
    bool   enabled    = true;
    size_t max_bytes  = 512ULL * 1024ULL * 1024ULL;
    int64_t min_m     = 8;
    int64_t blas_max_m = 1024;
    bool   log_stats  = false;
};

static const AmxCfg & get_cfg() {
    static const AmxCfg cfg = []() {
        AmxCfg c;
        if (const char * v = std::getenv("GGML_AMX_GENLUT")) {
            if (v[0] != '\0') c.enabled = (std::atoi(v) != 0);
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
static inline void amx_fma16(uint64_t op) {
    register uint64_t r0 __asm__("x0") = op;
    __asm__ volatile(".word 0x002011e0" : : "r"(r0) : "memory");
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
static inline uint64_t op_genlut_u4_f16_x(uint64_t table_yreg, uint64_t dst_xreg, uint64_t src_x_byte_off) {
    uint64_t v = 0;
    v |= (table_yreg & 7ULL) << 60;
    v |= (1ULL << 59);              // table in Y
    v |= (12ULL & 15ULL) << 53;     // mode 12: u4 -> f16 (32 nibbles -> 32 f16)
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

static void * aligned_alloc_zero(size_t align, size_t bytes) {
    if (bytes == 0) return nullptr;
    void * ptr = nullptr;
    if (posix_memalign(&ptr, align, bytes) != 0 || !ptr) {
        return nullptr;
    }
    std::memset(ptr, 0, bytes);
    return ptr;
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
// Repacked Exact Q4_0 / Q4_K Slab Layout
//   For each (64-col tile nt, 32-K sub-block kb):
//     [0..1023]:    32 K-steps x 32 bytes packed nibbles (lo=even col, hi=odd col)
//     [1024..1151]: 64 x __fp16 exact per-row d_sub
//     [1152..1279]: 64 x __fp16 exact per-row m_sub (Q4_K only)
// ---------------------------------------------------------------------------
struct RepackedQ4 {
    int            N          = 0;
    int            K          = 0;
    int            nb_n       = 0;
    int            nb_k       = 0;
    bool           has_min    = false;
    size_t         slab_bytes = 0;
    size_t         alloc_bytes = 0;
    uintptr_t      raw_base   = 0;
    size_t         raw_bytes  = 0;
    uint8_t      * data       = nullptr;

    ~RepackedQ4() {
        std::free(data);
    }
};

static std::shared_ptr<const RepackedQ4> repack_q4_K(
    const void * src, size_t src_nb1, int N, int K
) {
    auto r = std::make_shared<RepackedQ4>();
    r->N          = N;
    r->K          = K;
    r->nb_n       = (N + 63) / 64;
    r->nb_k       = K / 32;
    r->has_min    = true;
    r->slab_bytes = 1280;
    r->alloc_bytes = (size_t) r->nb_n * (size_t) r->nb_k * r->slab_bytes;
    r->raw_base   = (uintptr_t) src;
    r->raw_bytes  = (size_t) N * src_nb1;
    r->data       = (uint8_t *) aligned_alloc_zero(128, r->alloc_bytes);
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
                if (!std::isfinite(d) || !std::isfinite(dmin)) {
                    return nullptr;
                }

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
                        !std::isfinite(ds2) || !std::isfinite(ms2) ||
                        std::fabs(ds1) > 65504.0f || std::fabs(ms1) > 65504.0f ||
                        std::fabs(ds2) > 65504.0f || std::fabs(ms2) > 65504.0f) {
                        return nullptr;
                    }

                    const int kb1 = sb * 8 + pair * 2;
                    const int kb2 = kb1 + 1;
                    uint8_t * s1 = r->data + ((size_t) nt * (size_t) r->nb_k + (size_t) kb1) * r->slab_bytes;
                    uint8_t * s2 = r->data + ((size_t) nt * (size_t) r->nb_k + (size_t) kb2) * r->slab_bytes;

                    ((__fp16 *) (s1 + 1024))[c] = (__fp16) ds1;
                    ((__fp16 *) (s1 + 1152))[c] = (__fp16) ms1;
                    ((__fp16 *) (s2 + 1024))[c] = (__fp16) ds2;
                    ((__fp16 *) (s2 + 1152))[c] = (__fp16) ms2;

                    for (int l = 0; l < 32; l++) {
                        const uint8_t q_lo = qptr[l] & 0x0F;
                        const uint8_t q_hi = qptr[l] >> 4;
                        s1[l * 32 + byte_col] |= (uint8_t) (q_lo << shift);
                        s2[l * 32 + byte_col] |= (uint8_t) (q_hi << shift);
                    }
                    qptr += 32;
                    is += 2;
                }
            }
        }
    }
    return r;
}

static std::shared_ptr<const RepackedQ4> repack_q4_0(
    const void * src, size_t src_nb1, int N, int K
) {
    auto r = std::make_shared<RepackedQ4>();
    r->N          = N;
    r->K          = K;
    r->nb_n       = (N + 63) / 64;
    r->nb_k       = K / 32;
    r->has_min    = false;
    r->slab_bytes = 1152;
    r->alloc_bytes = (size_t) r->nb_n * (size_t) r->nb_k * r->slab_bytes;
    r->raw_base   = (uintptr_t) src;
    r->raw_bytes  = (size_t) N * src_nb1;
    r->data       = (uint8_t *) aligned_alloc_zero(128, r->alloc_bytes);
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
                if (!std::isfinite(d) || std::fabs(d) > 65504.0f) {
                    return nullptr;
                }
                ((__fp16 *) (s + 1024))[c] = (__fp16) d;
                const int byte_col = c >> 1;
                const int shift    = (c & 1) ? 4 : 0;
                for (int l = 0; l < 16; l++) {
                    const uint8_t q0 = blk.qs[l] & 0x0F;
                    const uint8_t q1 = blk.qs[l] >> 4;
                    s[ l       * 32 + byte_col] |= (uint8_t) (q0 << shift);
                    s[(l + 16) * 32 + byte_col] |= (uint8_t) (q1 << shift);
                }
            }
        }
    }
    return r;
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

    bool operator==(const CacheKey & o) const {
        return ptr == o.ptr && type == o.type && K == o.K &&
               N == o.N && nb1 == o.nb1 && fingerprint == o.fingerprint;
    }
};

struct CacheKeyHash {
    size_t operator()(const CacheKey & k) const noexcept {
        uint64_t h = (uint64_t) k.ptr ^ (k.fingerprint * 0x9e3779b97f4a7c15ULL);
        h ^= ((uint64_t) k.K << 32) ^ (uint64_t) k.N ^ ((uint64_t) k.type << 56) ^ (uint64_t) k.nb1;
        return (size_t) h;
    }
};

struct CacheState {
    std::mutex mtx;
    struct Entry {
        CacheKey key;
        std::shared_ptr<const RepackedQ4> val;
    };
    std::list<Entry> lru; // front = most recent, back = least recent
    std::unordered_map<CacheKey, std::list<Entry>::iterator, CacheKeyHash> map;
    size_t total_bytes = 0;
};

static CacheState & get_cache() {
    static CacheState c;
    return c;
}

static std::shared_ptr<const RepackedQ4> get_or_repack_weight(
    enum ggml_type type, const void * raw, size_t nb1, int N, int K
) {
    const size_t raw_bytes = (size_t) N * nb1;
    const uint64_t fp = tensor_fingerprint(raw, raw_bytes);
    const CacheKey key { (uintptr_t) raw, type, K, N, nb1, fp };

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
    std::shared_ptr<const RepackedQ4> repacked =
        (type == GGML_TYPE_Q4_K) ? repack_q4_K(raw, nb1, N, K)
                                 : repack_q4_0(raw, nb1, N, K);
    get_stats().repack_us.fetch_add(now_us() - t0, std::memory_order_relaxed);
    if (!repacked) return nullptr;

    if (max_bytes > 0 && repacked->alloc_bytes <= max_bytes) {
        std::lock_guard<std::mutex> lock(cache.mtx);
        // Evict any stale entry at the exact same raw pointer (e.g. reused buffer with new data)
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
// Activation Packing (with dynamic FP16 overflow protection + finiteness guard)
// ---------------------------------------------------------------------------
struct PackedAct {
    uint16_t * X_T       = nullptr; // [n_mt][nb_k][32][32]
    float    * X_sc      = nullptr; // [n_mt][nb_k][32]
    float    * X_sum     = nullptr; // [n_mt][nb_k][32]
    size_t     cap_tiles = 0;       // allocated (n_mt * nb_k) capacity
    int        n_mt      = 0;
    int        nb_k      = 0;

    bool ensure(int M, int K) {
        n_mt = (M + 31) / 32;
        nb_k = K / 32;
        const size_t need = (size_t) n_mt * (size_t) nb_k;
        if (need <= cap_tiles && X_T && X_sc && X_sum) {
            return true;
        }
        std::free(X_T);   X_T   = nullptr;
        std::free(X_sc);  X_sc  = nullptr;
        std::free(X_sum); X_sum = nullptr;
        cap_tiles = 0;

        X_T   = (uint16_t *) aligned_alloc_zero(64, need * 1024 * sizeof(uint16_t));
        X_sc  = (float *)    aligned_alloc_zero(64, need * 32   * sizeof(float));
        X_sum = (float *)    aligned_alloc_zero(64, need * 32   * sizeof(float));
        if (!X_T || !X_sc || !X_sum) {
            std::free(X_T);   X_T   = nullptr;
            std::free(X_sc);  X_sc  = nullptr;
            std::free(X_sum); X_sum = nullptr;
            return false;
        }
        cap_tiles = need;
        return true;
    }

    ~PackedAct() {
        std::free(X_T);
        std::free(X_sc);
        std::free(X_sum);
    }
};

// Packs a flat range [idx_start, idx_end) of (mt * nb_k + kb) tiles.
// Returns false if any NaN/Inf is detected in src1.
static bool pack_activations_range(
    const float * X, int64_t src1_stride, int M,
    PackedAct & act, size_t idx_start, size_t idx_end
) {
    const int nb_k = act.nb_k;
    for (size_t idx = idx_start; idx < idx_end; idx++) {
        const int mt = (int) (idx / (size_t) nb_k);
        const int kb = (int) (idx % (size_t) nb_k);
        const int m0 = mt * 32;
        const int mc = (M - m0 > 32) ? 32 : (M - m0);

        uint16_t * xt = act.X_T   + idx * 1024;
        float    * sc = act.X_sc  + idx * 32;
        float    * sm = act.X_sum + idx * 32;

        if (mc < 32) {
            std::memset(xt, 0, 1024 * sizeof(uint16_t));
        }
        for (int m = 0; m < mc; m++) {
            const float * xr = X + (size_t) (m0 + m) * (size_t) src1_stride + (size_t) kb * 32;
            float32x4_t vmax = vdupq_n_f32(0.0f);
            float32x4_t vsum = vdupq_n_f32(0.0f);
            for (int l = 0; l < 32; l += 4) {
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
            float scale, inv;
            if (amax == 0.0f) {
                scale = 0.0f;
                inv   = 0.0f;
            } else if (amax >= 0.0625f && amax <= 16.0f) {
                scale = 1.0f;
                inv   = 1.0f;
            } else {
                scale = amax * (1.0f / 16.0f);
                inv   = 16.0f / amax;
            }
            sc[m] = scale;
            const float32x4_t vinv = vdupq_n_f32(inv);
            for (int l = 0; l < 32; l += 4) {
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
// Overlapped AMX GENLUT (Mode 12) + FMA16 || NEON FMLAL Worker Kernel
// ---------------------------------------------------------------------------
static void amx_genlut_q4_worker(
    const RepackedQ4 & W,
    const PackedAct  & act,
    int M, int nt_start, int nt_end,
    float * Y, int64_t ldY
) {
    alignas(64) uint16_t lut_buf[32];
    std::memset(lut_buf, 0, sizeof(lut_buf));
    for (int i = 0; i < 16; i++) {
        __fp16 h = W.has_min ? (__fp16) (float) i : (__fp16) (float) (i - 8);
        std::memcpy(&lut_buf[i], &h, sizeof(h));
    }

    const uint64_t gl0_lo = op_genlut_u4_f16_x(7, 0, 128 +   0);
    const uint64_t gl0_hi = op_genlut_u4_f16_x(7, 1, 128 +  16);
    const uint64_t gl1_lo = op_genlut_u4_f16_x(7, 4, 128 +  32);
    const uint64_t gl1_hi = op_genlut_u4_f16_x(7, 5, 128 +  48);
    const uint64_t gl2_lo = op_genlut_u4_f16_x(7, 0, 128 +  64);
    const uint64_t gl2_hi = op_genlut_u4_f16_x(7, 1, 128 +  80);
    const uint64_t gl3_lo = op_genlut_u4_f16_x(7, 4, 128 +  96);
    const uint64_t gl3_hi = op_genlut_u4_f16_x(7, 5, 128 + 112);

    const int    nb_k     = W.nb_k;
    const size_t sb_bytes = W.slab_bytes;
    alignas(64) float  acc[32][64];
    alignas(64) __fp16 ztmp[2][32 * 64];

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
                const __fp16  * dh     = (const __fp16 *) (slab_p + 1024);
                const size_t    ab_p   = (size_t) mt * (size_t) nb_k + (size_t) kb_prev;
                const float   * xsc    = act.X_sc + ab_p * 32;
                const __fp16  * zp     = ztmp[kb_prev & 1];

                float16x8_t d_h[8];
                for (int i = 0; i < 8; i++) {
                    d_h[i] = vld1q_f16(dh + i * 8);
                }

                if (W.has_min) {
                    const __fp16 * mh  = (const __fp16 *) (slab_p + 1152);
                    const float  * xsm = act.X_sum + ab_p * 32;
                    float16x8_t m_h[8];
                    for (int i = 0; i < 8; i++) {
                        m_h[i] = vld1q_f16(mh + i * 8);
                    }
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
                const uint16_t * xp   = act.X_T + ab * 1024;

                if (kb + 1 < nb_k) {
                    __builtin_prefetch(slab + sb_bytes, 0, 1);
                    __builtin_prefetch(slab + sb_bytes + 640, 0, 1);
                }

                for (int kk = 0; kk < 32; kk += 4) {
                    const int first = (kk == 0);
                    amx_ldx(op_ldst_xy(wp, 2, 1));
                    wp += 128;
                    amx_ldy(op_ldst_xy(xp,      0, 1));
                    amx_ldy(op_ldst_xy(xp + 64, 2, 1));
                    xp += 128;

                    amx_genlut(gl0_lo);
                    amx_genlut(gl0_hi);
                    amx_fma16(op_fma16_mat(0 * 64, 0 * 64, 0, first));
                    amx_fma16(op_fma16_mat(0 * 64, 1 * 64, 1, first));

                    amx_genlut(gl1_lo);
                    amx_genlut(gl1_hi);
                    amx_fma16(op_fma16_mat(1 * 64, 4 * 64, 0, 0));
                    amx_fma16(op_fma16_mat(1 * 64, 5 * 64, 1, 0));

                    amx_genlut(gl2_lo);
                    amx_genlut(gl2_hi);
                    amx_fma16(op_fma16_mat(2 * 64, 0 * 64, 0, 0));
                    amx_fma16(op_fma16_mat(2 * 64, 1 * 64, 1, 0));

                    amx_genlut(gl3_lo);
                    amx_genlut(gl3_hi);
                    amx_fma16(op_fma16_mat(3 * 64, 4 * 64, 0, 0));
                    amx_fma16(op_fma16_mat(3 * 64, 5 * 64, 1, 0));
                }

                // Overlap NEON drain of (kb - 1) while AMX retires kb!
                if (kb > 0) {
                    drain_prev(kb - 1);
                }

                __fp16 * dst_z = ztmp[kb & 1];
                for (int m = 0; m < mc; m++) {
                    amx_stz(op_ldst_z(dst_z + (size_t) m * 64,      (uint64_t) (2 * m)));
                    amx_stz(op_ldst_z(dst_z + (size_t) m * 64 + 32, (uint64_t) (2 * m + 1)));
                }
            }

            if (nb_k > 0) {
                drain_prev(nb_k - 1);
            }

            for (int m = 0; m < mc; m++) {
                std::memcpy(Y + (size_t) (m0 + m) * (size_t) ldY + (size_t) col0,
                            acc[m], (size_t) ncols * sizeof(float));
            }
        }
    }
    amx_clr();
}

static bool shape_supported(enum ggml_type type, int64_t K, int64_t N, int64_t M) {
    if (type != GGML_TYPE_Q4_0 && type != GGML_TYPE_Q4_K) return false;
    if (N < 64 || M < 1) return false;
    if (type == GGML_TYPE_Q4_K) {
        if (K < QK_K || (K % QK_K) != 0) return false;
    } else {
        if (K < 64 || (K % QK4_0) != 0) return false;
    }
    // Avoid 32-bit int overflow in tile math
    if (K > (1LL << 26) || N > (1LL << 26) || M > (1LL << 24)) return false;
    return true;
}

// ---------------------------------------------------------------------------
// Cooperative ggml-cpu Per-Threadpool Scratch Slots (fixed static array -> never moves!)
// ---------------------------------------------------------------------------
static constexpr int kMaxCpuSlots = 8;

struct CpuSlot {
    const void                       * pool_key = nullptr;
    bool                               in_use   = false;
    uint64_t                           last_use = 0;
    std::shared_ptr<const RepackedQ4>  repacked;
    PackedAct                          act;
    std::atomic<bool>                  finite_ok{true};
    bool                               ready    = false;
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
    if (!act.ensure((int) M, (int) K)) {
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
        amx_genlut_q4_worker(*W, act, (int) M, 0, W->nb_n, dst_f32, dst_row_stride_elems);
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
            const RepackedQ4 * W;
            const PackedAct  * act;
            int                M;
            int                nt_use;
            float            * Y;
            int64_t            ldY;
        };
        GemmCtx gctx { W.get(), &act, (int) M, nt_use, dst_f32, dst_row_stride_elems };
        dispatch_apply_f((size_t) nt_use, q, &gctx, [](void * raw, size_t tid) {
            GemmCtx * c = (GemmCtx *) raw;
            const int nb_n = c->W->nb_n;
            const int a = ((int) tid * nb_n) / c->nt_use;
            const int b = (((int) tid + 1) * nb_n) / c->nt_use;
            if (a < b) {
                amx_genlut_q4_worker(*c->W, *c->act, c->M, a, b, c->Y, c->ldY);
            }
        });
    }

    get_stats().calls.fetch_add(1, std::memory_order_relaxed);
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
    if (M > get_cfg().blas_max_m) return false;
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

    // Pure 2D contiguous-element F32 activations/output; batched 3D/4D handled by standard CPU or BLAS
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1) return false;
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) return false;
    if (src0->nb[0] != ggml_type_size(src0->type)) return false;
    if (src1->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float)) return false;
    if ((src1->nb[1] % sizeof(float)) != 0 || (dst->nb[1] % sizeof(float)) != 0) return false;

    const int64_t K = src0->ne[0];
    const int64_t N = src0->ne[1];
    const int64_t M = src1->ne[1];
    if (M < get_cfg().min_m) return false;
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
    slot->repacked = std::move(W);
    slot->ready    = (slot->repacked != nullptr) && slot->act.ensure((int) M, (int) K);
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

    const RepackedQ4 & W = *slot->repacked;
    const int M = (int) dst->src[1]->ne[1];
    const int64_t dst_stride = (int64_t) (dst->nb[1] / sizeof(float));

    const int nt0 = (ith * W.nb_n) / nth;
    const int nt1 = ((ith + 1) * W.nb_n) / nth;
    if (nt0 < nt1) {
        amx_genlut_q4_worker(W, slot->act, M, nt0, nt1, (float *) dst->data, dst_stride);
    }
    if (ith == 0) {
        get_stats().calls.fetch_add(1, std::memory_order_relaxed);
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
        "[ggml-amx-genlut] calls=%llu hits=%llu misses=%llu evictions=%llu fallbacks=%llu | "
        "repack=%.1f ms | cache=%zu entries (%.1f MiB)\n",
        (unsigned long long) s.calls.load(std::memory_order_relaxed),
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
