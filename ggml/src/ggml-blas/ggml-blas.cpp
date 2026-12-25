#include "ggml.h"
#include "ggml-impl.h"
#include "ggml-ane.h"
#include "ggml-amx-genlut.h"
#include "ggml-bnns-graph.h"
#include "ggml-blas.h"
#include "ggml-backend-impl.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <future>
#include <list>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>
#include <cstring>

#if defined(GGML_BLAS_USE_ACCELERATE)
#   include <Accelerate/Accelerate.h>
#   if defined(__APPLE__) && defined(__aarch64__)
#       include <arm_neon.h>
#   endif
#elif defined(GGML_BLAS_USE_MKL)
#   include <mkl.h>
#elif defined(GGML_BLAS_USE_BLIS)
#   include <blis.h>
#elif defined(GGML_BLAS_USE_NVPL)
#   include <nvpl_blas.h>
#else
#   include <cblas.h>
#endif

struct ggml_backend_blas_context {
    int n_threads = GGML_DEFAULT_N_THREADS;
    std::unique_ptr<char[]> work_data;
    size_t work_size = 0;
#ifndef GGML_USE_OPENMP
    std::vector<std::future<void>> tasks;
#endif
};

#if defined(__APPLE__) && defined(__aarch64__)
struct ggml_ane_blas_cfg {
    int mmproj_en    = 0;
    int mmproj_mode  = (int) GGML_ANE_MODE_INT8_W8A16;
    int dflash2_en   = 0;
    int dflash2_mode = (int) GGML_ANE_MODE_PALETTE256;
};

static const ggml_ane_blas_cfg & ggml_ane_blas_get_cfg() {
    static const ggml_ane_blas_cfg cfg = []() {
        ggml_ane_blas_cfg c;
        const char * ev = std::getenv("GGML_ANE_MMPROJ");
        c.mmproj_en = (ev && ev[0] != '\0') ? (std::atoi(ev) != 0 ? 1 : 0) : 1;
        const char * mv = std::getenv("GGML_ANE_MMPROJ_MODE");
        if (mv && mv[0] != '\0') {
            if (std::strcmp(mv, "dense") == 0)          c.mmproj_mode = (int) GGML_ANE_MODE_DENSE;
            else if (std::strcmp(mv, "p256") == 0)      c.mmproj_mode = (int) GGML_ANE_MODE_PALETTE256;
            else if (std::strcmp(mv, "p16") == 0)       c.mmproj_mode = (int) GGML_ANE_MODE_PALETTE16;
            else if (std::strcmp(mv, "int8") == 0 || std::strcmp(mv, "w8a16") == 0)
                                                        c.mmproj_mode = (int) GGML_ANE_MODE_INT8_W8A16;
            else if (std::strcmp(mv, "w8a8") == 0)      c.mmproj_mode = (int) GGML_ANE_MODE_INT8_W8A8;
            else if (std::strcmp(mv, "p16sparse") == 0) c.mmproj_mode = (int) GGML_ANE_MODE_PALETTE16_SPARSE;
            else if (std::strcmp(mv, "auto") == 0)      c.mmproj_mode = (int) GGML_ANE_MODE_AUTO;
        }
        const char * dv = std::getenv("GGML_ANE_DFLASH2");
        c.dflash2_en = (dv && dv[0] != '\0') ? (std::atoi(dv) != 0 ? 1 : 0) : 0;
        const char * pv = std::getenv("GGML_ANE_DFLASH2_PALETTE");
        if (pv && std::atoi(pv) == 16) {
            c.dflash2_mode = (int) GGML_ANE_MODE_PALETTE16;
        }
        return c;
    }();
    return cfg;
}

static bool ggml_ane_blas_eligible_mmproj(const struct ggml_tensor * node) {
    if (!node || node->op != GGML_OP_MUL_MAT || !node->src[0] || !node->src[1]) return false;
    const auto * s0 = node->src[0];
    const auto * s1 = node->src[1];
    if (!ggml_ane_is_registered_linear(s0)) return false;
    if (s0->buffer && ggml_backend_buffer_get_usage(s0->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) return false;
    return s0->ne[2] == 1 && s0->ne[3] == 1 && s1->ne[2] == 1 && s1->ne[3] == 1 &&
           s1->type == GGML_TYPE_F32 &&
           s1->nb[1] == (size_t) s1->ne[0] * sizeof(float) &&
           node->nb[1] == (size_t) s0->ne[1] * sizeof(float) &&
           s1->ne[1] >= 64 && s0->ne[0] >= 512 && s0->ne[1] >= 512 &&
           (int64_t) s0->ne[0] * s0->ne[1] >= 1024 * 1024;
}

static bool ggml_ane_blas_eligible_dflash2(const struct ggml_tensor * node) {
    if (!node || node->op != GGML_OP_MUL_MAT || !node->src[0] || !node->src[1]) return false;
    if (!ggml_ane_available()) return false;
    const auto * s0 = node->src[0];
    const auto * s1 = node->src[1];
    if (s0->op != GGML_OP_NONE || (s0->flags & (GGML_TENSOR_FLAG_COMPUTE | GGML_TENSOR_FLAG_INPUT)) != 0 || s0->view_src != nullptr) {
        return false;
    }
    if (s0->buffer && ggml_backend_buffer_get_usage(s0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        return false;
    }
    if (!ggml_is_contiguous(s0) || !ggml_is_contiguous(s1)) return false;
    if (s0->type != GGML_TYPE_F32 && ggml_get_type_traits(s0->type)->to_float == nullptr) return false;
    return s0->ne[2] == 1 && s0->ne[3] == 1 && s1->ne[2] == 1 && s1->ne[3] == 1 &&
           s1->type == GGML_TYPE_F32 &&
           s1->nb[1] == (size_t) s1->ne[0] * sizeof(float) &&
           node->nb[1] == (size_t) s0->ne[1] * sizeof(float) &&
           s1->ne[1] >= 1 && s1->ne[1] <= 32 &&
           s0->ne[0] >= 2048 && s0->ne[1] >= 2048;
}
#endif

#if defined(__APPLE__) && defined(__aarch64__) && defined(GGML_BLAS_USE_ACCELERATE)
// Patch 0107: Opt-in Accelerate BNNS_FC_INT8_W8A8 skinny-batch AMX accelerator (GGML_BLAS_BNNS_INT8=1).
// Pre-packs per-row INT8 weights into a bounded LRU BNNSFilter cache and quantizes FP32 activations
// on-the-fly with NEON, delivering 2x-11x speedup at M=1..32 (cos>=0.999995, 0 W GPU) while handing
// M > max_m (default 64) to AMX_MATFP BF16 / cblas_sgemm.
struct ggml_bnns_i8_cfg {
    bool    enabled   = false;
    int64_t max_m     = 32;
    size_t  max_bytes = 512ULL * 1024ULL * 1024ULL;
    size_t  max_items = 64;
};

static const ggml_bnns_i8_cfg & ggml_bnns_i8_get_cfg() {
    static const ggml_bnns_i8_cfg cfg = []() {
        ggml_bnns_i8_cfg c;
        const char * ev = std::getenv("GGML_BLAS_BNNS_INT8");
        c.enabled = (ev && std::atoi(ev) != 0);
        const char * mv = std::getenv("GGML_BLAS_BNNS_INT8_MAX_M");
        if (mv && std::atoi(mv) > 0) {
            c.max_m = std::atoi(mv);
        }
        return c;
    }();
    return cfg;
}

static bool ggml_bnns_i8_type_ok(enum ggml_type t) {
    return t == GGML_TYPE_F32 || t == GGML_TYPE_F16 || t == GGML_TYPE_BF16 || t == GGML_TYPE_Q8_0;
}

static bool ggml_bnns_i8_eligible(const struct ggml_tensor * op) {
    const auto & cfg = ggml_bnns_i8_get_cfg();
    if (!cfg.enabled || !op || op->op != GGML_OP_MUL_MAT || !op->src[0] || !op->src[1]) return false;
    const auto * s0 = op->src[0];
    const auto * s1 = op->src[1];
    if (op->type != GGML_TYPE_F32 || s1->type != GGML_TYPE_F32) return false;
    if (!ggml_bnns_i8_type_ok(s0->type)) return false;
    if (s0->op != GGML_OP_NONE || (s0->flags & (GGML_TENSOR_FLAG_COMPUTE | GGML_TENSOR_FLAG_INPUT)) != 0 || s0->view_src != nullptr) {
        return false;
    }
    if (s0->buffer && ggml_backend_buffer_get_usage(s0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        return false;
    }
    if (s0->ne[2] != 1 || s0->ne[3] != 1 || s1->ne[2] != 1 || s1->ne[3] != 1) return false;
    if (s0->ne[0] < 512 || s0->ne[1] < 512) return false;
    if (s1->ne[1] < 1 || s1->ne[1] > cfg.max_m) return false;
    if (!ggml_is_contiguous(s0) || !ggml_is_contiguous(s1)) return false;
    if (s1->nb[1] != (size_t) s1->ne[0] * sizeof(float) || op->nb[1] != (size_t) s0->ne[1] * sizeof(float)) return false;
    return true;
}

static bool ggml_bnns_quant_f32_to_i8_neon(const float * src, int8_t * dst, float * row_scales, int64_t rows, int64_t K) {
    for (int64_t r = 0; r < rows; ++r) {
        const float * x = src + (size_t) r * K;
        int8_t * q = dst + (size_t) r * K;
        float32x4_t vmax = vdupq_n_f32(0.0f);
        int64_t k = 0;
        for (; k + 4 <= K; k += 4) {
            vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(x + k)));
        }
        float amax = vmaxvq_f32(vmax);
        for (; k < K; ++k) {
            const float ax = std::fabs(x[k]);
            if (!(ax <= amax)) amax = ax; // propagates NaN (unlike std::max)
        }
        if (!std::isfinite(amax)) {
            return false;
        }
        const float scale = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
        const float inv   = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
        row_scales[r] = scale;
        const float32x4_t vinv = vdupq_n_f32(inv);
        for (k = 0; k + 16 <= K; k += 16) {
            const int32x4_t i0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + k +  0), vinv));
            const int32x4_t i1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + k +  4), vinv));
            const int32x4_t i2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + k +  8), vinv));
            const int32x4_t i3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + k + 12), vinv));
            const int16x8_t s01 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
            const int16x8_t s23 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
            vst1q_s8(q + k, vcombine_s8(vqmovn_s16(s01), vqmovn_s16(s23)));
        }
        for (; k < K; ++k) {
            const int v = (int) std::lrint(x[k] * inv);
            q[k] = (int8_t) std::clamp(v, -127, 127);
        }
    }
    return true;
}

static void ggml_bnns_apply_scales_neon(float * y, const float * x_scales, const float * w_scales, int64_t M, int64_t N) {
    for (int64_t m = 0; m < M; ++m) {
        float * row = y + (size_t) m * N;
        const float32x4_t vxs = vdupq_n_f32(x_scales[m]);
        int64_t n = 0;
        for (; n + 4 <= N; n += 4) {
            const float32x4_t vy = vld1q_f32(row + n);
            const float32x4_t vw = vld1q_f32(w_scales + n);
            vst1q_f32(row + n, vmulq_f32(vy, vmulq_f32(vxs, vw)));
        }
        for (; n < N; ++n) {
            row[n] *= (x_scales[m] * w_scales[n]);
        }
    }
}

static uint64_t ggml_bnns_sample_hash(const void * ptr, size_t nbytes) {
    const uint8_t * b = (const uint8_t *) ptr;
    uint64_t h = 14695981039346656037ULL ^ (uint64_t) nbytes;
    if (!b || nbytes < 8) return h;
    const size_t max_off = nbytes - 8;
    const size_t offs[5] = { 0, std::min(nbytes / 4, max_off), std::min(nbytes / 2, max_off), std::min((3 * nbytes) / 4, max_off), max_off };
    for (size_t off : offs) {
        uint64_t w = 0;
        std::memcpy(&w, b + off, 8);
        h ^= w;
        h *= 1099511628211ULL;
    }
    return h;
}

struct ggml_bnns_i8_key {
    const void *   data;
    int64_t        K;
    int64_t        N;
    enum ggml_type type;
    uint64_t       hash;
    bool operator==(const ggml_bnns_i8_key & o) const {
        return data == o.data && K == o.K && N == o.N && type == o.type && hash == o.hash;
    }
};

struct ggml_bnns_i8_key_hash {
    size_t operator()(const ggml_bnns_i8_key & k) const {
        uint64_t h = (uint64_t) (uintptr_t) k.data ^ k.hash ^ ((uint64_t) k.K << 17) ^ ((uint64_t) k.N << 33) ^ (uint64_t) k.type;
        h ^= h >> 33; h *= 0xff51afd7ed558ccdULL; h ^= h >> 33;
        return (size_t) h;
    }
};

struct ggml_bnns_i8_entry {
    ggml_bnns_i8_key    key;
    BNNSFilter          filter = nullptr;
    std::vector<int8_t> w_i8; // kept alive defensively for the lifetime of filter
    std::vector<float>  w_scales;
    size_t              est_bytes = 0;
    std::mutex          exec_mtx;

    ~ggml_bnns_i8_entry() {
        #pragma clang diagnostic push
        #pragma clang diagnostic ignored "-Wdeprecated-declarations"
        if (filter) BNNSFilterDestroy(filter);
        #pragma clang diagnostic pop
    }
};

struct ggml_bnns_i8_cache {
    std::mutex mtx;
    std::list<std::shared_ptr<ggml_bnns_i8_entry>> lru;
    std::unordered_map<ggml_bnns_i8_key, std::list<std::shared_ptr<ggml_bnns_i8_entry>>::iterator, ggml_bnns_i8_key_hash> map;
    size_t total_bytes = 0;

    static void on_host_buffer_free(const void * base, size_t size);

    ggml_bnns_i8_cache() {
        ggml_backend_register_host_buffer_free_hook(&ggml_bnns_i8_cache::on_host_buffer_free);
    }

    ~ggml_bnns_i8_cache() {
        ggml_backend_unregister_host_buffer_free_hook(&ggml_bnns_i8_cache::on_host_buffer_free);
    }

    void unregister_range(const void * base, size_t size) {
        if (!base || size == 0) return;
        const uintptr_t lo = (uintptr_t) base;
        const uintptr_t hi = lo + size;
        std::lock_guard<std::mutex> lock(mtx);
        for (auto it = lru.begin(); it != lru.end(); ) {
            const uintptr_t addr = (uintptr_t) (*it)->key.data;
            if (addr >= lo && addr < hi) {
                const size_t eb = (*it)->est_bytes;
                total_bytes = (total_bytes >= eb) ? (total_bytes - eb) : 0;
                map.erase((*it)->key);
                it = lru.erase(it);
            } else {
                ++it;
            }
        }
    }

    bool mul_mat(const struct ggml_tensor * src0, const float * x_f32, float * y_f32, int64_t M) {
        const int64_t K = src0->ne[0];
        const int64_t N = src0->ne[1];
        const size_t src_bytes = ggml_nbytes(src0);
        const ggml_bnns_i8_key key { src0->data, K, N, src0->type, ggml_bnns_sample_hash(src0->data, src_bytes) };

        std::shared_ptr<ggml_bnns_i8_entry> entry;
        {
            std::lock_guard<std::mutex> lock(mtx);
            auto it = map.find(key);
            if (it != map.end()) {
                lru.splice(lru.begin(), lru, it->second);
                entry = *it->second;
            }
        }

        if (!entry) {
            const auto & cfg = ggml_bnns_i8_get_cfg();
            const size_t est = 2ULL * (size_t) K * (size_t) N;
            if (est > cfg.max_bytes) return false;

            auto built = std::make_shared<ggml_bnns_i8_entry>();
            built->key = key;
            built->est_bytes = est;
            built->w_i8.resize((size_t) N * (size_t) K);
            built->w_scales.resize((size_t) N);
            if (src0->type == GGML_TYPE_F32) {
                if (!ggml_bnns_quant_f32_to_i8_neon((const float *) src0->data, built->w_i8.data(), built->w_scales.data(), N, K)) {
                    return false;
                }
            } else {
                const auto * traits = ggml_get_type_traits(src0->type);
                if (!traits || !traits->to_float) return false;
                std::vector<float> row_f32((size_t) K);
                for (int64_t n = 0; n < N; ++n) {
                    traits->to_float((const char *) src0->data + (size_t) n * src0->nb[1], row_f32.data(), K);
                    if (!ggml_bnns_quant_f32_to_i8_neon(row_f32.data(), built->w_i8.data() + (size_t) n * K, &built->w_scales[(size_t) n], 1, K)) {
                        return false;
                    }
                }
            }

            #pragma clang diagnostic push
            #pragma clang diagnostic ignored "-Wdeprecated-declarations"
            BNNSLayerParametersFullyConnected fc = {};
            fc.i_desc.layout    = BNNSDataLayoutVector;
            fc.i_desc.size[0]   = (size_t) K;
            fc.i_desc.stride[0] = 1;
            fc.i_desc.data_type = BNNSDataTypeInt8;
            fc.i_desc.data_scale = 1.0f;

            fc.w_desc.layout    = BNNSDataLayoutRowMajorMatrix;
            fc.w_desc.size[0]   = (size_t) K;
            fc.w_desc.size[1]   = (size_t) N;
            fc.w_desc.stride[0] = 1;
            fc.w_desc.stride[1] = (size_t) K;
            fc.w_desc.data      = built->w_i8.data();
            fc.w_desc.data_type = BNNSDataTypeInt8;
            fc.w_desc.data_scale = 1.0f;

            fc.o_desc.layout    = BNNSDataLayoutVector;
            fc.o_desc.size[0]   = (size_t) N;
            fc.o_desc.stride[0] = 1;
            fc.o_desc.data_type = BNNSDataTypeFloat32;
            fc.o_desc.data_scale = 1.0f;
            fc.activation.function = BNNSActivationFunctionIdentity;

            built->filter = BNNSFilterCreateLayerFullyConnected(&fc, nullptr);
            #pragma clang diagnostic pop
            if (!built->filter) return false;

            std::lock_guard<std::mutex> lock(mtx);
            auto it = map.find(key);
            if (it != map.end()) {
                lru.splice(lru.begin(), lru, it->second);
                entry = *it->second;
            } else {
                while (!lru.empty() && (lru.size() >= cfg.max_items || total_bytes + est > cfg.max_bytes)) {
                    auto victim = lru.back();
                    total_bytes = (total_bytes >= victim->est_bytes) ? (total_bytes - victim->est_bytes) : 0;
                    map.erase(victim->key);
                    lru.pop_back();
                }
                lru.push_front(built);
                map[key] = lru.begin();
                total_bytes += est;
                entry = built;
            }
        }

        thread_local std::vector<int8_t> tl_x_i8;
        thread_local std::vector<float>  tl_x_sc;
        tl_x_i8.resize((size_t) M * (size_t) K);
        tl_x_sc.resize((size_t) M);
        if (!ggml_bnns_quant_f32_to_i8_neon(x_f32, tl_x_i8.data(), tl_x_sc.data(), M, K)) {
            return false;
        }

        int rc = -1;
        {
            std::lock_guard<std::mutex> exec_lk(entry->exec_mtx);
            #pragma clang diagnostic push
            #pragma clang diagnostic ignored "-Wdeprecated-declarations"
            rc = BNNSFilterApplyBatch(entry->filter, (size_t) M, tl_x_i8.data(), (size_t) K, y_f32, (size_t) N);
            #pragma clang diagnostic pop
        }
        if (rc != 0) return false;

        ggml_bnns_apply_scales_neon(y_f32, tl_x_sc.data(), entry->w_scales.data(), M, N);
        return true;
    }
};

static ggml_bnns_i8_cache & ggml_bnns_i8_get_cache() {
    static ggml_bnns_i8_cache cache;
    return cache;
}

void ggml_bnns_i8_cache::on_host_buffer_free(const void * base, size_t size) {
    ggml_bnns_i8_get_cache().unregister_range(base, size);
}
#endif

static void ggml_backend_blas_mul_mat(ggml_backend_blas_context * ctx, struct ggml_tensor * dst) {
    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS

    const enum ggml_type type = src0->type;

    GGML_ASSERT(ne0 == ne01);
    GGML_ASSERT(ne1 == ne11);
    GGML_ASSERT(ne2 == ne12);
    GGML_ASSERT(ne3 == ne13);

    // we don't support permuted src0 or src1
    GGML_ASSERT(nb00 == ggml_type_size(type));
    GGML_ASSERT(nb10 == ggml_type_size(src1->type));

    // dst cannot be transposed or permuted
    GGML_ASSERT(nb0 == sizeof(float));
    GGML_ASSERT(nb0 <= nb1);
    GGML_ASSERT(nb1 <= nb2);
    GGML_ASSERT(nb2 <= nb3);

    // broadcast factors
    const int64_t r2 = ne12/ne02;
    const int64_t r3 = ne13/ne03;

#if defined(__APPLE__) && defined(__aarch64__)
    if (ggml_ane_available()) {
        const auto & acfg = ggml_ane_blas_get_cfg();
        if (acfg.mmproj_en > 0 && ggml_ane_blas_eligible_mmproj(dst)) {
            if (ggml_ane_mul_mat_f32(src0, (const float *) src1->data, (float *) dst->data,
                                     ne11, 256, (enum ggml_ane_weight_mode) acfg.mmproj_mode)) {
                return;
            }
        } else if (acfg.dflash2_en > 0 && ggml_ane_blas_eligible_dflash2(dst)) {
            if (ggml_ane_mul_mat_f32(src0, (const float *) src1->data, (float *) dst->data,
                                     ne11, 16, (enum ggml_ane_weight_mode) acfg.dflash2_mode)) {
                return;
            }
        }
    }
#if defined(__APPLE__) && defined(__aarch64__) && defined(GGML_BLAS_USE_ACCELERATE)
    if (ggml_bnns_graph_eligible(dst)) {
        if (ggml_bnns_graph_mul_mat_f32(src0, (const float *) src1->data, (float *) dst->data, ne11)) {
            return;
        }
    }
    if (ggml_bnns_i8_eligible(dst)) {
        if (ggml_bnns_i8_get_cache().mul_mat(src0, (const float *) src1->data, (float *) dst->data, ne11)) {
            return;
        }
    }
#endif
    if (ggml_amx_genlut_available() &&
        ggml_amx_genlut_type_supported(type) &&
        src1->type == GGML_TYPE_F32 &&
        ggml_amx_genlut_mul_mat_f32(dst, 0)) {
        return;
    }
#endif

    const int64_t ne_plane      = ne01*ne00;
    const size_t  desired_wsize = type == GGML_TYPE_F32 ? 0 : ne03*ne02*ne_plane*sizeof(float);

    if (ctx->work_size < desired_wsize) {
        ctx->work_data.reset(new char[desired_wsize]);
        ctx->work_size = desired_wsize;
    }
    void * wdata = ctx->work_data.get();

    // convert src0 to float
    if (type != GGML_TYPE_F32) {
        const auto * type_traits = ggml_get_type_traits(type);
        ggml_to_float_t const to_float = type_traits->to_float;

        for (int64_t i03 = 0; i03 < ne03; i03++) {
            for (int64_t i02 = 0; i02 < ne02; i02++) {
                const void  *       x      = (char *)  src0->data + i02*nb02          + i03*nb03;
                      float * const wplane = (float *) wdata      + i02*ne_plane      + i03*ne02*ne_plane;

                const int min_cols_per_thread = 4096;
                const int min_rows_per_thread = std::max((int)(min_cols_per_thread/ne00), 1);
                const int n_threads = std::max(std::min(ctx->n_threads, (int)(ne01/min_rows_per_thread)), 1);

#ifdef GGML_USE_OPENMP
                #pragma omp parallel for num_threads(n_threads)
                for (int64_t i01 = 0; i01 < ne01; i01++) {
                    to_float((const char *) x + i01*nb01, wplane + i01*ne00, ne00);
                }
#else
                for (int i = 1; i < n_threads; i++) {
                    const int64_t start =       i*ne01/n_threads;
                    const int64_t end   = (i + 1)*ne01/n_threads;
                    if (start < end) {
                        ctx->tasks.push_back(std::async(std::launch::async, [=]() {
                            for (int64_t i01 = start; i01 < end; i01++) {
                                to_float((const char *) x + i01*nb01, wplane + i01*ne00, ne00);
                            }
                        }));
                    }
                }
                {
                    // reuse the current thread for the first task
                    const int64_t start = 0;
                    const int64_t end   = ne01/n_threads;
                    for (int64_t i01 = start; i01 < end; i01++) {
                        to_float((const char *) x + i01*nb01, wplane + i01*ne00, ne00);
                    }
                }
#endif
            }
        }

#ifndef GGML_USE_OPENMP
        // wait for all tasks to finish
        for (auto & task : ctx->tasks) {
            task.get();
        }
        ctx->tasks.clear();
#endif
    }

#if defined(GGML_BLAS_USE_OPENBLAS)
    openblas_set_num_threads(ctx->n_threads);
#elif defined(GGML_BLAS_USE_BLIS)
    bli_thread_set_num_threads(ctx->n_threads);
#elif defined(GGML_BLAS_USE_NVPL)
    nvpl_blas_set_num_threads(ctx->n_threads);
#elif defined(GGML_BLAS_USE_MKL)
    mkl_set_num_threads(ctx->n_threads);
#endif

    for (int64_t i13 = 0; i13 < ne13; i13++) {
        for (int64_t i12 = 0; i12 < ne12; i12++) {
            const int64_t i03 = i13/r3;
            const int64_t i02 = i12/r2;

            const float * x = (float *) ((char *) src0->data + i02*nb02 + i03*nb03);
            const float * y = (float *) ((char *) src1->data + i12*nb12 + i13*nb13);
                  float * d = (float *) ((char *)  dst->data + i12*nb2  + i13*nb3);

            if (type != GGML_TYPE_F32) {
                x = (float *) wdata + i02*ne_plane + i03*ne02*ne_plane;
            }

            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                        ne1, ne01, ne10,
                        1.0f,   y, ne10,
                                x, ne00,
                        0.0f,   d, ne01);
        }
    }
}

static void ggml_backend_blas_out_prod(ggml_backend_blas_context * ctx, struct ggml_tensor * dst) {
    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS

    GGML_ASSERT(ne0  == ne00);
    GGML_ASSERT(ne1  == ne10);
    GGML_ASSERT(ne2  == ne02);
    GGML_ASSERT(ne02 == ne12);
    GGML_ASSERT(ne3  == ne13);
    GGML_ASSERT(ne03 == ne13);

    // we don't support permuted src0 or src1
    GGML_ASSERT(nb00 == sizeof(float));

    // dst cannot be transposed or permuted
    GGML_ASSERT(nb0 == sizeof(float));
    // GGML_ASSERT(nb0 <= nb1);
    // GGML_ASSERT(nb1 <= nb2);
    // GGML_ASSERT(nb2 <= nb3);

    // Arguments to ggml_compute_forward_out_prod (expressed as major,minor)
    // src0: (k,n)
    // src1: (k,m)
    // dst:  (m,n)
    //
    // Arguments to sgemm (see https://github.com/Reference-LAPACK/lapack/blob/master/BLAS/SRC/sgemm.f)
    // Also expressed as (major,minor)
    // a: (m,k): so src1 transposed
    // b: (k,n): so src0
    // c: (m,n)
    //
    // However, if ggml_is_transposed(src1) is true, then
    // src1->data already contains a transposed version, so sgemm mustn't
    // transpose it further.

    int n = src0->ne[0];
    int k = src0->ne[1];
    int m = src1->ne[0];

    CBLAS_TRANSPOSE transposeA;
    int lda;

    if (!ggml_is_transposed(src1)) {
        transposeA = CblasTrans;
        lda = m;
    } else {
        transposeA = CblasNoTrans;
        lda = k;
    }

    float * a = (float *) ((char *) src1->data);
    float * b = (float *) ((char *) src0->data);
    float * c = (float *) ((char *) dst->data);

    cblas_sgemm(CblasRowMajor, transposeA, CblasNoTrans, m, n, k, 1.0, a, lda, b, n, 0.0, c, n);

    GGML_UNUSED(ctx);
}

// backend interface

static const char * ggml_backend_blas_get_name(ggml_backend_t backend) {
    return "BLAS";

    GGML_UNUSED(backend);
}

static void ggml_backend_blas_free(ggml_backend_t backend) {
    ggml_backend_blas_context * ctx = (ggml_backend_blas_context *)backend->context;
    delete ctx;
    delete backend;
}

static enum ggml_status ggml_backend_blas_graph_compute(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    ggml_backend_blas_context * ctx = (ggml_backend_blas_context *)backend->context;

#if defined(__APPLE__) && defined(__aarch64__)
    // Pre-bundle same-shape linear weights into multi-procedure ANE models (e.g. 27 ViT layers -> 5-6 ANE slots)
    if (ggml_ane_available()) {
        const auto & acfg = ggml_ane_blas_get_cfg();
        if (acfg.mmproj_en > 0 || acfg.dflash2_en > 0) {
            std::vector<const struct ggml_tensor *> mm_ws;
            std::vector<const struct ggml_tensor *> df_ws;
            for (int i = 0; i < cgraph->n_nodes; i++) {
                struct ggml_tensor * node = cgraph->nodes[i];
                if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) continue;
                if (acfg.mmproj_en > 0 && ggml_ane_blas_eligible_mmproj(node)) {
                    mm_ws.push_back(node->src[0]);
                } else if (acfg.dflash2_en > 0 && ggml_ane_blas_eligible_dflash2(node)) {
                    df_ws.push_back(node->src[0]);
                }
            }
            if (!mm_ws.empty()) {
                ggml_ane_prewarm_linears(mm_ws.data(), mm_ws.size(), 256, (enum ggml_ane_weight_mode) acfg.mmproj_mode);
            }
            if (!df_ws.empty()) {
                ggml_ane_prewarm_linears(df_ws.data(), df_ws.size(), 16, (enum ggml_ane_weight_mode) acfg.dflash2_mode);
            }
        }
    }
#endif

    for (int i = 0; i < cgraph->n_nodes; i++) {
        struct ggml_tensor * node = cgraph->nodes[i];

        if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }

        switch (node->op) {
            case GGML_OP_MUL_MAT:
                ggml_backend_blas_mul_mat(ctx, node);
                break;

            case GGML_OP_OUT_PROD:
                ggml_backend_blas_out_prod(ctx, node);
                break;

            case GGML_OP_NONE:
            case GGML_OP_RESHAPE:
            case GGML_OP_VIEW:
            case GGML_OP_PERMUTE:
            case GGML_OP_TRANSPOSE:
                break;

            default:
                GGML_ABORT("%s: unsupported op %s\n", __func__, ggml_op_desc(node));
        }
    }

    return GGML_STATUS_SUCCESS;

    GGML_UNUSED(backend);
}

static struct ggml_backend_i blas_backend_i = {
    /* .get_name                = */ ggml_backend_blas_get_name,
    /* .free                    = */ ggml_backend_blas_free,
    /* .set_tensor_async        = */ NULL,
    /* .get_tensor_async        = */ NULL,
    /* .set_tensor_2d_async     = */ NULL,
    /* .get_tensor_2d_async     = */ NULL,
    /* .cpy_tensor_async        = */ NULL,
    /* .synchronize             = */ NULL,
    /* .graph_plan_create       = */ NULL,
    /* .graph_plan_free         = */ NULL,
    /* .graph_plan_update       = */ NULL,
    /* .graph_plan_compute      = */ NULL,
    /* .graph_compute           = */ ggml_backend_blas_graph_compute,
    /* .event_record            = */ NULL,
    /* .event_wait              = */ NULL,
    /* .graph_optimize          = */ NULL,
};

static ggml_guid_t ggml_backend_blas_guid(void) {
    static ggml_guid guid = { 0x12, 0xa8, 0xae, 0xf4, 0xc0, 0x1e, 0x61, 0x97, 0x8f, 0xeb, 0x33, 0x04, 0xa1, 0x33, 0x51, 0x2d };
    return &guid;
}

ggml_backend_t ggml_backend_blas_init(void) {
    ggml_backend_blas_context * ctx = new ggml_backend_blas_context;

    ggml_backend_t backend = new ggml_backend {
        /* .guid    = */ ggml_backend_blas_guid(),
        /* .iface   = */ blas_backend_i,
        /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_blas_reg(), 0),
        /* .context = */ ctx,
    };

#if defined(GGML_BLAS_USE_OPENBLAS) && defined(GGML_USE_OPENMP)
    if (openblas_get_parallel() != OPENBLAS_OPENMP) {
        GGML_LOG_DEBUG("%s: warning: ggml is using OpenMP, but OpenBLAS was compiled without OpenMP support\n", __func__);
    }
#endif

#if defined(BLIS_ENABLE_CBLAS) && defined(GGML_USE_OPENMP) && !defined(BLIS_ENABLE_OPENMP)
    GGML_LOG_DEBUG("%s: warning: ggml is using OpenMP, but BLIS was compiled without OpenMP support\n", __func__);
#endif

    return backend;
}

bool ggml_backend_is_blas(ggml_backend_t backend) {
    return backend != NULL && ggml_guid_matches(backend->guid, ggml_backend_blas_guid());
}

void ggml_backend_blas_set_n_threads(ggml_backend_t backend_blas, int n_threads) {
    GGML_ASSERT(ggml_backend_is_blas(backend_blas));

    ggml_backend_blas_context * ctx = (ggml_backend_blas_context *)backend_blas->context;
    ctx->n_threads = n_threads;
}

// device interface

static const char * ggml_backend_blas_device_get_name(ggml_backend_dev_t dev) {
    return "BLAS";

    GGML_UNUSED(dev);
}

static const char * ggml_backend_blas_device_get_description(ggml_backend_dev_t dev) {
    #if defined(GGML_BLAS_USE_ACCELERATE)
        return "Accelerate";
    #elif defined(GGML_BLAS_USE_MKL)
        return "MKL";
    #elif defined(GGML_BLAS_USE_AOCL)
        return "AOCL-BLAS";
    #elif defined(GGML_BLAS_USE_BLIS)
        return "BLIS";
    #elif defined(GGML_BLAS_USE_NVPL)
        return "NVPL";
    #elif defined(GGML_BLAS_USE_OPENBLAS)
        return "OpenBLAS";
    #else
        return "BLAS";
    #endif

    GGML_UNUSED(dev);
}

static void ggml_backend_blas_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    // no memory to report
    *free  = 0;
    *total = 0;

    GGML_UNUSED(dev);
}

static enum ggml_backend_dev_type ggml_backend_blas_device_get_type(ggml_backend_dev_t dev) {
    return GGML_BACKEND_DEVICE_TYPE_ACCEL;

    GGML_UNUSED(dev);
}

static void ggml_backend_blas_device_get_props(ggml_backend_dev_t dev, struct ggml_backend_dev_props * props) {
    props->name        = ggml_backend_blas_device_get_name(dev);
    props->description = ggml_backend_blas_device_get_description(dev);
    props->type        = ggml_backend_blas_device_get_type(dev);
    ggml_backend_blas_device_get_memory(dev, &props->memory_free, &props->memory_total);
    props->caps = {
        /* .async                 = */ false,
        /* .host_buffer           = */ false,
        /* .buffer_from_host_ptr  = */ true,
        /* .events                = */ false,
        /* .mmap_support          = */ true,
        /* .fast_async_host_input = */ false,
    };
}

static ggml_backend_t ggml_backend_blas_device_init_backend(ggml_backend_dev_t dev, const char * params) {
    return ggml_backend_blas_init();

    GGML_UNUSED(dev);
    GGML_UNUSED(params);
}

static ggml_backend_buffer_type_t ggml_backend_blas_device_get_buffer_type(ggml_backend_dev_t dev) {
    return ggml_backend_cpu_buffer_type();

    GGML_UNUSED(dev);
}

static ggml_backend_buffer_t ggml_backend_blas_device_buffer_from_host_ptr(ggml_backend_dev_t dev, void * ptr, size_t size, size_t max_tensor_size) {
    return ggml_backend_cpu_buffer_from_ptr(ptr, size);

    GGML_UNUSED(dev);
    GGML_UNUSED(max_tensor_size);
}

static bool ggml_backend_blas_device_supports_op(ggml_backend_dev_t dev, const struct ggml_tensor * op) {
    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * src1 = op->src[1];

    if (ggml_get_src_scale(op, 0)) {
        return false;
    }

    switch (op->op) {
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
            return true;

        case GGML_OP_MUL_MAT:
        {
            // BLAS usually is only faster for large matrices
            const struct ggml_tensor * src0 = op->src[0];
            const struct ggml_tensor * src1 = op->src[1];

            const int64_t ne10 = src1->ne[0];

            const int64_t ne0 = op->ne[0];
            const int64_t ne1 = op->ne[1];

            // TODO: find the optimal value
            const int64_t min_batch = 32;

            // default back to CPU fast path
            // see: https://github.com/ggml-org/llama.cpp/issues/25565
            if (ggml_get_op_params_i32(op, 1) == GGML_HINT_SRC0_IS_HADAMARD) {
                return false;
            }

            if (op->type != GGML_TYPE_F32) { // the result is written as F32
                return false;
            }

#if defined(__APPLE__) && defined(__aarch64__) && defined(GGML_BLAS_USE_ACCELERATE)
            if (ggml_bnns_graph_eligible(op) || ggml_bnns_i8_eligible(op)) {
                return true;
            }
#endif
#if defined(__APPLE__) && defined(__aarch64__)
            if (ggml_ane_blas_get_cfg().dflash2_en > 0 && ggml_ane_blas_eligible_dflash2(op)) {
                return true;
            }
#endif

            return ggml_is_contiguous(src0) &&
                   ggml_is_contiguous(src1) &&
                   src1->type == GGML_TYPE_F32 &&
                   (ne0 >= min_batch && ne1 >= min_batch && ne10 >= min_batch) &&
                   (src0->type == GGML_TYPE_F32 || ggml_get_type_traits(src0->type)->to_float != NULL);
        }

        case GGML_OP_OUT_PROD:
            return op->src[0]->type == GGML_TYPE_F32 &&
                   op->src[1]->type == GGML_TYPE_F32 &&
                   ggml_is_matrix(src0) &&
                   ggml_is_matrix(src1) &&
                   ggml_is_contiguous(src0) &&
                   (ggml_is_contiguous(src1) || ggml_is_transposed(src1)) &&
                   (src0->type == GGML_TYPE_F32 || ggml_get_type_traits(src0->type)->to_float != NULL);

        default:
            return false;

    }

    GGML_UNUSED(dev);
}

static bool ggml_backend_blas_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    return ggml_backend_buft_is_host(buft);

    GGML_UNUSED(dev);
}

static const struct ggml_backend_device_i ggml_backend_blas_device_i = {
    /* .get_name             = */ ggml_backend_blas_device_get_name,
    /* .get_description      = */ ggml_backend_blas_device_get_description,
    /* .get_memory           = */ ggml_backend_blas_device_get_memory,
    /* .get_type             = */ ggml_backend_blas_device_get_type,
    /* .get_props            = */ ggml_backend_blas_device_get_props,
    /* .init_backend         = */ ggml_backend_blas_device_init_backend,
    /* .get_buffer_type      = */ ggml_backend_blas_device_get_buffer_type,
    /* .get_host_buffer_type = */ NULL,
    /* .buffer_from_host_ptr = */ ggml_backend_blas_device_buffer_from_host_ptr,
    /* .supports_op          = */ ggml_backend_blas_device_supports_op,
    /* .supports_buft        = */ ggml_backend_blas_device_supports_buft,
    /* .offload_op           = */ NULL,
    /* .event_new            = */ NULL,
    /* .event_free           = */ NULL,
    /* .event_synchronize    = */ NULL,
};

// backend reg interface

static const char * ggml_backend_blas_reg_get_name(ggml_backend_reg_t reg) {
    return "BLAS";

    GGML_UNUSED(reg);
}

static size_t ggml_backend_blas_reg_get_device_count(ggml_backend_reg_t reg) {
    return 1;

    GGML_UNUSED(reg);
}

static ggml_backend_dev_t ggml_backend_blas_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    GGML_ASSERT(index == 0);

    static ggml_backend_device ggml_backend_blas_device = {
        /* .iface   = */ ggml_backend_blas_device_i,
        /* .reg     = */ reg,
        /* .context = */ nullptr,
    };

    return &ggml_backend_blas_device;

    GGML_UNUSED(reg);
    GGML_UNUSED(index);
}

static void * ggml_backend_blas_get_proc_address(ggml_backend_reg_t reg, const char * name) {
    if (std::strcmp(name, "ggml_backend_set_n_threads") == 0) {
        return (void *)ggml_backend_blas_set_n_threads;
    }
    return NULL;

    GGML_UNUSED(reg);
    GGML_UNUSED(name);
}

static const struct ggml_backend_reg_i ggml_backend_blas_reg_i = {
    /* .get_name         = */ ggml_backend_blas_reg_get_name,
    /* .get_device_count = */ ggml_backend_blas_reg_get_device_count,
    /* .get_device       = */ ggml_backend_blas_reg_get_device,
    /* .get_proc_address = */ ggml_backend_blas_get_proc_address,
};

ggml_backend_reg_t ggml_backend_blas_reg(void) {
    static struct ggml_backend_reg ggml_backend_blas_reg = {
        /* .api_version = */ GGML_BACKEND_API_VERSION,
        /* .iface       = */ ggml_backend_blas_reg_i,
        /* .context     = */ NULL,
    };

    return &ggml_backend_blas_reg;
}

GGML_BACKEND_DL_IMPL(ggml_backend_blas_reg)
