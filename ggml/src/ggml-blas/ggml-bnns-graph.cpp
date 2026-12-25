#include "ggml-bnns-graph.h"
#include "ggml-backend-impl.h"
#include "ggml-impl.h"

#if defined(__APPLE__) && defined(__aarch64__) && defined(GGML_BLAS_USE_ACCELERATE)

#include <arm_neon.h>
#include <dlfcn.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

// ABI-matching structs for libBNNS.dylib BNNSGraph symbols (resolved dynamically via dlsym on macOS 14+).
struct bg_graph_t {
    void * data;
    size_t size;
};

struct bg_ctx_t {
    void * data;
    size_t size;
};

struct bg_opts_t {
    void * data;
    size_t size;
};

struct bg_arg_t {
    union {
        void * data_ptr;
    };
    size_t data_ptr_size;
};

struct bg_api_t {
    void * lib = nullptr;
    bg_opts_t  (*optsMakeDefault)(void) = nullptr;
    void       (*optsDestroy)(bg_opts_t) = nullptr;
    void       (*optsSetSingleThread)(bg_opts_t, bool) = nullptr;
    void       (*optsSetOptPref)(bg_opts_t, uint32_t) = nullptr;
    bg_graph_t (*compileFromFile)(const char *, const char *, bg_opts_t) = nullptr;
    bg_ctx_t   (*ctxMake)(bg_graph_t) = nullptr;
    void       (*ctxDestroy)(bg_ctx_t) = nullptr;
    size_t     (*getArgPos)(bg_graph_t, const char *, const char *) = nullptr;
    size_t     (*ctxGetWsSize)(bg_ctx_t, const char *) = nullptr;
    int        (*ctxSetBatch)(bg_ctx_t, const char *, uint64_t) = nullptr;
    int        (*ctxExecute)(bg_ctx_t, const char *, size_t, bg_arg_t *, size_t, char *) = nullptr;
    bool       ok = false;

    bg_api_t() {
        lib = dlopen(
            "/System/Library/Frameworks/Accelerate.framework/Versions/A/Frameworks/vecLib.framework/Versions/A/libBNNS.dylib",
            RTLD_LAZY);
        if (!lib) {
            lib = dlopen("/System/Library/Frameworks/Accelerate.framework/Frameworks/vecLib.framework/libBNNS.dylib", RTLD_LAZY);
        }
        if (!lib) {
            return;
        }
        optsMakeDefault     = (decltype(optsMakeDefault))     dlsym(lib, "BNNSGraphCompileOptionsMakeDefault");
        optsDestroy         = (decltype(optsDestroy))         dlsym(lib, "BNNSGraphCompileOptionsDestroy");
        optsSetSingleThread = (decltype(optsSetSingleThread)) dlsym(lib, "BNNSGraphCompileOptionsSetTargetSingleThread");
        optsSetOptPref      = (decltype(optsSetOptPref))      dlsym(lib, "BNNSGraphCompileOptionsSetOptimizationPreference");
        compileFromFile     = (decltype(compileFromFile))     dlsym(lib, "BNNSGraphCompileFromFile_v2");
        ctxMake             = (decltype(ctxMake))             dlsym(lib, "BNNSGraphContextMake");
        ctxDestroy          = (decltype(ctxDestroy))          dlsym(lib, "BNNSGraphContextDestroy_v2");
        getArgPos           = (decltype(getArgPos))           dlsym(lib, "BNNSGraphGetArgumentPosition");
        ctxGetWsSize        = (decltype(ctxGetWsSize))        dlsym(lib, "BNNSGraphContextGetWorkspaceSize_v2");
        ctxSetBatch         = (decltype(ctxSetBatch))         dlsym(lib, "BNNSGraphContextSetBatchSize_v2");
        ctxExecute          = (decltype(ctxExecute))          dlsym(lib, "BNNSGraphContextExecute_v2");
        ok = optsMakeDefault && optsDestroy && compileFromFile && ctxMake && ctxDestroy && getArgPos && ctxExecute;
    }
};

static std::atomic<size_t> g_last_ir_bytes{0};

static const bg_api_t & get_api() {
    static const bg_api_t api;
    return api;
}

struct bg_cfg_t {
    bool    enabled      = false;
    bool    use_fp32     = false;
    bool    use_int8     = false;
    bool    use_dynbatch = false;
    int64_t tile_m       = 256;
    size_t  max_items    = 32;
    size_t  max_bytes    = 512ULL * 1024ULL * 1024ULL;
};

static const bg_cfg_t & get_cfg() {
    static const bg_cfg_t cfg = []() {
        bg_cfg_t c;
        const char * ev = std::getenv("GGML_BLAS_BNNS_GRAPH");
        c.enabled = (ev && std::atoi(ev) != 0);
        const char * fv = std::getenv("GGML_BLAS_BNNS_GRAPH_FP32");
        c.use_fp32 = (fv && std::atoi(fv) != 0);
        const char * iv = std::getenv("GGML_BLAS_BNNS_GRAPH_INT8");
        c.use_int8 = (!c.use_fp32 && iv && std::atoi(iv) != 0);
        const char * dv = std::getenv("GGML_BLAS_BNNS_GRAPH_DYNBATCH");
        c.use_dynbatch = (dv && dv[0] != '\0') ? (std::atoi(dv) != 0) : false;
        const char * mv = std::getenv("GGML_BLAS_BNNS_GRAPH_MAX_ITEMS");
        if (mv && std::atoi(mv) > 0) {
            c.max_items = (size_t) std::atoi(mv);
        }
        return c;
    }();
    return cfg;
}

static bool bg_type_ok(enum ggml_type t) {
    return t == GGML_TYPE_F32 || t == GGML_TYPE_F16 || t == GGML_TYPE_BF16 || t == GGML_TYPE_Q8_0;
}

static uint64_t bg_sample_hash(const void * ptr, size_t nbytes) {
    const uint8_t * b = (const uint8_t *) ptr;
    uint64_t h = 14695981039346656037ULL ^ (uint64_t) nbytes;
    if (!b || nbytes < 8) {
        return h;
    }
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

static int64_t bg_bucket_m(int64_t M, int64_t tile_m) {
    if (M <= 4) return M;
    if (M >= tile_m) return tile_m;
    // Patch 0111: BNNSGraph enters an unblocked row-by-row AMX repack loop at M in [5..15]
    // (30.1x L1D miss bloat, 5.0x slower) and snaps back to 1-pass AMX at M=16.
    // Exact M=1..4 stays fast GEMV (12-46 us); M=5..16 zero-pads to 16; M>16 buckets to {32,64,128,256}.
    if (M <= 16) return std::min<int64_t>(16, tile_m);
    int64_t b = 32;
    while (b < M && b < tile_m) b <<= 1;
    return std::min(b, tile_m);
}

static void f32_to_f16_neon(const float * src, __fp16 * dst, size_t n) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const float16x4_t lo = vcvt_f16_f32(vld1q_f32(src + i + 0));
        const float16x4_t hi = vcvt_f16_f32(vld1q_f32(src + i + 4));
        vst1q_f16(dst + i, vcombine_f16(lo, hi));
    }
    for (; i < n; ++i) {
        dst[i] = (__fp16) src[i];
    }
}

static void f16_to_f32_neon(const __fp16 * src, float * dst, size_t n) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const float16x8_t v = vld1q_f16(src + i);
        vst1q_f32(dst + i + 0, vcvt_f32_f16(vget_low_f16(v)));
        vst1q_f32(dst + i + 4, vcvt_f32_f16(vget_high_f16(v)));
    }
    for (; i < n; ++i) {
        dst[i] = (float) src[i];
    }
}

// CoreML MIL BLOBFILE v2 writer (64B storage header + 64B aligned chunk headers)
struct blob_writer_t {
    std::vector<uint8_t> buf;
    uint32_t count = 0;

    blob_writer_t() {
        buf.resize(64, 0);
    }

    uint64_t add_tensor_raw(const void * data, size_t nbytes, uint32_t dtype_code /* 1=FP16, 2=FP32 */) {
        while ((buf.size() & 63u) != 0) {
            buf.push_back(0);
        }
        const uint64_t chunk_off = (uint64_t) buf.size();
        uint8_t hdr[64] = {};
        const uint32_t sentinel = 0xDEADBEEFu;
        const uint64_t sz       = (uint64_t) nbytes;
        const uint64_t data_off = chunk_off + 64u;
        std::memcpy(hdr +  0, &sentinel,   4);
        std::memcpy(hdr +  4, &dtype_code, 4);
        std::memcpy(hdr +  8, &sz,         8);
        std::memcpy(hdr + 16, &data_off,   8);
        buf.insert(buf.end(), hdr, hdr + 64);
        const uint8_t * p = (const uint8_t *) data;
        buf.insert(buf.end(), p, p + nbytes);
        count++;
        return chunk_off;
    }

    bool add_ggml_tensor(const struct ggml_tensor * t, bool fp32, uint64_t * out_off) {
        const int64_t K = t->ne[0];
        const int64_t N = t->ne[1];
        const size_t total = (size_t) N * (size_t) K;
        if (fp32) {
            if (t->type == GGML_TYPE_F32 && t->nb[1] == (size_t) K * sizeof(float)) {
                *out_off = add_tensor_raw(t->data, total * sizeof(float), 2u);
                return true;
            }
            const auto * traits = ggml_get_type_traits(t->type);
            if (!traits || !traits->to_float) return false;
            std::vector<float> tmp(total);
            for (int64_t n = 0; n < N; ++n) {
                traits->to_float((const char *) t->data + (size_t) n * t->nb[1], tmp.data() + (size_t) n * K, K);
            }
            *out_off = add_tensor_raw(tmp.data(), total * sizeof(float), 2u);
            return true;
        } else {
            if (t->type == GGML_TYPE_F16 && t->nb[1] == (size_t) K * sizeof(__fp16)) {
                *out_off = add_tensor_raw(t->data, total * sizeof(__fp16), 1u);
                return true;
            }
            std::vector<__fp16> tmp(total);
            if (t->type == GGML_TYPE_F32) {
                for (int64_t n = 0; n < N; ++n) {
                    const float * row = (const float *) ((const char *) t->data + (size_t) n * t->nb[1]);
                    f32_to_f16_neon(row, tmp.data() + (size_t) n * K, (size_t) K);
                }
            } else {
                const auto * traits = ggml_get_type_traits(t->type);
                if (!traits || !traits->to_float) return false;
                std::vector<float> row_f32((size_t) K);
                for (int64_t n = 0; n < N; ++n) {
                    traits->to_float((const char *) t->data + (size_t) n * t->nb[1], row_f32.data(), K);
                    f32_to_f16_neon(row_f32.data(), tmp.data() + (size_t) n * K, (size_t) K);
                }
            }
            *out_off = add_tensor_raw(tmp.data(), total * sizeof(__fp16), 1u);
            return true;
        }
    }

    // Quantize W[N, K] per-row symmetric to int8 [-127, 127] (dtypeCode = 4).
    // Inside MIL, constexpr_affine_dequantize multiplies by exact power-of-2 1/128 (0.0078125)
    // so dequantized FP16 weights stay strictly in [-0.992, +0.992]; output multiplies by
    // out_row_scales[n] = (amax_n / 127.0f) * 128.0f via NEON for exact per-row dynamic range!
    bool add_ggml_tensor_i8(const struct ggml_tensor * t, uint64_t * out_off, std::vector<float> & out_row_scales) {
        const int64_t K = t->ne[0];
        const int64_t N = t->ne[1];
        const size_t total = (size_t) N * (size_t) K;
        std::vector<int8_t> qbuf(total);
        out_row_scales.resize((size_t) N);
        std::vector<float> row_f32;
        const struct ggml_type_traits * traits = nullptr;
        if (t->type != GGML_TYPE_F32) {
            traits = ggml_get_type_traits(t->type);
            if (!traits || !traits->to_float) return false;
            row_f32.resize((size_t) K);
        }
        for (int64_t n = 0; n < N; ++n) {
            const float * src_row = nullptr;
            if (t->type == GGML_TYPE_F32) {
                src_row = (const float *) ((const char *) t->data + (size_t) n * t->nb[1]);
            } else {
                traits->to_float((const char *) t->data + (size_t) n * t->nb[1], row_f32.data(), K);
                src_row = row_f32.data();
            }
            float32x4_t vmax = vdupq_n_f32(0.0f);
            int64_t k = 0;
            for (; k + 4 <= K; k += 4) {
                vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(src_row + k)));
            }
            float amax = vmaxvq_f32(vmax);
            for (; k < K; ++k) {
                const float ax = std::fabs(src_row[k]);
                if (!(ax <= amax)) amax = ax; // propagates NaN
            }
            if (!std::isfinite(amax)) return false;
            const float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
            out_row_scales[(size_t) n] = (amax > 1e-12f) ? ((amax / 127.0f) * 128.0f) : 0.0f;
            int8_t * dst_row = qbuf.data() + (size_t) n * K;
            const float32x4_t vinv = vdupq_n_f32(inv);
            for (k = 0; k + 16 <= K; k += 16) {
                const int32x4_t i0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(src_row + k +  0), vinv));
                const int32x4_t i1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(src_row + k +  4), vinv));
                const int32x4_t i2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(src_row + k +  8), vinv));
                const int32x4_t i3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(src_row + k + 12), vinv));
                const int16x8_t s01 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
                const int16x8_t s23 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
                vst1q_s8(dst_row + k, vcombine_s8(vqmovn_s16(s01), vqmovn_s16(s23)));
            }
            for (; k < K; ++k) {
                const int v = (int) std::lrint(src_row[k] * inv);
                dst_row[k] = (int8_t) std::clamp(v, -127, 127);
            }
        }
        *out_off = add_tensor_raw(qbuf.data(), total, 4u); // dtypeCode 4 = INT8
        return true;
    }

    bool write_to(const std::string & path) {
        const uint32_t ver = 2u;
        std::memcpy(buf.data() + 0, &count, 4);
        std::memcpy(buf.data() + 4, &ver,   4);
        FILE * f = std::fopen(path.c_str(), "wb");
        if (!f) return false;
        const size_t wr = std::fwrite(buf.data(), 1, buf.size(), f);
        const int cl = std::fclose(f);
        return wr == buf.size() && cl == 0;
    }
};

struct bg_temp_dir_t {
    std::string root;
    std::string weights_dir;
    std::string weight_file;
    std::string mil_file;
    bool valid = false;

    bg_temp_dir_t() {
        const char * tmp = std::getenv("TMPDIR");
        std::string tmpl = (tmp && tmp[0] != '\0') ? std::string(tmp) : std::string("/tmp");
        if (!tmpl.empty() && tmpl.back() != '/') tmpl.push_back('/');
        tmpl += "ggml_bg_XXXXXX";
        std::vector<char> buf(tmpl.begin(), tmpl.end());
        buf.push_back('\0');
        char * created = mkdtemp(buf.data());
        if (!created) return;
        root        = created;
        weights_dir = root + "/weights";
        weight_file = weights_dir + "/weight.bin";
        mil_file    = root + "/model.mil";
        if (mkdir(weights_dir.c_str(), 0700) != 0) {
            rmdir(root.c_str());
            return;
        }
        valid = true;
    }

    ~bg_temp_dir_t() {
        if (!valid) return;
        unlink(mil_file.c_str());
        unlink(weight_file.c_str());
        rmdir(weights_dir.c_str());
        rmdir(root.c_str());
    }
};

struct bg_cache_key_t {
    uint8_t        kind;    // 0 = linear, 1 = swiglu
    uint8_t        fp32;
    const void *   p0;
    const void *   p1;
    const void *   p2;
    int64_t        d0;      // K (linear) or D (swiglu)
    int64_t        d1;      // N (linear) or H (swiglu)
    int64_t        M;
    uint64_t       hash;

    bool operator==(const bg_cache_key_t & o) const {
        return kind == o.kind && fp32 == o.fp32 &&
               p0 == o.p0 && p1 == o.p1 && p2 == o.p2 &&
               d0 == o.d0 && d1 == o.d1 && M == o.M && hash == o.hash;
    }
};

struct bg_cache_key_hash_t {
    size_t operator()(const bg_cache_key_t & k) const {
        uint64_t h = k.hash ^ ((uint64_t) k.kind << 60) ^ ((uint64_t) k.fp32 << 59) ^
                     (uint64_t) (uintptr_t) k.p0 ^ ((uint64_t) (uintptr_t) k.p1 << 7) ^
                     ((uint64_t) (uintptr_t) k.p2 << 13) ^
                     ((uint64_t) k.d0 << 19) ^ ((uint64_t) k.d1 << 31) ^ ((uint64_t) k.M << 43);
        h ^= h >> 33;
        h *= 0xff51afd7ed558ccdULL;
        h ^= h >> 33;
        return (size_t) h;
    }
};

struct bg_entry_t {
    bg_cache_key_t     key {};
    bg_graph_t         graph { nullptr, 0 };
    bg_ctx_t           ctx   { nullptr, 0 };
    size_t             p_in  = std::numeric_limits<size_t>::max();
    size_t             p_out = std::numeric_limits<size_t>::max();
    size_t             ws_size = 0;
    char *             ws      = nullptr;
    size_t             ir_bytes = 0;
    bool               is_dynamic = false;
    int64_t            cur_batch  = 0;
    std::vector<float> row_scales; // non-empty for per-row INT8 IR mode
    std::mutex         exec_mtx;   // Never acquire cache_mtx while holding exec_mtx!

    ~bg_entry_t() {
        const auto & api = get_api();
        if (ws) {
            std::free(ws);
            ws = nullptr;
        }
        if (ctx.data && api.ctxDestroy) {
            api.ctxDestroy(ctx);
            ctx.data = nullptr;
            ctx.size = 0;
        }
        if (graph.data) {
            std::free(graph.data);
            graph.data = nullptr;
            graph.size = 0;
        }
    }
};

static std::shared_ptr<bg_entry_t> compile_entry(
    const bg_cache_key_t & key,
    const std::string    & mil_text,
    blob_writer_t        & blob,
    bool                   single_thread,
    uint32_t               opt_pref,
    bool                   is_dynamic,
    int64_t                max_dyn_batch
) {
    const auto & api = get_api();
    if (!api.ok) return nullptr;

    bg_temp_dir_t tmp;
    if (!tmp.valid) return nullptr;
    if (!blob.write_to(tmp.weight_file)) return nullptr;

    FILE * mf = std::fopen(tmp.mil_file.c_str(), "wb");
    if (!mf) return nullptr;
    const size_t mw = std::fwrite(mil_text.data(), 1, mil_text.size(), mf);
    if (std::fclose(mf) != 0 || mw != mil_text.size()) return nullptr;

    bg_opts_t opts = api.optsMakeDefault();
    if (api.optsSetSingleThread) api.optsSetSingleThread(opts, single_thread);
    if (api.optsSetOptPref)      api.optsSetOptPref(opts, opt_pref); // 0=Performance, 1=IRSize

    bg_graph_t g = api.compileFromFile(tmp.mil_file.c_str(), nullptr, opts);
    api.optsDestroy(opts);
    if (!g.data || g.size == 0) {
        if (g.data) std::free(g.data);
        return nullptr;
    }

    auto entry = std::make_shared<bg_entry_t>();
    entry->key        = key;
    entry->graph      = g;
    entry->ir_bytes   = g.size;
    entry->is_dynamic = is_dynamic;
    entry->p_in       = api.getArgPos(g, nullptr, "x");
    entry->p_out      = api.getArgPos(g, nullptr, "out");
    if (entry->p_in >= 2 || entry->p_out >= 2 || entry->p_in == entry->p_out) {
        return nullptr;
    }

    entry->ctx = api.ctxMake(g);
    if (!entry->ctx.data) {
        return nullptr;
    }

    // For dynamic-batch [?, K] graphs, size the workspace once at max_dyn_batch (e.g. 256)
    // so subsequent BNNSGraphContextSetBatchSize_v2 calls need zero realloc and stay within LRU budget!
    if (is_dynamic) {
        if (!api.ctxSetBatch || api.ctxSetBatch(entry->ctx, nullptr, (uint64_t) max_dyn_batch) != 0) {
            return nullptr;
        }
        entry->cur_batch = max_dyn_batch;
    }

    entry->ws_size = api.ctxGetWsSize ? api.ctxGetWsSize(entry->ctx, nullptr) : 0;
    if (entry->ws_size > 0) {
        if (entry->ws_size > (512ULL << 20)) {
            return nullptr;
        }
        void * pws = nullptr;
        if (posix_memalign(&pws, 16384, entry->ws_size) != 0 || !pws) {
            return nullptr;
        }
        entry->ws = (char *) pws;
    }
    return entry;
}

struct bg_lru_cache_t {
    std::mutex mtx;
    std::list<std::shared_ptr<bg_entry_t>> lru;
    std::unordered_map<bg_cache_key_t, std::list<std::shared_ptr<bg_entry_t>>::iterator, bg_cache_key_hash_t> map;
    size_t total_bytes = 0;

    static size_t entry_bytes(const bg_entry_t & e) {
        return e.ir_bytes + e.ws_size;
    }

    static bool ptr_in_range(const void * p, uintptr_t lo, uintptr_t hi) {
        if (!p) return false;
        const uintptr_t addr = (uintptr_t) p;
        return addr >= lo && addr < hi;
    }

    static void on_host_buffer_free(const void * base, size_t size);

    bg_lru_cache_t() {
        // Ensure get_api() static is constructed before get_cache() so it outlives cache destruction.
        (void) get_api();
        ggml_backend_register_host_buffer_free_hook(&bg_lru_cache_t::on_host_buffer_free);
    }

    ~bg_lru_cache_t() {
        ggml_backend_unregister_host_buffer_free_hook(&bg_lru_cache_t::on_host_buffer_free);
    }

    void unregister_range(const void * base, size_t size) {
        if (!base || size == 0) return;
        const uintptr_t lo = (uintptr_t) base;
        const uintptr_t hi = lo + size;
        std::lock_guard<std::mutex> lock(mtx);
        for (auto it = lru.begin(); it != lru.end(); ) {
            const auto & k = (*it)->key;
            if (ptr_in_range(k.p0, lo, hi) || ptr_in_range(k.p1, lo, hi) || ptr_in_range(k.p2, lo, hi)) {
                const size_t eb = entry_bytes(**it);
                total_bytes = (total_bytes >= eb) ? (total_bytes - eb) : 0;
                map.erase(k);
                it = lru.erase(it);
            } else {
                ++it;
            }
        }
    }

    std::shared_ptr<bg_entry_t> lookup(const bg_cache_key_t & key) {
        std::lock_guard<std::mutex> lock(mtx);
        auto it = map.find(key);
        if (it == map.end()) return nullptr;
        lru.splice(lru.begin(), lru, it->second);
        return *it->second;
    }

    std::shared_ptr<bg_entry_t> insert_or_get(const bg_cache_key_t & key, std::shared_ptr<bg_entry_t> entry) {
        const auto & cfg = get_cfg();
        const size_t eb = entry_bytes(*entry);
        if (eb > cfg.max_bytes) {
            return entry; // execute uncached rather than blowing budget
        }
        std::lock_guard<std::mutex> lock(mtx);
        auto it = map.find(key);
        if (it != map.end()) {
            lru.splice(lru.begin(), lru, it->second);
            return *it->second;
        }
        while (!lru.empty() && (lru.size() >= cfg.max_items || total_bytes + eb > cfg.max_bytes)) {
            auto victim = lru.back();
            const size_t vb = entry_bytes(*victim);
            total_bytes = (total_bytes >= vb) ? (total_bytes - vb) : 0;
            map.erase(victim->key);
            lru.pop_back();
        }
        lru.push_front(entry);
        map[key] = lru.begin();
        total_bytes += eb;
        return entry;
    }
};

static bg_lru_cache_t & get_cache() {
    static bg_lru_cache_t cache;
    return cache;
}

void bg_lru_cache_t::on_host_buffer_free(const void * base, size_t size) {
    get_cache().unregister_range(base, size);
}

static bool execute_entry_chunk(
    const std::shared_ptr<bg_entry_t> & entry,
    const float * x_f32,
    float       * y_f32,
    int64_t       M_actual,
    int64_t       M_graph,
    int64_t       K,
    int64_t       N,
    bool          fp32
) {
    const auto & api = get_api();
    std::lock_guard<std::mutex> exec_lock(entry->exec_mtx);

    if (entry->is_dynamic) {
        // Patch 0111: Zero-pad M in [5..15] -> 16 even in dynamic-batch mode to bypass
        // BNNSGraph's 5.0x row-repack dead zone (M=1..4 & M>=16 stay exact).
        M_graph = (M_actual >= 5 && M_actual <= 15) ? 16 : M_actual;
        if (entry->cur_batch != M_graph) {
            if (!api.ctxSetBatch || api.ctxSetBatch(entry->ctx, nullptr, (uint64_t) M_graph) != 0) {
                return false;
            }
            const size_t req_ws = api.ctxGetWsSize ? api.ctxGetWsSize(entry->ctx, nullptr) : 0;
            if (req_ws > entry->ws_size) {
                return false;
            }
            entry->cur_batch = M_graph;
        }
    }

    const size_t x_elems_graph = (size_t) M_graph  * (size_t) K;
    const size_t x_elems_act   = (size_t) M_actual * (size_t) K;
    const size_t y_elems_graph = (size_t) M_graph  * (size_t) N;
    const size_t y_elems_act   = (size_t) M_actual * (size_t) N;

    bg_arg_t args[2] = {};
    if (fp32) {
        thread_local std::vector<float> tl_x32;
        thread_local std::vector<float> tl_y32;
        const float * x_ptr = x_f32;
        float       * y_ptr = y_f32;
        if (M_actual < M_graph) {
            tl_x32.assign(x_elems_graph, 0.0f);
            std::memcpy(tl_x32.data(), x_f32, x_elems_act * sizeof(float));
            tl_y32.resize(y_elems_graph);
            x_ptr = tl_x32.data();
            y_ptr = tl_y32.data();
        }
        args[entry->p_in]  = { { (void *) x_ptr }, x_elems_graph * sizeof(float) };
        args[entry->p_out] = { { (void *) y_ptr }, y_elems_graph * sizeof(float) };
        const int rc = api.ctxExecute(entry->ctx, nullptr, 2, args, entry->ws ? entry->ws_size : 0, entry->ws);
        if (rc != 0) return false;
        if (M_actual < M_graph) {
            std::memcpy(y_f32, tl_y32.data(), y_elems_act * sizeof(float));
        }
        return true;
    } else {
        thread_local std::vector<__fp16> tl_x16;
        thread_local std::vector<__fp16> tl_y16;
        tl_x16.resize(x_elems_graph);
        tl_y16.resize(y_elems_graph);
        f32_to_f16_neon(x_f32, tl_x16.data(), x_elems_act);
        if (M_actual < M_graph) {
            std::memset(tl_x16.data() + x_elems_act, 0, (x_elems_graph - x_elems_act) * sizeof(__fp16));
        }
        args[entry->p_in]  = { { (void *) tl_x16.data() }, x_elems_graph * sizeof(__fp16) };
        args[entry->p_out] = { { (void *) tl_y16.data() }, y_elems_graph * sizeof(__fp16) };
        const int rc = api.ctxExecute(entry->ctx, nullptr, 2, args, entry->ws ? entry->ws_size : 0, entry->ws);
        if (rc != 0) return false;
        f16_to_f32_neon(tl_y16.data(), y_f32, y_elems_act);
        if (!entry->row_scales.empty()) {
            const float * rs = entry->row_scales.data();
            for (int64_t m = 0; m < M_actual; ++m) {
                float * yr = y_f32 + (size_t) m * N;
                int64_t n = 0;
                for (; n + 4 <= N; n += 4) {
                    vst1q_f32(yr + n, vmulq_f32(vld1q_f32(yr + n), vld1q_f32(rs + n)));
                }
                for (; n < N; ++n) {
                    yr[n] *= rs[n];
                }
            }
        }
        // Guard against FP16 overflow/NaN so caller transparently falls back to FP32 cblas_sgemm
        for (size_t i = 0; i < y_elems_act; ++i) {
            if (!std::isfinite(y_f32[i])) return false;
        }
        return true;
    }
}

} // namespace

bool ggml_bnns_graph_available(void) {
    return get_api().ok;
}

bool ggml_bnns_graph_enabled(void) {
    return get_cfg().enabled && get_api().ok;
}

size_t ggml_bnns_graph_last_ir_bytes(void) {
    return g_last_ir_bytes.load(std::memory_order_relaxed);
}

bool ggml_bnns_graph_eligible(const struct ggml_tensor * op) {
    if (!ggml_bnns_graph_enabled() || !op || op->op != GGML_OP_MUL_MAT || !op->src[0] || !op->src[1]) {
        return false;
    }
    const auto * s0 = op->src[0];
    const auto * s1 = op->src[1];
    if (op->type != GGML_TYPE_F32 || s1->type != GGML_TYPE_F32) return false;
    if (!bg_type_ok(s0->type)) return false;
    if (s0->op != GGML_OP_NONE || (s0->flags & (GGML_TENSOR_FLAG_COMPUTE | GGML_TENSOR_FLAG_INPUT)) != 0 || s0->view_src != nullptr) {
        return false;
    }
    if (s0->buffer && ggml_backend_buffer_get_usage(s0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        return false;
    }
    if (s0->ne[2] != 1 || s0->ne[3] != 1 || s1->ne[2] != 1 || s1->ne[3] != 1) return false;
    if (s0->ne[0] < 512 || s0->ne[1] < 512) return false;
    // Patch 0111: All M >= 1 unlocked (M=1..4 fast GEMV, M=5..15 zero-padded -> 16 bypassing
    // the 5.0x row-repack dead zone, M>=16 fast blocked AMX).
    if (s1->ne[1] < 1) return false;
    if (!ggml_is_contiguous(s0) || !ggml_is_contiguous(s1)) return false;
    if (s1->nb[1] != (size_t) s1->ne[0] * sizeof(float) || op->nb[1] != (size_t) s0->ne[1] * sizeof(float)) {
        return false;
    }
    return true;
}

bool ggml_bnns_graph_mul_mat_f32(
    const struct ggml_tensor * src0,
    const float              * x_f32,
    float                    * y_f32,
    int64_t                    M
) {
    if (!ggml_bnns_graph_enabled() || !src0 || !x_f32 || !y_f32 || M < 1) return false;
    if (!bg_type_ok(src0->type) || !ggml_is_contiguous(src0) || src0->ne[2] != 1 || src0->ne[3] != 1) return false;

    const auto & cfg = get_cfg();
    const auto & api = get_api();
    const int64_t K = src0->ne[0];
    const int64_t N = src0->ne[1];
    if (K < 512 || N < 512) return false;

    // M==1 uses a dedicated static single-threaded IR (13 us); M>=2 uses ONE single [?, K] dynamic-batch
    // IR via BNNSGraphContextSetBatchSize_v2 (2-5 us switch, zero recompile) when available!
    const bool use_dyn = (M >= 2 && cfg.use_dynbatch && api.ctxSetBatch != nullptr);
    const int64_t M_key = use_dyn ? 0 : bg_bucket_m(M, cfg.tile_m);
    const uint8_t prec_tag = cfg.use_fp32 ? 1u : (cfg.use_int8 ? 2u : 0u);
    const uint64_t h = bg_sample_hash(src0->data, ggml_nbytes(src0)) ^ ((uint64_t) src0->type << 52);
    const bg_cache_key_t key { 0u, prec_tag, src0->data, nullptr, nullptr, K, N, M_key, h };

    auto entry = get_cache().lookup(key);
    if (!entry) {
        blob_writer_t blob;
        uint64_t w_off = 0;
        std::vector<float> row_scales;
        if (cfg.use_int8) {
            if (!blob.add_ggml_tensor_i8(src0, &w_off, row_scales)) return false;
        } else {
            if (!blob.add_ggml_tensor(src0, cfg.use_fp32, &w_off)) return false;
        }

        const char * dt = cfg.use_fp32 ? "fp32" : "fp16";
        char m_dim[32];
        if (use_dyn) {
            std::snprintf(m_dim, sizeof(m_dim), "?");
        } else {
            std::snprintf(m_dim, sizeof(m_dim), "%lld", (long long) M_key);
        }

        char mil_buf[1400];
        int len = 0;
        if (cfg.use_int8) {
            // Compressed INT8 IR (2.0x smaller RAM via constexpr_affine_dequantize + OptPref=IRSize(1))
            len = std::snprintf(
                mil_buf, sizeof(mil_buf),
                "program(1.3)\n"
                "[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}})]\n"
                "{\n"
                "    func main<ios16>(tensor<fp16, [%s, %lld]> x) {\n"
                "        tensor<fp16, [%lld, %lld]> w = constexpr_affine_dequantize()[name=string(\"dq\"), axis=int32(0), quantized_data=tensor<int8, [%lld, %lld]>(BLOBFILE(path=string(\"@model_path/weights/weight.bin\"), offset=uint64(%llu))), scale=fp16(0.0078125), zero_point=int8(0)];\n"
                "        bool tx = const()[name=string(\"tx\"), val=bool(false)];\n"
                "        bool ty = const()[name=string(\"ty\"), val=bool(true)];\n"
                "        tensor<fp16, [%s, %lld]> out = matmul(transpose_x=tx, transpose_y=ty, x=x, y=w)[name=string(\"mm0\")];\n"
                "    } -> (out);\n"
                "}\n",
                m_dim, (long long) K,
                (long long) N, (long long) K,
                (long long) N, (long long) K, (unsigned long long) w_off,
                m_dim, (long long) N);
        } else {
            len = std::snprintf(
                mil_buf, sizeof(mil_buf),
                "program(1.3)\n"
                "[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}})]\n"
                "{\n"
                "    func main<ios16>(tensor<%s, [%s, %lld]> x) {\n"
                "        tensor<%s, [%lld, %lld]> w = const()[name=string(\"w\"), val=tensor<%s, [%lld, %lld]>(BLOBFILE(path=string(\"@model_path/weights/weight.bin\"), offset=uint64(%llu)))];\n"
                "        bool tx = const()[name=string(\"tx\"), val=bool(false)];\n"
                "        bool ty = const()[name=string(\"ty\"), val=bool(true)];\n"
                "        tensor<%s, [%s, %lld]> out = matmul(transpose_x=tx, transpose_y=ty, x=x, y=w)[name=string(\"mm0\")];\n"
                "    } -> (out);\n"
                "}\n",
                dt, m_dim, (long long) K,
                dt, (long long) N, (long long) K,
                dt, (long long) N, (long long) K, (unsigned long long) w_off,
                dt, m_dim, (long long) N);
        }
        if (len <= 0 || (size_t) len >= sizeof(mil_buf)) return false;

        const uint32_t opt_pref = cfg.use_int8 ? 1u : 0u; // 1=IRSize keeps INT8 compressed (4.02 MiB for 2048x2048!)
        auto compiled = compile_entry(key, std::string(mil_buf, (size_t) len), blob, !use_dyn && M_key == 1,
                                      opt_pref, use_dyn, cfg.tile_m);
        if (!compiled) return false;
        compiled->row_scales = std::move(row_scales);
        entry = get_cache().insert_or_get(key, std::move(compiled));
    }

    g_last_ir_bytes.store(entry->ir_bytes, std::memory_order_relaxed);
    const int64_t step_m = use_dyn ? cfg.tile_m : M_key;
    for (int64_t m0 = 0; m0 < M; m0 += step_m) {
        const int64_t chunk = std::min(step_m, M - m0);
        if (!execute_entry_chunk(entry, x_f32 + (size_t) m0 * K, y_f32 + (size_t) m0 * N,
                                 chunk, step_m, K, N, cfg.use_fp32)) {
            return false;
        }
    }
    return true;
}

bool ggml_bnns_graph_swiglu_f32(
    const struct ggml_tensor * w_gate,
    const struct ggml_tensor * w_up,
    const struct ggml_tensor * w_down,
    const float              * x_f32,
    float                    * y_f32,
    int64_t                    M
) {
    if (!ggml_bnns_graph_enabled() || !w_gate || !w_up || !w_down || !x_f32 || !y_f32 || M < 1) {
        return false;
    }
    if (!bg_type_ok(w_gate->type) || !bg_type_ok(w_up->type) || !bg_type_ok(w_down->type)) {
        return false;
    }
    if (!ggml_is_contiguous(w_gate) || !ggml_is_contiguous(w_up) || !ggml_is_contiguous(w_down) ||
        w_gate->ne[2] != 1 || w_gate->ne[3] != 1 ||
        w_up->ne[2]   != 1 || w_up->ne[3]   != 1 ||
        w_down->ne[2] != 1 || w_down->ne[3] != 1) {
        return false;
    }
    const int64_t D = w_gate->ne[0];
    const int64_t H = w_gate->ne[1];
    if (w_up->ne[0] != D || w_up->ne[1] != H || w_down->ne[0] != H || w_down->ne[1] != D) {
        return false;
    }
    if (D < 256 || H < 256) return false;

    const auto & cfg = get_cfg();
    const auto & api = get_api();
    const bool use_dyn = (M >= 2 && cfg.use_dynbatch && api.ctxSetBatch != nullptr);
    const int64_t M_key = use_dyn ? 0 : bg_bucket_m(M, cfg.tile_m);
    const uint64_t type_mix = ((uint64_t) w_gate->type << 48) ^ ((uint64_t) w_up->type << 54) ^ ((uint64_t) w_down->type << 59);
    const uint64_t h = bg_sample_hash(w_gate->data, ggml_nbytes(w_gate)) ^
                       (bg_sample_hash(w_up->data, ggml_nbytes(w_up)) << 1) ^
                       (bg_sample_hash(w_down->data, ggml_nbytes(w_down)) << 2) ^
                       type_mix;
    const bg_cache_key_t key { 1u, (uint8_t) (cfg.use_fp32 ? 1u : 0u), w_gate->data, w_up->data, w_down->data, D, H, M_key, h };

    auto entry = get_cache().lookup(key);
    if (!entry) {
        blob_writer_t blob;
        uint64_t off_g = 0, off_u = 0, off_d = 0;
        if (!blob.add_ggml_tensor(w_gate, cfg.use_fp32, &off_g) ||
            !blob.add_ggml_tensor(w_up,   cfg.use_fp32, &off_u) ||
            !blob.add_ggml_tensor(w_down, cfg.use_fp32, &off_d)) {
            return false;
        }

        const char * dt = cfg.use_fp32 ? "fp32" : "fp16";
        char m_dim[32];
        if (use_dyn) {
            std::snprintf(m_dim, sizeof(m_dim), "?");
        } else {
            std::snprintf(m_dim, sizeof(m_dim), "%lld", (long long) M_key);
        }
        char mil_buf[2048];
        const int len = std::snprintf(
            mil_buf, sizeof(mil_buf),
            "program(1.3)\n"
            "[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}})]\n"
            "{\n"
            "    func main<ios16>(tensor<%s, [%s, %lld]> x) {\n"
            "        tensor<%s, [%lld, %lld]> wg = const()[name=string(\"wg\"), val=tensor<%s, [%lld, %lld]>(BLOBFILE(path=string(\"@model_path/weights/weight.bin\"), offset=uint64(%llu)))];\n"
            "        tensor<%s, [%lld, %lld]> wu = const()[name=string(\"wu\"), val=tensor<%s, [%lld, %lld]>(BLOBFILE(path=string(\"@model_path/weights/weight.bin\"), offset=uint64(%llu)))];\n"
            "        tensor<%s, [%lld, %lld]> wd = const()[name=string(\"wd\"), val=tensor<%s, [%lld, %lld]>(BLOBFILE(path=string(\"@model_path/weights/weight.bin\"), offset=uint64(%llu)))];\n"
            "        bool f = const()[name=string(\"f\"), val=bool(false)];\n"
            "        bool t = const()[name=string(\"t\"), val=bool(true)];\n"
            "        tensor<%s, [%s, %lld]> g = matmul(transpose_x=f, transpose_y=t, x=x, y=wg)[name=string(\"mm_g\")];\n"
            "        tensor<%s, [%s, %lld]> u = matmul(transpose_x=f, transpose_y=t, x=x, y=wu)[name=string(\"mm_u\")];\n"
            "        tensor<%s, [%s, %lld]> sg = silu(x=g)[name=string(\"silu_g\")];\n"
            "        tensor<%s, [%s, %lld]> h = mul(x=sg, y=u)[name=string(\"mul_gu\")];\n"
            "        tensor<%s, [%s, %lld]> out = matmul(transpose_x=f, transpose_y=t, x=h, y=wd)[name=string(\"mm_d\")];\n"
            "    } -> (out);\n"
            "}\n",
            dt, m_dim, (long long) D,
            dt, (long long) H, (long long) D, dt, (long long) H, (long long) D, (unsigned long long) off_g,
            dt, (long long) H, (long long) D, dt, (long long) H, (long long) D, (unsigned long long) off_u,
            dt, (long long) D, (long long) H, dt, (long long) D, (long long) H, (unsigned long long) off_d,
            dt, m_dim, (long long) H,
            dt, m_dim, (long long) H,
            dt, m_dim, (long long) H,
            dt, m_dim, (long long) H,
            dt, m_dim, (long long) D);
        if (len <= 0 || (size_t) len >= sizeof(mil_buf)) return false;

        auto compiled = compile_entry(key, std::string(mil_buf, (size_t) len), blob, !use_dyn && M_key == 1,
                                      0u, use_dyn, cfg.tile_m);
        if (!compiled) return false;
        entry = get_cache().insert_or_get(key, std::move(compiled));
    }

    g_last_ir_bytes.store(entry->ir_bytes, std::memory_order_relaxed);
    const int64_t step_m = use_dyn ? cfg.tile_m : M_key;
    for (int64_t m0 = 0; m0 < M; m0 += step_m) {
        const int64_t chunk = std::min(step_m, M - m0);
        if (!execute_entry_chunk(entry, x_f32 + (size_t) m0 * D, y_f32 + (size_t) m0 * D,
                                 chunk, step_m, D, D, cfg.use_fp32)) {
            return false;
        }
    }
    return true;
}

#else

bool ggml_bnns_graph_available(void) { return false; }
bool ggml_bnns_graph_enabled(void) { return false; }
bool ggml_bnns_graph_eligible(const struct ggml_tensor *) { return false; }
size_t ggml_bnns_graph_last_ir_bytes(void) { return 0; }
bool ggml_bnns_graph_mul_mat_f32(const struct ggml_tensor *, const float *, float *, int64_t) { return false; }
bool ggml_bnns_graph_swiglu_f32(const struct ggml_tensor *, const struct ggml_tensor *, const struct ggml_tensor *, const float *, float *, int64_t) { return false; }

#endif
