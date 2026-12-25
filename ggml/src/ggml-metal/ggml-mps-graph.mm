#include "ggml-mps-graph.h"
#include "ggml-backend-impl.h"
#include "ggml-impl.h"

#if defined(__APPLE__) && defined(__aarch64__) && defined(GGML_METAL_HAS_MPSGRAPH)

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include <arm_neon.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <list>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace {

struct mg_cfg_t {
    bool    enabled      = false;
    uint8_t steer_mode   = 0;    // 0 = auto (>=6.0 GFLOP -> H15 ANE), 1 = PowerEfficiency force-ANE, 2 = OptLevel0 GPU-only
    bool    use_2t       = true; // 2-lane concurrent 512-row H15 ANE tiling when M > 512
    int64_t min_m        = 128;  // Cost-model trigger is ~6.0 GFLOP (M=128 on 2048x4096, M=480 on 1024x2048)
    double  min_gflops   = 6.0;
    size_t  max_items    = 32;
    size_t  max_bytes    = 512ULL * 1024ULL * 1024ULL;
};

static const mg_cfg_t & get_cfg() {
    static const mg_cfg_t cfg = []() {
        mg_cfg_t c;
        const char * ev = std::getenv("GGML_METAL_MPSGRAPH_ANE");
        const char * shexp = std::getenv("GGML_ANE_SHEXP");
        const bool shexp_on = (shexp && std::atoi(shexp) > 0);
        // Never contend with explicit private H15 ANE shared-expert offload
        c.enabled = (!shexp_on && ev && std::atoi(ev) != 0);
        const char * force_ane = std::getenv("GGML_METAL_MPSGRAPH_ANE_FORCE");
        const char * gpu_only  = std::getenv("GGML_METAL_MPSGRAPH_GPU_ONLY");
        if (gpu_only && std::atoi(gpu_only) != 0) {
            c.steer_mode = 2;
        } else if (force_ane && std::atoi(force_ane) != 0) {
            c.steer_mode = 1;
            c.min_m      = 64;
            c.min_gflops = 0.0;
        }
        const char * t2 = std::getenv("GGML_METAL_MPSGRAPH_2T");
        if (t2 && t2[0] != '\0') {
            c.use_2t = (std::atoi(t2) != 0);
        }
        const char * mm = std::getenv("GGML_METAL_MPSGRAPH_ANE_MIN_M");
        if (mm && std::atoi(mm) > 0) {
            c.min_m = std::atoi(mm);
        }
        const char * gf = std::getenv("GGML_METAL_MPSGRAPH_ANE_MIN_GFLOP");
        if (gf && gf[0] != '\0') {
            const double v = std::atof(gf);
            if (v >= 0.0) c.min_gflops = v;
        }
        return c;
    }();
    return cfg;
}

static bool mg_weight_ok(const struct ggml_tensor * t) {
    if (!t || !t->data) return false;
    if (t->op != GGML_OP_NONE || (t->flags & (GGML_TENSOR_FLAG_COMPUTE | GGML_TENSOR_FLAG_INPUT)) != 0 || t->view_src != nullptr) {
        return false;
    }
    if (t->buffer && ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        return false;
    }
    if (!ggml_is_contiguous(t) || t->ne[2] != 1 || t->ne[3] != 1) return false;
    if (t->type != GGML_TYPE_F32 && ggml_get_type_traits(t->type)->to_float == nullptr) return false;
    return true;
}

static uint64_t mg_sample_hash(const void * ptr, size_t nbytes) {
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

// Convert ggml weight W[rows=N, cols=K] (ne[0]=K, ne[1]=N) into transposed FP16 [K, N]
// so MPSGraph matmul(X[M,K], W_T[K,N]) needs zero runtime transpose ops!
static bool pack_weight_transposed_f16(const struct ggml_tensor * t, std::vector<__fp16> & out) {
    const int64_t K = t->ne[0];
    const int64_t N = t->ne[1];
    out.resize((size_t) K * (size_t) N);
    std::vector<float> row_f32;
    const struct ggml_type_traits * traits = nullptr;
    if (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_F16) {
        traits = ggml_get_type_traits(t->type);
        if (!traits || !traits->to_float) return false;
        row_f32.resize((size_t) K);
    }
    for (int64_t n = 0; n < N; ++n) {
        const char * rptr = (const char *) t->data + (size_t) n * t->nb[1];
        if (t->type == GGML_TYPE_F16) {
            const __fp16 * s = (const __fp16 *) rptr;
            for (int64_t k = 0; k < K; ++k) {
                out[(size_t) k * (size_t) N + (size_t) n] = s[k];
            }
        } else if (t->type == GGML_TYPE_F32) {
            const float * s = (const float *) rptr;
            for (int64_t k = 0; k < K; ++k) {
                out[(size_t) k * (size_t) N + (size_t) n] = (__fp16) s[k];
            }
        } else {
            traits->to_float(rptr, row_f32.data(), K);
            for (int64_t k = 0; k < K; ++k) {
                out[(size_t) k * (size_t) N + (size_t) n] = (__fp16) row_f32[(size_t) k];
            }
        }
    }
    return true;
}

struct mg_cache_key_t {
    const void * dev;
    const void * wg;
    const void * wu;
    const void * wd;
    int64_t      D;
    int64_t      H;
    int64_t      M;
    uint8_t      steer;
    uint64_t     hash;

    bool operator==(const mg_cache_key_t & o) const {
        return dev == o.dev && wg == o.wg && wu == o.wu && wd == o.wd &&
               D == o.D && H == o.H && M == o.M && steer == o.steer && hash == o.hash;
    }
};

struct mg_cache_key_hash_t {
    size_t operator()(const mg_cache_key_t & k) const {
        uint64_t h = k.hash ^ ((uint64_t) k.steer << 61) ^ (uint64_t) (uintptr_t) k.dev ^
                     ((uint64_t) (uintptr_t) k.wg << 5) ^ ((uint64_t) (uintptr_t) k.wu << 11) ^
                     ((uint64_t) (uintptr_t) k.wd << 17) ^
                     ((uint64_t) k.D << 23) ^ ((uint64_t) k.H << 35) ^ ((uint64_t) k.M << 47);
        h ^= h >> 33;
        h *= 0xff51afd7ed558ccdULL;
        h ^= h >> 33;
        return (size_t) h;
    }
};

struct mg_lane_t {
    MPSGraphExecutable  * exe   = nil;
    id<MTLCommandQueue>   queue = nil;
    id<MTLBuffer>         buf_x = nil;
    id<MTLBuffer>         buf_o = nil;
    MPSGraphTensorData  * td_x  = nil;
    MPSGraphTensorData  * td_o  = nil;
};

struct mg_entry_t {
    mg_cache_key_t        key {};
    mg_lane_t             lanes[2];
    bool                  has_lane2 = false;
    size_t                est_bytes = 0;
    std::mutex            exec_mtx;
};

static MPSGraphExecutable * compile_swiglu_exe(
    id<MTLDevice> dev,
    NSData * nsWg,
    NSData * nsWu,
    NSData * nsWd,
    int64_t  tile_m,
    int64_t  D,
    int64_t  H,
    uint8_t  steer_mode
) API_AVAILABLE(macos(12.0), ios(15.0)) {
    MPSGraph * mg = [[MPSGraph alloc] init];
    MPSGraphTensor * tX  = [mg placeholderWithShape:@[@(tile_m), @(D)] dataType:MPSDataTypeFloat16 name:@"x"];
    MPSGraphTensor * tWg = [mg constantWithData:nsWg shape:@[@(D), @(H)] dataType:MPSDataTypeFloat16];
    MPSGraphTensor * tWu = [mg constantWithData:nsWu shape:@[@(D), @(H)] dataType:MPSDataTypeFloat16];
    MPSGraphTensor * tWd = [mg constantWithData:nsWd shape:@[@(H), @(D)] dataType:MPSDataTypeFloat16];
    MPSGraphTensor * tG  = [mg matrixMultiplicationWithPrimaryTensor:tX secondaryTensor:tWg name:@"g"];
    MPSGraphTensor * tU  = [mg matrixMultiplicationWithPrimaryTensor:tX secondaryTensor:tWu name:@"u"];
    MPSGraphTensor * tA  = [mg multiplicationWithPrimaryTensor:tG
                                               secondaryTensor:[mg sigmoidWithTensor:tG name:@"sig"]
                                                          name:@"silu"];
    MPSGraphTensor * tH  = [mg multiplicationWithPrimaryTensor:tA secondaryTensor:tU name:@"mul"];
    MPSGraphTensor * tO  = [mg matrixMultiplicationWithPrimaryTensor:tH secondaryTensor:tWd name:@"out"];

    MPSGraphDevice * mgDev = [MPSGraphDevice deviceWithMTLDevice:dev];
    MPSGraphShapedType * xType = [[MPSGraphShapedType alloc] initWithShape:@[@(tile_m), @(D)] dataType:MPSDataTypeFloat16];

    MPSGraphCompilationDescriptor * compDesc = nil;
    if (steer_mode == 1) {
        if (@available(macOS 13.0, iOS 16.0, *)) {
            compDesc = [[MPSGraphCompilationDescriptor alloc] init];
            #pragma clang diagnostic push
            #pragma clang diagnostic ignored "-Wdeprecated-declarations"
            compDesc.optimizationProfile = MPSGraphOptimizationProfilePowerEfficiency;
            #pragma clang diagnostic pop
        }
    } else if (steer_mode == 2) {
        compDesc = [[MPSGraphCompilationDescriptor alloc] init];
        compDesc.optimizationLevel = MPSGraphOptimizationLevel0;
    }

    return [mg compileWithDevice:mgDev
                           feeds:@{ tX: xType }
                   targetTensors:@[tO]
                targetOperations:nil
           compilationDescriptor:compDesc];
}

static bool init_mg_lane(
    mg_lane_t & lane,
    id<MTLDevice> dev,
    id<MTLCommandQueue> opt_queue,
    NSData * nsWg,
    NSData * nsWu,
    NSData * nsWd,
    int64_t  tile_m,
    int64_t  D,
    int64_t  H,
    uint8_t  steer_mode
) API_AVAILABLE(macos(12.0), ios(15.0)) {
    MPSGraphExecutable * exe = compile_swiglu_exe(dev, nsWg, nsWu, nsWd, tile_m, D, H, steer_mode);
    if (!exe) return false;
    id<MTLCommandQueue> q = opt_queue ? opt_queue : [dev newCommandQueue];
    if (!q) return false;
    const size_t io_bytes = (size_t) tile_m * (size_t) D * sizeof(__fp16);
    id<MTLBuffer> bX = [dev newBufferWithLength:io_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> bO = [dev newBufferWithLength:io_bytes options:MTLResourceStorageModeShared];
    if (!bX || !bO) return false;
    MPSGraphTensorData * tdX = [[MPSGraphTensorData alloc] initWithMTLBuffer:bX shape:@[@(tile_m), @(D)] dataType:MPSDataTypeFloat16];
    MPSGraphTensorData * tdO = [[MPSGraphTensorData alloc] initWithMTLBuffer:bO shape:@[@(tile_m), @(D)] dataType:MPSDataTypeFloat16];
    if (!tdX || !tdO) return false;
    lane.exe   = exe;
    lane.queue = q;
    lane.buf_x = bX;
    lane.buf_o = bO;
    lane.td_x  = tdX;
    lane.td_o  = tdO;
    return true;
}

static bool run_mg_tile(
    const mg_lane_t & lane,
    id<MTLCommandQueue> fallback_q,
    const float * x_src,
    float       * y_dst,
    int64_t       cur_m,
    int64_t       tile_m,
    int64_t       D
) API_AVAILABLE(macos(12.0), ios(15.0)) {
    @autoreleasepool {
        __fp16 * dst_x = (__fp16 *) lane.buf_x.contents;
        const __fp16 * src_o = (const __fp16 *) lane.buf_o.contents;
        const size_t cur_elems = (size_t) cur_m * (size_t) D;
        f32_to_f16_neon(x_src, dst_x, cur_elems);
        if (cur_m < tile_m) {
            std::memset(dst_x + cur_elems, 0, (size_t) (tile_m - cur_m) * (size_t) D * sizeof(__fp16));
        }
        [lane.exe runWithMTLCommandQueue:(lane.queue ? lane.queue : fallback_q)
                             inputsArray:@[lane.td_x]
                            resultsArray:@[lane.td_o]
                     executionDescriptor:nil];
        f16_to_f32_neon(src_o, y_dst, cur_elems);
        for (size_t i = 0; i < cur_elems; ++i) {
            if (!std::isfinite(y_dst[i])) return false;
        }
        return true;
    }
}

struct mg_lru_cache_t {
    std::mutex mtx;
    std::list<std::shared_ptr<mg_entry_t>> lru;
    std::unordered_map<mg_cache_key_t, std::list<std::shared_ptr<mg_entry_t>>::iterator, mg_cache_key_hash_t> map;
    size_t total_bytes = 0;

    static bool ptr_in_range(const void * p, uintptr_t lo, uintptr_t hi) {
        if (!p) return false;
        const uintptr_t addr = (uintptr_t) p;
        return addr >= lo && addr < hi;
    }

    static void on_host_buffer_free(const void * base, size_t size);

    mg_lru_cache_t() {
        ggml_backend_register_host_buffer_free_hook(&mg_lru_cache_t::on_host_buffer_free);
    }

    ~mg_lru_cache_t() {
        ggml_backend_unregister_host_buffer_free_hook(&mg_lru_cache_t::on_host_buffer_free);
    }

    void unregister_range(const void * base, size_t size) {
        if (!base || size == 0) return;
        const uintptr_t lo = (uintptr_t) base;
        const uintptr_t hi = lo + size;
        std::lock_guard<std::mutex> lock(mtx);
        for (auto it = lru.begin(); it != lru.end(); ) {
            const auto & k = (*it)->key;
            if (ptr_in_range(k.wg, lo, hi) || ptr_in_range(k.wu, lo, hi) || ptr_in_range(k.wd, lo, hi)) {
                const size_t eb = (*it)->est_bytes;
                total_bytes = (total_bytes >= eb) ? (total_bytes - eb) : 0;
                map.erase(k);
                it = lru.erase(it);
            } else {
                ++it;
            }
        }
    }

    std::shared_ptr<mg_entry_t> lookup(const mg_cache_key_t & key) {
        std::lock_guard<std::mutex> lock(mtx);
        auto it = map.find(key);
        if (it == map.end()) return nullptr;
        lru.splice(lru.begin(), lru, it->second);
        return *it->second;
    }

    std::shared_ptr<mg_entry_t> insert_or_get(const mg_cache_key_t & key, std::shared_ptr<mg_entry_t> entry) {
        const auto & cfg = get_cfg();
        if (entry->est_bytes > cfg.max_bytes) {
            return entry;
        }
        std::lock_guard<std::mutex> lock(mtx);
        auto it = map.find(key);
        if (it != map.end()) {
            lru.splice(lru.begin(), lru, it->second);
            return *it->second;
        }
        while (!lru.empty() && (lru.size() >= cfg.max_items || total_bytes + entry->est_bytes > cfg.max_bytes)) {
            auto victim = lru.back();
            total_bytes = (total_bytes >= victim->est_bytes) ? (total_bytes - victim->est_bytes) : 0;
            map.erase(victim->key);
            lru.pop_back();
        }
        lru.push_front(entry);
        map[key] = lru.begin();
        total_bytes += entry->est_bytes;
        return entry;
    }

    void account_extra_bytes(const std::shared_ptr<mg_entry_t> & entry, size_t extra) {
        std::lock_guard<std::mutex> lock(mtx);
        auto it = map.find(entry->key);
        if (it != map.end() && *it->second == entry) {
            entry->est_bytes += extra;
            total_bytes += extra;
        }
    }
};

static mg_lru_cache_t & get_cache() {
    // Intentional immortal singleton: Apple's MetalPerformanceShadersGraph tears down its own
    // static C++ mutexes during __cxa_finalize_ranges; destroying cached MPSGraphExecutables
    // from a static destructor after that causes std::system_error (EINVAL) on process exit.
    // Runtime entries are still reclaimed deterministically via LRU eviction and host-buffer-free hooks.
    static auto * cache = new mg_lru_cache_t();
    return *cache;
}

void mg_lru_cache_t::on_host_buffer_free(const void * base, size_t size) {
    get_cache().unregister_range(base, size);
}

} // namespace

bool ggml_mps_graph_ane_enabled(void) {
    if (@available(macOS 12.0, iOS 15.0, *)) {
        return get_cfg().enabled;
    }
    return false;
}

bool ggml_mps_graph_swiglu_eligible(
    const struct ggml_tensor * w_gate,
    const struct ggml_tensor * w_up,
    const struct ggml_tensor * w_down,
    int64_t                    M
) {
    if (!ggml_mps_graph_ane_enabled() || !w_gate || !w_up || !w_down) return false;
    if (!mg_weight_ok(w_gate) || !mg_weight_ok(w_up) || !mg_weight_ok(w_down)) return false;

    const int64_t D = w_gate->ne[0];
    const int64_t H = w_gate->ne[1];
    if (w_up->ne[0] != D || w_up->ne[1] != H || w_down->ne[0] != H || w_down->ne[1] != D) {
        return false;
    }
    if (D < 512 || H < 512 || D > 65536 || H > 65536 || M > 65536) return false;

    const auto & cfg = get_cfg();
    if (M < cfg.min_m) return false;
    const double gflops = 6.0 * (double) M * (double) D * (double) H * 1e-9;
    return gflops >= cfg.min_gflops;
}

bool ggml_mps_graph_swiglu_f32(
    void                     * mtl_device_raw,
    void                     * mtl_queue_raw,
    const struct ggml_tensor * w_gate,
    const struct ggml_tensor * w_up,
    const struct ggml_tensor * w_down,
    const float              * x_f32,
    float                    * y_f32,
    int64_t                    M
) {
    if (!mtl_device_raw || !mtl_queue_raw || !x_f32 || !y_f32) return false;
    if (!ggml_mps_graph_swiglu_eligible(w_gate, w_up, w_down, M)) return false;

    if (@available(macOS 12.0, iOS 15.0, *)) {
        @autoreleasepool {
            id<MTLDevice> dev = (__bridge id<MTLDevice>) mtl_device_raw;
            id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>) mtl_queue_raw;
            const auto & cfg = get_cfg();
            const int64_t D = w_gate->ne[0];
            const int64_t H = w_gate->ne[1];
            // Tile M > 512 into 512-row H15 ANE SRAM sweet-spot chunks:
            // reuses ONE compiled M=512 MPSGraphExecutable (or 2 concurrent lanes when use_2t && M > 512)
            // for arbitrary prefill lengths (0 ms recompile + 2T pushes H15 ANE toward 10-12 TFLOPS!).
            const int64_t tile_m = (M > 512) ? 512 : M;
            const bool want_2t = (cfg.use_2t && M > tile_m);

            const uint64_t type_mix = ((uint64_t) w_gate->type << 48) ^
                                      ((uint64_t) w_up->type   << 54) ^
                                      ((uint64_t) w_down->type << 59);
            const uint64_t h = mg_sample_hash(w_gate->data, ggml_nbytes(w_gate)) ^
                               (mg_sample_hash(w_up->data,   ggml_nbytes(w_up))   << 1) ^
                               (mg_sample_hash(w_down->data, ggml_nbytes(w_down)) << 2) ^
                               type_mix;
            const mg_cache_key_t key { mtl_device_raw, w_gate->data, w_up->data, w_down->data, D, H, tile_m, cfg.steer_mode, h };

            auto entry = get_cache().lookup(key);
            if (!entry) {
                std::vector<__fp16> wg_t, wu_t, wd_t;
                if (!pack_weight_transposed_f16(w_gate, wg_t) ||
                    !pack_weight_transposed_f16(w_up,   wu_t) ||
                    !pack_weight_transposed_f16(w_down, wd_t)) {
                    return false;
                }

                NSData * nsWg = [NSData dataWithBytes:wg_t.data() length:wg_t.size() * sizeof(__fp16)];
                NSData * nsWu = [NSData dataWithBytes:wu_t.data() length:wu_t.size() * sizeof(__fp16)];
                NSData * nsWd = [NSData dataWithBytes:wd_t.data() length:wd_t.size() * sizeof(__fp16)];

                auto built = std::make_shared<mg_entry_t>();
                built->key = key;
                if (!init_mg_lane(built->lanes[0], dev, want_2t ? nil : queue, nsWg, nsWu, nsWd, tile_m, D, H, cfg.steer_mode)) {
                    return false;
                }
                const size_t io_bytes = (size_t) tile_m * (size_t) D * sizeof(__fp16);
                const size_t w_bytes  = (wg_t.size() + wu_t.size() + wd_t.size()) * sizeof(__fp16);
                built->est_bytes = w_bytes + 2ULL * io_bytes;

                if (want_2t) {
                    if (init_mg_lane(built->lanes[1], dev, nil, nsWg, nsWu, nsWd, tile_m, D, H, cfg.steer_mode)) {
                        built->has_lane2 = true;
                        built->est_bytes += w_bytes + 2ULL * io_bytes;
                    }
                }
                entry = get_cache().insert_or_get(key, std::move(built));
            }

            std::lock_guard<std::mutex> exec_lk(entry->exec_mtx);
            // Lazy lane-2 upgrade if an entry was first compiled at M==512 and later called with M>512
            if (want_2t && !entry->has_lane2) {
                std::vector<__fp16> wg_t, wu_t, wd_t;
                if (pack_weight_transposed_f16(w_gate, wg_t) &&
                    pack_weight_transposed_f16(w_up,   wu_t) &&
                    pack_weight_transposed_f16(w_down, wd_t)) {
                    NSData * nsWg = [NSData dataWithBytes:wg_t.data() length:wg_t.size() * sizeof(__fp16)];
                    NSData * nsWu = [NSData dataWithBytes:wu_t.data() length:wu_t.size() * sizeof(__fp16)];
                    NSData * nsWd = [NSData dataWithBytes:wd_t.data() length:wd_t.size() * sizeof(__fp16)];
                    if (init_mg_lane(entry->lanes[1], dev, nil, nsWg, nsWu, nsWd, tile_m, D, H, cfg.steer_mode)) {
                        if (!entry->lanes[0].queue || entry->lanes[0].queue == queue) {
                            id<MTLCommandQueue> q0 = [dev newCommandQueue];
                            if (q0) entry->lanes[0].queue = q0;
                        }
                        entry->has_lane2 = true;
                        const size_t io_bytes = (size_t) tile_m * (size_t) D * sizeof(__fp16);
                        const size_t w_bytes  = (wg_t.size() + wu_t.size() + wd_t.size()) * sizeof(__fp16);
                        get_cache().account_extra_bytes(entry, w_bytes + 2ULL * io_bytes);
                    }
                }
            }

            if (want_2t && entry->has_lane2) {
                dispatch_queue_t dq = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
                for (int64_t row = 0; row < M; row += 2 * tile_m) {
                    const int64_t row0 = row;
                    const int64_t cur0 = std::min(tile_m, M - row0);
                    const int64_t row1 = row + tile_m;
                    if (row1 < M) {
                        const int64_t cur1 = std::min(tile_m, M - row1);
                        __block bool ok1 = false;
                        dispatch_group_t grp = dispatch_group_create();
                        dispatch_group_async(grp, dq, ^{
                            ok1 = run_mg_tile(entry->lanes[1], queue,
                                              x_f32 + (size_t) row1 * (size_t) D,
                                              y_f32 + (size_t) row1 * (size_t) D,
                                              cur1, tile_m, D);
                        });
                        const bool ok0 = run_mg_tile(entry->lanes[0], queue,
                                                     x_f32 + (size_t) row0 * (size_t) D,
                                                     y_f32 + (size_t) row0 * (size_t) D,
                                                     cur0, tile_m, D);
                        dispatch_group_wait(grp, DISPATCH_TIME_FOREVER);
                        if (!ok0 || !ok1) return false;
                    } else {
                        if (!run_mg_tile(entry->lanes[0], queue,
                                         x_f32 + (size_t) row0 * (size_t) D,
                                         y_f32 + (size_t) row0 * (size_t) D,
                                         cur0, tile_m, D)) {
                            return false;
                        }
                    }
                }
                return true;
            }

            for (int64_t row = 0; row < M; row += tile_m) {
                const int64_t cur_m = std::min(tile_m, M - row);
                if (!run_mg_tile(entry->lanes[0], queue,
                                 x_f32 + (size_t) row * (size_t) D,
                                 y_f32 + (size_t) row * (size_t) D,
                                 cur_m, tile_m, D)) {
                    return false;
                }
            }
            return true;
        }
    }
    return false;
}

#else

bool ggml_mps_graph_ane_enabled(void) { return false; }
bool ggml_mps_graph_swiglu_eligible(const struct ggml_tensor *, const struct ggml_tensor *, const struct ggml_tensor *, int64_t) { return false; }
bool ggml_mps_graph_swiglu_f32(void *, void *, const struct ggml_tensor *, const struct ggml_tensor *, const struct ggml_tensor *, const float *, float *, int64_t) { return false; }

#endif
