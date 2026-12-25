// ggml-ane.mm — Apple Neural Engine (ANE) multi-procedure linear & fused SwiGLU accelerator
// Uses runtime-loaded AppleNeuralEngine.framework with multi-procedure 1x1 Conv bundles,
// configurable Q(31-bp).bp fixed-point accumulator scaling (default BinaryPoint=12),
// per-row absmax-normalized Dense FP16 / Palette256 / Palette16 weights,
// hard LRU loaded-program cap, clean process-exit unload, and fast-fail circuit breaker.

#if defined(__APPLE__) && defined(__aarch64__)

#include "ggml-ane.h"
#include "ggml-impl.h"

#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <dispatch/dispatch.h>
#import <objc/message.h>
#import <objc/runtime.h>

#include <arm_neon.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <sys/file.h>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

struct AneCompileFlock {
    int fd = -1;
    AneCompileFlock() {
        @autoreleasepool {
            NSString * lp = [NSTemporaryDirectory() stringByAppendingPathComponent:@"ggml_ane_compile.lock"];
            fd = ::open(lp.UTF8String, O_CREAT | O_RDWR, 0600);
            if (fd >= 0) {
                while (::flock(fd, LOCK_EX) < 0 && errno == EINTR) {}
            }
        }
    }
    ~AneCompileFlock() {
        if (fd >= 0) {
            ::flock(fd, LOCK_UN);
            ::close(fd);
        }
    }
};

static inline double ane_now_us() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::micro>(clock::now().time_since_epoch()).count();
}

static inline uint16_t f32_to_f16_bits(float f) {
    __fp16 h = (__fp16) f;
    uint16_t u;
    std::memcpy(&u, &h, 2);
    return u;
}

static inline float f16_bits_to_f32(uint16_t u) {
    __fp16 h;
    std::memcpy(&h, &u, 2);
    return (float) h;
}

static int ane_env_int(const char * name, int def_val) {
    const char * v = std::getenv(name);
    return (v && v[0] != '\0') ? std::atoi(v) : def_val;
}

struct AneRuntime {
    bool  probed          = false;
    bool  available       = false;
    Class cls_desc        = Nil;
    Class cls_inmem       = Nil;
    Class cls_req         = Nil;
    Class cls_surf        = Nil;
    Class cls_shared_ev   = Nil;
    Class cls_ane_evs     = Nil;
    Class cls_ane_sig     = Nil;
    Class cls_ane_wait    = Nil;
    NSString * key_disable_fences = nil;
    NSString * key_fw_to_fw       = nil;
    int   bp              = 12;
    int   max_loaded      = 16;
    bool  stats           = false;
    bool  cache_inference = true;
    bool  async_pipe      = true;
    int   pipe_slots      = 3;
    bool  gelu_int8       = false;
    float sparse_thresh   = 0.0f;
    int   linear_mode_ovr = -1; // optional GGML_ANE_LINEAR_MODE override

    std::atomic<bool>     load_broken{false};
    std::atomic<uint64_t> use_clock{1};
    std::atomic<int>      hw_inflight{0};
    std::mutex            hw_inflight_mtx;
    std::condition_variable hw_inflight_cv;

    dispatch_queue_t async_q = nullptr;

    std::atomic<uint64_t> n_compiles{0};
    std::atomic<uint64_t> n_bundles{0};
    std::atomic<uint64_t> n_evals{0};
    std::atomic<uint64_t> n_async_evals{0};
    std::atomic<uint64_t> n_hw_ev_evals{0};
    std::atomic<uint64_t> n_mapped_reqs{0};
    std::atomic<uint64_t> compile_us{0};
    std::atomic<uint64_t> eval_us{0};
    std::atomic<uint64_t> pack_us{0};
};

static AneRuntime & ane_rt() {
    static AneRuntime rt;
    return rt;
}

static std::once_flag g_ane_init_once;
static int g_ane_async_q_key = 0;
static std::mutex g_compile_mtx;

static void ane_init_once() {
    std::call_once(g_ane_init_once, []() {
        auto & rt = ane_rt();
        rt.probed          = true;
        rt.bp              = std::clamp(ane_env_int("GGML_ANE_BP", 12), 4, 31);
        rt.max_loaded      = std::clamp(ane_env_int("GGML_ANE_MAX_LOADED", 16), 2, 48);
        rt.stats           = ane_env_int("GGML_ANE_STATS", 0) != 0;
        rt.cache_inference = ane_env_int("GGML_ANE_CACHE_INFERENCE", 1) != 0;
        rt.async_pipe      = ane_env_int("GGML_ANE_ASYNC_PIPE", 1) != 0;
        rt.pipe_slots      = std::clamp(ane_env_int("GGML_ANE_PIPE_SLOTS", 3), 2, 4);
        rt.gelu_int8       = ane_env_int("GGML_ANE_MMPROJ_GELU_INT8", 0) != 0;
        if (const char * st = std::getenv("GGML_ANE_SPARSE_THRESH")) {
            if (st[0] != '\0') rt.sparse_thresh = std::clamp((float) std::atof(st), 0.0f, 0.99f);
        }
        if (const char * lm = std::getenv("GGML_ANE_LINEAR_MODE")) {
            if (std::strcmp(lm, "dense") == 0)          rt.linear_mode_ovr = (int) GGML_ANE_MODE_DENSE;
            else if (std::strcmp(lm, "p256") == 0)      rt.linear_mode_ovr = (int) GGML_ANE_MODE_PALETTE256;
            else if (std::strcmp(lm, "p16") == 0)       rt.linear_mode_ovr = (int) GGML_ANE_MODE_PALETTE16;
            else if (std::strcmp(lm, "int8") == 0 || std::strcmp(lm, "w8a16") == 0)
                                                        rt.linear_mode_ovr = (int) GGML_ANE_MODE_INT8_W8A16;
            else if (std::strcmp(lm, "w8a8") == 0)      rt.linear_mode_ovr = (int) GGML_ANE_MODE_INT8_W8A8;
            else if (std::strcmp(lm, "p16sparse") == 0) rt.linear_mode_ovr = (int) GGML_ANE_MODE_PALETTE16_SPARSE;
        }

        if (ane_env_int("GGML_ANE_DISABLE", 0) != 0) {
            rt.available = false;
            return;
        }

        void * handle = dlopen("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine", RTLD_NOW);
        if (!handle) {
            rt.available = false;
            return;
        }
        rt.cls_desc      = NSClassFromString(@"_ANEInMemoryModelDescriptor");
        rt.cls_inmem     = NSClassFromString(@"_ANEInMemoryModel");
        rt.cls_req       = NSClassFromString(@"_ANERequest");
        rt.cls_surf      = NSClassFromString(@"_ANEIOSurfaceObject");
        rt.cls_shared_ev = NSClassFromString(@"IOSurfaceSharedEvent");
        rt.cls_ane_evs   = NSClassFromString(@"_ANESharedEvents");
        rt.cls_ane_sig   = NSClassFromString(@"_ANESharedSignalEvent");
        rt.cls_ane_wait  = NSClassFromString(@"_ANESharedWaitEvent");
        {
            NSString * __unsafe_unretained * p1 =
                (NSString * __unsafe_unretained *) dlsym(handle, "kANEFDisableIOFencesUseSharedEventsKey");
            if (p1 && *p1) rt.key_disable_fences = *p1;
            NSString * __unsafe_unretained * p2 =
                (NSString * __unsafe_unretained *) dlsym(handle, "kANEFEnableFWToFWSignal");
            if (p2 && *p2) rt.key_fw_to_fw = *p2;
        }
        rt.available = (rt.cls_desc != Nil && rt.cls_inmem != Nil && rt.cls_req != Nil && rt.cls_surf != Nil);
        if (rt.available) {
            dispatch_queue_attr_t attr = dispatch_queue_attr_make_with_qos_class(
                DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INTERACTIVE, 0);
            rt.async_q = dispatch_queue_create("com.ggml.ane.async", attr);
            if (rt.async_q) {
                dispatch_queue_set_specific(rt.async_q, &g_ane_async_q_key, &g_ane_async_q_key, nullptr);
            }
            std::atexit([]() {
                if (ane_rt().stats) {
                    ggml_ane_print_stats();
                }
                ggml_ane_shutdown();
            });
        }
    });
}

static IOSurfaceRef ane_make_surface(size_t bytes) {
    // 16 KiB page alignment enables zero-copy Metal newBufferWithBytesNoCopy for HW SharedEvent handoff
    bytes = std::max<size_t>(16384, (bytes + 16383) & ~size_t(16383));
    return IOSurfaceCreate((__bridge CFDictionaryRef) @{
        (id) kIOSurfaceWidth:           @(bytes),
        (id) kIOSurfaceHeight:          @1,
        (id) kIOSurfaceBytesPerElement: @1,
        (id) kIOSurfaceBytesPerRow:     @(bytes),
        (id) kIOSurfaceAllocSize:       @(bytes),
        (id) kIOSurfacePixelFormat:     @0,
    });
}

static uint64_t ane_hash_tensor(const struct ggml_tensor * t) {
    uint64_t h = 14695981039346656037ULL;
    auto mix = [&](const void * p, size_t n) {
        const uint8_t * b = (const uint8_t *) p;
        for (size_t i = 0; i < n; ++i) {
            h ^= b[i];
            h *= 1099511628211ULL;
        }
    };
    mix(&t->type, sizeof(t->type));
    mix(t->ne, sizeof(t->ne));
    const size_t nb = ggml_nbytes(t);
    if (t->data && nb > 0) {
        const uint8_t * base = (const uint8_t *) t->data;
        const size_t chunk = std::min<size_t>(64, nb);
        mix(base, chunk);
        if (nb > 128) mix(base + (nb / 2) - 32, 64);
        if (nb > 64)  mix(base + nb - chunk, chunk);
    }
    return h;
}

static void ane_dequant_tensor_to_f32(const struct ggml_tensor * t, float * dst) {
    const int64_t K = t->ne[0];
    const int64_t M = t->ne[1];
    if (t->type == GGML_TYPE_F32) {
        if (t->nb[1] == (size_t) K * sizeof(float)) {
            std::memcpy(dst, t->data, (size_t) M * (size_t) K * sizeof(float));
        } else {
            const uint8_t * src = (const uint8_t *) t->data;
            for (int64_t row = 0; row < M; ++row) {
                std::memcpy(dst + (size_t) row * K, src + (size_t) row * t->nb[1], (size_t) K * sizeof(float));
            }
        }
        return;
    }
    const auto * traits = ggml_get_type_traits(t->type);
    ggml_to_float_t to_f32 = traits->to_float;
    const uint8_t * src = (const uint8_t *) t->data;
    const size_t nb1 = t->nb[1];
    if (M * K >= 524288) {
        dispatch_apply((size_t) M, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t row) {
            to_f32(src + row * nb1, dst + row * (size_t) K, K);
        });
    } else {
        for (int64_t row = 0; row < M; ++row) {
            to_f32(src + (size_t) row * nb1, dst + (size_t) row * K, K);
        }
    }
}

struct PackedWeightSlice {
    std::vector<uint8_t> bytes;
    std::vector<float>   row_scales;
    size_t               lut_rel_off    = 0;
    size_t               mask_rel_off   = 0;
    size_t               kernel_rel_off = 0;
    size_t               nnz            = 0;
};

static PackedWeightSlice ane_pack_weight_slice(
        const float * W_f32,
        int64_t M,
        int64_t K,
        enum ggml_ane_weight_mode mode) {
    PackedWeightSlice out;
    const size_t n = (size_t) M * (size_t) K;
    out.nnz = n;

    if (mode == GGML_ANE_MODE_INT8_W8A16 || mode == GGML_ANE_MODE_INT8_W8A8) {
        // Native ANECIR v1.0.9 Int8 weights: per-row symmetric quantization to [-127, 127].
        // Halves weight footprint & fabric bandwidth (2x DRAM BW; +2x act BW & -35% ANE W in W8A8!).
        out.row_scales.resize((size_t) M);
        std::vector<float> inv_scales((size_t) M);
        float * rs_ptr = out.row_scales.data();
        float * is_ptr = inv_scales.data();
        dispatch_apply((size_t) M, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t r) {
            const float * row = W_f32 + r * (size_t) K;
            float32x4_t vmax = vdupq_n_f32(0.0f);
            int64_t j = 0;
            for (; j + 4 <= K; j += 4) vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(row + j)));
            float mx = vmaxvq_f32(vmax);
            for (; j < K; ++j) { float a = std::fabs(row[j]); if (a > mx) mx = a; }
            if (mx < 1e-12f) { rs_ptr[r] = 1.0f;         is_ptr[r] = 0.0f; }
            else             { rs_ptr[r] = mx / 127.0f;  is_ptr[r] = 127.0f / mx; }
        });
        const size_t sz = std::max<size_t>(64, (n + 63) & ~size_t(63));
        out.bytes.assign(sz, 0);
        int8_t * dst = (int8_t *) out.bytes.data();
        dispatch_apply((size_t) M, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t r) {
            const float * row = W_f32 + r * (size_t) K;
            int8_t * out_r = dst + r * (size_t) K;
            const float inv = is_ptr[r];
            for (int64_t j = 0; j < K; ++j) {
                int q = (int) std::lrintf(row[j] * inv);
                out_r[j] = (int8_t) std::clamp(q, -127, 127);
            }
        });
        return out;
    }

    if (mode == GGML_ANE_MODE_DENSE) {
        // Per-row absmax normalize Dense FP16 weights to [-1, 1] so Q(31-bp).bp MAC accumulation
        // never underflows on small-magnitude transformer weights (~0.01) while keeping exact FP16 mantissa!
        out.row_scales.resize((size_t) M);
        std::vector<float> inv_scales((size_t) M);
        float * rs_ptr = out.row_scales.data();
        float * is_ptr = inv_scales.data();
        dispatch_apply((size_t) M, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t r) {
            const float * row = W_f32 + r * (size_t) K;
            float32x4_t vmax = vdupq_n_f32(0.0f);
            int64_t j = 0;
            for (; j + 4 <= K; j += 4) vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(row + j)));
            float mx = vmaxvq_f32(vmax);
            for (; j < K; ++j) { float a = std::fabs(row[j]); if (a > mx) mx = a; }
            if (mx < 1e-12f) { rs_ptr[r] = 1.0f; is_ptr[r] = 0.0f; }
            else             { rs_ptr[r] = mx;   is_ptr[r] = 1.0f / mx; }
        });
        const size_t sz = std::max<size_t>(64, (n * 2 + 63) & ~size_t(63));
        out.bytes.assign(sz, 0);
        uint16_t * dst = (uint16_t *) out.bytes.data();
        dispatch_apply((size_t) M, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t r) {
            const float * row = W_f32 + r * (size_t) K;
            uint16_t * out_r = dst + r * (size_t) K;
            const float inv = is_ptr[r];
            const float32x4_t vinv = vdupq_n_f32(inv);
            int64_t j = 0;
            for (; j + 4 <= K; j += 4) {
                vst1_u16(out_r + j, vreinterpret_u16_f16(vcvt_f16_f32(vmulq_f32(vld1q_f32(row + j), vinv))));
            }
            for (; j < K; ++j) out_r[j] = f32_to_f16_bits(row[j] * inv);
        });
        return out;
    }

    const bool is_p16_sparse = (mode == GGML_ANE_MODE_PALETTE16_SPARSE);
    const int n_bins = (mode == GGML_ANE_MODE_PALETTE16 || is_p16_sparse) ? 16 : 256;
    const int bits   = (mode == GGML_ANE_MODE_PALETTE16 || is_p16_sparse) ? 4  : 8;

    out.row_scales.resize((size_t) M);
    std::vector<float> inv_scales((size_t) M);
    float * rs_ptr = out.row_scales.data();
    float * is_ptr = inv_scales.data();
    dispatch_apply((size_t) M, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t r) {
        const float * row = W_f32 + r * (size_t) K;
        float32x4_t vmax = vdupq_n_f32(0.0f);
        int64_t j = 0;
        for (; j + 4 <= K; j += 4) vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(row + j)));
        float mx = vmaxvq_f32(vmax);
        for (; j < K; ++j) { float a = std::fabs(row[j]); if (a > mx) mx = a; }
        if (mx < 1e-12f) { rs_ptr[r] = 1.0f; is_ptr[r] = 0.0f; }
        else             { rs_ptr[r] = mx;   is_ptr[r] = 1.0f / mx; }
    });

    const size_t n_samp = std::min<size_t>(n, 32768);
    // Force odd stride so power-of-2 (M, K) shapes never alias onto a single input column
    size_t stride = std::max<size_t>(1, n / n_samp);
    if (stride > 1 && (stride & 1u) == 0) stride |= 1u;
    const float sparse_sth = is_p16_sparse ? ane_rt().sparse_thresh : 0.0f;
    std::vector<float> samp;
    samp.reserve(n_samp);
    for (size_t idx = 0; idx < n && samp.size() < n_samp; idx += stride) {
        const size_t r = idx / (size_t) K;
        const float wn = std::clamp(W_f32[idx] * is_ptr[r], -1.0f, 1.0f);
        if (is_p16_sparse && std::fabs(wn) <= sparse_sth) continue;
        samp.push_back(wn);
    }
    if (samp.empty()) {
        for (size_t idx = 0; idx < n && samp.size() < n_samp; idx += stride) {
            const size_t r = idx / (size_t) K;
            samp.push_back(std::clamp(W_f32[idx] * is_ptr[r], -1.0f, 1.0f));
        }
    }
    std::sort(samp.begin(), samp.end());

    std::vector<float> cents(n_bins);
    for (int b = 0; b < n_bins; ++b) {
        size_t pos = (size_t) (((double) b / (double) (n_bins - 1)) * (double) (samp.size() - 1));
        cents[b] = samp[pos];
    }

    std::vector<float> mids(n_bins - 1);
    std::vector<double> sums(n_bins);
    std::vector<uint32_t> cnts(n_bins);
    for (int it = 0; it < 10; ++it) {
        std::sort(cents.begin(), cents.end());
        for (int b = 0; b < n_bins - 1; ++b) mids[b] = 0.5f * (cents[b] + cents[b + 1]);
        std::fill(sums.begin(), sums.end(), 0.0);
        std::fill(cnts.begin(), cnts.end(), 0u);
        int cur = 0;
        for (float v : samp) {
            while (cur < n_bins - 1 && v > mids[cur]) cur++;
            sums[cur] += v;
            cnts[cur]++;
        }
        for (int b = 0; b < n_bins; ++b) {
            if (cnts[b] > 0) cents[b] = (float) (sums[b] / (double) cnts[b]);
        }
    }
    for (int b = 0; b < n_bins; ++b) cents[b] = f16_bits_to_f32(f32_to_f16_bits(cents[b]));
    std::sort(cents.begin(), cents.end());

    constexpr int QMAP_N = 4096;
    uint8_t qmap[QMAP_N];
    {
        int cur = 0;
        for (int b = 0; b < n_bins - 1; ++b) mids[b] = 0.5f * (cents[b] + cents[b + 1]);
        for (int q = 0; q < QMAP_N; ++q) {
            float v = -1.0f + 2.0f * ((float) q / (float) (QMAP_N - 1));
            while (cur < n_bins - 1 && v > mids[cur]) cur++;
            qmap[q] = (uint8_t) cur;
        }
    }

    if (is_p16_sparse) {
        // Native ANECIR Palette16Sparse (4-bit LUT + 1-bit active mask -> hardware MAC clock-gating!)
        const float sth = ane_rt().sparse_thresh;
        const size_t mask_bytes = (n + 7) / 8;
        std::vector<uint8_t> mask(mask_bytes, 0);
        std::vector<uint8_t> active_codes;
        active_codes.reserve(n / 2 + 64);
        const float half_q = 0.5f * (float) (QMAP_N - 1);
        for (size_t i = 0; i < n; ++i) {
            const size_t r = i / (size_t) K;
            const float wn = W_f32[i] * is_ptr[r];
            if (std::fabs(wn) <= sth) continue;
            mask[i >> 3] |= (uint8_t) (1u << (i & 7));
            int qi = (int) ((wn + 1.0f) * half_q + 0.5f);
            qi = qi < 0 ? 0 : (qi >= QMAP_N ? QMAP_N - 1 : qi);
            active_codes.push_back(qmap[qi] & 0x0f);
        }
        if (active_codes.empty()) {
            // ANECCompile requires KernelCoeffCount >= 1
            mask[0] = 1u;
            active_codes.push_back(qmap[QMAP_N / 2] & 0x0f);
        }
        out.nnz = active_codes.size();
        const size_t lut_bytes = (size_t) n_bins * 2;
        out.lut_rel_off    = 0;
        out.mask_rel_off   = (lut_bytes + 63) & ~size_t(63);
        out.kernel_rel_off = out.mask_rel_off + ((mask_bytes + 63) & ~size_t(63));
        const size_t idx_bytes = (active_codes.size() * 4 + 7) / 8;
        out.bytes.assign(out.kernel_rel_off + ((idx_bytes + 63) & ~size_t(63)), 0);
        for (int b = 0; b < n_bins; ++b) {
            uint16_t h = f32_to_f16_bits(cents[b]);
            std::memcpy(out.bytes.data() + b * 2, &h, 2);
        }
        std::memcpy(out.bytes.data() + out.mask_rel_off, mask.data(), mask.size());
        uint8_t * dst_idx = out.bytes.data() + out.kernel_rel_off;
        for (size_t i = 0; i < active_codes.size(); ++i) {
            const size_t bp = i * 4;
            dst_idx[bp >> 3] |= (uint8_t) ((active_codes[i] & 0x0f) << (bp & 7));
        }
        return out;
    }

    const size_t lut_bytes = (size_t) n_bins * 2;
    out.lut_rel_off    = 0;
    out.kernel_rel_off = (lut_bytes + 63) & ~size_t(63);
    const size_t idx_bytes = (n * (size_t) bits + 7) / 8;
    out.bytes.assign(out.kernel_rel_off + ((idx_bytes + 63) & ~size_t(63)), 0);

    for (int b = 0; b < n_bins; ++b) {
        uint16_t h = f32_to_f16_bits(cents[b]);
        std::memcpy(out.bytes.data() + b * 2, &h, 2);
    }

    uint8_t * dst_idx = out.bytes.data() + out.kernel_rel_off;
    const uint8_t * qmap_ptr = qmap;
    if (bits == 8) {
        dispatch_apply((size_t) M, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t r) {
            const float * row = W_f32 + r * (size_t) K;
            uint8_t * out_r = dst_idx + r * (size_t) K;
            const float inv = is_ptr[r];
            const float half_q = 0.5f * (float) (QMAP_N - 1);
            for (int64_t j = 0; j < K; ++j) {
                int qi = (int) ((row[j] * inv + 1.0f) * half_q + 0.5f);
                qi = qi < 0 ? 0 : (qi >= QMAP_N ? QMAP_N - 1 : qi);
                out_r[j] = qmap_ptr[qi];
            }
        });
    } else {
        const size_t row_bytes = (size_t) K / 2;
        if ((K & 1) == 0) {
            dispatch_apply((size_t) M, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t r) {
                const float * row = W_f32 + r * (size_t) K;
                uint8_t * out_r = dst_idx + r * row_bytes;
                const float inv = is_ptr[r];
                const float half_q = 0.5f * (float) (QMAP_N - 1);
                for (int64_t j = 0; j < K; j += 2) {
                    int q0 = (int) ((row[j]     * inv + 1.0f) * half_q + 0.5f);
                    int q1 = (int) ((row[j + 1] * inv + 1.0f) * half_q + 0.5f);
                    q0 = q0 < 0 ? 0 : (q0 >= QMAP_N ? QMAP_N - 1 : q0);
                    q1 = q1 < 0 ? 0 : (q1 >= QMAP_N ? QMAP_N - 1 : q1);
                    out_r[j >> 1] = (uint8_t) ((qmap_ptr[q0] & 0x0f) | ((qmap_ptr[q1] & 0x0f) << 4));
                }
            });
        } else {
            const float half_q = 0.5f * (float) (QMAP_N - 1);
            for (size_t i = 0; i < n; ++i) {
                size_t r = i / (size_t) K;
                int qi = (int) ((W_f32[i] * is_ptr[r] + 1.0f) * half_q + 0.5f);
                qi = qi < 0 ? 0 : (qi >= QMAP_N ? QMAP_N - 1 : qi);
                uint8_t nib = qmap_ptr[qi] & 0x0f;
                if ((i & 1) == 0) dst_idx[i >> 1] = nib;
                else              dst_idx[i >> 1] |= (uint8_t) (nib << 4);
            }
        }
    }
    return out;
}

// Multi-procedure ANE model bundle: holds N >= 1 procedures sharing ONE loaded _ANEInMemoryModel slot
// and a 4-slot rolling IOSurface ring (slot 0 cached for H11ANEIn::ANE_ProgramSendCachedRequest_gated on
// single-proc sync; slots 0..3 keep >=2-3 requests in flight to eliminate H11ANEIn cmd 0x2d DVFS wakes!).
struct AneBundle {
    static constexpr int kPipeSlots = 4;

    int64_t cin          = 0;
    int64_t cout         = 0;
    int32_t w_tile       = 0;
    int32_t row_stride_b = 0;
    int32_t row_stride_h = 0;
    int32_t in_row_stride_b = 0;
    enum ggml_ane_weight_mode mode = GGML_ANE_MODE_DENSE;

    id                model = nil;
    std::atomic<bool> loaded{false};
    IOSurfaceRef      in_s[kPipeSlots]  = { nullptr, nullptr, nullptr, nullptr };
    IOSurfaceRef      out_s[kPipeSlots] = { nullptr, nullptr, nullptr, nullptr };
    id                io_in[kPipeSlots]  = { nil, nil, nil, nil };
    id                io_out[kPipeSlots] = { nil, nil, nil, nil };

    std::vector<id>                 reqs;            // per-procedure cached _ANERequest bound to slot 0
    std::vector<uint8_t>            req_mapped;      // 1 if mapIOSurfacesWithRequest:cacheInference:YES active
    id                              shared_ev = nil; // persistent IOSurfaceSharedEvent for multi-tile pipeline
    uint64_t                        ev_seq    = 0;
    std::vector<std::vector<float>> row_scales;      // per-procedure output scales
    std::vector<float>              in_fixed_scale;  // optional per-procedure input multiplier (e.g. ANECIR INT8 GeLU MLP)
    std::vector<float>              in_bias_val;     // optional per-procedure K+1 bias channel constant
    std::vector<std::vector<float>> out_bias;        // optional per-procedure FP32 output bias added on unpack
    std::atomic<uint64_t>           last_used{0};
    std::atomic<int>                hw_inflight{0};  // active async/HW-event requests; prevents mid-flight LRU unload
    bool                            allow_cache_map = true;
    std::mutex                      eval_mtx;

    void map_reqs_locked() {
        auto & rt = ane_rt();
        // H11ANEIn hardware invariant: mapIOSurfacesWithRequest:cacheInference:YES binds the loaded model
        // to a single (procedureIndex, in_surface, out_surface) tuple; any other procedureIndex, second
        // IOSurface slot, or FWToFWSignal SharedEvent request returns status=0x2:0x9 / 0xf:0x9 even after
        // unmapping. Only map single-procedure sync-only bundles with allow_cache_map == true.
        if (!allow_cache_map || !rt.cache_inference || !loaded.load(std::memory_order_acquire) || model == nil || reqs.size() != 1) {
            return;
        }
        if (![model respondsToSelector:@selector(mapIOSurfacesWithRequest:cacheInference:error:)]) {
            return;
        }
        @autoreleasepool {
            if (req_mapped.size() != reqs.size()) req_mapped.assign(reqs.size(), 0);
            if (req_mapped[0] || reqs[0] == nil) return;
            NSError * err = nil;
            BOOL ok = ((BOOL(*)(id, SEL, id, BOOL, NSError **)) objc_msgSend)(
                model, @selector(mapIOSurfacesWithRequest:cacheInference:error:),
                reqs[0], YES, &err);
            if (ok) {
                req_mapped[0] = 1;
                rt.n_mapped_reqs.fetch_add(1, std::memory_order_relaxed);
            } else if (rt.stats) {
                GGML_LOG_WARN("[ggml-ane] mapIOSurfacesWithRequest proc=0 failed: %s\n",
                              err ? err.localizedDescription.UTF8String : "nil");
            }
        }
    }

    bool unmap_reqs_locked() {
        if (model == nil || reqs.empty() || req_mapped.empty()) return true;
        bool any_mapped = false;
        for (size_t k = 0; k < req_mapped.size(); ++k) {
            if (req_mapped[k]) { any_mapped = true; break; }
        }
        if (!any_mapped) return true;
        if (![model respondsToSelector:@selector(unmapIOSurfacesWithRequest:)]) {
            return false;
        }
        @autoreleasepool {
            for (size_t k = 0; k < reqs.size() && k < req_mapped.size(); ++k) {
                if (req_mapped[k] && reqs[k] != nil) {
                    ((void(*)(id, SEL, id)) objc_msgSend)(
                        model, @selector(unmapIOSurfacesWithRequest:), reqs[k]);
                    req_mapped[k] = 0;
                }
            }
        }
        return true;
    }

    void unload_locked() {
        @autoreleasepool {
            if (loaded.load(std::memory_order_acquire) && model != nil) {
                unmap_reqs_locked();
                NSError * err = nil;
                ((BOOL(*)(id, SEL, unsigned int, NSError **)) objc_msgSend)(
                    model, @selector(unloadWithQoS:error:), 21u, &err);
                loaded.store(false, std::memory_order_release);
            }
        }
    }

    ~AneBundle() {
        @autoreleasepool {
            unload_locked();
            reqs.clear();
            req_mapped.clear();
            shared_ev = nil;
            model = nil;
            for (int s = 0; s < kPipeSlots; ++s) {
                io_in[s]  = nil;
                io_out[s] = nil;
                if (in_s[s])  { CFRelease(in_s[s]);  in_s[s]  = nullptr; }
                if (out_s[s]) { CFRelease(out_s[s]); out_s[s] = nullptr; }
            }
        }
    }
};

// Reference to a single procedure inside an AneBundle
struct AneProcHandle {
    std::shared_ptr<AneBundle> bundle;
    int                        proc_idx = 0;
};

static std::mutex g_loaded_mtx;
static std::vector<std::weak_ptr<AneBundle>> g_loaded_bundles;

static bool ane_ensure_loaded(const std::shared_ptr<AneBundle> & bundle) {
    auto & rt = ane_rt();
    if (rt.load_broken.load(std::memory_order_acquire) || !bundle || bundle->model == nil) {
        return false;
    }

    // Lock-order invariant: NEVER acquire victim->eval_mtx while holding g_loaded_mtx!
    // Collect any LRU eviction victims under g_loaded_mtx, drop g_loaded_mtx, then unload victims.
    while (true) {
        std::vector<std::shared_ptr<AneBundle>> victims;
        {
            std::lock_guard<std::mutex> lk(g_loaded_mtx);
            if (rt.load_broken.load(std::memory_order_acquire)) {
                return false;
            }
            if (bundle->loaded.load(std::memory_order_acquire)) {
                bundle->last_used.store(rt.use_clock.fetch_add(1, std::memory_order_relaxed), std::memory_order_relaxed);
                return true;
            }

            // Prune expired/unloaded entries & count currently loaded bundles
            std::vector<std::shared_ptr<AneBundle>> live;
            live.reserve(g_loaded_bundles.size());
            for (auto & wp : g_loaded_bundles) {
                if (auto sp = wp.lock()) {
                    if (sp->loaded.load(std::memory_order_acquire)) live.push_back(sp);
                }
            }

            while ((int) live.size() >= rt.max_loaded) {
                auto victim_it = live.end();
                for (auto it = live.begin(); it != live.end(); ++it) {
                    if ((*it).get() == bundle.get()) continue;
                    // Never evict a bundle with active async / SharedEvent hardware requests in flight!
                    if ((*it)->hw_inflight.load(std::memory_order_acquire) > 0) continue;
                    if (victim_it == live.end() ||
                        (*it)->last_used.load(std::memory_order_relaxed) < (*victim_it)->last_used.load(std::memory_order_relaxed)) {
                        victim_it = it;
                    }
                }
                if (victim_it == live.end()) {
                    return false; // all loaded slots actively leased in flight; fail closed
                }
                auto victim = *victim_it;
                live.erase(victim_it);
                victims.push_back(std::move(victim));
            }

            if (victims.empty()) {
                @autoreleasepool {
                    NSError * err = nil;
                    BOOL ok = ((BOOL(*)(id, SEL, unsigned int, id, NSError **)) objc_msgSend)(
                        bundle->model, @selector(loadWithQoS:options:error:), 21u, @{}, &err);
                    if (!ok) {
                        bool expected = false;
                        if (rt.load_broken.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
                            GGML_LOG_WARN("[ggml-ane] ANE load failed (%s); falling back cleanly to CPU/BLAS/GPU\n",
                                          err ? err.localizedDescription.UTF8String : "unknown");
                        }
                        return false;
                    }
                    bundle->loaded.store(true, std::memory_order_release);
                    bundle->last_used.store(rt.use_clock.fetch_add(1, std::memory_order_relaxed), std::memory_order_relaxed);
                    bundle->map_reqs_locked();
                    live.push_back(bundle);
                }

                g_loaded_bundles.clear();
                for (auto & sp : live) g_loaded_bundles.push_back(sp);
                return true;
            }

            // Update live list without victims, then drop g_loaded_mtx before acquiring victim->eval_mtx
            g_loaded_bundles.clear();
            for (auto & sp : live) g_loaded_bundles.push_back(sp);
        }

        std::vector<std::shared_ptr<AneBundle>> spared;
        for (auto & victim : victims) {
            std::lock_guard<std::mutex> elk(victim->eval_mtx);
            // Re-check hw_inflight under victim->eval_mtx to close TOCTOU race after dropping g_loaded_mtx
            if (victim->hw_inflight.load(std::memory_order_acquire) > 0) {
                spared.push_back(victim);
                continue;
            }
            victim->unload_locked();
        }
        if (!spared.empty()) {
            std::lock_guard<std::mutex> lk(g_loaded_mtx);
            for (auto & sp : spared) g_loaded_bundles.push_back(sp);
        }
    }
}

static bool ane_init_bundle_io(const std::shared_ptr<AneBundle> & bundle, size_t in_bytes, size_t out_bytes, size_t n_procs) {
    auto & rt = ane_rt();
    for (int s = 0; s < AneBundle::kPipeSlots; ++s) {
        bundle->in_s[s]  = ane_make_surface(in_bytes);
        bundle->out_s[s] = ane_make_surface(out_bytes);
        if (!bundle->in_s[s] || !bundle->out_s[s]) {
            std::lock_guard<std::mutex> elk(bundle->eval_mtx);
            bundle->unload_locked();
            return false;
        }
        bundle->io_in[s]  = ((id(*)(id, SEL, IOSurfaceRef)) objc_msgSend)((id) rt.cls_surf, @selector(objectWithIOSurface:), bundle->in_s[s]);
        bundle->io_out[s] = ((id(*)(id, SEL, IOSurfaceRef)) objc_msgSend)((id) rt.cls_surf, @selector(objectWithIOSurface:), bundle->out_s[s]);
        if (!bundle->io_in[s] || !bundle->io_out[s]) {
            std::lock_guard<std::mutex> elk(bundle->eval_mtx);
            bundle->unload_locked();
            return false;
        }
    }
    bundle->reqs.resize(n_procs);
    bundle->req_mapped.assign(n_procs, 0);
    for (size_t k = 0; k < n_procs; ++k) {
        id req = ((id(*)(id, SEL, id, id, id, id, id, id, id)) objc_msgSend)(
            (id) rt.cls_req,
            @selector(requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:),
            @[bundle->io_in[0]], @[@0], @[bundle->io_out[0]], @[@0], nil, nil, @(k));
        if (!req) {
            bundle->reqs.clear();
            bundle->req_mapped.clear();
            std::lock_guard<std::mutex> elk(bundle->eval_mtx);
            bundle->unload_locked();
            return false;
        }
        bundle->reqs[k] = req;
    }
    if (rt.cls_shared_ev != Nil) {
        bundle->shared_ev = [[rt.cls_shared_ev alloc] init];
        bundle->ev_seq = 0;
    }
    {
        std::lock_guard<std::mutex> elk(bundle->eval_mtx);
        bundle->map_reqs_locked();
    }
    return true;
}

static std::shared_ptr<AneBundle> ane_compile_bundle(
        const std::vector<PackedWeightSlice> & slices,
        int64_t K,
        int64_t M,
        int32_t w_tile,
        enum ggml_ane_weight_mode mode) {
    auto & rt = ane_rt();
    if (!rt.available || rt.load_broken.load(std::memory_order_acquire) || slices.empty()) {
        return nullptr;
    }

    @autoreleasepool {
        const double t0 = ane_now_us();
        auto bundle = std::make_shared<AneBundle>();
        bundle->cin          = K;
        bundle->cout         = M;
        bundle->w_tile       = w_tile;
        bundle->mode         = mode;
        bundle->row_stride_b = (w_tile * 2 + 63) & ~63;
        bundle->row_stride_h = bundle->row_stride_b / 2;
        const bool is_in_i8  = (mode == GGML_ANE_MODE_INT8_W8A8);
        const bool is_k_i8   = (mode == GGML_ANE_MODE_INT8_W8A16 || mode == GGML_ANE_MODE_INT8_W8A8);
        const bool is_sparse = (mode == GGML_ANE_MODE_PALETTE16_SPARSE);
        bundle->in_row_stride_b = is_in_i8 ? ((w_tile + 63) & ~63) : bundle->row_stride_b;

        // Concatenate all slices into one 64B-aligned weights.bin
        size_t total_wbytes = 0;
        std::vector<size_t> base_offs(slices.size());
        for (size_t k = 0; k < slices.size(); ++k) {
            total_wbytes = (total_wbytes + 63) & ~size_t(63);
            base_offs[k] = total_wbytes;
            total_wbytes += slices[k].bytes.size();
        }
        NSMutableData * wData = [NSMutableData dataWithLength:std::max<size_t>(64, total_wbytes)];
        uint8_t * wBuf = (uint8_t *) wData.mutableBytes;
        bundle->row_scales.resize(slices.size());
        for (size_t k = 0; k < slices.size(); ++k) {
            std::memcpy(wBuf + base_offs[k], slices[k].bytes.data(), slices[k].bytes.size());
            bundle->row_scales[k] = slices[k].row_scales;
        }

        NSString * modeStr  = @"Dense";
        NSString * kTypeStr = is_k_i8  ? @"Int8" : @"Float16";
        NSString * iTypeStr = is_in_i8 ? @"Int8" : @"Float16";
        bool has_lut = false;
        if (mode == GGML_ANE_MODE_PALETTE256)          { modeStr = @"Palette256";      has_lut = true; }
        else if (mode == GGML_ANE_MODE_PALETTE16)      { modeStr = @"Palette16";       has_lut = true; }
        else if (mode == GGML_ANE_MODE_PALETTE16_SPARSE) { modeStr = @"Palette16Sparse"; has_lut = true; }

        const int64_t in_d  = K * (int64_t) bundle->in_row_stride_b;
        const int64_t out_d = M * (int64_t) bundle->row_stride_b;

        NSMutableArray * netNames = [NSMutableArray arrayWithCapacity:slices.size()];
        NSMutableArray * procList = [NSMutableArray arrayWithCapacity:slices.size()];
        NSMutableDictionary * plist = [@{
            @"Version":     @"1.0.9",
            @"BinaryPoint": @(rt.bp),
            @"Weights":     @[@"weights.bin"],
        } mutableCopy];

        for (size_t k = 0; k < slices.size(); ++k) {
            NSString * netName  = [NSString stringWithFormat:@"net_%03zu", k];
            NSString * procName = [NSString stringWithFormat:@"p_%03zu", k];
            [netNames addObject:netName];

            NSMutableDictionary * params = [@{
                @"Type": @"Conv",
                @"KernelMode": modeStr,
                @"KernelType": kTypeStr,
                @"KernelWidth": @1, @"KernelHeight": @1,
                @"Step": @[@1, @1],
                @"PadTop": @0, @"PadBot": @0, @"PadLeft": @0, @"PadRight": @0,
                @"KernelIndex": @0,
                @"KernelOffset": @(base_offs[k] + slices[k].kernel_rel_off),
                @"KernelCoeffCount": @(slices[k].nnz ? slices[k].nnz : (size_t) K * (size_t) M),
            } mutableCopy];
            if (has_lut) {
                params[@"KernelPaletteLUTIndex"]  = @0;
                params[@"KernelPaletteLUTOffset"] = @(base_offs[k] + slices[k].lut_rel_off);
            }
            if (is_sparse) {
                params[@"KernelMaskIndex"]      = @0;
                params[@"KernelMaskByteOffset"] = @(base_offs[k] + slices[k].mask_rel_off);
            }

            NSDictionary * unit0 = @{
                @"Name": @"c0",
                @"Type": @"Conv",
                @"Bottom": @[@"x"],
                @"InputType": iTypeStr,
                @"OutputType": @"Float16",
                @"OutputChannels": @(M),
                @"NumGroups": @1,
                @"KernelMode": modeStr,
                @"KernelType": kTypeStr,
                @"Params": params,
            };

            plist[netName] = @{
                @"Name": netName,
                @"Weights": @[@"weights.bin"],
                @"Units": @[@"c0"],
                @"c0": unit0,
            };

            [procList addObject:@{
                @"Name": procName,
                @"OperationList": @[ @{ @"OperationName": @"0", @"NetworkName": netName } ],
                @"InputList": @[ @{
                    @"OperationName": @"0", @"Name": @"c0", @"InputName": @"x",
                    @"InputChannels": @(K), @"InputHeight": @1, @"InputWidth": @(w_tile),
                    @"InputDepth": @1, @"BatchSize": @1, @"InputType": iTypeStr, @"InputInterleave": @1,
                    @"InputRowStride":   @(bundle->in_row_stride_b),
                    @"InputPlaneStride": @(bundle->in_row_stride_b),
                    @"InputDepthStride": @(in_d),
                    @"InputBatchStride": @(in_d),
                } ],
                @"OutputList": @[ @{
                    @"OperationName": @"0", @"Name": @"c0", @"OutputName": @"y",
                    @"OutputType": @"Float16", @"OutputInterleave": @1,
                    @"OutputRowStride":   @(bundle->row_stride_b),
                    @"OutputPlaneStride": @(bundle->row_stride_b),
                    @"OutputDepthStride": @(out_d),
                    @"OutputBatchStride": @(out_d),
                } ],
            }];
        }

        plist[@"Networks"]      = netNames;
        plist[@"ProcedureList"] = procList;

        NSError * err = nil;
        NSData * pd = [NSPropertyListSerialization dataWithPropertyList:plist
            format:NSPropertyListBinaryFormat_v1_0 options:0 error:&err];
        if (!pd) return nullptr;

        id desc = ((id(*)(id, SEL, id, id, id)) objc_msgSend)(
            (id) rt.cls_desc, @selector(modelWithNetworkDescription:weights:optionsPlist:),
            pd, @{@"weights.bin": @{@"offset": @0, @"data": wData}}, nil);
        if (!desc) return nullptr;

        id model = ((id(*)(id, SEL, id)) objc_msgSend)(
            (id) rt.cls_inmem, @selector(inMemoryModelWithDescriptor:), desc);
        if (!model) return nullptr;

        {
            std::lock_guard<std::mutex> clk(g_compile_mtx);
            AneCompileFlock flk;
            NSString * hex = ((id(*)(id, SEL)) objc_msgSend)(model, @selector(hexStringIdentifier));
            NSString * td  = [NSTemporaryDirectory() stringByAppendingPathComponent:hex];
            NSFileManager * fm = [NSFileManager defaultManager];
            BOOL dir_ok = [fm createDirectoryAtPath:td withIntermediateDirectories:YES attributes:nil error:nil];
            BOOL w1_ok  = dir_ok && [pd    writeToFile:[td stringByAppendingPathComponent:@"net.plist"]   atomically:YES];
            BOOL w2_ok  = w1_ok  && [wData writeToFile:[td stringByAppendingPathComponent:@"weights.bin"] atomically:YES];
            if (!w2_ok) {
                [fm removeItemAtPath:td error:nil];
                return nullptr;
            }

            BOOL ok = ((BOOL(*)(id, SEL, unsigned int, id, NSError **)) objc_msgSend)(
                model, @selector(compileWithQoS:options:error:), 21u, @{}, &err);
            if (!ok) {
                if (rt.stats) {
                    std::fprintf(stderr, "[ggml-ane] compile FAIL K=%lld M=%lld W=%d n_proc=%zu: %s\n",
                                 (long long) K, (long long) M, w_tile, slices.size(),
                                 err ? err.localizedDescription.UTF8String : "nil");
                }
                [fm removeItemAtPath:td error:nil];
                return nullptr;
            }

            bundle->model = model;
            if (!ane_ensure_loaded(bundle)) {
                [fm removeItemAtPath:td error:nil];
                return nullptr;
            }
            [fm removeItemAtPath:td error:nil];
        }

        if (!ane_init_bundle_io(bundle, (size_t) in_d, (size_t) out_d, slices.size())) {
            return nullptr;
        }

        rt.n_bundles.fetch_add(1, std::memory_order_relaxed);
        rt.n_compiles.fetch_add(slices.size(), std::memory_order_relaxed);
        rt.compile_us.fetch_add((uint64_t) (ane_now_us() - t0), std::memory_order_relaxed);
        return bundle;
    }
}

// 4x4 NEON-tiled transpose + FP32->FP16 conversion with optional input scale.
static void ane_pack_f32_to_f16_T(
        const float * src,
        __fp16 * dst,
        int64_t n_tok,
        int64_t K,
        int32_t w_tile,
        int32_t row_stride_h,
        float inv_x_scale) {
    const int64_t n_tiles_c = (K + 3) / 4;
    const bool parallel = (n_tok * K >= 262144);
    auto body = [&](size_t c_blk) {
        const int64_t c0 = (int64_t) c_blk * 4;
        const int64_t c_rem = std::min<int64_t>(4, K - c0);
        if (c_rem == 4) {
            __fp16 * d0 = dst + (c0 + 0) * row_stride_h;
            __fp16 * d1 = dst + (c0 + 1) * row_stride_h;
            __fp16 * d2 = dst + (c0 + 2) * row_stride_h;
            __fp16 * d3 = dst + (c0 + 3) * row_stride_h;
            const float32x4_t vsc = vdupq_n_f32(inv_x_scale);
            const float32x4_t vlo = vdupq_n_f32(-65504.0f);
            const float32x4_t vhi = vdupq_n_f32( 65504.0f);
            int64_t t = 0;
            for (; t + 4 <= n_tok; t += 4) {
                float32x4_t r0 = vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(src + (t + 0) * K + c0), vsc), vlo), vhi);
                float32x4_t r1 = vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(src + (t + 1) * K + c0), vsc), vlo), vhi);
                float32x4_t r2 = vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(src + (t + 2) * K + c0), vsc), vlo), vhi);
                float32x4_t r3 = vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(src + (t + 3) * K + c0), vsc), vlo), vhi);
                float32x4_t t0 = vtrn1q_f32(r0, r1);
                float32x4_t t1 = vtrn2q_f32(r0, r1);
                float32x4_t t2 = vtrn1q_f32(r2, r3);
                float32x4_t t3 = vtrn2q_f32(r2, r3);
                vst1_f16(d0 + t, vcvt_f16_f32(vcombine_f32(vget_low_f32(t0),  vget_low_f32(t2))));
                vst1_f16(d1 + t, vcvt_f16_f32(vcombine_f32(vget_low_f32(t1),  vget_low_f32(t3))));
                vst1_f16(d2 + t, vcvt_f16_f32(vcombine_f32(vget_high_f32(t0), vget_high_f32(t2))));
                vst1_f16(d3 + t, vcvt_f16_f32(vcombine_f32(vget_high_f32(t1), vget_high_f32(t3))));
            }
            for (; t < n_tok; ++t) {
                const float * sp = src + t * K + c0;
                d0[t] = (__fp16) std::clamp(sp[0] * inv_x_scale, -65504.0f, 65504.0f);
                d1[t] = (__fp16) std::clamp(sp[1] * inv_x_scale, -65504.0f, 65504.0f);
                d2[t] = (__fp16) std::clamp(sp[2] * inv_x_scale, -65504.0f, 65504.0f);
                d3[t] = (__fp16) std::clamp(sp[3] * inv_x_scale, -65504.0f, 65504.0f);
            }
            if (n_tok < w_tile) {
                const size_t pad = (size_t) (w_tile - n_tok) * sizeof(__fp16);
                std::memset(d0 + n_tok, 0, pad);
                std::memset(d1 + n_tok, 0, pad);
                std::memset(d2 + n_tok, 0, pad);
                std::memset(d3 + n_tok, 0, pad);
            }
        } else {
            for (int64_t dc = 0; dc < c_rem; ++dc) {
                __fp16 * d = dst + (c0 + dc) * row_stride_h;
                for (int64_t t = 0; t < n_tok; ++t) d[t] = (__fp16) std::clamp(src[t * K + c0 + dc] * inv_x_scale, -65504.0f, 65504.0f);
                if (n_tok < w_tile) std::memset(d + n_tok, 0, (size_t) (w_tile - n_tok) * sizeof(__fp16));
            }
        }
    };
    if (parallel) {
        dispatch_apply((size_t) n_tiles_c, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t cb) { body(cb); });
    } else {
        for (size_t cb = 0; cb < (size_t) n_tiles_c; ++cb) body(cb);
    }
}

// Returns true iff every unpacked output element is finite (zero NaN/Inf).
static bool ane_unpack_f16_T_to_f32(
        const __fp16 * src,
        float * dst,
        int64_t n_tok,
        int64_t M,
        int32_t row_stride_h,
        const float * row_scales,
        float x_scale) {
    const int64_t n_tiles_t = (n_tok + 3) / 4;
    const bool parallel = (n_tok * M >= 262144);
    std::atomic<bool> all_finite{true};
    auto body = [&](size_t t_blk) {
        const int64_t t0 = (int64_t) t_blk * 4;
        const int64_t t_rem = std::min<int64_t>(4, n_tok - t0);
        const uint32x4_t exp_mask = vdupq_n_u32(0x7f800000u);
        bool local_ok = true;
        if (t_rem == 4) {
            float * d0 = dst + (t0 + 0) * M;
            float * d1 = dst + (t0 + 1) * M;
            float * d2 = dst + (t0 + 2) * M;
            float * d3 = dst + (t0 + 3) * M;
            uint32x4_t nonfin = vdupq_n_u32(0);
            int64_t m = 0;
            for (; m + 4 <= M; m += 4) {
                float32x4_t r0 = vcvt_f32_f16(vld1_f16(src + (m + 0) * row_stride_h + t0));
                float32x4_t r1 = vcvt_f32_f16(vld1_f16(src + (m + 1) * row_stride_h + t0));
                float32x4_t r2 = vcvt_f32_f16(vld1_f16(src + (m + 2) * row_stride_h + t0));
                float32x4_t r3 = vcvt_f32_f16(vld1_f16(src + (m + 3) * row_stride_h + t0));
                float32x4_t u0 = vtrn1q_f32(r0, r1);
                float32x4_t u1 = vtrn2q_f32(r0, r1);
                float32x4_t u2 = vtrn1q_f32(r2, r3);
                float32x4_t u3 = vtrn2q_f32(r2, r3);
                float32x4_t vsc = row_scales ? vmulq_f32(vld1q_f32(row_scales + m), vdupq_n_f32(x_scale))
                                             : vdupq_n_f32(x_scale);
                float32x4_t o0 = vmulq_f32(vcombine_f32(vget_low_f32(u0),  vget_low_f32(u2)),  vsc);
                float32x4_t o1 = vmulq_f32(vcombine_f32(vget_low_f32(u1),  vget_low_f32(u3)),  vsc);
                float32x4_t o2 = vmulq_f32(vcombine_f32(vget_high_f32(u0), vget_high_f32(u2)), vsc);
                float32x4_t o3 = vmulq_f32(vcombine_f32(vget_high_f32(u1), vget_high_f32(u3)), vsc);
                vst1q_f32(d0 + m, o0);
                vst1q_f32(d1 + m, o1);
                vst1q_f32(d2 + m, o2);
                vst1q_f32(d3 + m, o3);
                nonfin = vorrq_u32(nonfin, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(o0), exp_mask), exp_mask));
                nonfin = vorrq_u32(nonfin, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(o1), exp_mask), exp_mask));
                nonfin = vorrq_u32(nonfin, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(o2), exp_mask), exp_mask));
                nonfin = vorrq_u32(nonfin, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(o3), exp_mask), exp_mask));
            }
            if (vmaxvq_u32(nonfin) != 0) local_ok = false;
            for (; m < M; ++m) {
                const float sc = row_scales ? (row_scales[m] * x_scale) : x_scale;
                const __fp16 * sp = src + m * row_stride_h + t0;
                const float v0 = (float) sp[0] * sc, v1 = (float) sp[1] * sc;
                const float v2 = (float) sp[2] * sc, v3 = (float) sp[3] * sc;
                d0[m] = v0; d1[m] = v1; d2[m] = v2; d3[m] = v3;
                if (!std::isfinite(v0) || !std::isfinite(v1) || !std::isfinite(v2) || !std::isfinite(v3)) local_ok = false;
            }
        } else {
            for (int64_t dt = 0; dt < t_rem; ++dt) {
                float * d = dst + (t0 + dt) * M;
                for (int64_t m = 0; m < M; ++m) {
                    const float sc = row_scales ? (row_scales[m] * x_scale) : x_scale;
                    const float v = (float) src[m * row_stride_h + t0 + dt] * sc;
                    d[m] = v;
                    if (!std::isfinite(v)) local_ok = false;
                }
            }
        }
        if (!local_ok) all_finite.store(false, std::memory_order_relaxed);
    };
    if (parallel) {
        dispatch_apply((size_t) n_tiles_t, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t tb) { body(tb); });
    } else {
        for (size_t tb = 0; tb < (size_t) n_tiles_t; ++tb) body(tb);
    }
    return all_finite.load(std::memory_order_relaxed);
}

static float ane_compute_tile_scale(const float * src, size_t n) {
    float32x4_t vmax = vdupq_n_f32(0.0f);
    size_t i = 0;
    for (; i + 4 <= n; i += 4) vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(src + i)));
    float mx = vmaxvq_f32(vmax);
    for (; i < n; ++i) { float a = std::fabs(src[i]); if (a > mx) mx = a; }
    // Always normalize tile absmax -> 16.0 so products with [-1, 1] normalized weights sit
    // squarely in Q19.12's sweet spot (12+ fractional bits, zero underflow, zero overflow!)
    if (mx > 1e-12f) return mx / 16.0f;
    return 1.0f;
}

static bool ane_eval_proc(const std::shared_ptr<AneBundle> & bundle, int proc_idx) {
    if (!ane_ensure_loaded(bundle)) return false;
    auto & rt = ane_rt();
    const double t0 = ane_now_us();
    NSError * err = nil;
    BOOL ok = ((BOOL(*)(id, SEL, unsigned int, id, id, NSError **)) objc_msgSend)(
        bundle->model, @selector(evaluateWithQoS:options:request:error:), 21u, @{}, bundle->reqs[(size_t) proc_idx], &err);
    rt.n_evals.fetch_add(1, std::memory_order_relaxed);
    rt.eval_us.fetch_add((uint64_t) (ane_now_us() - t0), std::memory_order_relaxed);
    return ok == YES;
}

// Unified tiled ANE execution engine (caller holds bundle->eval_mtx):
// - 1 tile: zero-allocation cached H11ANEIn::ANE_ProgramSendCachedRequest_gated path (slot 0).
// - >= 2 tiles (when GGML_ANE_ASYNC_PIPE=1 and IOSurfaceSharedEvent available):
//   double-buffered rolling async SharedEvent ring overlapping CPU NEON pack/unpack with H15 ANE!
static bool ane_eval_tiles_locked(
        const std::shared_ptr<AneBundle> & bundle,
        int proc_idx,
        const float * x_f32,
        float * out_f32,
        int64_t n_tokens,
        int64_t K,
        int64_t O,
        int32_t w_tile,
        const float * row_scales,
        bool dynamic_x_scale) {
    auto & rt = ane_rt();
    auto & b = *bundle;
    if (!b.in_s[0] || !b.out_s[0] || proc_idx < 0 || (size_t) proc_idx >= b.reqs.size()) return false;

    const int active_slots = std::clamp(rt.pipe_slots, 2, AneBundle::kPipeSlots);
    bool slots_ready = true;
    for (int s = 0; s < active_slots; ++s) {
        if (b.in_s[s] == nullptr || b.out_s[s] == nullptr || b.io_in[s] == nil || b.io_out[s] == nil) {
            slots_ready = false;
            break;
        }
    }
    const int64_t n_tiles = (n_tokens + w_tile - 1) / w_tile;
    const bool can_pipe = (n_tiles >= 2) && rt.async_pipe && slots_ready &&
                          b.shared_ev != nil && rt.cls_ane_evs != Nil && rt.cls_ane_sig != Nil &&
                          rt.key_disable_fences != nil && rt.key_fw_to_fw != nil;

    auto pack_tile = [&](int slot, int64_t tile_idx, float & out_x_sc) -> bool {
        const int64_t t_off = tile_idx * (int64_t) w_tile;
        const int64_t nt    = std::min<int64_t>(w_tile, n_tokens - t_off);
        const float * x_tile = x_f32 + t_off * K;
        const double tp0 = ane_now_us();
        if (b.mode == GGML_ANE_MODE_INT8_W8A8) {
            // Native Int8 activation pack: keep sum(i8*i8) safely below FP16 65504 ceiling
            const float target_q = (K > 2048) ? 15.0f : 31.0f;
            const float raw_sc = ane_compute_tile_scale(x_tile, (size_t) nt * (size_t) K); // mx / 16.0
            const float mx = raw_sc * 16.0f;
            out_x_sc = (mx > 1e-12f) ? (mx / target_q) : 1.0f;
            const float inv_x_sc = 1.0f / out_x_sc;
            if (IOSurfaceLock(b.in_s[slot], 0, nullptr) != kIOReturnSuccess) return false;
            int8_t * in_base = (int8_t *) IOSurfaceGetBaseAddress(b.in_s[slot]);
            if (!in_base) { IOSurfaceUnlock(b.in_s[slot], 0, nullptr); return false; }
            const int32_t rs_b = b.in_row_stride_b;
            const int64_t n_tiles_c = (K + 3) / 4;
            auto pack_i8_blk = [&](size_t c_blk) {
                const int64_t c0 = (int64_t) c_blk * 4;
                const int64_t c_rem = std::min<int64_t>(4, K - c0);
                if (c_rem == 4) {
                    int8_t * d0 = in_base + (c0 + 0) * rs_b;
                    int8_t * d1 = in_base + (c0 + 1) * rs_b;
                    int8_t * d2 = in_base + (c0 + 2) * rs_b;
                    int8_t * d3 = in_base + (c0 + 3) * rs_b;
                    const float32x4_t vsc = vdupq_n_f32(inv_x_sc);
                    const int32x4_t   vlo = vdupq_n_s32(-127);
                    const int32x4_t   vhi = vdupq_n_s32( 127);
                    int64_t t = 0;
                    for (; t + 4 <= nt; t += 4) {
                        float32x4_t r0 = vmulq_f32(vld1q_f32(x_tile + (t + 0) * K + c0), vsc);
                        float32x4_t r1 = vmulq_f32(vld1q_f32(x_tile + (t + 1) * K + c0), vsc);
                        float32x4_t r2 = vmulq_f32(vld1q_f32(x_tile + (t + 2) * K + c0), vsc);
                        float32x4_t r3 = vmulq_f32(vld1q_f32(x_tile + (t + 3) * K + c0), vsc);
                        float32x4_t t0 = vtrn1q_f32(r0, r1);
                        float32x4_t t1 = vtrn2q_f32(r0, r1);
                        float32x4_t t2 = vtrn1q_f32(r2, r3);
                        float32x4_t t3 = vtrn2q_f32(r2, r3);
                        auto store4 = [&](int8_t * dst_p, float32x4_t vf) {
                            int32x4_t vi = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vf), vlo), vhi);
                            dst_p[0] = (int8_t) vgetq_lane_s32(vi, 0);
                            dst_p[1] = (int8_t) vgetq_lane_s32(vi, 1);
                            dst_p[2] = (int8_t) vgetq_lane_s32(vi, 2);
                            dst_p[3] = (int8_t) vgetq_lane_s32(vi, 3);
                        };
                        store4(d0 + t, vcombine_f32(vget_low_f32(t0),  vget_low_f32(t2)));
                        store4(d1 + t, vcombine_f32(vget_low_f32(t1),  vget_low_f32(t3)));
                        store4(d2 + t, vcombine_f32(vget_high_f32(t0), vget_high_f32(t2)));
                        store4(d3 + t, vcombine_f32(vget_high_f32(t1), vget_high_f32(t3)));
                    }
                    for (; t < nt; ++t) {
                        const float * sp = x_tile + t * K + c0;
                        d0[t] = (int8_t) std::clamp((int) std::lrintf(sp[0] * inv_x_sc), -127, 127);
                        d1[t] = (int8_t) std::clamp((int) std::lrintf(sp[1] * inv_x_sc), -127, 127);
                        d2[t] = (int8_t) std::clamp((int) std::lrintf(sp[2] * inv_x_sc), -127, 127);
                        d3[t] = (int8_t) std::clamp((int) std::lrintf(sp[3] * inv_x_sc), -127, 127);
                    }
                    if (nt < w_tile) {
                        const size_t pad = (size_t) (w_tile - nt);
                        std::memset(d0 + nt, 0, pad);
                        std::memset(d1 + nt, 0, pad);
                        std::memset(d2 + nt, 0, pad);
                        std::memset(d3 + nt, 0, pad);
                    }
                } else {
                    for (int64_t dc = 0; dc < c_rem; ++dc) {
                        int8_t * dst_c = in_base + (c0 + dc) * rs_b;
                        for (int64_t t = 0; t < nt; ++t) {
                            dst_c[t] = (int8_t) std::clamp((int) std::lrintf(x_tile[t * K + c0 + dc] * inv_x_sc), -127, 127);
                        }
                        if (nt < w_tile) std::memset(dst_c + nt, 0, (size_t) (w_tile - nt));
                    }
                }
            };
            if (nt * K >= 262144) {
                dispatch_apply((size_t) n_tiles_c, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), pack_i8_blk);
            } else {
                for (size_t cb = 0; cb < (size_t) n_tiles_c; ++cb) pack_i8_blk(cb);
            }
            IOSurfaceUnlock(b.in_s[slot], 0, nullptr);
            rt.pack_us.fetch_add((uint64_t) (ane_now_us() - tp0), std::memory_order_relaxed);
            return true;
        }
        const bool has_fixed_in = (size_t) proc_idx < b.in_fixed_scale.size() && b.in_fixed_scale[(size_t) proc_idx] > 0.0f;
        float inv_x_sc = 1.0f;
        if (has_fixed_in) {
            out_x_sc = 1.0f;
            inv_x_sc = b.in_fixed_scale[(size_t) proc_idx];
        } else if (b.mode == GGML_ANE_MODE_INT8_W8A16) {
            // Scale |x_f16| <= 0.125 (exact power-of-2 FP16 exponent shift: 0 precision loss, 8x headroom
            // below FP16 65504 output ceiling for large-K ViT projections)
            const float raw_sc = ane_compute_tile_scale(x_tile, (size_t) nt * (size_t) K); // mx / 16.0
            out_x_sc = raw_sc * 128.0f;
            if (out_x_sc <= 1e-12f) out_x_sc = 1.0f;
            inv_x_sc = 1.0f / out_x_sc;
        } else {
            out_x_sc = dynamic_x_scale ? ane_compute_tile_scale(x_tile, (size_t) nt * (size_t) K) : 1.0f;
            inv_x_sc = 1.0f / out_x_sc;
        }
        if (IOSurfaceLock(b.in_s[slot], 0, nullptr) != kIOReturnSuccess) return false;
        void * in_base = IOSurfaceGetBaseAddress(b.in_s[slot]);
        if (!in_base) { IOSurfaceUnlock(b.in_s[slot], 0, nullptr); return false; }
        ane_pack_f32_to_f16_T(x_tile, (__fp16 *) in_base, nt, K, w_tile, b.row_stride_h, inv_x_sc);
        if ((size_t) proc_idx < b.in_bias_val.size()) {
            __fp16 * b_row = ((__fp16 *) in_base) + K * b.row_stride_h;
            const __fp16 bv = (__fp16) b.in_bias_val[(size_t) proc_idx];
            for (int64_t t = 0; t < nt; ++t) b_row[t] = bv;
            if (nt < w_tile) std::memset(b_row + nt, 0, (size_t) (w_tile - nt) * sizeof(__fp16));
        }
        IOSurfaceUnlock(b.in_s[slot], 0, nullptr);
        rt.pack_us.fetch_add((uint64_t) (ane_now_us() - tp0), std::memory_order_relaxed);
        return true;
    };

    auto unpack_tile = [&](int slot, int64_t tile_idx, float x_sc) -> bool {
        const int64_t t_off = tile_idx * (int64_t) w_tile;
        const int64_t nt    = std::min<int64_t>(w_tile, n_tokens - t_off);
        float * y_tile      = out_f32 + t_off * O;
        const double tp1 = ane_now_us();
        if (IOSurfaceLock(b.out_s[slot], kIOSurfaceLockReadOnly, nullptr) != kIOReturnSuccess) return false;
        const void * out_base = IOSurfaceGetBaseAddress(b.out_s[slot]);
        if (!out_base) { IOSurfaceUnlock(b.out_s[slot], kIOSurfaceLockReadOnly, nullptr); return false; }
        const bool finite = ane_unpack_f16_T_to_f32((const __fp16 *) out_base,
                                                    y_tile, nt, O, b.row_stride_h, row_scales, x_sc);
        IOSurfaceUnlock(b.out_s[slot], kIOSurfaceLockReadOnly, nullptr);
        if (finite && (size_t) proc_idx < b.out_bias.size() && !b.out_bias[(size_t) proc_idx].empty()) {
            const float * ob = b.out_bias[(size_t) proc_idx].data();
            for (int64_t t = 0; t < nt; ++t) {
                float * yt = y_tile + t * O;
                int64_t o = 0;
                for (; o + 4 <= O; o += 4) vst1q_f32(yt + o, vaddq_f32(vld1q_f32(yt + o), vld1q_f32(ob + o)));
                for (; o < O; ++o) yt[o] += ob[o];
            }
        }
        rt.pack_us.fetch_add((uint64_t) (ane_now_us() - tp1), std::memory_order_relaxed);
        return finite;
    };

    if (!can_pipe) {
        for (int64_t ti = 0; ti < n_tiles; ++ti) {
            float x_sc = 1.0f;
            if (!pack_tile(0, ti, x_sc)) return false;
            if (!ane_eval_proc(bundle, proc_idx)) return false;
            if (!unpack_tile(0, ti, x_sc)) return false;
        }
        return true;
    }

    if (!ane_ensure_loaded(bundle)) return false;
    // If this single-procedure bundle had slot 0 pinned via cacheInference:YES, unmap before
    // submitting multi-slot async requests; fall back to sync if unmapping is unsupported.
    if (!b.req_mapped.empty() && b.req_mapped[0]) {
        if (!b.unmap_reqs_locked()) {
            for (int64_t ti = 0; ti < n_tiles; ++ti) {
                float x_sc = 1.0f;
                if (!pack_tile(0, ti, x_sc)) return false;
                if (!ane_eval_proc(bundle, proc_idx)) return false;
                if (!unpack_tile(0, ti, x_sc)) return false;
            }
            return true;
        }
    }

    @autoreleasepool {
        NSDictionary * opts = @{ rt.key_disable_fences: @YES, rt.key_fw_to_fw: @YES };

        struct AneAsyncState {
            std::shared_ptr<AneBundle> keep_bundle;
            NSMutableArray           * keep_reqs = nil;
            std::mutex                 reqs_mtx;
            std::atomic<int>           done{0};
            std::atomic<int>           err{0};
            std::atomic<int>           expected{INT32_MAX};
        };
        auto st = std::make_shared<AneAsyncState>();
        st->keep_bundle = bundle;
        st->keep_reqs   = [NSMutableArray arrayWithCapacity:(NSUInteger) n_tiles];
        void (^done_cb)(BOOL, NSError *) = ^(BOOL ok, NSError *) {
            if (!ok) st->err.fetch_add(1, std::memory_order_relaxed);
            const int cur_done = st->done.fetch_add(1, std::memory_order_acq_rel) + 1;
            if (cur_done >= st->expected.load(std::memory_order_acquire)) {
                std::lock_guard<std::mutex> rlk(st->reqs_mtx);
                [st->keep_reqs removeAllObjects];
            }
            st->keep_bundle->hw_inflight.fetch_sub(1, std::memory_order_acq_rel);
            auto & r = ane_rt();
            if (r.hw_inflight.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                std::lock_guard<std::mutex> lk(r.hw_inflight_mtx);
                r.hw_inflight_cv.notify_all();
            }
            (void) st;
        };

        uint64_t slot_sig[AneBundle::kPipeSlots]   = { 0, 0, 0, 0 };
        int64_t  slot_tile[AneBundle::kPipeSlots]  = { -1, -1, -1, -1 };
        float    slot_scale[AneBundle::kPipeSlots] = { 1.0f, 1.0f, 1.0f, 1.0f };
        int      submitted = 0;
        bool     all_ok    = true;

        auto wait_and_unpack_slot = [&](int slot) -> bool {
            if (slot_tile[slot] < 0) return true;
            const double tw0 = ane_now_us();
            BOOL w = ((BOOL(*)(id, SEL, uint64_t, uint64_t)) objc_msgSend)(
                b.shared_ev, @selector(waitUntilSignaledValue:timeoutMS:), slot_sig[slot], 2000ULL);
            rt.eval_us.fetch_add((uint64_t) (ane_now_us() - tw0), std::memory_order_relaxed);
            if (!w) {
                rt.load_broken.store(true, std::memory_order_release);
                return false;
            }
            const bool fin = unpack_tile(slot, slot_tile[slot], slot_scale[slot]);
            slot_tile[slot] = -1;
            return fin;
        };

        for (int64_t ti = 0; ti < n_tiles; ++ti) {
            const int slot = (int) (ti % active_slots);
            // Wait for tile (ti - active_slots) on this slot while keeping (active_slots - 1) tiles in flight!
            if (!wait_and_unpack_slot(slot)) { all_ok = false; break; }

            float x_sc = 1.0f;
            if (!pack_tile(slot, ti, x_sc)) { all_ok = false; break; }

            const uint64_t sig_val = ++b.ev_seq;
            id sig = ((id(*)(id, SEL, uint64_t, uint32_t, int64_t, id)) objc_msgSend)(
                (id) rt.cls_ane_sig,
                @selector(signalEventWithValue:symbolIndex:eventType:sharedEvent:),
                sig_val, 0u, 0LL, b.shared_ev);
            if (!sig) { all_ok = false; break; }
            id evs = ((id(*)(id, SEL, id, id)) objc_msgSend)(
                (id) rt.cls_ane_evs,
                @selector(sharedEventsWithSignalEvents:waitEvents:), @[sig], @[]);
            id rq = ((id(*)(id, SEL, id, id, id, id, id, id, id)) objc_msgSend)(
                (id) rt.cls_req,
                @selector(requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:),
                @[b.io_in[slot]], @[@0], @[b.io_out[slot]], @[@0], nil, nil, @(proc_idx));
            if (!evs || !rq) { all_ok = false; break; }
            ((void(*)(id, SEL, id)) objc_msgSend)(rq, @selector(setSharedEvents:), evs);
            ((void(*)(id, SEL, id)) objc_msgSend)(rq, @selector(setTransactionHandle:), @(sig_val));
            ((void(*)(id, SEL, id)) objc_msgSend)(rq, @selector(setCompletionHandler:), done_cb);
            [st->keep_reqs addObject:rq];

            b.hw_inflight.fetch_add(1, std::memory_order_acq_rel);
            rt.hw_inflight.fetch_add(1, std::memory_order_acq_rel);
            const double ts0 = ane_now_us();
            NSError * err = nil;
            BOOL ok = ((BOOL(*)(id, SEL, unsigned int, id, id, NSError **)) objc_msgSend)(
                b.model, @selector(evaluateWithQoS:options:request:error:), 21u, opts, rq, &err);
            rt.eval_us.fetch_add((uint64_t) (ane_now_us() - ts0), std::memory_order_relaxed);
            if (!ok) {
                b.hw_inflight.fetch_sub(1, std::memory_order_acq_rel);
                if (rt.hw_inflight.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                    std::lock_guard<std::mutex> lk(rt.hw_inflight_mtx);
                    rt.hw_inflight_cv.notify_all();
                }
                if (rt.stats) {
                    GGML_LOG_WARN("[ggml-ane] async eval proc=%d tile=%lld failed: %s\n",
                                  proc_idx, (long long) ti, err ? err.localizedDescription.UTF8String : "nil");
                }
                all_ok = false; break;
            }

            rt.n_evals.fetch_add(1, std::memory_order_relaxed);
            rt.n_async_evals.fetch_add(1, std::memory_order_relaxed);
            submitted++;
            slot_sig[slot]   = sig_val;
            slot_tile[slot]  = ti;
            slot_scale[slot] = x_sc;
        }

        // Drain remaining in-flight slots in submission order
        for (int pass = 0; pass < AneBundle::kPipeSlots; ++pass) {
            int oldest = -1;
            for (int s = 0; s < AneBundle::kPipeSlots; ++s) {
                if (slot_tile[s] >= 0 && (oldest < 0 || slot_tile[s] < slot_tile[oldest])) oldest = s;
            }
            if (oldest < 0) break;
            if (!wait_and_unpack_slot(oldest)) all_ok = false;
        }

        // Wait for H11ANEFrameReceiver::FrameDone callbacks; if any lag beyond 0.5s, latch load_broken
        // and leave st->keep_reqs retained until the last late callback sees cur_done >= expected and breaks the cycle!
        for (int sp = 0; sp < 100000 && st->done.load(std::memory_order_acquire) < submitted; ++sp) {
            usleep(5);
        }
        st->expected.store(submitted, std::memory_order_release);
        if (st->done.load(std::memory_order_acquire) >= submitted) {
            std::lock_guard<std::mutex> rlk(st->reqs_mtx);
            [st->keep_reqs removeAllObjects];
        } else {
            all_ok = false;
            rt.load_broken.store(true, std::memory_order_release);
        }
        if (st->err.load(std::memory_order_relaxed) != 0) all_ok = false;
        return all_ok;
    }
}

// Linear handle cache
struct LinearKey {
    const void * ptr;
    uint64_t     hash;
    int64_t      K;
    int64_t      M;
    int32_t      w_tile;
    int32_t      mode;

    bool operator==(const LinearKey & o) const {
        return ptr == o.ptr && hash == o.hash && K == o.K && M == o.M && w_tile == o.w_tile && mode == o.mode;
    }
};

struct LinearKeyHash {
    size_t operator()(const LinearKey & k) const {
        uint64_t h = (uint64_t) (uintptr_t) k.ptr ^ (k.hash * 0x9e3779b97f4a7c15ULL);
        h ^= (uint64_t) k.K * 0xbf58476d1ce4e5b9ULL;
        h ^= (uint64_t) k.M * 0x94d049bb133111ebULL;
        h ^= ((uint64_t) k.w_tile << 16) ^ (uint64_t) k.mode;
        return (size_t) (h ^ (h >> 32));
    }
};

static std::mutex g_linear_cache_mtx;
static std::unordered_map<LinearKey, AneProcHandle, LinearKeyHash> g_linear_cache;
static std::unordered_set<LinearKey, LinearKeyHash> g_failed_linear_keys;

static std::mutex g_reg_mtx;
static std::unordered_set<const struct ggml_tensor *> g_reg_linear_tensors;
static std::unordered_set<const void *>               g_reg_linear_data;
static std::vector<std::pair<const struct ggml_tensor *, const struct ggml_tensor *>> g_reg_gelu_pairs;

struct PendingLinearGroup {
    std::vector<const struct ggml_tensor *> weights;
    int32_t                                 w_tile;
    enum ggml_ane_weight_mode               mode;
};
static std::mutex g_pending_groups_mtx;
static std::vector<PendingLinearGroup> g_pending_groups;

static void ane_flush_pending_group_for(const struct ggml_tensor * t) {
    PendingLinearGroup matched;
    bool found = false;
    {
        std::lock_guard<std::mutex> lk(g_pending_groups_mtx);
        for (auto it = g_pending_groups.begin(); it != g_pending_groups.end(); ++it) {
            bool hit = false;
            for (const auto * w : it->weights) {
                if (w == t || (w && t && w->data && w->data == t->data)) { hit = true; break; }
            }
            if (hit) {
                matched = std::move(*it);
                g_pending_groups.erase(it);
                found = true;
                break;
            }
        }
    }
    if (found && !matched.weights.empty()) {
        ggml_ane_prewarm_linears(matched.weights.data(), matched.weights.size(), matched.w_tile, matched.mode);
    }
}

static enum ggml_ane_weight_mode ane_resolve_mode(int64_t K, int64_t M, enum ggml_ane_weight_mode mode) {
    const int ovr = ane_rt().linear_mode_ovr;
    if (ovr >= 0) {
        mode = (enum ggml_ane_weight_mode) ovr;
    }
    if (mode == GGML_ANE_MODE_AUTO) {
        // Fit <= 24 MiB SRAM in exact Dense FP16; compress > 12M weights (e.g. 4608x4608) with Palette256
        mode = (K * M > 12000000LL) ? GGML_ANE_MODE_PALETTE256 : GGML_ANE_MODE_DENSE;
    }
    if (mode == GGML_ANE_MODE_PALETTE16 && (K & 1) != 0) {
        mode = GGML_ANE_MODE_PALETTE256;
    }
    return mode;
}

static AneProcHandle ane_get_or_compile_linear(
        const struct ggml_tensor * src0,
        int32_t w_tile,
        enum ggml_ane_weight_mode mode) {
    const int64_t K = src0->ne[0], M = src0->ne[1];
    mode = ane_resolve_mode(K, M, mode);
    LinearKey key { src0->data, ane_hash_tensor(src0), K, M, w_tile, (int32_t) mode };
    {
        std::lock_guard<std::mutex> lk(g_linear_cache_mtx);
        if (g_failed_linear_keys.find(key) != g_failed_linear_keys.end()) return {};
        auto it = g_linear_cache.find(key);
        if (it != g_linear_cache.end()) return it->second;
    }

    ane_flush_pending_group_for(src0);
    {
        std::lock_guard<std::mutex> lk(g_linear_cache_mtx);
        if (g_failed_linear_keys.find(key) != g_failed_linear_keys.end()) return {};
        auto it = g_linear_cache.find(key);
        if (it != g_linear_cache.end()) return it->second;
    }

    std::vector<float> W_f32((size_t) M * (size_t) K);
    ane_dequant_tensor_to_f32(src0, W_f32.data());
    std::vector<PackedWeightSlice> slices;
    slices.push_back(ane_pack_weight_slice(W_f32.data(), M, K, mode));
    auto bundle = ane_compile_bundle(slices, K, M, w_tile, mode);
    if (!bundle) {
        std::lock_guard<std::mutex> lk(g_linear_cache_mtx);
        g_failed_linear_keys.insert(key);
        return {};
    }
    AneProcHandle h { bundle, 0 };

    std::lock_guard<std::mutex> lk(g_linear_cache_mtx);
    auto & slot = g_linear_cache[key];
    if (!slot.bundle) slot = h;
    return slot;
}

static void ane_dequant_1d_to_f32(const struct ggml_tensor * t, float * dst, int64_t n) {
    if (!t || !t->data) {
        std::memset(dst, 0, (size_t) n * sizeof(float));
        return;
    }
    if (t->type == GGML_TYPE_F32) {
        std::memcpy(dst, t->data, (size_t) n * sizeof(float));
        return;
    }
    const auto * traits = ggml_get_type_traits(t->type);
    traits->to_float(t->data, dst, n);
}

// Multi-chunk CoreML/MIL BLOBFILE v2 builder (64B file header + N * (64B chunk header + 64B-aligned fp16 data))
struct MilBlobBuilder {
    std::vector<uint8_t> buf;
    uint32_t count = 0;

    MilBlobBuilder() { buf.resize(64, 0); }

    uint64_t add_f16(const float * data, size_t n) {
        const size_t hdr_off    = (buf.size() + 63) & ~size_t(63);
        const size_t data_off   = hdr_off + 64;
        const size_t data_bytes = n * 2;
        buf.resize(data_off + ((data_bytes + 63) & ~size_t(63)), 0);
        const uint32_t sentinel = 0xDEADBEEFu;
        const uint32_t dtype    = 1; // fp16
        const uint64_t sz       = data_bytes;
        const uint64_t doff     = data_off;
        std::memcpy(&buf[hdr_off + 0],  &sentinel, 4);
        std::memcpy(&buf[hdr_off + 4],  &dtype,    4);
        std::memcpy(&buf[hdr_off + 8],  &sz,       8);
        std::memcpy(&buf[hdr_off + 16], &doff,     8);
        uint16_t * out = (uint16_t *) &buf[data_off];
        size_t i = 0;
        for (; i + 4 <= n; i += 4) {
            vst1_u16(out + i, vreinterpret_u16_f16(vcvt_f16_f32(vld1q_f32(data + i))));
        }
        for (; i < n; ++i) out[i] = f32_to_f16_bits(data[i]);
        count++;
        return (uint64_t) hdr_off;
    }

    NSData * finish() {
        const uint32_t ver = 2;
        std::memcpy(&buf[0], &count, 4);
        std::memcpy(&buf[4], &ver,   4);
        return [NSData dataWithBytes:buf.data() length:buf.size()];
    }
};

// Compiles a multi-function MIL program (n_procs functions sharing 1 ANE program slot + 1 IOSurface pair)
static std::shared_ptr<AneBundle> ane_compile_mil_bundle(
        const std::string & mil_text,
        NSData * wBlob,
        int64_t cin,
        int64_t cout,
        int32_t w_tile,
        size_t n_procs) {
    auto & rt = ane_rt();
    if (!rt.available || rt.load_broken.load(std::memory_order_acquire) || n_procs == 0 || !wBlob) {
        return nullptr;
    }

    @autoreleasepool {
        const double t0 = ane_now_us();
        auto bundle = std::make_shared<AneBundle>();
        bundle->cin             = cin;
        bundle->cout            = cout;
        bundle->w_tile          = w_tile;
        bundle->mode            = GGML_ANE_MODE_DENSE;
        bundle->allow_cache_map = false; // SwiGLU bundles may use FWToFWSignal SharedEvents (mapping triggers 0xf:0x9)
        bundle->row_stride_b    = w_tile * 2;
        bundle->row_stride_h    = w_tile;
        bundle->row_scales.resize(n_procs); // empty vectors -> scale 1.0 (exact FP16)

        NSData * milData = [NSData dataWithBytes:mil_text.data() length:mil_text.size()];
        NSDictionary * ws = @{@"@model_path/weights/w.bin": @{@"offset": @0, @"data": wBlob}};
        id desc = ((id(*)(id, SEL, id, id, id)) objc_msgSend)(
            (id) rt.cls_desc, @selector(modelWithMILText:weights:optionsPlist:), milData, ws, nil);
        if (!desc) return nullptr;

        id model = ((id(*)(id, SEL, id)) objc_msgSend)(
            (id) rt.cls_inmem, @selector(inMemoryModelWithDescriptor:), desc);
        if (!model) return nullptr;

        {
            std::lock_guard<std::mutex> clk(g_compile_mtx);
            AneCompileFlock flk;
            NSString * hex = ((id(*)(id, SEL)) objc_msgSend)(model, @selector(hexStringIdentifier));
            NSString * td  = [NSTemporaryDirectory() stringByAppendingPathComponent:hex];
            NSFileManager * fm = [NSFileManager defaultManager];
            BOOL dir_ok = [fm createDirectoryAtPath:[td stringByAppendingPathComponent:@"weights"]
                withIntermediateDirectories:YES attributes:nil error:nil];
            BOOL w1_ok  = dir_ok && [milData writeToFile:[td stringByAppendingPathComponent:@"model.mil"] atomically:YES];
            BOOL w2_ok  = w1_ok  && [wBlob   writeToFile:[td stringByAppendingPathComponent:@"weights/w.bin"] atomically:YES];
            if (!w2_ok) {
                [fm removeItemAtPath:td error:nil];
                return nullptr;
            }

            NSError * err = nil;
            BOOL ok = ((BOOL(*)(id, SEL, unsigned int, id, NSError **)) objc_msgSend)(
                model, @selector(compileWithQoS:options:error:), 21u, @{}, &err);
            if (!ok) {
                if (rt.stats) {
                    std::fprintf(stderr, "[ggml-ane] MIL compile FAIL cin=%lld cout=%lld W=%d n_proc=%zu: %s\n",
                                 (long long) cin, (long long) cout, w_tile, n_procs,
                                 err ? err.localizedDescription.UTF8String : "nil");
                }
                [fm removeItemAtPath:td error:nil];
                return nullptr;
            }

            bundle->model = model;
            if (!ane_ensure_loaded(bundle)) {
                [fm removeItemAtPath:td error:nil];
                return nullptr;
            }
            [fm removeItemAtPath:td error:nil];
        }

        if (!ane_init_bundle_io(bundle, (size_t) cin * (size_t) bundle->row_stride_b,
                                (size_t) cout * (size_t) bundle->row_stride_b, n_procs)) {
            return nullptr;
        }

        rt.n_bundles.fetch_add(1, std::memory_order_relaxed);
        rt.n_compiles.fetch_add(n_procs, std::memory_order_relaxed);
        rt.compile_us.fetch_add((uint64_t) (ane_now_us() - t0), std::memory_order_relaxed);
        return bundle;
    }
}

// Single-dispatch hardware-fused MIL SwiGLU FFN handle (1 ANE dispatch, 0 CPU exp/SiLU, 1 slot per 40 layers!)
struct SwigluPair {
    AneProcHandle fused;
    int64_t K      = 0;
    int64_t H      = 0;
    int32_t w_tile = 0;
};

struct SwigluKey {
    const void * pg;
    const void * pu;
    const void * pd;
    uint64_t     h_all;
    int32_t      w_tile;
    int32_t      mode;

    bool operator==(const SwigluKey & o) const {
        return pg == o.pg && pu == o.pu && pd == o.pd && h_all == o.h_all && w_tile == o.w_tile && mode == o.mode;
    }
};

struct SwigluKeyHash {
    size_t operator()(const SwigluKey & k) const {
        uint64_t h = (uint64_t) (uintptr_t) k.pg ^ ((uint64_t) (uintptr_t) k.pu << 7) ^ ((uint64_t) (uintptr_t) k.pd << 13);
        h ^= k.h_all ^ ((uint64_t) k.w_tile << 16) ^ (uint64_t) k.mode;
        return (size_t) (h ^ (h >> 32));
    }
};

static inline SwigluKey ane_make_swiglu_key(
        const struct ggml_tensor * wg,
        const struct ggml_tensor * wu,
        const struct ggml_tensor * wd,
        int32_t w_tile,
        enum ggml_ane_weight_mode mode) {
    uint64_t h = ane_hash_tensor(wg);
    h ^= ane_hash_tensor(wu) * 0x9e3779b97f4a7c15ULL;
    h ^= ane_hash_tensor(wd) * 0xbf58476d1ce4e5b9ULL;
    return SwigluKey { wg->data, wu->data, wd->data, h, w_tile, (int32_t) mode };
}

static std::mutex g_swiglu_cache_mtx;
static std::unordered_map<SwigluKey, std::shared_ptr<SwigluPair>, SwigluKeyHash> g_swiglu_cache;
static std::unordered_set<SwigluKey, SwigluKeyHash> g_failed_swiglu_keys;

static std::shared_ptr<SwigluPair> ane_get_or_compile_swiglu(
        const struct ggml_tensor * w_gate,
        const struct ggml_tensor * w_up,
        const struct ggml_tensor * w_down,
        int32_t w_tile,
        enum ggml_ane_weight_mode mode) {
    if (!w_gate || !w_up || !w_down) return nullptr;
    const int64_t K = w_gate->ne[0], H = w_gate->ne[1];
    if (w_up->ne[0] != K || w_up->ne[1] != H || w_down->ne[0] != H || w_down->ne[1] != K) return nullptr;
    w_tile = (w_tile + 31) & ~31; // MIL 64B-aligned spatial width

    SwigluKey key = ane_make_swiglu_key(w_gate, w_up, w_down, w_tile, mode);
    {
        std::lock_guard<std::mutex> lk(g_swiglu_cache_mtx);
        if (g_failed_swiglu_keys.find(key) != g_failed_swiglu_keys.end()) return nullptr;
        auto it = g_swiglu_cache.find(key);
        if (it != g_swiglu_cache.end()) return it->second;
    }

    const struct ggml_tensor * gs[1] = { w_gate };
    const struct ggml_tensor * us[1] = { w_up };
    const struct ggml_tensor * ds[1] = { w_down };
    if (!ggml_ane_swiglu_ffn_prewarm_batch(gs, us, ds, 1, w_tile, mode)) return nullptr;

    std::lock_guard<std::mutex> lk(g_swiglu_cache_mtx);
    auto it = g_swiglu_cache.find(key);
    return (it != g_swiglu_cache.end()) ? it->second : nullptr;
}

static bool ane_run_swiglu_pair(SwigluPair & pair, const float * x_f32, float * out_f32, int64_t n_tokens) {
    auto & b = pair.fused.bundle;
    const int proc_idx = pair.fused.proc_idx;
    if (!b || !b->in_s[0] || !b->out_s[0] || proc_idx < 0 || (size_t) proc_idx >= b->reqs.size()) return false;

    std::lock_guard<std::mutex> lk(b->eval_mtx);
    return ane_eval_tiles_locked(b, proc_idx, x_f32, out_f32, n_tokens, pair.K, pair.K, pair.w_tile, nullptr, false);
}

// Single-dispatch hardware-fused MIL GeLU MLP + Bias cache (for mmproj ViT MLPs & merger!)
struct GeluMlpHandle {
    AneProcHandle fused;
    int64_t K = 0, H = 0, O = 0;
    int32_t w_tile = 0;
};

struct GeluMlpKey {
    const void * pu;
    const void * pd;
    const void * pbu;
    const void * pbd;
    uint64_t     h_all;
    int32_t      w_tile;

    bool operator==(const GeluMlpKey & o) const {
        return pu == o.pu && pd == o.pd && pbu == o.pbu && pbd == o.pbd && h_all == o.h_all && w_tile == o.w_tile;
    }
};

struct GeluMlpKeyHash {
    size_t operator()(const GeluMlpKey & k) const {
        uint64_t h = (uint64_t) (uintptr_t) k.pu ^ ((uint64_t) (uintptr_t) k.pd << 7) ^
                     ((uint64_t) (uintptr_t) k.pbu << 13) ^ ((uint64_t) (uintptr_t) k.pbd << 19);
        h ^= k.h_all ^ ((uint64_t) k.w_tile << 16);
        return (size_t) (h ^ (h >> 32));
    }
};

static inline GeluMlpKey ane_make_gelu_key(
        const struct ggml_tensor * wu,
        const struct ggml_tensor * bu,
        const struct ggml_tensor * wd,
        const struct ggml_tensor * bd,
        int32_t w_tile) {
    uint64_t h = ane_hash_tensor(wu);
    h ^= ane_hash_tensor(wd) * 0x9e3779b97f4a7c15ULL;
    if (bu) h ^= ane_hash_tensor(bu) * 0xbf58476d1ce4e5b9ULL;
    if (bd) h ^= ane_hash_tensor(bd) * 0x94d049bb133111ebULL;
    return GeluMlpKey { wu->data, wd->data, bu ? bu->data : nullptr, bd ? bd->data : nullptr, h, w_tile };
}

struct PendingGeluMlpGroup {
    std::vector<const struct ggml_tensor *> ups, bup, dns, bdn;
    int32_t w_tile = 256;
};

static std::mutex g_gelu_cache_mtx;
static std::unordered_map<GeluMlpKey, GeluMlpHandle, GeluMlpKeyHash> g_gelu_cache;
static std::unordered_set<GeluMlpKey, GeluMlpKeyHash> g_failed_gelu_keys;
static std::mutex g_pending_gelu_mtx;
static std::vector<PendingGeluMlpGroup> g_pending_gelu_groups;

static bool ane_compile_gelu_mlp_batch(
        const struct ggml_tensor * const * w_ups,
        const struct ggml_tensor * const * b_ups,
        const struct ggml_tensor * const * w_downs,
        const struct ggml_tensor * const * b_downs,
        size_t n_layers,
        int32_t w_tile) {
    if (!ggml_ane_available() || n_layers == 0) return false;
    w_tile = (w_tile + 31) & ~31;

    struct ShapeGrp {
        int64_t K, H, O;
        std::vector<size_t> idxs;
        std::vector<GeluMlpKey> keys;
    };
    std::vector<ShapeGrp> groups;
    {
        std::lock_guard<std::mutex> lk(g_gelu_cache_mtx);
        for (size_t i = 0; i < n_layers; ++i) {
            const auto * wu = w_ups[i];
            const auto * wd = w_downs[i];
            const auto * bu = b_ups ? b_ups[i] : nullptr;
            const auto * bd = b_downs ? b_downs[i] : nullptr;
            if (!wu || !wd || !wu->data || !wd->data) continue;
            const int64_t K = wu->ne[0], H = wu->ne[1], O = wd->ne[1];
            if (wd->ne[0] != H) continue;
            GeluMlpKey key = ane_make_gelu_key(wu, bu, wd, bd, w_tile);
            if (g_failed_gelu_keys.find(key) != g_failed_gelu_keys.end()) continue;
            if (g_gelu_cache.find(key) != g_gelu_cache.end()) continue;
            ShapeGrp * grp = nullptr;
            bool dup = false;
            for (auto & g : groups) {
                if (g.K == K && g.H == H && g.O == O) {
                    grp = &g;
                    for (auto & ek : g.keys) { if (ek == key) { dup = true; break; } }
                    break;
                }
            }
            if (dup) continue;
            if (!grp) { groups.push_back(ShapeGrp { K, H, O, {}, {} }); grp = &groups.back(); }
            grp->idxs.push_back(i);
            grp->keys.push_back(key);
        }
    }

    constexpr size_t MAX_PROCS = 32;
    auto & rt = ane_rt();
    for (auto & g : groups) {
        if (!ggml_ane_available()) break;
        size_t off = 0;
        std::vector<float> Wu((size_t) g.H * (size_t) g.K);
        std::vector<float> Bu((size_t) g.H);
        std::vector<float> Wd((size_t) g.O * (size_t) g.H);
        std::vector<float> Bd((size_t) g.O);
        while (off < g.idxs.size() && ggml_ane_available()) {
            const size_t cnt = std::min(MAX_PROCS, g.idxs.size() - off);
            std::shared_ptr<AneBundle> bundle;

            // Patch 0102: Native ANECIR v1.0.9 INT8_W8A16 3-unit GeLU MLP (c0(Int8, K+1->H) -> Neuron(GELU) -> c1(Int8, H->O)).
            // Halves ViT MLP weight traffic (535 -> 267 MiB across 27 layers, ~1.56x faster per tile) while
            // keeping per-row Wd scales & exact FP32 output biases on unpack; falls back to MIL FP16 if disabled/failed.
            if (rt.gelu_int8) {
                @autoreleasepool {
                    const double t0 = ane_now_us();
                    const int64_t K1 = g.K + 1;
                    const int32_t stride_b = (w_tile * 2 + 63) & ~63;
                    const int64_t in_d  = K1 * (int64_t) stride_b;
                    const int64_t out_d = g.O * (int64_t) stride_b;
                    auto pad64 = [](size_t n) { return (n + 63) & ~size_t(63); };
                    const size_t wu_bytes = pad64((size_t) g.H * (size_t) K1);
                    const size_t wd_bytes = pad64((size_t) g.O * (size_t) g.H);
                    const size_t per_proc_bytes = wu_bytes + wd_bytes;
                    NSMutableData * wData = [NSMutableData dataWithLength:std::max<size_t>(64, per_proc_bytes * cnt)];
                    uint8_t * wBuf = (uint8_t *) wData.mutableBytes;

                    auto cand = std::make_shared<AneBundle>();
                    cand->cin             = g.K;
                    cand->cout            = g.O;
                    cand->w_tile          = w_tile;
                    cand->mode            = GGML_ANE_MODE_INT8_W8A16;
                    cand->row_stride_b    = stride_b;
                    cand->row_stride_h    = stride_b / 2;
                    cand->in_row_stride_b = stride_b;
                    cand->row_scales.resize(cnt);
                    cand->in_fixed_scale.resize(cnt, 1.0f);
                    cand->in_bias_val.resize(cnt, 0.0f);
                    cand->out_bias.resize(cnt);

                    NSMutableArray * netNames = [NSMutableArray arrayWithCapacity:cnt];
                    NSMutableArray * procList = [NSMutableArray arrayWithCapacity:cnt];
                    NSMutableDictionary * plist = [@{
                        @"Version":     @"1.0.9",
                        @"BinaryPoint": @(rt.bp),
                        @"Weights":     @[@"weights.bin"],
                    } mutableCopy];

                    for (size_t k = 0; k < cnt; ++k) {
                        const size_t li = g.idxs[off + k];
                        ane_dequant_tensor_to_f32(w_ups[li],   Wu.data());
                        ane_dequant_1d_to_f32(b_ups ? b_ups[li] : nullptr, Bu.data(), g.H);
                        ane_dequant_tensor_to_f32(w_downs[li], Wd.data());
                        ane_dequant_1d_to_f32(b_downs ? b_downs[li] : nullptr, Bd.data(), g.O);

                        const size_t wu_off = k * per_proc_bytes;
                        const size_t wd_off = wu_off + wu_bytes;

                        float mx_u = 0.0f, mx_bu = 0.0f;
                        for (float v : Wu) { float a = std::fabs(v); if (a > mx_u)  mx_u  = a; }
                        for (float v : Bu) { float a = std::fabs(v); if (a > mx_bu) mx_bu = a; }
                        const float su      = (mx_u  > 1e-12f) ? (mx_u  / 127.0f) : 1.0f;
                        const float inv_su  = (mx_u  > 1e-12f) ? (127.0f / mx_u)  : 0.0f;
                        const float sb_in   = (mx_bu > 1e-12f) ? (mx_bu / 127.0f) : 0.0f;
                        const float inv_sbu = (mx_bu > 1e-12f) ? (127.0f / mx_bu) : 0.0f;
                        cand->in_fixed_scale[k] = su;
                        cand->in_bias_val[k]    = sb_in;

                        int8_t * wuq = (int8_t *) (wBuf + wu_off);
                        dispatch_apply((size_t) g.H, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t j) {
                            const float * row = Wu.data() + j * (size_t) g.K;
                            int8_t * dst_r    = wuq + j * (size_t) K1;
                            for (int64_t c = 0; c < g.K; ++c) {
                                dst_r[c] = (int8_t) std::clamp((int) std::lrintf(row[c] * inv_su), -127, 127);
                            }
                            dst_r[g.K] = (int8_t) std::clamp((int) std::lrintf(Bu[j] * inv_sbu), -127, 127);
                        });

                        cand->row_scales[k].resize((size_t) g.O);
                        cand->out_bias[k] = Bd;
                        float * sd_ptr = cand->row_scales[k].data();
                        int8_t * wdq = (int8_t *) (wBuf + wd_off);
                        dispatch_apply((size_t) g.O, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t o) {
                            const float * row = Wd.data() + o * (size_t) g.H;
                            float mx = 0.0f;
                            for (int64_t j = 0; j < g.H; ++j) { float a = std::fabs(row[j]); if (a > mx) mx = a; }
                            const float sc  = (mx > 1e-12f) ? (mx / 127.0f) : 1.0f;
                            const float inv = (mx > 1e-12f) ? (127.0f / mx) : 0.0f;
                            sd_ptr[o] = sc;
                            int8_t * dst_r = wdq + o * (size_t) g.H;
                            for (int64_t j = 0; j < g.H; ++j) {
                                dst_r[j] = (int8_t) std::clamp((int) std::lrintf(row[j] * inv), -127, 127);
                            }
                        });

                        NSString * netName  = [NSString stringWithFormat:@"net_%03zu", k];
                        NSString * procName = [NSString stringWithFormat:@"p_%03zu", k];
                        [netNames addObject:netName];
                        NSDictionary * c0 = @{
                            @"Name": @"c0", @"Type": @"Conv", @"Bottom": @[@"x"],
                            @"InputType": @"Float16", @"OutputType": @"Float16",
                            @"OutputChannels": @(g.H), @"NumGroups": @1,
                            @"KernelMode": @"Dense", @"KernelType": @"Int8",
                            @"Params": @{
                                @"Type": @"Conv", @"KernelMode": @"Dense", @"KernelType": @"Int8",
                                @"KernelWidth": @1, @"KernelHeight": @1, @"Step": @[@1, @1],
                                @"PadTop": @0, @"PadBot": @0, @"PadLeft": @0, @"PadRight": @0,
                                @"KernelIndex": @0, @"KernelOffset": @(wu_off),
                                @"KernelCoeffCount": @((size_t) g.H * (size_t) K1),
                            },
                        };
                        NSDictionary * a0 = @{
                            @"Name": @"a0", @"Type": @"Neuron", @"Bottom": @[@"c0"],
                            @"InputType": @"Float16", @"OutputType": @"Float16",
                            @"Params": @{ @"Type": @"GELU" },
                        };
                        NSDictionary * c1 = @{
                            @"Name": @"c1", @"Type": @"Conv", @"Bottom": @[@"a0"],
                            @"InputType": @"Float16", @"OutputType": @"Float16",
                            @"OutputChannels": @(g.O), @"NumGroups": @1,
                            @"KernelMode": @"Dense", @"KernelType": @"Int8",
                            @"Params": @{
                                @"Type": @"Conv", @"KernelMode": @"Dense", @"KernelType": @"Int8",
                                @"KernelWidth": @1, @"KernelHeight": @1, @"Step": @[@1, @1],
                                @"PadTop": @0, @"PadBot": @0, @"PadLeft": @0, @"PadRight": @0,
                                @"KernelIndex": @0, @"KernelOffset": @(wd_off),
                                @"KernelCoeffCount": @((size_t) g.O * (size_t) g.H),
                            },
                        };
                        plist[netName] = @{
                            @"Name": netName, @"Weights": @[@"weights.bin"],
                            @"Units": @[@"c0", @"a0", @"c1"],
                            @"c0": c0, @"a0": a0, @"c1": c1,
                        };
                        [procList addObject:@{
                            @"Name": procName,
                            @"OperationList": @[ @{ @"OperationName": @"0", @"NetworkName": netName } ],
                            @"InputList": @[ @{
                                @"OperationName": @"0", @"Name": @"c0", @"InputName": @"x",
                                @"InputChannels": @(K1), @"InputHeight": @1, @"InputWidth": @(w_tile),
                                @"InputDepth": @1, @"BatchSize": @1, @"InputType": @"Float16", @"InputInterleave": @1,
                                @"InputRowStride": @(stride_b), @"InputPlaneStride": @(stride_b),
                                @"InputDepthStride": @(in_d), @"InputBatchStride": @(in_d),
                            } ],
                            @"OutputList": @[ @{
                                @"OperationName": @"0", @"Name": @"c1", @"OutputName": @"y",
                                @"OutputType": @"Float16", @"OutputInterleave": @1,
                                @"OutputRowStride": @(stride_b), @"OutputPlaneStride": @(stride_b),
                                @"OutputDepthStride": @(out_d), @"OutputBatchStride": @(out_d),
                            } ],
                        }];
                    }

                    plist[@"Networks"]      = netNames;
                    plist[@"ProcedureList"] = procList;

                    NSError * err = nil;
                    NSData * pd = [NSPropertyListSerialization dataWithPropertyList:plist
                        format:NSPropertyListBinaryFormat_v1_0 options:0 error:&err];
                    if (pd) {
                        id desc = ((id(*)(id, SEL, id, id, id)) objc_msgSend)(
                            (id) rt.cls_desc, @selector(modelWithNetworkDescription:weights:optionsPlist:),
                            pd, @{@"weights.bin": @{@"offset": @0, @"data": wData}}, nil);
                        id model = desc ? ((id(*)(id, SEL, id)) objc_msgSend)(
                            (id) rt.cls_inmem, @selector(inMemoryModelWithDescriptor:), desc) : nil;
                        if (model) {
                            bool compiled = false;
                            {
                                std::lock_guard<std::mutex> clk(g_compile_mtx);
                                AneCompileFlock flk;
                                NSString * hex = ((id(*)(id, SEL)) objc_msgSend)(model, @selector(hexStringIdentifier));
                                NSString * td  = [NSTemporaryDirectory() stringByAppendingPathComponent:hex];
                                NSFileManager * fm = [NSFileManager defaultManager];
                                BOOL dir_ok = [fm createDirectoryAtPath:td withIntermediateDirectories:YES attributes:nil error:nil];
                                BOOL w1_ok  = dir_ok && [pd    writeToFile:[td stringByAppendingPathComponent:@"net.plist"]   atomically:YES];
                                BOOL w2_ok  = w1_ok  && [wData writeToFile:[td stringByAppendingPathComponent:@"weights.bin"] atomically:YES];
                                BOOL ok = w2_ok && ((BOOL(*)(id, SEL, unsigned int, id, NSError **)) objc_msgSend)(
                                    model, @selector(compileWithQoS:options:error:), 21u, @{}, &err);
                                if (ok) {
                                    cand->model = model;
                                    compiled = ane_ensure_loaded(cand);
                                }
                                [fm removeItemAtPath:td error:nil];
                            }
                            if (compiled && ane_init_bundle_io(cand, (size_t) in_d, (size_t) out_d, cnt)) {
                                rt.n_bundles.fetch_add(1, std::memory_order_relaxed);
                                rt.n_compiles.fetch_add(cnt, std::memory_order_relaxed);
                                rt.compile_us.fetch_add((uint64_t) (ane_now_us() - t0), std::memory_order_relaxed);
                                bundle = cand;
                            }
                        }
                    }
                }
            }

            if (!bundle) {
                MilBlobBuilder bb;
                std::ostringstream ss;
                ss << "program(1.3)\n"
                   << "[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}, {\"coremlc-version\", \"3505.4.1\"}, {\"coremltools-component-milinternal\", \"\"}, {\"coremltools-version\", \"9.0\"}})]\n"
                   << "{\n";
                for (size_t k = 0; k < cnt; ++k) {
                    const size_t li = g.idxs[off + k];
                    ane_dequant_tensor_to_f32(w_ups[li],   Wu.data());
                    ane_dequant_1d_to_f32(b_ups ? b_ups[li] : nullptr, Bu.data(), g.H);
                    ane_dequant_tensor_to_f32(w_downs[li], Wd.data());
                    ane_dequant_1d_to_f32(b_downs ? b_downs[li] : nullptr, Bd.data(), g.O);
                    const uint64_t owu = bb.add_f16(Wu.data(), Wu.size());
                    const uint64_t obu = bb.add_f16(Bu.data(), Bu.size());
                    const uint64_t owd = bb.add_f16(Wd.data(), Wd.size());
                    const uint64_t obd = bb.add_f16(Bd.data(), Bd.size());
                    char fn_buf[16];
                    if (k == 0) std::snprintf(fn_buf, sizeof(fn_buf), "main");
                    else        std::snprintf(fn_buf, sizeof(fn_buf), "p_%03zu", k);
                    const std::string fn(fn_buf);
                    ss << "  func " << fn << "<ios17>(tensor<fp16, [1, " << g.K << ", 1, " << w_tile << "]> x) {\n"
                       << "    string pt = const()[name=string(\"pt\"), val=string(\"valid\")];\n"
                       << "    tensor<int32, [2]> st = const()[name=string(\"st\"), val=tensor<int32, [2]>([1, 1])];\n"
                       << "    tensor<int32, [4]> pd = const()[name=string(\"pd\"), val=tensor<int32, [4]>([0, 0, 0, 0])];\n"
                       << "    tensor<int32, [2]> dl = const()[name=string(\"dl\"), val=tensor<int32, [2]>([1, 1])];\n"
                       << "    int32 gr = const()[name=string(\"gr\"), val=int32(1)];\n"
                       << "    string gm = const()[name=string(\"gm\"), val=string(\"TANH_APPROXIMATION\")];\n"
                       << "    tensor<fp16, [" << g.H << ", " << g.K << ", 1, 1]> Wu = const()[name=string(\"Wu\"), val=tensor<fp16, [" << g.H << ", " << g.K << ", 1, 1]>(BLOBFILE(path=string(\"@model_path/weights/w.bin\"), offset=uint64(" << owu << ")))];\n"
                       << "    tensor<fp16, [" << g.H << "]> Bu = const()[name=string(\"Bu\"), val=tensor<fp16, [" << g.H << "]>(BLOBFILE(path=string(\"@model_path/weights/w.bin\"), offset=uint64(" << obu << ")))];\n"
                       << "    tensor<fp16, [" << g.O << ", " << g.H << ", 1, 1]> Wd = const()[name=string(\"Wd\"), val=tensor<fp16, [" << g.O << ", " << g.H << ", 1, 1]>(BLOBFILE(path=string(\"@model_path/weights/w.bin\"), offset=uint64(" << owd << ")))];\n"
                       << "    tensor<fp16, [" << g.O << "]> Bd = const()[name=string(\"Bd\"), val=tensor<fp16, [" << g.O << "]>(BLOBFILE(path=string(\"@model_path/weights/w.bin\"), offset=uint64(" << obd << ")))];\n"
                       << "    tensor<fp16, [1, " << g.H << ", 1, " << w_tile << "]> u = conv(bias=Bu, dilations=dl, groups=gr, pad=pd, pad_type=pt, strides=st, weight=Wu, x=x)[name=string(\"cu\")];\n"
                       << "    tensor<fp16, [1, " << g.H << ", 1, " << w_tile << "]> h = gelu(mode=gm, x=u)[name=string(\"act\")];\n"
                       << "    tensor<fp16, [1, " << g.O << ", 1, " << w_tile << "]> y = conv(bias=Bd, dilations=dl, groups=gr, pad=pd, pad_type=pt, strides=st, weight=Wd, x=h)[name=string(\"cd\")];\n"
                       << "  } -> (y);\n";
                }
                ss << "}\n";
                NSData * wBlob = bb.finish();
                bundle = ane_compile_mil_bundle(ss.str(), wBlob, g.K, g.O, w_tile, cnt);
            }
            if (!bundle) {
                std::lock_guard<std::mutex> lk(g_gelu_cache_mtx);
                for (size_t k = 0; k < cnt; ++k) g_failed_gelu_keys.insert(g.keys[off + k]);
                return false;
            }
            std::lock_guard<std::mutex> lk(g_gelu_cache_mtx);
            for (size_t k = 0; k < cnt; ++k) {
                g_gelu_cache[g.keys[off + k]] = GeluMlpHandle { AneProcHandle { bundle, (int) k }, g.K, g.H, g.O, w_tile };
            }
            off += cnt;
        }
    }
    return true;
}

static void ane_flush_pending_gelu_for(const struct ggml_tensor * wu) {
    PendingGeluMlpGroup matched;
    bool found = false;
    {
        std::lock_guard<std::mutex> lk(g_pending_gelu_mtx);
        for (auto it = g_pending_gelu_groups.begin(); it != g_pending_gelu_groups.end(); ++it) {
            if (std::find(it->ups.begin(), it->ups.end(), wu) != it->ups.end()) {
                matched = std::move(*it);
                g_pending_gelu_groups.erase(it);
                found = true;
                break;
            }
        }
    }
    if (found && !matched.ups.empty()) {
        ane_compile_gelu_mlp_batch(matched.ups.data(), matched.bup.data(), matched.dns.data(), matched.bdn.data(),
                                   matched.ups.size(), matched.w_tile);
    }
}

} // namespace

extern "C" {

bool ggml_ane_available(void) {
    ane_init_once();
    auto & rt = ane_rt();
    return rt.available && !rt.load_broken.load(std::memory_order_acquire);
}

void ggml_ane_register_linear_group(
        const struct ggml_tensor * const * weights,
        size_t                             n_weights,
        int32_t                            w_tile,
        enum ggml_ane_weight_mode          mode) {
    ane_init_once();
    if (!weights || n_weights == 0) return;
    {
        std::lock_guard<std::mutex> rlk(g_reg_mtx);
        for (size_t i = 0; i < n_weights; ++i) {
            if (weights[i]) {
                g_reg_linear_tensors.insert(weights[i]);
                if (weights[i]->data) g_reg_linear_data.insert(weights[i]->data);
            }
        }
    }
    std::lock_guard<std::mutex> lk(g_pending_groups_mtx);
    PendingLinearGroup grp;
    grp.weights.assign(weights, weights + n_weights);
    grp.w_tile = w_tile;
    grp.mode   = mode;
    g_pending_groups.push_back(std::move(grp));
}

bool ggml_ane_is_registered_linear(const struct ggml_tensor * weight) {
    if (!weight) return false;
    std::lock_guard<std::mutex> rlk(g_reg_mtx);
    if (g_reg_linear_tensors.find(weight) != g_reg_linear_tensors.end()) return true;
    return weight->data && g_reg_linear_data.find(weight->data) != g_reg_linear_data.end();
}

bool ggml_ane_is_registered_gelu_mlp(
        const struct ggml_tensor * w_up,
        const struct ggml_tensor * w_down) {
    if (!w_up || !w_down) return false;
    std::lock_guard<std::mutex> rlk(g_reg_mtx);
    for (const auto & pr : g_reg_gelu_pairs) {
        if ((pr.first == w_up && pr.second == w_down) ||
            (pr.first && pr.second && pr.first->data == w_up->data && pr.second->data == w_down->data)) {
            return true;
        }
    }
    return false;
}

void ggml_ane_unregister_tensors(
        const struct ggml_tensor * const * weights,
        size_t                             n_weights) {
    if (!weights || n_weights == 0) return;
    ggml_ane_async_barrier();
    std::unordered_set<const struct ggml_tensor *> tset;
    std::unordered_set<const void *> dset;
    tset.reserve(n_weights * 2);
    dset.reserve(n_weights * 2);
    for (size_t i = 0; i < n_weights; ++i) {
        if (weights[i]) {
            tset.insert(weights[i]);
            if (weights[i]->data) dset.insert(weights[i]->data);
        }
    }
    auto match_t = [&](const struct ggml_tensor * t) -> bool {
        return t && (tset.find(t) != tset.end() || (t->data && dset.find(t->data) != dset.end()));
    };
    {
        std::lock_guard<std::mutex> rlk(g_reg_mtx);
        for (const auto * t : tset) g_reg_linear_tensors.erase(t);
        for (const void * d : dset) g_reg_linear_data.erase(d);
        g_reg_gelu_pairs.erase(
            std::remove_if(g_reg_gelu_pairs.begin(), g_reg_gelu_pairs.end(),
                           [&](const auto & pr) { return match_t(pr.first) || match_t(pr.second); }),
            g_reg_gelu_pairs.end());
    }
    {
        std::lock_guard<std::mutex> lk(g_pending_groups_mtx);
        for (auto & grp : g_pending_groups) {
            grp.weights.erase(
                std::remove_if(grp.weights.begin(), grp.weights.end(), match_t),
                grp.weights.end());
        }
        g_pending_groups.erase(
            std::remove_if(g_pending_groups.begin(), g_pending_groups.end(),
                           [](const auto & grp) { return grp.weights.empty(); }),
            g_pending_groups.end());
    }
    {
        std::lock_guard<std::mutex> lk(g_pending_gelu_mtx);
        g_pending_gelu_groups.erase(
            std::remove_if(g_pending_gelu_groups.begin(), g_pending_gelu_groups.end(),
                           [&](const auto & grp) {
                               for (size_t i = 0; i < grp.ups.size(); ++i) {
                                   if (match_t(grp.ups[i]) || match_t(grp.dns[i])) return true;
                               }
                               return false;
                           }),
            g_pending_gelu_groups.end());
    }
    {
        std::lock_guard<std::mutex> lk(g_linear_cache_mtx);
        for (auto it = g_linear_cache.begin(); it != g_linear_cache.end(); ) {
            if (dset.find(it->first.ptr) != dset.end()) it = g_linear_cache.erase(it);
            else ++it;
        }
        for (auto it = g_failed_linear_keys.begin(); it != g_failed_linear_keys.end(); ) {
            if (dset.find(it->ptr) != dset.end()) it = g_failed_linear_keys.erase(it);
            else ++it;
        }
    }
    {
        std::lock_guard<std::mutex> lk(g_gelu_cache_mtx);
        for (auto it = g_gelu_cache.begin(); it != g_gelu_cache.end(); ) {
            if (dset.find(it->first.pu) != dset.end() || dset.find(it->first.pd) != dset.end()) {
                it = g_gelu_cache.erase(it);
            } else {
                ++it;
            }
        }
        for (auto it = g_failed_gelu_keys.begin(); it != g_failed_gelu_keys.end(); ) {
            if (dset.find(it->pu) != dset.end() || dset.find(it->pd) != dset.end()) {
                it = g_failed_gelu_keys.erase(it);
            } else {
                ++it;
            }
        }
    }
    {
        std::lock_guard<std::mutex> lk(g_swiglu_cache_mtx);
        for (auto it = g_swiglu_cache.begin(); it != g_swiglu_cache.end(); ) {
            if (dset.find(it->first.pg) != dset.end() || dset.find(it->first.pu) != dset.end() ||
                dset.find(it->first.pd) != dset.end()) {
                it = g_swiglu_cache.erase(it);
            } else {
                ++it;
            }
        }
        for (auto it = g_failed_swiglu_keys.begin(); it != g_failed_swiglu_keys.end(); ) {
            if (dset.find(it->pg) != dset.end() || dset.find(it->pu) != dset.end() ||
                dset.find(it->pd) != dset.end()) {
                it = g_failed_swiglu_keys.erase(it);
            } else {
                ++it;
            }
        }
    }
}

void ggml_ane_prewarm_linears(
        const struct ggml_tensor * const * weights,
        size_t                             n_weights,
        int32_t                            w_tile,
        enum ggml_ane_weight_mode          mode) {
    ane_init_once();
    if (!ggml_ane_available() || !weights || n_weights == 0) return;

    // Flush any registered whole-model pending group first so 1-node BLAS scheduler splits
    // compile all 27 layers together into 1 multi-procedure bundle instead of 27 single bundles!
    for (size_t i = 0; i < n_weights; ++i) {
        if (weights[i]) ane_flush_pending_group_for(weights[i]);
    }

    // Group uncached weights by (K, M, resolved_mode) so e.g. 27 identical ViT layers share ONE multi-procedure ANE model!
    struct ShapeGroup {
        int64_t K, M;
        enum ggml_ane_weight_mode rmode;
        std::vector<const struct ggml_tensor *> tensors;
        std::vector<LinearKey> keys;
    };
    std::vector<ShapeGroup> groups;

    {
        std::lock_guard<std::mutex> lk(g_linear_cache_mtx);
        for (size_t i = 0; i < n_weights; ++i) {
            const struct ggml_tensor * t = weights[i];
            if (!t || !t->data) continue;
            const enum ggml_ane_weight_mode rm = ane_resolve_mode(t->ne[0], t->ne[1], mode);
            LinearKey key { t->data, ane_hash_tensor(t), t->ne[0], t->ne[1], w_tile, (int32_t) rm };
            if (g_failed_linear_keys.find(key) != g_failed_linear_keys.end()) continue;
            if (g_linear_cache.find(key) != g_linear_cache.end()) continue;
            // Deduplicate within this batch too
            bool dup = false;
            ShapeGroup * grp = nullptr;
            for (auto & g : groups) {
                if (g.K == key.K && g.M == key.M && g.rmode == rm) {
                    grp = &g;
                    for (auto & ek : g.keys) { if (ek == key) { dup = true; break; } }
                    break;
                }
            }
            if (dup) continue;
            if (!grp) {
                groups.push_back(ShapeGroup { key.K, key.M, rm, {}, {} });
                grp = &groups.back();
            }
            grp->tensors.push_back(t);
            grp->keys.push_back(key);
        }
    }

    // Compile each (K, M) group into chunks of <= 32 procedures
    constexpr size_t MAX_PROCS_PER_BUNDLE = 32;
    for (auto & g : groups) {
        if (!ggml_ane_available()) break;
        size_t off = 0;
        while (off < g.tensors.size() && ggml_ane_available()) {
            const size_t cnt = std::min(MAX_PROCS_PER_BUNDLE, g.tensors.size() - off);
            std::vector<PackedWeightSlice> slices(cnt);
            std::vector<float> tmp_f32((size_t) g.M * (size_t) g.K);
            for (size_t k = 0; k < cnt; ++k) {
                ane_dequant_tensor_to_f32(g.tensors[off + k], tmp_f32.data());
                slices[k] = ane_pack_weight_slice(tmp_f32.data(), g.M, g.K, g.rmode);
            }
            auto bundle = ane_compile_bundle(slices, g.K, g.M, w_tile, g.rmode);
            if (!bundle) {
                // Negative-cache failed chunk so multi-proc compile failures don't retry on every graph
                std::lock_guard<std::mutex> lk(g_linear_cache_mtx);
                for (size_t k = 0; k < cnt; ++k) g_failed_linear_keys.insert(g.keys[off + k]);
                break;
            }
            std::lock_guard<std::mutex> lk(g_linear_cache_mtx);
            for (size_t k = 0; k < cnt; ++k) {
                g_linear_cache[g.keys[off + k]] = AneProcHandle { bundle, (int) k };
            }
            off += cnt;
        }
    }
}

bool ggml_ane_mul_mat_f32(
        const struct ggml_tensor * src0,
        const float              * src1_f32,
        float                    * dst_f32,
        int64_t                    n_tokens,
        int32_t                    w_tile,
        enum ggml_ane_weight_mode  mode) {
    ane_init_once();
    if (!ggml_ane_available() || !src0 || !src1_f32 || !dst_f32 || n_tokens <= 0 || w_tile <= 0) {
        return false;
    }

    auto h = ane_get_or_compile_linear(src0, w_tile, mode);
    if (!h.bundle) return false;

    auto & b = *h.bundle;
    if (!b.in_s[0] || !b.out_s[0] || h.proc_idx < 0 || (size_t) h.proc_idx >= b.reqs.size()) return false;
    const int64_t K = b.cin, M = b.cout;
    const auto & rs_v = b.row_scales[(size_t) h.proc_idx];
    const float * rscales = rs_v.empty() ? nullptr : rs_v.data();

    std::lock_guard<std::mutex> lk(b.eval_mtx);
    return ane_eval_tiles_locked(h.bundle, h.proc_idx, src1_f32, dst_f32, n_tokens, K, M, w_tile, rscales, true);
}

void ggml_ane_register_gelu_mlp_group(
        const struct ggml_tensor * const * w_ups,
        const struct ggml_tensor * const * b_ups,
        const struct ggml_tensor * const * w_downs,
        const struct ggml_tensor * const * b_downs,
        size_t                             n_layers,
        int32_t                            w_tile) {
    ane_init_once();
    if (!w_ups || !w_downs || n_layers == 0) return;
    {
        std::lock_guard<std::mutex> rlk(g_reg_mtx);
        for (size_t i = 0; i < n_layers; ++i) {
            if (w_ups[i] && w_downs[i]) {
                g_reg_gelu_pairs.emplace_back(w_ups[i], w_downs[i]);
            }
        }
    }
    std::lock_guard<std::mutex> lk(g_pending_gelu_mtx);
    PendingGeluMlpGroup grp;
    grp.ups.assign(w_ups, w_ups + n_layers);
    grp.dns.assign(w_downs, w_downs + n_layers);
    if (b_ups) grp.bup.assign(b_ups, b_ups + n_layers); else grp.bup.assign(n_layers, nullptr);
    if (b_downs) grp.bdn.assign(b_downs, b_downs + n_layers); else grp.bdn.assign(n_layers, nullptr);
    grp.w_tile = (w_tile + 31) & ~31;
    g_pending_gelu_groups.push_back(std::move(grp));
}

bool ggml_ane_gelu_mlp_f32(
        const struct ggml_tensor * w_up,
        const struct ggml_tensor * b_up,
        const struct ggml_tensor * w_down,
        const struct ggml_tensor * b_down,
        const float              * x_f32,
        float                    * out_f32,
        int64_t                    n_tokens,
        int32_t                    w_tile) {
    ane_init_once();
    if (!ggml_ane_available() || !w_up || !w_down || !x_f32 || !out_f32 || n_tokens <= 0 || w_tile <= 0) {
        return false;
    }
    w_tile = (w_tile + 31) & ~31;
    GeluMlpKey key = ane_make_gelu_key(w_up, b_up, w_down, b_down, w_tile);
    GeluMlpHandle h{};
    {
        std::lock_guard<std::mutex> lk(g_gelu_cache_mtx);
        if (g_failed_gelu_keys.find(key) != g_failed_gelu_keys.end()) return false;
        auto it = g_gelu_cache.find(key);
        if (it != g_gelu_cache.end()) h = it->second;
    }
    if (!h.fused.bundle) {
        ane_flush_pending_gelu_for(w_up);
        std::lock_guard<std::mutex> lk(g_gelu_cache_mtx);
        if (g_failed_gelu_keys.find(key) != g_failed_gelu_keys.end()) return false;
        auto it = g_gelu_cache.find(key);
        if (it != g_gelu_cache.end()) h = it->second;
    }
    if (!h.fused.bundle) {
        const struct ggml_tensor * ups[1] = { w_up };
        const struct ggml_tensor * bup[1] = { b_up };
        const struct ggml_tensor * dns[1] = { w_down };
        const struct ggml_tensor * bdn[1] = { b_down };
        if (!ane_compile_gelu_mlp_batch(ups, bup, dns, bdn, 1, w_tile)) return false;
        std::lock_guard<std::mutex> lk(g_gelu_cache_mtx);
        auto it = g_gelu_cache.find(key);
        if (it != g_gelu_cache.end()) h = it->second;
    }
    auto & b = h.fused.bundle;
    if (!b || !b->in_s[0] || !b->out_s[0] || h.fused.proc_idx < 0 || (size_t) h.fused.proc_idx >= b->reqs.size()) {
        return false;
    }

    const auto & rs_v = b->row_scales[(size_t) h.fused.proc_idx];
    const float * rscales = rs_v.empty() ? nullptr : rs_v.data();
    std::lock_guard<std::mutex> lk(b->eval_mtx);
    return ane_eval_tiles_locked(b, h.fused.proc_idx, x_f32, out_f32, n_tokens, h.K, h.O, w_tile, rscales, false);
}

bool ggml_ane_swiglu_ffn_prewarm_batch(
        const struct ggml_tensor * const * w_gates,
        const struct ggml_tensor * const * w_ups,
        const struct ggml_tensor * const * w_downs,
        size_t                             n_layers,
        int32_t                            w_tile,
        enum ggml_ane_weight_mode          mode) {
    ane_init_once();
    if (!ggml_ane_available() || !w_gates || !w_ups || !w_downs || n_layers == 0) return false;
    w_tile = (w_tile + 31) & ~31;

    std::vector<size_t> todo;
    std::vector<SwigluKey> keys;
    int64_t K = 0, H = 0;
    {
        std::lock_guard<std::mutex> lk(g_swiglu_cache_mtx);
        for (size_t i = 0; i < n_layers; ++i) {
            const auto * wg = w_gates[i];
            const auto * wu = w_ups[i];
            const auto * wd = w_downs[i];
            if (!wg || !wu || !wd) return false;
            // SwiGLU MIL path currently emits Dense FP16 weights only; fail closed on unsupported palette/int8 modes
            if (mode != GGML_ANE_MODE_AUTO && mode != GGML_ANE_MODE_DENSE) return false;
            if (i == 0) { K = wg->ne[0]; H = wg->ne[1]; }
            if (wg->ne[0] != K || wg->ne[1] != H || wu->ne[0] != K || wu->ne[1] != H ||
                wd->ne[0] != H || wd->ne[1] != K) {
                return false;
            }
            SwigluKey key = ane_make_swiglu_key(wg, wu, wd, w_tile, mode);
            if (g_failed_swiglu_keys.find(key) != g_failed_swiglu_keys.end()) return false;
            if (g_swiglu_cache.find(key) == g_swiglu_cache.end()) {
                todo.push_back(i);
                keys.push_back(key);
            }
        }
    }
    if (todo.empty()) return true;

    // Bundle up to 40 fused SwiGLU layers into ONE multi-function MIL model (1 ANE slot total!)
    constexpr size_t MAX_PROCS = 40;
    size_t off = 0;
    std::vector<float> Wg((size_t) H * (size_t) K);
    std::vector<float> Wu((size_t) H * (size_t) K);
    std::vector<float> Wd((size_t) K * (size_t) H);
    while (off < todo.size()) {
        const size_t cnt = std::min(MAX_PROCS, todo.size() - off);
        MilBlobBuilder bb;
        std::ostringstream ss;
        ss << "program(1.3)\n"
           << "[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}, {\"coremlc-version\", \"3505.4.1\"}, {\"coremltools-component-milinternal\", \"\"}, {\"coremltools-version\", \"9.0\"}})]\n"
           << "{\n";
        for (size_t k = 0; k < cnt; ++k) {
            const size_t li = todo[off + k];
            ane_dequant_tensor_to_f32(w_gates[li], Wg.data());
            ane_dequant_tensor_to_f32(w_ups[li],   Wu.data());
            ane_dequant_tensor_to_f32(w_downs[li], Wd.data());
            const uint64_t og = bb.add_f16(Wg.data(), Wg.size());
            const uint64_t ou = bb.add_f16(Wu.data(), Wu.size());
            const uint64_t od = bb.add_f16(Wd.data(), Wd.size());
            char fn_buf[16];
            if (k == 0) std::snprintf(fn_buf, sizeof(fn_buf), "main");
            else        std::snprintf(fn_buf, sizeof(fn_buf), "p_%03zu", k);
            const std::string fn(fn_buf);
            ss << "  func " << fn << "<ios17>(tensor<fp16, [1, " << K << ", 1, " << w_tile << "]> x) {\n"
               << "    string pt = const()[name=string(\"pt\"), val=string(\"valid\")];\n"
               << "    tensor<int32, [2]> st = const()[name=string(\"st\"), val=tensor<int32, [2]>([1, 1])];\n"
               << "    tensor<int32, [4]> pd = const()[name=string(\"pd\"), val=tensor<int32, [4]>([0, 0, 0, 0])];\n"
               << "    tensor<int32, [2]> dl = const()[name=string(\"dl\"), val=tensor<int32, [2]>([1, 1])];\n"
               << "    int32 gr = const()[name=string(\"gr\"), val=int32(1)];\n"
               << "    tensor<fp16, [" << H << ", " << K << ", 1, 1]> Wg = const()[name=string(\"Wg\"), val=tensor<fp16, [" << H << ", " << K << ", 1, 1]>(BLOBFILE(path=string(\"@model_path/weights/w.bin\"), offset=uint64(" << og << ")))];\n"
               << "    tensor<fp16, [" << H << ", " << K << ", 1, 1]> Wu = const()[name=string(\"Wu\"), val=tensor<fp16, [" << H << ", " << K << ", 1, 1]>(BLOBFILE(path=string(\"@model_path/weights/w.bin\"), offset=uint64(" << ou << ")))];\n"
               << "    tensor<fp16, [" << K << ", " << H << ", 1, 1]> Wd = const()[name=string(\"Wd\"), val=tensor<fp16, [" << K << ", " << H << ", 1, 1]>(BLOBFILE(path=string(\"@model_path/weights/w.bin\"), offset=uint64(" << od << ")))];\n"
               << "    tensor<fp16, [1, " << H << ", 1, " << w_tile << "]> g = conv(dilations=dl, groups=gr, pad=pd, pad_type=pt, strides=st, weight=Wg, x=x)[name=string(\"cg\")];\n"
               << "    tensor<fp16, [1, " << H << ", 1, " << w_tile << "]> u = conv(dilations=dl, groups=gr, pad=pd, pad_type=pt, strides=st, weight=Wu, x=x)[name=string(\"cu\")];\n"
               << "    tensor<fp16, [1, " << H << ", 1, " << w_tile << "]> sg = sigmoid(x=g)[name=string(\"sig\")];\n"
               << "    tensor<fp16, [1, " << H << ", 1, " << w_tile << "]> silu = mul(x=g, y=sg)[name=string(\"silu\")];\n"
               << "    tensor<fp16, [1, " << H << ", 1, " << w_tile << "]> h = mul(x=silu, y=u)[name=string(\"mul\")];\n"
               << "    tensor<fp16, [1, " << K << ", 1, " << w_tile << "]> y = conv(dilations=dl, groups=gr, pad=pd, pad_type=pt, strides=st, weight=Wd, x=h)[name=string(\"cd\")];\n"
               << "  } -> (y);\n";
        }
        ss << "}\n";
        NSData * wBlob = bb.finish();
        auto bundle = ane_compile_mil_bundle(ss.str(), wBlob, K, K, w_tile, cnt);
        if (!bundle) {
            std::lock_guard<std::mutex> lk(g_swiglu_cache_mtx);
            for (size_t k = 0; k < cnt; ++k) g_failed_swiglu_keys.insert(keys[off + k]);
            return false;
        }

        std::lock_guard<std::mutex> lk(g_swiglu_cache_mtx);
        for (size_t k = 0; k < cnt; ++k) {
            auto pair = std::make_shared<SwigluPair>();
            pair->fused  = AneProcHandle { bundle, (int) k };
            pair->K      = K;
            pair->H      = H;
            pair->w_tile = w_tile;
            g_swiglu_cache[keys[off + k]] = pair;
        }
        off += cnt;
    }
    return true;
}

bool ggml_ane_swiglu_ffn_prewarm(
        const struct ggml_tensor * w_gate,
        const struct ggml_tensor * w_up,
        const struct ggml_tensor * w_down,
        int32_t                    w_tile,
        enum ggml_ane_weight_mode  mode) {
    ane_init_once();
    if (!ggml_ane_available()) return false;
    return ane_get_or_compile_swiglu(w_gate, w_up, w_down, w_tile, mode) != nullptr;
}

bool ggml_ane_swiglu_ffn_f32(
        const struct ggml_tensor * w_gate,
        const struct ggml_tensor * w_up,
        const struct ggml_tensor * w_down,
        const float              * x_f32,
        float                    * out_f32,
        int64_t                    n_tokens,
        int32_t                    w_tile,
        enum ggml_ane_weight_mode  mode) {
    ane_init_once();
    if (!ggml_ane_available() || !x_f32 || !out_f32 || n_tokens <= 0 || w_tile <= 0) return false;
    auto pair = ane_get_or_compile_swiglu(w_gate, w_up, w_down, w_tile, mode);
    if (!pair) return false;
    return ane_run_swiglu_pair(*pair, x_f32, out_f32, n_tokens);
}

bool ggml_ane_swiglu_ffn_submit_async(
        const struct ggml_tensor * w_gate,
        const struct ggml_tensor * w_up,
        const struct ggml_tensor * w_down,
        const float              * x_f32,
        float                    * out_f32,
        int64_t                    n_tokens,
        int32_t                    w_tile,
        enum ggml_ane_weight_mode  mode,
        void                    (* on_complete)(void *, bool),
        void                     * userdata) {
    ane_init_once();
    auto & rt = ane_rt();
    if (!ggml_ane_available() || !rt.async_q || !x_f32 || !out_f32 || n_tokens <= 0 || w_tile <= 0) return false;
    auto pair = ane_get_or_compile_swiglu(w_gate, w_up, w_down, w_tile, mode);
    if (!pair) return false;

    dispatch_async(rt.async_q, ^{
        const bool ok = ane_run_swiglu_pair(*pair, x_f32, out_f32, n_tokens);
        if (on_complete) on_complete(userdata, ok);
    });
    return true;
}

void ggml_ane_async_barrier(void) {
    auto & rt = ane_rt();
    if (rt.async_q && dispatch_get_specific(&g_ane_async_q_key) == nullptr) {
        dispatch_sync(rt.async_q, ^{});
    }
    if (rt.hw_inflight.load(std::memory_order_acquire) > 0) {
        std::unique_lock<std::mutex> lk(rt.hw_inflight_mtx);
        rt.hw_inflight_cv.wait(lk, [&rt]() {
            return rt.hw_inflight.load(std::memory_order_acquire) <= 0;
        });
    }
}

void ggml_ane_shutdown(void) {
    auto & rt = ane_rt();
    rt.load_broken.store(true, std::memory_order_release);
    ggml_ane_async_barrier();

    // Maintain strict lock ordering: snapshot bundles under g_loaded_mtx, drop it, then lock eval_mtx to unload
    std::vector<std::shared_ptr<AneBundle>> to_unload;
    {
        std::lock_guard<std::mutex> lk(g_loaded_mtx);
        to_unload.reserve(g_loaded_bundles.size());
        for (auto & wp : g_loaded_bundles) {
            if (auto sp = wp.lock()) to_unload.push_back(std::move(sp));
        }
        g_loaded_bundles.clear();
    }
    for (auto & sp : to_unload) {
        std::lock_guard<std::mutex> elk(sp->eval_mtx);
        sp->unload_locked();
    }
    {
        std::lock_guard<std::mutex> rlk(g_reg_mtx);
        g_reg_linear_tensors.clear();
        g_reg_linear_data.clear();
        g_reg_gelu_pairs.clear();
    }
    {
        std::lock_guard<std::mutex> lk(g_pending_groups_mtx);
        g_pending_groups.clear();
    }
    {
        std::lock_guard<std::mutex> lk(g_linear_cache_mtx);
        g_linear_cache.clear();
        g_failed_linear_keys.clear();
    }
    {
        std::lock_guard<std::mutex> lk(g_pending_gelu_mtx);
        g_pending_gelu_groups.clear();
    }
    {
        std::lock_guard<std::mutex> lk(g_gelu_cache_mtx);
        g_gelu_cache.clear();
        g_failed_gelu_keys.clear();
    }
    {
        std::lock_guard<std::mutex> lk(g_swiglu_cache_mtx);
        g_swiglu_cache.clear();
        g_failed_swiglu_keys.clear();
    }
}

void ggml_ane_print_stats(void) {
    auto & rt = ane_rt();
    const uint64_t nc = rt.n_compiles.load(std::memory_order_relaxed);
    const uint64_t nb = rt.n_bundles.load(std::memory_order_relaxed);
    const uint64_t ne = rt.n_evals.load(std::memory_order_relaxed);
    const uint64_t na = rt.n_async_evals.load(std::memory_order_relaxed);
    const uint64_t nh = rt.n_hw_ev_evals.load(std::memory_order_relaxed);
    const uint64_t nm = rt.n_mapped_reqs.load(std::memory_order_relaxed);
    if (nc == 0 && ne == 0) return;
    const double c_ms = rt.compile_us.load(std::memory_order_relaxed) / 1000.0;
    const double e_ms = rt.eval_us.load(std::memory_order_relaxed) / 1000.0;
    const double p_ms = rt.pack_us.load(std::memory_order_relaxed) / 1000.0;
    std::fprintf(stderr,
        "[ggml-ane] BP=%d | bundles=%llu procs=%llu cached_reqs=%llu (%.1f ms) | evals=%llu (async=%llu, hw_ev=%llu, %.1f ms, %.1f us/eval) | pack/unpack=%.1f ms\n",
        rt.bp, (unsigned long long) nb, (unsigned long long) nc, (unsigned long long) nm, c_ms,
        (unsigned long long) ne, (unsigned long long) na, (unsigned long long) nh, e_ms, ne ? (e_ms * 1000.0 / (double) ne) : 0.0, p_ms);
}

void * ggml_ane_shared_event_from_mtl_port(uint32_t mach_port) {
    ane_init_once();
    auto & rt = ane_rt();
    if (!rt.available || rt.cls_shared_ev == Nil || mach_port == 0) return nullptr;
    if (![rt.cls_shared_ev instancesRespondToSelector:@selector(initWithMachPort:)]) return nullptr;
    @autoreleasepool {
        id alloc_obj = [rt.cls_shared_ev alloc];
        id obj = ((id(*)(id, SEL, uint32_t)) objc_msgSend)(alloc_obj, @selector(initWithMachPort:), mach_port);
        return obj ? (__bridge_retained void *) obj : nullptr;
    }
}

void ggml_ane_shared_event_release(void * io_ev) {
    if (!io_ev) return;
    @autoreleasepool {
        id obj = (__bridge_transfer id) io_ev;
        (void) obj;
    }
}

bool ggml_ane_shared_event_wait(void * io_ev, uint64_t value, uint64_t timeout_ms) {
    if (!io_ev) return false;
    @autoreleasepool {
        id obj = (__bridge id) io_ev;
        return ((BOOL(*)(id, SEL, uint64_t, uint64_t)) objc_msgSend)(
            obj, @selector(waitUntilSignaledValue:timeoutMS:), value, timeout_ms) == YES;
    }
}

bool ggml_ane_swiglu_ffn_get_hw_io(
        const struct ggml_tensor * w_gate,
        const struct ggml_tensor * w_up,
        const struct ggml_tensor * w_down,
        int32_t                    w_tile,
        enum ggml_ane_weight_mode  mode,
        struct ggml_ane_hw_io    * out_io) {
    ane_init_once();
    if (!ggml_ane_available() || !out_io || w_tile <= 0) return false;
    auto pair = ane_get_or_compile_swiglu(w_gate, w_up, w_down, w_tile, mode);
    if (!pair || !pair->fused.bundle) return false;
    auto & b = *pair->fused.bundle;
    if (!b.in_s[0] || !b.out_s[0]) return false;
    void * in_p  = IOSurfaceGetBaseAddress(b.in_s[0]);
    void * out_p = IOSurfaceGetBaseAddress(b.out_s[0]);
    size_t in_b  = IOSurfaceGetAllocSize(b.in_s[0]);
    size_t out_b = IOSurfaceGetAllocSize(b.out_s[0]);
    if (!in_p || !out_p || (in_b & 16383u) != 0 || (out_b & 16383u) != 0) return false;
    out_io->in_base      = in_p;
    out_io->in_bytes     = in_b;
    out_io->out_base     = out_p;
    out_io->out_bytes    = out_b;
    out_io->row_stride_h = b.row_stride_h;
    out_io->w_tile       = b.w_tile;
    return true;
}

bool ggml_ane_swiglu_ffn_submit_hw_event(
        const struct ggml_tensor * w_gate,
        const struct ggml_tensor * w_up,
        const struct ggml_tensor * w_down,
        int32_t                    w_tile,
        enum ggml_ane_weight_mode  mode,
        void                     * io_ev,
        uint64_t                   wait_val,
        uint64_t                   signal_val,
        void                    (* on_error)(void *),
        void                     * userdata) {
    ane_init_once();
    auto & rt = ane_rt();
    if (!ggml_ane_available() || !io_ev || w_tile <= 0 ||
        rt.cls_ane_evs == Nil || rt.cls_ane_sig == Nil || rt.cls_ane_wait == Nil ||
        rt.key_disable_fences == nil || rt.key_fw_to_fw == nil) {
        return false;
    }
    auto pair = ane_get_or_compile_swiglu(w_gate, w_up, w_down, w_tile, mode);
    if (!pair || !pair->fused.bundle) return false;
    auto & bundle = pair->fused.bundle;
    const int proc_idx = pair->fused.proc_idx;
    if (!bundle->io_in[0] || !bundle->io_out[0] || proc_idx < 0 || (size_t) proc_idx >= bundle->reqs.size()) {
        return false;
    }

    // Hold per-bundle & global hw_inflight lease across load + submit + completion so LRU eviction
    // cannot unload this bundle between ane_ensure_loaded() and ANE completion.
    bundle->hw_inflight.fetch_add(1, std::memory_order_acq_rel);
    rt.hw_inflight.fetch_add(1, std::memory_order_acq_rel);
    auto release_lease = [&]() {
        bundle->hw_inflight.fetch_sub(1, std::memory_order_acq_rel);
        if (rt.hw_inflight.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            std::lock_guard<std::mutex> lk(rt.hw_inflight_mtx);
            rt.hw_inflight_cv.notify_all();
        }
    };

    if (!ane_ensure_loaded(bundle)) {
        release_lease();
        return false;
    }

    @autoreleasepool {
        std::lock_guard<std::mutex> elk(bundle->eval_mtx);
        // Never proceed with FWToFWSignal on a cacheInference-mapped bundle (triggers 0xf:0x9 even after unmap)
        if (!bundle->req_mapped.empty() && bundle->req_mapped[0]) {
            release_lease();
            return false;
        }
        id evObj = (__bridge id) io_ev;
        id wEv = ((id(*)(id, SEL, uint64_t, id)) objc_msgSend)(
            (id) rt.cls_ane_wait, @selector(waitEventWithValue:sharedEvent:), wait_val, evObj);
        id sEv = ((id(*)(id, SEL, uint64_t, uint32_t, int64_t, id)) objc_msgSend)(
            (id) rt.cls_ane_sig, @selector(signalEventWithValue:symbolIndex:eventType:sharedEvent:),
            signal_val, 0u, 0LL, evObj);
        if (!wEv || !sEv) { release_lease(); return false; }
        id evs = ((id(*)(id, SEL, id, id)) objc_msgSend)(
            (id) rt.cls_ane_evs, @selector(sharedEventsWithSignalEvents:waitEvents:), @[sEv], @[wEv]);
        id rq = ((id(*)(id, SEL, id, id, id, id, id, id, id)) objc_msgSend)(
            (id) rt.cls_req,
            @selector(requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:),
            @[bundle->io_in[0]], @[@0], @[bundle->io_out[0]], @[@0], nil, nil, @(proc_idx));
        if (!evs || !rq) { release_lease(); return false; }

        struct HwInflight {
            std::shared_ptr<AneBundle> keep_bundle;
            id                         keep_req = nil;
            id                         keep_ev  = nil;
            std::atomic<bool>          finished{false};
        };
        auto st = std::make_shared<HwInflight>();
        st->keep_bundle = bundle;
        st->keep_req    = rq;
        st->keep_ev     = evObj;

        void (^cb)(BOOL, NSError *) = ^(BOOL ok, NSError *) {
            if (!st->finished.exchange(true, std::memory_order_acq_rel)) {
                if (!ok) {
                    ane_rt().load_broken.store(true, std::memory_order_release);
                    if (st->keep_ev != nil && [st->keep_ev respondsToSelector:@selector(setSignaledValue:)]) {
                        ((void(*)(id, SEL, uint64_t)) objc_msgSend)(st->keep_ev, @selector(setSignaledValue:), signal_val);
                    }
                    if (on_error) on_error(userdata);
                }
                st->keep_bundle->hw_inflight.fetch_sub(1, std::memory_order_acq_rel);
                auto & r = ane_rt();
                if (r.hw_inflight.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                    std::lock_guard<std::mutex> lk(r.hw_inflight_mtx);
                    r.hw_inflight_cv.notify_all();
                }
            }
            (void) st;
        };
        ((void(*)(id, SEL, id)) objc_msgSend)(rq, @selector(setSharedEvents:), evs);
        ((void(*)(id, SEL, id)) objc_msgSend)(rq, @selector(setTransactionHandle:), @(signal_val));
        ((void(*)(id, SEL, id)) objc_msgSend)(rq, @selector(setCompletionHandler:), cb);

        NSDictionary * opts = @{ rt.key_disable_fences: @YES, rt.key_fw_to_fw: @YES };
        NSError * err = nil;
        BOOL ok = ((BOOL(*)(id, SEL, unsigned int, id, id, NSError **)) objc_msgSend)(
            bundle->model, @selector(evaluateWithQoS:options:request:error:), 21u, opts, rq, &err);
        if (!ok) {
            if (!st->finished.exchange(true, std::memory_order_acq_rel)) {
                if (on_error) on_error(userdata);
                release_lease();
            }
            if (rt.stats) {
                GGML_LOG_WARN("[ggml-ane] hw_event eval proc=%d failed: %s\n",
                              proc_idx, err ? err.localizedDescription.UTF8String : "nil");
            }
            return false;
        }
        rt.n_evals.fetch_add(1, std::memory_order_relaxed);
        rt.n_hw_ev_evals.fetch_add(1, std::memory_order_relaxed);
        return true;
    }
}

} // extern "C"

#endif // __APPLE__ && __aarch64__
