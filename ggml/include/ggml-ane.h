#pragma once

#include "ggml.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum ggml_ane_weight_mode {
    GGML_ANE_MODE_DENSE            = 0, // FP16 dense weights (exact FP16)
    GGML_ANE_MODE_PALETTE256       = 1, // Per-row normalized 8-bit 256-entry LUT
    GGML_ANE_MODE_PALETTE16        = 2, // Per-row normalized 4-bit 16-entry LUT
    GGML_ANE_MODE_AUTO             = 3, // Dense FP16 when M*K <= 12M (fits 24 MiB SRAM), Palette256 above
    GGML_ANE_MODE_INT8_W8A16       = 4, // Native ANECIR Int8 weights + Float16 activations -> Float16 (2x wt BW!)
    GGML_ANE_MODE_INT8_W8A8        = 5, // Native ANECIR Int8 weights + Int8 activations -> Float16 (2x act+wt BW, -35% ANE W!)
    GGML_ANE_MODE_PALETTE16_SPARSE = 6, // Native ANECIR Palette16Sparse (4-bit LUT + 1-bit zero mask, HW MAC clock-gating!)
};

// Zero-copy IOSurface backing metadata for hardware Metal <-> ANE SharedEvent bridge (Patch 0099)
struct ggml_ane_hw_io {
    void   * in_base;
    size_t   in_bytes;
    void   * out_base;
    size_t   out_bytes;
    int32_t  row_stride_h;
    int32_t  w_tile;
};

#if defined(__APPLE__) && defined(__aarch64__)

// Returns true if the Apple Neural Engine runtime is available and healthy.
GGML_API bool ggml_ane_available(void);

// Registers a group of linear weight tensors for lazy multi-procedure bundling on first use
// (0 ms overhead at model load; bundles all weights into minimal ANE slots on the first eval).
GGML_API void ggml_ane_register_linear_group(
        const struct ggml_tensor * const * weights,
        size_t                             n_weights,
        int32_t                            w_tile,
        enum ggml_ane_weight_mode          mode);

// Returns true if this weight tensor was explicitly registered for ANE linear dispatch.
GGML_API bool ggml_ane_is_registered_linear(const struct ggml_tensor * weight);

// Registers a group of (up, up_b, down, down_b) GeLU-MLP layers for lazy multi-function MIL
// hardware fusion on first use (0 ms at model load; fuses 27 ViT MLPs into 1 ANE slot!).
GGML_API void ggml_ane_register_gelu_mlp_group(
        const struct ggml_tensor * const * w_ups,
        const struct ggml_tensor * const * b_ups,
        const struct ggml_tensor * const * w_downs,
        const struct ggml_tensor * const * b_downs,
        size_t                             n_layers,
        int32_t                            w_tile);

// Returns true if this (w_up, w_down) pair was explicitly registered for fused MIL GeLU MLP.
GGML_API bool ggml_ane_is_registered_gelu_mlp(
        const struct ggml_tensor * w_up,
        const struct ggml_tensor * w_down);

// Unregisters tensors from all pending groups, provenance sets, and compiled ANE caches.
// Must be called before freeing a model whose weight tensors were registered with ggml-ane.
GGML_API void ggml_ane_unregister_tensors(
        const struct ggml_tensor * const * weights,
        size_t                             n_weights);

// Hardware-fused single-dispatch MIL GeLU MLP on ANE:
//   out_f32 = down(gelu_tanh(up(x_f32) + b_up)) + b_down
GGML_API bool ggml_ane_gelu_mlp_f32(
        const struct ggml_tensor * w_up,
        const struct ggml_tensor * b_up,
        const struct ggml_tensor * w_down,
        const struct ggml_tensor * b_down,
        const float              * x_f32,
        float                    * out_f32,
        int64_t                    n_tokens,
        int32_t                    w_tile);

// Pre-bundles a group of linear weight tensors immediately.
GGML_API void ggml_ane_prewarm_linears(
        const struct ggml_tensor * const * weights,
        size_t                             n_weights,
        int32_t                            w_tile,
        enum ggml_ane_weight_mode          mode);

// Tiled linear projection on ANE:
//   dst_f32[n_tokens, M] = src1_f32[n_tokens, K] @ src0[M, K]^T
// where K = src0->ne[0], M = src0->ne[1].
GGML_API bool ggml_ane_mul_mat_f32(
        const struct ggml_tensor * src0,
        const float              * src1_f32,
        float                    * dst_f32,
        int64_t                    n_tokens,
        int32_t                    w_tile,
        enum ggml_ane_weight_mode  mode);

// Pre-bundles a set of SwiGLU FFN layers (gate, up, down) into multi-procedure ANE models
// (e.g. 40 shared-expert layers consume only 2 ANE program slots total).
GGML_API bool ggml_ane_swiglu_ffn_prewarm_batch(
        const struct ggml_tensor * const * w_gates,
        const struct ggml_tensor * const * w_ups,
        const struct ggml_tensor * const * w_downs,
        size_t                             n_layers,
        int32_t                            w_tile,
        enum ggml_ane_weight_mode          mode);

// Pre-compiles and caches a single SwiGLU FFN layer.
GGML_API bool ggml_ane_swiglu_ffn_prewarm(
        const struct ggml_tensor * w_gate,
        const struct ggml_tensor * w_up,
        const struct ggml_tensor * w_down,
        int32_t                    w_tile,
        enum ggml_ane_weight_mode  mode);

// Fused SwiGLU FFN on ANE:
//   out_f32 = down(silu(gate(x_f32)) * up(x_f32))
GGML_API bool ggml_ane_swiglu_ffn_f32(
        const struct ggml_tensor * w_gate,
        const struct ggml_tensor * w_up,
        const struct ggml_tensor * w_down,
        const float              * x_f32,
        float                    * out_f32,
        int64_t                    n_tokens,
        int32_t                    w_tile,
        enum ggml_ane_weight_mode  mode);

// Submits a fused SwiGLU FFN asynchronously on a dedicated high-priority queue.
// on_complete receives (userdata, ok) where ok == true iff ANE produced valid finite output.
GGML_API bool ggml_ane_swiglu_ffn_submit_async(
        const struct ggml_tensor * w_gate,
        const struct ggml_tensor * w_up,
        const struct ggml_tensor * w_down,
        const float              * x_f32,
        float                    * out_f32,
        int64_t                    n_tokens,
        int32_t                    w_tile,
        enum ggml_ane_weight_mode  mode,
        void                    (* on_complete)(void *, bool),
        void                     * userdata);

// Flushes all queued async ANE tasks (waits until empty).
GGML_API void ggml_ane_async_barrier(void);

// Unloads all cached ANE programs cleanly.
GGML_API void ggml_ane_shutdown(void);

// Prints cumulative ANE telemetry if GGML_ANE_STATS=1.
GGML_API void ggml_ane_print_stats(void);

// Zero-CPU-bounce Metal <-> ANE hardware SharedEvent bridge:
// Wraps a [MTLSharedEventHandle eventPort] Mach port into a retained IOSurfaceSharedEvent
// for direct AGX <-> H15 ANE hardware signaling without CPU bounce.
GGML_API void * ggml_ane_shared_event_from_mtl_port(uint32_t mach_port);
GGML_API void   ggml_ane_shared_event_release(void * io_ev);
GGML_API bool   ggml_ane_shared_event_wait(void * io_ev, uint64_t value, uint64_t timeout_ms);

// Queries zero-copy IOSurface base/size/stride for a prewarmed single-tile SwiGLU FFN bundle (slot 0..3).
GGML_API bool ggml_ane_swiglu_ffn_get_hw_io(
        const struct ggml_tensor * w_gate,
        const struct ggml_tensor * w_up,
        const struct ggml_tensor * w_down,
        int32_t                    w_tile,
        enum ggml_ane_weight_mode  mode,
        struct ggml_ane_hw_io    * out_io);

GGML_API bool ggml_ane_swiglu_ffn_get_hw_io_slot(
        const struct ggml_tensor * w_gate,
        const struct ggml_tensor * w_up,
        const struct ggml_tensor * w_down,
        int32_t                    w_tile,
        enum ggml_ane_weight_mode  mode,
        int32_t                    slot,
        struct ggml_ane_hw_io    * out_io);

// Submits a single-tile SwiGLU FFN directly to H15 ANE waiting in hardware on (io_ev, wait_val)
// and signaling (io_ev, signal_val) directly back to AGX Metal (zero CPU bounce).
GGML_API bool ggml_ane_swiglu_ffn_submit_hw_event_slot(
        const struct ggml_tensor * w_gate,
        const struct ggml_tensor * w_up,
        const struct ggml_tensor * w_down,
        int32_t                    w_tile,
        enum ggml_ane_weight_mode  mode,
        int32_t                    slot,
        void                     * io_ev,
        uint64_t                   wait_val,
        uint64_t                   signal_val,
        void                    (* on_error)(void *),
        void                     * userdata);
// If H15 faults, on_error(userdata) is called and (io_ev, signal_val) is advanced fail-safe so
// Metal never deadlocks on encodeWaitForEvent.
GGML_API bool ggml_ane_swiglu_ffn_submit_hw_event(
        const struct ggml_tensor * w_gate,
        const struct ggml_tensor * w_up,
        const struct ggml_tensor * w_down,
        int32_t                    w_tile,
        enum ggml_ane_weight_mode  mode,
        void                     * io_ev,
        uint64_t                   wait_val,
        uint64_t                   signal_val,
        void                    (* on_error)(void *),
        void                     * userdata);

#else

static inline bool ggml_ane_available(void) { return false; }

static inline void ggml_ane_register_linear_group(
        const struct ggml_tensor * const * weights,
        size_t                             n_weights,
        int32_t                            w_tile,
        enum ggml_ane_weight_mode          mode) {
    (void) weights; (void) n_weights; (void) w_tile; (void) mode;
}

static inline bool ggml_ane_is_registered_linear(const struct ggml_tensor * weight) {
    (void) weight;
    return false;
}

static inline void ggml_ane_register_gelu_mlp_group(
        const struct ggml_tensor * const * w_ups,
        const struct ggml_tensor * const * b_ups,
        const struct ggml_tensor * const * w_downs,
        const struct ggml_tensor * const * b_downs,
        size_t                             n_layers,
        int32_t                            w_tile) {
    (void) w_ups; (void) b_ups; (void) w_downs; (void) b_downs; (void) n_layers; (void) w_tile;
}

static inline bool ggml_ane_is_registered_gelu_mlp(
        const struct ggml_tensor * w_up,
        const struct ggml_tensor * w_down) {
    (void) w_up; (void) w_down;
    return false;
}

static inline void ggml_ane_unregister_tensors(
        const struct ggml_tensor * const * weights,
        size_t                             n_weights) {
    (void) weights; (void) n_weights;
}

static inline bool ggml_ane_gelu_mlp_f32(
        const struct ggml_tensor * w_up,
        const struct ggml_tensor * b_up,
        const struct ggml_tensor * w_down,
        const struct ggml_tensor * b_down,
        const float              * x_f32,
        float                    * out_f32,
        int64_t                    n_tokens,
        int32_t                    w_tile) {
    (void) w_up; (void) b_up; (void) w_down; (void) b_down;
    (void) x_f32; (void) out_f32; (void) n_tokens; (void) w_tile;
    return false;
}

static inline void ggml_ane_prewarm_linears(
        const struct ggml_tensor * const * weights,
        size_t                             n_weights,
        int32_t                            w_tile,
        enum ggml_ane_weight_mode          mode) {
    (void) weights; (void) n_weights; (void) w_tile; (void) mode;
}

static inline bool ggml_ane_mul_mat_f32(
        const struct ggml_tensor * src0,
        const float              * src1_f32,
        float                    * dst_f32,
        int64_t                    n_tokens,
        int32_t                    w_tile,
        enum ggml_ane_weight_mode  mode) {
    (void) src0; (void) src1_f32; (void) dst_f32;
    (void) n_tokens; (void) w_tile; (void) mode;
    return false;
}

static inline bool ggml_ane_swiglu_ffn_prewarm_batch(
        const struct ggml_tensor * const * w_gates,
        const struct ggml_tensor * const * w_ups,
        const struct ggml_tensor * const * w_downs,
        size_t                             n_layers,
        int32_t                            w_tile,
        enum ggml_ane_weight_mode          mode) {
    (void) w_gates; (void) w_ups; (void) w_downs;
    (void) n_layers; (void) w_tile; (void) mode;
    return false;
}

static inline bool ggml_ane_swiglu_ffn_prewarm(
        const struct ggml_tensor * w_gate,
        const struct ggml_tensor * w_up,
        const struct ggml_tensor * w_down,
        int32_t                    w_tile,
        enum ggml_ane_weight_mode  mode) {
    (void) w_gate; (void) w_up; (void) w_down;
    (void) w_tile; (void) mode;
    return false;
}

static inline bool ggml_ane_swiglu_ffn_f32(
        const struct ggml_tensor * w_gate,
        const struct ggml_tensor * w_up,
        const struct ggml_tensor * w_down,
        const float              * x_f32,
        float                    * out_f32,
        int64_t                    n_tokens,
        int32_t                    w_tile,
        enum ggml_ane_weight_mode  mode) {
    (void) w_gate; (void) w_up; (void) w_down;
    (void) x_f32; (void) out_f32; (void) n_tokens;
    (void) w_tile; (void) mode;
    return false;
}

static inline bool ggml_ane_swiglu_ffn_submit_async(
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
    (void) w_gate; (void) w_up; (void) w_down;
    (void) x_f32; (void) out_f32; (void) n_tokens;
    (void) w_tile; (void) mode; (void) on_complete; (void) userdata;
    return false;
}

static inline void ggml_ane_async_barrier(void) {}
static inline void ggml_ane_shutdown(void) {}
static inline void ggml_ane_print_stats(void) {}
static inline void * ggml_ane_shared_event_from_mtl_port(uint32_t mach_port) { (void) mach_port; return NULL; }
static inline void   ggml_ane_shared_event_release(void * io_ev) { (void) io_ev; }
static inline bool   ggml_ane_shared_event_wait(void * io_ev, uint64_t value, uint64_t timeout_ms) {
    (void) io_ev; (void) value; (void) timeout_ms; return false;
}
static inline bool ggml_ane_swiglu_ffn_get_hw_io(
        const struct ggml_tensor * w_gate, const struct ggml_tensor * w_up, const struct ggml_tensor * w_down,
        int32_t w_tile, enum ggml_ane_weight_mode mode, struct ggml_ane_hw_io * out_io) {
    (void) w_gate; (void) w_up; (void) w_down; (void) w_tile; (void) mode; (void) out_io; return false;
}
static inline bool ggml_ane_swiglu_ffn_get_hw_io_slot(
        const struct ggml_tensor * w_gate, const struct ggml_tensor * w_up, const struct ggml_tensor * w_down,
        int32_t w_tile, enum ggml_ane_weight_mode mode, int32_t slot, struct ggml_ane_hw_io * out_io) {
    (void) w_gate; (void) w_up; (void) w_down; (void) w_tile; (void) mode; (void) slot; (void) out_io; return false;
}
static inline bool ggml_ane_swiglu_ffn_submit_hw_event(
        const struct ggml_tensor * w_gate, const struct ggml_tensor * w_up, const struct ggml_tensor * w_down,
        int32_t w_tile, enum ggml_ane_weight_mode mode, void * io_ev,
        uint64_t wait_val, uint64_t signal_val, void (* on_error)(void *), void * userdata) {
    (void) w_gate; (void) w_up; (void) w_down; (void) w_tile; (void) mode;
    (void) io_ev; (void) wait_val; (void) signal_val; (void) on_error; (void) userdata; return false;
}
static inline bool ggml_ane_swiglu_ffn_submit_hw_event_slot(
        const struct ggml_tensor * w_gate, const struct ggml_tensor * w_up, const struct ggml_tensor * w_down,
        int32_t w_tile, enum ggml_ane_weight_mode mode, int32_t slot, void * io_ev,
        uint64_t wait_val, uint64_t signal_val, void (* on_error)(void *), void * userdata) {
    (void) w_gate; (void) w_up; (void) w_down; (void) w_tile; (void) mode; (void) slot;
    (void) io_ev; (void) wait_val; (void) signal_val; (void) on_error; (void) userdata; return false;
}

#endif

#ifdef __cplusplus
}
#endif
