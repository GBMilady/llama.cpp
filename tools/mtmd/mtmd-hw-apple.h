#pragma once

// mtmd-hw-apple.h — Zero-GPU Apple Silicon hardware vision ingestion:
//   1. Dedicated jpeg0+jpeg1 (ImageIO / AppleAJPEGHal) hardware image decode (JPEG/PNG/WebP/HEIC)
//   2. Dedicated scaler0 (AppleM2ScalerCSC / MSR16 + MSR_ASE_CORE) cascaded <=3.75x hardware pyramid resize
//      with cached IOSurfaces, upscale anti-ringing (DirectionalScalingEnable), and IosaColorManager ROI histograms

#include <cstddef>
#include <cstdint>
#include <vector>

#if defined(__APPLE__) && defined(__aarch64__)

// Decode JPEG/PNG/WebP/HEIC image bytes into tightly packed RGB888 using Apple Silicon HW decode.
// When placeholder == true, reads dimensions only without decoding pixels (out_rgb stays empty).
// Returns true on success; returns false cleanly to fall back to stb_image / ffmpeg.
bool mtmd_apple_hw_decode_rgb(
    const unsigned char * buf,
    size_t len,
    int * out_nx,
    int * out_ny,
    std::vector<uint8_t> & out_rgb,
    bool placeholder);

// Resize tightly packed RGB888 image using Apple Silicon MSR16 (scaler0) hardware scaler
// via automatic <=3.75x multi-pass cascade (0% Metal GPU fallback), cached IOSurfaces,
// and default-ON upscale MSR_ASE_CORE (DirectionalScalingEnable, down to 32x32 UI crops).
// Returns true on success; returns false cleanly to fall back to CPU resample.
bool mtmd_apple_hw_resize_rgb(
    const uint8_t * src_rgb,
    int src_w,
    int src_h,
    uint8_t * dst_rgb,
    int dst_w,
    int dst_h);

// Direct zero-copy IOSurfaceRef (32BGRA or 420v/420f NV12) -> RGB888 hardware resize via MSR16 / MSR_ASE_CORE
// with coded-space scaling (DisablePseudoLinearScaling=@YES by default for PyTorch/PIL VLM parity),
// optional final-pass IosaColorManager 3x128-bin hardware ROI histogram (out_hist384 != nullptr;
// roi_x/y/w/h are in final dst_w x dst_h output coordinates, or 0 for full frame), optional YCbCr-only NV12
// hardware enhancement + denoise (enhance_nv12 == true, ignored safely on BGRA), and optional D4
// hardware geometry Transform matching AppleM2ScalerCSC kIOSurfaceAcceleratorSymmetricTransformKey:
//   0 = Identity, 1 (bit0) = VFlip, 2 (bit1) = HFlip, 3 = Rot180,
//   4 (bit2) = Rot90CW, 5 = AntiTranspose, 6 = Transpose, 7 = Rot270CW.
// src_iosurface is an IOSurfaceRef passed as void* to keep C++ headers Objective-C-free.
enum mtmd_apple_hw_transform {
    MTMD_APPLE_HW_TRANSFORM_IDENTITY      = 0,
    MTMD_APPLE_HW_TRANSFORM_VFLIP         = 1,
    MTMD_APPLE_HW_TRANSFORM_HFLIP         = 2,
    MTMD_APPLE_HW_TRANSFORM_ROT180        = 3,
    MTMD_APPLE_HW_TRANSFORM_ROT90_CW      = 4,
    MTMD_APPLE_HW_TRANSFORM_ANTITRANSPOSE = 5,
    MTMD_APPLE_HW_TRANSFORM_TRANSPOSE     = 6,
    MTMD_APPLE_HW_TRANSFORM_ROT270_CW     = 7,
};
bool mtmd_apple_hw_resize_iosurface_to_rgb(
    void * src_iosurface,
    int dst_w,
    int dst_h,
    uint8_t * dst_rgb,
    int roi_x = 0,
    int roi_y = 0,
    int roi_w = 0,
    int roi_h = 0,
    uint32_t * out_hist384 = nullptr,
    bool enhance_nv12 = false,
    bool * out_used_ase = nullptr,
    bool * out_hist_ok = nullptr,
    int transform = 0);

// Zero-CPU hardware G15S Metal <-> MSR16/MSR17 IOSurface transfer fenced via MTLSharedEvent Mach ports
// (pass wait_mach_port=0 / signal_mach_port=0 to omit wait or signal; if both equal, uses single
// SharedEventSrcRef Wait+Signal). Executes single-pass resize/format-convert/D4-transform with
// coded-space DisablePseudoLinearScaling=@YES and upscale-scoped MSR_ASE_CORE.
// IMPORTANT: SharedEventSrcWait blocks the calling thread synchronously inside the scaler driver until
// wait_val signals; any Metal command buffer that signals wait_val MUST already be committed before calling!
bool mtmd_apple_hw_transfer_iosurface_fence(
    void * src_iosurface,
    void * dst_iosurface,
    uint32_t wait_mach_port = 0,
    uint64_t wait_val = 0,
    uint32_t signal_mach_port = 0,
    uint64_t signal_val = 0,
    int transform = 0,
    bool enhance_nv12 = false,
    bool * out_used_ase = nullptr);

// Compute exact L1 difference between two 3x128-bin hardware ROI histograms (384 uint32_t bins).
// Recommended change-gating threshold on static desktop frames: l1 >= 6.
uint64_t mtmd_apple_hw_hist_l1_diff(const uint32_t * hist_a384, const uint32_t * hist_b384);

// Log cumulative hardware vision ingestion telemetry to stderr.
void mtmd_apple_hw_vision_log_stats();

#else

inline bool mtmd_apple_hw_decode_rgb(
    const unsigned char *, size_t, int *, int *, std::vector<uint8_t> &, bool) {
    return false;
}

inline bool mtmd_apple_hw_resize_rgb(
    const uint8_t *, int, int, uint8_t *, int, int) {
    return false;
}

inline bool mtmd_apple_hw_resize_iosurface_to_rgb(
    void *, int, int, uint8_t *,
    int = 0, int = 0, int = 0, int = 0,
    uint32_t * = nullptr, bool = false,
    bool * = nullptr, bool * = nullptr,
    int = 0) {
    return false;
}

inline bool mtmd_apple_hw_transfer_iosurface_fence(
    void *, void *, uint32_t = 0, uint64_t = 0,
    uint32_t = 0, uint64_t = 0, int = 0, bool = false, bool * = nullptr) {
    return false;
}

inline uint64_t mtmd_apple_hw_hist_l1_diff(const uint32_t *, const uint32_t *) {
    return 0;
}

inline void mtmd_apple_hw_vision_log_stats() {}

#endif
