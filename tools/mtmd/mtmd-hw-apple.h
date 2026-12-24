#pragma once

// mtmd-hw-apple.h — Zero-GPU Apple Silicon hardware vision ingestion:
//   1. Dedicated jpeg0+jpeg1 (ImageIO / AppleAJPEGHal) hardware image decode (JPEG/PNG/WebP/HEIC)
//   2. Dedicated scaler0 (AppleM2ScalerCSC / MSR16) cascaded <=3.75x hardware pyramid resize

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
// via automatic <=3.75x multi-pass cascade (0% Metal GPU fallback).
// Returns true on success; returns false cleanly to fall back to CPU resample.
bool mtmd_apple_hw_resize_rgb(
    const uint8_t * src_rgb,
    int src_w,
    int src_h,
    uint8_t * dst_rgb,
    int dst_w,
    int dst_h);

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

inline void mtmd_apple_hw_vision_log_stats() {}

#endif
