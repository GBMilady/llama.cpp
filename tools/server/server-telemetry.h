#pragma once

// Patch 0075 (Qwen4-Scope): Real-time per-token neural telemetry tap & SSE hub
// Zero extra graph ops / zero GPU syncs when subscribers == 0 (llama_set_eval_callback(ctx, nullptr, nullptr)).

#include "ggml.h"
#include "ggml-backend.h"
#include "llama.h"

#include <nlohmann/json.hpp>

using tel_json = nlohmann::ordered_json;

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

struct server_telemetry_basis {
    bool        loaded = false;
    std::string path;

    uint32_t n_embd           = 2048;
    uint32_t n_emotions       = 179;
    uint32_t layer_early      = 10;
    uint32_t layer_late       = 27;
    uint32_t k_neut_early     = 0;
    uint32_t k_neut_late      = 0;
    uint32_t name_stride      = 32;
    uint32_t n_champions      = 9;
    float    resid_norm_early = 1.0f;
    float    resid_norm_late  = 1.0f;

    std::vector<std::string> emotion_names;
    std::vector<float>       emotion_va_priors; // [n_emotions * 2]

    // Early layer (L10)
    std::vector<float> va_v_early;
    std::vector<float> va_a_early;
    std::vector<float> mean_early;
    std::vector<float> u_neut_early;    // [k_neut_early * n_embd]
    std::vector<float> l179_dirs_early; // [n_emotions * n_embd]

    // Late layer (L27)
    std::vector<float> va_v_late;
    std::vector<float> va_a_late;
    std::vector<float> mean_late;
    std::vector<float> u_neut_late;     // [k_neut_late * n_embd]
    std::vector<float> l179_dirs_late;  // [n_emotions * n_embd]

    // Champion z-score stats [n_champions * 2] = (mean, std)
    std::array<float, 9> champ_mean = { 0, 0, 0, 0, 0, 0, 0, 0, 0 };
    std::array<float, 9> champ_std  = { 1, 1, 1, 1, 1, 1, 1, 1, 1 };

    bool load_file(const std::string & filepath) {
        std::ifstream f(filepath, std::ios::binary);
        if (!f) {
            return false;
        }

        struct Header {
            char     magic[4];
            uint32_t version;
            uint32_t n_embd;
            uint32_t n_emotions;
            uint32_t layer_early;
            uint32_t layer_late;
            uint32_t k_neut_early;
            uint32_t k_neut_late;
            uint32_t name_stride;
            uint32_t n_champions;
            float    resid_norm_early;
            float    resid_norm_late;
            uint32_t reserved[4];
        } hdr {};

        f.read(reinterpret_cast<char *>(&hdr), sizeof(hdr));
        if (!f || std::memcmp(hdr.magic, "QW4T", 4) != 0 || hdr.version != 1) {
            return false;
        }
        if (hdr.n_embd == 0 || hdr.n_embd > 16384 || hdr.n_emotions == 0 || hdr.n_emotions > 4096 ||
            hdr.name_stride == 0 || hdr.name_stride > 128 || hdr.k_neut_early > 128 || hdr.k_neut_late > 128) {
            return false;
        }

        auto read_f32_vec = [&](std::vector<float> & dst, size_t count) -> bool {
            dst.resize(count);
            if (count == 0) return true;
            f.read(reinterpret_cast<char *>(dst.data()), static_cast<std::streamsize>(count * sizeof(float)));
            return static_cast<bool>(f);
        };

        std::vector<char> names_raw(static_cast<size_t>(hdr.n_emotions) * hdr.name_stride);
        f.read(names_raw.data(), static_cast<std::streamsize>(names_raw.size()));
        if (!f) return false;

        emotion_names.clear();
        emotion_names.reserve(hdr.n_emotions);
        for (uint32_t i = 0; i < hdr.n_emotions; ++i) {
            const char * ptr = names_raw.data() + static_cast<size_t>(i) * hdr.name_stride;
            size_t len = 0;
            while (len < hdr.name_stride && ptr[len] != '\0') ++len;
            emotion_names.emplace_back(ptr, len);
        }

        const size_t D = hdr.n_embd;
        const size_t E = hdr.n_emotions;
        if (!read_f32_vec(emotion_va_priors, E * 2)) return false;

        if (!read_f32_vec(va_v_early,      D)) return false;
        if (!read_f32_vec(va_a_early,      D)) return false;
        if (!read_f32_vec(mean_early,      D)) return false;
        if (!read_f32_vec(u_neut_early,    static_cast<size_t>(hdr.k_neut_early) * D)) return false;
        if (!read_f32_vec(l179_dirs_early, E * D)) return false;

        if (!read_f32_vec(va_v_late,      D)) return false;
        if (!read_f32_vec(va_a_late,      D)) return false;
        if (!read_f32_vec(mean_late,      D)) return false;
        if (!read_f32_vec(u_neut_late,    static_cast<size_t>(hdr.k_neut_late) * D)) return false;
        if (!read_f32_vec(l179_dirs_late, E * D)) return false;

        std::vector<float> cstats;
        if (!read_f32_vec(cstats, static_cast<size_t>(hdr.n_champions) * 2)) return false;
        for (uint32_t i = 0; i < std::min<uint32_t>(hdr.n_champions, 9); ++i) {
            champ_mean[i] = cstats[i * 2 + 0];
            champ_std[i]  = std::max(cstats[i * 2 + 1], 1e-5f);
        }

        n_embd           = hdr.n_embd;
        n_emotions       = hdr.n_emotions;
        layer_early      = hdr.layer_early;
        layer_late       = hdr.layer_late;
        k_neut_early     = hdr.k_neut_early;
        k_neut_late      = hdr.k_neut_late;
        name_stride      = hdr.name_stride;
        n_champions      = hdr.n_champions;
        resid_norm_early = hdr.resid_norm_early;
        resid_norm_late  = hdr.resid_norm_late;
        path             = filepath;
        loaded           = true;
        return true;
    }

    bool load_auto() {
        std::vector<std::string> candidates;
        if (const char * env_p = std::getenv("LLAMA_TELEMETRY_BASIS"); env_p && env_p[0] != '\0') {
            candidates.emplace_back(env_p);
        }
        candidates.emplace_back("results/phase1_v1_m3pro/telemetry_basis.bin");
        candidates.emplace_back("/Volumes/External NVMe/Development/qwen4-mechinterp/results/phase1_v1_m3pro/telemetry_basis.bin");
        for (const auto & p : candidates) {
            if (std::filesystem::exists(p) && load_file(p)) {
                return true;
            }
        }
        return false;
    }
};

struct server_telemetry_hub {
    static constexpr int MAX_CAP_B   = 16;
    static constexpr int N_EMBD      = 2048;
    static constexpr int N_HC        = 4;
    static constexpr int N_SHEXP     = 512;
    static constexpr int N_EXPERT    = 256;
    static constexpr int N_TOPK      = 8;
    static constexpr int N_GDN_H     = 32;
    static constexpr int TURB_WIN    = 12;
    static constexpr size_t RING_MAX = 128;

    server_telemetry_basis basis;
    bool                   env_always_enabled = false;
    std::atomic<int>       subscribers { 0 };
    std::atomic<uint64_t>  events_emitted { 0 };

    // Per-batch captured tap buffers (decode thread only)
    bool  capture_active  = false;
    bool  captured_any    = false;
    int   batch_size_hint = 1;

    struct TapSlice {
        bool hit     = false;
        int  ubatch_B = 0;
        int  start_b  = 0;
        int  cap_B    = 0;
    };

    TapSlice sl_l10, sl_l27;
    TapSlice sl_sw14, sl_sw15, sl_sw30;
    TapSlice sl_ml21, sl_mt21, sl_mw21;
    TapSlice sl_ml16, sl_mt16, sl_mw16;
    TapSlice sl_beta28, sl_alpha14;

    std::vector<uint8_t> scratch;
    std::vector<float>   h_l10;       // [MAX_CAP_B * N_EMBD] (mean over 4 HC streams)
    std::vector<float>   h_l27;       // [MAX_CAP_B * N_EMBD]
    std::vector<float>   sw14_n403;   // [MAX_CAP_B]
    std::vector<float>   sw14_n490;   // [MAX_CAP_B]
    std::vector<float>   sw15_n071;   // [MAX_CAP_B]
    std::vector<float>   sw30_n128;   // [MAX_CAP_B]
    std::vector<float>   ml21;        // [MAX_CAP_B * N_EXPERT]
    std::vector<int32_t> mt21;        // [MAX_CAP_B * N_TOPK]
    std::vector<float>   mw21;        // [MAX_CAP_B * N_TOPK]
    std::vector<float>   ml16;        // [MAX_CAP_B * N_EXPERT]
    std::vector<int32_t> mt16;        // [MAX_CAP_B * N_TOPK]
    std::vector<float>   mw16;        // [MAX_CAP_B * N_TOPK]
    std::vector<float>   beta28_h26;  // [MAX_CAP_B]
    std::vector<float>   alpha14_h09; // [MAX_CAP_B]

    // Per-slot turbulence rolling history (decode thread only)
    struct SlotHistory {
        bool   has_prev    = false;
        float  prev_v      = 0.0f;
        float  prev_a      = 0.0f;
        float  prev_vel    = 0.0f;
        float  prev_accel  = 0.0f;
        int    last_n_gen  = 0;
        int64_t t_gen_start_us = 0;
        int64_t t_prev_tok_us  = 0;
        double  ema_tok_per_s  = 0.0;
        std::deque<float> v_win;
        std::deque<float> a_win;
        std::deque<int>   e190_win;
    };
    std::unordered_map<int, SlotHistory> slot_hist;

    // Pub/Sub ring buffer (thread-safe across decode thread & HTTP SSE threads)
    struct Event {
        uint64_t    seq = 0;
        std::string kind; // "token" or "steering"
        std::string json_str;
    };

    mutable std::mutex      mtx;
    std::condition_variable cv;
    uint64_t                next_seq = 1;
    std::deque<Event>       ring;
    tel_json                last_token_json = nullptr;
    tel_json                last_steering_json = tel_json::object();

    void init() {
        const char * en = std::getenv("LLAMA_TELEMETRY_ENABLED");
        env_always_enabled = (en && en[0] != '\0' && std::atoi(en) != 0);
        basis.load_auto();

        h_l10.assign(MAX_CAP_B * N_EMBD, 0.0f);
        h_l27.assign(MAX_CAP_B * N_EMBD, 0.0f);
        sw14_n403.assign(MAX_CAP_B, 0.0f);
        sw14_n490.assign(MAX_CAP_B, 0.0f);
        sw15_n071.assign(MAX_CAP_B, 0.0f);
        sw30_n128.assign(MAX_CAP_B, 0.0f);
        ml21.assign(MAX_CAP_B * N_EXPERT, 0.0f);
        mt21.assign(MAX_CAP_B * N_TOPK, -1);
        mw21.assign(MAX_CAP_B * N_TOPK, 0.0f);
        ml16.assign(MAX_CAP_B * N_EXPERT, 0.0f);
        mt16.assign(MAX_CAP_B * N_TOPK, -1);
        mw16.assign(MAX_CAP_B * N_TOPK, 0.0f);
        beta28_h26.assign(MAX_CAP_B, 0.0f);
        alpha14_h09.assign(MAX_CAP_B, 0.0f);
        scratch.reserve(256 * 1024);
    }

    bool should_tap() const {
        return env_always_enabled || subscribers.load(std::memory_order_relaxed) > 0;
    }

    void add_subscriber() {
        subscribers.fetch_add(1, std::memory_order_relaxed);
    }

    void remove_subscriber() {
        const int prev = subscribers.fetch_sub(1, std::memory_order_relaxed);
        if (prev <= 0) {
            subscribers.store(0, std::memory_order_relaxed);
        }
    }

    void begin_batch(int n_batch_tokens) {
        capture_active  = true;
        captured_any    = false;
        batch_size_hint = std::max(1, n_batch_tokens);
        sl_l10 = sl_l27 = sl_sw14 = sl_sw15 = sl_sw30 = {};
        sl_ml21 = sl_mt21 = sl_mw21 = {};
        sl_ml16 = sl_mt16 = sl_mw16 = {};
        sl_beta28 = sl_alpha14 = {};
    }

    void end_batch() {
        capture_active = false;
    }

    static inline float read_f32(const uint8_t * base, ggml_type type, size_t off) {
        if (type == GGML_TYPE_F32)  return *reinterpret_cast<const float *>(base + off);
        if (type == GGML_TYPE_F16)  return ggml_fp16_to_fp32(*reinterpret_cast<const ggml_fp16_t *>(base + off));
        if (type == GGML_TYPE_BF16) return ggml_bf16_to_fp32(*reinterpret_cast<const ggml_bf16_t *>(base + off));
        return 0.0f;
    }

    static inline float safe_f(float x) {
        return std::isfinite(x) ? x : 0.0f;
    }

    static inline double round4(double x) {
        if (!std::isfinite(x)) return 0.0;
        return std::round(x * 10000.0) / 10000.0;
    }

    static inline int resolve_bi(const TapSlice & sl, int tok_idx) {
        if (!sl.hit || sl.cap_B <= 0) return -1;
        if (sl.cap_B == 1) return 0;
        if (tok_idx >= sl.start_b && tok_idx < sl.ubatch_B) {
            return tok_idx - sl.start_b;
        }
        return sl.cap_B - 1;
    }

    // Copy contiguous byte slice [off_start, off_end) from tensor into host ptr (or direct host pointer)
    const uint8_t * fetch_slice(const ggml_tensor * t, size_t off_start, size_t off_end, size_t & base_off_out) {
        const size_t total = ggml_nbytes(t);
        if (off_start >= total || off_end <= off_start) return nullptr;
        if (off_end > total) off_end = total;
        if (ggml_backend_buffer_is_host(t->buffer)) {
            base_off_out = 0;
            return static_cast<const uint8_t *>(t->data);
        }
        const size_t span = off_end - off_start;
        if (scratch.size() < span) {
            scratch.resize(span);
        }
        ggml_backend_tensor_get(t, scratch.data(), off_start, span);
        base_off_out = off_start;
        return scratch.data();
    }

    static inline void compute_cap_window(int B, int & start_b, int & cap_B) {
        if (B <= MAX_CAP_B) {
            start_b = 0;
            cap_B   = B;
        } else {
            // Large prefill ubatch: only grab the final token (keeps GPU->CPU transfer <30 KB!)
            start_b = B - 1;
            cap_B   = 1;
        }
    }

    bool on_eval(struct ggml_tensor * t, bool ask) {
        if (!capture_active) return false;

        const char * name = t->name;
        if (!name || name[0] == '\0') return false;

        // Fast prefix/first-char filter (called on every node when subscribed)
        enum Kind {
            K_NONE = 0,
            K_L10, K_L27,
            K_SW14, K_SW15, K_SW30,
            K_ML21, K_MT21, K_MW21,
            K_ML16, K_MT16, K_MW16,
            K_BETA28, K_ALPHA14,
        };
        Kind k = K_NONE;
        switch (name[0]) {
            case 'l':
                if      (std::strcmp(name, "l_last-10") == 0) k = K_L10;
                else if (std::strcmp(name, "l_last-27") == 0) k = K_L27;
                break;
            case 'f':
                if      (std::strcmp(name, "ffn_swiglu-14") == 0)           k = K_SW14;
                else if (std::strcmp(name, "ffn_swiglu-15") == 0)           k = K_SW15;
                else if (std::strcmp(name, "ffn_swiglu-30") == 0)           k = K_SW30;
                else if (std::strcmp(name, "ffn_moe_logits-21") == 0)       k = K_ML21;
                else if (std::strcmp(name, "ffn_moe_topk-21") == 0)         k = K_MT21;
                else if (std::strcmp(name, "ffn_moe_weights_norm-21") == 0) k = K_MW21;
                else if (std::strcmp(name, "ffn_moe_logits-16") == 0)       k = K_ML16;
                else if (std::strcmp(name, "ffn_moe_topk-16") == 0)         k = K_MT16;
                else if (std::strcmp(name, "ffn_moe_weights_norm-16") == 0) k = K_MW16;
                break;
            case 'b':
                if (std::strcmp(name, "beta_sigmoid-28") == 0) k = K_BETA28;
                break;
            case 'a':
                if (std::strcmp(name, "a_softplus-14") == 0) k = K_ALPHA14;
                break;
            default:
                break;
        }
        if (k == K_NONE) return false;
        if (ask) return true;

        captured_any = true;
        size_t base_off = 0;

        switch (k) {
            case K_L10:
            case K_L27: {
                // Expected [2048, 4, B] (Qwen4exp 4-stream HC) or [2048, B, 1]
                if (t->ne[0] != N_EMBD) break;
                const bool is_hc = (t->ne[1] == N_HC && t->ne[2] >= 1);
                const int B = is_hc ? static_cast<int>(t->ne[2]) : static_cast<int>(t->ne[1]);
                if (B <= 0) break;
                int sb = 0, cb = 0;
                compute_cap_window(B, sb, cb);
                const size_t stride_b = is_hc ? t->nb[2] : t->nb[1];
                const uint8_t * raw = fetch_slice(t, static_cast<size_t>(sb) * stride_b, static_cast<size_t>(B) * stride_b, base_off);
                if (!raw) break;

                auto & dst_vec = (k == K_L10) ? h_l10 : h_l27;
                auto & sl      = (k == K_L10) ? sl_l10 : sl_l27;
                for (int bi = 0; bi < cb; ++bi) {
                    const int b = sb + bi;
                    float * dst = dst_vec.data() + static_cast<size_t>(bi) * N_EMBD;
                    if (is_hc) {
                        std::fill(dst, dst + N_EMBD, 0.0f);
                        for (int h = 0; h < N_HC; ++h) {
                            const size_t row_off = static_cast<size_t>(b) * t->nb[2] + static_cast<size_t>(h) * t->nb[1] - base_off;
                            for (int d = 0; d < N_EMBD; ++d) {
                                dst[d] += read_f32(raw, t->type, row_off + static_cast<size_t>(d) * t->nb[0]);
                            }
                        }
                        constexpr float inv_hc = 1.0f / static_cast<float>(N_HC);
                        for (int d = 0; d < N_EMBD; ++d) dst[d] *= inv_hc;
                    } else {
                        const size_t row_off = static_cast<size_t>(b) * t->nb[1] - base_off;
                        for (int d = 0; d < N_EMBD; ++d) {
                            dst[d] = read_f32(raw, t->type, row_off + static_cast<size_t>(d) * t->nb[0]);
                        }
                    }
                }
                sl = { true, B, sb, cb };
                break;
            }
            case K_SW14:
            case K_SW15:
            case K_SW30: {
                // [512, B, 1]
                if (t->ne[0] != N_SHEXP || t->ne[2] != 1 || t->ne[1] <= 0) break;
                const int B = static_cast<int>(t->ne[1]);
                int sb = 0, cb = 0;
                compute_cap_window(B, sb, cb);
                const uint8_t * raw = fetch_slice(t, static_cast<size_t>(sb) * t->nb[1], static_cast<size_t>(B) * t->nb[1], base_off);
                if (!raw) break;
                for (int bi = 0; bi < cb; ++bi) {
                    const size_t row_off = static_cast<size_t>(sb + bi) * t->nb[1] - base_off;
                    if (k == K_SW14) {
                        sw14_n403[bi] = read_f32(raw, t->type, row_off + 403u * t->nb[0]);
                        sw14_n490[bi] = read_f32(raw, t->type, row_off + 490u * t->nb[0]);
                    } else if (k == K_SW15) {
                        sw15_n071[bi] = read_f32(raw, t->type, row_off + 71u * t->nb[0]);
                    } else {
                        sw30_n128[bi] = read_f32(raw, t->type, row_off + 128u * t->nb[0]);
                    }
                }
                if (k == K_SW14) sl_sw14 = { true, B, sb, cb };
                else if (k == K_SW15) sl_sw15 = { true, B, sb, cb };
                else sl_sw30 = { true, B, sb, cb };
                break;
            }
            case K_ML21:
            case K_ML16: {
                // [256, B]
                if (t->ne[0] != N_EXPERT || t->ne[1] <= 0) break;
                const int B = static_cast<int>(t->ne[1]);
                int sb = 0, cb = 0;
                compute_cap_window(B, sb, cb);
                const uint8_t * raw = fetch_slice(t, static_cast<size_t>(sb) * t->nb[1], static_cast<size_t>(B) * t->nb[1], base_off);
                if (!raw) break;
                auto & dst_vec = (k == K_ML21) ? ml21 : ml16;
                auto & sl      = (k == K_ML21) ? sl_ml21 : sl_ml16;
                for (int bi = 0; bi < cb; ++bi) {
                    const size_t row_off = static_cast<size_t>(sb + bi) * t->nb[1] - base_off;
                    float * dst = dst_vec.data() + static_cast<size_t>(bi) * N_EXPERT;
                    for (int e = 0; e < N_EXPERT; ++e) {
                        dst[e] = read_f32(raw, t->type, row_off + static_cast<size_t>(e) * t->nb[0]);
                    }
                }
                sl = { true, B, sb, cb };
                break;
            }
            case K_MT21:
            case K_MT16: {
                // [8, B] I32
                if (t->ne[0] != N_TOPK || t->ne[1] <= 0 || t->type != GGML_TYPE_I32) break;
                const int B = static_cast<int>(t->ne[1]);
                int sb = 0, cb = 0;
                compute_cap_window(B, sb, cb);
                const uint8_t * raw = fetch_slice(t, static_cast<size_t>(sb) * t->nb[1], static_cast<size_t>(B) * t->nb[1], base_off);
                if (!raw) break;
                auto & dst_vec = (k == K_MT21) ? mt21 : mt16;
                auto & sl      = (k == K_MT21) ? sl_mt21 : sl_mt16;
                for (int bi = 0; bi < cb; ++bi) {
                    const size_t row_off = static_cast<size_t>(sb + bi) * t->nb[1] - base_off;
                    int32_t * dst = dst_vec.data() + static_cast<size_t>(bi) * N_TOPK;
                    for (int i = 0; i < N_TOPK; ++i) {
                        dst[i] = *reinterpret_cast<const int32_t *>(raw + row_off + static_cast<size_t>(i) * t->nb[0]);
                    }
                }
                sl = { true, B, sb, cb };
                break;
            }
            case K_MW21:
            case K_MW16: {
                // [8, B] or [1, 8, B]
                int B = 0;
                size_t stride_b = 0, stride_k = 0;
                if (t->ne[0] == N_TOPK && t->ne[1] > 0) {
                    B = static_cast<int>(t->ne[1]);
                    stride_b = t->nb[1];
                    stride_k = t->nb[0];
                } else if (t->ne[0] == 1 && t->ne[1] == N_TOPK && t->ne[2] > 0) {
                    B = static_cast<int>(t->ne[2]);
                    stride_b = t->nb[2];
                    stride_k = t->nb[1];
                } else {
                    break;
                }
                int sb = 0, cb = 0;
                compute_cap_window(B, sb, cb);
                const uint8_t * raw = fetch_slice(t, static_cast<size_t>(sb) * stride_b, static_cast<size_t>(B) * stride_b, base_off);
                if (!raw) break;
                auto & dst_vec = (k == K_MW21) ? mw21 : mw16;
                auto & sl      = (k == K_MW21) ? sl_mw21 : sl_mw16;
                for (int bi = 0; bi < cb; ++bi) {
                    const size_t row_off = static_cast<size_t>(sb + bi) * stride_b - base_off;
                    float * dst = dst_vec.data() + static_cast<size_t>(bi) * N_TOPK;
                    for (int i = 0; i < N_TOPK; ++i) {
                        dst[i] = read_f32(raw, t->type, row_off + static_cast<size_t>(i) * stride_k);
                    }
                }
                sl = { true, B, sb, cb };
                break;
            }
            case K_BETA28:
            case K_ALPHA14: {
                // [32, B], [32, 1, B], [1, 32, B], or [1, 32, 1, B]
                int B = 0;
                size_t stride_b = 0, stride_h = 0;
                if (t->ne[0] == N_GDN_H && t->ne[1] > 0 && t->ne[2] == 1) {
                    B = static_cast<int>(t->ne[1]); stride_b = t->nb[1]; stride_h = t->nb[0];
                } else if (t->ne[0] == N_GDN_H && t->ne[1] == 1 && t->ne[2] > 0) {
                    B = static_cast<int>(t->ne[2]); stride_b = t->nb[2]; stride_h = t->nb[0];
                } else if (t->ne[0] == 1 && t->ne[1] == N_GDN_H && t->ne[2] > 0 && t->ne[3] == 1) {
                    B = static_cast<int>(t->ne[2]); stride_b = t->nb[2]; stride_h = t->nb[1];
                } else if (t->ne[0] == 1 && t->ne[1] == N_GDN_H && t->ne[2] == 1 && t->ne[3] > 0) {
                    B = static_cast<int>(t->ne[3]); stride_b = t->nb[3]; stride_h = t->nb[1];
                } else {
                    break;
                }
                int sb = 0, cb = 0;
                compute_cap_window(B, sb, cb);
                const uint8_t * raw = fetch_slice(t, static_cast<size_t>(sb) * stride_b, static_cast<size_t>(B) * stride_b, base_off);
                if (!raw) break;
                const uint32_t head_idx = (k == K_BETA28) ? 26u : 9u;
                auto & dst_vec = (k == K_BETA28) ? beta28_h26 : alpha14_h09;
                auto & sl      = (k == K_BETA28) ? sl_beta28 : sl_alpha14;
                for (int bi = 0; bi < cb; ++bi) {
                    const size_t row_off = static_cast<size_t>(sb + bi) * stride_b - base_off;
                    dst_vec[bi] = read_f32(raw, t->type, row_off + head_idx * stride_h);
                }
                sl = { true, B, sb, cb };
                break;
            }
            default:
                break;
        }
        return true;
    }

    static float dot_f32(const float * a, const float * b, size_t n) {
        double acc = 0.0;
        for (size_t i = 0; i < n; ++i) {
            acc += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        }
        return static_cast<float>(acc);
    }

    struct LayerProj {
        float v          = 0.0f;
        float a          = 0.0f;
        float resid_norm = 0.0f;
        std::vector<std::pair<std::string, float>> top5;
    };

    LayerProj project_layer(const float * h, bool is_late) const {
        LayerProj out;
        if (!basis.loaded || !h) return out;
        const size_t D = basis.n_embd;
        const size_t E = basis.n_emotions;

        double rn2 = 0.0;
        for (size_t i = 0; i < D; ++i) rn2 += static_cast<double>(h[i]) * static_cast<double>(h[i]);
        out.resid_norm = static_cast<float>(std::sqrt(rn2));

        const auto & mean   = is_late ? basis.mean_late       : basis.mean_early;
        const auto & u_neut = is_late ? basis.u_neut_late     : basis.u_neut_early;
        const uint32_t k_n  = is_late ? basis.k_neut_late     : basis.k_neut_early;
        const auto & va_v   = is_late ? basis.va_v_late       : basis.va_v_early;
        const auto & va_a   = is_late ? basis.va_a_late       : basis.va_a_early;
        const auto & l179   = is_late ? basis.l179_dirs_late  : basis.l179_dirs_early;

        std::vector<float> x(D);
        for (size_t i = 0; i < D; ++i) x[i] = h[i] - mean[i];

        // §1.1 Neutral-PCA denoising: x <- x - U_neut^T (U_neut x)
        for (uint32_t k = 0; k < k_n; ++k) {
            const float * uk = u_neut.data() + static_cast<size_t>(k) * D;
            const float c = dot_f32(x.data(), uk, D);
            for (size_t i = 0; i < D; ++i) x[i] -= c * uk[i];
        }

        double xn2 = 0.0;
        for (size_t i = 0; i < D; ++i) xn2 += static_cast<double>(x[i]) * static_cast<double>(x[i]);
        const float inv_n = 1.0f / static_cast<float>(std::max(std::sqrt(xn2), 1e-8));
        for (size_t i = 0; i < D; ++i) x[i] *= inv_n;

        out.v = safe_f(dot_f32(x.data(), va_v.data(), D));
        out.a = safe_f(dot_f32(x.data(), va_a.data(), D));

        // Top-5 emotion cosine matches out of 179
        std::vector<std::pair<float, uint32_t>> scores(E);
        for (uint32_t e = 0; e < E; ++e) {
            scores[e] = { dot_f32(x.data(), l179.data() + static_cast<size_t>(e) * D, D), e };
        }
        const size_t k_top = std::min<size_t>(5, E);
        std::partial_sort(scores.begin(), scores.begin() + k_top, scores.end(),
            [](const auto & a, const auto & b) { return a.first > b.first; });
        out.top5.reserve(k_top);
        for (size_t i = 0; i < k_top; ++i) {
            out.top5.emplace_back(basis.emotion_names[scores[i].second], safe_f(scores[i].first));
        }
        return out;
    }

    struct ExpertInfo {
        float logit   = 0.0f;
        float z       = 0.0f;
        bool  in_top8 = false;
        float weight  = 0.0f;
    };

    ExpertInfo eval_expert(
            int expert_id, int champ_idx,
            const TapSlice & sl_ml, const std::vector<float> & ml,
            const TapSlice & sl_mt, const std::vector<int32_t> & mt,
            const TapSlice & sl_mw, const std::vector<float> & mw,
            int tok_idx) const {
        ExpertInfo info;
        const int bi_l = resolve_bi(sl_ml, tok_idx);
        if (bi_l < 0) return info;

        const float * logits = ml.data() + static_cast<size_t>(bi_l) * N_EXPERT;
        info.logit = safe_f(logits[expert_id]);
        info.z     = safe_f((info.logit - basis.champ_mean[champ_idx]) / basis.champ_std[champ_idx]);

        const int bi_t = resolve_bi(sl_mt, tok_idx);
        const int bi_w = resolve_bi(sl_mw, tok_idx);
        if (bi_t >= 0) {
            const int32_t * topk = mt.data() + static_cast<size_t>(bi_t) * N_TOPK;
            const float   * wts  = (bi_w >= 0) ? (mw.data() + static_cast<size_t>(bi_w) * N_TOPK) : nullptr;
            for (int k = 0; k < N_TOPK; ++k) {
                if (topk[k] == expert_id) {
                    info.in_top8 = true;
                    info.weight  = wts ? safe_f(wts[k]) : (1.0f / N_TOPK);
                    break;
                }
            }
        } else {
            // Reconstruct exact top-8 + softmax weights directly from ffn_moe_logits if topk op was fused
            std::array<std::pair<float, int>, N_EXPERT> arr;
            for (int e = 0; e < N_EXPERT; ++e) arr[e] = { logits[e], e };
            std::partial_sort(arr.begin(), arr.begin() + N_TOPK, arr.end(),
                [](const auto & a, const auto & b) { return a.first > b.first; });
            float max_v = arr[0].first;
            double sum_e = 0.0;
            for (int k = 0; k < N_TOPK; ++k) sum_e += std::exp(static_cast<double>(arr[k].first - max_v));
            for (int k = 0; k < N_TOPK; ++k) {
                if (arr[k].second == expert_id) {
                    info.in_top8 = true;
                    info.weight  = static_cast<float>(std::exp(static_cast<double>(arr[k].first - max_v)) / std::max(sum_e, 1e-12));
                    break;
                }
            }
        }
        return info;
    }

    void publish_event(const std::string & kind, const tel_json & payload, bool is_token) {
        std::string dumped = payload.dump(-1, ' ', false, tel_json::error_handler_t::replace);
        {
            std::lock_guard<std::mutex> lk(mtx);
            const uint64_t seq = next_seq++;
            if (is_token) {
                last_token_json = payload;
                events_emitted.fetch_add(1, std::memory_order_relaxed);
            } else if (kind == "steering") {
                last_steering_json = payload;
            }
            ring.push_back(Event { seq, kind, std::move(dumped) });
            while (ring.size() > RING_MAX) {
                ring.pop_front();
            }
        }
        cv.notify_all();
    }

    void publish_steering(const tel_json & steering_json) {
        publish_event("steering", steering_json, false);
    }

    void publish_relief(const tel_json & relief_json) {
        publish_event("relief", relief_json, false);
    }

    void emit_token(
            llama_context * ctx,
            const llama_vocab * vocab,
            int slot_id,
            int n_gen,
            llama_token tok_id,
            const std::string & tok_text,
            int tok_idx,
            double tok_per_s,
            const tel_json & steering_compact) {
        if (!captured_any && !should_tap()) return;

        // 1. Exact next-token Shannon entropy (bits) + sampled token logprob from logits
        float entropy_bits = 0.0f;
        float tok_logprob  = 0.0f;
        float tok_prob     = 1.0f;
        const float * logits = llama_get_logits_ith(ctx, tok_idx);
        const int n_vocab    = vocab ? llama_vocab_n_tokens(vocab) : 0;
        if (logits && n_vocab > 0) {
            float max_l = logits[0];
            for (int i = 1; i < n_vocab; ++i) {
                if (logits[i] > max_l) max_l = logits[i];
            }
            double sum_exp = 0.0;
            double sum_dx_exp = 0.0;
            for (int i = 0; i < n_vocab; ++i) {
                const double dx = static_cast<double>(logits[i] - max_l);
                const double w  = std::exp(dx);
                sum_exp    += w;
                sum_dx_exp += dx * w;
            }
            const double log_z = std::log(std::max(sum_exp, 1e-30));
            const double h_nats = std::max(0.0, log_z - (sum_dx_exp / std::max(sum_exp, 1e-30)));
            entropy_bits = static_cast<float>(h_nats / 0.6931471805599453);
            if (tok_id >= 0 && tok_id < n_vocab) {
                const double lp = static_cast<double>(logits[tok_id] - max_l) - log_z;
                tok_logprob = static_cast<float>(lp);
                tok_prob    = static_cast<float>(std::exp(lp));
            }
        }

        // 2. Project L10 & L27 residual streams onto VA axes + 179-emotion basis
        const int bi_l10 = resolve_bi(sl_l10, tok_idx);
        const int bi_l27 = resolve_bi(sl_l27, tok_idx);
        const LayerProj p10 = (bi_l10 >= 0) ? project_layer(h_l10.data() + static_cast<size_t>(bi_l10) * N_EMBD, false) : LayerProj{};
        const LayerProj p27 = (bi_l27 >= 0) ? project_layer(h_l27.data() + static_cast<size_t>(bi_l27) * N_EMBD, true)  : LayerProj{};

        // 3. Champion MoE experts, shared SwiGLU neurons, and GDN gates
        const ExpertInfo e190 = eval_expert(190, 0, sl_ml21, ml21, sl_mt21, mt21, sl_mw21, mw21, tok_idx);
        const ExpertInfo e069 = eval_expert( 69, 1, sl_ml16, ml16, sl_mt16, mt16, sl_mw16, mw16, tok_idx);
        const ExpertInfo e041 = eval_expert( 41, 2, sl_ml21, ml21, sl_mt21, mt21, sl_mw21, mw21, tok_idx);

        const int bi_sw14 = resolve_bi(sl_sw14, tok_idx);
        const int bi_sw15 = resolve_bi(sl_sw15, tok_idx);
        const int bi_sw30 = resolve_bi(sl_sw30, tok_idx);
        const int bi_b28  = resolve_bi(sl_beta28, tok_idx);
        const int bi_a14  = resolve_bi(sl_alpha14, tok_idx);

        const float n403_v = (bi_sw14 >= 0) ? safe_f(sw14_n403[bi_sw14]) : 0.0f;
        const float n490_v = (bi_sw14 >= 0) ? safe_f(sw14_n490[bi_sw14]) : 0.0f;
        const float n071_v = (bi_sw15 >= 0) ? safe_f(sw15_n071[bi_sw15]) : 0.0f;
        const float n128_v = (bi_sw30 >= 0) ? safe_f(sw30_n128[bi_sw30]) : 0.0f;
        const float h26_v  = (bi_b28  >= 0) ? safe_f(beta28_h26[bi_b28]) : 0.0f;
        const float h09_v  = (bi_a14  >= 0) ? safe_f(alpha14_h09[bi_a14]) : 0.0f;

        auto z_of = [&](float val, int cidx) -> float {
            return safe_f((val - basis.champ_mean[cidx]) / basis.champ_std[cidx]);
        };

        // 4. Emotional turbulence (velocity, acceleration, jerk, rolling VA variance, E190 flip rate)
        const int64_t now_us = std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count();
        auto & hist = slot_hist[slot_id];
        if (n_gen <= 1 || n_gen < hist.last_n_gen) {
            hist = SlotHistory{};
            hist.t_gen_start_us = now_us;
            hist.t_prev_tok_us  = now_us;
        } else {
            const int64_t dt_us = std::max<int64_t>(1, now_us - hist.t_prev_tok_us);
            const double inst_tps = 1e6 / static_cast<double>(dt_us);
            hist.ema_tok_per_s = (hist.ema_tok_per_s <= 0.0) ? inst_tps : (0.75 * hist.ema_tok_per_s + 0.25 * inst_tps);
            hist.t_prev_tok_us = now_us;
        }
        if (tok_per_s <= 0.0) {
            tok_per_s = hist.ema_tok_per_s;
        }
        hist.last_n_gen = n_gen;

        float vel_va   = 0.0f;
        float accel_va = 0.0f;
        float jerk_va  = 0.0f;
        if (hist.has_prev) {
            vel_va   = std::hypot(p27.v - hist.prev_v, p27.a - hist.prev_a);
            accel_va = vel_va - hist.prev_vel;
            jerk_va  = std::fabs(accel_va - hist.prev_accel);
        }
        hist.prev_v     = p27.v;
        hist.prev_a     = p27.a;
        hist.prev_vel   = vel_va;
        hist.prev_accel = accel_va;
        hist.has_prev   = true;

        hist.v_win.push_back(p27.v);
        hist.a_win.push_back(p27.a);
        hist.e190_win.push_back(e190.in_top8 ? 1 : 0);
        while (hist.v_win.size() > TURB_WIN)    hist.v_win.pop_front();
        while (hist.a_win.size() > TURB_WIN)    hist.a_win.pop_front();
        while (hist.e190_win.size() > TURB_WIN) hist.e190_win.pop_front();

        auto calc_var = [](const std::deque<float> & q) -> float {
            if (q.size() < 2) return 0.0f;
            double m = 0.0;
            for (float x : q) m += x;
            m /= static_cast<double>(q.size());
            double v = 0.0;
            for (float x : q) { const double d = x - m; v += d * d; }
            return static_cast<float>(v / static_cast<double>(q.size()));
        };
        const float rolling_var_va = calc_var(hist.v_win) + calc_var(hist.a_win);
        float e190_flip_rate = 0.0f;
        if (hist.e190_win.size() >= 2) {
            int flips = 0;
            for (size_t i = 1; i < hist.e190_win.size(); ++i) {
                if (hist.e190_win[i] != hist.e190_win[i - 1]) ++flips;
            }
            e190_flip_rate = static_cast<float>(flips) / static_cast<float>(hist.e190_win.size() - 1);
        }

        // Composite turbulence index in [0, ~2+] combining normalized VA velocity, entropy, and router flips
        const float turb_index = std::min(5.0f, vel_va * 4.0f + entropy_bits * 0.12f + e190_flip_rate * 0.5f);

        auto top_json = [](const std::vector<std::pair<std::string, float>> & t5) {
            tel_json arr = tel_json::array();
            for (const auto & [name, sc] : t5) {
                arr.push_back({ { "emotion", name }, { "score", round4(sc) } });
            }
            return arr;
        };

        const int64_t ts_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::system_clock::now().time_since_epoch()).count();

        tel_json ev = {
            { "ts_ms",      ts_ms },
            { "slot_id",    slot_id },
            { "n_gen",      n_gen },
            { "token_id",   tok_id },
            { "token",      tok_text },
            { "logprob",    round4(tok_logprob) },
            { "prob",       round4(tok_prob) },
            { "tok_per_s",  round4(tok_per_s) },
            { "state", {
                { "v_10",          round4(p10.v) },
                { "a_10",          round4(p10.a) },
                { "resid_norm_10", round4(p10.resid_norm) },
                { "v_27",          round4(p27.v) },
                { "a_27",          round4(p27.a) },
                { "resid_norm_27", round4(p27.resid_norm) },
                { "top5_l27",      top_json(p27.top5) },
                { "top5_l10",      top_json(p10.top5) },
            } },
            { "turbulence", {
                { "index",          round4(turb_index) },
                { "vel_va",         round4(vel_va) },
                { "accel_va",       round4(accel_va) },
                { "jerk_va",        round4(jerk_va) },
                { "rolling_var_va", round4(rolling_var_va) },
                { "entropy_bits",   round4(entropy_bits) },
                { "e190_flip_rate", round4(e190_flip_rate) },
            } },
            { "champions", {
                { "L21_E190", { { "logit", round4(e190.logit) }, { "z", round4(e190.z) }, { "in_top8", e190.in_top8 }, { "weight", round4(e190.weight) } } },
                { "L16_E069", { { "logit", round4(e069.logit) }, { "z", round4(e069.z) }, { "in_top8", e069.in_top8 }, { "weight", round4(e069.weight) } } },
                { "L21_E041", { { "logit", round4(e041.logit) }, { "z", round4(e041.z) }, { "in_top8", e041.in_top8 }, { "weight", round4(e041.weight) } } },
                { "L14_N403", { { "val",   round4(n403_v) },     { "z", round4(z_of(n403_v, 3)) } } },
                { "L14_N490", { { "val",   round4(n490_v) },     { "z", round4(z_of(n490_v, 4)) } } },
                { "L15_N071", { { "val",   round4(n071_v) },     { "z", round4(z_of(n071_v, 5)) } } },
                { "L30_N128", { { "val",   round4(n128_v) },     { "z", round4(z_of(n128_v, 6)) } } },
                { "L28_H26",  { { "val",   round4(h26_v)  },     { "z", round4(z_of(h26_v,  7)) } } },
                { "L14_H09",  { { "val",   round4(h09_v)  },     { "z", round4(z_of(h09_v,  8)) } } },
            } },
            { "steering", steering_compact },
        };

        publish_event("token", ev, true);
    }

    tel_json snapshot_json(size_t max_recent = 32) const {
        std::lock_guard<std::mutex> lk(mtx);
        tel_json recent_arr = tel_json::array();
        const size_t n = ring.size();
        const size_t start = (n > max_recent) ? (n - max_recent) : 0;
        for (size_t i = start; i < n; ++i) {
            if (ring[i].kind == "token") {
                try {
                    recent_arr.push_back(tel_json::parse(ring[i].json_str));
                } catch (...) {}
            }
        }
        return tel_json {
            { "enabled",        should_tap() },
            { "always_enabled", env_always_enabled },
            { "basis_loaded",   basis.loaded },
            { "basis_path",     basis.path },
            { "n_emotions",     basis.loaded ? basis.n_emotions : 0 },
            { "subscribers",    subscribers.load(std::memory_order_relaxed) },
            { "events_emitted", events_emitted.load(std::memory_order_relaxed) },
            { "last_seq",       next_seq > 1 ? (next_seq - 1) : 0 },
            { "last_event",     last_token_json },
            { "steering",       last_steering_json },
            { "recent",         std::move(recent_arr) },
        };
    }

    uint64_t current_seq() const {
        std::lock_guard<std::mutex> lk(mtx);
        return next_seq > 1 ? (next_seq - 1) : 0;
    }

    // Pop all events with seq > cursor (waits up to timeout_ms if empty)
    std::vector<Event> wait_events_since(uint64_t & cursor, int timeout_ms, const std::function<bool()> & should_stop) {
        std::vector<Event> out;
        std::unique_lock<std::mutex> lk(mtx);
        auto has_new = [&]() {
            return (!ring.empty() && ring.back().seq > cursor) || should_stop();
        };
        if (!has_new()) {
            cv.wait_for(lk, std::chrono::milliseconds(timeout_ms), has_new);
        }
        for (const auto & ev : ring) {
            if (ev.seq > cursor) {
                out.push_back(ev);
                cursor = ev.seq;
            }
        }
        return out;
    }
};

static inline bool server_telemetry_cb_eval(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * hub = static_cast<server_telemetry_hub *>(user_data);
    return hub ? hub->on_eval(t, ask) : false;
}
