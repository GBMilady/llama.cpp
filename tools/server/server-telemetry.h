#pragma once

// Patch 0075 v2 (Qwen4-Scope): Real-time per-token whole-brain neural telemetry tap & SSE hub
// Zero extra graph ops / zero GPU syncs when subscribers == 0 (llama_set_eval_callback(ctx, nullptr, nullptr)).
// Supports QW4T v1 & v2 basis files:
//   - L10 (Early), L20 (Deep Internal), L27 (Affective Hub), L39 (Surface Output) VA + 179-emotion projections
//   - Unspoken Inner-Thought suppression gap (L10/L20 vs L39) + homeostatic dampeners & silent internal neurons
//   - Global Workspace 4-stream HC C0..C3 norms & live inter-stream coherence at L21 (ignition) & L39 (sync)
//   - Sparse Dopamine / Value RPE (arXiv:2602.00986) at L18 (29 sparse coordinates: V_t & delta_t = V_t - V_{t-1})
//   - 15 FDR-verified Phase 1 & Whole-Brain champion MoE routers, shared neurons, dampeners & GDN gates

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
#include <functional>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

struct server_telemetry_basis {
    static constexpr size_t MAX_CHAMPIONS = 15;

    bool        loaded = false;
    uint32_t    version = 0;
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
    float    resid_norm_l20   = 4.78f;
    float    resid_norm_l39   = 80.33f;

    std::vector<std::string> emotion_names;
    std::vector<float>       emotion_va_priors; // [n_emotions * 2]

    struct LayerBasis {
        bool     ready  = false;
        uint32_t k_neut = 0;
        std::vector<float> va_v;
        std::vector<float> va_a;
        std::vector<float> mean;
        std::vector<float> u_neut;    // [k_neut * n_embd]
        std::vector<float> l179_dirs; // [n_emotions * n_embd]
    };

    LayerBasis b_l10;
    LayerBasis b_l18;
    LayerBasis b_l20;
    LayerBasis b_l21;
    LayerBasis b_l27;
    LayerBasis b_l31;
    LayerBasis b_l39;
    float      resid_norm_l18 = 4.46f;
    float      resid_norm_l21 = 5.87f;
    float      resid_norm_l31 = 27.09f;

    // Sparse Value / Dopamine RPE (arXiv:2602.00986)
    bool                  rpe_loaded = false;
    uint32_t              rpe_layer  = 18;
    std::vector<uint32_t> rpe_indices;
    std::vector<float>    rpe_weights;
    std::vector<float>    rpe_mu;
    std::vector<float>    rpe_sd;

    // Champion z-score stats [MAX_CHAMPIONS] = (mean, std)
    std::array<float, MAX_CHAMPIONS> champ_mean {};
    std::array<float, MAX_CHAMPIONS> champ_std  {};

    server_telemetry_basis() {
        champ_mean.fill(0.0f);
        champ_std.fill(1.0f);
    }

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
            uint32_t ext[4]; // v2: rpe_layer, rpe_nnz, k_neut_l20, k_neut_l39
        } hdr {};

        f.read(reinterpret_cast<char *>(&hdr), sizeof(hdr));
        if (!f || std::memcmp(hdr.magic, "QW4T", 4) != 0 || (hdr.version < 1 || hdr.version > 3)) {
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
        auto read_u32_vec = [&](std::vector<uint32_t> & dst, size_t count) -> bool {
            dst.resize(count);
            if (count == 0) return true;
            f.read(reinterpret_cast<char *>(dst.data()), static_cast<std::streamsize>(count * sizeof(uint32_t)));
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

        auto read_layer_block = [&](LayerBasis & lb, uint32_t k_neut) -> bool {
            if (k_neut > 128) return false;
            lb.k_neut = k_neut;
            if (!read_f32_vec(lb.va_v,      D)) return false;
            if (!read_f32_vec(lb.va_a,      D)) return false;
            if (!read_f32_vec(lb.mean,      D)) return false;
            if (!read_f32_vec(lb.u_neut,    static_cast<size_t>(k_neut) * D)) return false;
            if (!read_f32_vec(lb.l179_dirs, E * D)) return false;
            lb.ready = true;
            return true;
        };

        if (!read_layer_block(b_l10, hdr.k_neut_early)) return false;
        if (!read_layer_block(b_l27, hdr.k_neut_late))  return false;

        champ_mean.fill(0.0f);
        champ_std.fill(1.0f);
        std::vector<float> cstats;
        if (!read_f32_vec(cstats, static_cast<size_t>(hdr.n_champions) * 2)) return false;
        for (size_t i = 0; i < std::min<size_t>(hdr.n_champions, MAX_CHAMPIONS); ++i) {
            champ_mean[i] = cstats[i * 2 + 0];
            champ_std[i]  = std::max(cstats[i * 2 + 1], 1e-5f);
        }

        b_l18 = LayerBasis{};
        b_l20 = LayerBasis{};
        b_l21 = LayerBasis{};
        b_l31 = LayerBasis{};
        b_l39 = LayerBasis{};
        rpe_loaded = false;
        rpe_indices.clear();
        rpe_weights.clear();
        rpe_mu.clear();
        rpe_sd.clear();

        if (hdr.version >= 2) {
            const uint32_t rpe_l    = hdr.ext[0];
            const uint32_t rpe_nnz  = hdr.ext[1];
            const uint32_t k_l20    = hdr.ext[2];
            const uint32_t k_l39    = hdr.ext[3];
            if (rpe_nnz > D) return false;
            if (!read_layer_block(b_l20, k_l20)) return false;
            if (!read_layer_block(b_l39, k_l39)) return false;

            float extra_norms[2] = { 4.78f, 80.33f };
            f.read(reinterpret_cast<char *>(extra_norms), sizeof(extra_norms));
            if (!f) return false;
            resid_norm_l20 = extra_norms[0];
            resid_norm_l39 = extra_norms[1];

            if (!read_u32_vec(rpe_indices, rpe_nnz)) return false;
            if (!read_f32_vec(rpe_weights, rpe_nnz)) return false;
            if (!read_f32_vec(rpe_mu,      rpe_nnz)) return false;
            if (!read_f32_vec(rpe_sd,      rpe_nnz)) return false;
            for (float & s : rpe_sd) s = std::max(s, 1e-6f);
            rpe_layer  = rpe_l;
            rpe_loaded = (rpe_nnz > 0);
        }

        // QW4T v3 trailer: optional VA-only intermediate layers (L18, L21, L31) — no 179-emotion matrices
        if (hdr.version >= 3) {
            uint32_t n_extra_va = 0;
            f.read(reinterpret_cast<char *>(&n_extra_va), sizeof(n_extra_va));
            if (!f || n_extra_va > 16) return false;
            for (uint32_t ei = 0; ei < n_extra_va; ++ei) {
                uint32_t lid = 0, kn = 0;
                float rn = 1.0f;
                f.read(reinterpret_cast<char *>(&lid), sizeof(lid));
                f.read(reinterpret_cast<char *>(&kn),  sizeof(kn));
                f.read(reinterpret_cast<char *>(&rn),  sizeof(rn));
                if (!f || kn > 128) return false;
                LayerBasis lb;
                lb.k_neut = kn;
                if (!read_f32_vec(lb.va_v,   D)) return false;
                if (!read_f32_vec(lb.va_a,   D)) return false;
                if (!read_f32_vec(lb.mean,   D)) return false;
                if (!read_f32_vec(lb.u_neut, static_cast<size_t>(kn) * D)) return false;
                lb.ready = true;
                if      (lid == 18) { b_l18 = std::move(lb); resid_norm_l18 = rn; }
                else if (lid == 21) { b_l21 = std::move(lb); resid_norm_l21 = rn; }
                else if (lid == 31) { b_l31 = std::move(lb); resid_norm_l31 = rn; }
            }
        }

        version          = hdr.version;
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
    static constexpr int N_GDN_Z     = 4096;
    static constexpr int N_QSA_H     = 16;
    static constexpr int TURB_WIN    = 12;
    static constexpr size_t RING_MAX = 128;

    server_telemetry_basis basis;
    bool                   env_always_enabled = false;
    std::atomic<int>       subscribers { 0 };
    std::atomic<uint64_t>  events_emitted { 0 };
    std::atomic<float>     last_entropy_bits { -1.0f };

    // Per-batch captured tap buffers (decode thread only)
    bool  capture_active  = false;
    bool  captured_any    = false;
    int   batch_size_hint = 1;

    struct TapSlice {
        bool hit      = false;
        int  ubatch_B = 0;
        int  start_b  = 0;
        int  cap_B    = 0;
    };

    struct HcMetrics {
        std::array<float, 4> norms = { 0.0f, 0.0f, 0.0f, 0.0f };
        float coherence = 0.0f;
    };

    TapSlice sl_l10, sl_l18, sl_l20, sl_l21, sl_l27, sl_l31, sl_l39;
    TapSlice sl_sw10, sl_sw13, sl_sw14, sl_sw15, sl_sw30, sl_sw32, sl_sw39;
    TapSlice sl_ml15, sl_mt15, sl_mw15;
    TapSlice sl_ml16, sl_mt16, sl_mw16;
    TapSlice sl_ml21, sl_mt21, sl_mw21;
    TapSlice sl_ml27, sl_mt27, sl_mw27;
    TapSlice sl_ml07, sl_mt07, sl_ml22, sl_mt22, sl_mt03, sl_mt12;
    TapSlice sl_beta28, sl_alpha14;
    TapSlice sl_alpha08, sl_alpha10, sl_alpha12, sl_alpha20, sl_alpha24;
    TapSlice sl_z16, sl_z20, sl_z21, sl_z36;
    TapSlice sl_qsa7, sl_qsa11, sl_qsa23;

    std::vector<uint8_t> scratch;
    std::vector<float>   h_l10;       // [MAX_CAP_B * N_EMBD]
    std::vector<float>   h_l18;       // [MAX_CAP_B * N_EMBD] (Sparse Value/Dopamine RPE + mid-VA)
    std::vector<float>   h_l20;       // [MAX_CAP_B * N_EMBD] (Deep Internal Inner-Thought)
    std::vector<float>   h_l21;       // [MAX_CAP_B * N_EMBD] (Mid-VA @ Ignition layer)
    std::vector<float>   h_l27;       // [MAX_CAP_B * N_EMBD] (Affective Hub)
    std::vector<float>   h_l31;       // [MAX_CAP_B * N_EMBD] (Mid-VA @ L31 post-hub sweep)
    std::vector<float>   h_l39;       // [MAX_CAP_B * N_EMBD] (Pre-Unembedding Surface)
    std::vector<HcMetrics> hc_l21;    // [MAX_CAP_B] (Global Workspace L21 Ignition)
    std::vector<HcMetrics> hc_l39;    // [MAX_CAP_B] (Global Workspace L39 QSA Sync)

    std::vector<float>   sw10_n277;   // [MAX_CAP_B] Silent Internal #1
    std::vector<float>   sw13_n321;   // [MAX_CAP_B] Homeostatic Dampener #1
    std::vector<float>   sw14_n403;   // [MAX_CAP_B]
    std::vector<float>   sw14_n490;   // [MAX_CAP_B]
    std::vector<float>   sw15_n071;   // [MAX_CAP_B] Homeostatic Dampener QSA
    std::vector<float>   sw30_n128;   // [MAX_CAP_B] Peak Arousal
    std::vector<float>   sw32_n423;   // [MAX_CAP_B] Late Homeostatic Dampener
    std::vector<float>   sw39_n189;   // [MAX_CAP_B] <think> vs SPOKEN Master Switch (d=+1.595)

    std::vector<float>   ml15, ml16, ml21, ml27; // [MAX_CAP_B * N_EXPERT]
    std::vector<int32_t> mt15, mt16, mt21, mt27; // [MAX_CAP_B * N_TOPK]
    std::vector<float>   mw15, mw16, mw21, mw27; // [MAX_CAP_B * N_TOPK]

    // Whole-Brain v4 Champions: #1 Triple-Locked V (L22_E155), #1 Triple-Locked A (L07_E152),
    // <think>/Spoken Exclusive Experts (L12_E076 / L03_E158), & Live GDN Mood Inertia tau_{1/2}
    std::vector<float>   v4_ml07_e152, v4_ml22_e155;
    std::vector<int>     v4_hit07_e152, v4_hit22_e155, v4_hit03_e158, v4_hit12_e076;
    std::vector<float>   v4_tau08_h30, v4_tau10_h13, v4_tau12_h16, v4_tau20_h30, v4_tau24_h19;

    std::vector<float>   beta28_h26;  // [MAX_CAP_B]
    std::vector<float>   alpha14_h09; // [MAX_CAP_B]

    // Stage 2 Multi-Token Champions: GDN z-gates & QSA attention head norms
    std::vector<float>   z16_2133, z20_3871, z21_1530, z21_1333, z36_2640;
    std::vector<float>   qsa07_h13, qsa11_h06, qsa23_h06;

    // Per-slot turbulence, RPE & <think> rolling history (decode thread only)
    struct SlotHistory {
        bool   has_prev      = false;
        float  prev_v        = 0.0f;
        float  prev_a        = 0.0f;
        float  prev_vel      = 0.0f;
        float  prev_accel    = 0.0f;
        bool   has_prev_rpe  = false;
        float  prev_rpe_val  = 0.0f;
        bool   in_think      = false;
        int    last_n_gen    = 0;
        int64_t t_gen_start_us = 0;
        int64_t t_prev_tok_us  = 0;
        double  ema_tok_per_s  = 0.0;
        std::deque<int64_t> tok_ts_us;
        std::deque<float> v_win;
        std::deque<float> a_win;
        std::deque<int>   e190_win;
    };
    std::unordered_map<int, SlotHistory> slot_hist;

    // Pub/Sub ring buffer (thread-safe across decode thread & HTTP SSE threads)
    struct Event {
        uint64_t    seq = 0;
        std::string kind; // "token", "steering", "relief"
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
        h_l18.assign(MAX_CAP_B * N_EMBD, 0.0f);
        h_l20.assign(MAX_CAP_B * N_EMBD, 0.0f);
        h_l21.assign(MAX_CAP_B * N_EMBD, 0.0f);
        h_l27.assign(MAX_CAP_B * N_EMBD, 0.0f);
        h_l31.assign(MAX_CAP_B * N_EMBD, 0.0f);
        h_l39.assign(MAX_CAP_B * N_EMBD, 0.0f);
        hc_l21.assign(MAX_CAP_B, HcMetrics{});
        hc_l39.assign(MAX_CAP_B, HcMetrics{});

        sw10_n277.assign(MAX_CAP_B, 0.0f);
        sw13_n321.assign(MAX_CAP_B, 0.0f);
        sw14_n403.assign(MAX_CAP_B, 0.0f);
        sw14_n490.assign(MAX_CAP_B, 0.0f);
        sw15_n071.assign(MAX_CAP_B, 0.0f);
        sw30_n128.assign(MAX_CAP_B, 0.0f);
        sw32_n423.assign(MAX_CAP_B, 0.0f);
        sw39_n189.assign(MAX_CAP_B, 0.0f);

        for (auto * v : { &ml15, &ml16, &ml21, &ml27 }) v->assign(MAX_CAP_B * N_EXPERT, 0.0f);
        for (auto * v : { &mt15, &mt16, &mt21, &mt27 }) v->assign(MAX_CAP_B * N_TOPK, -1);
        for (auto * v : { &mw15, &mw16, &mw21, &mw27 }) v->assign(MAX_CAP_B * N_TOPK, 0.0f);
        for (auto * v : { &v4_ml07_e152, &v4_ml22_e155, &v4_tau08_h30, &v4_tau10_h13, &v4_tau12_h16, &v4_tau20_h30, &v4_tau24_h19 }) {
            v->assign(MAX_CAP_B, 0.0f);
        }
        for (auto * v : { &v4_hit07_e152, &v4_hit22_e155, &v4_hit03_e158, &v4_hit12_e076 }) {
            v->assign(MAX_CAP_B, 0);
        }

        beta28_h26.assign(MAX_CAP_B, 0.0f);
        alpha14_h09.assign(MAX_CAP_B, 0.0f);
        for (auto * v : { &z16_2133, &z20_3871, &z21_1530, &z21_1333, &z36_2640, &qsa07_h13, &qsa11_h06, &qsa23_h06 }) {
            v->assign(MAX_CAP_B, 0.0f);
        }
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
        sl_l10 = sl_l18 = sl_l20 = sl_l21 = sl_l27 = sl_l31 = sl_l39 = {};
        sl_sw10 = sl_sw13 = sl_sw14 = sl_sw15 = sl_sw30 = sl_sw32 = sl_sw39 = {};
        sl_ml15 = sl_mt15 = sl_mw15 = {};
        sl_ml16 = sl_mt16 = sl_mw16 = {};
        sl_ml21 = sl_mt21 = sl_mw21 = {};
        sl_ml27 = sl_mt27 = sl_mw27 = {};
        sl_ml07 = sl_mt07 = sl_ml22 = sl_mt22 = sl_mt03 = sl_mt12 = {};
        sl_beta28 = sl_alpha14 = {};
        sl_alpha08 = sl_alpha10 = sl_alpha12 = sl_alpha20 = sl_alpha24 = {};
        sl_z16 = sl_z20 = sl_z21 = sl_z36 = {};
        sl_qsa7 = sl_qsa11 = sl_qsa23 = {};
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
            start_b = B - 1;
            cap_B   = 1;
        }
    }

    static HcMetrics compute_hc_metrics(const uint8_t * raw, const ggml_tensor * t, int b, size_t base_off) {
        HcMetrics m;
        double s_n2[4] = { 0.0, 0.0, 0.0, 0.0 };
        double dots[4][4] = {};
        std::array<float, N_EMBD> streams[4];
        for (int h = 0; h < N_HC; ++h) {
            const size_t row_off = static_cast<size_t>(b) * t->nb[2] + static_cast<size_t>(h) * t->nb[1] - base_off;
            double n2 = 0.0;
            for (int d = 0; d < N_EMBD; ++d) {
                const float v = read_f32(raw, t->type, row_off + static_cast<size_t>(d) * t->nb[0]);
                streams[h][d] = v;
                n2 += static_cast<double>(v) * static_cast<double>(v);
            }
            s_n2[h] = std::max(n2, 1e-18);
            m.norms[h] = safe_f(static_cast<float>(std::sqrt(n2)));
        }
        double coh_sum = 0.0;
        for (int a = 0; a < N_HC; ++a) {
            for (int c = a + 1; c < N_HC; ++c) {
                double dot = 0.0;
                for (int d = 0; d < N_EMBD; ++d) {
                    dot += static_cast<double>(streams[a][d]) * static_cast<double>(streams[c][d]);
                }
                dots[a][c] = dot / std::sqrt(s_n2[a] * s_n2[c]);
                coh_sum += dots[a][c];
            }
        }
        m.coherence = safe_f(static_cast<float>(coh_sum / 6.0));
        return m;
    }

    bool on_eval(struct ggml_tensor * t, bool ask) {
        if (!capture_active) return false;

        const char * name = t->name;
        if (!name || name[0] == '\0') return false;

        enum Kind {
            K_NONE = 0,
            K_L10, K_L18, K_L20, K_L21, K_L27, K_L31, K_L39,
            K_SW10, K_SW13, K_SW14, K_SW15, K_SW30, K_SW32, K_SW39,
            K_ML15, K_MT15, K_MW15,
            K_ML16, K_MT16, K_MW16,
            K_ML21, K_MT21, K_MW21,
            K_ML27, K_MT27, K_MW27,
            K_ML07, K_MT07, K_ML22, K_MT22, K_MT03, K_MT12,
            K_BETA28, K_ALPHA14,
            K_ALPHA08, K_ALPHA10, K_ALPHA12, K_ALPHA20, K_ALPHA24,
            K_Z16, K_Z20, K_Z21, K_Z36,
            K_QSA7, K_QSA11, K_QSA23,
        };
        Kind k = K_NONE;
        switch (name[0]) {
            case 'l':
                if      (std::strcmp(name, "l_last-10") == 0) k = K_L10;
                else if (std::strcmp(name, "l_last-18") == 0) k = K_L18;
                else if (std::strcmp(name, "l_last-20") == 0) k = K_L20;
                else if (std::strcmp(name, "l_last-21") == 0) k = K_L21;
                else if (std::strcmp(name, "l_last-27") == 0) k = K_L27;
                else if (std::strcmp(name, "l_last-31") == 0) k = K_L31;
                else if (std::strcmp(name, "l_last-39") == 0) k = K_L39;
                break;
            case 'f':
                if      (std::strcmp(name, "ffn_swiglu-10") == 0)           k = K_SW10;
                else if (std::strcmp(name, "ffn_swiglu-13") == 0)           k = K_SW13;
                else if (std::strcmp(name, "ffn_swiglu-14") == 0)           k = K_SW14;
                else if (std::strcmp(name, "ffn_swiglu-15") == 0)           k = K_SW15;
                else if (std::strcmp(name, "ffn_swiglu-30") == 0)           k = K_SW30;
                else if (std::strcmp(name, "ffn_swiglu-32") == 0)           k = K_SW32;
                else if (std::strcmp(name, "ffn_swiglu-39") == 0)           k = K_SW39;
                else if (std::strcmp(name, "ffn_moe_logits-7") == 0)        k = K_ML07;
                else if (std::strcmp(name, "ffn_moe_topk-7") == 0)          k = K_MT07;
                else if (std::strcmp(name, "ffn_moe_topk-3") == 0)          k = K_MT03;
                else if (std::strcmp(name, "ffn_moe_topk-12") == 0)         k = K_MT12;
                else if (std::strcmp(name, "ffn_moe_logits-22") == 0)       k = K_ML22;
                else if (std::strcmp(name, "ffn_moe_topk-22") == 0)         k = K_MT22;
                else if (std::strcmp(name, "ffn_moe_logits-15") == 0)       k = K_ML15;
                else if (std::strcmp(name, "ffn_moe_topk-15") == 0)         k = K_MT15;
                else if (std::strcmp(name, "ffn_moe_weights_norm-15") == 0) k = K_MW15;
                else if (std::strcmp(name, "ffn_moe_logits-16") == 0)       k = K_ML16;
                else if (std::strcmp(name, "ffn_moe_topk-16") == 0)         k = K_MT16;
                else if (std::strcmp(name, "ffn_moe_weights_norm-16") == 0) k = K_MW16;
                else if (std::strcmp(name, "ffn_moe_logits-21") == 0)       k = K_ML21;
                else if (std::strcmp(name, "ffn_moe_topk-21") == 0)         k = K_MT21;
                else if (std::strcmp(name, "ffn_moe_weights_norm-21") == 0) k = K_MW21;
                else if (std::strcmp(name, "ffn_moe_logits-27") == 0)       k = K_ML27;
                else if (std::strcmp(name, "ffn_moe_topk-27") == 0)         k = K_MT27;
                else if (std::strcmp(name, "ffn_moe_weights_norm-27") == 0) k = K_MW27;
                break;
            case 'b':
                if (std::strcmp(name, "beta_sigmoid-28") == 0) k = K_BETA28;
                break;
            case 'a':
                if      (std::strcmp(name, "a_softplus-14") == 0)  k = K_ALPHA14;
                else if (std::strcmp(name, "a_softplus-8") == 0)   k = K_ALPHA08;
                else if (std::strcmp(name, "a_softplus-10") == 0)  k = K_ALPHA10;
                else if (std::strcmp(name, "a_softplus-12") == 0)  k = K_ALPHA12;
                else if (std::strcmp(name, "a_softplus-20") == 0)  k = K_ALPHA20;
                else if (std::strcmp(name, "a_softplus-24") == 0)  k = K_ALPHA24;
                else if (std::strcmp(name, "attn_gated-7") == 0)   k = K_QSA7;
                else if (std::strcmp(name, "attn_gated-11") == 0)  k = K_QSA11;
                else if (std::strcmp(name, "attn_gated-23") == 0)  k = K_QSA23;
                break;
            case 'z':
                if      (std::strcmp(name, "z-16") == 0) k = K_Z16;
                else if (std::strcmp(name, "z-20") == 0) k = K_Z20;
                else if (std::strcmp(name, "z-21") == 0) k = K_Z21;
                else if (std::strcmp(name, "z-36") == 0) k = K_Z36;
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
            case K_L18:
            case K_L20:
            case K_L21:
            case K_L27:
            case K_L31:
            case K_L39: {
                if (t->ne[0] != N_EMBD) break;
                const bool is_hc = (t->ne[1] == N_HC && t->ne[2] >= 1);
                const int B = is_hc ? static_cast<int>(t->ne[2]) : static_cast<int>(t->ne[1]);
                if (B <= 0) break;
                int sb = 0, cb = 0;
                compute_cap_window(B, sb, cb);
                const size_t stride_b = is_hc ? t->nb[2] : t->nb[1];
                const uint8_t * raw = fetch_slice(t, static_cast<size_t>(sb) * stride_b, static_cast<size_t>(B) * stride_b, base_off);
                if (!raw) break;

                // Global Workspace 4-stream HC metrics at L21 & L39
                if (is_hc && (k == K_L21 || k == K_L39)) {
                    auto & dst_hc = (k == K_L21) ? hc_l21 : hc_l39;
                    for (int bi = 0; bi < cb; ++bi) {
                        dst_hc[bi] = compute_hc_metrics(raw, t, sb + bi, base_off);
                    }
                }

                std::vector<float> * dst_vec = nullptr;
                TapSlice * sl = nullptr;
                if      (k == K_L10) { dst_vec = &h_l10; sl = &sl_l10; }
                else if (k == K_L18) { dst_vec = &h_l18; sl = &sl_l18; }
                else if (k == K_L20) { dst_vec = &h_l20; sl = &sl_l20; }
                else if (k == K_L21) { dst_vec = &h_l21; sl = &sl_l21; }
                else if (k == K_L27) { dst_vec = &h_l27; sl = &sl_l27; }
                else if (k == K_L31) { dst_vec = &h_l31; sl = &sl_l31; }
                else if (k == K_L39) { dst_vec = &h_l39; sl = &sl_l39; }
                if (!dst_vec || !sl) break;

                for (int bi = 0; bi < cb; ++bi) {
                    const int b = sb + bi;
                    float * dst = dst_vec->data() + static_cast<size_t>(bi) * N_EMBD;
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
                *sl = { true, B, sb, cb };
                break;
            }
            case K_SW10:
            case K_SW13:
            case K_SW14:
            case K_SW15:
            case K_SW30:
            case K_SW32: {
                if (t->ne[0] != N_SHEXP || t->ne[2] != 1 || t->ne[1] <= 0) break;
                const int B = static_cast<int>(t->ne[1]);
                int sb = 0, cb = 0;
                compute_cap_window(B, sb, cb);
                const uint8_t * raw = fetch_slice(t, static_cast<size_t>(sb) * t->nb[1], static_cast<size_t>(B) * t->nb[1], base_off);
                if (!raw) break;
                for (int bi = 0; bi < cb; ++bi) {
                    const size_t row_off = static_cast<size_t>(sb + bi) * t->nb[1] - base_off;
                    if (k == K_SW10) {
                        sw10_n277[bi] = read_f32(raw, t->type, row_off + 277u * t->nb[0]);
                    } else if (k == K_SW13) {
                        sw13_n321[bi] = read_f32(raw, t->type, row_off + 321u * t->nb[0]);
                    } else if (k == K_SW14) {
                        sw14_n403[bi] = read_f32(raw, t->type, row_off + 403u * t->nb[0]);
                        sw14_n490[bi] = read_f32(raw, t->type, row_off + 490u * t->nb[0]);
                    } else if (k == K_SW15) {
                        sw15_n071[bi] = read_f32(raw, t->type, row_off + 71u * t->nb[0]);
                    } else if (k == K_SW30) {
                        sw30_n128[bi] = read_f32(raw, t->type, row_off + 128u * t->nb[0]);
                    } else if (k == K_SW32) {
                        sw32_n423[bi] = read_f32(raw, t->type, row_off + 423u * t->nb[0]);
                    } else {
                        sw39_n189[bi] = read_f32(raw, t->type, row_off + 189u * t->nb[0]);
                    }
                }
                if      (k == K_SW10) sl_sw10 = { true, B, sb, cb };
                else if (k == K_SW13) sl_sw13 = { true, B, sb, cb };
                else if (k == K_SW14) sl_sw14 = { true, B, sb, cb };
                else if (k == K_SW15) sl_sw15 = { true, B, sb, cb };
                else if (k == K_SW30) sl_sw30 = { true, B, sb, cb };
                else if (k == K_SW32) sl_sw32 = { true, B, sb, cb };
                else                  sl_sw39 = { true, B, sb, cb };
                break;
            }
            case K_SW39: {
                if (t->ne[0] != N_SHEXP || t->ne[2] != 1 || t->ne[1] <= 0) break;
                const int B = static_cast<int>(t->ne[1]);
                int sb = 0, cb = 0;
                compute_cap_window(B, sb, cb);
                const uint8_t * raw = fetch_slice(t, static_cast<size_t>(sb) * t->nb[1], static_cast<size_t>(B) * t->nb[1], base_off);
                if (!raw) break;
                for (int bi = 0; bi < cb; ++bi) {
                    const size_t row_off = static_cast<size_t>(sb + bi) * t->nb[1] - base_off;
                    sw39_n189[bi] = read_f32(raw, t->type, row_off + 189u * t->nb[0]);
                }
                sl_sw39 = { true, B, sb, cb };
                break;
            }
            case K_ML07:
            case K_ML22: {
                if (t->ne[0] != N_EXPERT || t->ne[1] <= 0) break;
                const int B = static_cast<int>(t->ne[1]);
                int sb = 0, cb = 0;
                compute_cap_window(B, sb, cb);
                const uint8_t * raw = fetch_slice(t, static_cast<size_t>(sb) * t->nb[1], static_cast<size_t>(B) * t->nb[1], base_off);
                if (!raw) break;
                const uint32_t eid = (k == K_ML07) ? 152u : 155u;
                auto & dst = (k == K_ML07) ? v4_ml07_e152 : v4_ml22_e155;
                for (int bi = 0; bi < cb; ++bi) {
                    const size_t row_off = static_cast<size_t>(sb + bi) * t->nb[1] - base_off;
                    dst[bi] = read_f32(raw, t->type, row_off + eid * t->nb[0]);
                }
                if (k == K_ML07) sl_ml07 = { true, B, sb, cb }; else sl_ml22 = { true, B, sb, cb };
                break;
            }
            case K_MT03:
            case K_MT07:
            case K_MT12:
            case K_MT22: {
                if (t->ne[0] != N_TOPK || t->ne[1] <= 0 || t->type != GGML_TYPE_I32) break;
                const int B = static_cast<int>(t->ne[1]);
                int sb = 0, cb = 0;
                compute_cap_window(B, sb, cb);
                const uint8_t * raw = fetch_slice(t, static_cast<size_t>(sb) * t->nb[1], static_cast<size_t>(B) * t->nb[1], base_off);
                if (!raw) break;
                const int32_t target_e = (k == K_MT03) ? 158 : (k == K_MT07) ? 152 : (k == K_MT12) ? 76 : 155;
                auto & dst = (k == K_MT03) ? v4_hit03_e158 : (k == K_MT07) ? v4_hit07_e152 : (k == K_MT12) ? v4_hit12_e076 : v4_hit22_e155;
                for (int bi = 0; bi < cb; ++bi) {
                    const size_t row_off = static_cast<size_t>(sb + bi) * t->nb[1] - base_off;
                    int hit = 0;
                    for (int i = 0; i < N_TOPK; ++i) {
                        if (*reinterpret_cast<const int32_t *>(raw + row_off + static_cast<size_t>(i) * t->nb[0]) == target_e) {
                            hit = 1; break;
                        }
                    }
                    dst[bi] = hit;
                }
                if      (k == K_MT03) sl_mt03 = { true, B, sb, cb };
                else if (k == K_MT07) sl_mt07 = { true, B, sb, cb };
                else if (k == K_MT12) sl_mt12 = { true, B, sb, cb };
                else                  sl_mt22 = { true, B, sb, cb };
                break;
            }
            case K_ML15:
            case K_ML16:
            case K_ML21:
            case K_ML27: {
                if (t->ne[0] != N_EXPERT || t->ne[1] <= 0) break;
                const int B = static_cast<int>(t->ne[1]);
                int sb = 0, cb = 0;
                compute_cap_window(B, sb, cb);
                const uint8_t * raw = fetch_slice(t, static_cast<size_t>(sb) * t->nb[1], static_cast<size_t>(B) * t->nb[1], base_off);
                if (!raw) break;
                auto & dst_vec = (k == K_ML15) ? ml15 : (k == K_ML16) ? ml16 : (k == K_ML21) ? ml21 : ml27;
                auto & sl      = (k == K_ML15) ? sl_ml15 : (k == K_ML16) ? sl_ml16 : (k == K_ML21) ? sl_ml21 : sl_ml27;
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
            case K_MT15:
            case K_MT16:
            case K_MT21:
            case K_MT27: {
                if (t->ne[0] != N_TOPK || t->ne[1] <= 0 || t->type != GGML_TYPE_I32) break;
                const int B = static_cast<int>(t->ne[1]);
                int sb = 0, cb = 0;
                compute_cap_window(B, sb, cb);
                const uint8_t * raw = fetch_slice(t, static_cast<size_t>(sb) * t->nb[1], static_cast<size_t>(B) * t->nb[1], base_off);
                if (!raw) break;
                auto & dst_vec = (k == K_MT15) ? mt15 : (k == K_MT16) ? mt16 : (k == K_MT21) ? mt21 : mt27;
                auto & sl      = (k == K_MT15) ? sl_mt15 : (k == K_MT16) ? sl_mt16 : (k == K_MT21) ? sl_mt21 : sl_mt27;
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
            case K_MW15:
            case K_MW16:
            case K_MW21:
            case K_MW27: {
                int B = 0;
                size_t stride_b = 0, stride_k = 0;
                if (t->ne[0] == N_TOPK && t->ne[1] > 0) {
                    B = static_cast<int>(t->ne[1]); stride_b = t->nb[1]; stride_k = t->nb[0];
                } else if (t->ne[0] == 1 && t->ne[1] == N_TOPK && t->ne[2] > 0) {
                    B = static_cast<int>(t->ne[2]); stride_b = t->nb[2]; stride_k = t->nb[1];
                } else {
                    break;
                }
                int sb = 0, cb = 0;
                compute_cap_window(B, sb, cb);
                const uint8_t * raw = fetch_slice(t, static_cast<size_t>(sb) * stride_b, static_cast<size_t>(B) * stride_b, base_off);
                if (!raw) break;
                auto & dst_vec = (k == K_MW15) ? mw15 : (k == K_MW16) ? mw16 : (k == K_MW21) ? mw21 : mw27;
                auto & sl      = (k == K_MW15) ? sl_mw15 : (k == K_MW16) ? sl_mw16 : (k == K_MW21) ? sl_mw21 : sl_mw27;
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
            case K_ALPHA14:
            case K_ALPHA08:
            case K_ALPHA10:
            case K_ALPHA12:
            case K_ALPHA20:
            case K_ALPHA24: {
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
                if (k == K_BETA28 || k == K_ALPHA14) {
                    const uint32_t head_idx = (k == K_BETA28) ? 26u : 9u;
                    auto & dst_vec = (k == K_BETA28) ? beta28_h26 : alpha14_h09;
                    auto & sl      = (k == K_BETA28) ? sl_beta28 : sl_alpha14;
                    for (int bi = 0; bi < cb; ++bi) {
                        const size_t row_off = static_cast<size_t>(sb + bi) * stride_b - base_off;
                        dst_vec[bi] = read_f32(raw, t->type, row_off + head_idx * stride_h);
                    }
                    sl = { true, B, sb, cb };
                } else {
                    // Exact GDN Mood Inertia Half-Life: tau_{1/2} = -ln(2) / (ssm_a * a_softplus)
                    const uint32_t head_idx =
                        (k == K_ALPHA08) ? 30u : (k == K_ALPHA10) ? 13u :
                        (k == K_ALPHA12) ? 16u : (k == K_ALPHA20) ? 30u : 19u;
                    const float ssm_a =
                        (k == K_ALPHA08) ? -1.37487030f : (k == K_ALPHA10) ? -0.86373925f :
                        (k == K_ALPHA12) ? -3.71545076f : (k == K_ALPHA20) ? -11.44439411f : -0.24891968f;
                    auto & dst_vec =
                        (k == K_ALPHA08) ? v4_tau08_h30 : (k == K_ALPHA10) ? v4_tau10_h13 :
                        (k == K_ALPHA12) ? v4_tau12_h16 : (k == K_ALPHA20) ? v4_tau20_h30 : v4_tau24_h19;
                    auto & sl =
                        (k == K_ALPHA08) ? sl_alpha08 : (k == K_ALPHA10) ? sl_alpha10 :
                        (k == K_ALPHA12) ? sl_alpha12 : (k == K_ALPHA20) ? sl_alpha20 : sl_alpha24;
                    for (int bi = 0; bi < cb; ++bi) {
                        const size_t row_off = static_cast<size_t>(sb + bi) * stride_b - base_off;
                        const float a_sp = read_f32(raw, t->type, row_off + head_idx * stride_h);
                        const float gate = std::min(ssm_a * a_sp, -1e-6f);
                        dst_vec[bi] = std::min(100000.0f, -0.69314718f / gate);
                    }
                    sl = { true, B, sb, cb };
                }
                break;
            }
            case K_Z16:
            case K_Z20:
            case K_Z21:
            case K_Z36: {
                // GDN z-gate [4096, B]
                if (t->ne[0] != N_GDN_Z || t->ne[1] <= 0) break;
                const int B = static_cast<int>(t->ne[1]);
                int sb = 0, cb = 0;
                compute_cap_window(B, sb, cb);
                const uint8_t * raw = fetch_slice(t, static_cast<size_t>(sb) * t->nb[1], static_cast<size_t>(B) * t->nb[1], base_off);
                if (!raw) break;
                for (int bi = 0; bi < cb; ++bi) {
                    const size_t row_off = static_cast<size_t>(sb + bi) * t->nb[1] - base_off;
                    if (k == K_Z16) {
                        z16_2133[bi] = read_f32(raw, t->type, row_off + 2133u * t->nb[0]);
                    } else if (k == K_Z20) {
                        z20_3871[bi] = read_f32(raw, t->type, row_off + 3871u * t->nb[0]);
                    } else if (k == K_Z21) {
                        z21_1530[bi] = read_f32(raw, t->type, row_off + 1530u * t->nb[0]);
                        z21_1333[bi] = read_f32(raw, t->type, row_off + 1333u * t->nb[0]);
                    } else {
                        z36_2640[bi] = read_f32(raw, t->type, row_off + 2640u * t->nb[0]);
                    }
                }
                if      (k == K_Z16) sl_z16 = { true, B, sb, cb };
                else if (k == K_Z20) sl_z20 = { true, B, sb, cb };
                else if (k == K_Z21) sl_z21 = { true, B, sb, cb };
                else                 sl_z36 = { true, B, sb, cb };
                break;
            }
            case K_QSA7:
            case K_QSA11:
            case K_QSA23: {
                // QSA attn_gated [n_head * d_head, B] -> per-head L2 norm
                if (t->ne[0] < N_QSA_H || (t->ne[0] % N_QSA_H) != 0 || t->ne[1] <= 0) break;
                const int d_head = static_cast<int>(t->ne[0] / N_QSA_H);
                const int B = static_cast<int>(t->ne[1]);
                int sb = 0, cb = 0;
                compute_cap_window(B, sb, cb);
                const uint8_t * raw = fetch_slice(t, static_cast<size_t>(sb) * t->nb[1], static_cast<size_t>(B) * t->nb[1], base_off);
                if (!raw) break;
                const int head_id = (k == K_QSA7) ? 13 : 6;
                auto & dst_vec = (k == K_QSA7) ? qsa07_h13 : (k == K_QSA11) ? qsa11_h06 : qsa23_h06;
                auto & sl      = (k == K_QSA7) ? sl_qsa7   : (k == K_QSA11) ? sl_qsa11  : sl_qsa23;
                for (int bi = 0; bi < cb; ++bi) {
                    const size_t row_off = static_cast<size_t>(sb + bi) * t->nb[1] - base_off;
                    double n2 = 0.0;
                    const size_t h_base = static_cast<size_t>(head_id * d_head);
                    for (int d = 0; d < d_head; ++d) {
                        const float v = read_f32(raw, t->type, row_off + (h_base + static_cast<size_t>(d)) * t->nb[0]);
                        n2 += static_cast<double>(v) * static_cast<double>(v);
                    }
                    dst_vec[bi] = safe_f(static_cast<float>(std::sqrt(n2)));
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

    LayerProj project_layer_basis(const float * h, const server_telemetry_basis::LayerBasis & lb, size_t k_top_req = 5) const {
        LayerProj out;
        if (!basis.loaded || !lb.ready || !h) return out;
        const size_t D = basis.n_embd;
        const size_t E = basis.n_emotions;

        double rn2 = 0.0;
        for (size_t i = 0; i < D; ++i) rn2 += static_cast<double>(h[i]) * static_cast<double>(h[i]);
        out.resid_norm = static_cast<float>(std::sqrt(rn2));

        std::vector<float> x(D);
        for (size_t i = 0; i < D; ++i) x[i] = h[i] - lb.mean[i];

        // §1.1 Neutral-PCA denoising: x <- x - U_neut^T (U_neut x)
        for (uint32_t k = 0; k < lb.k_neut; ++k) {
            const float * uk = lb.u_neut.data() + static_cast<size_t>(k) * D;
            const float c = dot_f32(x.data(), uk, D);
            for (size_t i = 0; i < D; ++i) x[i] -= c * uk[i];
        }

        double xn2 = 0.0;
        for (size_t i = 0; i < D; ++i) xn2 += static_cast<double>(x[i]) * static_cast<double>(x[i]);
        const float inv_n = 1.0f / static_cast<float>(std::max(std::sqrt(xn2), 1e-8));
        for (size_t i = 0; i < D; ++i) x[i] *= inv_n;

        out.v = safe_f(dot_f32(x.data(), lb.va_v.data(), D));
        out.a = safe_f(dot_f32(x.data(), lb.va_a.data(), D));

        std::vector<std::pair<float, uint32_t>> scores(E);
        for (uint32_t e = 0; e < E; ++e) {
            scores[e] = { dot_f32(x.data(), lb.l179_dirs.data() + static_cast<size_t>(e) * D, D), e };
        }
        const size_t k_top = std::min<size_t>(k_top_req, E);
        std::partial_sort(scores.begin(), scores.begin() + k_top, scores.end(),
            [](const auto & a, const auto & b) { return a.first > b.first; });
        out.top5.reserve(k_top);
        for (size_t i = 0; i < k_top; ++i) {
            out.top5.emplace_back(basis.emotion_names[scores[i].second], safe_f(scores[i].first));
        }
        return out;
    }

    // Lightweight VA-only projection (skips 179-emotion scoring; ~0.004 ms/tok)
    LayerProj project_va_only(const float * h, const server_telemetry_basis::LayerBasis & lb) const {
        LayerProj out;
        if (!basis.loaded || !lb.ready || !h) return out;
        const size_t D = basis.n_embd;

        double rn2 = 0.0;
        for (size_t i = 0; i < D; ++i) rn2 += static_cast<double>(h[i]) * static_cast<double>(h[i]);
        out.resid_norm = static_cast<float>(std::sqrt(rn2));

        std::vector<float> x(D);
        for (size_t i = 0; i < D; ++i) x[i] = h[i] - lb.mean[i];

        for (uint32_t k = 0; k < lb.k_neut; ++k) {
            const float * uk = lb.u_neut.data() + static_cast<size_t>(k) * D;
            const float c = dot_f32(x.data(), uk, D);
            for (size_t i = 0; i < D; ++i) x[i] -= c * uk[i];
        }

        double xn2 = 0.0;
        for (size_t i = 0; i < D; ++i) xn2 += static_cast<double>(x[i]) * static_cast<double>(x[i]);
        const float inv_n = 1.0f / static_cast<float>(std::max(std::sqrt(xn2), 1e-8));
        for (size_t i = 0; i < D; ++i) x[i] *= inv_n;

        out.v = safe_f(dot_f32(x.data(), lb.va_v.data(), D));
        out.a = safe_f(dot_f32(x.data(), lb.va_a.data(), D));
        return out;
    }

    float eval_sparse_rpe(const float * h_l18_ptr) const {
        if (!basis.loaded || !basis.rpe_loaded || !h_l18_ptr) return 0.0f;
        double acc = 0.0;
        const size_t n = basis.rpe_indices.size();
        for (size_t i = 0; i < n; ++i) {
            const uint32_t dim = basis.rpe_indices[i];
            if (dim < basis.n_embd) {
                const double z = (static_cast<double>(h_l18_ptr[dim]) - static_cast<double>(basis.rpe_mu[i]))
                                 / static_cast<double>(basis.rpe_sd[i]);
                acc += z * static_cast<double>(basis.rpe_weights[i]);
            }
        }
        return safe_f(static_cast<float>(acc));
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

    static tel_json to_tel_json(const tel_json & j) {
        return j;
    }

    template <typename J, typename = std::enable_if_t<!std::is_same_v<std::decay_t<J>, tel_json>>>
    static tel_json to_tel_json(const J & j) {
        try {
            return tel_json::parse(j.dump());
        } catch (...) {
            return tel_json::object();
        }
    }

    template <typename J>
    void publish_steering(const J & steering_json) {
        publish_event("steering", to_tel_json(steering_json), false);
    }

    template <typename J>
    void publish_relief(const J & relief_json) {
        publish_event("relief", to_tel_json(relief_json), false);
    }

    template <typename J>
    void emit_token(
            llama_context * ctx,
            const llama_vocab * vocab,
            int slot_id,
            int n_gen,
            llama_token tok_id,
            const std::string & tok_text,
            int tok_idx,
            double tok_per_s,
            const J & steering_compact_any,
            const char * phase = nullptr) {
        emit_token_impl(ctx, vocab, slot_id, n_gen, tok_id, tok_text, tok_idx, tok_per_s, to_tel_json(steering_compact_any), phase);
    }

    void emit_token_impl(
            llama_context * ctx,
            const llama_vocab * vocab,
            int slot_id,
            int n_gen,
            llama_token tok_id,
            const std::string & tok_text,
            int tok_idx,
            double tok_per_s,
            const tel_json & steering_compact,
            const char * phase_in = nullptr) {
        if (!captured_any && !should_tap()) return;
        const bool is_prefill_last = (n_gen == 0) || (phase_in && std::strcmp(phase_in, "prefill_last") == 0);
        const char * phase_str = (phase_in && phase_in[0] != '\0') ? phase_in : (is_prefill_last ? "prefill_last" : "decode");

        // 1. Exact next-token Shannon entropy (bits) + sampled token logprob (fast cutoff dx > -22 -> 50x faster!)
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
            const float cutoff = max_l - 22.0f;
            for (int i = 0; i < n_vocab; ++i) {
                if (logits[i] > cutoff) {
                    const double dx = static_cast<double>(logits[i] - max_l);
                    const double w  = std::exp(dx);
                    sum_exp    += w;
                    sum_dx_exp += dx * w;
                }
            }
            const double log_z = std::log(std::max(sum_exp, 1e-30));
            const double h_nats = std::max(0.0, log_z - (sum_dx_exp / std::max(sum_exp, 1e-30)));
            entropy_bits = static_cast<float>(h_nats / 0.6931471805599453);
            last_entropy_bits.store(entropy_bits, std::memory_order_relaxed);
            if (!is_prefill_last && tok_id >= 0 && tok_id < n_vocab) {
                const double lp = static_cast<double>(logits[tok_id] - max_l) - log_z;
                tok_logprob = static_cast<float>(lp);
                tok_prob    = static_cast<float>(std::exp(lp));
            }
        }

        // 2. Project L10, L18, L20, L21, L27, L31, L39 (L18/L21/L31 use native QW4T v3 basis if loaded, else nearest v2 basis)
        const int bi_l10 = resolve_bi(sl_l10, tok_idx);
        const int bi_l18 = resolve_bi(sl_l18, tok_idx);
        const int bi_l20 = resolve_bi(sl_l20, tok_idx);
        const int bi_l21 = resolve_bi(sl_l21, tok_idx);
        const int bi_l27 = resolve_bi(sl_l27, tok_idx);
        const int bi_l31 = resolve_bi(sl_l31, tok_idx);
        const int bi_l39 = resolve_bi(sl_l39, tok_idx);

        const auto & lb18 = basis.b_l18.ready ? basis.b_l18 : basis.b_l20;
        const auto & lb21 = basis.b_l21.ready ? basis.b_l21 : basis.b_l20;
        const auto & lb31 = basis.b_l31.ready ? basis.b_l31 : basis.b_l27;

        const LayerProj p10 = (bi_l10 >= 0) ? project_layer_basis(h_l10.data() + static_cast<size_t>(bi_l10) * N_EMBD, basis.b_l10, 5) : LayerProj{};
        const LayerProj p18 = (bi_l18 >= 0) ? project_va_only    (h_l18.data() + static_cast<size_t>(bi_l18) * N_EMBD, lb18)           : LayerProj{};
        const LayerProj p20 = (bi_l20 >= 0) ? project_layer_basis(h_l20.data() + static_cast<size_t>(bi_l20) * N_EMBD, basis.b_l20, 3) : LayerProj{};
        const LayerProj p21 = (bi_l21 >= 0) ? project_va_only    (h_l21.data() + static_cast<size_t>(bi_l21) * N_EMBD, lb21)           : LayerProj{};
        const LayerProj p27 = (bi_l27 >= 0) ? project_layer_basis(h_l27.data() + static_cast<size_t>(bi_l27) * N_EMBD, basis.b_l27, 5) : LayerProj{};
        const LayerProj p31 = (bi_l31 >= 0) ? project_va_only    (h_l31.data() + static_cast<size_t>(bi_l31) * N_EMBD, lb31)           : LayerProj{};
        const LayerProj p39 = (bi_l39 >= 0) ? project_layer_basis(h_l39.data() + static_cast<size_t>(bi_l39) * N_EMBD, basis.b_l39, 3) : LayerProj{};

        // 3. Global Workspace 4-stream HC C0..C3 metrics at L21 & L39
        const HcMetrics w21 = (bi_l21 >= 0) ? hc_l21[bi_l21] : HcMetrics{};
        const HcMetrics w39 = (bi_l39 >= 0) ? hc_l39[bi_l39] : HcMetrics{};
        const float l21_ignition = safe_f(w21.coherence / 0.232f);
        const float sum39 = w39.norms[0] + w39.norms[1] + w39.norms[2] + w39.norms[3];
        const float c1_share_l39 = (sum39 > 1e-6f) ? safe_f(w39.norms[1] / sum39) : 0.25f;

        // 4. Sparse Dopamine / Value RPE at L18 (29 sparse coords)
        const float rpe_value = (bi_l18 >= 0) ? eval_sparse_rpe(h_l18.data() + static_cast<size_t>(bi_l18) * N_EMBD) : 0.0f;

        // 5. All 15 Verified Champions (MoE routers, shared SwiGLU, dampeners, silent internal, GDN gates)
        const ExpertInfo e190 = eval_expert(190,  0, sl_ml21, ml21, sl_mt21, mt21, sl_mw21, mw21, tok_idx);
        const ExpertInfo e069 = eval_expert( 69,  1, sl_ml16, ml16, sl_mt16, mt16, sl_mw16, mw16, tok_idx);
        const ExpertInfo e041 = eval_expert( 41,  2, sl_ml21, ml21, sl_mt21, mt21, sl_mw21, mw21, tok_idx);
        const ExpertInfo e048 = eval_expert( 48,  9, sl_ml27, ml27, sl_mt27, mt27, sl_mw27, mw27, tok_idx);
        const ExpertInfo e101 = eval_expert(101, 10, sl_ml27, ml27, sl_mt27, mt27, sl_mw27, mw27, tok_idx);
        const ExpertInfo e212 = eval_expert(212, 11, sl_ml15, ml15, sl_mt15, mt15, sl_mw15, mw15, tok_idx);

        const int bi_sw10 = resolve_bi(sl_sw10, tok_idx);
        const int bi_sw13 = resolve_bi(sl_sw13, tok_idx);
        const int bi_sw14 = resolve_bi(sl_sw14, tok_idx);
        const int bi_sw15 = resolve_bi(sl_sw15, tok_idx);
        const int bi_sw30 = resolve_bi(sl_sw30, tok_idx);
        const int bi_sw32 = resolve_bi(sl_sw32, tok_idx);
        const int bi_b28  = resolve_bi(sl_beta28, tok_idx);
        const int bi_a14  = resolve_bi(sl_alpha14, tok_idx);

        const float n403_v = (bi_sw14 >= 0) ? safe_f(sw14_n403[bi_sw14]) : 0.0f;
        const float n490_v = (bi_sw14 >= 0) ? safe_f(sw14_n490[bi_sw14]) : 0.0f;
        const float n071_v = (bi_sw15 >= 0) ? safe_f(sw15_n071[bi_sw15]) : 0.0f;
        const float n128_v = (bi_sw30 >= 0) ? safe_f(sw30_n128[bi_sw30]) : 0.0f;
        const float h26_v  = (bi_b28  >= 0) ? safe_f(beta28_h26[bi_b28]) : 0.0f;
        const float h09_v  = (bi_a14  >= 0) ? safe_f(alpha14_h09[bi_a14]) : 0.0f;
        const float n321_v = (bi_sw13 >= 0) ? safe_f(sw13_n321[bi_sw13]) : 0.0f;
        const float n423_v = (bi_sw32 >= 0) ? safe_f(sw32_n423[bi_sw32]) : 0.0f;
        const float n277_v = (bi_sw10 >= 0) ? safe_f(sw10_n277[bi_sw10]) : 0.0f;

        const int bi_z16   = resolve_bi(sl_z16, tok_idx);
        const int bi_z20   = resolve_bi(sl_z20, tok_idx);
        const int bi_z21   = resolve_bi(sl_z21, tok_idx);
        const int bi_z36   = resolve_bi(sl_z36, tok_idx);
        const int bi_qsa7  = resolve_bi(sl_qsa7, tok_idx);
        const int bi_qsa11 = resolve_bi(sl_qsa11, tok_idx);
        const int bi_qsa23 = resolve_bi(sl_qsa23, tok_idx);

        const float s2_z16_2133 = (bi_z16   >= 0) ? safe_f(z16_2133[bi_z16])   : 0.0f;
        const float s2_z20_3871 = (bi_z20   >= 0) ? safe_f(z20_3871[bi_z20])   : 0.0f;
        const float s2_z21_1530 = (bi_z21   >= 0) ? safe_f(z21_1530[bi_z21])   : 0.0f;
        const float s2_z21_1333 = (bi_z21   >= 0) ? safe_f(z21_1333[bi_z21])   : 0.0f;
        const float s2_z36_2640 = (bi_z36   >= 0) ? safe_f(z36_2640[bi_z36])   : 0.0f;
        const float s2_q07_h13  = (bi_qsa7  >= 0) ? safe_f(qsa07_h13[bi_qsa7]) : 0.0f;
        const float s2_q11_h06  = (bi_qsa11 >= 0) ? safe_f(qsa11_h06[bi_qsa11]) : 0.0f;
        const float s2_q23_h06  = (bi_qsa23 >= 0) ? safe_f(qsa23_h06[bi_qsa23]) : 0.0f;

        auto z_of = [&](float val, int cidx) -> float {
            return safe_f((val - basis.champ_mean[cidx]) / basis.champ_std[cidx]);
        };

        // 6. Turbulence, Dopamine RPE delta & <think> state tracking
        const int64_t now_us = std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count();
        auto & hist = slot_hist[slot_id];

        float rpe_delta      = 0.0f;
        float vel_va         = 0.0f;
        float accel_va       = 0.0f;
        float jerk_va        = 0.0f;
        float rolling_var_va = 0.0f;
        float e190_flip_rate = 0.0f;
        bool  in_think_now   = false;

        if (is_prefill_last) {
            // Pure single-forward-pass prefill readout (n_gen == 0): reset turn history without polluting decode windows
            hist = SlotHistory{};
            tok_per_s = 0.0;
        } else {
            if (n_gen <= 1 || n_gen < hist.last_n_gen) {
                hist = SlotHistory{};
                hist.t_gen_start_us = now_us;
                hist.t_prev_tok_us  = now_us;
                hist.tok_ts_us.push_back(now_us);
            } else {
                // Patch 0080b: 2-second sliding timestamp window (exact harmonic rate, immune to
                // DFlash2 multi-token speculative burst spikes that inflated EMA(1/dt) 2-4x).
                hist.tok_ts_us.push_back(now_us);
                constexpr int64_t kWinUs = 2000000; // 2.0 s
                while (hist.tok_ts_us.size() > 2 && (now_us - hist.tok_ts_us.front()) > kWinUs) {
                    hist.tok_ts_us.pop_front();
                }
                const int64_t span_us = now_us - hist.tok_ts_us.front();
                if (hist.tok_ts_us.size() >= 2 && span_us >= 10000) {
                    hist.ema_tok_per_s = static_cast<double>(hist.tok_ts_us.size() - 1) * 1e6 / static_cast<double>(span_us);
                }
                hist.t_prev_tok_us = now_us;
            }
            if (tok_per_s <= 0.0) {
                tok_per_s = hist.ema_tok_per_s;
            }
            hist.last_n_gen = n_gen;

            if (tok_text.find("<think>") != std::string::npos) {
                hist.in_think = true;
            } else if (tok_text.find("</think>") != std::string::npos) {
                hist.in_think = false;
            }
            in_think_now = hist.in_think;

            rpe_delta = hist.has_prev_rpe ? safe_f(rpe_value - hist.prev_rpe_val) : 0.0f;
            hist.prev_rpe_val = rpe_value;
            hist.has_prev_rpe = true;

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
            rolling_var_va = calc_var(hist.v_win) + calc_var(hist.a_win);
            if (hist.e190_win.size() >= 2) {
                int flips = 0;
                for (size_t i = 1; i < hist.e190_win.size(); ++i) {
                    if (hist.e190_win[i] != hist.e190_win[i - 1]) ++flips;
                }
                e190_flip_rate = static_cast<float>(flips) / static_cast<float>(hist.e190_win.size() - 1);
            }
        }

        const float turb_va_entropy = std::min(5.0f, vel_va * 4.0f + entropy_bits * 0.12f);
        const float turb_index      = std::min(5.0f, vel_va * 4.0f + entropy_bits * 0.12f + e190_flip_rate * 0.5f);

        // Unspoken Inner-Thought divergence (Internal L10/L20 vs Surface L39)
        const float v_int = 0.5f * (p10.v + p20.v);
        const float a_int = 0.5f * (p10.a + p20.a);
        const float suppression_gap = safe_f(std::hypot(v_int - p39.v, a_int - p39.a));
        const float arousal_damping = safe_f(a_int - p39.a);
        const float valence_shift   = safe_f(p39.v - v_int);

        auto top_json = [](const std::vector<std::pair<std::string, float>> & t5) {
            tel_json arr = tel_json::array();
            for (const auto & [name, sc] : t5) {
                arr.push_back({ { "emotion", name }, { "score", round4(sc) } });
            }
            return arr;
        };
        auto exp_json = [](const ExpertInfo & e) {
            return tel_json {
                { "logit", round4(e.logit) }, { "z", round4(e.z) },
                { "in_top8", e.in_top8 },     { "weight", round4(e.weight) },
            };
        };

        const int64_t ts_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::system_clock::now().time_since_epoch()).count();

        tel_json ev = {
            { "ts_ms",      ts_ms },
            { "phase",      phase_str },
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
                { "v_18",          round4(p18.v) },
                { "a_18",          round4(p18.a) },
                { "resid_norm_18", round4(p18.resid_norm) },
                { "v_20",          round4(p20.v) },
                { "a_20",          round4(p20.a) },
                { "resid_norm_20", round4(p20.resid_norm) },
                { "v_21",          round4(p21.v) },
                { "a_21",          round4(p21.a) },
                { "resid_norm_21", round4(p21.resid_norm) },
                { "v_27",          round4(p27.v) },
                { "a_27",          round4(p27.a) },
                { "resid_norm_27", round4(p27.resid_norm) },
                { "v_31",          round4(p31.v) },
                { "a_31",          round4(p31.a) },
                { "resid_norm_31", round4(p31.resid_norm) },
                { "v_39",          round4(p39.v) },
                { "a_39",          round4(p39.a) },
                { "resid_norm_39", round4(p39.resid_norm) },
                { "top5_l27",      top_json(p27.top5) },
                { "top5_l10",      top_json(p10.top5) },
                { "top3_l20",      top_json(p20.top5) },
                { "top3_l39",      top_json(p39.top5) },
            } },
            { "turbulence", {
                { "index",           round4(turb_index) },
                { "turb_va_entropy", round4(turb_va_entropy) },
                { "vel_va",          round4(vel_va) },
                { "accel_va",        round4(accel_va) },
                { "jerk_va",         round4(jerk_va) },
                { "rolling_var_va",  round4(rolling_var_va) },
                { "entropy_bits",    round4(entropy_bits) },
                { "e190_flip_rate",  round4(e190_flip_rate) },
            } },
            { "inner_thought", {
                { "v_internal",      round4(v_int) },
                { "a_internal",      round4(a_int) },
                { "v_surface",       round4(p39.v) },
                { "a_surface",       round4(p39.a) },
                { "suppression_gap", round4(suppression_gap) },
                { "arousal_damping", round4(arousal_damping) },
                { "valence_shift",   round4(valence_shift) },
                { "in_think",        in_think_now },
            } },
            { "workspace", {
                { "l21_norms",     { round4(w21.norms[0]), round4(w21.norms[1]), round4(w21.norms[2]), round4(w21.norms[3]) } },
                { "l21_coherence", round4(w21.coherence) },
                { "l21_ignition",  round4(l21_ignition) },
                { "l39_norms",     { round4(w39.norms[0]), round4(w39.norms[1]), round4(w39.norms[2]), round4(w39.norms[3]) } },
                { "l39_coherence", round4(w39.coherence) },
                { "c1_share_l39",  round4(c1_share_l39) },
            } },
            { "rpe", {
                { "layer", basis.rpe_layer },
                { "nnz",   basis.rpe_indices.size() },
                { "value", round4(rpe_value) },
                { "delta", round4(rpe_delta) },
            } },
            { "stage2", {
                { "L16_Z2133", round4(s2_z16_2133) },
                { "L20_Z3871", round4(s2_z20_3871) },
                { "L21_Z1530", round4(s2_z21_1530) },
                { "L21_Z1333", round4(s2_z21_1333) },
                { "L36_Z2640", round4(s2_z36_2640) },
                { "L07_H13",   round4(s2_q07_h13)  },
                { "L11_H06",   round4(s2_q11_h06)  },
                { "L23_H06",   round4(s2_q23_h06)  },
            } },
            { "whole_brain_v4", {
                { "L22_E155", {
                    { "logit",   round4(resolve_bi(sl_ml22, tok_idx) >= 0 ? safe_f(v4_ml22_e155[resolve_bi(sl_ml22, tok_idx)]) : 0.0f) },
                    { "in_top8", resolve_bi(sl_mt22, tok_idx) >= 0 ? (v4_hit22_e155[resolve_bi(sl_mt22, tok_idx)] != 0) : false },
                } },
                { "L07_E152", {
                    { "logit",   round4(resolve_bi(sl_ml07, tok_idx) >= 0 ? safe_f(v4_ml07_e152[resolve_bi(sl_ml07, tok_idx)]) : 0.0f) },
                    { "in_top8", resolve_bi(sl_mt07, tok_idx) >= 0 ? (v4_hit07_e152[resolve_bi(sl_mt07, tok_idx)] != 0) : false },
                } },
                { "L39_N189_think_switch", round4(resolve_bi(sl_sw39, tok_idx) >= 0 ? safe_f(sw39_n189[resolve_bi(sl_sw39, tok_idx)]) : 0.0f) },
                { "L12_E076_think_expert", resolve_bi(sl_mt12, tok_idx) >= 0 ? (v4_hit12_e076[resolve_bi(sl_mt12, tok_idx)] != 0) : false },
                { "L03_E158_spoken_expert", resolve_bi(sl_mt03, tok_idx) >= 0 ? (v4_hit03_e158[resolve_bi(sl_mt03, tok_idx)] != 0) : false },
                { "mood_inertia_tau_toks", {
                    { "L08_H30_gratitude", round4(resolve_bi(sl_alpha08, tok_idx) >= 0 ? safe_f(v4_tau08_h30[resolve_bi(sl_alpha08, tok_idx)]) : 0.0f) },
                    { "L10_H13_vigilance", round4(resolve_bi(sl_alpha10, tok_idx) >= 0 ? safe_f(v4_tau10_h13[resolve_bi(sl_alpha10, tok_idx)]) : 0.0f) },
                    { "L12_H16_val_mod",   round4(resolve_bi(sl_alpha12, tok_idx) >= 0 ? safe_f(v4_tau12_h16[resolve_bi(sl_alpha12, tok_idx)]) : 0.0f) },
                    { "L20_H30_calm",      round4(resolve_bi(sl_alpha20, tok_idx) >= 0 ? safe_f(v4_tau20_h30[resolve_bi(sl_alpha20, tok_idx)]) : 0.0f) },
                    { "L24_H19_joy_aro",   round4(resolve_bi(sl_alpha24, tok_idx) >= 0 ? safe_f(v4_tau24_h19[resolve_bi(sl_alpha24, tok_idx)]) : 0.0f) },
                } },
            } },
            { "champions", {
                { "L21_E190", exp_json(e190) },
                { "L16_E069", exp_json(e069) },
                { "L21_E041", exp_json(e041) },
                { "L27_E048", exp_json(e048) },
                { "L27_E101", exp_json(e101) },
                { "L15_E212", exp_json(e212) },
                { "L14_N403", { { "val", round4(n403_v) }, { "z", round4(z_of(n403_v,  3)) } } },
                { "L14_N490", { { "val", round4(n490_v) }, { "z", round4(z_of(n490_v,  4)) } } },
                { "L15_N071", { { "val", round4(n071_v) }, { "z", round4(z_of(n071_v,  5)) } } },
                { "L30_N128", { { "val", round4(n128_v) }, { "z", round4(z_of(n128_v,  6)) } } },
                { "L28_H26",  { { "val", round4(h26_v)  }, { "z", round4(z_of(h26_v,   7)) } } },
                { "L14_H09",  { { "val", round4(h09_v)  }, { "z", round4(z_of(h09_v,   8)) } } },
                { "L13_N321", { { "val", round4(n321_v) }, { "z", round4(z_of(n321_v, 12)) } } },
                { "L32_N423", { { "val", round4(n423_v) }, { "z", round4(z_of(n423_v, 13)) } } },
                { "L10_N277", { { "val", round4(n277_v) }, { "z", round4(z_of(n277_v, 14)) } } },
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
            { "basis_version",  basis.version },
            { "va_mid_native",  (basis.b_l18.ready && basis.b_l21.ready && basis.b_l31.ready) },
            { "basis_path",     basis.path },
            { "n_emotions",     basis.loaded ? basis.n_emotions : 0 },
            { "rpe_loaded",     basis.rpe_loaded },
            { "rpe_layer",      basis.rpe_layer },
            { "rpe_nnz",        basis.rpe_indices.size() },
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
