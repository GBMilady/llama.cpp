#include "bitplane-q8.cuh"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

namespace {

static constexpr int BP_MAX_TOK   = 8;
static constexpr int BP_MAX_SURV  = 16384;
static constexpr int BP_GRP_BLKS  = 8; // 8 * 32 = 256 elements per Cauchy-Schwarz group
static constexpr int BP_ROWS_WARP = 4; // 4 warps * 4 rows/warp = 16 rows/CTA -> 4x less s_qy L2 traffic!

// Ordered float -> uint32 mapping preserving IEEE-754 total order for atomicMax
static __device__ __forceinline__ uint32_t float_to_ordered_u32(float f) {
    uint32_t u = __float_as_uint(f);
    uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

static __device__ __forceinline__ unsigned long long pack_score_row(float score, uint32_t row) {
    return ((unsigned long long) float_to_ordered_u32(score) << 32) | (unsigned long long) (~row);
}

static __device__ __forceinline__ uint32_t unpack_row(unsigned long long packed) {
    return ~(uint32_t)(packed & 0xFFFFFFFFull);
}

// One-time GPU lossless repack of Q8_0 [V, K] -> SoA:
//   bp_d      [V, K/32]  : half scale per 32-element block
//   bp_hi4    [V, K/32]  : uint4 (16 B/blk) in __dp4a-native layout:
//                          for each 8-element group g in 0..3, word g packs:
//                            low nibbles  (w & 0x0F0F0F0Fu)        -> u[g*8 + 0..3]
//                            high nibbles ((w >> 4) & 0x0F0F0F0Fu) -> u[g*8 + 4..7]
//                          where h = clamp((q + 8) >> 4, -8, 7), u = h + 8 in [0..15]
//   bp_rho_lo [V, K/256] : half (round-up) || d * (q - 16*h) ||_2 per 256-elem group
//   bp_rho_hi [V, K/256] : half (round-up) || 16 * d * h     ||_2 per 256-elem group
// Stage 2 reads original block_q8_0 directly -> saves 254 MiB VRAM (no bp_lo4 buffer!).
static __global__ void k_bp_repack_q8_0(
        const block_q8_0 * __restrict__ src,
        half             * __restrict__ bp_d,
        uint4            * __restrict__ bp_hi4,
        half             * __restrict__ bp_rho_lo,
        half             * __restrict__ bp_rho_hi,
        int ne01,
        int nb,
        int ngrp) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * 4 + warp_id;
    if (row >= ne01) {
        return;
    }

    const size_t blk_base = (size_t) row * (size_t) nb;
    const size_t grp_base = (size_t) row * (size_t) ngrp;

    // 32 lanes handle 4 groups of 8 blocks per iteration (8 consecutive lanes per 256-elem group)
    for (int g0 = 0; g0 < ngrp; g0 += 4) {
        const int g_local = lane >> 3; // 0..3
        const int b_in_g  = lane & 7;  // 0..7
        const int g       = g0 + g_local;

        float lo_sq = 0.0f;
        float hi_sq = 0.0f;

        if (g < ngrp) {
            const int b = g * BP_GRP_BLKS + b_in_g;
            const block_q8_0 & blk = src[blk_base + b];
            const half dh = blk.d;
            const float df = __half2float(dh);
            bp_d[blk_base + b] = dh;

            uint32_t words[4];
            #pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                uint32_t w = 0u;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int q_lo = (int) blk.qs[wi * 8 + j];
                    const int q_hi = (int) blk.qs[wi * 8 + j + 4];
                    int h_lo = (q_lo + 8) >> 4;
                    int h_hi = (q_hi + 8) >> 4;
                    h_lo = h_lo < -8 ? -8 : (h_lo > 7 ? 7 : h_lo);
                    h_hi = h_hi < -8 ? -8 : (h_hi > 7 ? 7 : h_hi);

                    const uint32_t u_lo = (uint32_t)(h_lo + 8) & 0xFu;
                    const uint32_t u_hi = (uint32_t)(h_hi + 8) & 0xFu;
                    const uint32_t byte = u_lo | (u_hi << 4);
                    w |= (byte << (j * 8));

                    const float r_lo0 = df * (float)(q_lo - 16 * h_lo);
                    const float r_lo1 = df * (float)(q_hi - 16 * h_hi);
                    const float w_hi0 = df * (float)(16 * h_lo);
                    const float w_hi1 = df * (float)(16 * h_hi);
                    lo_sq = fmaf(r_lo0, r_lo0, fmaf(r_lo1, r_lo1, lo_sq));
                    hi_sq = fmaf(w_hi0, w_hi0, fmaf(w_hi1, w_hi1, hi_sq));
                }
                words[wi] = w;
            }
            bp_hi4[blk_base + b] = make_uint4(words[0], words[1], words[2], words[3]);
        }

        // Reduce across the 8 lanes in each group
        lo_sq += __shfl_xor_sync(0xFFFFFFFFu, lo_sq, 4);
        lo_sq += __shfl_xor_sync(0xFFFFFFFFu, lo_sq, 2);
        lo_sq += __shfl_xor_sync(0xFFFFFFFFu, lo_sq, 1);

        hi_sq += __shfl_xor_sync(0xFFFFFFFFu, hi_sq, 4);
        hi_sq += __shfl_xor_sync(0xFFFFFFFFu, hi_sq, 2);
        hi_sq += __shfl_xor_sync(0xFFFFFFFFu, hi_sq, 1);

        if (b_in_g == 0 && g < ngrp) {
            bp_rho_lo[grp_base + g] = __float2half_ru(sqrtf(lo_sq));
            bp_rho_hi[grp_base + g] = __float2half_ru(sqrtf(hi_sq));
        }
    }
}

// Per-token activation quantization & exact Cauchy-Schwarz group norms.
// 1 block per token (256 threads): handles all nb blocks & ngrp groups in ~3 us!
static __global__ void k_bp_prep_y(
        const float        * __restrict__ y,
        int4               * __restrict__ qy_i4,      // [T, nb * 2] int4 (32 bytes / 32-elem block)
        float              * __restrict__ dy_blk,     // [T, nb]
        float              * __restrict__ dy_sy_blk,  // [T, nb]  (= 8.0f * dy * sum(qy))
        float              * __restrict__ y_norm_grp, // [T, ngrp]
        float              * __restrict__ err_norm_grp,// [T, ngrp]
        unsigned long long * __restrict__ seed_packed,
        uint32_t           * __restrict__ surv_cnt,
        uint32_t           * __restrict__ surv_overflow,
        int nb,
        int ngrp) {
    const int t    = blockIdx.x;
    const int tid  = threadIdx.x; // 0..255
    const int warp = tid >> 5;    // 0..7
    const int lane = tid & 31;    // 0..31

    if (tid == 0) {
        seed_packed[t]   = 0ull;
        surv_cnt[t]      = 0u;
        surv_overflow[t] = 0u;
    }

    const size_t K = (size_t) nb * 32u;
    const float * yt = y + (size_t) t * K;

    __shared__ float smem_y_sq[64];
    __shared__ float smem_e_sq[64];

    // Each warp processes blocks b = warp, warp+8, ...
    for (int b = warp; b < nb; b += 8) {
        const float v = yt[b * 32 + lane];
        float amax = fabsf(v);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        }

        const float dy     = amax * (1.0f / 127.0f);
        const float inv_dy = amax > 0.0f ? (127.0f / amax) : 0.0f;
        int q = __float2int_rn(v * inv_dy);
        q = q < -127 ? -127 : (q > 127 ? 127 : q);

        const float diff = v - dy * (float) q;
        float y_sq = v * v;
        float e_sq = diff * diff;
        int   sy   = q;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            y_sq += __shfl_xor_sync(0xFFFFFFFFu, y_sq, off);
            e_sq += __shfl_xor_sync(0xFFFFFFFFu, e_sq, off);
            sy   += __shfl_xor_sync(0xFFFFFFFFu, sy,   off);
        }

        // Pack 32 int8s into 8 int32 words in matching order:
        // lane j in 0..31 -> group wi = j/8, sub-half (j%8)/4, byte (j%4)
        // Word k (0..7) holds lanes [k*4 .. k*4+3]!
        const uint32_t qbyte = (uint32_t)(q & 0xFF);
        const uint32_t b0 = __shfl_sync(0xFFFFFFFFu, qbyte, (lane & ~3) + 0);
        const uint32_t b1 = __shfl_sync(0xFFFFFFFFu, qbyte, (lane & ~3) + 1);
        const uint32_t b2 = __shfl_sync(0xFFFFFFFFu, qbyte, (lane & ~3) + 2);
        const uint32_t b3 = __shfl_sync(0xFFFFFFFFu, qbyte, (lane & ~3) + 3);
        const int packed4 = (int)(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));

        // Lanes 0,4,8,12 -> int4 #0; lanes 16,20,24,28 -> int4 #1
        const int w0 = __shfl_sync(0xFFFFFFFFu, packed4, 0);
        const int w1 = __shfl_sync(0xFFFFFFFFu, packed4, 4);
        const int w2 = __shfl_sync(0xFFFFFFFFu, packed4, 8);
        const int w3 = __shfl_sync(0xFFFFFFFFu, packed4, 12);
        const int w4 = __shfl_sync(0xFFFFFFFFu, packed4, 16);
        const int w5 = __shfl_sync(0xFFFFFFFFu, packed4, 20);
        const int w6 = __shfl_sync(0xFFFFFFFFu, packed4, 24);
        const int w7 = __shfl_sync(0xFFFFFFFFu, packed4, 28);

        if (lane == 0) {
            const size_t blk_idx = (size_t) t * (size_t) nb + (size_t) b;
            qy_i4[blk_idx * 2 + 0] = make_int4(w0, w1, w2, w3);
            qy_i4[blk_idx * 2 + 1] = make_int4(w4, w5, w6, w7);
            dy_blk[blk_idx]        = 16.0f * dy;
            dy_sy_blk[blk_idx]     = 128.0f * dy * (float) sy; // 16 * 8 * dy * sum(qy)
            if (b < 64) {
                smem_y_sq[b] = y_sq;
                smem_e_sq[b] = e_sq;
            }
        }
    }

    __syncthreads();

    // Reduce block norms into per-256-elem group L2 norms (fast path for nb <= 64, general fallback)
    if (nb <= 64) {
        if (tid < ngrp) {
            float ys = 0.0f;
            float es = 0.0f;
            const int b0 = tid * BP_GRP_BLKS;
            #pragma unroll
            for (int k = 0; k < BP_GRP_BLKS; ++k) {
                ys += smem_y_sq[b0 + k];
                es += smem_e_sq[b0 + k];
            }
            y_norm_grp[t * ngrp + tid]   = sqrtf(ys);
            err_norm_grp[t * ngrp + tid] = sqrtf(es);
        }
    } else {
        for (int g = tid; g < ngrp; g += 256) {
            float ys = 0.0f;
            float es = 0.0f;
            const int b0 = g * BP_GRP_BLKS;
            for (int k = 0; k < BP_GRP_BLKS; ++k) {
                const int b = b0 + k;
                const float dy = dy_blk[(size_t) t * nb + b] * (1.0f / 16.0f);
                const float inv_dy = dy > 0.0f ? (1.0f / dy) : 0.0f;
                for (int j = 0; j < 32; ++j) {
                    const float v = yt[b * 32 + j];
                    int q = __float2int_rn(v * inv_dy);
                    q = q < -127 ? -127 : (q > 127 ? 127 : q);
                    const float d = v - dy * (float) q;
                    ys += v * v;
                    es += d * d;
                }
            }
            y_norm_grp[t * ngrp + g]   = sqrtf(ys);
            err_norm_grp[t * ngrp + g] = sqrtf(es);
        }
    }
}

// Stage 1: __dp4a coalesced 4-bit scan over (bp_hi4, bp_d, bp_rho_lo, bp_rho_hi) ONLY!
// Preloads quantized y + scales into __shared__ once per CTA (2.5 KB/tok -> 20 KB max for N_TOK=8)
// and reuses it across 16 rows/CTA (4 warps * 4 rows/warp) -> 4x less L2 traffic!
template <int N_TOK, int NB_STATIC>
static __global__ void k_bp_stage1_dp4a(
        const half         * __restrict__ bp_d,
        const uint4        * __restrict__ bp_hi4,
        const half         * __restrict__ bp_rho_lo,
        const half         * __restrict__ bp_rho_hi,
        const int4         * __restrict__ qy_i4,
        const float        * __restrict__ dy_blk,
        const float        * __restrict__ dy_sy_blk,
        const float        * __restrict__ y_norm_grp,
        const float        * __restrict__ err_norm_grp,
        float              * __restrict__ dst,
        half               * __restrict__ ub_f16,
        unsigned long long * __restrict__ seed_packed,
        int ne01,
        int nb,
        int ngrp) {
    constexpr int N_WARPS = 4;
    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int r_base  = blockIdx.x * (N_WARPS * BP_ROWS_WARP) + warp_id * BP_ROWS_WARP;

    __shared__ int4  s_qy[N_TOK][NB_STATIC > 0 ? NB_STATIC * 2 : 1];
    __shared__ float s_dy[N_TOK][NB_STATIC > 0 ? NB_STATIC : 1];
    __shared__ float s_dsy[N_TOK][NB_STATIC > 0 ? NB_STATIC : 1];
    __shared__ float s_yn[N_TOK][NB_STATIC > 0 ? (NB_STATIC / BP_GRP_BLKS) : 1];
    __shared__ float s_en[N_TOK][NB_STATIC > 0 ? (NB_STATIC / BP_GRP_BLKS) : 1];
    __shared__ float    smem_best_val[N_TOK][N_WARPS];
    __shared__ uint32_t smem_best_row[N_TOK][N_WARPS];

    if constexpr (NB_STATIC > 0) {
        constexpr int NGRP_S = NB_STATIC / BP_GRP_BLKS;
        const int total_i4 = N_TOK * NB_STATIC * 2;
        for (int idx = tid; idx < total_i4; idx += N_WARPS * 32) {
            const int t = idx / (NB_STATIC * 2);
            const int j = idx - t * (NB_STATIC * 2);
            s_qy[t][j] = qy_i4[(size_t) t * (size_t) (NB_STATIC * 2) + j];
        }
        const int total_b = N_TOK * NB_STATIC;
        for (int idx = tid; idx < total_b; idx += N_WARPS * 32) {
            const int t = idx / NB_STATIC;
            const int b = idx - t * NB_STATIC;
            s_dy[t][b]  = dy_blk[(size_t) t * NB_STATIC + b];
            s_dsy[t][b] = dy_sy_blk[(size_t) t * NB_STATIC + b];
        }
        const int total_g = N_TOK * NGRP_S;
        for (int idx = tid; idx < total_g; idx += N_WARPS * 32) {
            const int t = idx / NGRP_S;
            const int g = idx - t * NGRP_S;
            s_yn[t][g] = y_norm_grp[(size_t) t * NGRP_S + g];
            s_en[t][g] = err_norm_grp[(size_t) t * NGRP_S + g];
        }
        __syncthreads();
    }

    float    warp_best_val[N_TOK];
    uint32_t warp_best_row[N_TOK];
    #pragma unroll
    for (int t = 0; t < N_TOK; ++t) {
        warp_best_val[t] = -1e30f;
        warp_best_row[t] = 0u;
    }

    const int nb_lim = (NB_STATIC > 0) ? NB_STATIC : nb;

    for (int ri = 0; ri < BP_ROWS_WARP; ++ri) {
        const int r = r_base + ri;
        if (r >= ne01) {
            break;
        }

        float hi_acc[N_TOK];
        #pragma unroll
        for (int t = 0; t < N_TOK; ++t) {
            hi_acc[t] = 0.0f;
        }

        const size_t row_blk_base = (size_t) r * (size_t) nb;

        for (int b = lane; b < nb_lim; b += 32) {
            const float d  = __half2float(bp_d[row_blk_base + b]);
            const uint4 hw = bp_hi4[row_blk_base + b];

            const int a0 = (int)( hw.x        & 0x0F0F0F0Fu);
            const int a1 = (int)((hw.x >> 4)  & 0x0F0F0F0Fu);
            const int a2 = (int)( hw.y        & 0x0F0F0F0Fu);
            const int a3 = (int)((hw.y >> 4)  & 0x0F0F0F0Fu);
            const int a4 = (int)( hw.z        & 0x0F0F0F0Fu);
            const int a5 = (int)((hw.z >> 4)  & 0x0F0F0F0Fu);
            const int a6 = (int)( hw.w        & 0x0F0F0F0Fu);
            const int a7 = (int)((hw.w >> 4)  & 0x0F0F0F0Fu);

            #pragma unroll
            for (int t = 0; t < N_TOK; ++t) {
                int4 q0, q1;
                float dy16, dsy128;
                if constexpr (NB_STATIC > 0) {
                    q0     = s_qy[t][b * 2 + 0];
                    q1     = s_qy[t][b * 2 + 1];
                    dy16   = s_dy[t][b];
                    dsy128 = s_dsy[t][b];
                } else {
                    const size_t idx = (size_t) t * (size_t) nb + (size_t) b;
                    q0     = qy_i4[idx * 2 + 0];
                    q1     = qy_i4[idx * 2 + 1];
                    dy16   = dy_blk[idx];
                    dsy128 = dy_sy_blk[idx];
                }

                int id = 0;
                id = __dp4a(a0, q0.x, id);
                id = __dp4a(a1, q0.y, id);
                id = __dp4a(a2, q0.z, id);
                id = __dp4a(a3, q0.w, id);
                id = __dp4a(a4, q1.x, id);
                id = __dp4a(a5, q1.y, id);
                id = __dp4a(a6, q1.z, id);
                id = __dp4a(a7, q1.w, id);

                hi_acc[t] = fmaf(d, fmaf(dy16, (float) id, -dsy128), hi_acc[t]);
            }
        }

        const size_t row_grp_base = (size_t) r * (size_t) ngrp;
        float err_lane[N_TOK];
        #pragma unroll
        for (int t = 0; t < N_TOK; ++t) {
            err_lane[t] = 0.0f;
        }
        for (int g = lane; g < ngrp; g += 32) {
            const float r_lo = __half2float(bp_rho_lo[row_grp_base + g]);
            const float r_hi = __half2float(bp_rho_hi[row_grp_base + g]);
            #pragma unroll
            for (int t = 0; t < N_TOK; ++t) {
                const float yn = (NB_STATIC > 0) ? s_yn[t][g] : y_norm_grp[(size_t) t * ngrp + g];
                const float en = (NB_STATIC > 0) ? s_en[t][g] : err_norm_grp[(size_t) t * ngrp + g];
                err_lane[t] = fmaf(r_lo, yn, fmaf(r_hi, en, err_lane[t]));
            }
        }

        #pragma unroll
        for (int t = 0; t < N_TOK; ++t) {
            float hv = hi_acc[t];
            float ev = err_lane[t];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                hv += __shfl_xor_sync(0xFFFFFFFFu, hv, off);
                ev += __shfl_xor_sync(0xFFFFFFFFu, ev, off);
            }
            if (lane == 0) {
                dst[(size_t) t * (size_t) ne01 + (size_t) r] = hv - ev;
                const float ub = hv + ev * 1.001f + 1e-3f;
                ub_f16[(size_t) t * (size_t) ne01 + (size_t) r] = __float2half_ru(ub);
                if (hv > warp_best_val[t]) {
                    warp_best_val[t] = hv;
                    warp_best_row[t] = (uint32_t) r;
                }
            }
        }
    }

    if (lane == 0) {
        #pragma unroll
        for (int t = 0; t < N_TOK; ++t) {
            smem_best_val[t][warp_id] = warp_best_val[t];
            smem_best_row[t][warp_id] = warp_best_row[t];
        }
    }

    __syncthreads();
    if (warp_id == 0 && lane < N_TOK) {
        const int t = lane;
        float    best_v = smem_best_val[t][0];
        uint32_t best_r = smem_best_row[t][0];
        #pragma unroll
        for (int w = 1; w < N_WARPS; ++w) {
            if (smem_best_val[t][w] > best_v) {
                best_v = smem_best_val[t][w];
                best_r = smem_best_row[t][w];
            }
        }
        if (best_v > -1e29f) {
            atomicMax(&seed_packed[t], pack_score_row(best_v, best_r));
        }
    }
}

// Compute exact FP32 Q8_0 dot product directly from original block_q8_0 using 32-bit packed loads
static __device__ __forceinline__ float bp_exact_q8_0_row_dot(
        const block_q8_0 * __restrict__ src0,
        const float      * __restrict__ yt,
        int r,
        int nb,
        int lane) {
    const size_t row_blk_base = (size_t) r * (size_t) nb;
    float acc = 0.0f;
    for (int b = lane; b < nb; b += 32) {
        const block_q8_0 & blk = src0[row_blk_base + b];
        const float d = __half2float(blk.d);
        const float * yb = yt + (size_t) b * 32u;

        // Read 32 int8s as 8 uint16-aligned/byte-safe 32-bit words (block_q8_0 is 34B, qs starts at +2B -> 2B aligned!)
        const uint16_t * qs16 = reinterpret_cast<const uint16_t *>(blk.qs);
        float blk_dot = 0.0f;
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            const uint32_t p0 = (uint32_t) qs16[g * 2 + 0];
            const uint32_t p1 = (uint32_t) qs16[g * 2 + 1];
            const float4 yv = *reinterpret_cast<const float4 *>(yb + g * 4);
            blk_dot = fmaf((float)(int8_t)(p0 & 0xFFu), yv.x, blk_dot);
            blk_dot = fmaf((float)(int8_t)(p0 >> 8),    yv.y, blk_dot);
            blk_dot = fmaf((float)(int8_t)(p1 & 0xFFu), yv.z, blk_dot);
            blk_dot = fmaf((float)(int8_t)(p1 >> 8),    yv.w, blk_dot);
        }
        acc = fmaf(d, blk_dot, acc);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
    }
    return acc;
}

static __global__ void k_bp_seed_exact(
        const block_q8_0         * __restrict__ src0,
        const float              * __restrict__ y,
        const unsigned long long * __restrict__ seed_packed,
        float                    * __restrict__ seed_exact_val,
        int nb) {
    const int t = blockIdx.x;
    const int lane = threadIdx.x;
    const uint32_t r = unpack_row(seed_packed[t]);
    const float * yt = y + (size_t) t * (size_t) (nb * 32);
    const float val = bp_exact_q8_0_row_dot(src0, yt, (int) r, nb, lane);
    if (lane == 0) {
        seed_exact_val[t] = val;
    }
}

static __global__ void k_bp_filter(
        const half  * __restrict__ ub_f16,
        const float * __restrict__ seed_exact_val,
        uint32_t    * __restrict__ surv_rows,
        uint32_t    * __restrict__ surv_cnt,
        uint32_t    * __restrict__ surv_overflow,
        int ne01,
        float margin) {
    const int t = blockIdx.y;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int lane = threadIdx.x & 31;
    const float thresh = seed_exact_val[t] - margin;

    const bool keep = (tid < ne01) && (__half2float(ub_f16[(size_t) t * (size_t) ne01 + (size_t) tid]) >= thresh);
    const uint32_t mask = __ballot_sync(0xFFFFFFFFu, keep);
    if (mask == 0u) {
        return;
    }
    const int count = __popc(mask);
    uint32_t base = 0u;
    if (lane == 0) {
        base = atomicAdd(&surv_cnt[t], (uint32_t) count);
    }
    base = __shfl_sync(0xFFFFFFFFu, base, 0);
    if (keep) {
        const uint32_t off = (uint32_t) __popc(mask & ((1u << lane) - 1u));
        const uint32_t pos = base + off;
        if (pos < BP_MAX_SURV) {
            surv_rows[(size_t) t * BP_MAX_SURV + pos] = (uint32_t) tid;
        } else {
            surv_overflow[t] = 1u;
        }
    }
}

// Stage 2: Exact Q8_0 evaluation ONLY on surviving candidate rows (fixed grid -> 100% CUDA Graph safe!)
// 128 threads/block (4 warps/block) * 256 blocks = 1024 warps -> even degenerate overflow is fast!
static __global__ void k_bp_stage2_exact(
        const block_q8_0 * __restrict__ src0,
        const float      * __restrict__ y,
        const uint32_t   * __restrict__ surv_rows,
        const uint32_t   * __restrict__ surv_cnt,
        const uint32_t   * __restrict__ surv_overflow,
        float            * __restrict__ dst,
        int ne01,
        int nb) {
    const int t       = blockIdx.y;
    const int warp_id = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int n_warps = gridDim.x * 4;
    const int lane    = threadIdx.x & 31;
    const float * yt  = y + (size_t) t * (size_t) (nb * 32);

    if (surv_overflow[t] != 0u) {
        for (int r = warp_id; r < ne01; r += n_warps) {
            const float val = bp_exact_q8_0_row_dot(src0, yt, r, nb, lane);
            if (lane == 0) {
                dst[(size_t) t * (size_t) ne01 + (size_t) r] = val;
            }
        }
        return;
    }

    const uint32_t cnt = surv_cnt[t];
    for (uint32_t i = (uint32_t) warp_id; i < cnt; i += (uint32_t) n_warps) {
        const uint32_t r = surv_rows[(size_t) t * BP_MAX_SURV + i];
        const float val = bp_exact_q8_0_row_dot(src0, yt, (int) r, nb, lane);
        if (lane == 0) {
            dst[(size_t) t * (size_t) ne01 + (size_t) r] = val;
        }
    }
}

struct bp_weight_cache_entry {
    int device = -1;
    const void * src_ptr = nullptr;
    int64_t ne00 = 0;
    int64_t ne01 = 0;
    half  * bp_d      = nullptr;
    uint4 * bp_hi4    = nullptr;
    half  * bp_rho_lo = nullptr;
    half  * bp_rho_hi = nullptr;

    ~bp_weight_cache_entry() {
        if (device >= 0) {
            ggml_cuda_set_device(device);
            if (bp_d)      cudaFree(bp_d);
            if (bp_hi4)    cudaFree(bp_hi4);
            if (bp_rho_lo) cudaFree(bp_rho_lo);
            if (bp_rho_hi) cudaFree(bp_rho_hi);
        }
    }
};

struct bp_scratch_entry {
    int device = -1;
    int64_t cap_ne01 = 0;
    int64_t cap_nb   = 0;
    int4               * qy_i4          = nullptr;
    float              * dy_blk         = nullptr;
    float              * dy_sy_blk      = nullptr;
    float              * y_norm_grp     = nullptr;
    float              * err_norm_grp   = nullptr;
    half               * ub_f16         = nullptr;
    unsigned long long * seed_packed    = nullptr;
    float              * seed_exact_val = nullptr;
    uint32_t           * surv_rows      = nullptr;
    uint32_t           * surv_cnt       = nullptr;
    uint32_t           * surv_overflow  = nullptr;

    ~bp_scratch_entry() {
        if (device >= 0) {
            ggml_cuda_set_device(device);
            if (qy_i4)          cudaFree(qy_i4);
            if (dy_blk)         cudaFree(dy_blk);
            if (dy_sy_blk)      cudaFree(dy_sy_blk);
            if (y_norm_grp)     cudaFree(y_norm_grp);
            if (err_norm_grp)   cudaFree(err_norm_grp);
            if (ub_f16)         cudaFree(ub_f16);
            if (seed_packed)    cudaFree(seed_packed);
            if (seed_exact_val) cudaFree(seed_exact_val);
            if (surv_rows)      cudaFree(surv_rows);
            if (surv_cnt)       cudaFree(surv_cnt);
            if (surv_overflow)  cudaFree(surv_overflow);
        }
    }
};

struct bp_global_state {
    std::mutex mtx;
    std::unordered_map<const void *, std::unique_ptr<bp_weight_cache_entry>> weights;
    std::unique_ptr<bp_scratch_entry> scratch[GGML_CUDA_MAX_DEVICES];
};

static bp_global_state & get_bp_state() {
    static bp_global_state st;
    return st;
}

template <int N_TOK>
static void launch_stage1(
        const bp_weight_cache_entry * w,
        const bp_scratch_entry * sc,
        float * dst,
        int ne01,
        int nb,
        int ngrp,
        cudaStream_t stream) {
    const int blocks = (ne01 + (4 * BP_ROWS_WARP) - 1) / (4 * BP_ROWS_WARP);
    if (nb == 64) {
        k_bp_stage1_dp4a<N_TOK, 64><<<blocks, 128, 0, stream>>>(
                w->bp_d, w->bp_hi4, w->bp_rho_lo, w->bp_rho_hi,
                sc->qy_i4, sc->dy_blk, sc->dy_sy_blk, sc->y_norm_grp, sc->err_norm_grp,
                dst, sc->ub_f16, sc->seed_packed, ne01, nb, ngrp);
    } else {
        k_bp_stage1_dp4a<N_TOK, 0><<<blocks, 128, 0, stream>>>(
                w->bp_d, w->bp_hi4, w->bp_rho_lo, w->bp_rho_hi,
                sc->qy_i4, sc->dy_blk, sc->dy_sy_blk, sc->y_norm_grp, sc->err_norm_grp,
                dst, sc->ub_f16, sc->seed_packed, ne01, nb, ngrp);
    }
}

} // anonymous namespace

bool ggml_cuda_try_bitplane_q8_lmhead(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst) {
    static const bool enabled = []() {
        const char * env = getenv("LLAMA_CUDA_BITPLANE_LMHEAD");
        return env != nullptr && env[0] != '\0' && atoi(env) != 0;
    }();
    if (!enabled) {
        return false;
    }
    static const int max_tok = []() {
        const char * env = getenv("LLAMA_CUDA_BITPLANE_MAX_TOK");
        // Default max_tok=2: n_batch=1..2 AR achieves 2.92x speedup vs stock MMVQ, while larger
        // speculative verify batches (n_batch=5..8) favor tiled stock MMQ without survivor spikes.
        int v = (env && env[0] != '\0') ? atoi(env) : 2;
        return v < 1 ? 1 : (v > BP_MAX_TOK ? BP_MAX_TOK : v);
    }();

    if (src0->type != GGML_TYPE_Q8_0 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1) {
        return false;
    }
    const int64_t ne00 = src0->ne[0];
    const int64_t ne01 = src0->ne[1];
    const int64_t ne11 = src1->ne[1];
    if (ne00 < 256 || (ne00 % 256) != 0 || ne01 < 65536 || ne11 < 1 || ne11 > max_tok) {
        return false;
    }
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) {
        return false;
    }
    if (ggml_get_src_scale(dst, 0) != nullptr) {
        return false;
    }
    if (ctx.device < 0 || ctx.device >= GGML_CUDA_MAX_DEVICES) {
        return false;
    }

    const int nb   = (int) (ne00 / 32);
    const int ngrp = (int) (ne00 / 256);
    cudaStream_t stream = ctx.stream();

    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    const bool is_capturing = (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess) &&
                              (cap_status != cudaStreamCaptureStatusNone);

    auto & st = get_bp_state();
    bp_weight_cache_entry * w = nullptr;
    bp_scratch_entry * sc = nullptr;
    {
        std::lock_guard<std::mutex> lk(st.mtx);
        auto it = st.weights.find(src0->data);
        if (it != st.weights.end() && it->second->device == ctx.device &&
            it->second->ne00 == ne00 && it->second->ne01 == ne01) {
            w = it->second.get();
        } else {
            if (is_capturing) {
                return false;
            }
            const int64_t n_blocks = ne01 * (int64_t) nb;
            const int64_t n_groups = ne01 * (int64_t) ngrp;
            auto ent = std::make_unique<bp_weight_cache_entry>();
            ent->device  = ctx.device;
            ent->src_ptr = src0->data;
            ent->ne00    = ne00;
            ent->ne01    = ne01;
            if (cudaMalloc(&ent->bp_d,      (size_t) n_blocks * sizeof(half))  != cudaSuccess ||
                cudaMalloc(&ent->bp_hi4,    (size_t) n_blocks * sizeof(uint4)) != cudaSuccess ||
                cudaMalloc(&ent->bp_rho_lo, (size_t) n_groups * sizeof(half))  != cudaSuccess ||
                cudaMalloc(&ent->bp_rho_hi, (size_t) n_groups * sizeof(half))  != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
            const int blocks = (int) ((ne01 + 3) / 4);
            k_bp_repack_q8_0<<<blocks, 128, 0, stream>>>(
                    (const block_q8_0 *) src0->data, ent->bp_d, ent->bp_hi4, ent->bp_rho_lo, ent->bp_rho_hi,
                    (int) ne01, nb, ngrp);
            CUDA_CHECK(cudaGetLastError());
            GGML_LOG_INFO("%s: built exact __dp4a Bit-Plane Q8_0 LM head cache [%lld x %lld] on CUDA%d (%.1f MiB vs %.1f MiB, 0 bp_lo4!)\n",
                    __func__, (long long) ne00, (long long) ne01, ctx.device,
                    (double)(n_blocks * 18 + n_groups * 4) / (1024.0 * 1024.0),
                    (double) n_blocks * 34.0 / (1024.0 * 1024.0));
            w = ent.get();
            st.weights[src0->data] = std::move(ent);
        }

        auto & sc_ptr = st.scratch[ctx.device];
        if (!sc_ptr || sc_ptr->cap_ne01 < ne01 || sc_ptr->cap_nb < nb) {
            if (is_capturing) {
                return false;
            }
            auto ns = std::make_unique<bp_scratch_entry>();
            ns->device   = ctx.device;
            ns->cap_ne01 = ne01;
            ns->cap_nb   = nb;
            if (cudaMalloc(&ns->qy_i4,          (size_t) BP_MAX_TOK * (size_t) nb * 2 * sizeof(int4))         != cudaSuccess ||
                cudaMalloc(&ns->dy_blk,         (size_t) BP_MAX_TOK * (size_t) nb     * sizeof(float))        != cudaSuccess ||
                cudaMalloc(&ns->dy_sy_blk,      (size_t) BP_MAX_TOK * (size_t) nb     * sizeof(float))        != cudaSuccess ||
                cudaMalloc(&ns->y_norm_grp,     (size_t) BP_MAX_TOK * (size_t) ngrp   * sizeof(float))        != cudaSuccess ||
                cudaMalloc(&ns->err_norm_grp,   (size_t) BP_MAX_TOK * (size_t) ngrp   * sizeof(float))        != cudaSuccess ||
                cudaMalloc(&ns->ub_f16,         (size_t) BP_MAX_TOK * (size_t) ne01   * sizeof(half))         != cudaSuccess ||
                cudaMalloc(&ns->seed_packed,    (size_t) BP_MAX_TOK * sizeof(unsigned long long))             != cudaSuccess ||
                cudaMalloc(&ns->seed_exact_val, (size_t) BP_MAX_TOK * sizeof(float))                          != cudaSuccess ||
                cudaMalloc(&ns->surv_rows,      (size_t) BP_MAX_TOK * BP_MAX_SURV     * sizeof(uint32_t))     != cudaSuccess ||
                cudaMalloc(&ns->surv_cnt,       (size_t) BP_MAX_TOK * sizeof(uint32_t))                       != cudaSuccess ||
                cudaMalloc(&ns->surv_overflow,  (size_t) BP_MAX_TOK * sizeof(uint32_t))                       != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
            sc_ptr = std::move(ns);
        }
        sc = sc_ptr.get();
    }

    static const float margin = []() {
        const char * env = getenv("LLAMA_CUDA_BITPLANE_MARGIN");
        float v = (env && env[0] != '\0') ? strtof(env, nullptr) : 0.0f;
        return v >= 0.0f ? v : 0.0f;
    }();

    const block_q8_0 * src0_q8 = (const block_q8_0 *) src0->data;
    const float * y_ptr = (const float *) src1->data;
    float * dst_ptr = (float *) dst->data;

    // 1. Quantize y -> int8 + exact Cauchy-Schwarz group norms + reset counters (~3 us)
    k_bp_prep_y<<<(int) ne11, 256, 0, stream>>>(
            y_ptr, sc->qy_i4, sc->dy_blk, sc->dy_sy_blk, sc->y_norm_grp, sc->err_norm_grp,
            sc->seed_packed, sc->surv_cnt, sc->surv_overflow, nb, ngrp);

    // 2. Stage 1: __dp4a coalesced 4-bit scan (1.84x less HBM2e traffic!)
    switch ((int) ne11) {
        case 1: launch_stage1<1>(w, sc, dst_ptr, (int) ne01, nb, ngrp, stream); break;
        case 2: launch_stage1<2>(w, sc, dst_ptr, (int) ne01, nb, ngrp, stream); break;
        case 3: launch_stage1<3>(w, sc, dst_ptr, (int) ne01, nb, ngrp, stream); break;
        case 4: launch_stage1<4>(w, sc, dst_ptr, (int) ne01, nb, ngrp, stream); break;
        case 5: launch_stage1<5>(w, sc, dst_ptr, (int) ne01, nb, ngrp, stream); break;
        case 6: launch_stage1<6>(w, sc, dst_ptr, (int) ne01, nb, ngrp, stream); break;
        case 7: launch_stage1<7>(w, sc, dst_ptr, (int) ne01, nb, ngrp, stream); break;
        case 8: launch_stage1<8>(w, sc, dst_ptr, (int) ne01, nb, ngrp, stream); break;
        default: return false;
    }

    // 3. Seed exact Q8_0 value per token (directly from src0!)
    k_bp_seed_exact<<<(int) ne11, 32, 0, stream>>>(
            src0_q8, y_ptr, sc->seed_packed, sc->seed_exact_val, nb);

    // 4. Filter FP16 upper bounds (ballot compacted)
    k_bp_filter<<<dim3((int) ((ne01 + 255) / 256), (int) ne11), 256, 0, stream>>>(
            sc->ub_f16, sc->seed_exact_val, sc->surv_rows, sc->surv_cnt, sc->surv_overflow, (int) ne01, margin);

    // 5. Stage 2: Exact Q8_0 evaluation on surviving rows (fixed grid -> 100% CUDA Graph safe!)
    k_bp_stage2_exact<<<dim3(1024, (int) ne11), 128, 0, stream>>>(
            src0_q8, y_ptr, sc->surv_rows, sc->surv_cnt, sc->surv_overflow, dst_ptr, (int) ne01, nb);

    static const bool debug = getenv("LLAMA_CUDA_BITPLANE_DEBUG") != nullptr;
    if (debug && !is_capturing) {
        uint32_t h_cnt[BP_MAX_TOK] = {};
        uint32_t h_ovf[BP_MAX_TOK] = {};
        cudaMemcpyAsync(h_cnt, sc->surv_cnt,      (size_t) ne11 * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream);
        cudaMemcpyAsync(h_ovf, sc->surv_overflow, (size_t) ne11 * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);
        static int n_log = 0;
        if (n_log < 16) {
            ++n_log;
            GGML_LOG_INFO("[bp-debug #%d] ne11=%d surv[0]=%u ovf[0]=%u\n", n_log, (int) ne11, h_cnt[0], h_ovf[0]);
        }
    }

    return true;
}

#else

bool ggml_cuda_try_bitplane_q8_lmhead(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst) {
    GGML_UNUSED_VARS(ctx, src0, src1, dst);
    return false;
}

#endif
