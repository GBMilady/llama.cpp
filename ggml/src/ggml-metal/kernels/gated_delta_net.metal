#include "common.h"

constant short FC_gated_delta_net_ne20 [[function_constant(FC_GATED_DELTA_NET + 0)]];
constant short FC_gated_delta_net_ne30 [[function_constant(FC_GATED_DELTA_NET + 1)]];
constant short FC_gated_delta_net_K    [[function_constant(FC_GATED_DELTA_NET + 2)]];
constant bool  FC_gated_delta_net_rep  [[function_constant(FC_GATED_DELTA_NET + 3)]];

#if 1
template<short NSG>
kernel void kernel_gated_delta_net_impl(
        constant ggml_metal_kargs_gated_delta_net & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * g,
        device const char * b,
        device const char * s,
        device       char * dst,
        device       char * dst_fuse,
        device const char * pk,
        device const char * pv,
        device const char * pgb,
        device const char * n_rep,
        uint3 tgpig[[threadgroup_position_in_grid]],
        uint3 tpitg[[thread_position_in_threadgroup]],
        uint3   ntg[[threads_per_threadgroup]])  {
#define S_v FC_gated_delta_net_ne20
#define G   FC_gated_delta_net_ne30
#define K   FC_gated_delta_net_K

    const uint tx = tpitg.x;
    const uint ty = tpitg.y;

    const uint i23 = tgpig.z; // B (n_seqs)
    const uint i21 = tgpig.y; // H (head)
    const uint i20 = tgpig.x*NSG + ty; // row within S_v

    const uint i01 = i21 % args.ne01;
    const uint i11 = i21 % args.ne11;

    const float scale = 1.0f / sqrt((float)S_v);

    // input state layout [S_v, S_v, H, n_seqs] (s0 only): per-seq stride is H*D.
    // state is stored transposed: M[i20][is] = S[is][i20], so row i20 is contiguous
    const uint state_in_base = (i23*args.ne21 + i21)*S_v*S_v + i20*S_v;
    device const float * s_ptr = (device const float *) (s) + state_in_base;

    float ls[NSG];

    FOR_UNROLL (short j = 0; j < NSG; j++) {
        const short is = tx*NSG + j;
        ls[j] = s_ptr[is];
    }

    device float * dst_attn = (device float *) (dst) + (i23*args.ne22*args.ne21 + i21)*S_v + i20;

    device const float * q_ptr = (device const float *) (q + i23*args.nb03 + i01*args.nb01);
    device const float * k_ptr = (device const float *) (k + i23*args.nb13 + i11*args.nb11);
    device const float * v_ptr = (device const float *) (v + i23*args.nb23 + i21*args.nb21);

    device const float * b_ptr = (device const float *) (b) + (i23*args.ne22*args.ne21 + i21);
    device const float * g_ptr = (device const float *) (g) + (i23*args.ne22*args.ne21 + i21)*G;

    // snapshot slot mapping: slot 0 = most recent state, slot s = s tokens back.
    // When n_tokens < K, only slots 0..n_tokens-1 are written; older slots are caller-owned.

    // output state base offset: after attention scores
    const uint attn_size = args.ne22 * args.ne21 * S_v * args.ne23;
    // output state per-slot size: S_v * S_v * H * n_seqs
    const uint state_size_per_snap = S_v * S_v * args.ne21 * args.ne23;
    // per-(seq,head) offset within a slot
    const uint state_out_base = (i23*args.ne21 + i21)*S_v*S_v + i20*S_v;

    // when fused with the cache cpy, write the snapshots straight into the cache buffer using
    // the slot stride; otherwise append them after the attn scores (nb_out == 0)
    const bool fused = args.nb_out > 0;
    const device float * state_out = fused ? (device float *)dst_fuse : (device float *)dst + attn_size;
    const uint slot_stride = fused ? (uint)args.nb_out : state_size_per_snap;

    // replay: pending tokens to run before the new ones (see ggml_gated_delta_net_ext)
    if (FC_gated_delta_net_rep) {
        const int n_r = ((device const int32_t *) n_rep)[i23];

        device const char * pk_ptr  = pk  + i23*args.nb63 + i11*args.nb61;
        device const char * pv_ptr  = pv  + i23*args.nb73 + i21*args.nb71;
        device const char * pgb_ptr = pgb + i23*args.nb83 + i21*args.nb81;

        for (int t = 0; t < n_r; t++) {
            device const float * k_t = (device const float *) (pk_ptr  + t*args.nb62);
            device const float * g_t = (device const float *) (pgb_ptr + t*args.nb82);

            const float v_t    = ((device const float *) (pv_ptr + t*args.nb72))[i20];
            const float beta_t = *(device const float *) (pgb_ptr + (args.n_pend + t)*args.nb82);

            // same update as below, without the attention output
            float s_k = 0.0f;

            if (G == 1) {
                const float g_exp = exp(g_t[0]);

                FOR_UNROLL (short j = 0; j < NSG; j++) {
                    const short is = tx*NSG + j;
                    ls[j] *= g_exp;

                    s_k += ls[j]*k_t[is];
                }
            } else {
                // KDA
                FOR_UNROLL (short j = 0; j < NSG; j++) {
                    const short is = tx*NSG + j;
                    ls[j] *= exp(g_t[is]);

                    s_k += ls[j]*k_t[is];
                }
            }

            s_k = simd_sum(s_k);

            const float d = (v_t - s_k)*beta_t;

            FOR_UNROLL (short j = 0; j < NSG; j++) {
                const short is = tx*NSG + j;
                ls[j] += k_t[is]*d;
            }
        }

        if (args.keep) {
            device float * dst_state = (device float *)state_out + state_out_base;
            FOR_UNROLL (short j = 0; j < NSG; j++) {
                const short is = tx*NSG + j;
                dst_state[is] = ls[j];
            }
        }
    }

    for (short t = 0; t < args.ne22; t++) {
        float s_k = 0.0f;

        if (G == 1) {
            const float g_exp = exp(g_ptr[0]);

            FOR_UNROLL (short j = 0; j < NSG; j++) {
                const short is = tx*NSG + j;
                ls[j] *= g_exp;

                s_k += ls[j]*k_ptr[is];
            }
        } else {
            // KDA
            FOR_UNROLL (short j = 0; j < NSG; j++) {
                const short is = tx*NSG + j;
                ls[j] *= exp(g_ptr[is]);

                s_k += ls[j]*k_ptr[is];
            }
        }

        s_k = simd_sum(s_k);

        const float d = (v_ptr[i20] - s_k)*b_ptr[0];

        float y = 0.0f;

        FOR_UNROLL (short j = 0; j < NSG; j++) {
            const short is = tx*NSG + j;
            ls[j] += k_ptr[is]*d;

            y += ls[j]*q_ptr[is];
        }

        y = simd_sum(y);

        if (tx == 0) {
            dst_attn[t*args.ne21*S_v] = y*scale;
        }

        q_ptr += args.ns02;
        k_ptr += args.ns12;
        v_ptr += args.ns22;

        b_ptr += args.ne21;
        g_ptr += args.ne21*G;

        if (K > 1) {
            const int target_slot = (int)args.ne22 - 1 - (int)t;
            if (target_slot >= 0 && target_slot < (int)K) {
                device float * dst_state = (device float *)state_out + (uint)target_slot * slot_stride + state_out_base;
                FOR_UNROLL (short j = 0; j < NSG; j++) {
                    const short is = tx*NSG + j;
                    dst_state[is] = ls[j];
                }
            }
        }
    }

    // replay with keep: the state output is the state after the replay
    if (K == 1 && !(FC_gated_delta_net_rep && args.keep)) {
        device float * dst_state = (device float *)state_out + state_out_base;
        FOR_UNROLL (short j = 0; j < NSG; j++) {
            const short is = tx*NSG + j;
            dst_state[is] = ls[j];
        }
    }

#undef S_v
#undef G
#undef K
}

typedef decltype(kernel_gated_delta_net_impl<4>) kernel_gated_delta_net_t;

template [[host_name("kernel_gated_delta_net_f32_1")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<1>;
template [[host_name("kernel_gated_delta_net_f32_2")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<2>;
template [[host_name("kernel_gated_delta_net_f32_4")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<4>;

// Patch 0085: Chunked WY-Form Gated Delta Net (C=16, S_v=128, G=1, K=1) using FP32 8x8 simdgroup_matrix MMA.
// Grid: (4, H, B), Threadgroup: (32, 4, 1) = 4 SIMD-groups (128 threads), 11,968 B (< 12 KiB) TG SRAM.
// Algebraic reduction: D = (V - (M K^T) diag(e^Gamma)) T_beta^T eliminates W = T_bg @ K and 8 KiB WQ_s;
// 8x8 block inversion of unit lower-triangular L = [L00 0; L10 L11] replaces col[16] with parallel col[8] + 2 MMAs.
kernel void kernel_gated_delta_net_chunked_f32(
        constant ggml_metal_kargs_gated_delta_net & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * g,
        device const char * b,
        device const char * s,
        device       char * dst,
        device       char * dst_fuse,
        device const char * pk,
        device const char * pv,
        device const char * pgb,
        device const char * n_rep,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr short D  = 128;
    constexpr short C  = 16;
    constexpr short RV = 32;

    const short tiitg = sgitg * 32 + tiisg;
    const uint  i23   = tgpig.z; // seq
    const uint  i21   = tgpig.y; // head
    const uint  v0_tg = tgpig.x * RV;          // 0, 32, 64, 96
    const uint  v0_sg = v0_tg + sgitg * 8;     // 8 value rows owned by this SG

    const uint i01 = i21 % args.ne01;
    const uint i11 = i21 % args.ne11;
    const float scale = 1.0f / sqrt((float) D);

    // Compact TG SRAM layout (15,552 B < 16 KiB -> 2+ concurrent TGs/core on Apple9):
    //   K_s    [16 * 128] = 8192 B
    //   Q_half [16 *  64] = 4096 B  (2-half coalesced Q staging for fused Q@K^T + M@Q^T)
    //   UD_s   [32 *  16] = 2048 B  (per-SG 8x16 private slab: MK -> R -> Y_mq -> Y)
    //   TP_s   [16 *  16] = 1024 B  (KK^T -> L -> T_beta, then P_s)
    //   g_s[16] + eg_s[16] + b_s[16] = 192 B
    threadgroup float * K_s    = (threadgroup float *) (shmem);
    threadgroup float * Q_half = K_s    + C * D;
    threadgroup float * UD_s   = Q_half + C * (D / 2);
    threadgroup float * TP_s   = UD_s   + RV * C;
    threadgroup float * g_s    = TP_s   + C * C;
    threadgroup float * eg_s   = g_s    + C;
    threadgroup float * b_s    = eg_s   + C;

    const uint state_base = (i23 * args.ne21 + i21) * (uint) (D * D);
    device const float * s_in = (device const float *) s + state_base;

    // 8x128 slab of M kept in 16 simdgroup_float8x8 registers across all chunks
    simdgroup_float8x8 m_reg[16];

    const int n_r = FC_gated_delta_net_rep ? ((device const int32_t *) n_rep)[i23] : 0;
    if (FC_gated_delta_net_rep && n_r > 0) {
        device const char * pk_ptr  = pk  + i23*args.nb63 + i11*args.nb61;
        device const char * pv_ptr  = pv  + i23*args.nb73 + i21*args.nb71;
        device const char * pgb_ptr = pgb + i23*args.nb83 + i21*args.nb81;
        // Stage 2 SGs at a time in K_s (16 * 128 = 2048 floats = 8192 B)
        for (short half_sg = 0; half_sg < 2; ++half_sg) {
            if ((sgitg >> 1) == half_sg) {
                const short loc_sg = sgitg & 1;
                for (short r = 0; r < 8; ++r) {
                    const uint row = v0_sg + r;
                    float ls[4];
                    FOR_UNROLL (short j = 0; j < 4; ++j) {
                        ls[j] = s_in[row * D + tiisg * 4 + j];
                    }
                    for (int t = 0; t < n_r; ++t) {
                        device const float * k_t = (device const float *) (pk_ptr  + t*args.nb62);
                        const float g_exp  = exp(*(device const float *) (pgb_ptr + t*args.nb82));
                        const float v_t    = ((device const float *) (pv_ptr + t*args.nb72))[row];
                        const float beta_t = *(device const float *) (pgb_ptr + (args.n_pend + t)*args.nb82);
                        float s_k = 0.0f;
                        FOR_UNROLL (short j = 0; j < 4; ++j) {
                            ls[j] *= g_exp;
                            s_k += ls[j] * k_t[tiisg * 4 + j];
                        }
                        s_k = simd_sum(s_k);
                        const float d = (v_t - s_k) * beta_t;
                        FOR_UNROLL (short j = 0; j < 4; ++j) {
                            ls[j] += k_t[tiisg * 4 + j] * d;
                        }
                    }
                    FOR_UNROLL (short j = 0; j < 4; ++j) {
                        K_s[(loc_sg * 8 + r) * D + tiisg * 4 + j] = ls[j];
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if ((sgitg >> 1) == half_sg) {
                const short loc_sg = sgitg & 1;
                FOR_UNROLL (short kb = 0; kb < 16; ++kb) {
                    simdgroup_load(m_reg[kb], K_s + (loc_sg * 8) * D + kb * 8, D, 0, false);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        FOR_UNROLL (short kb = 0; kb < 16; ++kb) {
            simdgroup_load(m_reg[kb], s_in + v0_sg * D + kb * 8, D, 0, false);
        }
    }

    device const float * q_base = (device const float *) (q + i23*args.nb03 + i01*args.nb01);
    device const float * k_base = (device const float *) (k + i23*args.nb13 + i11*args.nb11);
    device const float * v_base = (device const float *) (v + i23*args.nb23 + i21*args.nb21);
    device const float * g_base = (device const float *) (g) + (i23*args.ne22*args.ne21 + i21);
    device const float * b_base = (device const float *) (b) + (i23*args.ne22*args.ne21 + i21);
    device       float * dst_attn = (device float *) (dst) + (i23*args.ne22*args.ne21 + i21) * D;

    threadgroup float * UD_sg = UD_s + (sgitg * 8) * C;

    for (int t0 = 0; t0 < args.ne22; t0 += C) {
        const short c_len = (short) min((int) C, args.ne22 - t0);
        const bool  full_c = (c_len == C);

        // ---- [1] Load g_s/eg_s/b_s and K_s[16x128] (u32x2 float2 fast path when full chunk) ----
        if (tiitg == 0) {
            float acc_g = 0.0f;
            for (short t = 0; t < C; ++t) {
                if (t < c_len) {
                    acc_g += g_base[(t0 + t) * args.ne21];
                    g_s[t]  = acc_g;
                    eg_s[t] = exp(acc_g);
                    b_s[t]  = b_base[(t0 + t) * args.ne21];
                } else {
                    g_s[t]  = acc_g;
                    eg_s[t] = 0.0f;
                    b_s[t]  = 0.0f;
                }
            }
        }
        if (full_c && ((args.ns12 & 1) == 0)) {
            threadgroup float2 * K_s2 = (threadgroup float2 *) K_s;
            for (short idx = tiitg; idx < C * (D / 2); idx += 128) {
                const short t  = idx >> 6;
                const short d2 = idx & 63;
                K_s2[idx] = ((device const float2 *) (k_base + (t0 + t) * args.ns12))[d2];
            }
        } else {
            for (short idx = tiitg; idx < C * D; idx += 128) {
                const short t = idx >> 7;
                const short d = idx & 127;
                K_s[idx] = (t < c_len) ? k_base[(t0 + t) * args.ns12 + d] : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // ---- [2] In parallel: KK^T[16x16] -> TP_s AND MK = M_sg @ K_s^T -> R_sg = V - MK*eg_s in UD_sg ----
        {
            const short tr = sgitg >> 1;
            const short tc = sgitg &  1;
            simdgroup_float8x8 kk = make_filled_simdgroup_matrix<float, 8>(0.0f);
            for (short kb = 0; kb < 16; ++kb) {
                simdgroup_float8x8 ka, kb_t;
                simdgroup_load(ka,   K_s + (tr * 8) * D + kb * 8, D, 0, false);
                simdgroup_load(kb_t, K_s + (tc * 8) * D + kb * 8, D, 0, true);
                simdgroup_multiply_accumulate(kk, ka, kb_t, kk);
            }
            simdgroup_store(kk, TP_s + (tr * 8) * C + tc * 8, C, 0, false);
        }
        {
            simdgroup_float8x8 mk0 = make_filled_simdgroup_matrix<float, 8>(0.0f);
            simdgroup_float8x8 mk1 = make_filled_simdgroup_matrix<float, 8>(0.0f);
            FOR_UNROLL (short kb = 0; kb < 16; ++kb) {
                if ((kb & 3) == 0) {
                    simdgroup_barrier(mem_flags::mem_none);
                }
                simdgroup_float8x8 kt0, kt1;
                simdgroup_load(kt0, K_s + 0 * D + kb * 8, D, 0, true);
                simdgroup_load(kt1, K_s + 8 * D + kb * 8, D, 0, true);
                simdgroup_multiply_accumulate(mk0, m_reg[kb], kt0, mk0);
                simdgroup_multiply_accumulate(mk1, m_reg[kb], kt1, mk1);
            }
            simdgroup_store(mk0, UD_sg + 0, C, 0, false);
            simdgroup_store(mk1, UD_sg + 8, C, 0, false);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            // R_sg[r, t] = V[v0_sg+r, t] - MK[r, t] * exp(Gamma_t) — coalesced across r=0..7!
            for (short idx = tiisg; idx < 8 * C; idx += 32) {
                const short r = idx & 7;
                const short t = idx >> 3;
                const float vt = (t < c_len) ? v_base[(t0 + t) * args.ns22 + v0_sg + r] : 0.0f;
                UD_sg[r * C + t] = vt - UD_sg[r * C + t] * eg_s[t];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // ---- [3] Build unit lower-triangular L in TP_s ----
        for (short idx = tiitg; idx < C * C; idx += 128) {
            const short t = idx >> 4;
            const short j = idx & 15;
            if (j < t) {
                TP_s[idx] = b_s[t] * exp(g_s[t] - g_s[j]) * TP_s[idx];
            } else {
                TP_s[idx] = (j == t) ? 1.0f : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // ---- [4] Parallel 8x8 Block Inversion: T_beta = L^{-1} diag(beta) in TP_s (SG0 only, col[8] + 2 MMAs!) ----
        if (sgitg == 0) {
            float col[8];
            const short blk = tiisg >> 3; // 0 -> L00, 1 -> L11
            const short j   = tiisg &  7;
            if (tiisg < 16) {
                const short off = blk * 8;
                FOR_UNROLL (short r = 0; r < 8; ++r) {
                    col[r] = (r == j) ? 1.0f : 0.0f;
                }
                for (short r = j + 1; r < 8; ++r) {
                    float sum = 0.0f;
                    for (short m = j; m < r; ++m) {
                        sum += TP_s[(off + r) * C + (off + m)] * col[m];
                    }
                    col[r] = -sum;
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (tiisg < 16) {
                const short off = blk * 8;
                FOR_UNROLL (short r = 0; r < 8; ++r) {
                    TP_s[(off + r) * C + (off + j)] = col[r];
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            // T10 = -(T11 @ L10) @ T00 in 2 FP32 MMAs
            simdgroup_float8x8 t00, t11, l10;
            simdgroup_load(t00, TP_s + 0 * C + 0, C, 0, false);
            simdgroup_load(t11, TP_s + 8 * C + 8, C, 0, false);
            simdgroup_load(l10, TP_s + 8 * C + 0, C, 0, false);
            simdgroup_float8x8 tmp = make_filled_simdgroup_matrix<float, 8>(0.0f);
            simdgroup_multiply_accumulate(tmp, t11, l10, tmp);
            tmp.thread_elements()[0] = -tmp.thread_elements()[0];
            tmp.thread_elements()[1] = -tmp.thread_elements()[1];
            simdgroup_float8x8 t10 = make_filled_simdgroup_matrix<float, 8>(0.0f);
            simdgroup_multiply_accumulate(t10, tmp, t00, t10);
            simdgroup_store(t10, TP_s + 8 * C + 0, C, 0, false);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            for (short idx = tiisg; idx < C * C; idx += 32) {
                TP_s[idx] *= b_s[idx & 15];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // ---- [5] D_sg[8x16] = R_sg[8x16] @ T_beta^T[16x16] (only 4 MMAs -> keep d0, d1 in regs!) ----
        simdgroup_float8x8 d0 = make_filled_simdgroup_matrix<float, 8>(0.0f);
        simdgroup_float8x8 d1 = make_filled_simdgroup_matrix<float, 8>(0.0f);
        {
            simdgroup_float8x8 r0, r1, tb00, tb10, tb01, tb11;
            simdgroup_load(r0, UD_sg + 0, C, 0, false);
            simdgroup_load(r1, UD_sg + 8, C, 0, false);
            simdgroup_load(tb00, TP_s + 0 * C + 0, C, 0, true);
            simdgroup_load(tb10, TP_s + 0 * C + 8, C, 0, true);
            simdgroup_load(tb01, TP_s + 8 * C + 0, C, 0, true);
            simdgroup_load(tb11, TP_s + 8 * C + 8, C, 0, true);
            simdgroup_multiply_accumulate(d0, r0, tb00, d0);
            simdgroup_multiply_accumulate(d0, r1, tb10, d0);
            simdgroup_multiply_accumulate(d1, r0, tb01, d1);
            simdgroup_multiply_accumulate(d1, r1, tb11, d1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // ---- [6] Fused 2-half Q_half[16x64] pass: compute BOTH Q @ K^T -> TP_s AND M_sg @ Q^T -> UD_sg! ----
        {
            const short tr = sgitg >> 1;
            const short tc = sgitg &  1;
            simdgroup_float8x8 qk = make_filled_simdgroup_matrix<float, 8>(0.0f);
            simdgroup_float8x8 y0 = make_filled_simdgroup_matrix<float, 8>(0.0f);
            simdgroup_float8x8 y1 = make_filled_simdgroup_matrix<float, 8>(0.0f);

            FOR_UNROLL (short half_d = 0; half_d < 2; ++half_d) {
                const short d_off = half_d * 64;
                if (full_c && ((args.ns02 & 1) == 0)) {
                    threadgroup float2 * Q_h2 = (threadgroup float2 *) Q_half;
                    for (short idx = tiitg; idx < C * 32; idx += 128) {
                        const short t  = idx >> 5;
                        const short d2 = idx & 31;
                        Q_h2[idx] = ((device const float2 *) (q_base + (t0 + t) * args.ns02 + d_off))[d2];
                    }
                } else {
                    for (short idx = tiitg; idx < C * 64; idx += 128) {
                        const short t = idx >> 6;
                        const short d = idx & 63;
                        Q_half[idx] = (t < c_len) ? q_base[(t0 + t) * args.ns02 + d_off + d] : 0.0f;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                FOR_UNROLL (short kloc = 0; kloc < 8; ++kloc) {
                    if ((kloc & 3) == 0) {
                        simdgroup_barrier(mem_flags::mem_none);
                    }
                    const short kb = half_d * 8 + kloc;
                    simdgroup_float8x8 qa, kb_t;
                    simdgroup_load(qa,   Q_half + (tr * 8) * 64 + kloc * 8, 64, 0, false);
                    simdgroup_load(kb_t, K_s    + (tc * 8) * D  + kb   * 8, D,  0, true);
                    simdgroup_multiply_accumulate(qk, qa, kb_t, qk);

                    simdgroup_float8x8 qt0, qt1;
                    simdgroup_load(qt0, Q_half + 0 * 64 + kloc * 8, 64, 0, true);
                    simdgroup_load(qt1, Q_half + 8 * 64 + kloc * 8, 64, 0, true);
                    simdgroup_multiply_accumulate(y0, m_reg[kb], qt0, y0);
                    simdgroup_multiply_accumulate(y1, m_reg[kb], qt1, y1);
                }
                if (half_d == 0) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
            simdgroup_store(qk, TP_s + (tr * 8) * C + tc * 8, C, 0, false);

            // Apply per-token exp(Gamma_t) to (M @ Q^T) in SG-private UD_sg
            simdgroup_store(y0, UD_sg + 0, C, 0, false);
            simdgroup_store(y1, UD_sg + 8, C, 0, false);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (short idx = tiisg; idx < 8 * C; idx += 32) {
                UD_sg[idx] *= eg_s[idx & 15];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // ---- [7] Scale TP_s -> P_s AND K_s -> K_decayed simultaneously ----
        const float g_end = g_s[c_len - 1];
        const float dec_m = exp(g_end);
        for (short idx = tiitg; idx < C * C; idx += 128) {
            const short t = idx >> 4;
            const short j = idx & 15;
            TP_s[idx] = (j <= t) ? (exp(g_s[t] - g_s[j]) * TP_s[idx]) : 0.0f;
        }
        for (short idx = tiitg; idx < C * D; idx += 128) {
            const short t = idx >> 7;
            K_s[idx] = (t < c_len) ? (K_s[idx] * exp(g_end - g_s[t])) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // ---- [8] Finish Y_sg = scale * (Y_mq_scaled + D_sg @ P_s^T) -> coalesced dst_attn, then M update ----
        {
            simdgroup_float8x8 y0, y1;
            simdgroup_load(y0, UD_sg + 0, C, 0, false);
            simdgroup_load(y1, UD_sg + 8, C, 0, false);

            // Add D_sg @ P_s^T
            simdgroup_float8x8 p00, p10, p01, p11;
            simdgroup_load(p00, TP_s + 0 * C + 0, C, 0, true);
            simdgroup_load(p10, TP_s + 0 * C + 8, C, 0, true);
            simdgroup_load(p01, TP_s + 8 * C + 0, C, 0, true);
            simdgroup_load(p11, TP_s + 8 * C + 8, C, 0, true);
            simdgroup_multiply_accumulate(y0, d0, p00, y0);
            simdgroup_multiply_accumulate(y0, d1, p10, y0);
            simdgroup_multiply_accumulate(y1, d0, p01, y1);
            simdgroup_multiply_accumulate(y1, d1, p11, y1);

            y0.thread_elements()[0] *= scale;
            y0.thread_elements()[1] *= scale;
            y1.thread_elements()[0] *= scale;
            y1.thread_elements()[1] *= scale;

            simdgroup_store(y0, UD_sg + 0, C, 0, false);
            simdgroup_store(y1, UD_sg + 8, C, 0, false);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            // Coalesced write across r=0..7!
            for (short idx = tiisg; idx < 8 * C; idx += 32) {
                const short r = idx & 7;
                const short t = idx >> 3;
                if (t < c_len) {
                    dst_attn[(t0 + t) * args.ne21 * D + v0_sg + r] = UD_sg[r * C + t];
                }
            }
        }

        // Update M_sg in-place: M_sg = dec_m * M_sg + D_sg @ K_decayed
        FOR_UNROLL (short kb = 0; kb < 16; ++kb) {
            if ((kb & 3) == 0) {
                simdgroup_barrier(mem_flags::mem_none);
            }
            m_reg[kb].thread_elements()[0] *= dec_m;
            m_reg[kb].thread_elements()[1] *= dec_m;
            simdgroup_float8x8 kd0, kd1;
            simdgroup_load(kd0, K_s + 0 * D + kb * 8, D, 0, false);
            simdgroup_load(kd1, K_s + 8 * D + kb * 8, D, 0, false);
            simdgroup_multiply_accumulate(m_reg[kb], d0, kd0, m_reg[kb]);
            simdgroup_multiply_accumulate(m_reg[kb], d1, kd1, m_reg[kb]);
        }
        if (t0 + C < args.ne22) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Write final state M_sg back to state_out (K == 1, !keep guaranteed by dispatcher)
    const uint attn_size = args.ne22 * args.ne21 * D * args.ne23;
    const bool fused = args.nb_out > 0;
    device float * state_out = fused ? (device float *) dst_fuse : (device float *) dst + attn_size;
    FOR_UNROLL (short kb = 0; kb < 16; ++kb) {
        simdgroup_store(m_reg[kb], state_out + state_base + v0_sg * D + kb * 8, D, 0, false);
    }
}

#else
// a simplified version of the above
// no performance improvement, so keep the above version for now

template<typename T, short NSG>
kernel void kernel_gated_delta_net_impl(
        constant ggml_metal_kargs_gated_delta_net & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * g,
        device const char * b,
        device const char * s,
        device       char * dst,
        device       char * dst_fuse,
        uint3 tgpig[[threadgroup_position_in_grid]],
        uint3 tpitg[[thread_position_in_threadgroup]],
        uint3   ntg[[threads_per_threadgroup]])  {
#define S_v FC_gated_delta_net_ne20
#define G   FC_gated_delta_net_ne30

    const uint tx = tpitg.x;
    const uint ty = tpitg.y;

    const uint i23 = tgpig.z; // B
    const uint i21 = tgpig.y; // H
    const uint i20 = tgpig.x*NSG + ty;

    const uint i01 = i21 % args.ne01;
    const uint i11 = i21 % args.ne11;

    const float scale = 1.0f / sqrt((float)S_v);

    device const float * s_ptr = (device const float *) (s) + (i23*args.ne21 + i21)*S_v*S_v + i20;

    float lsf[NSG];

    FOR_UNROLL (short j = 0; j < NSG; j++) {
        const short is = tx*NSG + j;
        lsf[j] = s_ptr[is*S_v];
    }

    thread T * ls = (thread T *) (lsf);

    device float * dst_attn = (device float *) (dst) + (i23*args.ne22*args.ne21 + i21)*S_v + i20;

    device const float * q_ptr = (device const float *) (q + i23*args.nb03 + i01*args.nb01);
    device const float * k_ptr = (device const float *) (k + i23*args.nb13 + i11*args.nb11);
    device const float * v_ptr = (device const float *) (v + i23*args.nb23 + i21*args.nb21);

    device const float * b_ptr  = (device const float *) (b) + (i23*args.ne22*args.ne21 + i21);
    device const float * g_ptr  = (device const float *) (g) + (i23*args.ne22*args.ne21 + i21)*G;

    for (short t = 0; t < args.ne22; t++) {
        device const T * qt_ptr = (device const T *) (q_ptr);
        device const T * kt_ptr = (device const T *) (k_ptr);
        device const T * gt_ptr = (device const T *) (g_ptr);

        if (G == 1) {
            *ls *= exp(g_ptr[0]);
        } else {
            // KDA
            *ls *= exp(gt_ptr[tx]);
        }

        const float s_k = simd_sum(dot(*ls, kt_ptr[tx]));

        const float d = (v_ptr[i20] - s_k)*b_ptr[0];

        *ls += kt_ptr[tx]*d;

        const float y = simd_sum(dot(*ls, qt_ptr[tx]));

        if (tx == 0) {
            *dst_attn = y*scale;
        }

        q_ptr += args.ns02;
        k_ptr += args.ns12;
        v_ptr += args.ns22;

        b_ptr += args.ne21;
        g_ptr += args.ne21*G;

        dst_attn += args.ne21*S_v;
    }

    // when fused with the cache cpy, write the snapshots straight into the cache buffer using
    // the slot stride; otherwise append them after the attn scores (nb_out == 0)
    const bool fused = args.nb_out > 0;
    const device float * state_out = fused ? (device float *)dst_fuse : (device float *)dst + args.ne23*args.ne22*args.ne21*S_v;
    const uint slot_stride = fused ? (uint)args.nb_out : S_v*S_v;

    device float * dst_state  = (device float *)state_out + (i23*args.ne21 + i21)*slot_stride + i20;
    device T     * dstt_state = (device T     *) (dst_state);

    FOR_UNROLL (short j = 0; j < NSG; j++) {
        const short is = tx*NSG + j;
        dst_state[is*S_v] = lsf[j];
    }

#undef S_v
#undef G
}

typedef decltype(kernel_gated_delta_net_impl<float4, 4>) kernel_gated_delta_net_t;

template [[host_name("kernel_gated_delta_net_f32_1")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<float,  1>;
template [[host_name("kernel_gated_delta_net_f32_2")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<float2, 2>;
template [[host_name("kernel_gated_delta_net_f32_4")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<float4, 4>;
#endif
