#include "common.h"
#include "dequantize.h"

constant short FC_mul_mv_mma_nsg  [[function_constant(FC_MUL_MV_MMA + 0)]];
constant short FC_mul_mv_mma_ne12 [[function_constant(FC_MUL_MV_MMA + 1)]];
constant short FC_mul_mv_mma_r2   [[function_constant(FC_MUL_MV_MMA + 2)]];
constant short FC_mul_mv_mma_r3   [[function_constant(FC_MUL_MV_MMA + 3)]];
constant int   FC_mul_mv_mma_ne00 [[function_constant(FC_MUL_MV_MMA + 4)]];
constant bool  FC_mul_mv_mma_add  [[function_constant(FC_MUL_MV_MMA + 5)]];

// a lane of a few-row MMA tile: A fragment row fm, B fragment columns fn and fn + 1
struct mul_mv_mma_tile {
    short    fm;
    short    fn;
    int      i01;
    int      i11;
    int      i1m;
    uint64_t offset0;
    uint64_t offset1;
};

// the A fragment row and the first B fragment column that lane l holds in an 8x8 simdgroup matrix
inline short mul_mv_mma_lane_fm(ushort l) { return ((l/4) & 4) + ((l/2) % 4); }
inline short mul_mv_mma_lane_fn(ushort l) { return ((l/4) & 2)*2 + (l % 2)*2; }

template<short NT, short RT>
inline mul_mv_mma_tile mul_mv_mma_tile_init(constant ggml_metal_kargs_mul_mv_ext & args, uint3 tgpig, ushort tiisg) {
    mul_mv_mma_tile tile;
    tile.fm  = mul_mv_mma_lane_fm(tiisg);
    tile.fn  = mul_mv_mma_lane_fn(tiisg);
    tile.i01 = tgpig.x*(8*NT);
    tile.i11 = tgpig.y*(8*RT);
    tile.i1m = tgpig.z;

    const int i12 = tile.i1m%FC_mul_mv_mma_ne12;
    const int i13 = tile.i1m/FC_mul_mv_mma_ne12;

    tile.offset0 = (i12/FC_mul_mv_mma_r2)*args.nb02 + (i13/FC_mul_mv_mma_r3)*args.nb03;
    tile.offset1 = i12*args.nb12 + i13*args.nb13;

    return tile;
}

// the src0 row of A fragment row fm in 8-row tile t, clamped to the last row
inline device const char * mul_mv_mma_src0_row(
        thread const mul_mv_mma_tile & tile, constant ggml_metal_kargs_mul_mv_ext & args, device const char * src0, short t) {
    const int r = min(tile.i01 + 8*t + tile.fm, args.ne01 - 1);
    return src0 + tile.offset0 + (uint64_t) r*args.nb01;
}

// the src1 row of B fragment column fn + e in 8-row tile rt, clamped to the last row
inline device const float * mul_mv_mma_src1_row(
        thread const mul_mv_mma_tile & tile, constant ggml_metal_kargs_mul_mv_ext & args, device const char * src1, short rt, short e) {
    const int r = min(tile.i11 + 8*rt + tile.fn + e, args.ne11 - 1);
    return (device const float *) (src1 + tile.offset1 + (uint64_t) r*args.nb11);
}

constexpr constant static ushort mma_f16_1024_bits = 0x6400;
constexpr constant static half   mma_f16_1024      = 1024.0h;

// the halves 1024 + q for integers q < 1024: exact normal values, unlike the subnormal q*2^-24 that Metal may flush to zero
inline half2 mul_mv_mma_1024_plus(ushort2 q) {
    return as_type<half2>(q | mma_f16_1024_bits);
}

// adds up the K slices of the NSG simdgroups for an 8*NT x 8*RT output tile and writes it, plus the residual in src2 if FC_mul_mv_mma_add
template<short NT, short RT>
inline void mul_mv_mma_store(
        thread float (&acc)[RT][NT][2],
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src2,
        device char * dst,
        threadgroup char * shmem,
        thread const mul_mv_mma_tile & tile, ushort tiisg, ushort sgitg) {
    const short NSG = FC_mul_mv_mma_nsg;

    device       float * dst_f32 = (device       float *) dst  + (uint64_t) tile.i1m*args.ne0*args.ne1;
    device const float * res_f32 = (device const float *) src2 + (uint64_t) tile.i1m*args.ne0*args.ne1;

    if (NSG == 1) {
        FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
            const int r1_0 = tile.i11 + 8*rt + tile.fn;
            const int r1_1 = r1_0 + 1;
            FOR_UNROLL (short t = 0; t < NT; ++t) {
                const int r0 = tile.i01 + 8*t + tile.fm;
                if (r0 < args.ne01) {
                    if (r1_0 < args.ne11) {
                        const uint64_t i0 = (uint64_t) r1_0*args.ne0 + r0;
                        dst_f32[i0] = FC_mul_mv_mma_add ? acc[rt][t][0] + res_f32[i0] : acc[rt][t][0];
                    }
                    if (r1_1 < args.ne11) {
                        const uint64_t i1 = (uint64_t) r1_1*args.ne0 + r0;
                        dst_f32[i1] = FC_mul_mv_mma_add ? acc[rt][t][1] + res_f32[i1] : acc[rt][t][1];
                    }
                }
            }
        }
        return;
    }

    threadgroup float * red = (threadgroup float *) shmem;

    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
        FOR_UNROLL (short t = 0; t < NT; ++t) {
            red[((sgitg*RT + rt)*NT + t)*64 + 2*tiisg + 0] = acc[rt][t][0];
            red[((sgitg*RT + rt)*NT + t)*64 + 2*tiisg + 1] = acc[rt][t][1];
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr short row_span = 8*NT;
    for (short idx = sgitg*32 + tiisg; idx < RT*NT*64; idx += NSG*32) {
        const short tok_loc = idx / row_span;
        const short r_loc   = idx % row_span;
        const short rt      = tok_loc >> 3;
        const short tk      = tok_loc & 7;
        const short t       = r_loc >> 3;
        const short fm      = r_loc & 7;
        const short l       = ((fm & 4) << 2) | ((tk & 4) << 1) | ((fm & 3) << 1) | ((tk >> 1) & 1);
        const short e       = tk & 1;
        const short r_off   = (rt*NT + t)*64 + 2*l + e;

        float sum = 0.0f;
        for (short sg = 0; sg < NSG; ++sg) {
            sum += red[sg*(RT*NT*64) + r_off];
        }

        const int r0 = tile.i01 + r_loc;
        const int r1 = tile.i11 + tok_loc;

        if (r0 < args.ne01 && r1 < args.ne11) {
            const uint64_t i = (uint64_t) r1*args.ne0 + r0;
            dst_f32[i] = FC_mul_mv_mma_add ? sum + res_f32[i] : sum;
        }
    }
}

// the per-type parts of kernel_mul_mv_mma_blk for 32-weight blocks. a src1 block splits into halves b0 and b1,
// and MMA step s uses half b1 when b1_step(s) and the .y value of a pair when y_step(s)
// q4_0: A lane (m, j) holds qs ushorts j and j + 1 (j even); a high nibble stays in place as 16*q, so b1 is divided by 16.
// B lane k = fm holds src1 values 2*k, 2*k + 1 (b0, low nibbles) and 2*k + 16, 2*k + 17 (b1, high nibbles) of a block
struct mul_mv_mma_q4_0 {
    typedef block_q4_0 block;
    typedef ushort2    quants;

    // weights per block, and the float2 offset of b1 in a src1 block
    enum { qk = QK4_0, b1 = QK4_0/4 };

    static short a_off(short fn) { return 1 + fn; }
    static short b_off(short fm) { return 2*fm; }

    static quants load(device const ushort * qs) { return ushort2(qs[0], qs[1]); }
    static quants prep(quants q) { return q; }
    static float2 prep_b1(float2 v) {
        constexpr float hi_scale = 1.0f/16;
        return v*hi_scale;
    }

    static bool b1_step(short s) { return s % 2 != 0; }
    static bool y_step (short s) { return s >= 2; }

    static half2 frag(quants q, short s) {
        constexpr ushort lo_mask = 0x000F;
        constexpr ushort hi_mask = 0x00F0;
        constexpr half   lo_zero = 8.0h;
        constexpr half   hi_zero = 16*lo_zero;

        const ushort2 qq = s < 2 ? q : q >> 8;
        return s % 2 == 0 ? mul_mv_mma_1024_plus(qq & lo_mask) - (mma_f16_1024 + lo_zero) : mul_mv_mma_1024_plus(qq & hi_mask) - (mma_f16_1024 + hi_zero);
    }
};

// q8_0: A lane (m, j) holds qs bytes 4*j .. 4*j + 7 (j even); flipping the sign bit of a quant byte gives the unsigned q + 128.
// B lane k = fm holds src1 values b, b + 1 (b0) and b + 4, b + 5 (b1) of a block, b = 8*(k/2) + 2*(k%2)
struct mul_mv_mma_q8_0 {
    typedef block_q8_0 block;
    typedef ushort4    quants;

    // weights per block, and the float2 offset of b1 in a src1 block
    enum { qk = QK8_0, b1 = 2 };

    static short a_off(short fn) { return 1 + 2*fn; }
    static short b_off(short fm) { return 8*(fm/2) + 2*(fm%2); }

    static quants load(device const ushort * qs) { return ushort4(*(device const packed_ushort4 *) qs); }
    static quants prep(quants q) {
        constexpr ushort sign_bits = 0x8080;
        return q ^ ushort4(sign_bits);
    }
    static float2 prep_b1(float2 v) { return v; }

    static bool b1_step(short s) { return s >= 2; }
    static bool y_step (short s) { return s % 2 != 0; }

    static half2 frag(quants q, short s) {
        constexpr ushort byte_mask = 0x00FF;
        constexpr half   q_bias    = mma_f16_1024 + 128.0h;

        const ushort2 w  = s < 2 ? q.xy : q.zw;
        const ushort2 qq = s % 2 == 0 ? w : w >> 8;
        return mul_mv_mma_1024_plus(qq & byte_mask) - q_bias;
    }
};

template<typename Q, short NT>
inline void load_mma_blk_a(device const ushort * const x[NT], int off, short fn, thread typename Q::quants * q, thread float * d) {
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        device const ushort * qs = x[t] + off;
        q[t] = Q::load(qs);
        d[t] = as_type<half>(*(qs - Q::a_off(fn)));
    }
}

template<typename Q, short RT>
inline void load_mma_blk_b(device const float2 * const y[RT][2], int ib, thread float2 (*b0)[2], thread float2 (*b1)[2]) {
    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
        FOR_UNROLL (short e = 0; e < 2; ++e) {
            b0[rt][e] = y[rt][e][ib*(Q::qk/2)];
            b1[rt][e] = y[rt][e][ib*(Q::qk/2) + Q::b1];
        }
    }
}

// few-row mat-mat (2..16 src1 rows) on 8x8 simdgroup matrices for 32-weight block types: a threadgroup reads each weight once
// for 8*NT src0 rows x 8*RT src1 rows, and its NSG simdgroups split K
template<short NT, short RT, typename Q>
kernel void kernel_mul_mv_mma_blk(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        device const char * src2,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG = FC_mul_mv_mma_nsg;

    const mul_mv_mma_tile tile = mul_mv_mma_tile_init<NT, RT>(args, tgpig, tiisg);

    device const ushort * x[NT];
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        x[t] = (device const ushort *) mul_mv_mma_src0_row(tile, args, src0, t) + Q::a_off(tile.fn);
    }

    device const float2 * y[RT][2];
    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
        FOR_UNROLL (short e = 0; e < 2; ++e) {
            y[rt][e] = (device const float2 *) (mul_mv_mma_src1_row(tile, args, src1, rt, e) + Q::b_off(tile.fm));
        }
    }

    float acc[RT][NT][2] = {};

    const int nb = FC_mul_mv_mma_ne00/Q::qk;

    // a block is d, then the quants
    constexpr short us_blk = sizeof(typename Q::block)/2;

    typename Q::quants q[NT];
    float  d[NT];
    float2 b0[RT][2];
    float2 b1[RT][2];

    const int ib0 = min((int) sgitg, nb - 1);
    load_mma_blk_a<Q, NT>(x, ib0*us_blk, tile.fn, q, d);
    load_mma_blk_b<Q, RT>(y, ib0, b0, b1);

    for (int ib = sgitg; ib < nb; ib += NSG) {
        typename Q::quants qc[NT];
        float  dc[NT];
        float2 b0c[RT][2];
        float2 b1c[RT][2];

        FOR_UNROLL (short t = 0; t < NT; ++t) {
            qc[t] = Q::prep(q[t]);
            dc[t] = d[t];
        }
        FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
            FOR_UNROLL (short e = 0; e < 2; ++e) {
                b0c[rt][e] = b0[rt][e];
                b1c[rt][e] = Q::prep_b1(b1[rt][e]);
            }
        }

        const int ibn = min(ib + NSG, nb - 1);
        load_mma_blk_a<Q, NT>(x, ibn*us_blk, tile.fn, q, d);
        load_mma_blk_b<Q, RT>(y, ibn, b0, b1);

        simdgroup_float8x8 mp[RT][NT];
        FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
            FOR_UNROLL (short t = 0; t < NT; ++t) {
                mp[rt][t] = make_filled_simdgroup_matrix<float, 8>(0.0f);
            }
        }

        FOR_UNROLL (short s = 0; s < 4; ++s) {
            simdgroup_float8x8 mb[RT];
            FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                const float2 v0 = Q::b1_step(s) ? b1c[rt][0] : b0c[rt][0];
                const float2 v1 = Q::b1_step(s) ? b1c[rt][1] : b0c[rt][1];
                mb[rt].thread_elements()[0] = Q::y_step(s) ? v0.y : v0.x;
                mb[rt].thread_elements()[1] = Q::y_step(s) ? v1.y : v1.x;
            }

            FOR_UNROLL (short t = 0; t < NT; ++t) {
                const half2 h = Q::frag(qc[t], s);

                simdgroup_half8x8 ma;
                ma.thread_elements()[0] = h.x;
                ma.thread_elements()[1] = h.y;

                FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                    simdgroup_multiply_accumulate(mp[rt][t], ma, mb[rt], mp[rt][t]);
                }
            }
        }

        FOR_UNROLL (short t = 0; t < NT; ++t) {
            FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                acc[rt][t][0] = fma(dc[t], mp[rt][t].thread_elements()[0], acc[rt][t][0]);
                acc[rt][t][1] = fma(dc[t], mp[rt][t].thread_elements()[1], acc[rt][t][1]);
            }
        }
    }

    mul_mv_mma_store<NT, RT>(acc, args, src2, dst, shmem, tile, tiisg, sgitg);
}


// f8_e4m3: 32 weights per block, no scale. a lane (m, j) holds bytes 4*j .. 4*j + 7
// (j even); each byte is looked up in a 256-entry half table staged in threadgroup memory.
struct mul_mv_mma_f8_e4m3 {
    typedef block_f8_e4m3 block;
    typedef ushort4       quants;

    enum { qk = 32, b1 = 2 };

    static short a_off(short fn) { return 2*fn; }
    static short b_off(short fm) { return 8*(fm/2) + 2*(fm%2); }

    static quants load(device const ushort * qs) { return ushort4(*(device const packed_ushort4 *) qs); }
    static quants prep(quants q) { return q; }
    static float2 prep_b1(float2 v) { return v; }

    static bool b1_step(short s) { return s >= 2; }
    static bool y_step (short s) { return s % 2 != 0; }

    static half2 frag(quants q, short s, threadgroup const half * lut) {
        const ushort2 w  = s < 2 ? q.xy : q.zw;
        const ushort2 qq = s % 2 == 0 ? w : w >> 8;
        return half2(lut[qq.x & 0xFF], lut[qq.y & 0xFF]);
    }
};

template<short NT, short RT>
kernel void kernel_mul_mv_mma_f8(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        device const char * src2,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    using Q = mul_mv_mma_f8_e4m3;

    const short NSG = FC_mul_mv_mma_nsg;

    const mul_mv_mma_tile tile = mul_mv_mma_tile_init<NT, RT>(args, tgpig, tiisg);

    threadgroup half * lut = (threadgroup half *)(shmem + NSG*NT*RT*64*sizeof(float));
    for (int i = sgitg*32 + tiisg; i < 256; i += NSG*32) {
        lut[i] = (half) f8_e4m3_to_fp32(i);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const ushort * x[NT];
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        x[t] = (device const ushort *) mul_mv_mma_src0_row(tile, args, src0, t) + Q::a_off(tile.fn);
    }

    device const float2 * y[RT][2];
    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
        FOR_UNROLL (short e = 0; e < 2; ++e) {
            y[rt][e] = (device const float2 *) (mul_mv_mma_src1_row(tile, args, src1, rt, e) + Q::b_off(tile.fm));
        }
    }

    float acc[RT][NT][2] = {};

    const int nb = FC_mul_mv_mma_ne00/Q::qk;
    constexpr short us_blk = sizeof(block_f8_e4m3)/2;

    Q::quants q[NT];
    float2 b0[RT][2];
    float2 b1[RT][2];

    const int ib0 = min((int) sgitg, nb - 1);
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        device const ushort * qs = x[t] + ib0*us_blk;
        q[t] = Q::load(qs);
    }
    load_mma_blk_b<Q, RT>(y, ib0, b0, b1);

    for (int ib = sgitg; ib < nb; ib += NSG) {
        Q::quants qc[NT];
        float2 b0c[RT][2];
        float2 b1c[RT][2];

        FOR_UNROLL (short t = 0; t < NT; ++t) {
            qc[t] = Q::prep(q[t]);
        }
        FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
            FOR_UNROLL (short e = 0; e < 2; ++e) {
                b0c[rt][e] = b0[rt][e];
                b1c[rt][e] = Q::prep_b1(b1[rt][e]);
            }
        }

        const int ibn = min(ib + NSG, nb - 1);
        FOR_UNROLL (short t = 0; t < NT; ++t) {
            device const ushort * qs = x[t] + ibn*us_blk;
            q[t] = Q::load(qs);
        }
        load_mma_blk_b<Q, RT>(y, ibn, b0, b1);

        simdgroup_float8x8 mp[RT][NT];
        FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
            FOR_UNROLL (short t = 0; t < NT; ++t) {
                mp[rt][t] = make_filled_simdgroup_matrix<float, 8>(0.0f);
            }
        }

        FOR_UNROLL (short s = 0; s < 4; ++s) {
            simdgroup_float8x8 mb[RT];
            FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                const float2 v0 = Q::b1_step(s) ? b1c[rt][0] : b0c[rt][0];
                const float2 v1 = Q::b1_step(s) ? b1c[rt][1] : b0c[rt][1];
                mb[rt].thread_elements()[0] = Q::y_step(s) ? v0.y : v0.x;
                mb[rt].thread_elements()[1] = Q::y_step(s) ? v1.y : v1.x;
            }

            FOR_UNROLL (short t = 0; t < NT; ++t) {
                const half2 h = Q::frag(qc[t], s, lut);

                simdgroup_half8x8 ma;
                ma.thread_elements()[0] = h.x;
                ma.thread_elements()[1] = h.y;

                FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                    simdgroup_multiply_accumulate(mp[rt][t], ma, mb[rt], mp[rt][t]);
                }
            }
        }

        FOR_UNROLL (short t = 0; t < NT; ++t) {
            FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                acc[rt][t][0] += mp[rt][t].thread_elements()[0];
                acc[rt][t][1] += mp[rt][t].thread_elements()[1];
            }
        }
    }

    mul_mv_mma_store<NT, RT>(acc, args, src2, dst, shmem, tile, tiisg, sgitg);
}

typedef decltype(kernel_mul_mv_mma_f8<4, 1>) mul_mv_mma_f8_t;

template [[host_name("kernel_mul_mv_mma_f8_e4m3_f32_nt1_rt1")]] kernel mul_mv_mma_f8_t kernel_mul_mv_mma_f8<1, 1>;
template [[host_name("kernel_mul_mv_mma_f8_e4m3_f32_nt2_rt1")]] kernel mul_mv_mma_f8_t kernel_mul_mv_mma_f8<2, 1>;
template [[host_name("kernel_mul_mv_mma_f8_e4m3_f32_nt4_rt1")]] kernel mul_mv_mma_f8_t kernel_mul_mv_mma_f8<4, 1>;
template [[host_name("kernel_mul_mv_mma_f8_e4m3_f32_nt1_rt2")]] kernel mul_mv_mma_f8_t kernel_mul_mv_mma_f8<1, 2>;
template [[host_name("kernel_mul_mv_mma_f8_e4m3_f32_nt2_rt2")]] kernel mul_mv_mma_f8_t kernel_mul_mv_mma_f8<2, 2>;
template [[host_name("kernel_mul_mv_mma_f8_e4m3_f32_nt4_rt2")]] kernel mul_mv_mma_f8_t kernel_mul_mv_mma_f8<4, 2>;

typedef decltype(kernel_mul_mv_mma_blk<4, 1, mul_mv_mma_q4_0>) mul_mv_mma_t;

template [[host_name("kernel_mul_mv_mma_q4_0_f32_nt1_rt1")]] kernel mul_mv_mma_t kernel_mul_mv_mma_blk<1, 1, mul_mv_mma_q4_0>;
template [[host_name("kernel_mul_mv_mma_q4_0_f32_nt2_rt1")]] kernel mul_mv_mma_t kernel_mul_mv_mma_blk<2, 1, mul_mv_mma_q4_0>;
template [[host_name("kernel_mul_mv_mma_q4_0_f32_nt4_rt1")]] kernel mul_mv_mma_t kernel_mul_mv_mma_blk<4, 1, mul_mv_mma_q4_0>;
template [[host_name("kernel_mul_mv_mma_q4_0_f32_nt1_rt2")]] kernel mul_mv_mma_t kernel_mul_mv_mma_blk<1, 2, mul_mv_mma_q4_0>;
template [[host_name("kernel_mul_mv_mma_q4_0_f32_nt2_rt2")]] kernel mul_mv_mma_t kernel_mul_mv_mma_blk<2, 2, mul_mv_mma_q4_0>;
template [[host_name("kernel_mul_mv_mma_q4_0_f32_nt4_rt2")]] kernel mul_mv_mma_t kernel_mul_mv_mma_blk<4, 2, mul_mv_mma_q4_0>;

template [[host_name("kernel_mul_mv_mma_q8_0_f32_nt1_rt1")]] kernel mul_mv_mma_t kernel_mul_mv_mma_blk<1, 1, mul_mv_mma_q8_0>;
template [[host_name("kernel_mul_mv_mma_q8_0_f32_nt2_rt1")]] kernel mul_mv_mma_t kernel_mul_mv_mma_blk<2, 1, mul_mv_mma_q8_0>;
template [[host_name("kernel_mul_mv_mma_q8_0_f32_nt4_rt1")]] kernel mul_mv_mma_t kernel_mul_mv_mma_blk<4, 1, mul_mv_mma_q8_0>;

// q5_K scale and min of sub-block j from the 12 packed bytes, held as 3 words
inline float2 mul_mv_mma_q5_K_scale_min(thread const uint * w, short j) {
    if (j < 4) {
        return float2((w[0] >> 8*j) & 63, (w[1] >> 8*j) & 63);
    }
    const short k = 8*(j - 4);
    return float2(((w[2] >> k) & 0xF) | (((w[0] >> (k + 6)) & 3) << 4), ((w[2] >> (k + 4)) & 0xF) | (((w[1] >> (k + 6)) & 3) << 4));
}

// the A fragments of one qs/qh word: lo holds the 5-bit quants q of the low-nibble sub-block of a pair, hi holds 16*q of the high-nibble sub-block.
// step e0 takes bytes 0 and 2 of the word, step e1 takes bytes 1 and 3; hs holds the qh bits of the pair.
inline void mul_mv_mma_q5_K_frags(uint q, uint hs, thread half2 * lo, thread half2 * hi) {
    const ushort2 qw = as_type<ushort2>(q);
    const ushort2 hw = as_type<ushort2>(hs);

    lo[0] = mul_mv_mma_1024_plus((qw        & 0x000F) | ((hw << 4) & 0x0010)) - mma_f16_1024;
    lo[1] = mul_mv_mma_1024_plus(((qw >> 8) & 0x000F) | ((hw >> 4) & 0x0010)) - mma_f16_1024;
    hi[0] = mul_mv_mma_1024_plus((qw        & 0x00F0) | ((hw << 7) & 0x0100)) - mma_f16_1024;
    hi[1] = mul_mv_mma_1024_plus(((qw >> 8) & 0x00F0) | ((hw >> 1) & 0x0100)) - mma_f16_1024;
}

struct mul_mv_mma_q5_K_a {
    uint2 q;
    uint2 h;
    uint  sc[3];
    uint  dm;
};

template<short NT>
inline void load_q5_K_mma_a(device const block_q5_K * const x[NT], int ip, short fn, thread mul_mv_mma_q5_K_a * a) {
    constexpr short pairs = QK_K/64;

    FOR_UNROLL (short t = 0; t < NT; ++t) {
        device const block_q5_K * xb = x[t] + ip/pairs;
        device const uint * sp = (device const uint *) xb->scales;

        a[t].q     = *((device const uint2 *) (xb->qs + 32*(ip%pairs)) + fn/2);
        a[t].h     = *((device const uint2 *) xb->qh + fn/2);
        a[t].sc[0] = sp[0];
        a[t].sc[1] = sp[1];
        a[t].sc[2] = sp[2];
        a[t].dm    = *((device const uint *) xb);
    }
}

// xs[rt][e][h]: src1 values of sub-block h of the pair, for the steps (b, b + 1) and (b + 4, b + 5)
template<short RT>
inline void load_q5_K_mma_b(device const float2 * const y[RT][2], int ip, thread float2 (*xs)[2][2][2]) {
    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
        FOR_UNROLL (short e = 0; e < 2; ++e) {
            FOR_UNROLL (short h = 0; h < 2; ++h) {
                xs[rt][e][h][0] = y[rt][e][ip*32 + h*16 + 0];
                xs[rt][e][h][1] = y[rt][e][ip*32 + h*16 + 2];
            }
        }
    }
}

// few-row mat-mat for q5_K over pairs of 32-weight sub-blocks, laid out like mul_mv_mma_q4_0: A lane (m, j) holds qs and qh bytes 4*j .. 4*j + 7 of a pair (j even).
// the 1/16 of the in-place high nibbles and the sub-block scales go into the accumulation; the mins are removed with the src1 sums.
template<short NT, short RT>
kernel void kernel_mul_mv_mma_q5_K_f32(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        device const char * src2,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG = FC_mul_mv_mma_nsg;

    constexpr float hi_scale = 1.0f/16;
    constexpr short pairs    = QK_K/64;

    const mul_mv_mma_tile tile = mul_mv_mma_tile_init<NT, RT>(args, tgpig, tiisg);

    device const block_q5_K * x[NT];
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        x[t] = (device const block_q5_K *) mul_mv_mma_src0_row(tile, args, src0, t);
    }

    // B lane k = fm holds src1 values b, b + 1, b + 4, b + 5 of each sub-block, b = 8*(k/2) + 2*(k%2)
    device const float2 * y[RT][2];
    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
        FOR_UNROLL (short e = 0; e < 2; ++e) {
            y[rt][e] = (device const float2 *) (mul_mv_mma_src1_row(tile, args, src1, rt, e) + 8*(tile.fm/2) + 2*(tile.fm%2));
        }
    }

    float acc[RT][NT][2] = {};

    const int np = FC_mul_mv_mma_ne00/64;

    mul_mv_mma_q5_K_a an[NT];
    float2 xn[RT][2][2][2];

    const int ip0 = min((int) sgitg, np - 1);
    load_q5_K_mma_a<NT>(x, ip0, tile.fn, an);
    load_q5_K_mma_b<RT>(y, ip0, xn);

    for (int ip = sgitg; ip < np; ip += NSG) {
        const short p = ip%pairs;

        mul_mv_mma_q5_K_a ac[NT];
        float2 xs[RT][2][2][2];
        FOR_UNROLL (short t = 0; t < NT; ++t) {
            ac[t] = an[t];
        }
        FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
            FOR_UNROLL (short e = 0; e < 2; ++e) {
                FOR_UNROLL (short h = 0; h < 2; ++h) {
                    xs[rt][e][h][0] = xn[rt][e][h][0];
                    xs[rt][e][h][1] = xn[rt][e][h][1];
                }
            }
        }

        const int ipn = min(ip + NSG, np - 1);
        load_q5_K_mma_a<NT>(x, ipn, tile.fn, an);
        load_q5_K_mma_b<RT>(y, ipn, xn);

        float c[RT][2][2];
        FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
            FOR_UNROLL (short e = 0; e < 2; ++e) {
                FOR_UNROLL (short h = 0; h < 2; ++h) {
                    float u = xs[rt][e][h][0].x + xs[rt][e][h][0].y + xs[rt][e][h][1].x + xs[rt][e][h][1].y;
                    u += simd_shuffle_xor(u, 2);
                    u += simd_shuffle_xor(u, 4);
                    u += simd_shuffle_xor(u, 16);
                    c[rt][e][h] = u;
                }
            }
        }

        FOR_UNROLL (short t = 0; t < NT; ++t) {
            const float2 dm  = float2(as_type<half2>(ac[t].dm));
            const float2 sm0 = mul_mv_mma_q5_K_scale_min(ac[t].sc, 2*p + 0);
            const float2 sm1 = mul_mv_mma_q5_K_scale_min(ac[t].sc, 2*p + 1);

            half2 a[2][2][2];
            mul_mv_mma_q5_K_frags(ac[t].q.x, ac[t].h.x >> 2*p, a[0][0], a[1][0]);
            mul_mv_mma_q5_K_frags(ac[t].q.y, ac[t].h.y >> 2*p, a[0][1], a[1][1]);

            FOR_UNROLL (short hh = 0; hh < 2; ++hh) {
                simdgroup_float8x8 mp[RT];
                FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                    mp[rt] = make_filled_simdgroup_matrix<float, 8>(0.0f);
                }

                FOR_UNROLL (short s = 0; s < 4; ++s) {
                    simdgroup_half8x8 ma;
                    ma.thread_elements()[0] = a[hh][s/2][s%2].x;
                    ma.thread_elements()[1] = a[hh][s/2][s%2].y;

                    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                        simdgroup_float8x8 mb;
                        mb.thread_elements()[0] = s % 2 == 0 ? xs[rt][0][hh][s/2].x : xs[rt][0][hh][s/2].y;
                        mb.thread_elements()[1] = s % 2 == 0 ? xs[rt][1][hh][s/2].x : xs[rt][1][hh][s/2].y;

                        simdgroup_multiply_accumulate(mp[rt], ma, mb, mp[rt]);
                    }
                }

                const float2 smh = hh == 0 ? sm0 : sm1;
                const float  dsc = dm.x*smh.x*(hh == 0 ? 1.0f : hi_scale);
                const float  dmn = dm.y*smh.y;

                FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                    acc[rt][t][0] = fma(dsc, mp[rt].thread_elements()[0], fma(-dmn, c[rt][0][hh], acc[rt][t][0]));
                    acc[rt][t][1] = fma(dsc, mp[rt].thread_elements()[1], fma(-dmn, c[rt][1][hh], acc[rt][t][1]));
                }
            }
        }
    }

    mul_mv_mma_store<NT, RT>(acc, args, src2, dst, shmem, tile, tiisg, sgitg);
}

template [[host_name("kernel_mul_mv_mma_q5_K_f32_nt1_rt1")]] kernel mul_mv_mma_t kernel_mul_mv_mma_q5_K_f32<1, 1>;
template [[host_name("kernel_mul_mv_mma_q5_K_f32_nt2_rt1")]] kernel mul_mv_mma_t kernel_mul_mv_mma_q5_K_f32<2, 1>;
template [[host_name("kernel_mul_mv_mma_q5_K_f32_nt4_rt1")]] kernel mul_mv_mma_t kernel_mul_mv_mma_q5_K_f32<4, 1>;
template [[host_name("kernel_mul_mv_mma_q5_K_f32_nt1_rt2")]] kernel mul_mv_mma_t kernel_mul_mv_mma_q5_K_f32<1, 2>;
template [[host_name("kernel_mul_mv_mma_q5_K_f32_nt2_rt2")]] kernel mul_mv_mma_t kernel_mul_mv_mma_q5_K_f32<2, 2>;
template [[host_name("kernel_mul_mv_mma_q5_K_f32_nt4_rt2")]] kernel mul_mv_mma_t kernel_mul_mv_mma_q5_K_f32<4, 2>;

// few-row mat-mat for q4_K: identical sub-block structure to q5_K without the qh high-bit array,
// using hardware simdgroup_half8x8 x simdgroup_float8x8 MMA instead of F32 dequantize fallback.
inline void mul_mv_mma_q4_K_frags(uint q, thread half2 * lo, thread half2 * hi) {
    const ushort2 qw = as_type<ushort2>(q);

    lo[0] = mul_mv_mma_1024_plus(qw        & 0x000F) - mma_f16_1024;
    lo[1] = mul_mv_mma_1024_plus((qw >> 8) & 0x000F) - mma_f16_1024;
    hi[0] = mul_mv_mma_1024_plus(qw        & 0x00F0) - mma_f16_1024;
    hi[1] = mul_mv_mma_1024_plus((qw >> 8) & 0x00F0) - mma_f16_1024;
}

struct mul_mv_mma_q4_K_a {
    uint2 q;
    uint  sc[3];
    uint  dm;
};

template<short NT>
inline void load_q4_K_mma_a(device const block_q4_K * const x[NT], int ip, short fn, thread mul_mv_mma_q4_K_a * a) {
    constexpr short pairs = QK_K/64;

    FOR_UNROLL (short t = 0; t < NT; ++t) {
        device const block_q4_K * xb = x[t] + ip/pairs;
        device const uint * sp = (device const uint *) xb->scales;

        a[t].q     = *((device const uint2 *) (xb->qs + 32*(ip%pairs)) + fn/2);
        a[t].sc[0] = sp[0];
        a[t].sc[1] = sp[1];
        a[t].sc[2] = sp[2];
        a[t].dm    = *((device const uint *) xb);
    }
}

template<short NT, short RT>
kernel void kernel_mul_mv_mma_q4_K_f32(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        device const char * src2,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG = FC_mul_mv_mma_nsg;

    constexpr float hi_scale = 1.0f/16;
    constexpr short pairs    = QK_K/64;

    const mul_mv_mma_tile tile = mul_mv_mma_tile_init<NT, RT>(args, tgpig, tiisg);

    device const block_q4_K * x[NT];
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        x[t] = (device const block_q4_K *) mul_mv_mma_src0_row(tile, args, src0, t);
    }

    device const float2 * y[RT][2];
    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
        FOR_UNROLL (short e = 0; e < 2; ++e) {
            y[rt][e] = (device const float2 *) (mul_mv_mma_src1_row(tile, args, src1, rt, e) + 8*(tile.fm/2) + 2*(tile.fm%2));
        }
    }

    float acc[RT][NT][2] = {};

    const int np = FC_mul_mv_mma_ne00/64;

    mul_mv_mma_q4_K_a an[NT];
    float2 xn[RT][2][2][2];

    const int ip0 = min((int) sgitg, np - 1);
    load_q4_K_mma_a<NT>(x, ip0, tile.fn, an);
    load_q5_K_mma_b<RT>(y, ip0, xn);

    for (int ip = sgitg; ip < np; ip += NSG) {
        const short p = ip%pairs;

        mul_mv_mma_q4_K_a ac[NT];
        float2 xs[RT][2][2][2];
        FOR_UNROLL (short t = 0; t < NT; ++t) {
            ac[t] = an[t];
        }
        FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
            FOR_UNROLL (short e = 0; e < 2; ++e) {
                FOR_UNROLL (short h = 0; h < 2; ++h) {
                    xs[rt][e][h][0] = xn[rt][e][h][0];
                    xs[rt][e][h][1] = xn[rt][e][h][1];
                }
            }
        }

        const int ipn = min(ip + NSG, np - 1);
        load_q4_K_mma_a<NT>(x, ipn, tile.fn, an);
        load_q5_K_mma_b<RT>(y, ipn, xn);

        float c[RT][2][2];
        FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
            FOR_UNROLL (short e = 0; e < 2; ++e) {
                FOR_UNROLL (short h = 0; h < 2; ++h) {
                    float u = xs[rt][e][h][0].x + xs[rt][e][h][0].y + xs[rt][e][h][1].x + xs[rt][e][h][1].y;
                    u += simd_shuffle_xor(u, 2);
                    u += simd_shuffle_xor(u, 4);
                    u += simd_shuffle_xor(u, 16);
                    c[rt][e][h] = u;
                }
            }
        }

        FOR_UNROLL (short t = 0; t < NT; ++t) {
            const float2 dm  = float2(as_type<half2>(ac[t].dm));
            const float2 sm0 = mul_mv_mma_q5_K_scale_min(ac[t].sc, 2*p + 0);
            const float2 sm1 = mul_mv_mma_q5_K_scale_min(ac[t].sc, 2*p + 1);

            half2 a[2][2][2];
            mul_mv_mma_q4_K_frags(ac[t].q.x, a[0][0], a[1][0]);
            mul_mv_mma_q4_K_frags(ac[t].q.y, a[0][1], a[1][1]);

            FOR_UNROLL (short hh = 0; hh < 2; ++hh) {
                simdgroup_float8x8 mp[RT];
                FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                    mp[rt] = make_filled_simdgroup_matrix<float, 8>(0.0f);
                }

                FOR_UNROLL (short s = 0; s < 4; ++s) {
                    simdgroup_half8x8 ma;
                    ma.thread_elements()[0] = a[hh][s/2][s%2].x;
                    ma.thread_elements()[1] = a[hh][s/2][s%2].y;

                    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                        simdgroup_float8x8 mb;
                        mb.thread_elements()[0] = s % 2 == 0 ? xs[rt][0][hh][s/2].x : xs[rt][0][hh][s/2].y;
                        mb.thread_elements()[1] = s % 2 == 0 ? xs[rt][1][hh][s/2].x : xs[rt][1][hh][s/2].y;

                        simdgroup_multiply_accumulate(mp[rt], ma, mb, mp[rt]);
                    }
                }

                const float2 smh = hh == 0 ? sm0 : sm1;
                const float  dsc = dm.x*smh.x*(hh == 0 ? 1.0f : hi_scale);
                const float  dmn = dm.y*smh.y;

                FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                    acc[rt][t][0] = fma(dsc, mp[rt].thread_elements()[0], fma(-dmn, c[rt][0][hh], acc[rt][t][0]));
                    acc[rt][t][1] = fma(dsc, mp[rt].thread_elements()[1], fma(-dmn, c[rt][1][hh], acc[rt][t][1]));
                }
            }
        }
    }

    mul_mv_mma_store<NT, RT>(acc, args, src2, dst, shmem, tile, tiisg, sgitg);
}

template [[host_name("kernel_mul_mv_mma_q4_K_f32_nt1_rt1")]] kernel mul_mv_mma_t kernel_mul_mv_mma_q4_K_f32<1, 1>;
template [[host_name("kernel_mul_mv_mma_q4_K_f32_nt2_rt1")]] kernel mul_mv_mma_t kernel_mul_mv_mma_q4_K_f32<2, 1>;
template [[host_name("kernel_mul_mv_mma_q4_K_f32_nt4_rt1")]] kernel mul_mv_mma_t kernel_mul_mv_mma_q4_K_f32<4, 1>;
template [[host_name("kernel_mul_mv_mma_q4_K_f32_nt1_rt2")]] kernel mul_mv_mma_t kernel_mul_mv_mma_q4_K_f32<1, 2>;
template [[host_name("kernel_mul_mv_mma_q4_K_f32_nt2_rt2")]] kernel mul_mv_mma_t kernel_mul_mv_mma_q4_K_f32<2, 2>;
template [[host_name("kernel_mul_mv_mma_q4_K_f32_nt4_rt2")]] kernel mul_mv_mma_t kernel_mul_mv_mma_q4_K_f32<4, 2>;

// few-row mat-mat for any type with a 16-weight dequantizer: a lane dequantizes 16 consecutive weights of a 64-weight chunk once for all src1 rows.
// MMA step s at MMA-k index j reads chunk weight 16*(j/2) + 8*(j%2) + s.
template<short NT, short RT, typename block_q, short nl, void (*dequantize_func)(device const block_q *, short, thread float4x4 &)>
kernel void kernel_mul_mv_mma_gen(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        device const char * src2,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG = FC_mul_mv_mma_nsg;

    const mul_mv_mma_tile tile = mul_mv_mma_tile_init<NT, RT>(args, tgpig, tiisg);

    device const block_q * x[NT];
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        x[t] = (device const block_q *) mul_mv_mma_src0_row(tile, args, src0, t);
    }

    // B lane j = fm reads chunk values 16*(fm/2) + 8*(fm%2) .. +7
    device const float4 * y[RT][2];
    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
        FOR_UNROLL (short e = 0; e < 2; ++e) {
            y[rt][e] = (device const float4 *) mul_mv_mma_src1_row(tile, args, src1, rt, e) + 4*(tile.fm/2) + 2*(tile.fm%2);
        }
    }

    simdgroup_float8x8 mc[RT][NT];
    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
        FOR_UNROLL (short t = 0; t < NT; ++t) {
            mc[rt][t] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        }
    }

    const int nch = args.ne00/64;

    for (int g = sgitg; g < nch; g += NSG) {
        simdgroup_float8x8 mb[RT][8];
        FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
            const float4 a0 = y[rt][0][16*g + 0];
            const float4 a1 = y[rt][0][16*g + 1];
            const float4 b0 = y[rt][1][16*g + 0];
            const float4 b1 = y[rt][1][16*g + 1];
            FOR_UNROLL (short s = 0; s < 4; ++s) {
                mb[rt][s    ].thread_elements()[0] = a0[s];
                mb[rt][s    ].thread_elements()[1] = b0[s];
                mb[rt][s + 4].thread_elements()[0] = a1[s];
                mb[rt][s + 4].thread_elements()[1] = b1[s];
            }
        }

        const int ci = 4*g + tile.fn/2;

        FOR_UNROLL (short t = 0; t < NT; ++t) {
            float4x4 w;
            dequantize_func(x[t] + ci/nl, ci%nl, w);

            FOR_UNROLL (short s = 0; s < 8; ++s) {
                simdgroup_float8x8 ma;
                ma.thread_elements()[0] = w[s/4    ][s%4];
                ma.thread_elements()[1] = w[s/4 + 2][s%4];

                FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                    simdgroup_multiply_accumulate(mc[rt][t], ma, mb[rt][s], mc[rt][t]);
                }
            }
        }
    }

    float acc[RT][NT][2];
    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
        FOR_UNROLL (short t = 0; t < NT; ++t) {
            acc[rt][t][0] = mc[rt][t].thread_elements()[0];
            acc[rt][t][1] = mc[rt][t].thread_elements()[1];
        }
    }

    mul_mv_mma_store<NT, RT>(acc, args, src2, dst, shmem, tile, tiisg, sgitg);
}

#define MUL_MV_MMA_GEN(tname, bq, nl, deq) \
template [[host_name("kernel_mul_mv_mma_" tname "_f32_nt1_rt1")]] kernel mul_mv_mma_t kernel_mul_mv_mma_gen<1, 1, bq, nl, deq>; \
template [[host_name("kernel_mul_mv_mma_" tname "_f32_nt2_rt1")]] kernel mul_mv_mma_t kernel_mul_mv_mma_gen<2, 1, bq, nl, deq>; \
template [[host_name("kernel_mul_mv_mma_" tname "_f32_nt4_rt1")]] kernel mul_mv_mma_t kernel_mul_mv_mma_gen<4, 1, bq, nl, deq>; \
template [[host_name("kernel_mul_mv_mma_" tname "_f32_nt1_rt2")]] kernel mul_mv_mma_t kernel_mul_mv_mma_gen<1, 2, bq, nl, deq>; \
template [[host_name("kernel_mul_mv_mma_" tname "_f32_nt2_rt2")]] kernel mul_mv_mma_t kernel_mul_mv_mma_gen<2, 2, bq, nl, deq>; \
template [[host_name("kernel_mul_mv_mma_" tname "_f32_nt4_rt2")]] kernel mul_mv_mma_t kernel_mul_mv_mma_gen<4, 2, bq, nl, deq>;

// q8_0 with 9..16 src1 rows: the per-block scaling above is slower than dequantizing to f32
template [[host_name("kernel_mul_mv_mma_q8_0_f32_nt1_rt2")]] kernel mul_mv_mma_t kernel_mul_mv_mma_gen<1, 2, block_q8_0, 2, dequantize_q8_0>;
template [[host_name("kernel_mul_mv_mma_q8_0_f32_nt2_rt2")]] kernel mul_mv_mma_t kernel_mul_mv_mma_gen<2, 2, block_q8_0, 2, dequantize_q8_0>;
template [[host_name("kernel_mul_mv_mma_q8_0_f32_nt4_rt2")]] kernel mul_mv_mma_t kernel_mul_mv_mma_gen<4, 2, block_q8_0, 2, dequantize_q8_0>;

MUL_MV_MMA_GEN("f32",  float4x4,   1,     dequantize_f32)
MUL_MV_MMA_GEN("f16",  half4x4,    1,     dequantize_f16)
MUL_MV_MMA_GEN("q4_1", block_q4_1, 2,     dequantize_q4_1)
MUL_MV_MMA_GEN("q5_0", block_q5_0, 2,     dequantize_q5_0)
MUL_MV_MMA_GEN("q5_1", block_q5_1, 2,     dequantize_q5_1)
MUL_MV_MMA_GEN("q6_K", block_q6_K, QK_NL, dequantize_q6_K)

#if defined(GGML_METAL_HAS_BF16)
MUL_MV_MMA_GEN("bf16",    bfloat4x4,     1,     dequantize_bf16)
#endif
MUL_MV_MMA_GEN("q1_0",    block_q1_0,    8,     dequantize_q1_0)
MUL_MV_MMA_GEN("q2_0",    block_q2_0,    4,     dequantize_q2_0)
MUL_MV_MMA_GEN("mxfp4",   block_mxfp4,   2,     dequantize_mxfp4)
MUL_MV_MMA_GEN("nvfp4",   block_nvfp4,   4,     dequantize_nvfp4)
MUL_MV_MMA_GEN("q2_K",    block_q2_K,    QK_NL, dequantize_q2_K)
MUL_MV_MMA_GEN("q3_K",    block_q3_K,    QK_NL, dequantize_q3_K)
MUL_MV_MMA_GEN("iq2_xxs", block_iq2_xxs, QK_NL, dequantize_iq2_xxs)
MUL_MV_MMA_GEN("iq2_xs",  block_iq2_xs,  QK_NL, dequantize_iq2_xs)
MUL_MV_MMA_GEN("iq2_s",   block_iq2_s,   QK_NL, dequantize_iq2_s)
MUL_MV_MMA_GEN("iq3_xxs", block_iq3_xxs, QK_NL, dequantize_iq3_xxs)
MUL_MV_MMA_GEN("iq3_s",   block_iq3_s,   QK_NL, dequantize_iq3_s)
MUL_MV_MMA_GEN("iq1_s",   block_iq1_s,   QK_NL, dequantize_iq1_s)
MUL_MV_MMA_GEN("iq1_m",   block_iq1_m,   QK_NL, dequantize_iq1_m)
MUL_MV_MMA_GEN("iq4_nl",  block_iq4_nl,  2,     dequantize_iq4_nl)
MUL_MV_MMA_GEN("iq4_xs",  block_iq4_xs,  QK_NL, dequantize_iq4_xs)
MUL_MV_MMA_GEN("tq2_0",   block_tq2_0,   QK_NL, dequantize_tq2_0)

#undef MUL_MV_MMA_GEN

// Fused Q8_0 few-row MMA MUL_MAT(gate) + MUL_MAT(up) + GLU(SWIGLU) (NT=1, RT=1, ne11=2..8):
// Shares src1 (y) loads and mb MMA fragments across both gate and up (e.g. 40x Qwen4 shared experts),
// eliminating 80 dispatches/step and intermediate gate/up DRAM traffic!
kernel void kernel_mul_mv_mma_q8_0_f32_gate_up_swiglu(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0_gate,
        device const char * src0_up,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    using Q = mul_mv_mma_q8_0;
    const short NSG = FC_mul_mv_mma_nsg;
    const mul_mv_mma_tile tile = mul_mv_mma_tile_init<1, 1>(args, tgpig, tiisg);

    device const ushort * xg = (device const ushort *) mul_mv_mma_src0_row(tile, args, src0_gate, 0) + Q::a_off(tile.fn);
    device const ushort * xu = (device const ushort *) mul_mv_mma_src0_row(tile, args, src0_up,   0) + Q::a_off(tile.fn);

    device const float2 * y[2];
    FOR_UNROLL (short e = 0; e < 2; ++e) {
        y[e] = (device const float2 *) (mul_mv_mma_src1_row(tile, args, src1, 0, e) + Q::b_off(tile.fm));
    }

    float acc_g[2] = { 0.0f, 0.0f };
    float acc_u[2] = { 0.0f, 0.0f };

    const int nb = args.ne00 / Q::qk;
    constexpr short us_blk = sizeof(typename Q::block) / 2;

    const int ib0 = min((int) sgitg, nb - 1);
    device const ushort * qsg0 = xg + ib0 * us_blk;
    device const ushort * qsu0 = xu + ib0 * us_blk;
    typename Q::quants qg_next = Q::load(qsg0);
    typename Q::quants qu_next = Q::load(qsu0);
    float dg_next = as_type<half>(*(qsg0 - Q::a_off(tile.fn)));
    float du_next = as_type<half>(*(qsu0 - Q::a_off(tile.fn)));

    for (int ib = sgitg; ib < nb; ib += NSG) {
        const typename Q::quants qcg = Q::prep(qg_next);
        const typename Q::quants qcu = Q::prep(qu_next);
        const float dcg = dg_next;
        const float dcu = du_next;

        float2 b0c[2], b1c[2];
        FOR_UNROLL (short e = 0; e < 2; ++e) {
            b0c[e] = y[e][ib * (Q::qk / 2)];
            b1c[e] = y[e][ib * (Q::qk / 2) + Q::b1];
        }

        const int ibn = min(ib + NSG, nb - 1);
        device const ushort * qsgn = xg + ibn * us_blk;
        device const ushort * qsun = xu + ibn * us_blk;
        qg_next = Q::load(qsgn);
        qu_next = Q::load(qsun);
        dg_next = as_type<half>(*(qsgn - Q::a_off(tile.fn)));
        du_next = as_type<half>(*(qsun - Q::a_off(tile.fn)));

        simdgroup_float8x8 mpg = make_filled_simdgroup_matrix<float, 8>(0.0f);
        simdgroup_float8x8 mpu = make_filled_simdgroup_matrix<float, 8>(0.0f);

        FOR_UNROLL (short s = 0; s < 4; ++s) {
            simdgroup_float8x8 mb;
            const float2 v0 = Q::b1_step(s) ? b1c[0] : b0c[0];
            const float2 v1 = Q::b1_step(s) ? b1c[1] : b0c[1];
            mb.thread_elements()[0] = Q::y_step(s) ? v0.y : v0.x;
            mb.thread_elements()[1] = Q::y_step(s) ? v1.y : v1.x;

            const half2 hg = Q::frag(qcg, s);
            simdgroup_half8x8 mag;
            mag.thread_elements()[0] = hg.x;
            mag.thread_elements()[1] = hg.y;
            simdgroup_multiply_accumulate(mpg, mag, mb, mpg);

            const half2 hu = Q::frag(qcu, s);
            simdgroup_half8x8 mau;
            mau.thread_elements()[0] = hu.x;
            mau.thread_elements()[1] = hu.y;
            simdgroup_multiply_accumulate(mpu, mau, mb, mpu);
        }

        acc_g[0] = fma(dcg, mpg.thread_elements()[0], acc_g[0]);
        acc_g[1] = fma(dcg, mpg.thread_elements()[1], acc_g[1]);
        acc_u[0] = fma(dcu, mpu.thread_elements()[0], acc_u[0]);
        acc_u[1] = fma(dcu, mpu.thread_elements()[1], acc_u[1]);
    }

    threadgroup float * red_g = (threadgroup float *) shmem;
    threadgroup float * red_u = red_g + NSG * 64;
    red_g[sgitg * 64 + 2 * tiisg + 0] = acc_g[0];
    red_g[sgitg * 64 + 2 * tiisg + 1] = acc_g[1];
    red_u[sgitg * 64 + 2 * tiisg + 0] = acc_u[0];
    red_u[sgitg * 64 + 2 * tiisg + 1] = acc_u[1];

    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float * dst_f32 = (device float *) dst + (uint64_t) tile.i1m * args.ne0 * args.ne1;
    for (short idx = sgitg * 32 + tiisg; idx < 64; idx += NSG * 32) {
        const short tk    = idx >> 3;
        const short fm_r  = idx & 7;
        const short l     = ((fm_r & 4) << 2) | ((tk & 4) << 1) | ((fm_r & 3) << 1) | ((tk >> 1) & 1);
        const short e     = tk & 1;
        const short r_off = 2 * l + e;

        float sg = 0.0f;
        float su = 0.0f;
        for (short s = 0; s < NSG; ++s) {
            sg += red_g[s * 64 + r_off];
            su += red_u[s * 64 + r_off];
        }
        const int r0 = tile.i01 + fm_r;
        const int r1 = tile.i11 + tk;
        if (r0 < args.ne01 && r1 < args.ne11) {
            dst_f32[(uint64_t) r1 * args.ne0 + r0] = (sg / (1.0f + exp(-sg))) * su;
        }
    }
}

// Fused Q4_K few-row MMA MUL_MAT(gate) + MUL_MAT(up) + GLU(SWIGLU) (NT=1, RT=1, ne11=2..8):
// Shares src1 (y) loads, 12 warp-shuffle sub-block sums c[][], and mb MMA fragments across gate & up
// (e.g. 5x DFlash2 Drafter FFN layers: collapses 15 dispatches -> 5 dispatches!).
kernel void kernel_mul_mv_mma_q4_K_f32_gate_up_swiglu(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0_gate,
        device const char * src0_up,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG = FC_mul_mv_mma_nsg;
    constexpr float hi_scale = 1.0f/16;
    constexpr short pairs    = QK_K/64;

    const mul_mv_mma_tile tile = mul_mv_mma_tile_init<1, 1>(args, tgpig, tiisg);

    device const block_q4_K * xg[1] = { (device const block_q4_K *) mul_mv_mma_src0_row(tile, args, src0_gate, 0) };
    device const block_q4_K * xu[1] = { (device const block_q4_K *) mul_mv_mma_src0_row(tile, args, src0_up,   0) };

    device const float2 * y[1][2];
    FOR_UNROLL (short e = 0; e < 2; ++e) {
        y[0][e] = (device const float2 *) (mul_mv_mma_src1_row(tile, args, src1, 0, e) + 8*(tile.fm/2) + 2*(tile.fm%2));
    }

    float acc_g[2] = { 0.0f, 0.0f };
    float acc_u[2] = { 0.0f, 0.0f };

    const int np = args.ne00/64;

    for (int ip = sgitg; ip < np; ip += NSG) {
        const short p = ip % pairs;

        mul_mv_mma_q4_K_a ag[1], au[1];
        float2 xs[1][2][2][2];
        load_q4_K_mma_a<1>(xg, ip, tile.fn, ag);
        load_q4_K_mma_a<1>(xu, ip, tile.fn, au);
        load_q5_K_mma_b<1>(y,  ip, xs);

        float c[2][2];
        FOR_UNROLL (short e = 0; e < 2; ++e) {
            FOR_UNROLL (short h = 0; h < 2; ++h) {
                float u = xs[0][e][h][0].x + xs[0][e][h][0].y + xs[0][e][h][1].x + xs[0][e][h][1].y;
                u += simd_shuffle_xor(u, 2);
                u += simd_shuffle_xor(u, 4);
                u += simd_shuffle_xor(u, 16);
                c[e][h] = u;
            }
        }

        const float2 dmg  = float2(as_type<half2>(ag[0].dm));
        const float2 sm0g = mul_mv_mma_q5_K_scale_min(ag[0].sc, 2*p + 0);
        const float2 sm1g = mul_mv_mma_q5_K_scale_min(ag[0].sc, 2*p + 1);

        const float2 dmu  = float2(as_type<half2>(au[0].dm));
        const float2 sm0u = mul_mv_mma_q5_K_scale_min(au[0].sc, 2*p + 0);
        const float2 sm1u = mul_mv_mma_q5_K_scale_min(au[0].sc, 2*p + 1);

        half2 fg[2][2][2], fu[2][2][2];
        mul_mv_mma_q4_K_frags(ag[0].q.x, fg[0][0], fg[1][0]);
        mul_mv_mma_q4_K_frags(ag[0].q.y, fg[0][1], fg[1][1]);
        mul_mv_mma_q4_K_frags(au[0].q.x, fu[0][0], fu[1][0]);
        mul_mv_mma_q4_K_frags(au[0].q.y, fu[0][1], fu[1][1]);

        FOR_UNROLL (short hh = 0; hh < 2; ++hh) {
            simdgroup_float8x8 mpg = make_filled_simdgroup_matrix<float, 8>(0.0f);
            simdgroup_float8x8 mpu = make_filled_simdgroup_matrix<float, 8>(0.0f);

            FOR_UNROLL (short s = 0; s < 4; ++s) {
                simdgroup_float8x8 mb;
                mb.thread_elements()[0] = s % 2 == 0 ? xs[0][0][hh][s/2].x : xs[0][0][hh][s/2].y;
                mb.thread_elements()[1] = s % 2 == 0 ? xs[0][1][hh][s/2].x : xs[0][1][hh][s/2].y;

                simdgroup_half8x8 mag;
                mag.thread_elements()[0] = fg[hh][s/2][s%2].x;
                mag.thread_elements()[1] = fg[hh][s/2][s%2].y;
                simdgroup_multiply_accumulate(mpg, mag, mb, mpg);

                simdgroup_half8x8 mau;
                mau.thread_elements()[0] = fu[hh][s/2][s%2].x;
                mau.thread_elements()[1] = fu[hh][s/2][s%2].y;
                simdgroup_multiply_accumulate(mpu, mau, mb, mpu);
            }

            const float2 smg = hh == 0 ? sm0g : sm1g;
            const float dscg = dmg.x*smg.x*(hh == 0 ? 1.0f : hi_scale);
            const float dmng = dmg.y*smg.y;
            acc_g[0] = fma(dscg, mpg.thread_elements()[0], fma(-dmng, c[0][hh], acc_g[0]));
            acc_g[1] = fma(dscg, mpg.thread_elements()[1], fma(-dmng, c[1][hh], acc_g[1]));

            const float2 smu = hh == 0 ? sm0u : sm1u;
            const float dscu = dmu.x*smu.x*(hh == 0 ? 1.0f : hi_scale);
            const float dmnu = dmu.y*smu.y;
            acc_u[0] = fma(dscu, mpu.thread_elements()[0], fma(-dmnu, c[0][hh], acc_u[0]));
            acc_u[1] = fma(dscu, mpu.thread_elements()[1], fma(-dmnu, c[1][hh], acc_u[1]));
        }
    }

    threadgroup float * red_g = (threadgroup float *) shmem;
    threadgroup float * red_u = red_g + NSG * 64;
    red_g[sgitg * 64 + 2 * tiisg + 0] = acc_g[0];
    red_g[sgitg * 64 + 2 * tiisg + 1] = acc_g[1];
    red_u[sgitg * 64 + 2 * tiisg + 0] = acc_u[0];
    red_u[sgitg * 64 + 2 * tiisg + 1] = acc_u[1];

    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float * dst_f32 = (device float *) dst + (uint64_t) tile.i1m * args.ne0 * args.ne1;
    for (short idx = sgitg * 32 + tiisg; idx < 64; idx += NSG * 32) {
        const short tk    = idx >> 3;
        const short fm_r  = idx & 7;
        const short l     = ((fm_r & 4) << 2) | ((tk & 4) << 1) | ((fm_r & 3) << 1) | ((tk >> 1) & 1);
        const short e     = tk & 1;
        const short r_off = 2 * l + e;

        float sg = 0.0f;
        float su = 0.0f;
        for (short s = 0; s < NSG; ++s) {
            sg += red_g[s * 64 + r_off];
            su += red_u[s * 64 + r_off];
        }
        const int r0 = tile.i01 + fm_r;
        const int r1 = tile.i11 + tk;
        if (r0 < args.ne01 && r1 < args.ne11) {
            dst_f32[(uint64_t) r1 * args.ne0 + r0] = (sg / (1.0f + exp(-sg))) * su;
        }
    }
}

// Fused MUL_MAT(BF16 w_up [K, 4*n_embd]) + DSV4_HC_PRE_GATED (hc=4, NSG=4 output-tiled, zero-barrier, zero-smem):
// Patch 0058: Software-pipelines bfloat4x4 loads across s=0..3, eliminates 16-reg mb[RT][8], packs 4 SGs/TG to share src1 in L1!
template<short RT>
kernel void kernel_mul_mv_mma_bf16_dsv4_hc_pre_gated(
        constant ggml_metal_kargs_mul_mv_hc_pre & args,
        device const char * src0,
        device const char * src1,
        device const char * xn,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const short fm = mul_mv_mma_lane_fm(tiisg);
    const short fn = mul_mv_mma_lane_fn(tiisg);
    const int d_base = ((int) tgpig.x * 4 + (int) sgitg) * 8;
    const int t_base = (int) tgpig.y * (8 * RT);
    if (d_base >= args.n_embd) {
        return;
    }
    const int r0_clamped = min(d_base + (int) fm, args.n_embd - 1);

    device const bfloat4x4 * x[4];
    FOR_UNROLL (short s = 0; s < 4; ++s) {
        x[s] = (device const bfloat4x4 *) (src0 + (uint64_t) (s * args.n_embd + r0_clamped) * args.nb01);
    }

    device const float4 * y[RT][2];
    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
        FOR_UNROLL (short e = 0; e < 2; ++e) {
            const int r1 = min(t_base + 8 * rt + (int) fn + e, args.n_tokens - 1);
            y[rt][e] = (device const float4 *) (src1 + (uint64_t) r1 * args.nb11) + 4 * (fm / 2) + 2 * (fm % 2);
        }
    }

    simdgroup_float8x8 mc[RT][4];
    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
        FOR_UNROLL (short s = 0; s < 4; ++s) {
            mc[rt][s] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        }
    }

    const int nch = args.ne00 / 64;
    for (int g = 0; g < nch; ++g) {
        float4 a0[RT], a1[RT], b0[RT], b1[RT];
        FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
            a0[rt] = y[rt][0][16 * g + 0];
            a1[rt] = y[rt][0][16 * g + 1];
            b0[rt] = y[rt][1][16 * g + 0];
            b1[rt] = y[rt][1][16 * g + 1];
        }

        const int ci = 4 * g + fn / 2;
        bfloat4x4 x_cur = x[0][ci];
        FOR_UNROLL (short s = 0; s < 4; ++s) {
            bfloat4x4 x_nxt;
            if (s + 1 < 4) {
                x_nxt = x[s + 1][ci];
            }
            const float4 w0 = float4(x_cur[0]);
            const float4 w1 = float4(x_cur[1]);
            const float4 w2 = float4(x_cur[2]);
            const float4 w3 = float4(x_cur[3]);
            if (s + 1 < 4) {
                x_cur = x_nxt;
            }
            FOR_UNROLL (short k = 0; k < 4; ++k) {
                simdgroup_float8x8 ma0, ma1;
                ma0.thread_elements()[0] = w0[k];
                ma0.thread_elements()[1] = w2[k];
                ma1.thread_elements()[0] = w1[k];
                ma1.thread_elements()[1] = w3[k];
                FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                    simdgroup_float8x8 mb0, mb1;
                    mb0.thread_elements()[0] = a0[rt][k];
                    mb0.thread_elements()[1] = b0[rt][k];
                    mb1.thread_elements()[0] = a1[rt][k];
                    mb1.thread_elements()[1] = b1[rt][k];
                    simdgroup_multiply_accumulate(mc[rt][s], ma0, mb0, mc[rt][s]);
                    simdgroup_multiply_accumulate(mc[rt][s], ma1, mb1, mc[rt][s]);
                }
            }
        }
    }

    const int r0 = d_base + (int) fm;
    if (r0 < args.n_embd) {
        FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
            FOR_UNROLL (short e = 0; e < 2; ++e) {
                const int r1 = t_base + 8 * rt + (int) fn + e;
                if (r1 < args.n_tokens) {
                    device const char * xb = xn + (uint64_t) r1 * args.nb_x2 + (uint64_t) r0 * sizeof(float);
                    float res = 0.0f;
                    FOR_UNROLL (short s = 0; s < 4; ++s) {
                        const float gv = mc[rt][s].thread_elements()[e];
                        const float xv = *(device const float *) (xb + (uint64_t) s * args.nb_x1);
                        res = fma(xv, 1.0f / (1.0f + exp(-gv)), res);
                    }
                    *(device float *) (dst + (uint64_t) r1 * args.nb_d1 + (uint64_t) r0 * sizeof(float)) = args.scale * res;
                }
            }
        }
    }
}

template [[host_name("kernel_mul_mv_mma_bf16_dsv4_hc_pre_gated_rt1")]]
kernel void kernel_mul_mv_mma_bf16_dsv4_hc_pre_gated<1>(
        constant ggml_metal_kargs_mul_mv_hc_pre &, device const char *, device const char *, device const char *, device char *, uint3, ushort, ushort);
template [[host_name("kernel_mul_mv_mma_bf16_dsv4_hc_pre_gated_rt2")]]
kernel void kernel_mul_mv_mma_bf16_dsv4_hc_pre_gated<2>(
        constant ggml_metal_kargs_mul_mv_hc_pre &, device const char *, device const char *, device const char *, device char *, uint3, ushort, ushort);

// Fused MUL_MAT(Q8_0 w_up [K, 4*n_embd]) + DSV4_HC_PRE_GATED (hc=4, RT=1, NSG=4 output-tiled, s-pipelined):
kernel void kernel_mul_mv_mma_q8_0_dsv4_hc_pre_gated_rt1(
        constant ggml_metal_kargs_mul_mv_hc_pre & args,
        device const char * src0,
        device const char * src1,
        device const char * xn,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    using Q = mul_mv_mma_q8_0;
    constexpr int stride_a = sizeof(Q::block) / sizeof(ushort);

    const short fm = mul_mv_mma_lane_fm(tiisg);
    const short fn = mul_mv_mma_lane_fn(tiisg);
    const int d_base = ((int) tgpig.x * 4 + (int) sgitg) * 8;
    const int t_base = (int) tgpig.y * 8;
    if (d_base >= args.n_embd) {
        return;
    }
    const int r0_clamped = min(d_base + (int) fm, args.n_embd - 1);

    device const ushort * x[4];
    FOR_UNROLL (short s = 0; s < 4; ++s) {
        x[s] = (device const ushort *) (src0 + (uint64_t) (s * args.n_embd + r0_clamped) * args.nb01) + Q::a_off(fn);
    }

    device const float2 * y[2];
    FOR_UNROLL (short e = 0; e < 2; ++e) {
        const int r1 = min(t_base + (int) fn + e, args.n_tokens - 1);
        y[e] = (device const float2 *) ((device const float *) (src1 + (uint64_t) r1 * args.nb11) + Q::b_off(fm));
    }

    float acc[4][2] = {};
    const int nb = args.ne00 / Q::qk;

    for (int ib = 0; ib < nb; ++ib) {
        float2 b0[2], b1[2];
        FOR_UNROLL (short e = 0; e < 2; ++e) {
            b0[e] = y[e][ib * (Q::qk / 2)];
            b1[e] = y[e][ib * (Q::qk / 2) + Q::b1];
        }

        simdgroup_float8x8 mb[4];
        FOR_UNROLL (short k = 0; k < 4; ++k) {
            const float2 v0 = Q::b1_step(k) ? b1[0] : b0[0];
            const float2 v1 = Q::b1_step(k) ? b1[1] : b0[1];
            mb[k].thread_elements()[0] = Q::y_step(k) ? v0.y : v0.x;
            mb[k].thread_elements()[1] = Q::y_step(k) ? v1.y : v1.x;
        }

        const int off = ib * stride_a;
        device const ushort * qs0 = x[0] + off;
        Q::quants q_cur = Q::load(qs0);
        float     d_cur = as_type<half>(*(qs0 - Q::a_off(fn)));

        FOR_UNROLL (short s = 0; s < 4; ++s) {
            const Q::quants qc = Q::prep(q_cur);
            const float     dc = d_cur;
            if (s + 1 < 4) {
                device const ushort * qsn = x[s + 1] + off;
                q_cur = Q::load(qsn);
                d_cur = as_type<half>(*(qsn - Q::a_off(fn)));
            }

            simdgroup_float8x8 mp = make_filled_simdgroup_matrix<float, 8>(0.0f);
            FOR_UNROLL (short k = 0; k < 4; ++k) {
                const half2 h = Q::frag(qc, k);
                simdgroup_half8x8 ma;
                ma.thread_elements()[0] = h.x;
                ma.thread_elements()[1] = h.y;
                simdgroup_multiply_accumulate(mp, ma, mb[k], mp);
            }
            acc[s][0] = fma(dc, mp.thread_elements()[0], acc[s][0]);
            acc[s][1] = fma(dc, mp.thread_elements()[1], acc[s][1]);
        }
    }

    const int r0 = d_base + (int) fm;
    if (r0 < args.n_embd) {
        FOR_UNROLL (short e = 0; e < 2; ++e) {
            const int r1 = t_base + (int) fn + e;
            if (r1 < args.n_tokens) {
                device const char * xb = xn + (uint64_t) r1 * args.nb_x2 + (uint64_t) r0 * sizeof(float);
                float res = 0.0f;
                FOR_UNROLL (short s = 0; s < 4; ++s) {
                    const float xv = *(device const float *) (xb + (uint64_t) s * args.nb_x1);
                    res = fma(xv, 1.0f / (1.0f + exp(-acc[s][e])), res);
                }
                *(device float *) (dst + (uint64_t) r1 * args.nb_d1 + (uint64_t) r0 * sizeof(float)) = args.scale * res;
            }
        }
    }
}

// Fused MUL_MAT(Q8_0 w_up [K, 4*n_embd]) + DSV4_HC_PRE_GATED (hc=4, RT=2 for T=9..16, NSG=4 output-tiled):
kernel void kernel_mul_mv_mma_q8_0_dsv4_hc_pre_gated_rt2(
        constant ggml_metal_kargs_mul_mv_hc_pre & args,
        device const char * src0,
        device const char * src1,
        device const char * xn,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const short fm = mul_mv_mma_lane_fm(tiisg);
    const short fn = mul_mv_mma_lane_fn(tiisg);
    const int d_base = ((int) tgpig.x * 4 + (int) sgitg) * 8;
    const int t_base = (int) tgpig.y * 16;
    if (d_base >= args.n_embd) {
        return;
    }
    const int r0_clamped = min(d_base + (int) fm, args.n_embd - 1);

    device const block_q8_0 * x[4];
    FOR_UNROLL (short s = 0; s < 4; ++s) {
        x[s] = (device const block_q8_0 *) (src0 + (uint64_t) (s * args.n_embd + r0_clamped) * args.nb01);
    }

    device const float4 * y[2][2];
    FOR_UNROLL (short rt = 0; rt < 2; ++rt) {
        FOR_UNROLL (short e = 0; e < 2; ++e) {
            const int r1 = min(t_base + 8 * rt + (int) fn + e, args.n_tokens - 1);
            y[rt][e] = (device const float4 *) (src1 + (uint64_t) r1 * args.nb11) + 4 * (fm / 2) + 2 * (fm % 2);
        }
    }

    simdgroup_float8x8 mc[2][4];
    FOR_UNROLL (short rt = 0; rt < 2; ++rt) {
        FOR_UNROLL (short s = 0; s < 4; ++s) {
            mc[rt][s] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        }
    }

    const int nch = args.ne00 / 64;
    for (int g = 0; g < nch; ++g) {
        simdgroup_float8x8 mb[2][8];
        FOR_UNROLL (short rt = 0; rt < 2; ++rt) {
            const float4 a0 = y[rt][0][16 * g + 0];
            const float4 a1 = y[rt][0][16 * g + 1];
            const float4 b0 = y[rt][1][16 * g + 0];
            const float4 b1 = y[rt][1][16 * g + 1];
            FOR_UNROLL (short k = 0; k < 4; ++k) {
                mb[rt][k    ].thread_elements()[0] = a0[k];
                mb[rt][k    ].thread_elements()[1] = b0[k];
                mb[rt][k + 4].thread_elements()[0] = a1[k];
                mb[rt][k + 4].thread_elements()[1] = b1[k];
            }
        }

        const int ci = 4 * g + fn / 2;
        FOR_UNROLL (short s = 0; s < 4; ++s) {
            float4x4 w;
            dequantize_q8_0(x[s] + ci / 2, ci % 2, w);
            FOR_UNROLL (short k = 0; k < 8; ++k) {
                simdgroup_float8x8 ma;
                ma.thread_elements()[0] = w[k / 4    ][k % 4];
                ma.thread_elements()[1] = w[k / 4 + 2][k % 4];
                FOR_UNROLL (short rt = 0; rt < 2; ++rt) {
                    simdgroup_multiply_accumulate(mc[rt][s], ma, mb[rt][k], mc[rt][s]);
                }
            }
        }
    }

    const int r0 = d_base + (int) fm;
    if (r0 < args.n_embd) {
        FOR_UNROLL (short rt = 0; rt < 2; ++rt) {
            FOR_UNROLL (short e = 0; e < 2; ++e) {
                const int r1 = t_base + 8 * rt + (int) fn + e;
                if (r1 < args.n_tokens) {
                    device const char * xb = xn + (uint64_t) r1 * args.nb_x2 + (uint64_t) r0 * sizeof(float);
                    float res = 0.0f;
                    FOR_UNROLL (short s = 0; s < 4; ++s) {
                        const float gv = mc[rt][s].thread_elements()[e];
                        const float xv = *(device const float *) (xb + (uint64_t) s * args.nb_x1);
                        res = fma(xv, 1.0f / (1.0f + exp(-gv)), res);
                    }
                    *(device float *) (dst + (uint64_t) r1 * args.nb_d1 + (uint64_t) r0 * sizeof(float)) = args.scale * res;
                }
            }
        }
    }
}

// Coalesced dual-output reduction epilogue for MUL_MAT(w_down_inject) + SCALE(0.25) + SILU(0..ne0_silu-1):
template<short RT>
inline void mul_mv_mma_hc_scale_silu_store(
        thread float (&acc)[RT][2],
        constant ggml_metal_kargs_mul_mv_hc_scale_silu & args,
        device char * dst_scale,
        device char * dst_silu,
        threadgroup char * shmem,
        int i01, int i11, ushort tiisg, ushort sgitg) {
    const short NSG = FC_mul_mv_mma_nsg;
    threadgroup float * red = (threadgroup float *) shmem;

    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
        red[(sgitg * RT + rt) * 64 + 2 * tiisg + 0] = acc[rt][0];
        red[(sgitg * RT + rt) * 64 + 2 * tiisg + 1] = acc[rt][1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float * ds = (device float *) dst_scale;
    device float * du = (device float *) dst_silu;
    for (short idx = sgitg * 32 + tiisg; idx < RT * 64; idx += NSG * 32) {
        const short tok_loc = idx >> 3;
        const short fm_r    = idx & 7;
        const short rt      = tok_loc >> 3;
        const short tk      = tok_loc & 7;
        const short l       = ((fm_r & 4) << 2) | ((tk & 4) << 1) | ((fm_r & 3) << 1) | ((tk >> 1) & 1);
        const short e       = tk & 1;
        const short r_off   = rt * 64 + 2 * l + e;

        float sum = 0.0f;
        for (short s = 0; s < NSG; ++s) {
            sum += red[s * (RT * 64) + r_off];
        }
        const int r0 = i01 + fm_r;
        const int r1 = i11 + tok_loc;
        if (r0 < args.ne01 && r1 < args.ne11) {
            const float v = sum * args.scale;
            ds[(uint64_t) r1 * args.ne01 + r0] = v;
            if (r0 < args.ne0_silu) {
                du[(uint64_t) r1 * args.ne0_silu + r0] = v / (1.0f + exp(-v));
            }
        }
    }
}

// Fused BF16 MUL_MAT(hc_ffn_down_inject [8192,260]) + SCALE(0.25) + SILU (40x/step -> -40 dispatches!)
template<short RT>
kernel void kernel_mul_mv_mma_bf16_hc_scale_silu(
        constant ggml_metal_kargs_mul_mv_hc_scale_silu & args,
        device const char * src0,
        device const char * src1,
        device       char * dst_scale,
        device       char * dst_silu,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG = FC_mul_mv_mma_nsg;
    const short fm = mul_mv_mma_lane_fm(tiisg);
    const short fn = mul_mv_mma_lane_fn(tiisg);
    const int i01 = (int) tgpig.x * 8;
    const int i11 = (int) tgpig.y * (8 * RT);

    device const bfloat4x4 * x = (device const bfloat4x4 *) (src0 + (uint64_t) min(i01 + (int) fm, args.ne01 - 1) * args.nb01);
    device const float4 * y[RT][2];
    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
        FOR_UNROLL (short e = 0; e < 2; ++e) {
            const int r1 = min(i11 + 8 * rt + (int) fn + e, args.ne11 - 1);
            y[rt][e] = (device const float4 *) (src1 + (uint64_t) r1 * args.nb11) + 4 * (fm / 2) + 2 * (fm % 2);
        }
    }

    simdgroup_float8x8 mc[RT];
    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
        mc[rt] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    }

    const int nch = args.ne00 / 64;
    if (sgitg < nch) {
        bfloat4x4 x_cur = x[4 * (int) sgitg + fn / 2];
        float4 a0_cur[RT], a1_cur[RT], b0_cur[RT], b1_cur[RT];
        FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
            a0_cur[rt] = y[rt][0][16 * (int) sgitg + 0];
            a1_cur[rt] = y[rt][0][16 * (int) sgitg + 1];
            b0_cur[rt] = y[rt][1][16 * (int) sgitg + 0];
            b1_cur[rt] = y[rt][1][16 * (int) sgitg + 1];
        }

        for (int g = sgitg; g < nch; g += NSG) {
            const float4 w0 = float4(x_cur[0]);
            const float4 w1 = float4(x_cur[1]);
            const float4 w2 = float4(x_cur[2]);
            const float4 w3 = float4(x_cur[3]);
            float4 a0[RT], a1[RT], b0[RT], b1[RT];
            FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                a0[rt] = a0_cur[rt]; a1[rt] = a1_cur[rt];
                b0[rt] = b0_cur[rt]; b1[rt] = b1_cur[rt];
            }

            const int gn = g + NSG;
            if (gn < nch) {
                x_cur = x[4 * gn + fn / 2];
                FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                    a0_cur[rt] = y[rt][0][16 * gn + 0];
                    a1_cur[rt] = y[rt][0][16 * gn + 1];
                    b0_cur[rt] = y[rt][1][16 * gn + 0];
                    b1_cur[rt] = y[rt][1][16 * gn + 1];
                }
            }

            FOR_UNROLL (short k = 0; k < 4; ++k) {
                simdgroup_float8x8 ma0, ma1;
                ma0.thread_elements()[0] = w0[k];
                ma0.thread_elements()[1] = w2[k];
                ma1.thread_elements()[0] = w1[k];
                ma1.thread_elements()[1] = w3[k];
                FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                    simdgroup_float8x8 mb0, mb1;
                    mb0.thread_elements()[0] = a0[rt][k];
                    mb0.thread_elements()[1] = b0[rt][k];
                    mb1.thread_elements()[0] = a1[rt][k];
                    mb1.thread_elements()[1] = b1[rt][k];
                    simdgroup_multiply_accumulate(mc[rt], ma0, mb0, mc[rt]);
                    simdgroup_multiply_accumulate(mc[rt], ma1, mb1, mc[rt]);
                }
            }
        }
    }

    float acc[RT][2];
    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
        acc[rt][0] = mc[rt].thread_elements()[0];
        acc[rt][1] = mc[rt].thread_elements()[1];
    }
    mul_mv_mma_hc_scale_silu_store<RT>(acc, args, dst_scale, dst_silu, shmem, i01, i11, tiisg, sgitg);
}

template [[host_name("kernel_mul_mv_mma_bf16_hc_scale_silu_rt1")]]
kernel void kernel_mul_mv_mma_bf16_hc_scale_silu<1>(
        constant ggml_metal_kargs_mul_mv_hc_scale_silu &, device const char *, device const char *, device char *, device char *, threadgroup char *, uint3, ushort, ushort);
template [[host_name("kernel_mul_mv_mma_bf16_hc_scale_silu_rt2")]]
kernel void kernel_mul_mv_mma_bf16_hc_scale_silu<2>(
        constant ggml_metal_kargs_mul_mv_hc_scale_silu &, device const char *, device const char *, device char *, device char *, threadgroup char *, uint3, ushort, ushort);

// Fused Q8_0 MUL_MAT(hc_attn_down_inject [8192,260]) + SCALE(0.25) + SILU (40x/step -> -40 dispatches!)
kernel void kernel_mul_mv_mma_q8_0_hc_scale_silu_rt1(
        constant ggml_metal_kargs_mul_mv_hc_scale_silu & args,
        device const char * src0,
        device const char * src1,
        device       char * dst_scale,
        device       char * dst_silu,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    using Q = mul_mv_mma_q8_0;
    const short NSG = FC_mul_mv_mma_nsg;
    constexpr int stride_a = sizeof(Q::block) / sizeof(ushort);

    const short fm = mul_mv_mma_lane_fm(tiisg);
    const short fn = mul_mv_mma_lane_fn(tiisg);
    const int i01 = (int) tgpig.x * 8;
    const int i11 = (int) tgpig.y * 8;

    device const ushort * x[1] = { (device const ushort *) (src0 + (uint64_t) min(i01 + (int) fm, args.ne01 - 1) * args.nb01) + Q::a_off(fn) };
    device const float2 * y[1][2];
    FOR_UNROLL (short e = 0; e < 2; ++e) {
        const int r1 = min(i11 + (int) fn + e, args.ne11 - 1);
        y[0][e] = (device const float2 *) ((device const float *) (src1 + (uint64_t) r1 * args.nb11) + Q::b_off(fm));
    }

    float acc[1][2] = {};
    const int nb = args.ne00 / Q::qk;

    Q::quants qn[1];
    float     dn[1];
    float2    b0n[1][2], b1n[1][2];
    const int ib0 = min((int) sgitg, nb - 1);
    load_mma_blk_a<Q, 1>(x, ib0 * stride_a, fn, qn, dn);
    load_mma_blk_b<Q, 1>(y, ib0, b0n, b1n);

    for (int ib = sgitg; ib < nb; ib += NSG) {
        const Q::quants qc = Q::prep(qn[0]);
        const float     dc = dn[0];
        const float2 b0_0 = b0n[0][0], b0_1 = b0n[0][1];
        const float2 b1_0 = Q::prep_b1(b1n[0][0]), b1_1 = Q::prep_b1(b1n[0][1]);

        const int ibn = min(ib + NSG, nb - 1);
        load_mma_blk_a<Q, 1>(x, ibn * stride_a, fn, qn, dn);
        load_mma_blk_b<Q, 1>(y, ibn, b0n, b1n);

        simdgroup_float8x8 mp = make_filled_simdgroup_matrix<float, 8>(0.0f);
        FOR_UNROLL (short s = 0; s < 4; ++s) {
            const float2 v0 = Q::b1_step(s) ? b1_0 : b0_0;
            const float2 v1 = Q::b1_step(s) ? b1_1 : b0_1;
            simdgroup_float8x8 mb;
            mb.thread_elements()[0] = Q::y_step(s) ? v0.y : v0.x;
            mb.thread_elements()[1] = Q::y_step(s) ? v1.y : v1.x;

            const half2 h = Q::frag(qc, s);
            simdgroup_half8x8 ma;
            ma.thread_elements()[0] = h.x;
            ma.thread_elements()[1] = h.y;
            simdgroup_multiply_accumulate(mp, ma, mb, mp);
        }
        acc[0][0] = fma(dc, mp.thread_elements()[0], acc[0][0]);
        acc[0][1] = fma(dc, mp.thread_elements()[1], acc[0][1]);
    }

    mul_mv_mma_hc_scale_silu_store<1>(acc, args, dst_scale, dst_silu, shmem, i01, i11, tiisg, sgitg);
}

kernel void kernel_mul_mv_mma_q8_0_hc_scale_silu_rt2(
        constant ggml_metal_kargs_mul_mv_hc_scale_silu & args,
        device const char * src0,
        device const char * src1,
        device       char * dst_scale,
        device       char * dst_silu,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG = FC_mul_mv_mma_nsg;
    const short fm = mul_mv_mma_lane_fm(tiisg);
    const short fn = mul_mv_mma_lane_fn(tiisg);
    const int i01 = (int) tgpig.x * 8;
    const int i11 = (int) tgpig.y * 16;

    device const block_q8_0 * x = (device const block_q8_0 *) (src0 + (uint64_t) min(i01 + (int) fm, args.ne01 - 1) * args.nb01);
    device const float4 * y[2][2];
    FOR_UNROLL (short rt = 0; rt < 2; ++rt) {
        FOR_UNROLL (short e = 0; e < 2; ++e) {
            const int r1 = min(i11 + 8 * rt + (int) fn + e, args.ne11 - 1);
            y[rt][e] = (device const float4 *) (src1 + (uint64_t) r1 * args.nb11) + 4 * (fm / 2) + 2 * (fm % 2);
        }
    }

    simdgroup_float8x8 mc[2];
    mc[0] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    mc[1] = make_filled_simdgroup_matrix<float, 8>(0.0f);

    const int nch = args.ne00 / 64;
    for (int g = sgitg; g < nch; g += NSG) {
        simdgroup_float8x8 mb[2][8];
        FOR_UNROLL (short rt = 0; rt < 2; ++rt) {
            const float4 a0 = y[rt][0][16 * g + 0];
            const float4 a1 = y[rt][0][16 * g + 1];
            const float4 b0 = y[rt][1][16 * g + 0];
            const float4 b1 = y[rt][1][16 * g + 1];
            FOR_UNROLL (short s = 0; s < 4; ++s) {
                mb[rt][s    ].thread_elements()[0] = a0[s];
                mb[rt][s    ].thread_elements()[1] = b0[s];
                mb[rt][s + 4].thread_elements()[0] = a1[s];
                mb[rt][s + 4].thread_elements()[1] = b1[s];
            }
        }
        const int ci = 4 * g + fn / 2;
        float4x4 w;
        dequantize_q8_0(x + ci / 2, ci % 2, w);
        FOR_UNROLL (short s = 0; s < 8; ++s) {
            simdgroup_float8x8 ma;
            ma.thread_elements()[0] = w[s / 4    ][s % 4];
            ma.thread_elements()[1] = w[s / 4 + 2][s % 4];
            FOR_UNROLL (short rt = 0; rt < 2; ++rt) {
                simdgroup_multiply_accumulate(mc[rt], ma, mb[rt][s], mc[rt]);
            }
        }
    }

    float acc[2][2];
    FOR_UNROLL (short rt = 0; rt < 2; ++rt) {
        acc[rt][0] = mc[rt].thread_elements()[0];
        acc[rt][1] = mc[rt].thread_elements()[1];
    }
    mul_mv_mma_hc_scale_silu_store<2>(acc, args, dst_scale, dst_silu, shmem, i01, i11, tiisg, sgitg);
}
