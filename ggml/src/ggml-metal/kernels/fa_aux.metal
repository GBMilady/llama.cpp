#include "common.h"
#include "dequantize.h"

// dequantize a quantized KV cache tensor to contiguous F16 before running the F16 flash attention kernels
// - one thread per block; dispatched separately for K and V
// - ref: https://github.com/ggml-org/llama.cpp/pull/27390
template <
    typename block_t,
    short QK,
    void (*deq_t4x4)(device const block_t *, short, thread float4x4 &)>
kernel void kernel_flash_attn_ext_kv_f16(
        constant ggml_metal_kargs_flash_attn_ext_kv_f16 & args,
        device const char * x,
        device       half * x_dst,
        uint gid [[thread_position_in_grid]]) {
    if (gid >= (uint) args.nblocks) {
        return;
    }

    const uint nb = args.ne0/QK;
    const uint i0 = gid%nb;
    uint ib       = gid/nb;
    const uint i1 = ib%args.ne1;
    ib /= args.ne1;
    const uint i2 = ib%args.ne2;
    const uint i3 = ib/args.ne2;

    const uint64_t offs = i0*args.nb0 + i1*args.nb1 + i2*args.nb2 + i3*args.nb3;

    device const block_t * src = (device const block_t *) (x + offs);
    device half4 * dst = (device half4 *) x_dst + (QK/4)*gid;

    for (short i = 0; i < QK/16; ++i) {
        float4x4 reg;
        deq_t4x4(src, i, reg);
        dst[4*i + 0] = (half4) reg[0];
        dst[4*i + 1] = (half4) reg[1];
        dst[4*i + 2] = (half4) reg[2];
        dst[4*i + 3] = (half4) reg[3];
    }
}

typedef decltype(kernel_flash_attn_ext_kv_f16<block_q8_0, 32, dequantize_q8_0>) kernel_flash_attn_ext_kv_f16_t;

template [[host_name("kernel_flash_attn_ext_kv_q4_0_f16")]] kernel kernel_flash_attn_ext_kv_f16_t kernel_flash_attn_ext_kv_f16<block_q4_0, 32, dequantize_q4_0>;
template [[host_name("kernel_flash_attn_ext_kv_q4_1_f16")]] kernel kernel_flash_attn_ext_kv_f16_t kernel_flash_attn_ext_kv_f16<block_q4_1, 32, dequantize_q4_1>;
template [[host_name("kernel_flash_attn_ext_kv_q5_0_f16")]] kernel kernel_flash_attn_ext_kv_f16_t kernel_flash_attn_ext_kv_f16<block_q5_0, 32, dequantize_q5_0>;
template [[host_name("kernel_flash_attn_ext_kv_q5_1_f16")]] kernel kernel_flash_attn_ext_kv_f16_t kernel_flash_attn_ext_kv_f16<block_q5_1, 32, dequantize_q5_1>;
template [[host_name("kernel_flash_attn_ext_kv_q8_0_f16")]] kernel kernel_flash_attn_ext_kv_f16_t kernel_flash_attn_ext_kv_f16<block_q8_0, 32, dequantize_q8_0>;

// gather the K/V cache rows referenced by the kv_rows lists into contiguous buffers
// - one threadgroup per (row, stream); the attention is then run as a standard dense op over the
//   gathered rows, which avoids the per-tile K/V gather in the main kernels
// - negative rows are padding: filled with zeros, their mask entries are -INF so they contribute nothing
// - T is the K/V cache type, or F16 for the dequantized scratch
template <typename T>
kernel void kernel_flash_attn_ext_rows(
        constant ggml_metal_kargs_flash_attn_ext_rows & args,
        device const char * k_src,
        device const char * v_src,
        device const int  * rows,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiitg[[thread_index_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    using T4 = typename value_type_4<T>::type;

    const int64_t i1 = tgpig[0]; // row index
    const int64_t i3 = tgpig[1]; // stream

    const int64_t row = rows[i1 + i3*args.ne11];

    // gathered layout: [DK, n_rows, n_head_kv, n_streams] and [DV, n_rows, n_head_kv, n_streams]
    device T4 * k_dst = (device T4 *) (dst + i3*args.ne_12_2*args.ne11*args.ne10*sizeof(T));
    device T4 * v_dst = (device T4 *) (dst + args.v_off + i3*args.ne_12_2*args.ne11*args.ne20*sizeof(T));

    // note: the K/V cache is shared by all streams (ne13 = ne23 = 1), the row list selects the rows
    // each thread copies up to 4 T4 values (32 bytes) to keep the memory transactions large

    // K: all heads of this row
    {
        const int64_t per_head = args.ne10/4;

        for (int64_t i2 = 0; i2 < args.ne_12_2; ++i2) {
            for (int64_t i0 = 4*tiitg; i0 < per_head; i0 += 4*ntg.x) {
                const int n = (int) min((int64_t) 4, per_head - i0);

                device T4 * dst4 = k_dst + (i2*args.ne11 + i1)*per_head + i0;

                if (row >= 0) {
                    device const T4 * src4 = (device const T4 *) (k_src + row*args.nb11 + i2*args.nb12) + i0;
                    for (int j = 0; j < n; ++j) {
                        dst4[j] = src4[j];
                    }
                } else {
                    for (int j = 0; j < n; ++j) {
                        dst4[j] = (T4) ((float4) 0.0f);
                    }
                }
            }
        }
    }

    // V: all heads of this row
    {
        const int64_t per_head = args.ne20/4;

        for (int64_t i2 = 0; i2 < args.ne_12_2; ++i2) {
            for (int64_t i0 = 4*tiitg; i0 < per_head; i0 += 4*ntg.x) {
                const int n = (int) min((int64_t) 4, per_head - i0);

                device T4 * dst4 = v_dst + (i2*args.ne11 + i1)*per_head + i0;

                if (row >= 0) {
                    device const T4 * src4 = (device const T4 *) (v_src + row*args.nb21 + i2*args.nb22) + i0;
                    for (int j = 0; j < n; ++j) {
                        dst4[j] = src4[j];
                    }
                } else {
                    for (int j = 0; j < n; ++j) {
                        dst4[j] = (T4) ((float4) 0.0f);
                    }
                }
            }
        }
    }
}

typedef decltype(kernel_flash_attn_ext_rows<half>) kernel_flash_attn_ext_rows_t;

template [[host_name("kernel_flash_attn_ext_rows_f16")]]  kernel kernel_flash_attn_ext_rows_t kernel_flash_attn_ext_rows<half>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_flash_attn_ext_rows_bf16")]] kernel kernel_flash_attn_ext_rows_t kernel_flash_attn_ext_rows<bfloat>;
#endif
template [[host_name("kernel_flash_attn_ext_rows_f8_e4m3")]] kernel kernel_flash_attn_ext_rows_t kernel_flash_attn_ext_rows<uint8_t>;

constant bool FC_flash_attn_ext_pad_has_mask [[function_constant(FC_FLASH_ATTN_EXT_PAD + 0)]];
constant bool FC_flash_attn_ext_pad_has_rows [[function_constant(FC_FLASH_ATTN_EXT_PAD + 1)]];

constant int32_t FC_flash_attn_ext_pad_ncpsg [[function_constant(FC_FLASH_ATTN_EXT_PAD + 25)]];

// pad the last chunk of C elements of k and v into a an extra pad buffer
// - with kv_rows, the rows of the last chunk are gathered through the row list (the K/V cache is shared by all streams)
kernel void kernel_flash_attn_ext_pad(
        constant ggml_metal_kargs_flash_attn_ext_pad & args,
        device const char * k,
        device const char * v,
        device const char * mask,
        device       char * dst,
        device const int  * rows,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiitg[[thread_index_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int32_t C = FC_flash_attn_ext_pad_ncpsg;

    device char * k_pad    = dst;
    device char * v_pad    = k_pad + args.nb11*C*args.ne_12_2*args.ne_12_3;
    device char * mask_pad = v_pad + args.nb21*C*args.ne_12_2*args.ne_12_3;

    const int32_t icp = args.ne11 % C;
    const int32_t ic0 = args.ne11 - icp;

    const int32_t i1 = tgpig[0];
    const int32_t i2 = tgpig[1];
    const int32_t i3 = tgpig[2];

    if (i2 < args.ne_12_2 && i3 < args.ne_12_3) {
        device char * k_dst = k_pad + args.nb11*i1 + args.nb11*C*i2 + args.nb11*C*args.ne_12_2*i3;
        device char * v_dst = v_pad + args.nb21*i1 + args.nb21*C*i2 + args.nb21*C*args.ne_12_2*i3;

        // the row list of this stream selects the K/V cache rows of the last chunk
        // note: the cache rows can span all K/V heads, so only the per-head bytes are copied
        const int64_t ic  = ic0 + i1;
        const int64_t row = FC_flash_attn_ext_pad_has_rows && ic < args.ne11 ? rows[ic + (int64_t) i3*args.ne11] : -1;

        const bool pad = FC_flash_attn_ext_pad_has_rows ? row < 0 : i1 >= icp;

        const uint64_t nb_k = FC_flash_attn_ext_pad_has_rows && args.nb12 < args.nb11 ? args.nb12 : args.nb11;
        const uint64_t nb_v = FC_flash_attn_ext_pad_has_rows && args.nb22 < args.nb21 ? args.nb22 : args.nb21;

        if (pad) {
            // here it is not important the exact value that will be used as we rely on masking out the scores in the attention
            for (uint64_t i = tiitg; i < nb_k; i += ntg.x) {
                k_dst[i] = 0;
            }
            for (uint64_t i = tiitg; i < nb_v; i += ntg.x) {
                v_dst[i] = 0;
            }
        } else {
            device const char * k_src = FC_flash_attn_ext_pad_has_rows
                ? k + (int64_t) row*args.nb11 + args.nb12*i2
                : k + args.nb11*(ic0 + i1) + args.nb12*i2 + args.nb13*i3;
            device const char * v_src = FC_flash_attn_ext_pad_has_rows
                ? v + (int64_t) row*args.nb21 + args.nb22*i2
                : v + args.nb21*(ic0 + i1) + args.nb22*i2 + args.nb23*i3;

            for (uint64_t i = tiitg; i < nb_k; i += ntg.x) {
                k_dst[i] = k_src[i];
            }
            for (uint64_t i = tiitg; i < nb_v; i += ntg.x) {
                v_dst[i] = v_src[i];
            }
        }
    }

    if (FC_flash_attn_ext_pad_has_mask) {
        if (i2 < args.ne32 && i3 < args.ne33) {
            for (int ib = i1; ib < args.ne31; ib += C) {
                device const half * mask_src = (device const half *)(mask      + args.nb31*ib + args.nb32*i2 + args.nb33*i3) + ic0;
                device       half * mask_dst = (device       half *)(mask_pad) + C*ib + C*args.ne31*i2 + C*args.ne31*args.ne32*i3;

                for (int i = tiitg; i < C; i += ntg.x) {
                    if (i >= icp) {
                        mask_dst[i] = -MAXHALF;
                    } else {
                        mask_dst[i] = mask_src[i];
                    }
                }
            }
        }
    }
}

constant int32_t FC_flash_attn_ext_blk_nqptg [[function_constant(FC_FLASH_ATTN_EXT_BLK + 24)]];
constant int32_t FC_flash_attn_ext_blk_ncpsg [[function_constant(FC_FLASH_ATTN_EXT_BLK + 25)]];

// scan the blocks of the mask that are not masked
// 0 -     masked (i.e. full of -INF, skip)
// 1 - not masked (i.e. at least one element of the mask is not -INF)
// 2 - all zero
kernel void kernel_flash_attn_ext_blk(
        constant ggml_metal_kargs_flash_attn_ext_blk & args,
        device const char * mask,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]]) {
    // block size C x Q
    const int32_t Q = FC_flash_attn_ext_blk_nqptg;
    const int32_t C = FC_flash_attn_ext_blk_ncpsg;

    constexpr short NW  = N_SIMDWIDTH;

    const int32_t i3 = tgpig[2]/args.ne32;
    const int32_t i2 = tgpig[2]%args.ne32;
    const int32_t i1 = tgpig[1];
    const int32_t i0 = tgpig[0];

    char res = i0*C + C > args.ne30 || i1*Q + Q > args.ne31 ? 1 : 0;

    device const half * mask_src = (device const half *) (mask + (i1*Q)*args.nb31 + i2*args.nb32 + i3*args.nb33) + i0*C + tiisg;

    // detailed check of the elements of the block
    if ((C > NW || Q > 1) && res == 0) {
        half mmin =  MAXHALF;
        half mmax = -MAXHALF;

        FOR_UNROLL (short j = 0; j < Q; ++j) {
            FOR_UNROLL (short ii = 0; ii < C/NW; ++ii) {
                mmin = min(mmin, mask_src[ii*NW]);
                mmax = max(mmax, mask_src[ii*NW]);
            }

            mask_src += args.nb31/2;
        }

        mmin = simd_min(mmin);
        mmax = simd_max(mmax);

        if (mmax > -MAXHALF) {
            if (mmin == 0.0 && mmax == 0.0) {
                res = 2;
            } else {
                res = 1;
            }
        }
    }

    const int32_t nblk1 = ((args.ne01 + Q - 1)/Q);
    const int32_t nblk0 = ((args.ne30 + C - 1)/C);

    if (tiisg == 0) {
        dst[((i3*args.ne32 + i2)*nblk1 + i1)*nblk0 + i0] = res;
    }
}
// compress the finite entries of each KQ mask row into a list of KV indices (ascending order),
// padded with -1 up to n_kv_max_padded (a multiple of OP_FLASH_ATTN_EXT_VEC_NCPSG)
// one threadgroup per mask row; the mask remains the single source of truth for the values
kernel void kernel_flash_attn_ext_vec_idx(
        constant ggml_metal_kargs_flash_attn_ext_vec_idx & args,
        device const half * mask,
        device       int  * idx,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiitg[[thread_index_in_threadgroup]],
        ushort3 ntg[[threads_per_threadgroup]]) {
    constexpr short NW = N_SIMDWIDTH;
    constexpr short NLOCAL = 32; // max finite positions kept in registers per thread

    const int i1 = tgpig[0];
    const int i2 = tgpig[1];
    const int i3 = tgpig[2];

    device const half * pm  = (device const half *) ((device const char *) mask + i1*args.nb31 + i2*args.nb32 + i3*args.nb33);
    device int * pidx = idx + (((int64_t)i3*args.ne32 + i2)*args.ne31 + i1)*args.n_kv_max_padded;

    const int n  = args.ne30;
    const int q  = n/ntg.x;
    const int r  = n%ntg.x;

    // each thread handles a contiguous slice of the mask row
    const int r0 = q*tiitg + min((int) tiitg, r);
    const int r1 = r0 + q + (tiitg < r ? 1 : 0);

    // count the finite entries in the slice and keep their positions in registers (single mask read)
    int cnt = 0;  // total finite entries in the slice
    int nloc = 0; // finite entries kept in registers
    int local[NLOCAL];
    for (int i = r0; i < r1; ++i) {
        if (isfinite((float) pm[i])) {
            if (nloc < NLOCAL) {
                local[nloc] = i;
                nloc++;
            }
            cnt++;
        }
    }

    const short sgitg = tiitg/NW;
    const short tiisg = tiitg%NW;

    threadgroup int tcount[8];

    // simd_sum is a collective: all lanes must evaluate it
    const int sg_sum = simd_sum(cnt);
    if (tiisg == 0) {
        tcount[sgitg] = sg_sum;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    int total = 0;
    for (short s = 0; s < ntg.x/NW; ++s) {
        total += tcount[s];
    }

    // base offset of this thread's slice in the output list (exclusive scan within the simdgroup)
    int sg_base = 0;
    for (short s = 0; s < sgitg; ++s) {
        sg_base += tcount[s];
    }

    // exclusive prefix scan of the per-thread counts within the simdgroup
    int incl = cnt;
    for (int d = 1; d < NW; d <<= 1) {
        const int v = simd_shuffle_up(incl, d);
        if (tiisg >= d) {
            incl += v;
        }
    }
    const int base = sg_base + (incl - cnt);

    // write the finite positions in order; if the hint is violated, keep only the first n_kv_max entries
    int j = 0;
    for (; j < nloc && base + j < args.n_kv_max; ++j) {
        pidx[base + j] = local[j];
    }

    // a dense mask may have more than NLOCAL finite entries in a slice; re-read the mask to write the rest
    if (cnt > nloc && base + nloc < args.n_kv_max) {
        int j2 = 0;
        for (int i = r0; i < r1; ++i) {
            if (isfinite((float) pm[i])) {
                if (j2 >= nloc) {
                    pidx[base + j2] = i;
                }
                j2++;
                if (base + j2 >= args.n_kv_max) {
                    break;
                }
            }
        }
    }

    // pad the tail of the list with -1
    const int count = min(total, args.n_kv_max);
    for (int i = count + tiitg; i < args.n_kv_max_padded; i += ntg.x) {
        pidx[i] = -1;
    }
}

constant int32_t FC_flash_attn_ext_vec_reduce_DV  [[function_constant(FC_FLASH_ATTN_EXT_VEC_REDUCE + 0)]];
constant int32_t FC_flash_attn_ext_vec_reduce_NWG [[function_constant(FC_FLASH_ATTN_EXT_VEC_REDUCE + 1)]];

kernel void kernel_flash_attn_ext_vec_reduce(
        constant ggml_metal_kargs_flash_attn_ext_vec_reduce & args,
        device  const char * htmp,
        device        char * dst,
        uint   tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
#define NWG (FC_flash_attn_ext_vec_reduce_NWG)
#define DV  (FC_flash_attn_ext_vec_reduce_DV)

    const uint64_t rid = tgpig;

    const short iwg = tiisg;

    device const float  * ss    = (device const float  *) htmp + (uint64_t)args.nrows*DV*NWG;

    float S = ss[rid*(2*NWG) + 2*iwg + 0];
    float M = ss[rid*(2*NWG) + 2*iwg + 1];

    const float m  = simd_max(M);
    const float ms = exp(M - m);

    S = simd_sum(S*ms);
    S = S == 0.0f ? 0.0f : 1.0f/S;

    const short DV4 = DV/4;

    device const float4 * htmp4 = (device const float4 *) htmp + rid*DV4*NWG;
    device       float4 * dst4  = (device       float4 *) dst  + rid*DV4;

    for (short i = sgitg; i < DV4; i += NWG) {
        const float4 v = simd_sum(htmp4[i*NWG + iwg]*ms);

        if (iwg == 0) {
            dst4[i] = v*S;
        }
    }

#undef NWG
#undef DV
}

constant short FC_lightning_indexer_nh [[function_constant(FC_LIGHTNING_INDEXER + 0)]];

template<
    typename kd4x4_t,
    short nl_k,
    void (*deq_k)(device const kd4x4_t *, short, thread half4x4 &)>
kernel void kernel_lightning_indexer(
        constant ggml_metal_kargs_lightning_indexer & args,
        device const char * q,
        device const char * k,
        device const char * w,
        device const char * m,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    constexpr short DK    = OP_LIGHTNING_INDEXER_DK;
    const     short NH    = FC_lightning_indexer_nh;
    constexpr short NHPTG = OP_LIGHTNING_INDEXER_NHPTG;
    constexpr short NKPSG = OP_LIGHTNING_INDEXER_NKPSG;
    constexpr short NSG   = OP_LIGHTNING_INDEXER_NSG;
    constexpr short NBPTG = OP_LIGHTNING_INDEXER_NBPTG;

    constexpr short DK4  = DK/4;
    constexpr short DK8  = DK/8;
    constexpr short DK16 = DK/16;

    constexpr short NK  = NKPSG*NSG; // keys    per threadgroup
    constexpr short NTG = 32*NSG;    // threads per threadgroup

    const int i_stream = tgpig.z;
    const int i_kv_0   = tgpig.x*NK;            // first key of this threadgroup
    const int i_kv     = i_kv_0 + sgitg*NKPSG;  // first key of this simdgroup

    threadgroup half sk[NK * DK16 * 16];
    threadgroup half4x4 * sk4x4 = (threadgroup half4x4 *) sk;

    for (short i = tiitg; i < NK*DK16; i += NTG) {
        const short ik  = i/DK16;
        const short i16 = i%DK16;

        half4x4 tmp;

        if (i_kv_0 + ik < args.n_kv) {
            device const kd4x4_t * kr = (device const kd4x4_t *) (k + (i_kv_0 + ik)*args.nbk2 + i_stream*args.nbk3);

            deq_k(kr + i16/nl_k, i16%nl_k, tmp);
        } else {
            FOR_UNROLL (short j = 0; j < 4; ++j) {
                tmp[j] = half4(0.0h);
            }
        }

        sk4x4[i] = tmp;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // K tile of this simdgroup, transposed to [DK, NKPSG]
    simdgroup_half8x8 mk[DK8];

    FOR_UNROLL (short i = 0; i < DK8; ++i) {
        simdgroup_load(mk[i], sk + sgitg*NKPSG*DK + 8*i, DK, 0, true);
    }

    threadgroup half4   sq4[NHPTG*DK4];
    threadgroup half  * sq = (threadgroup half *) sq4;

    threadgroup float sw [NHPTG];
    threadgroup float sqk[NSG*NHPTG*NKPSG];

    const int i_batch_0 = tgpig.y*NBPTG;
    const int n_batch   = min((int) NBPTG, args.n_batch - i_batch_0);

    for (short ib = 0; ib < n_batch; ++ib) {
        const int i_batch = i_batch_0 + ib;

        device const char * pq = q + i_batch*args.nbq2 + i_stream*args.nbq3;
        device const char * pw = w + i_batch*args.nbw1 + i_stream*args.nbw3;

        float score = 0.0f;
        float mx    = 0.0f;

        FOR_UNROLL (short i_head = 0; i_head < NH; i_head += NHPTG) {
            // stage the Q tile [DK, NHPTG] and the (prescaled) head weights, heads past NH are zero
            for (short i = tiitg; i < NHPTG*DK4; i += NTG) {
                const short ih = i/DK4;
                const short i4 = i%DK4;

                if (i_head + ih < NH) {
                    device const float4 * q4 = (device const float4 *) (pq + (i_head + ih)*args.nbq1);

                    sq4[ih*DK4 + i4] = half4(q4[i4]);
                } else {
                    sq4[ih*DK4 + i4] = half4(0.0h);
                }
            }

            if (tiitg < NHPTG) {
                const int gh = i_head + (int) tiitg;
                float wh = gh < NH ? ((device const float *) pw)[gh] : 0.0f;
                if (args.head_bonus_use_vec && gh < 4) {
                    wh *= (1.0f + args.head_bonus_vec[gh]);
                }
                sw[tiitg] = wh;
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_float8x8 mqk = make_filled_simdgroup_matrix<float, 8>(0.0f);

            FOR_UNROLL (short i = 0; i < DK8; ++i) {
                simdgroup_half8x8 mq;

                simdgroup_load(mq, sq + 8*i, DK, 0, false);
                simdgroup_multiply_accumulate(mqk, mq, mk[i], mqk);
            }

            threadgroup float * pqk = sqk + sgitg*NHPTG*NKPSG;

            simdgroup_store(mqk, pqk, NKPSG, 0, false);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            // one lane per key: ReLU, apply the head weight and accumulate over the head tile
            if (tiisg < NKPSG) {
                FOR_UNROLL (short ih = 0; ih < NHPTG; ++ih) {
                    const float vh = max(pqk[ih*NKPSG + tiisg], 0.0f)*sw[ih];
                    score += vh;
                    mx = max(mx, vh);
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (tiisg < NKPSG) {
            if (args.head_bonus_scalar != 0.0f) {
                score += args.head_bonus_scalar * mx;
            }
            const int ik = i_kv + tiisg;
            if (ik < args.n_kv) {
                device const char  * pm_c = m + i_batch*args.nbm1 + (i_stream % args.mask_ne3)*args.nbm3;
                device       float * pd   = (device float *) (dst + i_batch*args.nb1 + i_stream*args.nb3);

                if (args.mask_compact) {
                    device const int32_t * mb = (device const int32_t *) pm_c;
                    pd[ik] = (ik >= mb[0] && ik < mb[1]) ? score : -INFINITY;
                } else {
                    pd[ik] = score + (float) ((device const half *) pm_c)[ik];
                }
            }
        }
    }
}

typedef decltype(kernel_lightning_indexer<half4x4, 1, dequantize_f16>) kernel_lightning_indexer_t;

template [[host_name("kernel_lightning_indexer_f32")]]  kernel kernel_lightning_indexer_t kernel_lightning_indexer<float4x4, 1, dequantize_f32>;
template [[host_name("kernel_lightning_indexer_f16")]]  kernel kernel_lightning_indexer_t kernel_lightning_indexer<half4x4,  1, dequantize_f16>;

#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_lightning_indexer_bf16")]] kernel kernel_lightning_indexer_t kernel_lightning_indexer<bfloat4x4, 1, dequantize_bf16>;
#endif

template [[host_name("kernel_lightning_indexer_q4_0")]] kernel kernel_lightning_indexer_t kernel_lightning_indexer<block_q4_0, 2, dequantize_q4_0>;
template [[host_name("kernel_lightning_indexer_q4_1")]] kernel kernel_lightning_indexer_t kernel_lightning_indexer<block_q4_1, 2, dequantize_q4_1>;
template [[host_name("kernel_lightning_indexer_q5_0")]] kernel kernel_lightning_indexer_t kernel_lightning_indexer<block_q5_0, 2, dequantize_q5_0>;
template [[host_name("kernel_lightning_indexer_q5_1")]] kernel kernel_lightning_indexer_t kernel_lightning_indexer<block_q5_1, 2, dequantize_q5_1>;
template [[host_name("kernel_lightning_indexer_q8_0")]] kernel kernel_lightning_indexer_t kernel_lightning_indexer<block_q8_0, 2, dequantize_q8_0>;
template [[host_name("kernel_lightning_indexer_f8_e4m3")]] kernel kernel_lightning_indexer_t kernel_lightning_indexer<block_f8_e4m3, 2, dequantize_f8_e4m3>;

constant short FC_lightning_indexer_nb [[function_constant(FC_LIGHTNING_INDEXER + 1)]];

// Fast decode / small-batch Lightning Indexer (DK=128, NH<=8, NB<=8):
// - NB == 1: zero threadgroup memory, Q & W resident in registers, coalesced 256-byte bursts across 32 lanes
// - NB in 2..8: stages Q in <= 8 KB shmem and streams each K row ONCE across all NB queries (ideal for DFlash2)
template<
    typename kd4_t,
    short nl_k,
    void (*deq_k)(device const kd4_t *, short, thread float4 &)>
kernel void kernel_lightning_indexer_vec(
        constant ggml_metal_kargs_lightning_indexer & args,
        device const char * q,
        device const char * k,
        device const char * w,
        device const char * m,
        device       char * dst,
        threadgroup half4 * sq [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    constexpr short NSG       = 4;
    constexpr short NK_PER_SG = 8;
    constexpr short NK        = NSG * NK_PER_SG;

    const short NH = FC_lightning_indexer_nh;
    const short NB = FC_lightning_indexer_nb;

    const int i_stream = (int) tgpig.z;
    const int i_kv_0   = (int) tgpig.x * NK;

    if (NB == 1) {
        float4 qv[8];
        float  wv[8];

        device const char * pq = q + (int64_t) i_stream * args.nbq3;
        device const char * pw = w + (int64_t) i_stream * args.nbw3;
        FOR_UNROLL (short h = 0; h < NH; ++h) {
            qv[h] = ((device const float4 *) (pq + (int64_t) h * args.nbq1))[tiisg];
            float wh = ((device const float  *) pw)[h];
            if (args.head_bonus_use_vec && h < 4) {
                wh *= (1.0f + args.head_bonus_vec[h]);
            }
            wv[h] = wh;
        }

        device const char  * pm_c = m   + (int64_t) (i_stream % args.mask_ne3) * args.nbm3;
        device       float * pd   = (device float *) (dst + (int64_t) i_stream * args.nb3);
        const int32_t mb_p0 = args.mask_compact ? ((device const int32_t *) pm_c)[0] : 0;
        const int32_t mb_p1 = args.mask_compact ? ((device const int32_t *) pm_c)[1] : args.n_kv;

        const int ik0 = i_kv_0 + (int) sgitg * NK_PER_SG;
        for (short kk = 0; kk < NK_PER_SG; ++kk) {
            const int ik = ik0 + kk;
            if (ik >= args.n_kv) {
                break;
            }
            device const kd4_t * kr = (device const kd4_t *) (k + (int64_t) ik * args.nbk2 + (int64_t) i_stream * args.nbk3);
            float4 kv;
            deq_k(kr + tiisg / nl_k, tiisg % nl_k, kv);

            float score = 0.0f;
            float mx = 0.0f;
            FOR_UNROLL (short h = 0; h < NH; ++h) {
                const float d = simd_sum(dot(qv[h], kv));
                const float vh = max(d, 0.0f) * wv[h];
                score += vh;
                mx = max(mx, vh);
            }
            if (args.head_bonus_scalar != 0.0f) {
                score += args.head_bonus_scalar * mx;
            }
            if (tiisg == 0) {
                pd[ik] = args.mask_compact
                    ? ((ik >= mb_p0 && ik < mb_p1) ? score : -INFINITY)
                    : (score + (float) ((device const half *) pm_c)[ik]);
            }
        }
    } else {
        const short total_q = NB * NH * 32;
        for (short i = (short) tiitg; i < total_q; i += NSG * 32) {
            const short lane = i & 31;
            const short bh   = i >> 5;
            const short ib   = bh / NH;
            const short h    = bh % NH;
            device const float4 * pq = (device const float4 *) (q + (int64_t) ib * args.nbq2 + (int64_t) h * args.nbq1 + (int64_t) i_stream * args.nbq3);
            sq[i] = half4(pq[lane]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int ik0 = i_kv_0 + (int) sgitg * NK_PER_SG;
        for (short kk = 0; kk < NK_PER_SG; ++kk) {
            const int ik = ik0 + kk;
            if (ik >= args.n_kv) {
                break;
            }
            device const kd4_t * kr = (device const kd4_t *) (k + (int64_t) ik * args.nbk2 + (int64_t) i_stream * args.nbk3);
            float4 kv;
            deq_k(kr + tiisg / nl_k, tiisg % nl_k, kv);

            for (short ib = 0; ib < NB; ++ib) {
                device const float * pw = (device const float *) (w + (int64_t) ib * args.nbw1 + (int64_t) i_stream * args.nbw3);
                float score = 0.0f;
                float mx = 0.0f;
                FOR_UNROLL (short h = 0; h < NH; ++h) {
                    const float4 qh = float4(sq[(ib * NH + h) * 32 + tiisg]);
                    const float d = simd_sum(dot(qh, kv));
                    float wh = pw[h];
                    if (args.head_bonus_use_vec && h < 4) {
                        wh *= (1.0f + args.head_bonus_vec[h]);
                    }
                    const float vh = max(d, 0.0f) * wh;
                    score += vh;
                    mx = max(mx, vh);
                }
                if (args.head_bonus_scalar != 0.0f) {
                    score += args.head_bonus_scalar * mx;
                }
                if (tiisg == 0) {
                    device const char  * pm_c = m + (int64_t) ib * args.nbm1 + (int64_t) (i_stream % args.mask_ne3) * args.nbm3;
                    device       float * pd   = (device float *) (dst + (int64_t) ib * args.nb1  + (int64_t) i_stream * args.nb3);
                    if (args.mask_compact) {
                        device const int32_t * mb = (device const int32_t *) pm_c;
                        pd[ik] = (ik >= mb[0] && ik < mb[1]) ? score : -INFINITY;
                    } else {
                        pd[ik] = score + (float) ((device const half *) pm_c)[ik];
                    }
                }
            }
        }
    }
}

typedef decltype(kernel_lightning_indexer_vec<half4, 1, dequantize_f16_t4<float4>>) kernel_lightning_indexer_vec_t;

template [[host_name("kernel_lightning_indexer_vec_f32")]]     kernel kernel_lightning_indexer_vec_t kernel_lightning_indexer_vec<float4,        1, dequantize_f32_t4<float4>>;
template [[host_name("kernel_lightning_indexer_vec_f16")]]     kernel kernel_lightning_indexer_vec_t kernel_lightning_indexer_vec<half4,         1, dequantize_f16_t4<float4>>;

#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_lightning_indexer_vec_bf16")]]    kernel kernel_lightning_indexer_vec_t kernel_lightning_indexer_vec<bfloat4,       1, dequantize_bf16_t4<float4>>;
#endif

template [[host_name("kernel_lightning_indexer_vec_q4_0")]]    kernel kernel_lightning_indexer_vec_t kernel_lightning_indexer_vec<block_q4_0,    8, dequantize_q4_0_t4<float4>>;
template [[host_name("kernel_lightning_indexer_vec_q4_1")]]    kernel kernel_lightning_indexer_vec_t kernel_lightning_indexer_vec<block_q4_1,    8, dequantize_q4_1_t4<float4>>;
template [[host_name("kernel_lightning_indexer_vec_q5_0")]]    kernel kernel_lightning_indexer_vec_t kernel_lightning_indexer_vec<block_q5_0,    8, dequantize_q5_0_t4<float4>>;
template [[host_name("kernel_lightning_indexer_vec_q5_1")]]    kernel kernel_lightning_indexer_vec_t kernel_lightning_indexer_vec<block_q5_1,    8, dequantize_q5_1_t4<float4>>;
template [[host_name("kernel_lightning_indexer_vec_q8_0")]]    kernel kernel_lightning_indexer_vec_t kernel_lightning_indexer_vec<block_q8_0,    8, dequantize_q8_0_t4<float4>>;
template [[host_name("kernel_lightning_indexer_vec_f8_e4m3")]] kernel kernel_lightning_indexer_vec_t kernel_lightning_indexer_vec<block_f8_e4m3, 8, dequantize_f8_e4m3_t4<float4>>;

// Direct-register Apple9 FP16xFP16->FP32 simdgroup_matrix (K x Q^T) Q8_0 Lightning Indexer (DK=128, NH=4):
// - Full 2x Apple9 FP16 MMA rate (simdgroup_half8x8 x simdgroup_half8x8 -> simdgroup_float8x8)
// - Unpacks block_q8_0 straight into simdgroup_half8x8 via exact 1024+u8 bit-trick
// - Stages Q ONCE in threadgroup half2 (<= 8 KB), zero barriers inside K_CHUNKS loop!
// - Parallel mp[RT] accumulators hide 4-cycle MMA latency completely!
// - Reduces all 4 ReLU-weighted heads in registers via ONE simd_shuffle_xor(s, 1)!
inline short li_mma_lane_fm(ushort l) { return ((l >> 2) & 4) + ((l >> 1) & 3); }
inline short li_mma_lane_fn(ushort l) { return ((l >> 2) & 2) * 2 + (l & 1) * 2; }

inline half2 li_q8_frag(ushort4 q_prep, short s) {
    constexpr ushort mma_f16_1024_bits = 0x6400;
    constexpr half   q_bias            = 1024.0h + 128.0h;
    const ushort2 w  = (s < 2) ? q_prep.xy : q_prep.zw;
    const ushort2 qq = ((s & 1) == 0) ? w : (w >> 8);
    return as_type<half2>((qq & 0x00FFu) | mma_f16_1024_bits) - q_bias;
}

inline half2 li_q4_frag(ushort4 q_nib, short s) {
    constexpr ushort mma_f16_1024_bits = 0x6400;
    constexpr half   q_bias            = 1024.0h + 8.0h;
    const ushort2 w  = (s < 2) ? q_nib.xy : q_nib.zw;
    const ushort2 qq = ((s & 1) == 0) ? w : (w >> 8);
    return as_type<half2>((qq & 0x000Fu) | mma_f16_1024_bits) - q_bias;
}

template<short RT, short K_CHUNKS>
kernel void kernel_lightning_indexer_mma_q8_0(
        constant ggml_metal_kargs_lightning_indexer & args,
        device const char * q,
        device const char * k,
        device const char * w,
        device const char * m,
        device       char * dst,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr short NSG    = 4;
    constexpr short NK     = NSG * 8; // 32 keys/chunk
    constexpr short US_BLK = 17;      // sizeof(block_q8_0)/2

    if (args.n_kv <= 0 || args.n_batch <= 0) {
        return;
    }

    const int i_stream  = (int) tgpig.z;
    const int i_batch_0 = (int) tgpig.y * (2 * RT);
    const int i_kv_tg   = (int) tgpig.x * (NK * K_CHUNKS);

    const int64_t q_stream_off = (int64_t) i_stream * args.nbq3;
    const int64_t k_stream_off = (int64_t) i_stream * args.nbk3;
    const int64_t w_stream_off = (int64_t) i_stream * args.nbw3;
    const int64_t m_stream_off = (int64_t) (i_stream % args.mask_ne3) * args.nbm3;
    const int64_t d_stream_off = (int64_t) i_stream * args.nb3;

    // Stage Q[2*RT*4][64] as half2 ONCE for all K_CHUNKS (<= 8 KB!)
    threadgroup half2 sq[2 * RT * 4][64];
    constexpr ushort total_q4 = 2 * RT * 4 * 32;
    for (ushort i = tiitg; i < total_q4; i += NSG * 32) {
        const ushort row = i >> 5;
        const ushort c4  = i & 31;
        const int ib = min(i_batch_0 + (int) (row >> 2), args.n_batch - 1);
        const int h  = (int) (row & 3);
        const float4 qv = ((device const float4 *) (q + (int64_t) ib * args.nbq2 + (int64_t) h * args.nbq1 + q_stream_off))[c4];
        sq[row][2 * c4 + 0] = half2(qv.x, qv.y);
        sq[row][2 * c4 + 1] = half2(qv.z, qv.w);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const short fm          = li_mma_lane_fm(tiisg);
    const short fn          = li_mma_lane_fn(tiisg);
    const short tok_in_tile = fn >> 2;  // 0 or 1
    const short h0          = fn & 2;   // 0 or 2
    const short h1          = h0 + 1;   // 1 or 3
    const short a_off       = 1 + 2 * fn;
    const short b_off2      = (8 * (fm >> 1) + 2 * (fm & 1)) >> 1; // in half2s!

    int   ib_real[RT];
    float w0[RT];
    float w1[RT];
    int   mb_p0[RT];
    int   mb_p1[RT];

    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
        ib_real[rt] = i_batch_0 + 2 * rt + tok_in_tile;
        const int ib = min(ib_real[rt], args.n_batch - 1);

        device const float * pw = (device const float *) (w + (int64_t) ib * args.nbw1 + w_stream_off);
        w0[rt] = args.head_bonus_use_vec ? (pw[h0] * (1.0f + args.head_bonus_vec[h0])) : pw[h0];
        w1[rt] = args.head_bonus_use_vec ? (pw[h1] * (1.0f + args.head_bonus_vec[h1])) : pw[h1];

        if (args.mask_compact) {
            device const int32_t * mb = (device const int32_t *) (m + (int64_t) ib * args.nbm1 + m_stream_off);
            mb_p0[rt] = mb[0];
            mb_p1[rt] = mb[1];
        } else {
            mb_p0[rt] = 0;
            mb_p1[rt] = args.n_kv;
        }
    }

    for (short c = 0; c < K_CHUNKS; ++c) {
        const int ik0 = i_kv_tg + (c * NSG + (int) sgitg) * 8;
        if (ik0 >= args.n_kv) {
            break;
        }

        const int ik_real    = ik0 + (int) fm;
        const int ik_clamped = min(ik_real, args.n_kv - 1);
        device const ushort * k_u16 = (device const ushort *) (k + (int64_t) ik_clamped * args.nbk2 + k_stream_off) + a_off;

        float acc[RT][2] = {};

        // Software-pipeline block ib+1 load behind block ib MMA!
        // Coalesced 64-bit packed_ushort4 load (block_q8_0 is 2B-aligned; avoids 4 scalar u16 loads).
        ushort4 q_cur = ushort4(*(device const packed_ushort4 *) k_u16);
        float   d_cur = (float) as_type<half>(*(k_u16 - a_off));

        FOR_UNROLL (short ib = 0; ib < 4; ++ib) {
            const ushort4 q_prep = q_cur ^ ushort4(0x8080u);
            const float   d_k    = d_cur;

            if (ib + 1 < 4) {
                device const ushort * qs_n = k_u16 + (ib + 1) * US_BLK;
                q_cur = ushort4(*(device const packed_ushort4 *) qs_n);
                d_cur = (float) as_type<half>(*(qs_n - a_off));
            }

            const short q_idx0 = ib * 16 + b_off2;
            const short q_idx1 = q_idx0 + 2;

            simdgroup_float8x8 mp[RT];
            FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                mp[rt] = make_filled_simdgroup_matrix<float, 8>(0.0f);
            }

            FOR_UNROLL (short p = 0; p < 2; ++p) {
                const short q_idx = (p == 0) ? q_idx0 : q_idx1;
                const half2 ha0 = li_q8_frag(q_prep, 2 * p + 0);
                const half2 ha1 = li_q8_frag(q_prep, 2 * p + 1);
                simdgroup_half8x8 ma0, ma1;
                ma0.thread_elements()[0] = ha0.x;
                ma0.thread_elements()[1] = ha0.y;
                ma1.thread_elements()[0] = ha1.x;
                ma1.thread_elements()[1] = ha1.y;

                FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                    const short r0 = (2 * rt + tok_in_tile) * 4 + h0;
                    const half2 v0 = sq[r0][q_idx];
                    const half2 v1 = sq[r0 + 1][q_idx];
                    simdgroup_half8x8 mb0, mb1;
                    mb0.thread_elements()[0] = v0.x;
                    mb0.thread_elements()[1] = v1.x;
                    mb1.thread_elements()[0] = v0.y;
                    mb1.thread_elements()[1] = v1.y;
                    simdgroup_multiply_accumulate(mp[rt], ma0, mb0, mp[rt]);
                    simdgroup_multiply_accumulate(mp[rt], ma1, mb1, mp[rt]);
                }
            }

            FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                acc[rt][0] = fma(d_k, mp[rt].thread_elements()[0], acc[rt][0]);
                acc[rt][1] = fma(d_k, mp[rt].thread_elements()[1], acc[rt][1]);
            }
        }

        // Reduce 4 heads per token in ONE shuffle (flips bit 0: pairs h={0,1} with h={2,3})
        FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
            const float v0 = max(acc[rt][0], 0.0f) * w0[rt];
            const float v1 = max(acc[rt][1], 0.0f) * w1[rt];
            float score = v0 + v1;
            score += simd_shuffle_xor(score, 1);
            if (args.head_bonus_scalar != 0.0f) {
                float mx = max(0.0f, max(v0, v1));
                mx = max(mx, simd_shuffle_xor(mx, 1));
                score += args.head_bonus_scalar * mx;
            }

            if ((tiisg & 1) == 0 && ik_real < args.n_kv && ib_real[rt] < args.n_batch) {
                device float * pd = (device float *) (dst + (int64_t) ib_real[rt] * args.nb1 + d_stream_off);
                if (args.mask_compact) {
                    pd[ik_real] = (ik_real >= mb_p0[rt] && ik_real < mb_p1[rt]) ? score : -INFINITY;
                } else {
                    device const half * pm = (device const half *) (m + (int64_t) ib_real[rt] * args.nbm1 + m_stream_off);
                    pd[ik_real] = score + (float) pm[ik_real];
                }
            }
        }
    }
}

// Prefill Apple9 FP16xFP16->FP32 simdgroup_matrix Q8_0 Lightning Indexer (DK=128, NH=4, NB > 8):
// Keeps only 8.7 KB TG memory (<16 KB -> 3 TGs/core!) by holding 32 Q8_0 K vectors in 12 regs/lane
// across 64 query tokens (8 steps x 8 tokens/step = 8x less DRAM K traffic!) + causal early-exit!
kernel void kernel_lightning_indexer_mma_prefill_q8_0(
        constant ggml_metal_kargs_lightning_indexer & args,
        device const char * q,
        device const char * k,
        device const char * w,
        device const char * m,
        device       char * dst,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr short NSG    = 4;
    constexpr short NK     = NSG * 8; // 32 keys/TG
    constexpr short RT     = 4;       // 8 tokens/step
    constexpr short STEPS  = 8;       // 64 tokens/TG
    constexpr short NB_TG  = RT * 2 * STEPS;
    constexpr short US_BLK = 17;

    if (args.n_kv <= 0 || args.n_batch <= 0) {
        return;
    }

    const int i_stream  = (int) tgpig.z;
    const int i_kv_0    = (int) tgpig.x * NK;
    const int i_batch_0 = (int) tgpig.y * NB_TG;

    const int64_t q_stream_off = (int64_t) i_stream * args.nbq3;
    const int64_t k_stream_off = (int64_t) i_stream * args.nbk3;
    const int64_t w_stream_off = (int64_t) i_stream * args.nbw3;
    const int64_t m_stream_off = (int64_t) (i_stream % args.mask_ne3) * args.nbm3;
    const int64_t d_stream_off = (int64_t) i_stream * args.nb3;

    threadgroup int2 all_bounds[NB_TG];
    threadgroup uint sg_vis[2];

    if (args.mask_compact) {
        bool vis = false;
        if (tiitg < NB_TG) {
            const int ib = i_batch_0 + (int) tiitg;
            if (ib < args.n_batch) {
                device const int32_t * mb = (device const int32_t *) (m + (int64_t) ib * args.nbm1 + m_stream_off);
                const int2 bnd = int2(mb[0], mb[1]);
                all_bounds[tiitg] = bnd;
                vis = (i_kv_0 < bnd.y && i_kv_0 + NK > bnd.x);
            } else {
                all_bounds[tiitg] = int2(0, 0);
            }
            const bool any_sg = simd_any(vis);
            if (tiisg == 0) {
                sg_vis[sgitg] = any_sg ? 1u : 0u;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if ((sg_vis[0] | sg_vis[1]) == 0u) {
            const int n_tok_rem = min((int) NB_TG, args.n_batch - i_batch_0);
            for (int idx = (int) tiitg; idx < n_tok_rem * NK; idx += NSG * 32) {
                const int tok = idx / NK;
                const int kvl = idx % NK;
                const int ik  = i_kv_0 + kvl;
                if (ik < args.n_kv) {
                    device float * pd = (device float *) (dst + (int64_t) (i_batch_0 + tok) * args.nb1 + d_stream_off);
                    pd[ik] = -INFINITY;
                }
            }
            return;
        }
    }

    const short fm          = li_mma_lane_fm(tiisg);
    const short fn          = li_mma_lane_fn(tiisg);
    const short tok_in_tile = fn >> 2;
    const short h0          = fn & 2;
    const short h1          = h0 + 1;
    const short a_off       = 1 + 2 * fn;
    const short b_off2      = (8 * (fm >> 1) + 2 * (fm & 1)) >> 1;

    const int ik_real    = i_kv_0 + (int) sgitg * 8 + (int) fm;
    const int ik_clamped = min(ik_real, args.n_kv - 1);
    device const ushort * k_u16 = (device const ushort *) (k + (int64_t) ik_clamped * args.nbk2 + k_stream_off) + a_off;

    // Load & prep ALL 4 block_q8_0 blocks ONCE into 12 regs/lane across all 64 query tokens!
    ushort4 kq[4];
    float   kd[4];
    FOR_UNROLL (short ib = 0; ib < 4; ++ib) {
        device const ushort * qs = k_u16 + ib * US_BLK;
        kq[ib] = ushort4(qs[0], qs[1], qs[2], qs[3]) ^ ushort4(0x8080u);
        kd[ib] = (float) as_type<half>(*(qs - a_off));
    }

    threadgroup half2 sq[32][64]; // 8,192 B (total TG smem = 8.7 KB -> 3 TGs/core!)

    for (short step = 0; step < STEPS; ++step) {
        const int step_tok_off = step * (2 * RT);
        const int step_batch_0 = i_batch_0 + step_tok_off;
        if (step_batch_0 >= args.n_batch) {
            break;
        }

        if (args.mask_compact) {
            bool any_step = false;
            FOR_UNROLL (short t = 0; t < 2 * RT; ++t) {
                const int2 bnd = all_bounds[step_tok_off + t];
                if (i_kv_0 < bnd.y && i_kv_0 + NK > bnd.x) {
                    any_step = true;
                }
            }
            if (!any_step) {
                if ((tiisg & 1) == 0 && ik_real < args.n_kv) {
                    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                        const int ib_r = step_batch_0 + 2 * rt + tok_in_tile;
                        if (ib_r < args.n_batch) {
                            device float * pd = (device float *) (dst + (int64_t) ib_r * args.nb1 + d_stream_off);
                            pd[ik_real] = -INFINITY;
                        }
                    }
                }
                continue;
            }
        }

        // Stage 8 tokens' Q as half2 (8 float4 loads/thread across 128 threads)
        for (ushort i = tiitg; i < 32 * 32; i += NSG * 32) {
            const ushort row = i >> 5;
            const ushort c4  = i & 31;
            const int ib = min(step_batch_0 + (int) (row >> 2), args.n_batch - 1);
            const int h  = (int) (row & 3);
            const float4 qv = ((device const float4 *) (q + (int64_t) ib * args.nbq2 + (int64_t) h * args.nbq1 + q_stream_off))[c4];
            sq[row][2 * c4 + 0] = half2(qv.x, qv.y);
            sq[row][2 * c4 + 1] = half2(qv.z, qv.w);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float acc[RT][2] = {};

        FOR_UNROLL (short ib = 0; ib < 4; ++ib) {
            const short q_idx0 = ib * 16 + b_off2;
            const short q_idx1 = q_idx0 + 2;

            half2 b0[RT][2];
            half2 b1[RT][2];
            FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                const short r0 = (2 * rt + tok_in_tile) * 4 + h0;
                const short r1 = r0 + 1;
                b0[rt][0] = sq[r0][q_idx0];
                b1[rt][0] = sq[r0][q_idx1];
                b0[rt][1] = sq[r1][q_idx0];
                b1[rt][1] = sq[r1][q_idx1];
            }

            simdgroup_float8x8 mp[RT];
            FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                mp[rt] = make_filled_simdgroup_matrix<float, 8>(0.0f);
            }

            FOR_UNROLL (short s = 0; s < 4; ++s) {
                const half2 h = li_q8_frag(kq[ib], s);
                simdgroup_half8x8 ma;
                ma.thread_elements()[0] = h.x;
                ma.thread_elements()[1] = h.y;

                FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                    const half2 v0 = (s >= 2) ? b1[rt][0] : b0[rt][0];
                    const half2 v1 = (s >= 2) ? b1[rt][1] : b0[rt][1];
                    simdgroup_half8x8 mb;
                    mb.thread_elements()[0] = ((s & 1) != 0) ? v0.y : v0.x;
                    mb.thread_elements()[1] = ((s & 1) != 0) ? v1.y : v1.x;
                    simdgroup_multiply_accumulate(mp[rt], ma, mb, mp[rt]);
                }
            }

            FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                acc[rt][0] = fma(kd[ib], mp[rt].thread_elements()[0], acc[rt][0]);
                acc[rt][1] = fma(kd[ib], mp[rt].thread_elements()[1], acc[rt][1]);
            }
        }

        FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
            const int ib_r  = step_batch_0 + 2 * rt + tok_in_tile;
            const int ib_cl = min(ib_r, args.n_batch - 1);
            device const float * pw = (device const float *) (w + (int64_t) ib_cl * args.nbw1 + w_stream_off);

            const float wh0 = args.head_bonus_use_vec ? (pw[h0] * (1.0f + args.head_bonus_vec[h0])) : pw[h0];
            const float wh1 = args.head_bonus_use_vec ? (pw[h1] * (1.0f + args.head_bonus_vec[h1])) : pw[h1];
            const float v0  = max(acc[rt][0], 0.0f) * wh0;
            const float v1  = max(acc[rt][1], 0.0f) * wh1;
            float score = v0 + v1;
            score += simd_shuffle_xor(score, 1);
            if (args.head_bonus_scalar != 0.0f) {
                float mx = max(0.0f, max(v0, v1));
                mx = max(mx, simd_shuffle_xor(mx, 1));
                score += args.head_bonus_scalar * mx;
            }

            if ((tiisg & 1) == 0 && ik_real < args.n_kv && ib_r < args.n_batch) {
                device float * pd = (device float *) (dst + (int64_t) ib_r * args.nb1 + d_stream_off);
                if (args.mask_compact) {
                    const int2 bnd = all_bounds[step_tok_off + 2 * rt + tok_in_tile];
                    pd[ik_real] = (ik_real >= bnd.x && ik_real < bnd.y) ? score : -INFINITY;
                } else {
                    device const half * pm = (device const half *) (m + (int64_t) ib_r * args.nbm1 + m_stream_off);
                    pd[ik_real] = score + (float) pm[ik_real];
                }
            }
        }

        if (step + 1 < STEPS) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

typedef decltype(kernel_lightning_indexer_mma_q8_0<1, 4>) kernel_lightning_indexer_mma_q8_0_t;

template [[host_name("kernel_lightning_indexer_mma_q8_0_rt1_kc4")]] kernel kernel_lightning_indexer_mma_q8_0_t kernel_lightning_indexer_mma_q8_0<1, 4>;
template [[host_name("kernel_lightning_indexer_mma_q8_0_rt2_kc4")]] kernel kernel_lightning_indexer_mma_q8_0_t kernel_lightning_indexer_mma_q8_0<2, 4>;
template [[host_name("kernel_lightning_indexer_mma_q8_0_rt3_kc4")]] kernel kernel_lightning_indexer_mma_q8_0_t kernel_lightning_indexer_mma_q8_0<3, 4>;
template [[host_name("kernel_lightning_indexer_mma_q8_0_rt4_kc4")]] kernel kernel_lightning_indexer_mma_q8_0_t kernel_lightning_indexer_mma_q8_0<4, 4>;

// Patch 0051: Direct-register Apple9 FP16xFP16->FP32 simdgroup_matrix Q4_0 Lightning Indexer (DK=128, NH=4):
// 72 B/key vs 136 B/key for Q8_0 (1.89x less LPDDR5 bandwidth & K_idx UMA footprint!).
// block_q4_0 stores elements 0..15 in low nibbles of qs[0..15] and 16..31 in high nibbles:
//   fn=0,4 -> qs_u16[0..3] (a_off=1), fn=2,6 -> qs_u16[4..7] (a_off=5), nib_shift=(fn & 4).
template<short RT, short K_CHUNKS>
kernel void kernel_lightning_indexer_mma_q4_0(
        constant ggml_metal_kargs_lightning_indexer & args,
        device const char * q,
        device const char * k,
        device const char * w,
        device const char * m,
        device       char * dst,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr short NSG    = 4;
    constexpr short NK     = NSG * 8; // 32 keys/chunk
    constexpr short US_BLK = 9;       // sizeof(block_q4_0)/2 = 18/2

    if (args.n_kv <= 0 || args.n_batch <= 0) {
        return;
    }

    const int i_stream  = (int) tgpig.z;
    const int i_batch_0 = (int) tgpig.y * (2 * RT);
    const int i_kv_tg   = (int) tgpig.x * (NK * K_CHUNKS);

    const int64_t q_stream_off = (int64_t) i_stream * args.nbq3;
    const int64_t k_stream_off = (int64_t) i_stream * args.nbk3;
    const int64_t w_stream_off = (int64_t) i_stream * args.nbw3;
    const int64_t m_stream_off = (int64_t) (i_stream % args.mask_ne3) * args.nbm3;
    const int64_t d_stream_off = (int64_t) i_stream * args.nb3;

    // Stage Q[2*RT*4][64] as half2 + per-token weights/bounds ONCE for all K_CHUNKS (frees regs!)
    threadgroup half2 sq[2 * RT * 4][64];
    threadgroup float sw[2 * RT][4];
    threadgroup int2  smb[2 * RT];
    constexpr ushort total_q4 = 2 * RT * 4 * 32;
    for (ushort i = tiitg; i < total_q4; i += NSG * 32) {
        const ushort row = i >> 5;
        const ushort c4  = i & 31;
        const int ib = min(i_batch_0 + (int) (row >> 2), args.n_batch - 1);
        const int h  = (int) (row & 3);
        const float4 qv = ((device const float4 *) (q + (int64_t) ib * args.nbq2 + (int64_t) h * args.nbq1 + q_stream_off))[c4];
        sq[row][2 * c4 + 0] = half2(qv.x, qv.y);
        sq[row][2 * c4 + 1] = half2(qv.z, qv.w);
    }
    if (tiitg < 2 * RT) {
        const int ib = min(i_batch_0 + (int) tiitg, args.n_batch - 1);
        device const float * pw = (device const float *) (w + (int64_t) ib * args.nbw1 + w_stream_off);
        sw[tiitg][0] = args.head_bonus_use_vec ? (pw[0] * (1.0f + args.head_bonus_vec[0])) : pw[0];
        sw[tiitg][1] = args.head_bonus_use_vec ? (pw[1] * (1.0f + args.head_bonus_vec[1])) : pw[1];
        sw[tiitg][2] = args.head_bonus_use_vec ? (pw[2] * (1.0f + args.head_bonus_vec[2])) : pw[2];
        sw[tiitg][3] = args.head_bonus_use_vec ? (pw[3] * (1.0f + args.head_bonus_vec[3])) : pw[3];
        if (args.mask_compact) {
            device const int32_t * mb = (device const int32_t *) (m + (int64_t) ib * args.nbm1 + m_stream_off);
            smb[tiitg] = int2(mb[0], mb[1]);
        } else {
            smb[tiitg] = int2(0, args.n_kv);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const short  fm          = li_mma_lane_fm(tiisg);
    const short  fn          = li_mma_lane_fn(tiisg);
    const short  tok_in_tile = fn >> 2;
    const short  h0          = fn & 2;
    const short  h1          = h0 + 1;
    const short  a_off       = 1 + 2 * (fn & 2);
    const ushort nib_shift   = (ushort) (fn & 4);
    const short  b_off2      = (8 * (fm >> 1) + 2 * (fm & 1)) >> 1;

    for (short c = 0; c < K_CHUNKS; ++c) {
        const int ik0 = i_kv_tg + (c * NSG + (int) sgitg) * 8;
        if (ik0 >= args.n_kv) {
            break;
        }

        const int ik_real    = ik0 + (int) fm;
        const int ik_clamped = min(ik_real, args.n_kv - 1);
        device const ushort * k_u16 = (device const ushort *) (k + (int64_t) ik_clamped * args.nbk2 + k_stream_off) + a_off;

        float acc[RT][2] = {};

        ushort4 q_cur = ushort4(*(device const packed_ushort4 *) k_u16);
        float   d_cur = (float) as_type<half>(*(k_u16 - a_off));

        FOR_UNROLL (short ib = 0; ib < 4; ++ib) {
            const ushort4 q_nib = q_cur >> nib_shift;
            const float   d_k   = d_cur;

            if (ib + 1 < 4) {
                device const ushort * qs_n = k_u16 + (ib + 1) * US_BLK;
                q_cur = ushort4(*(device const packed_ushort4 *) qs_n);
                d_cur = (float) as_type<half>(*(qs_n - a_off));
            }

            const short q_idx0 = ib * 16 + b_off2;
            const short q_idx1 = q_idx0 + 2;

            simdgroup_float8x8 mp[RT];
            FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                mp[rt] = make_filled_simdgroup_matrix<float, 8>(0.0f);
            }

            FOR_UNROLL (short p = 0; p < 2; ++p) {
                const short q_idx = (p == 0) ? q_idx0 : q_idx1;
                const half2 ha0 = li_q4_frag(q_nib, 2 * p + 0);
                const half2 ha1 = li_q4_frag(q_nib, 2 * p + 1);
                simdgroup_half8x8 ma0, ma1;
                ma0.thread_elements()[0] = ha0.x;
                ma0.thread_elements()[1] = ha0.y;
                ma1.thread_elements()[0] = ha1.x;
                ma1.thread_elements()[1] = ha1.y;

                FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                    const short r0 = (2 * rt + tok_in_tile) * 4 + h0;
                    const half2 v0 = sq[r0][q_idx];
                    const half2 v1 = sq[r0 + 1][q_idx];
                    simdgroup_half8x8 mb0, mb1;
                    mb0.thread_elements()[0] = v0.x;
                    mb0.thread_elements()[1] = v1.x;
                    mb1.thread_elements()[0] = v0.y;
                    mb1.thread_elements()[1] = v1.y;
                    simdgroup_multiply_accumulate(mp[rt], ma0, mb0, mp[rt]);
                    simdgroup_multiply_accumulate(mp[rt], ma1, mb1, mp[rt]);
                }
            }

            FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                acc[rt][0] = fma(d_k, mp[rt].thread_elements()[0], acc[rt][0]);
                acc[rt][1] = fma(d_k, mp[rt].thread_elements()[1], acc[rt][1]);
            }
        }

        FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
            const short loc_t = 2 * rt + tok_in_tile;
            const int   ib_r  = i_batch_0 + (int) loc_t;
            const float v0 = max(acc[rt][0], 0.0f) * sw[loc_t][h0];
            const float v1 = max(acc[rt][1], 0.0f) * sw[loc_t][h1];
            float score = v0 + v1;
            score += simd_shuffle_xor(score, 1);
            if (args.head_bonus_scalar != 0.0f) {
                float mx = max(0.0f, max(v0, v1));
                mx = max(mx, simd_shuffle_xor(mx, 1));
                score += args.head_bonus_scalar * mx;
            }

            if ((tiisg & 1) == 0 && ik_real < args.n_kv && ib_r < args.n_batch) {
                device float * pd = (device float *) (dst + (int64_t) ib_r * args.nb1 + d_stream_off);
                if (args.mask_compact) {
                    const int2 bnd = smb[loc_t];
                    pd[ik_real] = (ik_real >= bnd.x && ik_real < bnd.y) ? score : -INFINITY;
                } else {
                    device const half * pm = (device const half *) (m + (int64_t) ib_r * args.nbm1 + m_stream_off);
                    pd[ik_real] = score + (float) pm[ik_real];
                }
            }
        }
    }
}

kernel void kernel_lightning_indexer_mma_prefill_q4_0(
        constant ggml_metal_kargs_lightning_indexer & args,
        device const char * q,
        device const char * k,
        device const char * w,
        device const char * m,
        device       char * dst,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr short NSG    = 8;
    constexpr short NK     = NSG * 8;
    constexpr short RT     = 4;
    constexpr short STEPS  = 8;
    constexpr short NB_TG  = RT * 2 * STEPS;
    constexpr short US_BLK = 9;

    if (args.n_kv <= 0 || args.n_batch <= 0) {
        return;
    }

    const int i_stream  = (int) tgpig.z;
    const int i_kv_0    = (int) tgpig.x * NK;
    const int i_batch_0 = (int) tgpig.y * NB_TG;

    const int64_t q_stream_off = (int64_t) i_stream * args.nbq3;
    const int64_t k_stream_off = (int64_t) i_stream * args.nbk3;
    const int64_t w_stream_off = (int64_t) i_stream * args.nbw3;
    const int64_t m_stream_off = (int64_t) (i_stream % args.mask_ne3) * args.nbm3;
    const int64_t d_stream_off = (int64_t) i_stream * args.nb3;

    threadgroup int2 all_bounds[NB_TG];
    threadgroup uint sg_vis[2];

    if (args.mask_compact) {
        bool vis = false;
        if (tiitg < NB_TG) {
            const int ib = i_batch_0 + (int) tiitg;
            if (ib < args.n_batch) {
                device const int32_t * mb = (device const int32_t *) (m + (int64_t) ib * args.nbm1 + m_stream_off);
                const int2 bnd = int2(mb[0], mb[1]);
                all_bounds[tiitg] = bnd;
                vis = (i_kv_0 < bnd.y && i_kv_0 + NK > bnd.x);
            } else {
                all_bounds[tiitg] = int2(0, 0);
            }
            const bool any_sg = simd_any(vis);
            if (tiisg == 0) {
                sg_vis[sgitg] = any_sg ? 1u : 0u;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if ((sg_vis[0] | sg_vis[1]) == 0u) {
            const int n_tok_rem = min((int) NB_TG, args.n_batch - i_batch_0);
            for (int idx = (int) tiitg; idx < n_tok_rem * NK; idx += NSG * 32) {
                const int tok = idx / NK;
                const int kvl = idx % NK;
                const int ik  = i_kv_0 + kvl;
                if (ik < args.n_kv) {
                    device float * pd = (device float *) (dst + (int64_t) (i_batch_0 + tok) * args.nb1 + d_stream_off);
                    pd[ik] = -INFINITY;
                }
            }
            return;
        }
    }

    const short  fm          = li_mma_lane_fm(tiisg);
    const short  fn          = li_mma_lane_fn(tiisg);
    const short  tok_in_tile = fn >> 2;
    const short  h0          = fn & 2;
    const short  h1          = h0 + 1;
    const short  a_off       = 1 + 2 * (fn & 2);
    const ushort nib_shift   = (ushort) (fn & 4);
    const short  b_off2      = (8 * (fm >> 1) + 2 * (fm & 1)) >> 1;

    const int ik_real    = i_kv_0 + (int) sgitg * 8 + (int) fm;
    const int ik_clamped = min(ik_real, args.n_kv - 1);
    device const ushort * k_u16 = (device const ushort *) (k + (int64_t) ik_clamped * args.nbk2 + k_stream_off) + a_off;

    ushort4 kq[4];
    float   kd[4];
    FOR_UNROLL (short ib = 0; ib < 4; ++ib) {
        device const ushort * qs = k_u16 + ib * US_BLK;
        kq[ib] = ushort4(*(device const packed_ushort4 *) qs) >> nib_shift;
        kd[ib] = (float) as_type<half>(*(qs - a_off));
    }

    threadgroup half2 sq[32][64];
    threadgroup float sw[8][4];

    for (short step = 0; step < STEPS; ++step) {
        const int step_tok_off = step * (2 * RT);
        const int step_batch_0 = i_batch_0 + step_tok_off;
        if (step_batch_0 >= args.n_batch) {
            break;
        }

        if (args.mask_compact) {
            bool any_step = false;
            FOR_UNROLL (short t = 0; t < 2 * RT; ++t) {
                const int2 bnd = all_bounds[step_tok_off + t];
                if (i_kv_0 < bnd.y && i_kv_0 + NK > bnd.x) {
                    any_step = true;
                }
            }
            if (!any_step) {
                if ((tiisg & 1) == 0 && ik_real < args.n_kv) {
                    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                        const int ib_r = step_batch_0 + 2 * rt + tok_in_tile;
                        if (ib_r < args.n_batch) {
                            device float * pd = (device float *) (dst + (int64_t) ib_r * args.nb1 + d_stream_off);
                            pd[ik_real] = -INFINITY;
                        }
                    }
                }
                continue;
            }
        }

        for (ushort i = tiitg; i < 32 * 32; i += NSG * 32) {
            const ushort row = i >> 5;
            const ushort c4  = i & 31;
            const int ib = min(step_batch_0 + (int) (row >> 2), args.n_batch - 1);
            const int h  = (int) (row & 3);
            const float4 qv = ((device const float4 *) (q + (int64_t) ib * args.nbq2 + (int64_t) h * args.nbq1 + q_stream_off))[c4];
            sq[row][2 * c4 + 0] = half2(qv.x, qv.y);
            sq[row][2 * c4 + 1] = half2(qv.z, qv.w);
        }
        if (tiitg < 32) {
            const ushort tok = tiitg >> 2;
            const ushort h   = tiitg & 3;
            const int ib_cl  = min(step_batch_0 + (int) tok, args.n_batch - 1);
            device const float * pw = (device const float *) (w + (int64_t) ib_cl * args.nbw1 + w_stream_off);
            const float wv = pw[h];
            sw[tok][h] = args.head_bonus_use_vec ? (wv * (1.0f + args.head_bonus_vec[h])) : wv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float acc[RT][2] = {};

        FOR_UNROLL (short ib = 0; ib < 4; ++ib) {
            const short q_idx0 = ib * 16 + b_off2;

            simdgroup_float8x8 mp[RT];
            FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                mp[rt] = make_filled_simdgroup_matrix<float, 8>(0.0f);
            }

            FOR_UNROLL (short p = 0; p < 2; ++p) {
                const short q_idx = q_idx0 + 2 * p;
                const half2 h_even = li_q4_frag(kq[ib], 2 * p);
                const half2 h_odd  = li_q4_frag(kq[ib], 2 * p + 1);
                simdgroup_half8x8 ma0, ma1;
                ma0.thread_elements()[0] = h_even.x;
                ma0.thread_elements()[1] = h_even.y;
                ma1.thread_elements()[0] = h_odd.x;
                ma1.thread_elements()[1] = h_odd.y;

                FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                    const short r0 = (2 * rt + tok_in_tile) * 4 + h0;
                    const half2 v0 = sq[r0][q_idx];
                    const half2 v1 = sq[r0 + 1][q_idx];
                    simdgroup_half8x8 mb0, mb1;
                    mb0.thread_elements()[0] = v0.x;
                    mb0.thread_elements()[1] = v1.x;
                    simdgroup_multiply_accumulate(mp[rt], ma0, mb0, mp[rt]);
                    mb1.thread_elements()[0] = v0.y;
                    mb1.thread_elements()[1] = v1.y;
                    simdgroup_multiply_accumulate(mp[rt], ma1, mb1, mp[rt]);
                }
            }

            FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                acc[rt][0] = fma(kd[ib], mp[rt].thread_elements()[0], acc[rt][0]);
                acc[rt][1] = fma(kd[ib], mp[rt].thread_elements()[1], acc[rt][1]);
            }
        }

        const bool write_lane = ((tiisg & 1) == 0 && ik_real < args.n_kv);
        FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
            const short tok_s = 2 * rt + tok_in_tile;
            const int   ib_r  = step_batch_0 + (int) tok_s;

            const float wh0 = sw[tok_s][h0];
            const float wh1 = sw[tok_s][h1];
            const float v0  = max(acc[rt][0], 0.0f) * wh0;
            const float v1  = max(acc[rt][1], 0.0f) * wh1;
            float score = v0 + v1;
            score += simd_shuffle_xor(score, 1);
            if (args.head_bonus_scalar != 0.0f) {
                float mx = max(0.0f, max(v0, v1));
                mx = max(mx, simd_shuffle_xor(mx, 1));
                score += args.head_bonus_scalar * mx;
            }

            if (write_lane && ib_r < args.n_batch) {
                device float * pd = (device float *) (dst + (int64_t) ib_r * args.nb1 + d_stream_off);
                if (args.mask_compact) {
                    const int2 bnd = all_bounds[step_tok_off + tok_s];
                    pd[ik_real] = (ik_real >= bnd.x && ik_real < bnd.y) ? score : -INFINITY;
                } else {
                    device const half * pm = (device const half *) (m + (int64_t) ib_r * args.nbm1 + m_stream_off);
                    pd[ik_real] = score + (float) pm[ik_real];
                }
            }
        }

        if (step + 1 < STEPS) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

typedef decltype(kernel_lightning_indexer_mma_q4_0<1, 4>) kernel_lightning_indexer_mma_q4_0_t;

template [[host_name("kernel_lightning_indexer_mma_q4_0_rt1_kc4")]] kernel kernel_lightning_indexer_mma_q4_0_t kernel_lightning_indexer_mma_q4_0<1, 4>;
template [[host_name("kernel_lightning_indexer_mma_q4_0_rt2_kc4")]] kernel kernel_lightning_indexer_mma_q4_0_t kernel_lightning_indexer_mma_q4_0<2, 4>;
template [[host_name("kernel_lightning_indexer_mma_q4_0_rt3_kc4")]] kernel kernel_lightning_indexer_mma_q4_0_t kernel_lightning_indexer_mma_q4_0<3, 4>;
template [[host_name("kernel_lightning_indexer_mma_q4_0_rt4_kc4")]] kernel kernel_lightning_indexer_mma_q4_0_t kernel_lightning_indexer_mma_q4_0<4, 4>;

// ============================================================================
// Patch 0057: Fused LIGHTNING_INDEXER + TOP_K (+ optional EXPAND) — Wave 8 Metal Port
// Eliminates full-context score-tensor LPDDR5 write + TOP_K read traffic (168..1342 MB/step @ 1M..8.39M!)
// Stage 1: Exact Apple9 simdgroup_matrix MMA seed sample (8-key coalesced, bit-identical score to Stage 3!)
// Stage 2: 1-TG/row 4-pass MSB radix select -> exact lower-bound g_thresh[ib] + zero counters
// Stage 3: Full-context pruned Apple9 MMA scan -> register threshold filter + simd_ballot append (0 score DRAM writes!)
// Stage 4: 1-TG/row 4-pass MSB radix finalize over tiny survivor list -> writes top_k_dst AND winning score_dst[idx]!
// ============================================================================

static inline uint32_t li_float_to_ord(float f) {
    uint32_t u = as_type<uint32_t>(f);
    if (u == 0x80000000u) {
        u = 0u;
    }
    const uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

static inline float li_ord_to_float(uint32_t ord) {
    const uint32_t mask = (ord & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu;
    return as_type<float>(ord ^ mask);
}

// Stage 1: Coalesced 8-key seed sample using exact Apple9 simdgroup_matrix MMA (bit-exact with Stage 3!)
template<short RT, short K_CHUNKS, bool IS_Q4>
kernel void kernel_li_seed_sample_mma(
        constant ggml_metal_kargs_li_fuse & args,
        device const char  * q,
        device const char  * k,
        device const char  * w,
        device const char  * m,
        device       float * seed_scores,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr short NSG    = 4;
    constexpr short NK     = NSG * 8; // 32 keys/chunk
    constexpr short US_BLK = IS_Q4 ? 9 : 17;

    if (args.n_kv <= 0 || args.n_batch <= 0 || args.m_seed <= 0) {
        return;
    }

    const int i_seed_tg = (int) tgpig.x * (NK * K_CHUNKS);

    // Stage Q[2*RT*4][64] as half2 + per-token weights/bounds ONCE for all K_CHUNKS
    threadgroup half2 sq[2 * RT * 4][64];
    threadgroup float sw[8][4];
    threadgroup int2  smb[8];
    constexpr ushort total_q4 = 2 * RT * 4 * 32;
    for (ushort i = tiitg; i < total_q4; i += NSG * 32) {
        const ushort row = i >> 5;
        const ushort c4  = i & 31;
        const int ib = min((int) (row >> 2), args.n_batch - 1);
        const int h  = (int) (row & 3);
        const float4 qv = ((device const float4 *) (q + (int64_t) ib * args.nbq2 + (int64_t) h * args.nbq1))[c4];
        sq[row][2 * c4 + 0] = half2(qv.x, qv.y);
        sq[row][2 * c4 + 1] = half2(qv.z, qv.w);
    }
    if (tiitg < 8) {
        const int ib = min((int) tiitg, args.n_batch - 1);
        device const float * pw = (device const float *) (w + (int64_t) ib * args.nbw1);
        sw[tiitg][0] = args.head_bonus_use_vec ? (pw[0] * (1.0f + args.head_bonus_vec[0])) : pw[0];
        sw[tiitg][1] = args.head_bonus_use_vec ? (pw[1] * (1.0f + args.head_bonus_vec[1])) : pw[1];
        sw[tiitg][2] = args.head_bonus_use_vec ? (pw[2] * (1.0f + args.head_bonus_vec[2])) : pw[2];
        sw[tiitg][3] = args.head_bonus_use_vec ? (pw[3] * (1.0f + args.head_bonus_vec[3])) : pw[3];
        device const int32_t * mb = (device const int32_t *) (m + (int64_t) ib * args.nbm1);
        smb[tiitg] = int2(mb[0], mb[1]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const short  fm          = li_mma_lane_fm(tiisg);
    const short  fn          = li_mma_lane_fn(tiisg);
    const short  tok_in_tile = fn >> 2;
    const short  h0          = fn & 2;
    const short  h1          = h0 + 1;
    const short  a_off       = IS_Q4 ? (1 + 2 * (fn & 2)) : (1 + 2 * fn);
    const ushort nib_shift   = (ushort) (fn & 4);
    const short  b_off2      = (8 * (fm >> 1) + 2 * (fm & 1)) >> 1;

    const int bnd0_lo = smb[0].x;
    const int bnd0_hi = smb[0].y;
    const int n_valid = bnd0_hi - bnd0_lo;
    const int tail_seed = (args.m_seed >> 2) & ~7;
    const int n_chunks  = (args.m_seed - tail_seed) >> 3;
    const int span_chunks = (n_valid > tail_seed) ? ((n_valid - tail_seed) >> 3) : 0;

    for (short c = 0; c < K_CHUNKS; ++c) {
        const int j0 = i_seed_tg + (c * NSG + (int) sgitg) * 8;
        if (j0 >= args.m_seed) {
            break;
        }

        const int j_real = j0 + (int) fm;

        if (n_valid <= args.m_seed) {
            if ((tiisg & 1) == 0 && j_real < args.m_seed) {
                FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                    const int ib_r = 2 * rt + tok_in_tile;
                    if (ib_r < args.n_batch) {
                        seed_scores[(size_t) ib_r * (size_t) args.m_seed + (size_t) j_real] = -INFINITY;
                    }
                }
            }
            continue;
        }

        int ik_real;
        if (j_real < tail_seed) {
            ik_real = bnd0_hi - tail_seed + j_real;
        } else {
            const int u     = j_real - tail_seed;
            const int chunk = u >> 3;
            const int lane  = u & 7;
            ik_real = bnd0_lo + (int) (((int64_t) chunk * (int64_t) span_chunks) / (int64_t) n_chunks) * 8 + lane;
        }
        const int ik_clamped = clamp(ik_real, 0, args.n_kv - 1);
        device const ushort * k_u16 = (device const ushort *) (k + (int64_t) ik_clamped * args.nbk2) + a_off;

        float acc[RT][2] = {};

        ushort4 q_cur = ushort4(*(device const packed_ushort4 *) k_u16);
        float   d_cur = (float) as_type<half>(*(k_u16 - a_off));

        FOR_UNROLL (short ib = 0; ib < 4; ++ib) {
            const ushort4 q_prep = IS_Q4 ? (q_cur >> nib_shift) : (q_cur ^ ushort4(0x8080u));
            const float   d_k    = d_cur;

            if (ib + 1 < 4) {
                device const ushort * qs_n = k_u16 + (ib + 1) * US_BLK;
                q_cur = ushort4(*(device const packed_ushort4 *) qs_n);
                d_cur = (float) as_type<half>(*(qs_n - a_off));
            }

            const short q_idx0 = ib * 16 + b_off2;
            const short q_idx1 = q_idx0 + 2;

            simdgroup_float8x8 mp[RT];
            FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                mp[rt] = make_filled_simdgroup_matrix<float, 8>(0.0f);
            }

            FOR_UNROLL (short p = 0; p < 2; ++p) {
                const short q_idx = (p == 0) ? q_idx0 : q_idx1;
                const half2 ha0 = IS_Q4 ? li_q4_frag(q_prep, 2 * p + 0) : li_q8_frag(q_prep, 2 * p + 0);
                const half2 ha1 = IS_Q4 ? li_q4_frag(q_prep, 2 * p + 1) : li_q8_frag(q_prep, 2 * p + 1);
                simdgroup_half8x8 ma0, ma1;
                ma0.thread_elements()[0] = ha0.x;
                ma0.thread_elements()[1] = ha0.y;
                ma1.thread_elements()[0] = ha1.x;
                ma1.thread_elements()[1] = ha1.y;

                FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                    const short r0 = (2 * rt + tok_in_tile) * 4 + h0;
                    const half2 v0 = sq[r0][q_idx];
                    const half2 v1 = sq[r0 + 1][q_idx];
                    simdgroup_half8x8 mb0, mb1;
                    mb0.thread_elements()[0] = v0.x;
                    mb0.thread_elements()[1] = v1.x;
                    mb1.thread_elements()[0] = v0.y;
                    mb1.thread_elements()[1] = v1.y;
                    simdgroup_multiply_accumulate(mp[rt], ma0, mb0, mp[rt]);
                    simdgroup_multiply_accumulate(mp[rt], ma1, mb1, mp[rt]);
                }
            }

            FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                acc[rt][0] = fma(d_k, mp[rt].thread_elements()[0], acc[rt][0]);
                acc[rt][1] = fma(d_k, mp[rt].thread_elements()[1], acc[rt][1]);
            }
        }

        FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
            const int ib_r = 2 * rt + tok_in_tile;
            const float v0 = max(acc[rt][0], 0.0f) * sw[ib_r][h0];
            const float v1 = max(acc[rt][1], 0.0f) * sw[ib_r][h1];
            float score = v0 + v1;
            score += simd_shuffle_xor(score, 1);
            if (args.head_bonus_scalar != 0.0f) {
                float mx = max(0.0f, max(v0, v1));
                mx = max(mx, simd_shuffle_xor(mx, 1));
                score += args.head_bonus_scalar * mx;
            }

            if ((tiisg & 1) == 0 && j_real < args.m_seed && ib_r < args.n_batch) {
                const int2 bnd = smb[ib_r];
                seed_scores[(size_t) ib_r * (size_t) args.m_seed + (size_t) j_real] =
                    (ik_real >= bnd.x && ik_real < bnd.y) ? score : -INFINITY;
            }
        }
    }
}

// Stage 2: 1-TG-per-row 4-pass MSB radix select on seed_scores -> exact k_top-th lower bound g_thresh[ib] + zero counters
kernel void kernel_li_seed_select_thresh(
        constant ggml_metal_kargs_li_fuse & args,
        device const float   * seed_scores,
        device       float   * g_thresh,
        device       int32_t * cand_cnt,
        device       int32_t * gt_cnt,
        device       int32_t * tie_cnt,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]]) {
    constexpr int BLOCK_SIZE = 512;
    const int ib = (int) tgpig.x;

    device const float * s_row = seed_scores + (size_t) ib * (size_t) args.m_seed;

    threadgroup atomic_uint hist[256];
    threadgroup uint32_t    s_prefix;
    threadgroup int         s_rem;

    if (tiitg == 0) {
        s_prefix     = 0u;
        s_rem        = args.k_top;
        cand_cnt[ib] = 0;
        gt_cnt[ib]   = 0;
        tie_cnt[ib]  = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int shift = 24; shift >= 0; shift -= 8) {
        if (tiitg < 256) {
            atomic_store_explicit(&hist[tiitg], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint32_t prefix = s_prefix;
        const uint32_t mask   = (shift == 24) ? 0u : (~0u << (shift + 8));
        for (int i = (int) tiitg; i < args.m_seed; i += BLOCK_SIZE) {
            const uint32_t ord = li_float_to_ord(s_row[i]);
            if ((ord & mask) == prefix) {
                atomic_fetch_add_explicit(&hist[(ord >> shift) & 0xFFu], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tiitg == 0) {
            int rem = s_rem;
            for (int b = 255; b >= 0; --b) {
                const int c = (int) atomic_load_explicit(&hist[b], memory_order_relaxed);
                if (c >= rem) {
                    s_prefix = prefix | ((uint32_t) b << shift);
                    s_rem    = rem;
                    break;
                }
                rem -= c;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tiitg == 0) {
        g_thresh[ib] = li_ord_to_float(s_prefix);
    }
}

// Stage 3: Full-context pruned Apple9 simdgroup_matrix MMA scan — ZERO score DRAM writes!
template<short RT, short K_CHUNKS, bool IS_Q4>
kernel void kernel_lightning_indexer_mma_pruned(
        constant ggml_metal_kargs_li_fuse & args,
        device const char       * q,
        device const char       * k,
        device const char       * w,
        device const char       * m,
        device const float      * g_thresh,
        device       atomic_int * cand_cnt,
        device       atomic_int * gt_cnt,
        device       atomic_int * tie_cnt,
        device       int32_t    * cand_idx,
        device       float      * cand_val,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr short NSG    = 4;
    constexpr short NK     = NSG * 8; // 32 keys/chunk
    constexpr short US_BLK = IS_Q4 ? 9 : 17;

    if (args.n_kv <= 0 || args.n_batch <= 0) {
        return;
    }

    const int i_kv_tg = (int) tgpig.x * (NK * K_CHUNKS);

    // Stage Q[2*RT*4][64] as half2 + weights/bounds/thresh ONCE for all K_CHUNKS (frees 24 regs/lane!)
    threadgroup half2 sq[2 * RT * 4][64];
    threadgroup float sw[8][4];
    threadgroup int2  smb[8];
    threadgroup float sth[8];
    constexpr ushort total_q4 = 2 * RT * 4 * 32;
    for (ushort i = tiitg; i < total_q4; i += NSG * 32) {
        const ushort row = i >> 5;
        const ushort c4  = i & 31;
        const int ib = min((int) (row >> 2), args.n_batch - 1);
        const int h  = (int) (row & 3);
        const float4 qv = ((device const float4 *) (q + (int64_t) ib * args.nbq2 + (int64_t) h * args.nbq1))[c4];
        sq[row][2 * c4 + 0] = half2(qv.x, qv.y);
        sq[row][2 * c4 + 1] = half2(qv.z, qv.w);
    }
    if (tiitg < 8) {
        const int ib = min((int) tiitg, args.n_batch - 1);
        device const float * pw = (device const float *) (w + (int64_t) ib * args.nbw1);
        sw[tiitg][0] = args.head_bonus_use_vec ? (pw[0] * (1.0f + args.head_bonus_vec[0])) : pw[0];
        sw[tiitg][1] = args.head_bonus_use_vec ? (pw[1] * (1.0f + args.head_bonus_vec[1])) : pw[1];
        sw[tiitg][2] = args.head_bonus_use_vec ? (pw[2] * (1.0f + args.head_bonus_vec[2])) : pw[2];
        sw[tiitg][3] = args.head_bonus_use_vec ? (pw[3] * (1.0f + args.head_bonus_vec[3])) : pw[3];
        device const int32_t * mb = (device const int32_t *) (m + (int64_t) ib * args.nbm1);
        smb[tiitg] = int2(mb[0], mb[1]);
        sth[tiitg] = g_thresh[ib];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const short  fm          = li_mma_lane_fm(tiisg);
    const short  fn          = li_mma_lane_fn(tiisg);
    const short  tok_in_tile = fn >> 2;
    const short  h0          = fn & 2;
    const short  h1          = h0 + 1;
    const short  a_off       = IS_Q4 ? (1 + 2 * (fn & 2)) : (1 + 2 * fn);
    const ushort nib_shift   = (ushort) (fn & 4);
    const short  b_off2      = (8 * (fm >> 1) + 2 * (fm & 1)) >> 1;

    for (short c = 0; c < K_CHUNKS; ++c) {
        const int ik0 = i_kv_tg + (c * NSG + (int) sgitg) * 8;
        if (ik0 >= args.n_kv) {
            break;
        }

        const int ik_real    = ik0 + (int) fm;
        const int ik_clamped = min(ik_real, args.n_kv - 1);
        device const ushort * k_u16 = (device const ushort *) (k + (int64_t) ik_clamped * args.nbk2) + a_off;

        float acc[RT][2] = {};

        ushort4 q_cur = ushort4(*(device const packed_ushort4 *) k_u16);
        float   d_cur = (float) as_type<half>(*(k_u16 - a_off));

        FOR_UNROLL (short ib = 0; ib < 4; ++ib) {
            const ushort4 q_prep = IS_Q4 ? (q_cur >> nib_shift) : (q_cur ^ ushort4(0x8080u));
            const float   d_k    = d_cur;

            if (ib + 1 < 4) {
                device const ushort * qs_n = k_u16 + (ib + 1) * US_BLK;
                q_cur = ushort4(*(device const packed_ushort4 *) qs_n);
                d_cur = (float) as_type<half>(*(qs_n - a_off));
            }

            const short q_idx0 = ib * 16 + b_off2;
            const short q_idx1 = q_idx0 + 2;

            simdgroup_float8x8 mp[RT];
            FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                mp[rt] = make_filled_simdgroup_matrix<float, 8>(0.0f);
            }

            FOR_UNROLL (short p = 0; p < 2; ++p) {
                const short q_idx = (p == 0) ? q_idx0 : q_idx1;
                const half2 ha0 = IS_Q4 ? li_q4_frag(q_prep, 2 * p + 0) : li_q8_frag(q_prep, 2 * p + 0);
                const half2 ha1 = IS_Q4 ? li_q4_frag(q_prep, 2 * p + 1) : li_q8_frag(q_prep, 2 * p + 1);
                simdgroup_half8x8 ma0, ma1;
                ma0.thread_elements()[0] = ha0.x;
                ma0.thread_elements()[1] = ha0.y;
                ma1.thread_elements()[0] = ha1.x;
                ma1.thread_elements()[1] = ha1.y;

                FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                    const short r0 = (2 * rt + tok_in_tile) * 4 + h0;
                    const half2 v0 = sq[r0][q_idx];
                    const half2 v1 = sq[r0 + 1][q_idx];
                    simdgroup_half8x8 mb0, mb1;
                    mb0.thread_elements()[0] = v0.x;
                    mb0.thread_elements()[1] = v1.x;
                    mb1.thread_elements()[0] = v0.y;
                    mb1.thread_elements()[1] = v1.y;
                    simdgroup_multiply_accumulate(mp[rt], ma0, mb0, mp[rt]);
                    simdgroup_multiply_accumulate(mp[rt], ma1, mb1, mp[rt]);
                }
            }

            FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                acc[rt][0] = fma(d_k, mp[rt].thread_elements()[0], acc[rt][0]);
                acc[rt][1] = fma(d_k, mp[rt].thread_elements()[1], acc[rt][1]);
            }
        }

        FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
            const int ib_r = 2 * rt + tok_in_tile;
            const float v0 = max(acc[rt][0], 0.0f) * sw[ib_r][h0];
            const float v1 = max(acc[rt][1], 0.0f) * sw[ib_r][h1];
            float score = v0 + v1;
            score += simd_shuffle_xor(score, 1);
            if (args.head_bonus_scalar != 0.0f) {
                float mx = max(0.0f, max(v0, v1));
                mx = max(mx, simd_shuffle_xor(mx, 1));
                score += args.head_bonus_scalar * mx;
            }

            const bool valid_lane = ((tiisg & 1) == 0) && (ik_real < args.n_kv) && (ib_r < args.n_batch);
            const int2 bnd        = smb[ib_r];
            const float s_masked  = (ik_real >= bnd.x && ik_real < bnd.y) ? score : -INFINITY;

            bool is_gt = false;
            bool keep  = false;
            if (valid_lane) {
                const float th = sth[ib_r];
                if (s_masked > th) {
                    is_gt = true;
                    keep  = true;
                } else if (s_masked == th) {
                    if (atomic_fetch_add_explicit(&tie_cnt[ib_r], 1, memory_order_relaxed) < args.tie_cap) {
                        keep = true;
                    }
                }
            }

            // Coalesced per-token simd_ballot strictly-greater counter + append (uniform across all 32 lanes!)
            const uint32_t g0 = (uint32_t) (uint64_t) simd_ballot(is_gt && (tok_in_tile == 0));
            const uint32_t g1 = (uint32_t) (uint64_t) simd_ballot(is_gt && (tok_in_tile == 1));
            if (g0 != 0u && tiisg == (ushort) (ctz(g0) & 31u)) {
                atomic_fetch_add_explicit(&gt_cnt[ib_r], (int) popcount(g0), memory_order_relaxed);
            }
            if (g1 != 0u && tiisg == (ushort) (ctz(g1) & 31u)) {
                atomic_fetch_add_explicit(&gt_cnt[ib_r], (int) popcount(g1), memory_order_relaxed);
            }

            const uint32_t m0 = (uint32_t) (uint64_t) simd_ballot(keep && (tok_in_tile == 0));
            const uint32_t m1 = (uint32_t) (uint64_t) simd_ballot(keep && (tok_in_tile == 1));
            if ((m0 | m1) != 0u) {
                const ushort l0 = (ushort) (ctz(m0) & 31u);
                const ushort l1 = (ushort) (ctz(m1) & 31u);
                int base0 = 0;
                int base1 = 0;
                if (m0 != 0u && tiisg == l0) {
                    base0 = atomic_fetch_add_explicit(&cand_cnt[ib_r], (int) popcount(m0), memory_order_relaxed);
                }
                if (m1 != 0u && tiisg == l1) {
                    base1 = atomic_fetch_add_explicit(&cand_cnt[ib_r], (int) popcount(m1), memory_order_relaxed);
                }
                base0 = simd_broadcast(base0, l0);
                base1 = simd_broadcast(base1, l1);
                if (keep) {
                    const uint32_t my_m = (tok_in_tile == 0) ? m0 : m1;
                    const int      my_b = (tok_in_tile == 0) ? base0 : base1;
                    const uint32_t rank = popcount(my_m & ((1u << tiisg) - 1u));
                    const int      pos  = my_b + (int) rank;
                    if (pos < args.max_cand) {
                        const size_t off = (size_t) ib_r * (size_t) args.max_cand + (size_t) pos;
                        cand_idx[off] = ik_real;
                        cand_val[off] = s_masked;
                    }
                }
            }
        }
    }
}

// Stage 3.5 (Patch 0063): GPU-conditional deterministic tie-rescue (<1 us no-op unless gt_cnt < k_top && tie_cnt > tie_cap).
// Uses the exact same Apple9 simdgroup_half8x8 MMA math as Stage 3 for bit-identical score == thresh detection,
// scanning kv_pos in strictly ascending order to collect the exact lowest-kv_pos ties.
template<bool IS_Q4>
kernel void kernel_li_tie_rescue_mma(
        constant ggml_metal_kargs_li_fuse & args,
        device const char    * q,
        device const char    * k,
        device const char    * w,
        device const char    * m,
        device const float   * g_thresh,
        device       int32_t * cand_cnt,
        device const int32_t * gt_cnt,
        device const int32_t * tie_cnt,
        device       int32_t * cand_idx,
        device       float   * cand_val,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr short NSG    = 4;
    constexpr short NK     = NSG * 8; // 32 keys/step
    constexpr short US_BLK = IS_Q4 ? 9 : 17;

    const int ib = (int) tgpig.x;
    if (ib >= args.n_batch || gt_cnt[ib] >= args.k_top || tie_cnt[ib] <= args.tie_cap) {
        return;
    }

    const int   k_top  = args.k_top;
    const float thresh = g_thresh[ib];
    const int   n_raw  = cand_cnt[ib];
    const int   n_cand = min(n_raw, args.max_cand);

    device int32_t * idx_row = cand_idx + (size_t) ib * (size_t) args.max_cand;
    device float   * val_row = cand_val + (size_t) ib * (size_t) args.max_cand;

    threadgroup int32_t    s_gt_idx[2048];
    threadgroup float      s_gt_val[2048];
    threadgroup atomic_int s_gt_out;
    threadgroup int        s_eq_out;
    threadgroup half2      sq[4][64];
    threadgroup float      sw[4];
    threadgroup int2       smb;
    threadgroup uint8_t    s_eq_flag[NK];
    threadgroup float      s_eq_val[NK];

    if (tiitg == 0) {
        atomic_store_explicit(&s_gt_out, 0, memory_order_relaxed);
        s_eq_out = 0;
        device const int32_t * mb = (device const int32_t *) (m + (int64_t) ib * args.nbm1);
        smb = int2(mb[0], mb[1]);
        device const float * pw = (device const float *) (w + (int64_t) ib * args.nbw1);
        sw[0] = pw[0];
        sw[1] = pw[1];
        sw[2] = pw[2];
        sw[3] = pw[3];
    }
    if (tiitg < 128) {
        const ushort h  = tiitg >> 5;
        const ushort c4 = tiitg & 31;
        const float4 qv = ((device const float4 *) (q + (int64_t) ib * args.nbq2 + (int64_t) h * args.nbq1))[c4];
        sq[h][2 * c4 + 0] = half2(qv.x, qv.y);
        sq[h][2 * c4 + 1] = half2(qv.z, qv.w);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Compact strictly-greater entries (guaranteed <= k_top <= 2048 and complete because gt_cnt < k_top)
    for (int i = (int) tiitg; i < n_cand; i += NSG * 32) {
        const float v = val_row[i];
        if (v > thresh) {
            const int pos = atomic_fetch_add_explicit(&s_gt_out, 1, memory_order_relaxed);
            if (pos < k_top) {
                s_gt_idx[pos] = idx_row[i];
                s_gt_val[pos] = v;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int n_gt = min(atomic_load_explicit(&s_gt_out, memory_order_relaxed), k_top);
    for (int i = (int) tiitg; i < n_gt; i += NSG * 32) {
        idx_row[i] = s_gt_idx[i];
        val_row[i] = s_gt_val[i];
    }
    const int need = k_top - n_gt;
    if (need <= 0) {
        if (tiitg == 0) {
            cand_cnt[ib] = n_gt;
        }
        return;
    }

    const int kv_lo = max(smb.x, 0);
    const int kv_hi = min(smb.y, args.n_kv);

    const short  fm          = li_mma_lane_fm(tiisg);
    const short  fn          = li_mma_lane_fn(tiisg);
    const short  tok_in_tile = fn >> 2;
    const short  h0          = fn & 2;
    const short  h1          = h0 + 1;
    const short  a_off       = IS_Q4 ? (1 + 2 * (fn & 2)) : (1 + 2 * fn);
    const ushort nib_shift   = (ushort) (fn & 4);
    const short  b_off2      = (8 * (fm >> 1) + 2 * (fm & 1)) >> 1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int base = kv_lo; base < kv_hi; base += NK) {
        if (s_eq_out >= need) {
            break;
        }
        const int ik0        = base + (int) sgitg * 8;
        const int ik_real    = ik0 + (int) fm;
        const int ik_clamped = min(ik_real, args.n_kv - 1);
        device const ushort * k_u16 = (device const ushort *) (k + (int64_t) ik_clamped * args.nbk2) + a_off;

        float acc0 = 0.0f;
        float acc1 = 0.0f;

        ushort4 q_cur = ushort4(*(device const packed_ushort4 *) k_u16);
        float   d_cur = (float) as_type<half>(*(k_u16 - a_off));

        FOR_UNROLL (short blk = 0; blk < 4; ++blk) {
            const ushort4 q_prep = IS_Q4 ? (q_cur >> nib_shift) : (q_cur ^ ushort4(0x8080u));
            const float   d_k    = d_cur;

            if (blk + 1 < 4) {
                device const ushort * qs_n = k_u16 + (blk + 1) * US_BLK;
                q_cur = ushort4(*(device const packed_ushort4 *) qs_n);
                d_cur = (float) as_type<half>(*(qs_n - a_off));
            }

            const short q_idx0 = blk * 16 + b_off2;
            const short q_idx1 = q_idx0 + 2;

            simdgroup_float8x8 mp = make_filled_simdgroup_matrix<float, 8>(0.0f);

            FOR_UNROLL (short p = 0; p < 2; ++p) {
                const short q_idx = (p == 0) ? q_idx0 : q_idx1;
                const half2 ha0 = IS_Q4 ? li_q4_frag(q_prep, 2 * p + 0) : li_q8_frag(q_prep, 2 * p + 0);
                const half2 ha1 = IS_Q4 ? li_q4_frag(q_prep, 2 * p + 1) : li_q8_frag(q_prep, 2 * p + 1);
                simdgroup_half8x8 ma0, ma1;
                ma0.thread_elements()[0] = ha0.x;
                ma0.thread_elements()[1] = ha0.y;
                ma1.thread_elements()[0] = ha1.x;
                ma1.thread_elements()[1] = ha1.y;

                const half2 v0 = sq[h0][q_idx];
                const half2 v1 = sq[h1][q_idx];
                simdgroup_half8x8 mb0, mb1;
                mb0.thread_elements()[0] = v0.x;
                mb0.thread_elements()[1] = v1.x;
                mb1.thread_elements()[0] = v0.y;
                mb1.thread_elements()[1] = v1.y;
                simdgroup_multiply_accumulate(mp, ma0, mb0, mp);
                simdgroup_multiply_accumulate(mp, ma1, mb1, mp);
            }

            acc0 = fma(d_k, mp.thread_elements()[0], acc0);
            acc1 = fma(d_k, mp.thread_elements()[1], acc1);
        }

        float score = max(acc0, 0.0f) * sw[h0] + max(acc1, 0.0f) * sw[h1];
        score += simd_shuffle_xor(score, 1);

        if ((tiisg & 1) == 0 && tok_in_tile == 0) {
            const int local_k = (int) sgitg * 8 + (int) fm;
            s_eq_flag[local_k] = (ik_real < kv_hi && score == thresh) ? 1u : 0u;
            s_eq_val[local_k]  = score;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tiitg == 0) {
            int out = s_eq_out;
            for (int l = 0; l < NK && out < need; ++l) {
                if (s_eq_flag[l]) {
                    idx_row[n_gt + out] = base + l;
                    val_row[n_gt + out] = s_eq_val[l];
                    ++out;
                }
            }
            s_eq_out = out;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tiitg == 0) {
        cand_cnt[ib] = n_gt + min(s_eq_out, need);
    }
}

// Stage 4: 1-TG-per-row 4-pass MSB radix select over tiny survivor list -> writes top_k_dst AND winning score_dst[idx]!
kernel void kernel_li_finalize_topk(
        constant ggml_metal_kargs_li_fuse & args,
        device const int32_t * cand_cnt,
        device const int32_t * cand_idx,
        device const float   * cand_val,
        device       char    * top_k_dst,
        device       char    * score_dst,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]]) {
    constexpr int BLOCK_SIZE = 512;
    const int ib = (int) tgpig.x;

    const int n_raw  = cand_cnt[ib];
    const int n_cand = min(n_raw, args.max_cand);
    const int k_top  = args.k_top;

    device const int32_t * idx_row = cand_idx + (size_t) ib * (size_t) args.max_cand;
    device const float   * val_row = cand_val + (size_t) ib * (size_t) args.max_cand;
    device       int32_t * tk_row  = (device int32_t *) (top_k_dst + (size_t) ib * args.nb_tk1);
    device       float   * sc_row  = (device float   *) (score_dst + (size_t) ib * args.nb1);

    if (n_cand <= k_top) {
        for (int i = (int) tiitg; i < k_top; i += BLOCK_SIZE) {
            if (i < n_cand) {
                const int idx = idx_row[i];
                tk_row[i]   = idx;
                sc_row[idx] = val_row[i];
            } else {
                tk_row[i] = -1;
            }
        }
        return;
    }

    threadgroup atomic_uint hist[256];
    threadgroup uint32_t    s_prefix;
    threadgroup int         s_rem;
    threadgroup atomic_int  s_out;
    threadgroup atomic_int  s_eq_total;

    if (tiitg == 0) {
        s_prefix = 0u;
        s_rem    = k_top;
        atomic_store_explicit(&s_out, 0, memory_order_relaxed);
        atomic_store_explicit(&s_eq_total, 0, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int shift = 24; shift >= 0; shift -= 8) {
        if (tiitg < 256) {
            atomic_store_explicit(&hist[tiitg], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint32_t prefix = s_prefix;
        const uint32_t mask   = (shift == 24) ? 0u : (~0u << (shift + 8));
        for (int i = (int) tiitg; i < n_cand; i += BLOCK_SIZE) {
            const uint32_t ord = li_float_to_ord(val_row[i]);
            if ((ord & mask) == prefix) {
                atomic_fetch_add_explicit(&hist[(ord >> shift) & 0xFFu], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tiitg == 0) {
            int rem = s_rem;
            for (int b = 255; b >= 0; --b) {
                const int c = (int) atomic_load_explicit(&hist[b], memory_order_relaxed);
                if (c >= rem) {
                    s_prefix = prefix | ((uint32_t) b << shift);
                    s_rem    = rem;
                    break;
                }
                rem -= c;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint32_t thresh_ord = s_prefix;

    // Pass A: strictly greater than threshold + count ties at threshold
    for (int i = (int) tiitg; i < n_cand; i += BLOCK_SIZE) {
        const float v = val_row[i];
        const uint32_t ord = li_float_to_ord(v);
        if (ord > thresh_ord) {
            const int pos = atomic_fetch_add_explicit(&s_out, 1, memory_order_relaxed);
            if (pos < k_top) {
                const int idx = idx_row[i];
                tk_row[pos] = idx;
                sc_row[idx] = v;
            }
        } else if (ord == thresh_ord) {
            atomic_fetch_add_explicit(&s_eq_total, 1, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pass B (Patch 0063): deterministic lowest-kv_pos tie-breaking when ties exceed remaining slots
    const int n_gt     = atomic_load_explicit(&s_out, memory_order_relaxed);
    const int rem_eq   = k_top - n_gt;
    const int eq_total = atomic_load_explicit(&s_eq_total, memory_order_relaxed);
    if (rem_eq > 0 && eq_total > 0) {
        if (eq_total <= rem_eq) {
            for (int i = (int) tiitg; i < n_cand; i += BLOCK_SIZE) {
                const float v = val_row[i];
                if (li_float_to_ord(v) == thresh_ord) {
                    const int pos = atomic_fetch_add_explicit(&s_out, 1, memory_order_relaxed);
                    if (pos < k_top) {
                        const int idx = idx_row[i];
                        tk_row[pos] = idx;
                        sc_row[idx] = v;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            // 4-pass MSB ascending radix select on unique kv_pos (uint32_t idx_row[i]) -> exact rem_eq-th smallest kv_pos
            if (tiitg == 0) {
                s_prefix = 0u;
                s_rem    = rem_eq;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (int shift = 24; shift >= 0; shift -= 8) {
                if (tiitg < 256) {
                    atomic_store_explicit(&hist[tiitg], 0u, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const uint32_t prefix = s_prefix;
                const uint32_t mask   = (shift == 24) ? 0u : (~0u << (shift + 8));
                for (int i = (int) tiitg; i < n_cand; i += BLOCK_SIZE) {
                    if (li_float_to_ord(val_row[i]) == thresh_ord) {
                        const uint32_t uidx = (uint32_t) idx_row[i];
                        if ((uidx & mask) == prefix) {
                            atomic_fetch_add_explicit(&hist[(uidx >> shift) & 0xFFu], 1u, memory_order_relaxed);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (tiitg == 0) {
                    int rem = s_rem;
                    for (int b = 0; b < 256; ++b) {
                        const int c = (int) atomic_load_explicit(&hist[b], memory_order_relaxed);
                        if (c >= rem) {
                            s_prefix = prefix | ((uint32_t) b << shift);
                            s_rem    = rem;
                            break;
                        }
                        rem -= c;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            const uint32_t idx_cutoff = s_prefix;
            for (int i = (int) tiitg; i < n_cand; i += BLOCK_SIZE) {
                const float v = val_row[i];
                if (li_float_to_ord(v) == thresh_ord && (uint32_t) idx_row[i] <= idx_cutoff) {
                    const int pos = atomic_fetch_add_explicit(&s_out, 1, memory_order_relaxed);
                    if (pos < k_top) {
                        const int idx = idx_row[i];
                        tk_row[pos] = idx;
                        sc_row[idx] = v;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const int written = atomic_load_explicit(&s_out, memory_order_relaxed);
    for (int i = written + (int) tiitg; i < k_top; i += BLOCK_SIZE) {
        tk_row[i] = -1;
    }
}

typedef decltype(kernel_li_seed_sample_mma<1, 4, true>)         kernel_li_seed_sample_mma_t;
typedef decltype(kernel_lightning_indexer_mma_pruned<1, 4, true>) kernel_lightning_indexer_mma_pruned_t;
typedef decltype(kernel_li_tie_rescue_mma<true>)                  kernel_li_tie_rescue_mma_t;

template [[host_name("kernel_li_seed_sample_mma_q4_0_rt1_kc4")]] kernel kernel_li_seed_sample_mma_t kernel_li_seed_sample_mma<1, 4, true>;
template [[host_name("kernel_li_seed_sample_mma_q4_0_rt2_kc4")]] kernel kernel_li_seed_sample_mma_t kernel_li_seed_sample_mma<2, 4, true>;
template [[host_name("kernel_li_seed_sample_mma_q4_0_rt3_kc4")]] kernel kernel_li_seed_sample_mma_t kernel_li_seed_sample_mma<3, 4, true>;
template [[host_name("kernel_li_seed_sample_mma_q4_0_rt4_kc4")]] kernel kernel_li_seed_sample_mma_t kernel_li_seed_sample_mma<4, 4, true>;

template [[host_name("kernel_li_seed_sample_mma_q8_0_rt1_kc4")]] kernel kernel_li_seed_sample_mma_t kernel_li_seed_sample_mma<1, 4, false>;
template [[host_name("kernel_li_seed_sample_mma_q8_0_rt2_kc4")]] kernel kernel_li_seed_sample_mma_t kernel_li_seed_sample_mma<2, 4, false>;
template [[host_name("kernel_li_seed_sample_mma_q8_0_rt3_kc4")]] kernel kernel_li_seed_sample_mma_t kernel_li_seed_sample_mma<3, 4, false>;
template [[host_name("kernel_li_seed_sample_mma_q8_0_rt4_kc4")]] kernel kernel_li_seed_sample_mma_t kernel_li_seed_sample_mma<4, 4, false>;

template [[host_name("kernel_lightning_indexer_mma_q4_0_pruned_rt1_kc4")]] kernel kernel_lightning_indexer_mma_pruned_t kernel_lightning_indexer_mma_pruned<1, 4, true>;
template [[host_name("kernel_lightning_indexer_mma_q4_0_pruned_rt2_kc4")]] kernel kernel_lightning_indexer_mma_pruned_t kernel_lightning_indexer_mma_pruned<2, 4, true>;
template [[host_name("kernel_lightning_indexer_mma_q4_0_pruned_rt3_kc4")]] kernel kernel_lightning_indexer_mma_pruned_t kernel_lightning_indexer_mma_pruned<3, 4, true>;
template [[host_name("kernel_lightning_indexer_mma_q4_0_pruned_rt4_kc4")]] kernel kernel_lightning_indexer_mma_pruned_t kernel_lightning_indexer_mma_pruned<4, 4, true>;

template [[host_name("kernel_lightning_indexer_mma_q8_0_pruned_rt1_kc4")]] kernel kernel_lightning_indexer_mma_pruned_t kernel_lightning_indexer_mma_pruned<1, 4, false>;
template [[host_name("kernel_lightning_indexer_mma_q8_0_pruned_rt2_kc4")]] kernel kernel_lightning_indexer_mma_pruned_t kernel_lightning_indexer_mma_pruned<2, 4, false>;
template [[host_name("kernel_lightning_indexer_mma_q8_0_pruned_rt3_kc4")]] kernel kernel_lightning_indexer_mma_pruned_t kernel_lightning_indexer_mma_pruned<3, 4, false>;
template [[host_name("kernel_lightning_indexer_mma_q8_0_pruned_rt4_kc4")]] kernel kernel_lightning_indexer_mma_pruned_t kernel_lightning_indexer_mma_pruned<4, 4, false>;

template [[host_name("kernel_li_tie_rescue_mma_q4_0")]] kernel kernel_li_tie_rescue_mma_t kernel_li_tie_rescue_mma<true>;
template [[host_name("kernel_li_tie_rescue_mma_q8_0")]] kernel kernel_li_tie_rescue_mma_t kernel_li_tie_rescue_mma<false>;
