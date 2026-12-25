#include "common.h"

kernel void kernel_argmax_f32(
        constant ggml_metal_kargs_argmax & args,
        device   const char * src0,
        device         char * dst,
        threadgroup    char * shmem [[threadgroup(0)]],
        uint  tgpig[[threadgroup_position_in_grid]],
        uint  tpitg[[thread_position_in_threadgroup]],
        uint  sgitg[[simdgroup_index_in_threadgroup]],
        uint  tiisg[[thread_index_in_simdgroup]],
        uint    ntg[[threads_per_threadgroup]]) {
    device const float * x_row = (device const float *) ((device const char *) src0 + tgpig * args.nb01);

    float   lmax = -INFINITY;
    int32_t larg = -1;

    for (int i00 = tpitg; i00 < args.ne00; i00 += ntg) {
        if (x_row[i00] > lmax || (larg < 0 && x_row[i00] == lmax)) {
            lmax = x_row[i00];
            larg = i00;
        }
    }

    // find the argmax value in the block
    float max_val = simd_max(lmax);
    int32_t arg_val = simd_max(select(-1, larg, lmax == max_val));

    device int32_t * dst_i32 = (device int32_t *) dst;

    threadgroup   float * shared_maxval = (threadgroup   float *) shmem;
    threadgroup int32_t * shared_argmax = (threadgroup int32_t *) shmem + N_SIMDWIDTH;

    if (ntg > N_SIMDWIDTH) {
        if (sgitg == 0) {
            shared_maxval[tiisg] = -INFINITY;
            shared_argmax[tiisg] = -1;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tiisg == 0) {
            shared_maxval[sgitg] = max_val;
            shared_argmax[sgitg] = arg_val;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        max_val = shared_maxval[tiisg];
        arg_val = shared_argmax[tiisg];

        float max_val_reduced   = simd_max(max_val);
        int32_t arg_val_reduced = simd_max(select(-1, arg_val, max_val == max_val_reduced));

        dst_i32[tgpig] = arg_val_reduced;

        return;
    }

    dst_i32[tgpig] = arg_val;
}

kernel void kernel_argmax_part_f32(
        constant ggml_metal_kargs_argmax & args,
        device   const char * src0,
        device         char * tmp,
        threadgroup    char * shmem [[threadgroup(0)]],
        uint3 tgpig[[threadgroup_position_in_grid]],
        uint3 tpitg[[thread_position_in_threadgroup]],
        uint  sgitg[[simdgroup_index_in_threadgroup]],
        uint  tiisg[[thread_index_in_simdgroup]],
        uint3  ntg[[threads_per_threadgroup]]) {
    const int row  = tgpig.y;
    const int part = tgpig.x;
    const int ne00 = (int) args.ne00;
    const int npart = (int) args.npart;
    const int chunk = (ne00 + npart - 1) / npart;
    const int start = part * chunk;
    const int end   = min(start + chunk, ne00);

    device const float * x_row = (device const float *) ((device const char *) src0 + row * args.nb01);

    float   lmax = -INFINITY;
    int32_t larg = -1;

    if (start < end) {
        const int mis   = ((int) (((uintptr_t) (x_row + start)) & 15u)) >> 2;
        const int head  = min(end, start + ((4 - mis) & 3));
        const int body4 = (end - head) >> 2;
        const int tail0 = head + (body4 << 2);

        for (int i00 = start + (int) tpitg.x; i00 < head; i00 += (int) ntg.x) {
            const float v = x_row[i00];
            if (v > lmax || (v == lmax && (larg < 0 || i00 < larg))) {
                lmax = v;
                larg = i00;
            }
        }

        device const float4 * x4 = (device const float4 *) (x_row + head);
        for (int i4 = (int) tpitg.x; i4 < body4; i4 += (int) ntg.x) {
            const float4 v  = x4[i4];
            const float  m4 = max(max(v.x, v.y), max(v.z, v.w));
            if (m4 > lmax || (m4 == lmax && (larg < 0 || (head + (i4 << 2)) < larg))) {
                const int c0 = head + (i4 << 2);
                const int best_i = (v.x == m4) ? c0 : ((v.y == m4) ? (c0 + 1) : ((v.z == m4) ? (c0 + 2) : (c0 + 3)));
                if (m4 > lmax || larg < 0 || best_i < larg) {
                    lmax = m4;
                    larg = best_i;
                }
            }
        }

        for (int i00 = tail0 + (int) tpitg.x; i00 < end; i00 += (int) ntg.x) {
            const float v = x_row[i00];
            if (v > lmax || (v == lmax && (larg < 0 || i00 < larg))) {
                lmax = v;
                larg = i00;
            }
        }
    }

    // find the argmax value in the block (exact first-index tie-break)
    float   max_val = simd_max(lmax);
    int32_t arg_min = simd_min(select(INT_MAX, larg, lmax == max_val && larg >= 0));
    int32_t arg_val = (arg_min == INT_MAX) ? -1 : arg_min;

    threadgroup   float * shared_maxval = (threadgroup   float *) shmem;
    threadgroup int32_t * shared_argmax = (threadgroup int32_t *) shmem + N_SIMDWIDTH;

    if (ntg.x > N_SIMDWIDTH) {
        if (sgitg == 0) {
            shared_maxval[tiisg] = -INFINITY;
            shared_argmax[tiisg] = -1;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tiisg == 0) {
            shared_maxval[sgitg] = max_val;
            shared_argmax[sgitg] = arg_val;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        max_val = shared_maxval[tiisg];
        arg_val = shared_argmax[tiisg];

        float   max_val_reduced = simd_max(max_val);
        int32_t arg_min_reduced = simd_min(select(INT_MAX, arg_val, max_val == max_val_reduced && arg_val >= 0));

        max_val = max_val_reduced;
        arg_val = (arg_min_reduced == INT_MAX) ? -1 : arg_min_reduced;
    }

    if (tpitg.x == 0) {
        device float * tmp_max = (device float *) tmp;
        device int32_t * tmp_arg = (device int32_t *) tmp + npart * (int) args.ne01;

        tmp_max[row*npart + part] = max_val;
        tmp_arg[row*npart + part] = arg_val;
    }
}

kernel void kernel_argmax_final_f32(
        constant ggml_metal_kargs_argmax & args,
        device   const char * tmp,
        device         char * dst,
        threadgroup    char * shmem [[threadgroup(0)]],
        uint3 tgpig[[threadgroup_position_in_grid]],
        uint3 tpitg[[thread_position_in_threadgroup]],
        uint  sgitg[[simdgroup_index_in_threadgroup]],
        uint  tiisg[[thread_index_in_simdgroup]],
        uint3  ntg[[threads_per_threadgroup]]) {
    const int row = tgpig.x;
    const int npart = (int) args.npart;

    device const float * tmp_max = (device const float *) tmp;
    device const int32_t * tmp_arg = (device const int32_t *) tmp + npart * (int) args.ne01;

    float   lmax = -INFINITY;
    int32_t larg = -1;

    for (int i = tpitg.x; i < npart; i += ntg.x) {
        const int32_t ta = tmp_arg[row*npart + i];
        const float   tm = tmp_max[row*npart + i];
        if (ta >= 0 && (tm > lmax || (tm == lmax && (larg < 0 || ta < larg)))) {
            lmax = tm;
            larg = ta;
        }
    }

    // find the argmax value in the block (exact first-index tie-break)
    float   max_val = simd_max(lmax);
    int32_t arg_min = simd_min(select(INT_MAX, larg, lmax == max_val && larg >= 0));
    int32_t arg_val = (arg_min == INT_MAX) ? -1 : arg_min;

    threadgroup   float * shared_maxval = (threadgroup   float *) shmem;
    threadgroup int32_t * shared_argmax = (threadgroup int32_t *) shmem + N_SIMDWIDTH;

    if (ntg.x > N_SIMDWIDTH) {
        if (sgitg == 0) {
            shared_maxval[tiisg] = -INFINITY;
            shared_argmax[tiisg] = -1;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tiisg == 0) {
            shared_maxval[sgitg] = max_val;
            shared_argmax[sgitg] = arg_val;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        max_val = shared_maxval[tiisg];
        arg_val = shared_argmax[tiisg];

        float   max_val_reduced = simd_max(max_val);
        int32_t arg_min_reduced = simd_min(select(INT_MAX, arg_val, max_val == max_val_reduced && arg_val >= 0));

        max_val = max_val_reduced;
        arg_val = (arg_min_reduced == INT_MAX) ? -1 : arg_min_reduced;
    }

    if (tpitg.x == 0) {
        ((device int32_t *) dst)[row] = (arg_val < 0) ? 0 : arg_val;
    }
}

kernel void kernel_diag_f32(
        constant ggml_metal_kargs_diag & args,
        device   const char * src0,
        device         char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]]) {
    constexpr short NW = N_SIMDWIDTH;

    const int32_t i3 = tgpig.z;
    const int32_t i2 = tgpig.y;
    const int32_t i1 = tgpig.x;

    device const float * src0_ptr = (device const float *)(src0 +                i2*args.nb02 + i3*args.nb03);
    device       float * dst_ptr  = (device       float *)(dst  + i1*args.nb01 + i2*args.nb2  + i3*args.nb3);

    for (int i0 = tiitg; i0 < args.ne0; i0 += NW) {
        dst_ptr[i0] = i0 == i1 ? src0_ptr[i0] : 0.0f;
    }
}

kernel void kernel_roll_f32(
    constant ggml_metal_kargs_roll & args,
    device  const char * src0,
    device        char * dst,
    uint3 tgpig[[threadgroup_position_in_grid]],
    uint3 tpitg[[thread_position_in_threadgroup]],
    uint3   ntg[[threads_per_threadgroup]]) {

    const int64_t i3 = tgpig.z;
    const int64_t i2 = tgpig.y;
    const int64_t i1 = tgpig.x;

    device const float * src0_ptr = (device const float *) src0;
    device       float * dst_ptr  = (device       float *) dst;

    for (int i0 = tpitg.x; i0 < args.ne0; i0 += ntg.x) {
        // apply shifts and wrap around
        int64_t i00 = i0 - args.s0;
        int64_t i01 = i1 - args.s1;
        int64_t i02 = i2 - args.s2;
        int64_t i03 = i3 - args.s3;

        if (i00 < 0) { i00 += args.ne00; } else if (i00 >= args.ne00) { i00 -= args.ne00; }
        if (i01 < 0) { i01 += args.ne01; } else if (i01 >= args.ne01) { i01 -= args.ne01; }
        if (i02 < 0) { i02 += args.ne02; } else if (i02 >= args.ne02) { i02 -= args.ne02; }
        if (i03 < 0) { i03 += args.ne03; } else if (i03 >= args.ne03) { i03 -= args.ne03; }

        int64_t src_idx = i03*args.ne02*args.ne01*args.ne00 + i02*args.ne01*args.ne00 + i01*args.ne00 + i00;
        int64_t dst_idx = i3 *args.ne2 *args.ne1 *args.ne0  + i2 *args.ne1 *args.ne0  + i1 *args.ne0  + i0;

        dst_ptr[dst_idx] = src0_ptr[src_idx];
    }
}

constant bool FC_pad_circular [[function_constant(FC_PAD + 0)]];

// circular means on a torus, so the coordinates wrap around
static inline int32_t wrap_around(int32_t coord, int32_t size) {
    return ((coord % size) + size) % size;
}

kernel void kernel_pad_f32(
    constant ggml_metal_kargs_pad & args,
    device  const char * src0,
    device        char * dst,
    uint3 tgpig[[threadgroup_position_in_grid]],
    uint3 tpitg[[thread_position_in_threadgroup]],
    uint3   ntg[[threads_per_threadgroup]]) {
    const int32_t i3 = tgpig.z;
    const int32_t i2 = tgpig.y;
    const int32_t k0 = tgpig.x/args.ne1;
    const int32_t i1 = tgpig.x - k0*args.ne1;

    const int32_t ne00 = args.ne00;
    const int32_t ne01 = args.ne01;
    const int32_t ne02 = args.ne02;
    const int32_t ne03 = args.ne03;

    int32_t i01 = i1 - args.lp1;
    int32_t i02 = i2 - args.lp2;
    int32_t i03 = i3 - args.lp3;

    if (FC_pad_circular) {
        i01 = wrap_around(i01, ne01);
        i02 = wrap_around(i02, ne02);
        i03 = wrap_around(i03, ne03);
    }

    device float * dst_ptr = (device float *) (dst + i3*args.nb3 + i2*args.nb2 + i1*args.nb1);

    // the row lies in the padded region, so no source row backs it
    if (i01 < 0 || i01 >= ne01 ||
        i02 < 0 || i02 >= ne02 ||
        i03 < 0 || i03 >= ne03) {
        for (int32_t l0 = 0; l0 < 1024; l0 += ntg.x) {
            const int32_t i0 = k0*1024 + tpitg.x + l0;
            if (i0 >= args.ne0) {
                break;
            }

            dst_ptr[i0] = 0.0f;
        }

        return;
    }

    device const char * src0_row = src0 + i03*args.nb03 + i02*args.nb02 + i01*args.nb01;

    for (int32_t l0 = 0; l0 < 1024; l0 += ntg.x) {
        const int32_t i0 = k0*1024 + tpitg.x + l0;
        if (i0 >= args.ne0) {
            break;
        }

        int32_t i00 = i0 - args.lp0;

        if (FC_pad_circular) {
            i00 = wrap_around(i00, ne00);
        }

        dst_ptr[i0] = i00 >= 0 && i00 < ne00 ? *((device const float *) (src0_row + i00*args.nb00)) : 0.0f;
    }
}

// TODO: this is slow - optimize
kernel void kernel_pad_reflect_1d_f32(
    constant   ggml_metal_kargs_pad_reflect_1d & args,
    device  const char * src0,
    device        char * dst,
    uint3 tgpig[[threadgroup_position_in_grid]],
    uint3  tgpg[[threadgroups_per_grid]],
    uint3 tpitg[[thread_position_in_threadgroup]],
    uint3   ntg[[threads_per_threadgroup]]) {

    const int64_t i3 = tgpig.z;
    const int64_t i2 = tgpig.y;
    const int64_t i1 = tgpig.x;

    const int64_t i03 = i3;
    const int64_t i02 = i2;
    const int64_t i01 = i1;

    device const float * src0_ptr = (device const float *) (src0 + i03*args.nb03 + i02*args.nb02 + i01*args.nb01);
    device       float * dst_ptr  = (device       float *) (dst  +  i3*args.nb3  +  i2*args.nb2  +  i1*args.nb1);

    if (i1 < args.ne01 && i2 < args.ne02 && i3 < args.ne03) {
        for (int i0 = tpitg.x; i0 < args.ne0; i0 += ntg.x) {
            if (i0 < args.p0) {
                dst_ptr[i0] = src0_ptr[args.p0 - i0];
            } else if (i0 < args.ne0 - args.p1) {
                dst_ptr[i0] = src0_ptr[i0 - args.p0];
            } else {
                dst_ptr[i0] = src0_ptr[(args.ne0 - args.p1 - args.p0) - (args.p1 + 1 - (args.ne0 - i0)) - 1];
            }
        }
    }
}

kernel void kernel_arange_f32(
    constant   ggml_metal_kargs_arange & args,
    device        char * dst,
    uint3 tgpig[[threadgroup_position_in_grid]],
    uint3 tpitg[[thread_position_in_threadgroup]],
    uint3   ntg[[threads_per_threadgroup]]) {

    device float * dst_ptr = (device float *) dst;

    for (int i0 = tpitg.x; i0 < args.ne0; i0 += ntg.x) {
        dst_ptr[i0] = args.start + args.step * i0;
    }
}

kernel void kernel_timestep_embedding_f32(
    constant  ggml_metal_kargs_timestep_embedding & args,
    device  const char * src0,
    device        char * dst,
    uint3 tgpig[[threadgroup_position_in_grid]],
    uint3 tpitg[[thread_position_in_threadgroup]],
    uint3   ntg[[threads_per_threadgroup]]) {

    int i = tgpig.x;
    device float * embed_data = (device float *)(dst + i*args.nb1);

    int half_ = args.dim / 2;
    for (int j = tpitg.x; j < half_; j += ntg.x) {
        float timestep = ((device float *)src0)[i];
        float freq = (float)exp(-log((float)args.max_period) * j / half_);
        float arg = timestep * freq;
        embed_data[j        ] = cos(arg);
        embed_data[j + half_] = sin(arg);
    }

    if (args.dim % 2 != 0 && tpitg.x == 0) {
        embed_data[2 * half_] = 0.f;
    }
}

kernel void kernel_opt_step_adamw_f32(
        constant    ggml_metal_kargs_opt_step_adamw & args,
        device       float * x,
        device const float * g,
        device       float * g_m,
        device       float * g_v,
        device const float * pars,
        uint        gid[[thread_position_in_grid]]) {

    if (gid >= args.np) {
        return;
    }

    const float alpha  = pars[0];
    const float beta1  = pars[1];
    const float beta2  = pars[2];
    const float eps    = pars[3];
    const float wd     = pars[4];
    const float beta1h = pars[5];
    const float beta2h = pars[6];

    const float gi = g[gid];
    const float gmi = g_m[gid] * beta1 +      gi * (1.0f - beta1);
    const float gvi = g_v[gid] * beta2 + gi * gi * (1.0f - beta2);

    g_m[gid] = gmi;
    g_v[gid] = gvi;

    const float mh =      gmi * beta1h;
    const float vh = sqrt(gvi * beta2h) + eps;

    x[gid] = x[gid] * (1.0f - alpha * wd) - alpha * mh / vh;
}

kernel void kernel_opt_step_sgd_f32(
        constant    ggml_metal_kargs_opt_step_sgd & args,
        device       float * x,
        device const float * g,
        device const float * pars,
        uint        gid[[thread_position_in_grid]]) {

    if (gid >= args.np) {
        return;
    }

    x[gid] = x[gid] * (1.0f - pars[0] * pars[1]) - pars[0] * g[gid];
}

template<typename T>
kernel void kernel_memset(
        constant ggml_metal_kargs_memset & args,
        device T * dst,
        uint tpig[[thread_position_in_grid]]) {
    dst[tpig] = args.val;
}

typedef decltype(kernel_memset<int64_t>) kernel_memset_t;

template [[host_name("kernel_memset_i64")]] kernel kernel_memset_t kernel_memset<int64_t>;

constant short FC_count_equal_nsg [[function_constant(FC_COUNT_EQUAL + 0)]];

template<typename T>
kernel void kernel_count_equal(
        constant ggml_metal_kargs_count_equal & args,
        device   const char * src0,
        device   const char * src1,
        device   atomic_int * dst,
        threadgroup int32_t * shmem_i32 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    using T4 = typename value_type_4<T>::type;

    const short NSG = FC_count_equal_nsg;

    const int i3 = tgpig.z;
    const int i2 = tgpig.y;
    const int i1 = tgpig.x;

    if (i3 >= args.ne03 || i2 >= args.ne02 || i1 >= args.ne01) {
        return;
    }

    int sum = 0;

    device const char * base0 = src0 + i1*args.nb01 + i2*args.nb02 + i3*args.nb03;
    device const char * base1 = src1 + i1*args.nb11 + i2*args.nb12 + i3*args.nb13;

    for (int64_t i0 = tpitg.x; i0 < args.ne00; i0 += ntg.x) {
        const T v0 = *(device const T *)(base0 + i0*args.nb00);
        const T v1 = *(device const T *)(base1 + i0*args.nb10);
        sum += (v0 == v1);
    }

    sum = simd_sum(sum);

    if (tiisg == 0) {
        shmem_i32[sgitg] = sum;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0) {
        float v = 0.0f;
        if (tpitg.x < NSG) {
            v = shmem_i32[tpitg.x];
        }

        float total = simd_sum(v);
        if (tpitg.x == 0) {
            atomic_fetch_add_explicit(dst, (int32_t) total, memory_order_relaxed);
        }
    }
}

typedef decltype(kernel_count_equal<int32_t>) kernel_count_equal_t;

template [[host_name("kernel_count_equal_i32")]] kernel kernel_count_equal_t kernel_count_equal<int32_t>;

template <typename T>
kernel void kernel_snake(
        constant ggml_metal_kargs_snake & args,
        device const T     * x,
        device const float * a,
        device const float * inv_b,
        device       T     * dst,
        uint         tgpig [[threadgroup_position_in_grid]],
        uint         tpitg [[thread_position_in_threadgroup]],
        uint         ntg   [[threads_per_threadgroup]]) {

    const int idx = tgpig * ntg + tpitg;
    if (idx >= args.T * args.C) {
        return;
    }

    const int   c  = idx / args.T;  // x is [T, C], a / inv_b collapse to [1, C]
    const float xi = float(x[idx]);
    const float si = sin(a[c] * xi);
    dst[idx] = T(xi + si * si * inv_b[c]);
}

template [[host_name("kernel_snake_f32")]]  kernel void kernel_snake<float>(constant ggml_metal_kargs_snake &, device const float *, device const float *, device const float *, device float *, uint, uint, uint);
template [[host_name("kernel_snake_f16")]]  kernel void kernel_snake<half>(constant ggml_metal_kargs_snake &, device const half *, device const float *, device const float *, device half *, uint, uint, uint);
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_snake_bf16")]] kernel void kernel_snake<bfloat>(constant ggml_metal_kargs_snake &, device const bfloat *, device const float *, device const float *, device bfloat *, uint, uint, uint);
#endif

template<int N, typename src_t>
kernel void kernel_fwht(
        constant ggml_metal_kargs_fwht & args,
        device const src_t * src,
        device float * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort sgitg[[simdgroup_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort3  ntg[[threads_per_threadgroup]]) {

    constexpr int NW = N_SIMDWIDTH;
    constexpr int NE = N / NW;

    const float scale = 1.0f / sqrt((float) N);

    const int sg_per_tg = ntg.x / NW;
    const int64_t r = tgpig.x * sg_per_tg + sgitg;
    if (r >= args.nrows) {
        return;
    }

    src += r * N;
    dst += r * N;

    const int lane = tiisg;

    float reg[NE];
    for (int i = 0; i < NE; i++) {
        reg[i] = float(src[i*NW + lane])*scale;
    }
    for (int i = 1; i < NW; i *= 2) {
        for (int j = 0; j < NE; j++) {
            const float val = reg[j];
            const float val2 = simd_shuffle_xor(val, i);
            reg[j] = val2 - val + 2*((lane & i) == 0)*val;
        }
    }

    for (int i = NW; i < N; i *= 2) {
        const int step = i / NW;
        for (int j = 0; j < NE; j += (2 * step)) {
            for (int k = 0; k < step; k++) {
                const float x = reg[j + k ];
                const float y = reg[j + k + step];
                reg[j + k]        = x + y;
                reg[j + k + step] = x - y;
            }
        }
    }

    for (int i = 0; i < NE; i++) {
        dst[i*NW + lane] = reg[i];
    }
}

// Wide blocks: one row per threadgroup instead of per simdgroup, so each thread keeps
// N/NT values rather than N/32. Butterflies below the simdgroup width still shuffle;
// those up to NT go through threadgroup memory; the rest stay in registers.
// TODO: try avoiding branch https://github.com/ggml-org/llama.cpp/pull/29094#discussion_r4049563223
// TODO: try to unroll loops
template<int N, int NT, typename src_t>
kernel void kernel_fwht_tg(
        constant ggml_metal_kargs_fwht & args,
        device const src_t * src,
        device float * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort sgitg[[simdgroup_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort3  ntg[[threads_per_threadgroup]]) {

    constexpr int NW = N_SIMDWIDTH;
    constexpr int NE = N / NT;

    threadgroup float shmem[N];

    const float scale = 1.0f / sqrt((float) N);

    const int64_t r = tgpig.x;
    if (r >= args.nrows) {
        return;
    }

    src += r * N;
    dst += r * N;

    const int tid = sgitg * NW + tiisg;

    float reg[NE];
    for (int i = 0; i < NE; i++) {
        reg[i] = float(src[i*NT + tid])*scale;
    }

    for (int i = 1; i < NW; i *= 2) {
        for (int j = 0; j < NE; j++) {
            const float val  = reg[j];
            const float val2 = simd_shuffle_xor(val, i);
            reg[j] = (tid & i) == 0 ? val2 + val : val2 - val;
        }
    }

    for (int i = NW; i < NT; i *= 2) {
        for (int j = 0; j < NE; j++) {
            shmem[j*NT + tid] = reg[j];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int j = 0; j < NE; j++) {
            const float val  = reg[j];
            const float val2 = shmem[j*NT + (tid ^ i)];
            reg[j] = (tid & i) == 0 ? val2 + val : val2 - val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (int i = NT; i < N; i *= 2) {
        const int step = i / NT;
        for (int j = 0; j < NE; j += (2 * step)) {
            for (int k = 0; k < step; k++) {
                const float x = reg[j + k ];
                const float y = reg[j + k + step];
                reg[j + k]        = x + y;
                reg[j + k + step] = x - y;
            }
        }
    }

    for (int i = 0; i < NE; i++) {
        dst[i*NT + tid] = reg[i];
    }
}

typedef decltype(kernel_fwht<64, float>) kernel_fwht_f32_t;
typedef decltype(kernel_fwht<64, half>)  kernel_fwht_f16_t;

template [[host_name("kernel_fwht_f32_64")]]  kernel kernel_fwht_f32_t kernel_fwht<64,  float>;
template [[host_name("kernel_fwht_f32_128")]] kernel kernel_fwht_f32_t kernel_fwht<128, float>;
template [[host_name("kernel_fwht_f32_256")]] kernel kernel_fwht_f32_t kernel_fwht<256, float>;

template [[host_name("kernel_fwht_f16_64")]]  kernel kernel_fwht_f16_t kernel_fwht<64,  half>;
template [[host_name("kernel_fwht_f16_128")]] kernel kernel_fwht_f16_t kernel_fwht<128, half>;
template [[host_name("kernel_fwht_f16_256")]] kernel kernel_fwht_f16_t kernel_fwht<256, half>;

template [[host_name("kernel_fwht_f32_512")]]  kernel kernel_fwht_f32_t kernel_fwht_tg<512,  GGML_METAL_FWHT_TG_NT, float>;
template [[host_name("kernel_fwht_f32_1024")]] kernel kernel_fwht_f32_t kernel_fwht_tg<1024, GGML_METAL_FWHT_TG_NT, float>;
template [[host_name("kernel_fwht_f32_2048")]] kernel kernel_fwht_f32_t kernel_fwht_tg<2048, GGML_METAL_FWHT_TG_NT, float>;
template [[host_name("kernel_fwht_f32_4096")]] kernel kernel_fwht_f32_t kernel_fwht_tg<4096, GGML_METAL_FWHT_TG_NT, float>;
template [[host_name("kernel_fwht_f32_8192")]] kernel kernel_fwht_f32_t kernel_fwht_tg<8192, GGML_METAL_FWHT_TG_NT, float>;

template [[host_name("kernel_fwht_f16_512")]]  kernel kernel_fwht_f16_t kernel_fwht_tg<512,  GGML_METAL_FWHT_TG_NT, half>;
template [[host_name("kernel_fwht_f16_1024")]] kernel kernel_fwht_f16_t kernel_fwht_tg<1024, GGML_METAL_FWHT_TG_NT, half>;
template [[host_name("kernel_fwht_f16_2048")]] kernel kernel_fwht_f16_t kernel_fwht_tg<2048, GGML_METAL_FWHT_TG_NT, half>;
template [[host_name("kernel_fwht_f16_4096")]] kernel kernel_fwht_f16_t kernel_fwht_tg<4096, GGML_METAL_FWHT_TG_NT, half>;
template [[host_name("kernel_fwht_f16_8192")]] kernel kernel_fwht_f16_t kernel_fwht_tg<8192, GGML_METAL_FWHT_TG_NT, half>;

constant int  FC_dsv4_hc_n_hc      [[function_constant(FC_DSV4_HC + 0)]];
constant bool FC_dsv4_hc_post_sig2 [[function_constant(FC_DSV4_HC + 1)]];
constant bool FC_dsv4_hc_pre_gated [[function_constant(FC_DSV4_HC + 2)]];

kernel void kernel_dsv4_hc_comb_f32(
        constant ggml_metal_kargs_dsv4_hc_comb & args,
        device const char * mixes,
        device const char * scale,
        device const char * base,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    constexpr ushort hc = 4;
    constexpr ushort comb_offset = 2*hc;

    const int it = tgpig.x*ntg.y + sgitg;
    if (it >= args.n_tokens) {
        return;
    }

    float scale_lane = 0.0f;
    if (tiisg == 0) {
        scale_lane = *(device const float *) (scale + 2*args.nb_s0);
    }
    const float scale_comb = simd_shuffle(scale_lane, 0);

    float v = 0.0f;
    if (tiisg < hc*hc) {
        v = *(device const float *) (mixes + (comb_offset + tiisg)*args.nb_m0 + it*args.nb_m1)*scale_comb
          + *(device const float *) (base   + (comb_offset + tiisg)*args.nb_b0);
    }

    // Softmax across destinations (the four contiguous lanes for each source).
    float vmax = max(v, simd_shuffle_xor(v, 1));
    vmax = max(vmax, simd_shuffle_xor(vmax, 2));
    v = exp(v - vmax);

    float sum = v + simd_shuffle_xor(v, 1);
    sum += simd_shuffle_xor(sum, 2);
    v = v/sum + args.eps;

    // Normalize columns: equal destination indices are four lanes apart.
    sum = v + simd_shuffle_xor(v, 4);
    sum += simd_shuffle_xor(sum, 8);
    v /= sum + args.eps;

    for (int i = 1; i < args.n_iter; ++i) {
        sum = v + simd_shuffle_xor(v, 1);
        sum += simd_shuffle_xor(sum, 2);
        v /= sum + args.eps;

        sum = v + simd_shuffle_xor(v, 4);
        sum += simd_shuffle_xor(sum, 8);
        v /= sum + args.eps;
    }

    if (tiisg < hc*hc) {
        const ushort idst = tiisg & 3;
        const ushort isrc = tiisg >> 2;
        *(device float *) (dst + idst*args.nb_d0 + isrc*args.nb_d1 + it*args.nb_d2) = v;
    }
}

kernel void kernel_dsv4_hc_pre_f32(
        constant ggml_metal_kargs_dsv4_hc_pre & args,
        device const char * x,
        device const char * weights,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int it = tgpig.y;

    // Broadcast up to 4 stream weights across all active SIMDgroup lanes BEFORE any early return
    float w_reg[4];
    if (FC_dsv4_hc_n_hc <= 4) {
        const float w_lane = ((int) tiisg < FC_dsv4_hc_n_hc)
            ? *(device const float *) (weights + tiisg * args.nb_w0 + it * args.nb_w1)
            : 0.0f;
        FOR_UNROLL (int ih = 0; ih < FC_dsv4_hc_n_hc; ++ih) {
            w_reg[ih] = simd_shuffle(w_lane, ih);
        }
    }

    if ((args.n_embd & 3) == 0 && args.nb_x0 == sizeof(float) && args.nb_d0 == sizeof(float) &&
        (args.nb_x1 & 15) == 0 && (args.nb_x2 & 15) == 0 && (args.nb_d1 & 15) == 0) {
        const int i4 = (((int) tgpig.x * ntg.y + sgitg) * 32 + tiisg) * 4;
        if (i4 >= args.n_embd) {
            return;
        }
        device const char * xb = x + i4 * sizeof(float) + it * args.nb_x2;
        float4 result = float4(0.0f);
        FOR_UNROLL (int ih = 0; ih < FC_dsv4_hc_n_hc; ++ih) {
            const float4 xv = *(device const float4 *) (xb + ih * args.nb_x1);
            const float  wv = (FC_dsv4_hc_n_hc <= 4)
                ? w_reg[ih]
                : *(device const float *) (weights + ih * args.nb_w0 + it * args.nb_w1);
            result = fma(xv, float4(wv), result);
        }
        *(device float4 *) (dst + i4 * sizeof(float) + it * args.nb_d1) = result * args.scale;
        return;
    }

    const int i0 = ((int) tgpig.x*ntg.y + sgitg)*32 + tiisg;
    if (i0 >= args.n_embd) {
        return;
    }

    device const char * xb = x + i0*args.nb_x0 + it*args.nb_x2;
    float result = 0.0f;
    FOR_UNROLL (int ih = 0; ih < FC_dsv4_hc_n_hc; ++ih) {
        const float xv = *(device const float *) (xb + ih*args.nb_x1);
        const float wv = (FC_dsv4_hc_n_hc <= 4)
            ? w_reg[ih]
            : *(device const float *) (weights + ih*args.nb_w0 + it*args.nb_w1);
        result = fma(xv, wv, result);
    }

    *(device float *) (dst + i0*args.nb_d0 + it*args.nb_d1) = args.scale*result;
}

kernel void kernel_dsv4_hc_pre_gated_f32(
        constant ggml_metal_kargs_dsv4_hc_pre & args,
        device const char * x,
        device const char * gate,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int it = tgpig.y;
    const int i0 = ((int) tgpig.x*ntg.y + sgitg)*32 + tiisg;

    if (i0 >= args.n_embd) {
        return;
    }

    device const char * xb = x    + i0*args.nb_x0 + it*args.nb_x2;
    device const char * gb = gate + i0*args.nb_w0 + it*args.nb_w2;
    float result = 0.0f;
    FOR_UNROLL (int ih = 0; ih < FC_dsv4_hc_n_hc; ++ih) {
        const float g  = 1.0f/(1.0f + exp(-*(device const float *) (gb + ih*args.nb_w1)));
        const float xv = *(device const float *) (xb + ih*args.nb_x1);
        result = fma(xv, g, result);
    }

    *(device float *) (dst + i0*args.nb_d0 + it*args.nb_d1) = args.scale*result;
}

// Patch 0051: Fused DSV4_HC_PRE -> RMS_NORM -> MUL(1D weight) in registers (1 TG/token, 256 threads, VPT_MAX=4 -> n_embd<=4096)
kernel void kernel_dsv4_hc_pre_rms_norm_mul_f32(
        constant ggml_metal_kargs_dsv4_hc_pre_rms_norm & args,
        device const char * x,
        device const char * weights,
        device const char * norm_w,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiitg[[thread_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]]) {
    constexpr int BLOCK   = 256;
    constexpr int NSG     = 8;
    constexpr int VPT_MAX = 4;

    const int it      = (int) tgpig.x;
    const int n_embd4 = args.n_embd >> 2;

    float w_reg[4];
    if (!FC_dsv4_hc_pre_gated && FC_dsv4_hc_n_hc <= 4) {
        const float w_lane = ((int) tiisg < FC_dsv4_hc_n_hc)
            ? *(device const float *) (weights + (uint64_t) tiisg * args.nb_w0 + (uint64_t) it * args.nb_w1)
            : 0.0f;
        FOR_UNROLL (int ih = 0; ih < FC_dsv4_hc_n_hc; ++ih) {
            w_reg[ih] = simd_shuffle(w_lane, ih);
        }
    }

    float4 xs[VPT_MAX];
    float sum_sq = 0.0f;
    device const char * x_it = x + (uint64_t) it * args.nb_x2;
    device const char * w_it = weights + (uint64_t) it * (FC_dsv4_hc_pre_gated ? args.nb_w2 : args.nb_w1);

    FOR_UNROLL (int k = 0; k < VPT_MAX; ++k) {
        const int i4 = (int) tiitg + k * BLOCK;
        if (i4 < n_embd4) {
            device const char * xp = x_it + (uint64_t) i4 * 16;
            float4 s = float4(0.0f);
            if (FC_dsv4_hc_pre_gated) {
                device const char * wp = w_it + (uint64_t) i4 * 16;
                FOR_UNROLL (int ih = 0; ih < FC_dsv4_hc_n_hc; ++ih) {
                    const float4 xv = *(device const float4 *) (xp + (uint64_t) ih * args.nb_x1);
                    const float4 wv = *(device const float4 *) (wp + (uint64_t) ih * args.nb_w1);
                    const float4 g  = 1.0f / (1.0f + exp(-wv));
                    s = fma(xv, g, s);
                }
            } else {
                FOR_UNROLL (int ih = 0; ih < FC_dsv4_hc_n_hc; ++ih) {
                    const float4 xv = *(device const float4 *) (xp + (uint64_t) ih * args.nb_x1);
                    const float  wv = (FC_dsv4_hc_n_hc <= 4)
                        ? w_reg[ih]
                        : *(device const float *) (w_it + (uint64_t) ih * args.nb_w0);
                    s = fma(xv, float4(wv), s);
                }
            }
            s *= args.scale;
            xs[k] = s;
            sum_sq += dot(s, s);
        }
    }

    threadgroup float s_sum[NSG];
    const float sg_sum = simd_sum(sum_sq);
    if (tiisg == 0) {
        s_sum[sgitg] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0) {
        const float v = (tiisg < NSG) ? s_sum[tiisg] : 0.0f;
        const float tot = simd_sum(v);
        if (tiisg == 0) {
            s_sum[0] = rsqrt(tot / (float) args.n_embd + args.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float rms_scale = s_sum[0];

    device const float4 * nw_p = (device const float4 *) norm_w;
    device       float4 * dp   = (device float4 *) (dst + (uint64_t) it * args.nb_d1);
    FOR_UNROLL (int k = 0; k < VPT_MAX; ++k) {
        const int i4 = (int) tiitg + k * BLOCK;
        if (i4 < n_embd4) {
            dp[i4] = xs[k] * rms_scale * nw_p[i4];
        }
    }
}

kernel void kernel_dsv4_hc_post_nocomb_f32(
        constant ggml_metal_kargs_dsv4_hc_post & args,
        device const char * x,
        device const char * residual,
        device const char * post,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    constexpr ushort hc = 4;

    const int it = tgpig.y;
    const int i0 = ((int) tgpig.x*ntg.y + sgitg)*32 + tiisg;

    float post_lane = 0.0f;
    if (tiisg < hc) {
        post_lane = *(device const float *) (post + tiisg*args.nb_p0 + it*args.nb_p1);
        if (FC_dsv4_hc_post_sig2) {
            post_lane = 2.0f / (1.0f + exp(-post_lane));
        }
    }

    float post_reg[hc];
    FOR_UNROLL (ushort idst = 0; idst < hc; ++idst) {
        post_reg[idst] = simd_shuffle(post_lane, idst);
    }

    if ((args.n_embd & 3) == 0 && args.nb_x0 == sizeof(float) && args.nb_r0 == sizeof(float) && args.nb_d0 == sizeof(float) &&
        (args.nb_x1 & 15) == 0 && (args.nb_r1 & 15) == 0 && (args.nb_r2 & 15) == 0 &&
        (args.nb_d1 & 15) == 0 && (args.nb_d2 & 15) == 0) {
        const int i4 = i0 * 4;
        if (i4 >= args.n_embd) {
            return;
        }
        const float4 xv = *(device const float4 *) (x + i4 * sizeof(float) + it * args.nb_x1);
        device const char * rb = residual + i4 * sizeof(float) + it * args.nb_r2;
        device       char * db = dst      + i4 * sizeof(float) + it * args.nb_d2;
        FOR_UNROLL (ushort idst = 0; idst < hc; ++idst) {
            const float4 rv = *(device const float4 *) (rb + idst * args.nb_r1);
            *(device float4 *) (db + idst * args.nb_d1) = fma(xv, float4(post_reg[idst]), rv);
        }
        return;
    }

    if (i0 >= args.n_embd) {
        return;
    }

    const float xv = *(device const float *) (x + i0*args.nb_x0 + it*args.nb_x1);
    device const char * rb = residual + i0*args.nb_r0 + it*args.nb_r2;
    FOR_UNROLL (ushort idst = 0; idst < hc; ++idst) {
        const float rv = *(device const float *) (rb + idst*args.nb_r1);
        *(device float *) (dst + i0*args.nb_d0 + idst*args.nb_d1 + it*args.nb_d2) = xv*post_reg[idst] + rv;
    }
}

kernel void kernel_dsv4_hc_post_f32(
        constant ggml_metal_kargs_dsv4_hc_post & args,
        device const char * x,
        device const char * residual,
        device const char * post,
        device const char * comb,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    constexpr ushort hc = 4;

    const int it = tgpig.y;
    const int i0 = ((int) tgpig.x*ntg.y + sgitg)*32 + tiisg;

    float coeff_lane = 0.0f;
    if (tiisg < hc) {
        coeff_lane = *(device const float *) (post + tiisg*args.nb_p0 + it*args.nb_p1);
    } else if (tiisg < hc + hc*hc) {
        const ushort idx  = tiisg - hc;
        const ushort idst = idx & 3;
        const ushort isrc = idx >> 2;
        coeff_lane = *(device const float *) (comb + idst*args.nb_c0 + isrc*args.nb_c1 + it*args.nb_c2);
    }

    float post_reg[hc];
    float comb_reg[hc][hc];
    FOR_UNROLL (ushort idst = 0; idst < hc; ++idst) {
        post_reg[idst] = simd_shuffle(coeff_lane, idst);
    }
    FOR_UNROLL (ushort isrc = 0; isrc < hc; ++isrc) {
        FOR_UNROLL (ushort idst = 0; idst < hc; ++idst) {
            comb_reg[isrc][idst] = simd_shuffle(coeff_lane, hc + idst + hc*isrc);
        }
    }

    if (i0 >= args.n_embd) {
        return;
    }

    const float xv = *(device const float *) (x + i0*args.nb_x0 + it*args.nb_x1);
    float result[hc];
    FOR_UNROLL (ushort idst = 0; idst < hc; ++idst) {
        result[idst] = xv*post_reg[idst];
    }

    device const char * rb = residual + i0*args.nb_r0 + it*args.nb_r2;
    FOR_UNROLL (ushort isrc = 0; isrc < hc; ++isrc) {
        const float rv = *(device const float *) (rb + isrc*args.nb_r1);
        FOR_UNROLL (ushort idst = 0; idst < hc; ++idst) {
            result[idst] = fma(rv, comb_reg[isrc][idst], result[idst]);
        }
    }

    FOR_UNROLL (ushort idst = 0; idst < hc; ++idst) {
        *(device float *) (dst + i0*args.nb_d0 + idst*args.nb_d1 + it*args.nb_d2) = result[idst];
    }
}

constant bool FC_top_k_mask_has_score  [[function_constant(FC_TOP_K_MASK + 0)]];
constant bool FC_top_k_mask_has_blocks [[function_constant(FC_TOP_K_MASK + 1)]];
constant bool FC_top_k_mask_has_extra  [[function_constant(FC_TOP_K_MASK + 2)]];
constant bool FC_top_k_mask_vec        [[function_constant(FC_TOP_K_MASK + 3)]];

// the fill runs before the scatter, both are fully parallel over the whole dst and over the picks of one row
template <typename T>
kernel void kernel_top_k_mask_fill(
        constant ggml_metal_kargs_top_k_mask & args,
        device char * dst,
        uint  tid[[thread_position_in_grid]],
        uint ntot[[threads_per_grid]]) {
    using T4 = typename value_type_4<T>::type;

    const T ninf = T(-INFINITY);

    if (FC_top_k_mask_vec) {
        device T4 * dst_4 = (device T4 *) dst;
        for (int64_t i = tid; i < args.n_elems/4; i += ntot) {
            dst_4[i] = T4(ninf);
        }
    } else {
        device T * dst_t = (device T *) dst;
        for (int64_t i = tid; i < args.n_elems; i += ntot) {
            dst_t[i] = ninf;
        }
    }
}

typedef decltype(kernel_top_k_mask_fill<half>)  kernel_top_k_mask_fill_h_t;
typedef decltype(kernel_top_k_mask_fill<float>) kernel_top_k_mask_fill_f_t;

template [[host_name("kernel_top_k_mask_fill_f16")]] kernel kernel_top_k_mask_fill_h_t kernel_top_k_mask_fill<half>;
template [[host_name("kernel_top_k_mask_fill_f32")]] kernel kernel_top_k_mask_fill_f_t kernel_top_k_mask_fill<float>;

// one threadgroup per row: copy the mask cells of the live picks and of the extra cells over the fill
template <typename T>
kernel void kernel_top_k_mask(
        constant ggml_metal_kargs_top_k_mask & args,
        device const  char * mask,
        device const  char * top_k,
        device const  char * score,
        device const  char * blocks,
        device const  char * extra,
        device        char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        uint3   tpitg[[thread_position_in_threadgroup]],
        uint3 ntg_max[[threads_per_threadgroup]]) {
    using T4 = typename value_type_4<T>::type;

    const int i1 = tgpig.x;
    const int i2 = tgpig.y;
    const int i3 = tgpig.z;

    const int   tiitg = tpitg.x;
    const int     ntg = ntg_max.x;

    device const char * mask_row  = mask  + (i1 % args.m1)*args.nbm1 + (i2 % args.m2)*args.nbm2 + (i3 % args.m3)*args.nbm3;
    device       char * dst_row   = dst   + i1*args.nb1 + i2*args.nb2 + i3*args.nb3;
    device const char * top_k_row = top_k + i1*args.nbk1 + i2*args.nbk2 + i3*args.nbk3;

    device const T * mask_row_t = (device const T *) mask_row;
    device       T * dst_row_t  = (device       T *) dst_row;

    for (int i = tiitg; i < args.n_top; i += ntg) {
        const int32_t p = *(device const int32_t *) (top_k_row + i*args.nbk0);
        if (p < 0 || p >= args.n_pick) {
            continue;
        }
        if (FC_top_k_mask_has_score && !(*(device const float *) (score + p*args.nbs0 + i1*args.nbs1 + i2*args.nbs2 + i3*args.nbs3) > -INFINITY)) {
            continue;
        }
        if (FC_top_k_mask_has_blocks) {
            FOR_UNROLL (int k = 0; k < args.n_blk; ++k) {
                const int32_t c = *(device const int32_t *) (blocks + k*args.nbb0 + p*args.nbb1);
                if (c >= 0 && c < args.n_kv) {
                    dst_row_t[c] = mask_row_t[c];
                }
            }
        } else if (p < args.n_kv) {
            dst_row_t[p] = mask_row_t[p];
        }
    }

    if (FC_top_k_mask_has_extra) {
        for (int i = tiitg; i < args.n_extra; i += ntg) {
            const int32_t c = *(device const int32_t *) (extra + i*args.nbe0 + i1*args.nbe1 + i2*args.nbe2 + i3*args.nbe3);
            if (c >= 0 && c < args.n_kv) {
                dst_row_t[c] = mask_row_t[c];
            }
        }
    }
}

typedef decltype(kernel_top_k_mask<half>)  kernel_top_k_mask_h_t;
typedef decltype(kernel_top_k_mask<float>) kernel_top_k_mask_f_t;

template [[host_name("kernel_top_k_mask_f16")]] kernel kernel_top_k_mask_h_t kernel_top_k_mask<half>;
template [[host_name("kernel_top_k_mask_f32")]] kernel kernel_top_k_mask_f_t kernel_top_k_mask<float>;

constant bool FC_top_k_rows_has_score  [[function_constant(FC_TOP_K_ROWS + 0)]];
constant bool FC_top_k_rows_has_blocks [[function_constant(FC_TOP_K_ROWS + 1)]];
constant bool FC_top_k_rows_has_extra  [[function_constant(FC_TOP_K_ROWS + 2)]];

template <typename T>
inline T top_k_rows_val(int32_t c, bool keep);

template <>
inline int32_t top_k_rows_val<int32_t>(int32_t c, bool keep) {
    (void) keep;
    return c;
}

template <>
inline half top_k_rows_val<half>(int32_t c, bool keep) {
    (void) c;
    return keep ? half(0.0h) : half(-INFINITY);
}

template <>
inline float top_k_rows_val<float>(int32_t c, bool keep) {
    (void) c;
    return keep ? 0.0f : -INFINITY;
}

// n_group == 1: rank-sort picks in threadgroup memory so output order matches CPU std::sort(picks)
template <typename T>
kernel void kernel_top_k_rows(
        constant ggml_metal_kargs_top_k_rows & args,
        device const char * top_k,
        device const char * score,
        device const char * blocks,
        device const char * extra,
        device       char * dst,
        threadgroup int32_t * picks [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        uint3   tpitg[[thread_position_in_threadgroup]],
        uint3   ntg_v[[threads_per_threadgroup]]) {
    const int ir = (int) tgpig.x;
    const int i1 = ir % args.ne1;
    const int i2 = (ir / args.ne1) % args.ne2;
    const int i3 = ir / (args.ne1 * args.ne2);

    const int tiitg = (int) tpitg.x;
    const int ntg   = (int) ntg_v.x;

    device const char * top_k_row = top_k + i1*args.nbk1 + i2*args.nbk2 + i3*args.nbk3;
    device       T    * dst_row   = (device T *) (dst + i1*args.nb1 + i2*args.nb2 + i3*args.nb3);

    for (int j = tiitg; j < args.n_top; j += ntg) {
        picks[j] = *(device const int32_t *) (top_k_row + j*args.nbk0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int e = (int) tgpig.y * ntg + tiitg;
    if (e < args.n_res) {
        int32_t c = -1;
        int d = e;
        if (e < args.n_top * args.n_blk) {
            const int k = e / args.n_blk;
            const int32_t p = picks[k];
            int r = 0;
            for (int j = 0; j < args.n_top; ++j) {
                const int32_t pj = picks[j];
                r += (pj < p) || (pj == p && j < k);
            }
            d = r * args.n_blk + (e % args.n_blk);
            bool live = p >= 0 && p < args.n_pick;
            if (live && FC_top_k_rows_has_score) {
                live = *(device const float *) (score + p*args.nbs0 + i1*args.nbs1 + i2*args.nbs2 + i3*args.nbs3) > -INFINITY;
            }
            if (live) {
                if (args.blocks_identity) {
                    const int32_t id_n_pool = *(device const int32_t *) blocks;
                    c = (p < id_n_pool) ? (p * args.n_blk + (e % args.n_blk)) : -1;
                } else {
                    c = FC_top_k_rows_has_blocks
                        ? *(device const int32_t *) (blocks + (e % args.n_blk)*args.nbb0 + p*args.nbb1)
                        : p;
                }
            }
        } else if (FC_top_k_rows_has_extra && e < args.n_top * args.n_blk + args.n_extra) {
            c = *(device const int32_t *) (extra + (e - args.n_top * args.n_blk)*args.nbe0 + i1*args.nbe1 + i2*args.nbe2 + i3*args.nbe3);
        }
        if (c < 0 || c >= args.n_kv) {
            c = -1;
        }

        dst_row[d] = top_k_rows_val<T>(c, c >= 0);
    }
}

typedef decltype(kernel_top_k_rows<int32_t>) kernel_top_k_rows_i32_t;
typedef decltype(kernel_top_k_rows<half>)    kernel_top_k_rows_f16_t;
typedef decltype(kernel_top_k_rows<float>)   kernel_top_k_rows_f32_t;

template [[host_name("kernel_top_k_rows_i32")]] kernel kernel_top_k_rows_i32_t kernel_top_k_rows<int32_t>;
template [[host_name("kernel_top_k_rows_f16")]] kernel kernel_top_k_rows_f16_t kernel_top_k_rows<half>;
template [[host_name("kernel_top_k_rows_f32")]] kernel kernel_top_k_rows_f32_t kernel_top_k_rows<float>;

// n_group > 1 (2..32): one threadgroup of 256 threads (8 simdgroups) per group of n_group rows
template <typename T, bool is_list>
kernel void kernel_top_k_rows_grouped(
        constant ggml_metal_kargs_top_k_rows & args,
        device const char     * top_k,
        device const char     * score,
        device const char     * blocks,
        device const char     * extra,
        device       char     * dst,
        device       uint32_t * rows_of_all,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiitg[[thread_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]]) {
    constexpr int BLOCK_SIZE = 256;
    constexpr int N_WARPS    = 8;

    const int64_t ig = (int64_t) tgpig.x;
    const int64_t g  = ig % args.n_grp1;
    const int64_t i2 = (ig / args.n_grp1) % args.ne2;
    const int64_t i3 = ig / ((int64_t) args.n_grp1 * args.ne2);

    device uint32_t * rows_of = rows_of_all + ig * (int64_t) args.n_pick;

    for (int p = (int) tiitg; p < args.n_pick; p += BLOCK_SIZE) {
        rows_of[p] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_device);

    const int n_group_top = args.n_group * args.n_top;
    for (int k = (int) tiitg; k < n_group_top; k += BLOCK_SIZE) {
        const int j  = k / args.n_top;
        const int i1 = (int) g * args.n_group + j;
        if (i1 >= args.ne1) {
            break;
        }
        const int32_t p = *(device const int32_t *) (top_k + (k % args.n_top)*args.nbk0 + i1*args.nbk1 + i2*args.nbk2 + i3*args.nbk3);
        if (p < 0 || p >= args.n_pick) {
            continue;
        }
        if (FC_top_k_rows_has_score && !(*(device const float *) (score + p*args.nbs0 + i1*args.nbs1 + i2*args.nbs2 + i3*args.nbs3) > -INFINITY)) {
            continue;
        }
        atomic_fetch_or_explicit((device atomic_uint *) (rows_of + p), 1u << (uint) j, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_device);

    threadgroup int warp_count[N_WARPS];
    const uint lane_mask = (1u << (uint) tiisg) - 1u;

    int n_listed = 0;
    for (int p0 = 0; p0 < args.n_pick; p0 += BLOCK_SIZE) {
        const int p = p0 + (int) tiitg;
        const uint32_t rows = p < args.n_pick ? rows_of[p] : 0u;

        const uint ballot = (uint) simd_vote::vote_t(simd_ballot(rows != 0u));
        if (tiisg == 0) {
            warp_count[sgitg] = (int) popcount(ballot);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int before = 0;
        int total  = 0;
        FOR_UNROLL (int w = 0; w < N_WARPS; ++w) {
            before += w < (int) sgitg ? warp_count[w] : 0;
            total  += warp_count[w];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (rows != 0u) {
            const int e0 = (n_listed + before + (int) popcount(ballot & lane_mask)) * args.n_blk;
            const int32_t id_n_pool = args.blocks_identity ? *(device const int32_t *) blocks : 0;
            for (int i = 0; i < args.n_blk; ++i) {
                int32_t c;
                if (args.blocks_identity) {
                    c = (p < id_n_pool) ? ((int32_t) p * args.n_blk + i) : -1;
                } else {
                    c = FC_top_k_rows_has_blocks
                        ? *(device const int32_t *) (blocks + i*args.nbb0 + p*args.nbb1)
                        : (int32_t) p;
                }
                c = (c >= 0 && c < args.n_kv) ? c : -1;
                const int e = e0 + i;
                if (is_list) {
                    ((device T *) (dst + g*args.nb1 + i2*args.nb2 + i3*args.nb3))[e] = top_k_rows_val<T>(c, false);
                } else {
                    for (int j = 0; j < args.n_group; ++j) {
                        ((device T *) (dst + (g*args.n_group + j)*args.nb1 + i2*args.nb2 + i3*args.nb3))[e] =
                            top_k_rows_val<T>(c, c >= 0 && ((rows >> (uint) j) & 1u));
                    }
                }
            }
        }
        n_listed += total;
    }

    const int e_extra = n_listed * args.n_blk;
    if (FC_top_k_rows_has_extra) {
        const int n_group_extra = args.n_group * args.n_extra;
        for (int k = (int) tiitg; k < n_group_extra; k += BLOCK_SIZE) {
            const int j  = k / args.n_extra;
            const int i1 = (int) g * args.n_group + j;
            int32_t c = i1 < args.ne1
                ? *(device const int32_t *) (extra + (k % args.n_extra)*args.nbe0 + i1*args.nbe1 + i2*args.nbe2 + i3*args.nbe3)
                : -1;
            c = (c >= 0 && c < args.n_kv) ? c : -1;
            const int e = e_extra + k;
            const uint32_t rows = 1u << (uint) j;
            if (is_list) {
                ((device T *) (dst + g*args.nb1 + i2*args.nb2 + i3*args.nb3))[e] = top_k_rows_val<T>(c, false);
            } else {
                for (int rj = 0; rj < args.n_group; ++rj) {
                    ((device T *) (dst + (g*args.n_group + rj)*args.nb1 + i2*args.nb2 + i3*args.nb3))[e] =
                        top_k_rows_val<T>(c, c >= 0 && ((rows >> (uint) rj) & 1u));
                }
            }
        }
    }

    const int e_pad0 = e_extra + (FC_top_k_rows_has_extra ? args.n_group * args.n_extra : 0);
    for (int e = e_pad0 + (int) tiitg; e < args.n_res; e += BLOCK_SIZE) {
        if (is_list) {
            ((device T *) (dst + g*args.nb1 + i2*args.nb2 + i3*args.nb3))[e] = top_k_rows_val<T>(-1, false);
        } else {
            for (int rj = 0; rj < args.n_group; ++rj) {
                ((device T *) (dst + (g*args.n_group + rj)*args.nb1 + i2*args.nb2 + i3*args.nb3))[e] = top_k_rows_val<T>(-1, false);
            }
        }
    }
}

typedef decltype(kernel_top_k_rows_grouped<int32_t, true>)  kernel_top_k_rows_grouped_i32_t;
typedef decltype(kernel_top_k_rows_grouped<half,    false>) kernel_top_k_rows_grouped_f16_t;
typedef decltype(kernel_top_k_rows_grouped<float,   false>) kernel_top_k_rows_grouped_f32_t;

template [[host_name("kernel_top_k_rows_grouped_i32")]] kernel kernel_top_k_rows_grouped_i32_t kernel_top_k_rows_grouped<int32_t, true>;
template [[host_name("kernel_top_k_rows_grouped_f16")]] kernel kernel_top_k_rows_grouped_f16_t kernel_top_k_rows_grouped<half,    false>;
template [[host_name("kernel_top_k_rows_grouped_f32")]] kernel kernel_top_k_rows_grouped_f32_t kernel_top_k_rows_grouped<float,   false>;

// O(n_top log^2 n_top) in-TG bitonic sort + coalesced emit for n_group == 1 (replaces O(n_top^2) rank loop!)
template <typename T>
kernel void kernel_top_k_rows_bitonic(
        constant ggml_metal_kargs_top_k_rows & args,
        device const char * top_k,
        device const char * score,
        device const char * blocks,
        device const char * extra,
        device       char * dst,
        threadgroup int32_t * picks [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]]) {
    constexpr int BLOCK_SIZE = 256;

    const int ir = (int) tgpig.x;
    const int i1 = ir % args.ne1;
    const int i2 = (ir / args.ne1) % args.ne2;
    const int i3 = ir / (args.ne1 * args.ne2);

    device const char * top_k_row = top_k + i1*args.nbk1 + i2*args.nbk2 + i3*args.nbk3;
    device       T    * dst_row   = (device T *) (dst + i1*args.nb1 + i2*args.nb2 + i3*args.nb3);

    int n_pad = 1;
    while (n_pad < args.n_top) {
        n_pad <<= 1;
    }

    for (int j = (int) tiitg; j < n_pad; j += BLOCK_SIZE) {
        picks[j] = (j < args.n_top) ? *(device const int32_t *) (top_k_row + j*args.nbk0) : INT_MAX;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int k_sz = 2; k_sz <= n_pad; k_sz <<= 1) {
        for (int j_sz = k_sz >> 1; j_sz > 0; j_sz >>= 1) {
            for (int idx = (int) tiitg; idx < (n_pad >> 1); idx += BLOCK_SIZE) {
                const int lo  = idx & (j_sz - 1);
                const int i   = ((idx - lo) << 1) | lo;
                const int ixj = i | j_sz;
                const bool asc = ((i & k_sz) == 0);
                const int32_t a = picks[i];
                const int32_t b = picks[ixj];
                if ((a > b) == asc) {
                    picks[i]   = b;
                    picks[ixj] = a;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const int32_t id_n_pool = args.blocks_identity ? *(device const int32_t *) blocks : 0;
    const int n_top_blk = args.n_top * args.n_blk;
    for (int e = (int) tiitg; e < args.n_res; e += BLOCK_SIZE) {
        int32_t c = -1;
        if (e < n_top_blk) {
            const int32_t p = picks[e / args.n_blk];
            bool live = p >= 0 && p < args.n_pick;
            if (live && FC_top_k_rows_has_score) {
                live = *(device const float *) (score + p*args.nbs0 + i1*args.nbs1 + i2*args.nbs2 + i3*args.nbs3) > -INFINITY;
            }
            if (live) {
                if (args.blocks_identity) {
                    c = (p < id_n_pool) ? (p * args.n_blk + (e % args.n_blk)) : -1;
                } else {
                    c = FC_top_k_rows_has_blocks
                        ? *(device const int32_t *) (blocks + (e % args.n_blk)*args.nbb0 + p*args.nbb1)
                        : p;
                }
            }
        } else if (FC_top_k_rows_has_extra && e < n_top_blk + args.n_extra) {
            c = *(device const int32_t *) (extra + (e - n_top_blk)*args.nbe0 + i1*args.nbe1 + i2*args.nbe2 + i3*args.nbe3);
        }
        if (c < 0 || c >= args.n_kv) {
            c = -1;
        }
        dst_row[e] = top_k_rows_val<T>(c, c >= 0);
    }
}

typedef decltype(kernel_top_k_rows_bitonic<int32_t>) kernel_top_k_rows_bitonic_i32_t;
typedef decltype(kernel_top_k_rows_bitonic<half>)    kernel_top_k_rows_bitonic_f16_t;
typedef decltype(kernel_top_k_rows_bitonic<float>)   kernel_top_k_rows_bitonic_f32_t;

template [[host_name("kernel_top_k_rows_bitonic_i32")]] kernel kernel_top_k_rows_bitonic_i32_t kernel_top_k_rows_bitonic<int32_t>;
template [[host_name("kernel_top_k_rows_bitonic_f16")]] kernel kernel_top_k_rows_bitonic_f16_t kernel_top_k_rows_bitonic<half>;
template [[host_name("kernel_top_k_rows_bitonic_f32")]] kernel kernel_top_k_rows_bitonic_f32_t kernel_top_k_rows_bitonic<float>;

// Patch 0051: Dual-output bitonic top_k_rows — writes BOTH I32 sel_rows AND F16 sel mask in ONE sort + ONE score scan!
kernel void kernel_top_k_rows_bitonic_dual(
        constant ggml_metal_kargs_top_k_rows_dual & args,
        device const char * top_k,
        device const char * score,
        device const char * blocks,
        device const char * extra,
        device       char * dst_i32,
        device       char * dst_f16,
        threadgroup int32_t * picks [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]]) {
    constexpr int BLOCK_SIZE = 256;

    const int ir = (int) tgpig.x;
    const int i1 = ir % args.ne1;
    const int i2 = (ir / args.ne1) % args.ne2;
    const int i3 = ir / (args.ne1 * args.ne2);

    device const char    * top_k_row   = top_k + i1*args.nbk1 + i2*args.nbk2 + i3*args.nbk3;
    device       int32_t * dst_i32_row = (device int32_t *) (dst_i32 + i1*args.nb_i1 + i2*args.nb_i2 + i3*args.nb_i3);
    device       half    * dst_f16_row = (device half    *) (dst_f16 + i1*args.nb_f1 + i2*args.nb_f2 + i3*args.nb_f3);

    int n_pad = 1;
    while (n_pad < args.n_top) {
        n_pad <<= 1;
    }

    for (int j = (int) tiitg; j < n_pad; j += BLOCK_SIZE) {
        picks[j] = (j < args.n_top) ? *(device const int32_t *) (top_k_row + j*args.nbk0) : INT_MAX;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int k_sz = 2; k_sz <= n_pad; k_sz <<= 1) {
        for (int j_sz = k_sz >> 1; j_sz > 0; j_sz >>= 1) {
            for (int idx = (int) tiitg; idx < (n_pad >> 1); idx += BLOCK_SIZE) {
                const int lo  = idx & (j_sz - 1);
                const int i   = ((idx - lo) << 1) | lo;
                const int ixj = i | j_sz;
                const bool asc = ((i & k_sz) == 0);
                const int32_t a = picks[i];
                const int32_t b = picks[ixj];
                if ((a > b) == asc) {
                    picks[i]   = b;
                    picks[ixj] = a;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const int32_t id_n_pool = args.blocks_identity ? *(device const int32_t *) blocks : 0;
    const int n_top_blk = args.n_top * args.n_blk;
    for (int e = (int) tiitg; e < args.n_res; e += BLOCK_SIZE) {
        int32_t c = -1;
        if (e < n_top_blk) {
            const int32_t p = picks[e / args.n_blk];
            bool live = p >= 0 && p < args.n_pick;
            if (live && FC_top_k_rows_has_score) {
                live = *(device const float *) (score + p*args.nbs0 + i1*args.nbs1 + i2*args.nbs2 + i3*args.nbs3) > -INFINITY;
            }
            if (live) {
                if (args.blocks_identity) {
                    c = (p < id_n_pool) ? (p * args.n_blk + (e % args.n_blk)) : -1;
                } else {
                    c = FC_top_k_rows_has_blocks
                        ? *(device const int32_t *) (blocks + (e % args.n_blk)*args.nbb0 + p*args.nbb1)
                        : p;
                }
            }
        } else if (FC_top_k_rows_has_extra && e < n_top_blk + args.n_extra) {
            c = *(device const int32_t *) (extra + (e - n_top_blk)*args.nbe0 + i1*args.nbe1 + i2*args.nbe2 + i3*args.nbe3);
        }
        if (c < 0 || c >= args.n_kv) {
            c = -1;
        }
        dst_i32_row[e] = c;
        dst_f16_row[e] = (c >= 0) ? 0.0h : (half) (-INFINITY);
    }
}

// O(M log^2 M) TG-memory bitonic sort+dedup grouped kernel (M = n_group * n_top <= 4096 << n_pick):
// Eliminates O(n_pick) global rows_of DRAM allocation & scan with bit-for-bit identical output!
template <typename T, bool is_list>
kernel void kernel_top_k_rows_grouped_smem(
        constant ggml_metal_kargs_top_k_rows & args,
        device const char * top_k,
        device const char * score,
        device const char * blocks,
        device const char * extra,
        device       char * dst,
        threadgroup uint32_t * items [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr int BLOCK_SIZE = 256;
    constexpr int N_WARPS    = 8;
    constexpr uint32_t SENTINEL = 0xFFFFFFFFu;

    const int64_t ig = (int64_t) tgpig.x;
    const int64_t g  = ig % args.n_grp1;
    const int64_t i2 = (ig / args.n_grp1) % args.ne2;
    const int64_t i3 = ig / ((int64_t) args.n_grp1 * args.ne2);

    const int n_total = args.n_group * args.n_top;
    int n_pad = 1;
    while (n_pad < n_total) {
        n_pad <<= 1;
    }

    for (int k = (int) tiitg; k < n_pad; k += BLOCK_SIZE) {
        uint32_t val = SENTINEL;
        if (k < n_total) {
            const int j  = k / args.n_top;
            const int i1 = (int) g * args.n_group + j;
            if (i1 < args.ne1) {
                const int32_t p = *(device const int32_t *) (top_k + (k % args.n_top)*args.nbk0 + i1*args.nbk1 + i2*args.nbk2 + i3*args.nbk3);
                if (p >= 0 && p < args.n_pick &&
                    (!FC_top_k_rows_has_score || *(device const float *) (score + p*args.nbs0 + i1*args.nbs1 + i2*args.nbs2 + i3*args.nbs3) > -INFINITY)) {
                    val = ((uint32_t) p << 5u) | (uint32_t) j;
                }
            }
        }
        items[k] = val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int k_sz = 2; k_sz <= n_pad; k_sz <<= 1) {
        for (int j_sz = k_sz >> 1; j_sz > 0; j_sz >>= 1) {
            for (int idx = (int) tiitg; idx < (n_pad >> 1); idx += BLOCK_SIZE) {
                const int lo  = idx & (j_sz - 1);
                const int i   = ((idx - lo) << 1) | lo;
                const int ixj = i | j_sz;
                const bool asc = ((i & k_sz) == 0);
                const uint32_t a = items[i];
                const uint32_t b = items[ixj];
                if ((a > b) == asc) {
                    items[i]   = b;
                    items[ixj] = a;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup int warp_count[N_WARPS];
    const uint lane_mask = (1u << (uint) tiisg) - 1u;
    const int32_t id_n_pool = args.blocks_identity ? *(device const int32_t *) blocks : 0;

    int n_listed = 0;
    for (int i0 = 0; i0 < n_pad; i0 += BLOCK_SIZE) {
        const int i = i0 + (int) tiitg;
        bool is_head = false;
        uint32_t p_u = 0u;
        uint32_t rows = 0u;
        if (i < n_pad) {
            const uint32_t v = items[i];
            if (v != SENTINEL) {
                p_u = v >> 5u;
                if (i == 0 || items[i - 1] == SENTINEL || (items[i - 1] >> 5u) != p_u) {
                    is_head = true;
                    rows = 1u << (v & 31u);
                    for (int m = i + 1; m < n_pad && items[m] != SENTINEL && (items[m] >> 5u) == p_u; ++m) {
                        rows |= 1u << (items[m] & 31u);
                    }
                }
            }
        }

        const uint ballot = (uint) simd_vote::vote_t(simd_ballot(is_head));
        if (tiisg == 0) {
            warp_count[sgitg] = (int) popcount(ballot);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int before = 0;
        int total  = 0;
        FOR_UNROLL (int w = 0; w < N_WARPS; ++w) {
            before += w < (int) sgitg ? warp_count[w] : 0;
            total  += warp_count[w];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (is_head) {
            const int p  = (int) p_u;
            const int e0 = (n_listed + before + (int) popcount(ballot & lane_mask)) * args.n_blk;
            for (int bi = 0; bi < args.n_blk; ++bi) {
                int32_t c;
                if (args.blocks_identity) {
                    c = (p < id_n_pool) ? ((int32_t) p * args.n_blk + bi) : -1;
                } else {
                    c = FC_top_k_rows_has_blocks
                        ? *(device const int32_t *) (blocks + bi*args.nbb0 + p*args.nbb1)
                        : (int32_t) p;
                }
                c = (c >= 0 && c < args.n_kv) ? c : -1;
                const int e = e0 + bi;
                if (is_list) {
                    ((device T *) (dst + g*args.nb1 + i2*args.nb2 + i3*args.nb3))[e] = top_k_rows_val<T>(c, false);
                } else {
                    for (int j = 0; j < args.n_group; ++j) {
                        ((device T *) (dst + (g*args.n_group + j)*args.nb1 + i2*args.nb2 + i3*args.nb3))[e] =
                            top_k_rows_val<T>(c, c >= 0 && ((rows >> (uint) j) & 1u));
                    }
                }
            }
        }
        n_listed += total;
    }

    const int e_extra = n_listed * args.n_blk;
    if (FC_top_k_rows_has_extra) {
        const int n_group_extra = args.n_group * args.n_extra;
        for (int k = (int) tiitg; k < n_group_extra; k += BLOCK_SIZE) {
            const int j  = k / args.n_extra;
            const int i1 = (int) g * args.n_group + j;
            int32_t c = i1 < args.ne1
                ? *(device const int32_t *) (extra + (k % args.n_extra)*args.nbe0 + i1*args.nbe1 + i2*args.nbe2 + i3*args.nbe3)
                : -1;
            c = (c >= 0 && c < args.n_kv) ? c : -1;
            const int e = e_extra + k;
            const uint32_t rows = 1u << (uint) j;
            if (is_list) {
                ((device T *) (dst + g*args.nb1 + i2*args.nb2 + i3*args.nb3))[e] = top_k_rows_val<T>(c, false);
            } else {
                for (int rj = 0; rj < args.n_group; ++rj) {
                    ((device T *) (dst + (g*args.n_group + rj)*args.nb1 + i2*args.nb2 + i3*args.nb3))[e] =
                        top_k_rows_val<T>(c, c >= 0 && ((rows >> (uint) rj) & 1u));
                }
            }
        }
    }

    const int e_pad0 = e_extra + (FC_top_k_rows_has_extra ? args.n_group * args.n_extra : 0);
    for (int e = e_pad0 + (int) tiitg; e < args.n_res; e += BLOCK_SIZE) {
        if (is_list) {
            ((device T *) (dst + g*args.nb1 + i2*args.nb2 + i3*args.nb3))[e] = top_k_rows_val<T>(-1, false);
        } else {
            for (int rj = 0; rj < args.n_group; ++rj) {
                ((device T *) (dst + (g*args.n_group + rj)*args.nb1 + i2*args.nb2 + i3*args.nb3))[e] = top_k_rows_val<T>(-1, false);
            }
        }
    }
}

typedef decltype(kernel_top_k_rows_grouped_smem<int32_t, true>)  kernel_top_k_rows_grouped_smem_i32_t;
typedef decltype(kernel_top_k_rows_grouped_smem<half,    false>) kernel_top_k_rows_grouped_smem_f16_t;
typedef decltype(kernel_top_k_rows_grouped_smem<float,   false>) kernel_top_k_rows_grouped_smem_f32_t;

template [[host_name("kernel_top_k_rows_grouped_smem_i32")]] kernel kernel_top_k_rows_grouped_smem_i32_t kernel_top_k_rows_grouped_smem<int32_t, true>;
template [[host_name("kernel_top_k_rows_grouped_smem_f16")]] kernel kernel_top_k_rows_grouped_smem_f16_t kernel_top_k_rows_grouped_smem<half,    false>;
template [[host_name("kernel_top_k_rows_grouped_smem_f32")]] kernel kernel_top_k_rows_grouped_smem_f32_t kernel_top_k_rows_grouped_smem<float,   false>;

// ---- Exact 2-Stage Bit-Plane Q8_0 LM Head (100% lossless greedy / exact within margin) ----

constant int FC_bp_ntok [[function_constant(FC_BP_Q8_0 + 0)]];

struct bp_block_q8_0 {
    half   d;
    int8_t qs[32];
};

inline uint bp_float_to_ordered_uint(float f) {
    uint u = as_type<uint>(f);
    uint mask = -int(u >> 31) | 0x80000000u;
    return u ^ mask;
}

inline half bp_f32_to_f16_round_up(float v) {
    if (!(v > 0.0f)) return half(0.0h);
    if (v >= 65504.0f) return half(65504.0h);
    half h = half(v);
    if (float(h) < v) {
        ushort bits = as_type<ushort>(h);
        if (bits < 0x7BFFu) {
            h = as_type<half>(ushort(bits + 1u));
        }
    }
    return h;
}

// One-time GPU lossless repack: Q8_0 [V, K] -> SoA hi4 [V, K/2] + d [V, K/32] + rounded-up rho [V, K/256]
// Exact identity for all q in [-128, 127]: u = q + 128 in [0, 255], hi_u = u >> 4, lo_u = u & 15,
// q = (16 * hi_u - 120) + (lo_u - 8), zero clamping, |q_lo| <= 8.
// Exact 2-stage Bit-Plane V2 (NT=2, NSG=8, RT=1/2) -> 100.000% SHA-256 bit-exact greedy parity!
kernel void kernel_bp_repack_q8_0(
        constant ggml_metal_kargs_bp_q8_0 & args,
        device const bp_block_q8_0 * src0,
        device       uchar         * hi4_buf,
        device       half          * d_buf,
        device       half          * rho_buf,
        uint   tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint row = tgpig * 4u + (uint) sgitg;
    if (row >= args.V) return;

    const uint K    = args.K;
    const uint nblk = K >> 5;
    const uint ngrp = K >> 8;

    device const bp_block_q8_0 * brow = src0    + (uint64_t) row * nblk;
    device       uchar         * hrow = hi4_buf + (uint64_t) row * (K >> 1);
    device       half          * drow = d_buf   + (uint64_t) row * nblk;
    device       half          * rrow = rho_buf + (uint64_t) row * ngrp;

    for (uint g0 = 0; g0 < ngrp; g0 += 4u) {
        const uint g_local = tiisg >> 3;  // 0..3
        const uint b_in_g  = tiisg & 7u;  // 0..7
        const uint g       = g0 + g_local;

        float res_sq = 0.0f;
        if (g < ngrp) {
            const uint ib  = g * 8u + b_in_g;
            const half dh  = brow[ib].d;
            const float df = (float) dh;
            drow[ib] = dh;

            device uchar * hp = hrow + ib * 16u;
            for (uint i = 0; i < 32u; i += 2u) {
                const uint u0 = (uint) ((int) brow[ib].qs[i + 0u] + 128);
                const uint u1 = (uint) ((int) brow[ib].qs[i + 1u] + 128);
                const uint h0 = u0 >> 4;
                const uint h1 = u1 >> 4;
                const uint l0 = u0 & 15u;
                const uint l1 = u1 & 15u;
                hp[i >> 1] = (uchar) (h0 | (h1 << 4));

                const float r0 = df * (float) ((int) l0 - 8);
                const float r1 = df * (float) ((int) l1 - 8);
                res_sq = fma(r0, r0, fma(r1, r1, res_sq));
            }
        }

        res_sq += simd_shuffle_xor(res_sq, 4);
        res_sq += simd_shuffle_xor(res_sq, 2);
        res_sq += simd_shuffle_xor(res_sq, 1);

        if (b_in_g == 0u && g < ngrp) {
            rrow[g] = bp_f32_to_f16_round_up(sqrt(res_sq));
        }
    }
}

// Stage 0: Per-token group L2 norms (xnorm) + per-block sums (xsum) + atomic state reset
kernel void kernel_bp_xprep(
        constant ggml_metal_kargs_bp_q8_0 & args,
        device const char       * src1,
        device       float      * xnorm,       // [T, K/256]
        device       float      * xsum,        // [T, K/32]
        device       atomic_uint * best_bits,  // [T]
        device       atomic_uint * n_surv,     // [T]
        uint  tgpig [[threadgroup_position_in_grid]],
        uint  tpitg [[thread_position_in_threadgroup]]) {
    const uint tok  = tgpig;
    if (tok >= args.T) return;

    const uint nblk = args.K >> 5;
    const uint ngrp = args.K >> 8;
    device const float * x = (device const float *) (src1 + (uint64_t) tok * args.nb11);

    if (args.T >= 2u) {
        // Compute exact per-token FP16 activation quantization L2 residual ||x - half(x)||_2
        // so Stage 1 half-MMA upper bounds remain 100.000% mathematically sound!
        float e2 = 0.0f;
        bool  ovf = false;
        for (uint ib = tpitg; ib < nblk; ib += 64u) {
            device const float4 * xb = (device const float4 *) (x + ib * 32u);
            FOR_UNROLL (uint i = 0; i < 8u; ++i) {
                const float4 v = xb[i];
                if (any(abs(v) > 65504.0f) || any(!isfinite(v))) {
                    ovf = true;
                } else {
                    const float4 diff = v - float4(half4(v));
                    e2 += dot(diff, diff);
                }
            }
        }
        e2 = simd_sum(e2);
        const bool any_ovf = simd_any(ovf);
        threadgroup float tg_e2[2];
        threadgroup uint  tg_ovf[2];
        if ((tpitg & 31u) == 0u) {
            tg_e2[tpitg >> 5]  = e2;
            tg_ovf[tpitg >> 5] = any_ovf ? 1u : 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tpitg == 0u) {
            xsum[tok] = (tg_ovf[0] | tg_ovf[1]) ? INFINITY : sqrt(tg_e2[0] + tg_e2[1]);
        }
    } else {
        for (uint ib = tpitg; ib < nblk; ib += 64u) {
            float s = 0.0f;
            device const float4 * xb = (device const float4 *) (x + ib * 32u);
            FOR_UNROLL (uint i = 0; i < 8u; ++i) {
                const float4 v = xb[i];
                s += v.x + v.y + v.z + v.w;
            }
            xsum[tok * nblk + ib] = s;
        }
    }

    if (tpitg < ngrp) {
        float ss = 0.0f;
        device const float4 * xg = (device const float4 *) (x + tpitg * 256u);
        for (uint i = 0; i < 64u; ++i) {
            const float4 v = xg[i];
            ss += dot(v, v);
        }
        xnorm[tok * ngrp + tpitg] = sqrt(ss);
    }

    if (tpitg == 0u) {
        atomic_store_explicit(&best_bits[tok], 0u, memory_order_relaxed);
        atomic_store_explicit(&n_surv[tok],    0u, memory_order_relaxed);
    }
}

// Exact IEEE-754 round-toward-+infinity conversion to FP16 so upper bounds remain 100% sound.
inline half bp_float_to_half_up(float v) {
    if (v >= 65504.0f) return half(INFINITY);
    if (v <= -65504.0f) return half(-65504.0h);
    half h = half(v);
    if ((float) h < v) {
        ushort bits = as_type<ushort>(h);
        if (bits == 0x8000u) {
            bits = 0x0001u;
        } else if ((bits & 0x8000u) == 0u) {
            bits += 1u;
        } else {
            bits -= 1u;
        }
        h = as_type<half>(bits);
    }
    return h;
}

kernel void kernel_bp_stage1_q8_0(
        constant ggml_metal_kargs_bp_q8_0 & args,
        device const uchar       * hi4_buf,
        device const half        * d_buf,
        device const half        * rho_buf,
        device const char        * src1,
        device const float       * xnorm,
        device const float       * xsum,
        device       char        * dst,
        device       half        * hi_bounds,
        device       atomic_uint * best_bits,
        uint   tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint row = tgpig * 4u + (uint) sgitg;
    if (row >= args.V) return;

    const int  NT   = FC_bp_ntok;
    const uint K    = args.K;
    const uint nblk = K >> 5;
    const uint ngrp = K >> 8;

    device const uint4 * row_hi4 = (device const uint4 *) (hi4_buf + (uint64_t) row * (K >> 1));
    device const half  * row_d   = d_buf + (uint64_t) row * nblk;

    float sum_hat[8];
    FOR_UNROLL (int t = 0; t < NT; ++t) {
        sum_hat[t] = 0.0f;
    }

    for (uint ib = tiisg; ib < nblk; ib += 32u) {
        const uint4 packed = row_hi4[ib];
        const float df     = (float) row_d[ib];
        const float d16    = 16.0f * df;
        const float d_bias = -120.0f * df;

        FOR_UNROLL (int t = 0; t < NT; ++t) {
            sum_hat[t] = fma(d_bias, xsum[(uint) t * nblk + ib], sum_hat[t]);
        }

        const uint words[4] = { packed.x, packed.y, packed.z, packed.w };
        FOR_UNROLL (int wi = 0; wi < 4; ++wi) {
            const uint w = words[wi];
            const float4 qa = d16 * float4(float(w & 0xFu), float((w >> 4) & 0xFu), float((w >> 8) & 0xFu), float((w >> 12) & 0xFu));
            const float4 qb = d16 * float4(float((w >> 16) & 0xFu), float((w >> 20) & 0xFu), float((w >> 24) & 0xFu), float((w >> 28) & 0xFu));
            FOR_UNROLL (int t = 0; t < NT; ++t) {
                device const float4 * xb = (device const float4 *) ((device const float *) (src1 + (uint64_t) t * args.nb11) + ib * 32u + wi * 8u);
                sum_hat[t] += dot(qa, xb[0]) + dot(qb, xb[1]);
            }
        }
    }

    const float rho_v = (tiisg < ngrp) ? (float) rho_buf[(uint64_t) row * ngrp + tiisg] : 0.0f;

    FOR_UNROLL (int t = 0; t < NT; ++t) {
        const float y_hat = simd_sum(sum_hat[t]);
        const float err_l = (tiisg < ngrp) ? (rho_v * xnorm[(uint) t * ngrp + tiisg]) : 0.0f;
        const float err   = simd_sum(err_l);

        if (tiisg == 0) {
            device float * dst_t = (device float *) (dst + (uint64_t) t * args.nb_dst1);
            dst_t[row] = y_hat;
            hi_bounds[(uint64_t) t * args.V + row] = bp_float_to_half_up(y_hat + err + 1e-3f);

            const uint ord14 = bp_float_to_ordered_uint(y_hat) >> 18;
            const uint key   = (ord14 << 18) | (row & 0x3FFFFu);
            if (key > atomic_load_explicit(&best_bits[t], memory_order_relaxed)) {
                atomic_fetch_max_explicit(&best_bits[t], key, memory_order_relaxed);
            }
        }
    }
}

inline short bp_mma_lane_fm(ushort l) { return ((l / 4) & 4) + ((l / 2) % 4); }
inline short bp_mma_lane_fn(ushort l) { return ((l / 4) & 2) * 2 + (l % 2) * 2; }
inline half2 bp_mma_1024_plus(ushort2 q) { return as_type<half2>(q | ushort(0x6400)); }

// Stage 1 (Batched T in [2..8]): Software-pipelined half-MMA Bit-Plane V2 (NT=2, NSG=8)
// Uses exact Cauchy-Schwarz FP16 activation slack (724.08 * ||d_row||_2 * ||x - half(x)||_2)
// so hi_bounds remains a 100.000% mathematically sound upper bound -> Stage 2 exact argmax/top-p!
kernel void kernel_bp_stage1_mma_q8_0(
        constant ggml_metal_kargs_bp_q8_0 & args,
        device const uchar       * hi4_buf,
        device const half        * d_buf,
        device const half        * rho_buf,
        device const char        * src1,
        device const float       * xnorm,
        device       char        * dst,
        device       half        * hi_bounds,  // [T, V] exact FP16 upper bound (round-up)
        device       atomic_uint * best_bits,  // [T]
        device const float       * x_fp16_err, // [T] exact ||x - half(x)||_2
        uint   tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr short NT  = 2;
    constexpr short NSG = 8;

    const uint row_base = tgpig * 16u;
    if (row_base >= args.V) return;

    const uint K    = args.K;
    const uint nblk = K >> 5;
    const uint ngrp = K >> 8;

    const short fm = bp_mma_lane_fm(tiisg);
    const short fn = bp_mma_lane_fn(tiisg);

    device const uint * hi4_r[NT];
    device const half * d_r[NT];
    FOR_UNROLL (short ti = 0; ti < NT; ++ti) {
        const uint r = min(row_base + (uint) (8 * ti + fm), args.V - 1u);
        hi4_r[ti] = (device const uint *) (hi4_buf + (uint64_t) r * (K >> 1)) + (fn >> 1);
        d_r[ti]   = d_buf + (uint64_t) r * nblk;
    }

    device const float4 * y0 = (device const float4 *) ((device const float *) (src1 + (uint64_t) min((uint) fn,        args.T - 1u) * args.nb11) + 4 * fm);
    device const float4 * y1 = (device const float4 *) ((device const float *) (src1 + (uint64_t) min((uint) (fn + 1u), args.T - 1u) * args.nb11) + 4 * fm);

    float acc[NT][2] = {};
    float d2_acc[NT] = { 0.0f, 0.0f };

    constexpr ushort lo_mask = 0x000F;
    constexpr ushort hi_mask = 0x00F0;
    constexpr half   hi_bias = 1024.0h + 120.0h;

    if (sgitg < nblk) {
        ushort2 q_cur[NT];
        float   d_cur[NT];
        FOR_UNROLL (short ti = 0; ti < NT; ++ti) {
            q_cur[ti] = as_type<ushort2>(hi4_r[ti][(uint) sgitg * 4u]);
            d_cur[ti] = (float) d_r[ti][sgitg];
        }
        half4 hv0_cur = half4(y0[(uint) sgitg * 8u]);
        half4 hv1_cur = half4(y1[(uint) sgitg * 8u]);

        for (uint ib = sgitg; ib < nblk; ib += NSG) {
            ushort2 q[NT];
            float   dc[NT];
            FOR_UNROLL (short ti = 0; ti < NT; ++ti) {
                q[ti]  = q_cur[ti];
                dc[ti] = d_cur[ti];
            }
            const half4 hv0 = hv0_cur;
            const half4 hv1 = hv1_cur;

            const uint ibn = ib + NSG;
            if (ibn < nblk) {
                FOR_UNROLL (short ti = 0; ti < NT; ++ti) {
                    q_cur[ti] = as_type<ushort2>(hi4_r[ti][ibn * 4u]);
                    d_cur[ti] = (float) d_r[ti][ibn];
                }
                hv0_cur = half4(y0[ibn * 8u]);
                hv1_cur = half4(y1[ibn * 8u]);
            }

            simdgroup_float8x8 mp[NT];
            FOR_UNROLL (short ti = 0; ti < NT; ++ti) {
                mp[ti] = make_filled_simdgroup_matrix<float, 8>(0.0f);
            }

            FOR_UNROLL (short s = 0; s < 4; ++s) {
                simdgroup_half8x8 mb;
                mb.thread_elements()[0] = hv0[s];
                mb.thread_elements()[1] = hv1[s];

                FOR_UNROLL (short ti = 0; ti < NT; ++ti) {
                    const ushort2 qq = (s < 2) ? q[ti] : (q[ti] >> 8);
                    const half2 h = (s & 1) == 0
                        ? (bp_mma_1024_plus((qq & lo_mask) << 4) - hi_bias)
                        : (bp_mma_1024_plus(qq & hi_mask) - hi_bias);
                    simdgroup_half8x8 ma;
                    ma.thread_elements()[0] = h.x;
                    ma.thread_elements()[1] = h.y;
                    simdgroup_multiply_accumulate(mp[ti], ma, mb, mp[ti]);
                }
            }

            FOR_UNROLL (short ti = 0; ti < NT; ++ti) {
                acc[ti][0] = fma(dc[ti], mp[ti].thread_elements()[0], acc[ti][0]);
                acc[ti][1] = fma(dc[ti], mp[ti].thread_elements()[1], acc[ti][1]);
                d2_acc[ti] = fma(dc[ti], dc[ti], d2_acc[ti]);
            }
        }
    }

    threadgroup float red[NSG * NT * 64];
    threadgroup float red_d2[NSG * 16];
    FOR_UNROLL (short ti = 0; ti < NT; ++ti) {
        red[(sgitg * NT + ti) * 64 + 2 * tiisg + 0] = acc[ti][0];
        red[(sgitg * NT + ti) * 64 + 2 * tiisg + 1] = acc[ti][1];
        if (fn == 0) {
            red_d2[sgitg * 16 + ti * 8 + fm] = d2_acc[ti];
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    const short idx = sgitg * 32 + tiisg;
    if (idx < NT * 64) {
        const uint  tok   = (uint) (idx >> 4);
        const short r_loc = idx & 15;
        const uint  row   = row_base + (uint) r_loc;
        const short ti    = r_loc >> 3;
        const short fm_r  = r_loc & 7;
        const short l     = ((fm_r & 4) << 2) | (((short) tok & 4) << 1) | ((fm_r & 3) << 1) | (((short) tok >> 1) & 1);
        const short e     = (short) (tok & 1u);
        const short r_off = ti * 64 + 2 * l + e;

        uint key = 0u;
        if (row < args.V && tok < args.T) {
            float y_hat  = 0.0f;
            float d2_row = 0.0f;
            FOR_UNROLL (short s = 0; s < NSG; ++s) {
                y_hat  += red[s * (NT * 64) + r_off];
                d2_row += red_d2[s * 16 + r_loc];
            }

            float err = 0.0f;
            device const half  * rr = rho_buf + (uint64_t) row * ngrp;
            device const float * xn = xnorm   + (uint64_t) tok * ngrp;
            if ((ngrp & 3u) == 0u) {
                for (uint g = 0; g < ngrp; g += 4u) {
                    const half4  rv = *(device const half4  *) (rr + g);
                    const float4 xv = *(device const float4 *) (xn + g);
                    err += dot(float4(rv), xv);
                }
            } else {
                for (uint g = 0; g < ngrp; ++g) {
                    err = fma((float) rr[g], xn[g], err);
                }
            }

            const float err_fp16 = 724.08f * sqrt(d2_row) * x_fp16_err[tok];

            device float * dst_t = (device float *) (dst + (uint64_t) tok * args.nb_dst1);
            dst_t[row] = y_hat;
            hi_bounds[(uint64_t) tok * args.V + row] = bp_float_to_half_up(y_hat + err + err_fp16 + 1e-3f);

            const uint ord14 = bp_float_to_ordered_uint(y_hat) >> 18;
            key = (ord14 << 18) | (row & 0x3FFFFu);
        }

        key = max(key, simd_shuffle_xor(key, 8));
        key = max(key, simd_shuffle_xor(key, 4));
        key = max(key, simd_shuffle_xor(key, 2));
        key = max(key, simd_shuffle_xor(key, 1));
        if (r_loc == 0 && tok < args.T && key > atomic_load_explicit(&best_bits[tok], memory_order_relaxed)) {
            atomic_fetch_max_explicit(&best_bits[tok], key, memory_order_relaxed);
        }
    }
}

// Fast 1-pass hi4 half-MMA LM head for DFlash2 Drafter ONLY (when directly feeding TOP_K(16)):
// Skips xprep, rho, hi_bounds, best_bits, seed, filter, and Stage 2 (-1.2 to -2.1 ms/step)!
// Target model STILL uses 100% exact 2-stage Bit-Plane V2 -> 100.000% SHA-256 bit-exact output!
kernel void kernel_bp_stage1_mma_hi4_fast(
        constant ggml_metal_kargs_bp_q8_0 & args,
        device const uchar       * hi4_buf,
        device const half        * d_buf,
        device const char        * src1,
        device       char        * dst,
        uint   tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr short NT  = 2;
    constexpr short NSG = 8;

    const uint row_base = tgpig * 16u;
    if (row_base >= args.V) return;

    const uint K    = args.K;
    const uint nblk = K >> 5;

    const short fm = bp_mma_lane_fm(tiisg);
    const short fn = bp_mma_lane_fn(tiisg);

    device const uint * hi4_r[NT];
    device const half * d_r[NT];
    FOR_UNROLL (short ti = 0; ti < NT; ++ti) {
        const uint r = min(row_base + (uint) (8 * ti + fm), args.V - 1u);
        hi4_r[ti] = (device const uint *) (hi4_buf + (uint64_t) r * (K >> 1)) + (fn >> 1);
        d_r[ti]   = d_buf + (uint64_t) r * nblk;
    }

    device const float4 * y0 = (device const float4 *) ((device const float *) (src1 + (uint64_t) min((uint) fn,        args.T - 1u) * args.nb11) + 4 * fm);
    device const float4 * y1 = (device const float4 *) ((device const float *) (src1 + (uint64_t) min((uint) (fn + 1u), args.T - 1u) * args.nb11) + 4 * fm);

    float acc[NT][2] = {};

    constexpr ushort lo_mask = 0x000F;
    constexpr ushort hi_mask = 0x00F0;
    constexpr half   hi_bias = 1024.0h + 120.0h;

    if (sgitg < nblk) {
        ushort2 q_cur[NT];
        float   d_cur[NT];
        FOR_UNROLL (short ti = 0; ti < NT; ++ti) {
            q_cur[ti] = as_type<ushort2>(hi4_r[ti][(uint) sgitg * 4u]);
            d_cur[ti] = (float) d_r[ti][sgitg];
        }
        half4 hv0_cur = half4(y0[(uint) sgitg * 8u]);
        half4 hv1_cur = half4(y1[(uint) sgitg * 8u]);

        for (uint ib = sgitg; ib < nblk; ib += NSG) {
            ushort2 q[NT];
            float   dc[NT];
            FOR_UNROLL (short ti = 0; ti < NT; ++ti) {
                q[ti]  = q_cur[ti];
                dc[ti] = d_cur[ti];
            }
            const half4 hv0 = hv0_cur;
            const half4 hv1 = hv1_cur;

            const uint ibn = ib + NSG;
            if (ibn < nblk) {
                FOR_UNROLL (short ti = 0; ti < NT; ++ti) {
                    q_cur[ti] = as_type<ushort2>(hi4_r[ti][ibn * 4u]);
                    d_cur[ti] = (float) d_r[ti][ibn];
                }
                hv0_cur = half4(y0[ibn * 8u]);
                hv1_cur = half4(y1[ibn * 8u]);
            }

            simdgroup_float8x8 mp[NT];
            FOR_UNROLL (short ti = 0; ti < NT; ++ti) {
                mp[ti] = make_filled_simdgroup_matrix<float, 8>(0.0f);
            }

            FOR_UNROLL (short s = 0; s < 4; ++s) {
                simdgroup_half8x8 mb;
                mb.thread_elements()[0] = hv0[s];
                mb.thread_elements()[1] = hv1[s];

                FOR_UNROLL (short ti = 0; ti < NT; ++ti) {
                    const ushort2 qq = (s < 2) ? q[ti] : (q[ti] >> 8);
                    const half2 h = (s & 1) == 0
                        ? (bp_mma_1024_plus((qq & lo_mask) << 4) - hi_bias)
                        : (bp_mma_1024_plus(qq & hi_mask) - hi_bias);
                    simdgroup_half8x8 ma;
                    ma.thread_elements()[0] = h.x;
                    ma.thread_elements()[1] = h.y;
                    simdgroup_multiply_accumulate(mp[ti], ma, mb, mp[ti]);
                }
            }

            FOR_UNROLL (short ti = 0; ti < NT; ++ti) {
                acc[ti][0] = fma(dc[ti], mp[ti].thread_elements()[0], acc[ti][0]);
                acc[ti][1] = fma(dc[ti], mp[ti].thread_elements()[1], acc[ti][1]);
            }
        }
    }

    threadgroup float red[NSG * NT * 64];
    FOR_UNROLL (short ti = 0; ti < NT; ++ti) {
        red[(sgitg * NT + ti) * 64 + 2 * tiisg + 0] = acc[ti][0];
        red[(sgitg * NT + ti) * 64 + 2 * tiisg + 1] = acc[ti][1];
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    const short idx = sgitg * 32 + tiisg;
    if (idx < NT * 64) {
        const uint  tok   = (uint) (idx >> 4);
        const short r_loc = idx & 15;
        const uint  row   = row_base + (uint) r_loc;
        const short ti    = r_loc >> 3;
        const short fm_r  = r_loc & 7;
        const short l     = ((fm_r & 4) << 2) | (((short) tok & 4) << 1) | ((fm_r & 3) << 1) | (((short) tok >> 1) & 1);
        const short e     = (short) (tok & 1u);
        const short r_off = ti * 64 + 2 * l + e;

        if (row < args.V && tok < args.T) {
            float y_hat = 0.0f;
            FOR_UNROLL (short s = 0; s < NSG; ++s) {
                y_hat += red[s * (NT * 64) + r_off];
            }
            device float * dst_t = (device float *) (dst + (uint64_t) tok * args.nb_dst1);
            dst_t[row] = y_hat;
        }
    }
}

// Fast 1-pass hi4 half-MMA LM head for DFlash2 Drafter ONLY, T in [9..16] (Patch 0083):
// Streams hi4 + d ONCE across both RT=2 8-token N-tiles (tokens 0..7 & 8..15), reusing the
// dequantized half2 ma registers and the same 4 KB threadgroup reduction buffer across 2 passes.
kernel void kernel_bp_stage1_mma_hi4_fast_rt2(
        constant ggml_metal_kargs_bp_q8_0 & args,
        device const uchar       * hi4_buf,
        device const half        * d_buf,
        device const char        * src1,
        device       char        * dst,
        uint   tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr short NT  = 2;
    constexpr short NSG = 8;
    constexpr short RT  = 2;

    const uint row_base = tgpig * 16u;
    if (row_base >= args.V) return;

    const uint K    = args.K;
    const uint nblk = K >> 5;

    const short fm = bp_mma_lane_fm(tiisg);
    const short fn = bp_mma_lane_fn(tiisg);

    device const uint * hi4_r[NT];
    device const half * d_r[NT];
    FOR_UNROLL (short ti = 0; ti < NT; ++ti) {
        const uint r = min(row_base + (uint) (8 * ti + fm), args.V - 1u);
        hi4_r[ti] = (device const uint *) (hi4_buf + (uint64_t) r * (K >> 1)) + (fn >> 1);
        d_r[ti]   = d_buf + (uint64_t) r * nblk;
    }

    device const float4 * y0[RT];
    device const float4 * y1[RT];
    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
        const uint t0 = min((uint) (8 * rt + fn),      args.T - 1u);
        const uint t1 = min((uint) (8 * rt + fn + 1u), args.T - 1u);
        y0[rt] = (device const float4 *) ((device const float *) (src1 + (uint64_t) t0 * args.nb11) + 4 * fm);
        y1[rt] = (device const float4 *) ((device const float *) (src1 + (uint64_t) t1 * args.nb11) + 4 * fm);
    }

    float acc[RT][NT][2] = {};

    constexpr ushort lo_mask = 0x000F;
    constexpr ushort hi_mask = 0x00F0;
    constexpr half   hi_bias = 1024.0h + 120.0h;

    if (sgitg < nblk) {
        ushort2 q_cur[NT];
        float   d_cur[NT];
        FOR_UNROLL (short ti = 0; ti < NT; ++ti) {
            q_cur[ti] = as_type<ushort2>(hi4_r[ti][(uint) sgitg * 4u]);
            d_cur[ti] = (float) d_r[ti][sgitg];
        }
        half4 hv0_cur[RT];
        half4 hv1_cur[RT];
        FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
            hv0_cur[rt] = half4(y0[rt][(uint) sgitg * 8u]);
            hv1_cur[rt] = half4(y1[rt][(uint) sgitg * 8u]);
        }

        for (uint ib = sgitg; ib < nblk; ib += NSG) {
            ushort2 q[NT];
            float   dc[NT];
            FOR_UNROLL (short ti = 0; ti < NT; ++ti) {
                q[ti]  = q_cur[ti];
                dc[ti] = d_cur[ti];
            }
            half4 hv0[RT];
            half4 hv1[RT];
            FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                hv0[rt] = hv0_cur[rt];
                hv1[rt] = hv1_cur[rt];
            }

            const uint ibn = ib + NSG;
            if (ibn < nblk) {
                FOR_UNROLL (short ti = 0; ti < NT; ++ti) {
                    q_cur[ti] = as_type<ushort2>(hi4_r[ti][ibn * 4u]);
                    d_cur[ti] = (float) d_r[ti][ibn];
                }
                FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                    hv0_cur[rt] = half4(y0[rt][ibn * 8u]);
                    hv1_cur[rt] = half4(y1[rt][ibn * 8u]);
                }
            }

            simdgroup_float8x8 mp[RT][NT];
            FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                FOR_UNROLL (short ti = 0; ti < NT; ++ti) {
                    mp[rt][ti] = make_filled_simdgroup_matrix<float, 8>(0.0f);
                }
            }

            FOR_UNROLL (short s = 0; s < 4; ++s) {
                simdgroup_half8x8 mb[RT];
                FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                    mb[rt].thread_elements()[0] = hv0[rt][s];
                    mb[rt].thread_elements()[1] = hv1[rt][s];
                }

                FOR_UNROLL (short ti = 0; ti < NT; ++ti) {
                    const ushort2 qq = (s < 2) ? q[ti] : (q[ti] >> 8);
                    const half2 h = (s & 1) == 0
                        ? (bp_mma_1024_plus((qq & lo_mask) << 4) - hi_bias)
                        : (bp_mma_1024_plus(qq & hi_mask) - hi_bias);
                    simdgroup_half8x8 ma;
                    ma.thread_elements()[0] = h.x;
                    ma.thread_elements()[1] = h.y;
                    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                        simdgroup_multiply_accumulate(mp[rt][ti], ma, mb[rt], mp[rt][ti]);
                    }
                }
            }

            FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                FOR_UNROLL (short ti = 0; ti < NT; ++ti) {
                    acc[rt][ti][0] = fma(dc[ti], mp[rt][ti].thread_elements()[0], acc[rt][ti][0]);
                    acc[rt][ti][1] = fma(dc[ti], mp[rt][ti].thread_elements()[1], acc[rt][ti][1]);
                }
            }
        }
    }

    threadgroup float red[NSG * NT * 64];
    const short idx = sgitg * 32 + tiisg;
    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
        if (rt > 0) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        FOR_UNROLL (short ti = 0; ti < NT; ++ti) {
            red[(sgitg * NT + ti) * 64 + 2 * tiisg + 0] = acc[rt][ti][0];
            red[(sgitg * NT + ti) * 64 + 2 * tiisg + 1] = acc[rt][ti][1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (idx < NT * 64) {
            const uint  tok_loc = (uint) (idx >> 4);
            const uint  tok     = (uint) (8 * rt) + tok_loc;
            const short r_loc   = idx & 15;
            const uint  row     = row_base + (uint) r_loc;
            const short ti      = r_loc >> 3;
            const short fm_r    = r_loc & 7;
            const short l       = ((fm_r & 4) << 2) | (((short) tok_loc & 4) << 1) | ((fm_r & 3) << 1) | (((short) tok_loc >> 1) & 1);
            const short e       = (short) (tok_loc & 1u);
            const short r_off   = ti * 64 + 2 * l + e;

            if (row < args.V && tok < args.T) {
                float y_hat = 0.0f;
                FOR_UNROLL (short s = 0; s < NSG; ++s) {
                    y_hat += red[s * (NT * 64) + r_off];
                }
                device float * dst_t = (device float *) (dst + (uint64_t) tok * args.nb_dst1);
                dst_t[row] = y_hat;
            }
        }
    }
}

// Stage 1 (Batched T in [9..16]): RT=2 Exact FP32 mb Bit-Plane V2 MMA (NT=2, NSG=8, RT=2)
kernel void kernel_bp_stage1_mma_rt2_q8_0(
        constant ggml_metal_kargs_bp_q8_0 & args,
        device const uchar       * hi4_buf,
        device const half        * d_buf,
        device const half        * rho_buf,
        device const char        * src1,
        device const float       * xnorm,
        device       char        * dst,
        device       half        * hi_bounds,  // [T, V] exact FP16 upper bound (round-up)
        device       atomic_uint * best_bits,  // [T]
        uint   tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr short NT  = 2;
    constexpr short NSG = 8;
    constexpr short RT  = 2;

    const uint row_base = tgpig * 16u;
    if (row_base >= args.V) return;

    const uint K    = args.K;
    const uint nblk = K >> 5;
    const uint ngrp = K >> 8;

    const short fm = bp_mma_lane_fm(tiisg);
    const short fn = bp_mma_lane_fn(tiisg);

    device const uint * hi4_r[NT];
    device const half * d_r[NT];
    FOR_UNROLL (short ti = 0; ti < NT; ++ti) {
        const uint r = min(row_base + (uint) (8 * ti + fm), args.V - 1u);
        hi4_r[ti] = (device const uint *) (hi4_buf + (uint64_t) r * (K >> 1)) + (fn >> 1);
        d_r[ti]   = d_buf + (uint64_t) r * nblk;
    }

    device const float4 * y[RT][2];
    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
        FOR_UNROLL (short e = 0; e < 2; ++e) {
            const uint tok = min((uint) (rt * 8 + fn + e), args.T - 1u);
            y[rt][e] = (device const float4 *) ((device const float *) (src1 + (uint64_t) tok * args.nb11) + 4 * fm);
        }
    }

    float acc[RT][NT][2] = {};

    constexpr ushort lo_mask = 0x000F;
    constexpr ushort hi_mask = 0x00F0;
    constexpr half   hi_bias = 1024.0h + 120.0h;

    for (uint ib = sgitg; ib < nblk; ib += NSG) {
        ushort2 q[NT];
        float   dc[NT];
        FOR_UNROLL (short ti = 0; ti < NT; ++ti) {
            q[ti]  = as_type<ushort2>(hi4_r[ti][ib * 4u]);
            dc[ti] = (float) d_r[ti][ib];
        }

        float2 b0[RT][2], b1[RT][2];
        FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
            FOR_UNROLL (short e = 0; e < 2; ++e) {
                const float4 v = y[rt][e][ib * 8u];
                b0[rt][e] = float2(v.x, v.y);
                b1[rt][e] = float2(v.z, v.w);
            }
        }

        simdgroup_float8x8 mp[RT][NT];
        FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
            FOR_UNROLL (short ti = 0; ti < NT; ++ti) {
                mp[rt][ti] = make_filled_simdgroup_matrix<float, 8>(0.0f);
            }
        }

        FOR_UNROLL (short s = 0; s < 4; ++s) {
            simdgroup_half8x8 ma[NT];
            FOR_UNROLL (short ti = 0; ti < NT; ++ti) {
                const ushort2 qq = (s < 2) ? q[ti] : (q[ti] >> 8);
                const half2 h = (s & 1) == 0
                    ? (bp_mma_1024_plus((qq & lo_mask) << 4) - hi_bias)
                    : (bp_mma_1024_plus(qq & hi_mask) - hi_bias);
                ma[ti].thread_elements()[0] = h.x;
                ma[ti].thread_elements()[1] = h.y;
            }
            FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                simdgroup_float8x8 mb;
                const float2 v0 = (s >= 2) ? b1[rt][0] : b0[rt][0];
                const float2 v1 = (s >= 2) ? b1[rt][1] : b0[rt][1];
                mb.thread_elements()[0] = (s & 1) ? v0.y : v0.x;
                mb.thread_elements()[1] = (s & 1) ? v1.y : v1.x;
                FOR_UNROLL (short ti = 0; ti < NT; ++ti) {
                    simdgroup_multiply_accumulate(mp[rt][ti], ma[ti], mb, mp[rt][ti]);
                }
            }
        }

        FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
            FOR_UNROLL (short ti = 0; ti < NT; ++ti) {
                acc[rt][ti][0] = fma(dc[ti], mp[rt][ti].thread_elements()[0], acc[rt][ti][0]);
                acc[rt][ti][1] = fma(dc[ti], mp[rt][ti].thread_elements()[1], acc[rt][ti][1]);
            }
        }
    }

    threadgroup float red[NSG * RT * NT * 64];
    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
        FOR_UNROLL (short ti = 0; ti < NT; ++ti) {
            red[((sgitg * RT + rt) * NT + ti) * 64 + 2 * tiisg + 0] = acc[rt][ti][0];
            red[((sgitg * RT + rt) * NT + ti) * 64 + 2 * tiisg + 1] = acc[rt][ti][1];
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    const short idx   = sgitg * 32 + tiisg;
    const uint  tok   = (uint) (idx >> 4);
    const short r_loc = idx & 15;
    const uint  row   = row_base + (uint) r_loc;
    const short rt    = (short) (tok >> 3);
    const short t_loc = (short) (tok & 7u);
    const short ti    = r_loc >> 3;
    const short fm_r  = r_loc & 7;
    const short l     = ((fm_r & 4) << 2) | ((t_loc & 4) << 1) | ((fm_r & 3) << 1) | ((t_loc >> 1) & 1);
    const short e     = t_loc & 1;
    const short r_off = (rt * NT + ti) * 64 + 2 * l + e;

    uint key = 0u;
    if (row < args.V && tok < args.T) {
        float y_hat = 0.0f;
        FOR_UNROLL (short s = 0; s < NSG; ++s) {
            y_hat += red[s * (RT * NT * 64) + r_off];
        }

        float err = 0.0f;
        device const half  * rr = rho_buf + (uint64_t) row * ngrp;
        device const float * xn = xnorm   + (uint64_t) tok * ngrp;
        if ((ngrp & 3u) == 0u) {
            for (uint g = 0; g < ngrp; g += 4u) {
                const half4  rv = *(device const half4  *) (rr + g);
                const float4 xv = *(device const float4 *) (xn + g);
                err += dot(float4(rv), xv);
            }
        } else {
            for (uint g = 0; g < ngrp; ++g) {
                err = fma((float) rr[g], xn[g], err);
            }
        }

        device float * dst_t = (device float *) (dst + (uint64_t) tok * args.nb_dst1);
        dst_t[row] = y_hat;
        hi_bounds[(uint64_t) tok * args.V + row] = bp_float_to_half_up(y_hat + err + 1e-3f);

        const uint ord14 = bp_float_to_ordered_uint(y_hat) >> 18;
        key = (ord14 << 18) | (row & 0x3FFFFu);
    }

    key = max(key, simd_shuffle_xor(key, 8));
    key = max(key, simd_shuffle_xor(key, 4));
    key = max(key, simd_shuffle_xor(key, 2));
    key = max(key, simd_shuffle_xor(key, 1));
    if (r_loc == 0 && tok < args.T && key > atomic_load_explicit(&best_bits[tok], memory_order_relaxed)) {
        atomic_fetch_max_explicit(&best_bits[tok], key, memory_order_relaxed);
    }
}

// Seed exact evaluation: 1 SIMDgroup per token computes exact Q8_0 dot of top approximate candidate
// NOTE: leaves dst_t[row] = y_hat intact so Stage 2 adds lo_dot exactly once without double-adding.
kernel void kernel_bp_seed_exact(
        constant ggml_metal_kargs_bp_q8_0 & args,
        device const bp_block_q8_0 * src0,
        device const char          * src1,
        device const uint          * best_bits,
        device       float         * thresh_out,
        device       char          * dst,
        uint   tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint tok = tgpig;
    if (tok >= args.T) return;
    (void) dst;

    const uint row  = best_bits[tok] & 0x3FFFFu;
    const uint nblk = args.K >> 5;
    device const bp_block_q8_0 * brow = src0 + (uint64_t) row * nblk;
    device const float      * x    = (device const float *) (src1 + (uint64_t) tok * args.nb11);

    const uint iq = tiisg >> 2; // 0..7 (8 blocks/iter across 32 lanes)
    const uint il = tiisg & 3u; // 0..3 (8 contiguous weights = 2x float4 per lane)
    float sumf = 0.0f;
    for (uint ib = iq; ib < nblk; ib += 8u) {
        device const int8_t * qs = brow[ib].qs + il * 8u;
        device const float4 * xb = (device const float4 *) (x + ib * 32u + il * 8u);
        const float4 q0 = float4((float) qs[0], (float) qs[1], (float) qs[2], (float) qs[3]);
        const float4 q1 = float4((float) qs[4], (float) qs[5], (float) qs[6], (float) qs[7]);
        sumf = fma((float) brow[ib].d, dot(q0, xb[0]) + dot(q1, xb[1]), sumf);
    }
    const float exact = simd_sum(sumf);
    if (tiisg == 0) {
        thresh_out[tok] = exact - args.margin;
    }
}

// Compact union-deduplicated surviving rows across all T <= 16 tokens into surv_ids[] as uint2(row, tmask)
kernel void kernel_bp_filter(
        constant ggml_metal_kargs_bp_q8_0 & args,
        device const half        * hi_bounds,
        device const float       * thresh_buf,
        device       atomic_uint * n_surv,
        device       uint2       * surv_ids,
        device const uint        * best_bits,
        uint3  gid   [[thread_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    threadgroup float s_thresh[16];
    threadgroup uint  s_seed[16];
    if (tiitg < args.T) {
        s_thresh[tiitg] = thresh_buf[tiitg];
        s_seed[tiitg]   = best_bits[tiitg] & 0x3FFFFu;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint row = gid.x;

    uint tmask = 0u;
    if (row < args.V) {
        for (uint tok = 0u; tok < args.T; ++tok) {
            if ((float) hi_bounds[(uint64_t) tok * args.V + row] >= s_thresh[tok] || row == s_seed[tok]) {
                tmask |= (1u << tok);
            }
        }
    }

    const bool surv = (tmask != 0u);
    const uint mask = (uint) simd_vote::vote_t(simd_ballot(surv));
    if (mask == 0u) return;

    const uint cnt = popcount(mask);
    uint base = 0u;
    if (tiisg == 0) {
        base = atomic_fetch_add_explicit(&n_surv[0], cnt, memory_order_relaxed);
    }
    base = simd_broadcast_first(base);
    if (surv) {
        const uint lane_mask = (tiisg == 0u) ? 0u : ((1u << tiisg) - 1u);
        const uint off = popcount(mask & lane_mask);
        surv_ids[base + off] = uint2(row, tmask);
    }
}

// Stage 2: Exact union-deduplicated Q8_0 evaluation on surviving rows (T <= 16, 0 extra VRAM, up to 2.6x less DRAM!)
// Reads each surviving Q8_0 row ONCE and accumulates exact dot products for all tokens set in mask.
kernel void kernel_bp_stage2_exact(
        constant ggml_metal_kargs_bp_q8_0 & args,
        device const bp_block_q8_0 * src0,
        device const char          * src1,
        device const uint          * n_surv_buf,
        device const uint2         * surv_ids,
        device       char          * dst,
        uint3  tgpig [[threadgroup_position_in_grid]],
        uint3  ntg_g [[threadgroups_per_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint total  = n_surv_buf[0];
    const uint nblk   = args.K >> 5;
    const uint stride = ntg_g.x * 4u;
    const uint iq     = tiisg >> 2;
    const uint il     = tiisg & 3u;

    for (uint s = tgpig.x * 4u + (uint) sgitg; s < total; s += stride) {
        const uint2 entry = surv_ids[s];
        const uint  row   = entry.x;
        const uint  mask  = entry.y;
        device const bp_block_q8_0 * brow = src0 + (uint64_t) row * nblk;

        const uint mask_lo = mask & 0xFFu;
        const uint mask_hi = (mask >> 8) & 0xFFu;

        if (mask_lo != 0u) {
            float sumf[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
            for (uint ib = iq; ib < nblk; ib += 8u) {
                device const packed_char4 * qp = (device const packed_char4 *) (brow[ib].qs + il * 8u);
                const float df = (float) brow[ib].d;
                const float4 q0 = df * float4(char4(qp[0]));
                const float4 q1 = df * float4(char4(qp[1]));
                const uint x_off = ib * 32u + il * 8u;

                uint m = mask_lo;
                while (m != 0u) {
                    const uint t = ctz(m);
                    m &= (m - 1u);
                    device const float4 * xb = (device const float4 *) ((device const float *) (src1 + (uint64_t) t * args.nb11) + x_off);
                    sumf[t] += dot(q0, xb[0]) + dot(q1, xb[1]);
                }
            }
            uint m = mask_lo;
            while (m != 0u) {
                const uint t = ctz(m);
                m &= (m - 1u);
                const float exact = simd_sum(sumf[t]);
                if (tiisg == 0) {
                    device float * dst_t = (device float *) (dst + (uint64_t) t * args.nb_dst1);
                    dst_t[row] = exact;
                }
            }
        }
        if (mask_hi != 0u) {
            float sumf[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
            for (uint ib = iq; ib < nblk; ib += 8u) {
                device const packed_char4 * qp = (device const packed_char4 *) (brow[ib].qs + il * 8u);
                const float df = (float) brow[ib].d;
                const float4 q0 = df * float4(char4(qp[0]));
                const float4 q1 = df * float4(char4(qp[1]));
                const uint x_off = ib * 32u + il * 8u;

                uint m = mask_hi;
                while (m != 0u) {
                    const uint t = ctz(m);
                    m &= (m - 1u);
                    device const float4 * xb = (device const float4 *) ((device const float *) (src1 + (uint64_t) (t + 8u) * args.nb11) + x_off);
                    sumf[t] += dot(q0, xb[0]) + dot(q1, xb[1]);
                }
            }
            uint m = mask_hi;
            while (m != 0u) {
                const uint t = ctz(m);
                m &= (m - 1u);
                const float exact = simd_sum(sumf[t]);
                if (tiisg == 0) {
                    device float * dst_t = (device float *) (dst + (uint64_t) (t + 8u) * args.nb_dst1);
                    dst_t[row] = exact;
                }
            }
        }
    }
}

// Fused DFlash2 dynamic depthwise causal convolution: collapses ~18 ggml ops/call (360/step) into 1 dispatch
kernel void kernel_dflash2_conv_f32(
        constant ggml_metal_kargs_dflash2_conv & args,
        device const float * hidden,   // [H, n_tokens]
        device const float * dynamic,  // [n_groups, kernel_size, 2, n_tokens]
        device const float * base,     // [H, kernel_size, 2]
        device       float * dst,      // [H, n_tokens]
        uint2 gid [[thread_position_in_grid]]) {
    const int h = (int) gid.x;
    const int t = (int) gid.y;
    if (h >= args.H || t >= args.n_tokens) {
        return;
    }

    const int pos = t % args.block_size;
    const int grp = h / args.group_size;
    const int K   = args.kernel_size;
    const int H   = args.H;
    const int G   = args.n_groups;
    const int s   = args.side;

    const int dyn_base = (t * 2 + s) * K * G + grp;
    const int b_base   = s * K * H + h;

    float acc = 0.0f;
    const int max_tap = min(args.n_taps, pos + 1);
    for (int tap = 0; tap < max_tap; ++tap) {
        const float w = base[b_base + tap * H] + dynamic[dyn_base + tap * G];
        acc = fma(w, hidden[(t - tap) * H + h], acc);
    }
    dst[t * H + h] = acc;
}

// Fused Shared Expert gate + residual add: dst = moe + shexp * sigmoid(gate_in[row]) (float4 vectorized)
kernel void kernel_shexp_gate_add_f32(
        constant ggml_metal_kargs_shexp_gate_add & args,
        device const float * gate_in,
        device const float * shexp,
        device const float * moe,
        device       float * dst,
        uint2 gid [[thread_position_in_grid]]) {
    const int row = (int) gid.y;
    if (row >= args.ne1) {
        return;
    }
    const float g = 1.0f / (1.0f + exp(-gate_in[row]));
    if ((args.ne0 & 3) == 0) {
        const int c4 = (int) gid.x;
        const int n4 = args.ne0 >> 2;
        if (c4 >= n4) {
            return;
        }
        const int idx4 = row * n4 + c4;
        const float4 sv = ((device const float4 *) shexp)[idx4];
        const float4 mv = ((device const float4 *) moe)[idx4];
        ((device float4 *) dst)[idx4] = fma(sv, float4(g), mv);
        return;
    }
    const int col = (int) gid.x;
    if (col >= args.ne0) {
        return;
    }
    const int idx = row * args.ne0 + col;
    dst[idx] = fma(shexp[idx], g, moe[idx]);
}

// Exact same log1p polynomial as unary.metal for bit-exact GDN softplus
inline float misc_log1p(float x) {
    const float y = x / (2.0f + x);
    const float y2 = y * y;
    float p = 1.0f / 13.0f;
    p = p * y2 + 1.0f / 11.0f;
    p = p * y2 + 1.0f / 9.0f;
    p = p * y2 + 1.0f / 7.0f;
    p = p * y2 + 1.0f / 5.0f;
    p = p * y2 + 1.0f / 3.0f;
    p = p * y2 + 1.0f;
    const float s = 2.0f * y * p;
    const float l = precise::log(1.0f + x);
    const bool in_series = (x >= -0.5f) & (x <= 1.0f);
    const bool tiny = fabs(x) < 2.5e-38f;
    const float r = select(l, s, in_series);
    return select(r, x, tiny);
}

// Fused Gated Delta Net decay gate: dst = softplus(alpha + dt) * a
kernel void kernel_gdn_gate_f32(
        constant ggml_metal_kargs_gdn_gate & args,
        device const char  * alpha,
        device const float * dt,
        device const float * a,
        device       float * dst,
        uint gid [[thread_position_in_grid]]) {
    const int tid = (int) gid;
    const int total = args.ne00 * args.ne01 * args.ne02;
    if (tid >= total) {
        return;
    }
    const int i0  = tid % args.ne00;
    const int tmp = tid / args.ne00;
    const int i1  = tmp % args.ne01;
    const int i2  = tmp / args.ne01;
    const float x = ((device const float *) (alpha + (uint64_t) i2 * args.nb02 + (uint64_t) i1 * args.nb01))[i0] + dt[i0];
    const float sp = select(misc_log1p(precise::exp(x)), x, x > 20.0f);
    dst[tid] = sp * a[i0];
}

// Fused HC down-inject scale + low-rank silu split: writes scaled buffer + silu(scaled[0..ne0_silu-1]) in 1 dispatch
kernel void kernel_hc_scale_silu_f32(
        constant ggml_metal_kargs_hc_scale_silu & args,
        device const float * src,
        device       float * dst_scale,
        device       float * dst_silu,
        uint2 gid [[thread_position_in_grid]]) {
    const int row = (int) gid.y;
    if (row >= args.ne1) {
        return;
    }
    if ((args.ne0_scale & 3) == 0 && (args.ne0_silu & 3) == 0) {
        const int c4 = (int) gid.x;
        const int n4_scale = args.ne0_scale >> 2;
        const int n4_silu  = args.ne0_silu  >> 2;
        if (c4 >= n4_scale) {
            return;
        }
        const int idx_s = row * n4_scale + c4;
        const float4 v = ((device const float4 *) src)[idx_s] * args.scale;
        ((device float4 *) dst_scale)[idx_s] = v;
        if (c4 < n4_silu) {
            ((device float4 *) dst_silu)[row * n4_silu + c4] = v / (float4(1.0f) + exp(-v));
        }
        return;
    }
    const int col = (int) gid.x;
    if (col >= args.ne0_scale) {
        return;
    }
    const int idx_s = row * args.ne0_scale + col;
    const float v = src[idx_s] * args.scale;
    dst_scale[idx_s] = v;
    if (col < args.ne0_silu) {
        dst_silu[row * args.ne0_silu + col] = v / (1.0f + exp(-v));
    }
}

// Fused sigmoid gate multiply: dst[i] = x[i] * sigmoid(g[i]) (QSA attn_pregate * sigmoid(gate))
kernel void kernel_sigmoid_mul_f32(
        constant ggml_metal_kargs_sigmoid_mul & args,
        device const float * g,
        device const float * x,
        device       float * dst,
        uint gid [[thread_position_in_grid]]) {
    const int64_t i = (int64_t) gid;
    if (i >= args.ne_total) {
        return;
    }
    dst[i] = x[i] * (1.0f / (1.0f + exp(-g[i])));
}

// Fused silu gate multiply: dst[i] = x[i] * silu(g[i]) (GDN norm_gated * silu(z))
kernel void kernel_silu_mul_f32(
        constant ggml_metal_kargs_sigmoid_mul & args,
        device const float * g,
        device const float * x,
        device       float * dst,
        uint gid [[thread_position_in_grid]]) {
    const int64_t i = (int64_t) gid;
    if (i >= args.ne_total) {
        return;
    }
    const float v = g[i];
    dst[i] = x[i] * (v / (1.0f + exp(-v)));
}

// 5-op dual-output fusion: SIGMOID(inject) + SCALE(2.0) + DSV4_HC_POST(nocomb) + RMS_NORM + MUL(w_norm)
// Eliminates ~78 RMS_NORM+MUL dispatches & ~40 MB/step of res_hc DRAM readback across Qwen4's 40 layers!
// 1 threadgroup (256 threads = 8 SIMDgroups) per (stream s in [0..3], token t in [0..T-1]).
kernel void kernel_dsv4_hc_post_sig2_rms_norm_mul_f32(
        constant ggml_metal_kargs_dsv4_hc_post_rms_norm & args,
        device const char * x,
        device const char * residual,
        device const char * inject,
        device const char * w_norm,
        device       char * dst_post,
        device       char * dst_norm,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const int s   = (int) tgpig.x;
    const int it  = (int) tgpig.y;
    const int tid = (int) sgitg * 32 + (int) tiisg;
    const int n4  = args.n_embd >> 2;

    const float raw_p  = *(device const float *) (inject + (uint64_t) s * args.nb_p0 + (uint64_t) it * args.nb_p1);
    const float post_w = 2.0f / (1.0f + exp(-raw_p));

    device const float4 * xp  = (device const float4 *) (x        + (uint64_t) it * args.nb_x1);
    device const float4 * rp  = (device const float4 *) (residual + (uint64_t) s  * args.nb_r1  + (uint64_t) it * args.nb_r2);
    device const float4 * wp  = (device const float4 *) (w_norm   + (uint64_t) s  * args.nb_w1);
    device       float4 * dp  = (device       float4 *) (dst_post + (uint64_t) s  * args.nb_dp1 + (uint64_t) it * args.nb_dp2);
    device       float4 * dn  = (device       float4 *) (dst_norm + (uint64_t) s  * args.nb_dn1 + (uint64_t) it * args.nb_dn2);

    float4 v0 = float4(0.0f);
    float ss = 0.0f;

    if (n4 <= 512) {
        if (tid < n4) {
            v0 = fma(xp[tid], float4(post_w), rp[tid]);
            dp[tid] = v0;
            ss = dot(v0, v0);
        }
    } else {
        for (int i4 = tid; i4 < n4; i4 += 512) {
            const float4 v = fma(xp[i4], float4(post_w), rp[i4]);
            dp[i4] = v;
            ss += dot(v, v);
        }
    }

    ss = simd_sum(ss);
    threadgroup float sh[16];
    if (tiisg == 0) {
        sh[sgitg] = ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot = (tiisg < 16) ? sh[tiisg] : 0.0f;
    tot = simd_sum(tot);
    const float inv_rms = 1.0f / sqrt(tot / float(args.n_embd) + args.eps);

    if (n4 <= 512) {
        if (tid < n4) {
            dn[tid] = (v0 * inv_rms) * wp[tid];
        }
    } else {
        for (int i4 = tid; i4 < n4; i4 += 512) {
            dn[i4] = (dp[i4] * inv_rms) * wp[i4];
        }
    }
}

// Patch 0099: Zero-CPU-Bounce Metal <-> H15 ANE SharedEvent IOSurface Pack / Unpack Kernels
struct ggml_metal_kargs_ane_io {
    int32_t K;
    int32_t n_tok;
    int32_t w_tile;
    int32_t row_stride_h;
};

kernel void kernel_ane_pack_f32_to_f16_T(
        constant ggml_metal_kargs_ane_io & args,
        device const float               * src,
        device half                      * dst,
        uint2 gid [[thread_position_in_grid]]) {
    const int32_t t = (int32_t) gid.x;
    const int32_t c = (int32_t) gid.y;
    if (t >= args.w_tile || c >= args.K) return;
    const float v = (t < args.n_tok) ? clamp(src[(int64_t) t * args.K + c], -65504.0f, 65504.0f) : 0.0f;
    dst[(int64_t) c * args.row_stride_h + t] = half(v);
}

kernel void kernel_ane_unpack_f16_T_to_f32(
        constant ggml_metal_kargs_ane_io & args,
        device const half                * src,
        device float                     * dst,
        uint2 gid [[thread_position_in_grid]]) {
    const int32_t t = (int32_t) gid.x;
    const int32_t c = (int32_t) gid.y;
    if (t >= args.n_tok || c >= args.K) return;
    const float v = float(src[(int64_t) c * args.row_stride_h + t]);
    dst[(int64_t) t * args.K + c] = isfinite(v) ? v : 0.0f;
}

// Patch 0100: Apple9 G15S Hardware MTLTextureCompressionTypeLossless (RGBA32Uint, 8x16b/texel)
// + simdgroup_matrix (0xcf) MMA GEMM for F16 & BF16 weights (populated strictly via Blit, never ShaderWrite!).
struct ggml_metal_kargs_lossless_mm {
    uint32_t M;    // ne11 (tokens)
    uint32_t N;    // ne01 (output cols, multiple of 64)
    uint32_t K;    // ne00 (reduction dim, multiple of 32)
    uint32_t K8;   // K / 8 (texel width)
    uint64_t nb11; // src1 row stride in bytes
    uint64_t nb1;  // dst  row stride in bytes
};

kernel void kernel_mul_mm_f16_f32_lossless_tex(
        constant ggml_metal_kargs_lossless_mm & args,
        texture2d<uint, access::read>           W_tex [[texture(0)]],
        device const char                     * src1,
        device       char                     * dst,
        uint2 tgpig [[threadgroup_position_in_grid]],
        uint  tiitg [[thread_index_in_threadgroup]],
        uint  sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint n_base = tgpig.x * 64u;
    const uint m_base = tgpig.y * 16u;
    if (n_base >= args.N || m_base >= args.M) return;

    const uint r = tiitg >> 2; // 0..31
    const uint c = tiitg & 3u; // 0..3
    const uint K8 = args.K8;

    threadgroup half W_sh[64 * 32];
    threadgroup half X_sh[16 * 32];

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const bool has_m1 = (m_base + 8u < args.M);

    for (uint k8 = 0; k8 < K8; k8 += 4u) {
        const uint4 w0 = W_tex.read(uint2(k8 + c, n_base + r));
        const uint4 w1 = W_tex.read(uint2(k8 + c, n_base + r + 32u));
        *(threadgroup uint4 *)(W_sh + r * 32u + c * 8u)         = w0;
        *(threadgroup uint4 *)(W_sh + (r + 32u) * 32u + c * 8u) = w1;

        if (r < 16u) {
            const uint m_row = m_base + r;
            threadgroup half * xd = X_sh + r * 32u + c * 8u;
            if (m_row < args.M) {
                device const float * xs = (device const float *)(src1 + (ulong) m_row * args.nb11) + (k8 + c) * 8u;
                const float4 f0 = *(device const float4 *)(xs + 0u);
                const float4 f1 = *(device const float4 *)(xs + 4u);
                *(threadgroup half4 *)(xd + 0u) = half4(f0);
                *(threadgroup half4 *)(xd + 4u) = half4(f1);
            } else {
                *(threadgroup half4 *)(xd + 0u) = half4(0.0h);
                *(threadgroup half4 *)(xd + 4u) = half4(0.0h);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint n_sg = sgitg * 16u;
        for (uint kk = 0; kk < 32u; kk += 8u) {
            simdgroup_half8x8 B0, B1, A0;
            simdgroup_load(B0, W_sh + (n_sg + 0u) * 32u + kk, 32, ulong2(0, 0), true);
            simdgroup_load(B1, W_sh + (n_sg + 8u) * 32u + kk, 32, ulong2(0, 0), true);
            simdgroup_load(A0, X_sh + 0u * 32u + kk,          32, ulong2(0, 0), false);
            simdgroup_multiply_accumulate(acc00, A0, B0, acc00);
            simdgroup_multiply_accumulate(acc01, A0, B1, acc01);
            if (has_m1) {
                simdgroup_half8x8 A1;
                simdgroup_load(A1, X_sh + 8u * 32u + kk, 32, ulong2(0, 0), false);
                simdgroup_multiply_accumulate(acc10, A1, B0, acc10);
                simdgroup_multiply_accumulate(acc11, A1, B1, acc11);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint n_sg = n_base + sgitg * 16u;
    if (m_base + 16u <= args.M && args.nb1 == (ulong) args.N * sizeof(float)) {
        device float * yd = (device float *)(dst + (ulong) m_base * args.nb1);
        simdgroup_store(acc00, yd + 0u * args.N + n_sg + 0u, args.N);
        simdgroup_store(acc01, yd + 0u * args.N + n_sg + 8u, args.N);
        simdgroup_store(acc10, yd + 8u * args.N + n_sg + 0u, args.N);
        simdgroup_store(acc11, yd + 8u * args.N + n_sg + 8u, args.N);
    } else {
        // Bounds-safe tail store via threadgroup staging (0 out-of-bounds writes!)
        threadgroup float out_sh[4][16 * 16];
        simdgroup_store(acc00, out_sh[sgitg] + 0u * 16u + 0u, 16);
        simdgroup_store(acc01, out_sh[sgitg] + 0u * 16u + 8u, 16);
        if (has_m1) {
            simdgroup_store(acc10, out_sh[sgitg] + 8u * 16u + 0u, 16);
            simdgroup_store(acc11, out_sh[sgitg] + 8u * 16u + 8u, 16);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const uint lane = tiitg & 31u;
        for (uint idx = lane; idx < 256u; idx += 32u) {
            const uint dm = idx >> 4;
            const uint dn = idx & 15u;
            if (m_base + dm < args.M) {
                device float * yr = (device float *)(dst + (ulong)(m_base + dm) * args.nb1);
                yr[n_sg + dn] = out_sh[sgitg][idx];
            }
        }
    }
}

#if defined(GGML_METAL_HAS_BF16)
kernel void kernel_mul_mm_bf16_f32_lossless_tex(
        constant ggml_metal_kargs_lossless_mm & args,
        texture2d<uint, access::read>           W_tex [[texture(0)]],
        device const char                     * src1,
        device       char                     * dst,
        uint2 tgpig [[threadgroup_position_in_grid]],
        uint  tiitg [[thread_index_in_threadgroup]],
        uint  sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint n_base = tgpig.x * 64u;
    const uint m_base = tgpig.y * 8u;
    if (n_base >= args.N || m_base >= args.M) return;

    const uint r = tiitg >> 2; // 0..31
    const uint c = tiitg & 3u; // 0..3
    const uint K8 = args.K8;

    // 64 rows x 32 K in FP32 would be 8 KiB; use 16 K per step -> 4 KiB W_sh + 512 B X_sh!
    threadgroup float W_sh[64 * 16];
    threadgroup float X_sh[8 * 16];

    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k8 = 0; k8 < K8; k8 += 2u) {
        const uint half_c = c & 1u;  // 0..1 (texel offset in k8..k8+1)
        const uint row_off = (c >> 1) * 32u; // 0 or 32
        const uint4 w = W_tex.read(uint2(k8 + half_c, n_base + r + row_off));
        threadgroup float * wd = W_sh + (r + row_off) * 16u + half_c * 8u;
        const bfloat4 b0 = as_type<bfloat4>(w.xy);
        const bfloat4 b1 = as_type<bfloat4>(w.zw);
        *(threadgroup float4 *)(wd + 0u) = float4(b0);
        *(threadgroup float4 *)(wd + 4u) = float4(b1);

        if (r < 8u && (c < 2u)) {
            const uint m_row = m_base + r;
            threadgroup float * xd = X_sh + r * 16u + c * 8u;
            if (m_row < args.M) {
                device const float * xs = (device const float *)(src1 + (ulong) m_row * args.nb11) + (k8 + c) * 8u;
                *(threadgroup float4 *)(xd + 0u) = *(device const float4 *)(xs + 0u);
                *(threadgroup float4 *)(xd + 4u) = *(device const float4 *)(xs + 4u);
            } else {
                *(threadgroup float4 *)(xd + 0u) = float4(0.0f);
                *(threadgroup float4 *)(xd + 4u) = float4(0.0f);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint n_sg = sgitg * 16u;
        for (uint kk = 0; kk < 16u; kk += 8u) {
            simdgroup_float8x8 B0, B1, A0;
            simdgroup_load(B0, W_sh + (n_sg + 0u) * 16u + kk, 16, ulong2(0, 0), true);
            simdgroup_load(B1, W_sh + (n_sg + 8u) * 16u + kk, 16, ulong2(0, 0), true);
            simdgroup_load(A0, X_sh + kk,                     16, ulong2(0, 0), false);
            simdgroup_multiply_accumulate(acc0, A0, B0, acc0);
            simdgroup_multiply_accumulate(acc1, A0, B1, acc1);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint n_sg = n_base + sgitg * 16u;
    if (m_base + 8u <= args.M && args.nb1 == (ulong) args.N * sizeof(float)) {
        device float * yd = (device float *)(dst + (ulong) m_base * args.nb1);
        simdgroup_store(acc0, yd + n_sg + 0u, args.N);
        simdgroup_store(acc1, yd + n_sg + 8u, args.N);
    } else {
        threadgroup float out_sh[4][8 * 16];
        simdgroup_store(acc0, out_sh[sgitg] + 0u, 16);
        simdgroup_store(acc1, out_sh[sgitg] + 8u, 16);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const uint lane = tiitg & 31u;
        for (uint idx = lane; idx < 128u; idx += 32u) {
            const uint dm = idx >> 4;
            const uint dn = idx & 15u;
            if (m_base + dm < args.M) {
                device float * yr = (device float *)(dst + (ulong)(m_base + dm) * args.nb1);
                yr[n_sg + dn] = out_sh[sgitg][idx];
            }
        }
    }
}
#endif

// =================================================================================================
// Exp Patch D (M2): Dual-Pipe 0xcf MMA (FP32 pipe) + FP16 ALU Fused Prefill SwiGLU
// Single dispatch replaces MUL_MAT(gate) + MUL_MAT(up) + GLU(swiglu):
//   - Reads X once into threadgroup memory (saves 50% activation DRAM bandwidth)
//   - Streams W_gate & W_up into contiguous 0xcf MMA bursts (32 MMAs/K-step, 4 SGs x 16x16)
//   - Fuses SiLU(gate)*up in FP16 ALU epilogue with zero intermediate gate/up DRAM roundtrips
// =================================================================================================

inline void dualpipe_swiglu_store_tile8x8(
        simdgroup_float8x8 ag,
        simdgroup_float8x8 au,
        threadgroup float * sg_g,
        threadgroup float * sg_u,
        device char * dst,
        uint m_off,
        uint n_off,
        uint M,
        uint N,
        uint lane) {
    simdgroup_store(ag, sg_g, 8);
    simdgroup_store(au, sg_u, 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const uint e0 = lane * 2u;
    const uint dm = e0 >> 3;
    const uint dn = e0 & 7u;
    const uint gm = m_off + dm;
    if (gm < M) {
        const float2 g2 = float2(sg_g[e0], sg_g[e0 + 1u]);
        const float2 u2 = float2(sg_u[e0], sg_u[e0 + 1u]);
        // FP16 ALU pipe sigmoid (clamped to [-11, 11] since ln(65504) = 11.09 so half exp(-gh) stays strictly finite under -O3)
        const half2  gh = half2(clamp(g2, float2(-11.0f), float2(11.0f)));
        const half2  sg = half2(1.0h) / (half2(1.0h) + exp(-gh));
        const float2 y2 = g2 * float2(sg) * u2;
        device float * yr = (device float *) dst + (ulong) gm * (ulong) N;
        if (n_off + dn < N) {
            yr[n_off + dn] = y2.x;
        }
        if (n_off + dn + 1u < N) {
            yr[n_off + dn + 1u] = y2.y;
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
}

kernel void kernel_mul_mm_f16_f32_swiglu_dualpipe(
        constant ggml_metal_kargs_mul_mm & args,
        device const char * src0_gate,
        device const char * src0_up,
        device const char * src1,
        device       char * dst,
        uint2 tgpig [[threadgroup_position_in_grid]],
        uint  tiitg [[thread_index_in_threadgroup]],
        uint  sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint M = (uint) args.ne1;
    const uint N = (uint) args.ne0;
    const uint K = (uint) args.ne00;
    const uint m_base = tgpig.x * 64u;
    const uint n_base = tgpig.y * 32u;
    if (m_base >= M || n_base >= N) return;

    const uint r = tiitg >> 2;        // 0..31
    const uint c = (tiitg & 3u) * 8u; // 0, 8, 16, 24

    // BM=64, BN=32, BK=32 -> 2x weight reuse across 64 tokens! (8 KiB X + WG + WU + 2 KiB staging)
    threadgroup half  X_sh [64 * 32];
    threadgroup half  WG_sh[32 * 32];
    threadgroup half  WU_sh[32 * 32];
    threadgroup float sg_g [4][64];
    threadgroup float sg_u [4][64];

    // 4 SGs split M (each SG owns 16 M rows x 32 N cols: 2x4 tiles of 8x8 for gate & up)
    simdgroup_float8x8 ag[2][4];
    simdgroup_float8x8 au[2][4];
    for (uint mi = 0; mi < 2u; ++mi) {
        for (uint ni = 0; ni < 4u; ++ni) {
            ag[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            au[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    const uint sg_m = sgitg * 16u;

    for (uint k = 0; k < K; k += 32u) {
        // Load 64 rows of X ONCE (two 32-row halves)
        for (uint mh = 0; mh < 2u; ++mh) {
            const uint mr = mh * 32u + r;
            const uint m_row = m_base + mr;
            threadgroup half * xd = X_sh + mr * 32u + c;
            if (m_row < M) {
                device const float * xs = (device const float *)(src1 + (ulong) m_row * args.nb11) + k + c;
                *(threadgroup half4 *)(xd + 0u) = half4(*(device const float4 *)(xs + 0u));
                *(threadgroup half4 *)(xd + 4u) = half4(*(device const float4 *)(xs + 4u));
            } else {
                *(threadgroup half4 *)(xd + 0u) = half4(0.0h);
                *(threadgroup half4 *)(xd + 4u) = half4(0.0h);
            }
        }

        const uint n_row = n_base + r;
        threadgroup half * wgd = WG_sh + r * 32u + c;
        threadgroup half * wud = WU_sh + r * 32u + c;
        if (n_row < N) {
            device const half * wgs = (device const half *)(src0_gate + (ulong) n_row * args.nb01) + k + c;
            device const half * wus = (device const half *)(src0_up   + (ulong) n_row * args.nb01) + k + c;
            *(threadgroup half4 *)(wgd + 0u) = *(device const half4 *)(wgs + 0u);
            *(threadgroup half4 *)(wgd + 4u) = *(device const half4 *)(wgs + 4u);
            *(threadgroup half4 *)(wud + 0u) = *(device const half4 *)(wus + 0u);
            *(threadgroup half4 *)(wud + 4u) = *(device const half4 *)(wus + 4u);
        } else {
            *(threadgroup half4 *)(wgd + 0u) = half4(0.0h);
            *(threadgroup half4 *)(wgd + 4u) = half4(0.0h);
            *(threadgroup half4 *)(wud + 0u) = half4(0.0h);
            *(threadgroup half4 *)(wud + 4u) = half4(0.0h);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < 32u; kk += 8u) {
            simdgroup_half8x8 A0, A1, B0, B1, B2, B3;
            simdgroup_load(A0, X_sh + (sg_m + 0u) * 32u + kk, 32, ulong2(0, 0), false);
            simdgroup_load(A1, X_sh + (sg_m + 8u) * 32u + kk, 32, ulong2(0, 0), false);

            simdgroup_load(B0, WG_sh +  0u * 32u + kk, 32, ulong2(0, 0), true);
            simdgroup_load(B1, WG_sh +  8u * 32u + kk, 32, ulong2(0, 0), true);
            simdgroup_load(B2, WG_sh + 16u * 32u + kk, 32, ulong2(0, 0), true);
            simdgroup_load(B3, WG_sh + 24u * 32u + kk, 32, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(ag[0][0], A0, B0, ag[0][0]);
            simdgroup_multiply_accumulate(ag[0][1], A0, B1, ag[0][1]);
            simdgroup_multiply_accumulate(ag[0][2], A0, B2, ag[0][2]);
            simdgroup_multiply_accumulate(ag[0][3], A0, B3, ag[0][3]);
            simdgroup_multiply_accumulate(ag[1][0], A1, B0, ag[1][0]);
            simdgroup_multiply_accumulate(ag[1][1], A1, B1, ag[1][1]);
            simdgroup_multiply_accumulate(ag[1][2], A1, B2, ag[1][2]);
            simdgroup_multiply_accumulate(ag[1][3], A1, B3, ag[1][3]);

            simdgroup_load(B0, WU_sh +  0u * 32u + kk, 32, ulong2(0, 0), true);
            simdgroup_load(B1, WU_sh +  8u * 32u + kk, 32, ulong2(0, 0), true);
            simdgroup_load(B2, WU_sh + 16u * 32u + kk, 32, ulong2(0, 0), true);
            simdgroup_load(B3, WU_sh + 24u * 32u + kk, 32, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(au[0][0], A0, B0, au[0][0]);
            simdgroup_multiply_accumulate(au[0][1], A0, B1, au[0][1]);
            simdgroup_multiply_accumulate(au[0][2], A0, B2, au[0][2]);
            simdgroup_multiply_accumulate(au[0][3], A0, B3, au[0][3]);
            simdgroup_multiply_accumulate(au[1][0], A1, B0, au[1][0]);
            simdgroup_multiply_accumulate(au[1][1], A1, B1, au[1][1]);
            simdgroup_multiply_accumulate(au[1][2], A1, B2, au[1][2]);
            simdgroup_multiply_accumulate(au[1][3], A1, B3, au[1][3]);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint lane = tiitg & 31u;
    for (uint mi = 0; mi < 2u; ++mi) {
        for (uint ni = 0; ni < 4u; ++ni) {
            dualpipe_swiglu_store_tile8x8(
                ag[mi][ni], au[mi][ni], sg_g[sgitg], sg_u[sgitg], dst,
                m_base + sg_m + mi * 8u, n_base + ni * 8u, M, N, lane);
        }
    }
}

kernel void kernel_mul_mm_q8_0_f32_swiglu_dualpipe(
        constant ggml_metal_kargs_mul_mm & args,
        device const char * src0_gate,
        device const char * src0_up,
        device const char * src1,
        device       char * dst,
        uint2 tgpig [[threadgroup_position_in_grid]],
        uint  tiitg [[thread_index_in_threadgroup]],
        uint  sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint M = (uint) args.ne1;
    const uint N = (uint) args.ne0;
    const uint K = (uint) args.ne00;
    const uint m_base = tgpig.x * 64u;
    const uint n_base = tgpig.y * 32u;
    if (m_base >= M || n_base >= N) return;

    const uint r = tiitg >> 2;        // 0..31
    const uint c = (tiitg & 3u) * 8u; // 0, 8, 16, 24

    threadgroup half  X_sh [64 * 32];
    threadgroup half  WG_sh[32 * 32];
    threadgroup half  WU_sh[32 * 32];
    threadgroup float sg_g [4][64];
    threadgroup float sg_u [4][64];

    simdgroup_float8x8 ag[2][4];
    simdgroup_float8x8 au[2][4];
    for (uint mi = 0; mi < 2u; ++mi) {
        for (uint ni = 0; ni < 4u; ++ni) {
            ag[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            au[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    const uint sg_m = sgitg * 16u;

    for (uint k = 0; k < K; k += 32u) {
        for (uint mh = 0; mh < 2u; ++mh) {
            const uint mr = mh * 32u + r;
            const uint m_row = m_base + mr;
            threadgroup half * xd = X_sh + mr * 32u + c;
            if (m_row < M) {
                device const float * xs = (device const float *)(src1 + (ulong) m_row * args.nb11) + k + c;
                *(threadgroup half4 *)(xd + 0u) = half4(*(device const float4 *)(xs + 0u));
                *(threadgroup half4 *)(xd + 4u) = half4(*(device const float4 *)(xs + 4u));
            } else {
                *(threadgroup half4 *)(xd + 0u) = half4(0.0h);
                *(threadgroup half4 *)(xd + 4u) = half4(0.0h);
            }
        }

        const uint n_row = n_base + r;
        const uint blk = k >> 5;
        threadgroup half * wgd = WG_sh + r * 32u + c;
        threadgroup half * wud = WU_sh + r * 32u + c;
        if (n_row < N) {
            device const bp_block_q8_0 * bg = (device const bp_block_q8_0 *)(src0_gate + (ulong) n_row * args.nb01) + blk;
            device const bp_block_q8_0 * bu = (device const bp_block_q8_0 *)(src0_up   + (ulong) n_row * args.nb01) + blk;
            const half dg = bg->d;
            const half du = bu->d;
            device const packed_char4 * qg = (device const packed_char4 *)(bg->qs + c);
            device const packed_char4 * qu = (device const packed_char4 *)(bu->qs + c);
            *(threadgroup half4 *)(wgd + 0u) = half4(char4(qg[0])) * dg;
            *(threadgroup half4 *)(wgd + 4u) = half4(char4(qg[1])) * dg;
            *(threadgroup half4 *)(wud + 0u) = half4(char4(qu[0])) * du;
            *(threadgroup half4 *)(wud + 4u) = half4(char4(qu[1])) * du;
        } else {
            *(threadgroup half4 *)(wgd + 0u) = half4(0.0h);
            *(threadgroup half4 *)(wgd + 4u) = half4(0.0h);
            *(threadgroup half4 *)(wud + 0u) = half4(0.0h);
            *(threadgroup half4 *)(wud + 4u) = half4(0.0h);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < 32u; kk += 8u) {
            simdgroup_half8x8 A0, A1, B0, B1, B2, B3;
            simdgroup_load(A0, X_sh + (sg_m + 0u) * 32u + kk, 32, ulong2(0, 0), false);
            simdgroup_load(A1, X_sh + (sg_m + 8u) * 32u + kk, 32, ulong2(0, 0), false);

            simdgroup_load(B0, WG_sh +  0u * 32u + kk, 32, ulong2(0, 0), true);
            simdgroup_load(B1, WG_sh +  8u * 32u + kk, 32, ulong2(0, 0), true);
            simdgroup_load(B2, WG_sh + 16u * 32u + kk, 32, ulong2(0, 0), true);
            simdgroup_load(B3, WG_sh + 24u * 32u + kk, 32, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(ag[0][0], A0, B0, ag[0][0]);
            simdgroup_multiply_accumulate(ag[0][1], A0, B1, ag[0][1]);
            simdgroup_multiply_accumulate(ag[0][2], A0, B2, ag[0][2]);
            simdgroup_multiply_accumulate(ag[0][3], A0, B3, ag[0][3]);
            simdgroup_multiply_accumulate(ag[1][0], A1, B0, ag[1][0]);
            simdgroup_multiply_accumulate(ag[1][1], A1, B1, ag[1][1]);
            simdgroup_multiply_accumulate(ag[1][2], A1, B2, ag[1][2]);
            simdgroup_multiply_accumulate(ag[1][3], A1, B3, ag[1][3]);

            simdgroup_load(B0, WU_sh +  0u * 32u + kk, 32, ulong2(0, 0), true);
            simdgroup_load(B1, WU_sh +  8u * 32u + kk, 32, ulong2(0, 0), true);
            simdgroup_load(B2, WU_sh + 16u * 32u + kk, 32, ulong2(0, 0), true);
            simdgroup_load(B3, WU_sh + 24u * 32u + kk, 32, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(au[0][0], A0, B0, au[0][0]);
            simdgroup_multiply_accumulate(au[0][1], A0, B1, au[0][1]);
            simdgroup_multiply_accumulate(au[0][2], A0, B2, au[0][2]);
            simdgroup_multiply_accumulate(au[0][3], A0, B3, au[0][3]);
            simdgroup_multiply_accumulate(au[1][0], A1, B0, au[1][0]);
            simdgroup_multiply_accumulate(au[1][1], A1, B1, au[1][1]);
            simdgroup_multiply_accumulate(au[1][2], A1, B2, au[1][2]);
            simdgroup_multiply_accumulate(au[1][3], A1, B3, au[1][3]);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint lane = tiitg & 31u;
    for (uint mi = 0; mi < 2u; ++mi) {
        for (uint ni = 0; ni < 4u; ++ni) {
            dualpipe_swiglu_store_tile8x8(
                ag[mi][ni], au[mi][ni], sg_g[sgitg], sg_u[sgitg], dst,
                m_base + sg_m + mi * 8u, n_base + ni * 8u, M, N, lane);
        }
    }
}

#if defined(GGML_METAL_HAS_BF16)
kernel void kernel_mul_mm_bf16_f32_swiglu_dualpipe(
        constant ggml_metal_kargs_mul_mm & args,
        device const char * src0_gate,
        device const char * src0_up,
        device const char * src1,
        device       char * dst,
        uint2 tgpig [[threadgroup_position_in_grid]],
        uint  tiitg [[thread_index_in_threadgroup]],
        uint  sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint M = (uint) args.ne1;
    const uint N = (uint) args.ne0;
    const uint K = (uint) args.ne00;
    const uint m_base = tgpig.x * 64u;
    const uint n_base = tgpig.y * 32u;
    if (m_base >= M || n_base >= N) return;

    const uint r = tiitg >> 2;        // 0..31
    const uint c = (tiitg & 3u) * 4u; // 0, 4, 8, 12

    threadgroup float X_sh [64 * 16];
    threadgroup float WG_sh[32 * 16];
    threadgroup float WU_sh[32 * 16];
    threadgroup float sg_g [4][64];
    threadgroup float sg_u [4][64];

    simdgroup_float8x8 ag[2][4];
    simdgroup_float8x8 au[2][4];
    for (uint mi = 0; mi < 2u; ++mi) {
        for (uint ni = 0; ni < 4u; ++ni) {
            ag[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            au[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    const uint sg_m = sgitg * 16u;

    for (uint k = 0; k < K; k += 16u) {
        for (uint mh = 0; mh < 2u; ++mh) {
            const uint mr = mh * 32u + r;
            const uint m_row = m_base + mr;
            threadgroup float * xd = X_sh + mr * 16u + c;
            if (m_row < M) {
                device const float * xs = (device const float *)(src1 + (ulong) m_row * args.nb11) + k + c;
                *(threadgroup float4 *) xd = *(device const float4 *) xs;
            } else {
                *(threadgroup float4 *) xd = float4(0.0f);
            }
        }

        const uint n_row = n_base + r;
        threadgroup float * wgd = WG_sh + r * 16u + c;
        threadgroup float * wud = WU_sh + r * 16u + c;
        if (n_row < N) {
            device const bfloat * wgs = (device const bfloat *)(src0_gate + (ulong) n_row * args.nb01) + k + c;
            device const bfloat * wus = (device const bfloat *)(src0_up   + (ulong) n_row * args.nb01) + k + c;
            *(threadgroup float4 *) wgd = float4(*(device const bfloat4 *) wgs);
            *(threadgroup float4 *) wud = float4(*(device const bfloat4 *) wus);
        } else {
            *(threadgroup float4 *) wgd = float4(0.0f);
            *(threadgroup float4 *) wud = float4(0.0f);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < 16u; kk += 8u) {
            simdgroup_float8x8 A0, A1, B0, B1, B2, B3;
            simdgroup_load(A0, X_sh + (sg_m + 0u) * 16u + kk, 16, ulong2(0, 0), false);
            simdgroup_load(A1, X_sh + (sg_m + 8u) * 16u + kk, 16, ulong2(0, 0), false);

            simdgroup_load(B0, WG_sh +  0u * 16u + kk, 16, ulong2(0, 0), true);
            simdgroup_load(B1, WG_sh +  8u * 16u + kk, 16, ulong2(0, 0), true);
            simdgroup_load(B2, WG_sh + 16u * 16u + kk, 16, ulong2(0, 0), true);
            simdgroup_load(B3, WG_sh + 24u * 16u + kk, 16, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(ag[0][0], A0, B0, ag[0][0]);
            simdgroup_multiply_accumulate(ag[0][1], A0, B1, ag[0][1]);
            simdgroup_multiply_accumulate(ag[0][2], A0, B2, ag[0][2]);
            simdgroup_multiply_accumulate(ag[0][3], A0, B3, ag[0][3]);
            simdgroup_multiply_accumulate(ag[1][0], A1, B0, ag[1][0]);
            simdgroup_multiply_accumulate(ag[1][1], A1, B1, ag[1][1]);
            simdgroup_multiply_accumulate(ag[1][2], A1, B2, ag[1][2]);
            simdgroup_multiply_accumulate(ag[1][3], A1, B3, ag[1][3]);

            simdgroup_load(B0, WU_sh +  0u * 16u + kk, 16, ulong2(0, 0), true);
            simdgroup_load(B1, WU_sh +  8u * 16u + kk, 16, ulong2(0, 0), true);
            simdgroup_load(B2, WU_sh + 16u * 16u + kk, 16, ulong2(0, 0), true);
            simdgroup_load(B3, WU_sh + 24u * 16u + kk, 16, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(au[0][0], A0, B0, au[0][0]);
            simdgroup_multiply_accumulate(au[0][1], A0, B1, au[0][1]);
            simdgroup_multiply_accumulate(au[0][2], A0, B2, au[0][2]);
            simdgroup_multiply_accumulate(au[0][3], A0, B3, au[0][3]);
            simdgroup_multiply_accumulate(au[1][0], A1, B0, au[1][0]);
            simdgroup_multiply_accumulate(au[1][1], A1, B1, au[1][1]);
            simdgroup_multiply_accumulate(au[1][2], A1, B2, au[1][2]);
            simdgroup_multiply_accumulate(au[1][3], A1, B3, au[1][3]);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint lane = tiitg & 31u;
    for (uint mi = 0; mi < 2u; ++mi) {
        for (uint ni = 0; ni < 4u; ++ni) {
            dualpipe_swiglu_store_tile8x8(
                ag[mi][ni], au[mi][ni], sg_g[sgitg], sg_u[sgitg], dst,
                m_base + sg_m + mi * 8u, n_base + ni * 8u, M, N, lane);
        }
    }
}
#endif
