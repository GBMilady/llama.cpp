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

    for (int i00 = start + tpitg.x; i00 < end; i00 += ntg.x) {
        if (x_row[i00] > lmax || (larg < 0 && x_row[i00] == lmax)) {
            lmax = x_row[i00];
            larg = i00;
        }
    }

    // find the argmax value in the block
    float max_val = simd_max(lmax);
    int32_t arg_val = simd_max(select(-1, larg, lmax == max_val));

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

        float max_val_reduced   = simd_max(max_val);
        int32_t arg_val_reduced = simd_max(select(-1, arg_val, max_val == max_val_reduced));

        max_val = max_val_reduced;
        arg_val = arg_val_reduced;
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
        if (tmp_arg[row*npart + i] >= 0 && (tmp_max[row*npart + i] > lmax || (larg < 0 && tmp_max[row*npart + i] == lmax))) {
            lmax = tmp_max[row*npart + i];
            larg = tmp_arg[row*npart + i];
        }
    }

    // find the argmax value in the block
    float max_val = simd_max(lmax);
    int32_t arg_val = simd_max(select(-1, larg, lmax == max_val));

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

        float max_val_reduced   = simd_max(max_val);
        int32_t arg_val_reduced = simd_max(select(-1, arg_val, max_val == max_val_reduced));

        max_val = max_val_reduced;
        arg_val = arg_val_reduced;
    }

    if (tpitg.x == 0) {
        ((device int32_t *) dst)[row] = arg_val;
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
    return (coord + size) % size;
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
    const int i0 = ((int) tgpig.x*ntg.y + sgitg)*32 + tiisg;

    if (i0 >= args.n_embd) {
        return;
    }

    device const char * xb = x + i0*args.nb_x0 + it*args.nb_x2;
    float result = 0.0f;
    FOR_UNROLL (int ih = 0; ih < FC_dsv4_hc_n_hc; ++ih) {
        const float xv = *(device const float *) (xb + ih*args.nb_x1);
        const float wv = *(device const float *) (weights + ih*args.nb_w0 + it*args.nb_w1);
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

    device const bp_block_q8_0 * brow = src0 + (uint64_t) row * nblk;
    device       uchar      * hrow = hi4_buf + (uint64_t) row * (K >> 1);
    device       half       * drow = d_buf   + (uint64_t) row * nblk;
    device       half       * rrow = rho_buf + (uint64_t) row * ngrp;

    // 32 lanes handle 8 blocks per 256-dim group -> 4 groups per pass across 32 lanes (group g uses 8 consecutive lanes)
    for (uint g0 = 0; g0 < ngrp; g0 += 4u) {
        const uint g_local = tiisg >> 3;  // 0..3
        const uint b_in_g  = tiisg & 7u;  // 0..7
        const uint g       = g0 + g_local;

        float res_sq = 0.0f;
        if (g < ngrp) {
            const uint ib = g * 8u + b_in_g;
            const half dh = brow[ib].d;
            const float df = (float) dh;
            drow[ib] = dh;

            device uchar * hp = hrow + ib * 16u;
            for (uint i = 0; i < 32u; i += 2u) {
                const int q0 = (int) brow[ib].qs[i + 0u];
                const int q1 = (int) brow[ib].qs[i + 1u];
                const int h0 = clamp((q0 + 8) >> 4, -8, 7);
                const int h1 = clamp((q1 + 8) >> 4, -8, 7);
                hp[i >> 1] = (uchar) (((h0 + 8) & 0xF) | (((h1 + 8) & 0xF) << 4));

                const float r0 = df * (float) (q0 - 16 * h0);
                const float r1 = df * (float) (q1 - 16 * h1);
                res_sq = fma(r0, r0, fma(r1, r1, res_sq));
            }
        }

        // Reduce res_sq across the 8 lanes belonging to group g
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

    for (uint ib = tpitg; ib < nblk; ib += 64u) {
        float s = 0.0f;
        device const float4 * xb = (device const float4 *) (x + ib * 32u);
        FOR_UNROLL (uint i = 0; i < 8u; ++i) {
            const float4 v = xb[i];
            s += v.x + v.y + v.z + v.w;
        }
        xsum[tok * nblk + ib] = s;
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

// Stage 1: Coalesced SoA 4-bit screening across T in [1..8] tokens in ONE pass over hi4 + d + rho
inline half bp_float_to_half_up(float v) {
    // IEEE-754 guaranteed round-toward-+infinity conversion to FP16 so upper bounds remain 100% exact.
    if (v >= 65504.0f) return half(INFINITY);
    if (v <= -65504.0f) return half(-65504.0h);
    half h = half(v);
    if ((float) h < v) {
        ushort bits = as_type<ushort>(h);
        if (bits == 0x8000u) {
            bits = 0x0001u; // -0.0 -> smallest positive subnormal
        } else if ((bits & 0x8000u) == 0u) {
            bits += 1u;     // positive -> next larger magnitude
        } else {
            bits -= 1u;     // negative -> next closer to zero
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
        device       half        * hi_bounds,  // [T, V] exact FP16 upper bound (round-up)
        device       atomic_uint * best_bits,  // [T]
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
        const float d16    = 16.0f * (float) row_d[ib];
        const float d16_n8 = -8.0f * d16;

        FOR_UNROLL (int t = 0; t < NT; ++t) {
            sum_hat[t] = fma(d16_n8, xsum[(uint) t * nblk + ib], sum_hat[t]);
        }

        // Unpack 1 uint word (8 nibbles = 2 float4s) at a time to avoid register spills for NT up to 8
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

// Stage 1 (Batched T in [2..8]): Direct register simdgroup_half8x8 x simdgroup_float8x8 MMA
// Processes 32 rows (NT=4) x 8 tokens per threadgroup with ZERO shared memory & ZERO barriers in the K-loop!
// Exact FP32 x inputs and exact integer hi4 nibbles (via 1024+q half trick).
inline short bp_mma_lane_fm(ushort l) { return ((l / 4) & 4) + ((l / 2) % 4); }
inline short bp_mma_lane_fn(ushort l) { return ((l / 4) & 2) * 2 + (l % 2) * 2; }
inline half2 bp_mma_1024_plus(ushort2 q) { return as_type<half2>(q | ushort(0x6400)); }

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
        uint   tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr short NT  = 2;  // 2 * 8 = 16 rows per threadgroup
    constexpr short NSG = 8;

    const uint row_base = tgpig * 16u;
    if (row_base >= args.V) return;

    const uint K    = args.K;
    const uint nblk = K >> 5;
    const uint ngrp = K >> 8;

    const short fm = bp_mma_lane_fm(tiisg); // 0..7
    const short fn = bp_mma_lane_fn(tiisg); // 0, 2, 4, 6

    device const ushort * hi4_r[NT];
    device const half   * d_r[NT];
    FOR_UNROLL (short ti = 0; ti < NT; ++ti) {
        const uint r = min(row_base + (uint) (8 * ti + fm), args.V - 1u);
        hi4_r[ti] = (device const ushort *) (hi4_buf + (uint64_t) r * (K >> 1)) + fn;
        d_r[ti]   = d_buf + (uint64_t) r * nblk;
    }

    device const float4 * y[2];
    FOR_UNROLL (short e = 0; e < 2; ++e) {
        const uint tok = min((uint) (fn + e), args.T - 1u);
        y[e] = (device const float4 *) ((device const float *) (src1 + (uint64_t) tok * args.nb11) + 4 * fm);
    }

    float acc[NT][2] = {};

    constexpr ushort lo_mask = 0x000F;
    constexpr ushort hi_mask = 0x00F0;
    constexpr half   lo_bias = 1024.0h + 8.0h;
    constexpr half   hi_bias = 1024.0h + 128.0h;

    for (uint ib = sgitg; ib < nblk; ib += NSG) {
        ushort2 q[NT];
        float   dc[NT];
        FOR_UNROLL (short ti = 0; ti < NT; ++ti) {
            device const ushort * qp = hi4_r[ti] + ib * 8u;
            q[ti]  = ushort2(qp[0], qp[1]);
            dc[ti] = 16.0f * (float) d_r[ti][ib];
        }

        float2 b0[2], b1[2];
        FOR_UNROLL (short e = 0; e < 2; ++e) {
            const float4 v = y[e][ib * 8u];
            b0[e] = float2(v.x, v.y * (1.0f / 16.0f));
            b1[e] = float2(v.z, v.w * (1.0f / 16.0f));
        }

        simdgroup_float8x8 mp[NT];
        FOR_UNROLL (short ti = 0; ti < NT; ++ti) {
            mp[ti] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        }

        FOR_UNROLL (short s = 0; s < 4; ++s) {
            simdgroup_float8x8 mb;
            const float2 v0 = (s >= 2) ? b1[0] : b0[0];
            const float2 v1 = (s >= 2) ? b1[1] : b0[1];
            mb.thread_elements()[0] = (s & 1) ? v0.y : v0.x;
            mb.thread_elements()[1] = (s & 1) ? v1.y : v1.x;

            FOR_UNROLL (short ti = 0; ti < NT; ++ti) {
                const ushort2 qq = (s < 2) ? q[ti] : (q[ti] >> 8);
                const half2 h = (s & 1) == 0
                    ? (bp_mma_1024_plus(qq & lo_mask) - lo_bias)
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

    threadgroup float red[NSG * NT * 64];
    FOR_UNROLL (short ti = 0; ti < NT; ++ti) {
        red[(sgitg * NT + ti) * 64 + 2 * tiisg + 0] = acc[ti][0];
        red[(sgitg * NT + ti) * 64 + 2 * tiisg + 1] = acc[ti][1];
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (short idx = sgitg * 32 + tiisg; idx < NT * 64; idx += NSG * 32) {
        const short ti  = idx / 64;
        const short l   = (idx % 64) / 2;
        const short e   = idx % 2;
        const uint  row = row_base + (uint) (8 * ti + bp_mma_lane_fm(l));
        const uint  tok = (uint) (bp_mma_lane_fn(l) + e);

        if (row < args.V && tok < args.T) {
            float y_hat = 0.0f;
            FOR_UNROLL (short s = 0; s < NSG; ++s) {
                y_hat += red[s * (NT * 64) + idx];
            }

            float err = 0.0f;
            device const half  * rr = rho_buf + (uint64_t) row * ngrp;
            device const float * xn = xnorm   + (uint64_t) tok * ngrp;
            for (uint g = 0; g < ngrp; ++g) {
                err = fma((float) rr[g], xn[g], err);
            }

            device float * dst_t = (device float *) (dst + (uint64_t) tok * args.nb_dst1);
            dst_t[row] = y_hat;
            hi_bounds[(uint64_t) tok * args.V + row] = bp_float_to_half_up(y_hat + err + 1e-3f);

            const uint ord14 = bp_float_to_ordered_uint(y_hat) >> 18;
            const uint key   = (ord14 << 18) | (row & 0x3FFFFu);
            if (key > atomic_load_explicit(&best_bits[tok], memory_order_relaxed)) {
                atomic_fetch_max_explicit(&best_bits[tok], key, memory_order_relaxed);
            }
        }
    }
}

// Seed exact evaluation: 1 SIMDgroup per token computes exact Q8_0 dot of top approximate candidate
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
        device float * dst_t = (device float *) (dst + (uint64_t) tok * args.nb_dst1);
        dst_t[row]      = exact;
        thresh_out[tok] = exact - args.margin;
    }
}

// Compact surviving rows per token into surv_ids[tok * V + ...] using 1 atomic per SIMDgroup
kernel void kernel_bp_filter(
        constant ggml_metal_kargs_bp_q8_0 & args,
        device const half        * hi_bounds,
        device const float       * thresh_buf,
        device       atomic_uint * n_surv,
        device       uint        * surv_ids,
        uint3  gid   [[thread_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint row = gid.x;
    const uint tok = gid.y;
    if (tok >= args.T) return;

    const bool surv = (row < args.V) && ((float) hi_bounds[(uint64_t) tok * args.V + row] >= thresh_buf[tok]);
    const uint mask = (uint) simd_vote::vote_t(simd_ballot(surv));
    if (mask == 0u) return;

    const uint cnt = popcount(mask);
    uint base = 0u;
    if (tiisg == 0) {
        base = atomic_fetch_add_explicit(&n_surv[tok], cnt, memory_order_relaxed);
    }
    base = simd_broadcast_first(base);
    if (surv) {
        const uint lane_mask = (tiisg == 0u) ? 0u : ((1u << tiisg) - 1u);
        const uint off = popcount(mask & lane_mask);
        surv_ids[(uint64_t) tok * args.V + base + off] = row;
    }
}

// Stage 2: Exact Q8_0 evaluation ONLY on surviving rows per token (coalesced 4-lanes/block float4)
kernel void kernel_bp_stage2_exact(
        constant ggml_metal_kargs_bp_q8_0 & args,
        device const bp_block_q8_0 * src0,
        device const char          * src1,
        device const uint          * n_surv_buf,
        device const uint          * surv_ids,
        device       char          * dst,
        uint3  tgpig [[threadgroup_position_in_grid]],
        uint3  ntg_g [[threadgroups_per_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint tok = tgpig.y;
    if (tok >= args.T) return;

    const uint total  = n_surv_buf[tok];
    const uint nblk   = args.K >> 5;
    const uint stride = ntg_g.x * 4u;
    const uint iq     = tiisg >> 2;
    const uint il     = tiisg & 3u;
    device const float * x     = (device const float *) (src1 + (uint64_t) tok * args.nb11);
    device       float * dst_t = (device       float *) (dst  + (uint64_t) tok * args.nb_dst1);

    for (uint s = tgpig.x * 4u + (uint) sgitg; s < total; s += stride) {
        const uint row = surv_ids[(uint64_t) tok * args.V + s];
        device const bp_block_q8_0 * brow = src0 + (uint64_t) row * nblk;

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
            dst_t[row] = exact;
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

// Fused Shared Expert gate + residual add: dst = moe + shexp * sigmoid(gate_in[row])
kernel void kernel_shexp_gate_add_f32(
        constant ggml_metal_kargs_shexp_gate_add & args,
        device const float * gate_in,
        device const float * shexp,
        device const float * moe,
        device       float * dst,
        uint2 gid [[thread_position_in_grid]]) {
    const int col = (int) gid.x;
    const int row = (int) gid.y;
    if (col >= args.ne0 || row >= args.ne1) {
        return;
    }
    const float g = 1.0f / (1.0f + exp(-gate_in[row]));
    const int idx = row * args.ne0 + col;
    dst[idx] = moe[idx] + (shexp[idx] * g);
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
    const int col = (int) gid.x;
    const int row = (int) gid.y;
    if (col >= args.ne0_scale || row >= args.ne1) {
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
