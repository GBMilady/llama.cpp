#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "convert.cuh"
#include "dsv4-hc.cuh"
#include "mmq-few.cuh"
#include "quantize.cuh"


static constexpr int DSV4_HC = 4;


static __device__ void dsv4_hc_comb_norm_cols(float * comb, float eps) {
    for (int idst = 0; idst < DSV4_HC; ++idst) {
        float sum = eps;
        for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
            sum += comb[idst + DSV4_HC*isrc];
        }

        const float inv_sum = 1.0f / sum;
        for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
            comb[idst + DSV4_HC*isrc] *= inv_sum;
        }
    }
}

static __device__ void dsv4_hc_comb_norm_rows(float * comb, float eps) {
    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        float sum = eps;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            sum += comb[idst + DSV4_HC*isrc];
        }

        const float inv_sum = 1.0f / sum;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            comb[idst + DSV4_HC*isrc] *= inv_sum;
        }
    }
}

static __global__ void dsv4_hc_comb_f32(
        const float * mixes,
        const float * scale,
        const float * base,
        float * dst,
        int64_t n_tokens,
        int64_t sm0,
        int64_t sm1,
        int64_t ss0,
        int64_t sb0,
        int64_t sd0,
        int64_t sd1,
        int64_t sd2,
        float eps,
        int32_t n_iter) {
    constexpr int comb_offset = 2*DSV4_HC;

    ggml_cuda_pdl_lc();
    const int64_t it = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;

    if (it >= n_tokens) {
        return;
    }

    ggml_cuda_pdl_sync();

    const float scale_comb = scale[2*ss0];
    float comb[DSV4_HC*DSV4_HC];

    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        float max = -INFINITY;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            const float v = mixes[(comb_offset + idx)*sm0 + it*sm1] * scale_comb + base[(comb_offset + idx)*sb0];
            comb[idx] = v;
            max = fmaxf(max, v);
        }

        float sum = 0.0f;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            const float v = expf(comb[idx] - max);
            comb[idx] = v;
            sum += v;
        }

        const float inv_sum = 1.0f / sum;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            comb[idx] = comb[idx] * inv_sum + eps;
        }
    }

    dsv4_hc_comb_norm_cols(comb, eps);
    for (int32_t i = 1; i < n_iter; ++i) {
        dsv4_hc_comb_norm_rows(comb, eps);
        dsv4_hc_comb_norm_cols(comb, eps);
    }

    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            dst[idst*sd0 + isrc*sd1 + it*sd2] = comb[idx];
        }
    }
}

// affine: weights = w_scale_out*sigmoid(weights*w_scale_in + w_base) + w_bias_out, the fused MUL -> ADD -> SIGMOID -> SCALE chain
template <bool gated, bool affine, typename T>
static __global__ void dsv4_hc_pre(
        const T * x,
        const T * weights,
        T * dst,
        int64_t n_embd,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx0,
        int64_t sx1,
        int64_t sx2,
        int64_t sw0,
        int64_t sw1,
        int64_t sw2,
        int64_t sd0,
        int64_t sd1,
        float   scale,
        const float * w_scale_in,
        const float * w_base,
        float w_scale_out,
        float w_bias_out) {
    ggml_cuda_pdl_lc();
    const int64_t ir = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t nr = n_embd * n_tokens;

    if (ir >= nr) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t i0 = ir % n_embd;
    const int64_t it = ir / n_embd;

    float sum = 0.0f;
    for (int64_t ih = 0; ih < hc; ++ih) {
        const float xv = ggml_cuda_cast<float>(x[i0*sx0 + ih*sx1 + it*sx2]);
        float wv;
        if constexpr (gated) {
            wv = 1.0f / (1.0f + expf(-ggml_cuda_cast<float>(weights[i0*sw0 + ih*sw1 + it*sw2])));
        } else if constexpr (affine) {
            const float v = ggml_cuda_cast<float>(weights[ih*sw0 + it*sw1]) * w_scale_in[0] + w_base[ih];
            wv = w_scale_out / (1.0f + expf(-v)) + w_bias_out;
        } else {
            wv = ggml_cuda_cast<float>(weights[ih*sw0 + it*sw1]);
        }
        sum += xv * wv;
    }

    dst[i0*sd0 + it*sd1] = ggml_cuda_cast<T>(scale * sum);
}

// Vectorized float4 2D-grid fast path for dsv4_hc_pre (Patch 0037):
// Zero 64-bit integer div/mod, 128-bit coalesced LDG.E.128/STG.E.128, fast __expf().
template <bool gated>
static __global__ void dsv4_hc_pre_f32_vec4(
        const float4 * __restrict__ x,
        const float  * __restrict__ weights,
        float4       * __restrict__ dst,
        int64_t n_embd4,
        int64_t hc,
        int64_t sx1_4,
        int64_t sx2_4,
        int64_t sw0,
        int64_t sw1,
        int64_t sw2,
        int64_t sd1_4,
        float   scale) {
    ggml_cuda_pdl_lc();
    const int64_t i4 = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t it = (int64_t) blockIdx.y;
    if (i4 >= n_embd4) {
        return;
    }
    ggml_cuda_pdl_sync();

    float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float4 * x_it = x + it * sx2_4 + i4;
    if constexpr (gated) {
        const float4 * w4 = (const float4 *) weights;
        const int64_t sw1_4 = sw1 >> 2;
        const int64_t sw2_4 = sw2 >> 2;
        const float4 * w_it = w4 + it * sw2_4 + i4;
        for (int64_t ih = 0; ih < hc; ++ih) {
            const float4 xv = x_it[ih * sx1_4];
            const float4 wv = w_it[ih * sw1_4];
            sum.x += xv.x / (1.0f + __expf(-wv.x));
            sum.y += xv.y / (1.0f + __expf(-wv.y));
            sum.z += xv.z / (1.0f + __expf(-wv.z));
            sum.w += xv.w / (1.0f + __expf(-wv.w));
        }
    } else {
        const float * w_it = weights + it * sw1;
        for (int64_t ih = 0; ih < hc; ++ih) {
            const float4 xv = x_it[ih * sx1_4];
            const float  wv = w_it[ih * sw0];
            sum.x = fmaf(xv.x, wv, sum.x);
            sum.y = fmaf(xv.y, wv, sum.y);
            sum.z = fmaf(xv.z, wv, sum.z);
            sum.w = fmaf(xv.w, wv, sum.w);
        }
    }
    sum.x *= scale;
    sum.y *= scale;
    sum.z *= scale;
    sum.w *= scale;
    dst[it * sd1_4 + i4] = sum;
}

// Patch 0052 (Wave 6B-1): Fused dsv4_hc_pre (gated) + direct MMQ_FEW Q8_1 (D4) cache write!
// Grid = (n_embd / 32, 1, 1) (64 CTAs for n_embd=2048), Block = (64, 1, 1) (8 cols x 8 lanes/col).
// Computes mixed [n_embd, n_tokens] in registers, writes F32 dst AND Q8_1 (D4) directly -> kills 80 quantize launches/step!
static __global__ void dsv4_hc_pre_f32_vec4_q8(
        const float4 * __restrict__ x,
        const float4 * __restrict__ weights,
        float4       * __restrict__ dst,
        int4         * __restrict__ dst_q8,
        int64_t n_embd4,
        int64_t hc,
        int     n_tokens,
        int64_t sx1_4,
        int64_t sx2_4,
        int64_t sw1_4,
        int64_t sw2_4,
        int64_t sd1_4,
        float   scale) {
    ggml_cuda_pdl_lc();
    const int tid   = threadIdx.x; // 0..63
    const int g     = tid >> 3;    // 0..7 column in MMQ_FEW group
    const int lane8 = tid & 7;     // 0..7 float4 index within 32-elem sub-block
    const int64_t i4 = (int64_t) blockIdx.x * 8 + lane8;
    ggml_cuda_pdl_sync();

    float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (g < n_tokens && i4 < n_embd4) {
        const float4 * x_it = x + g * sx2_4 + i4;
        const float4 * w_it = weights + g * sw2_4 + i4;
        for (int64_t ih = 0; ih < hc; ++ih) {
            const float4 xv = x_it[ih * sx1_4];
            const float4 wv = w_it[ih * sw1_4];
            sum.x += xv.x / (1.0f + __expf(-wv.x));
            sum.y += xv.y / (1.0f + __expf(-wv.y));
            sum.z += xv.z / (1.0f + __expf(-wv.z));
            sum.w += xv.w / (1.0f + __expf(-wv.w));
        }
        sum.x *= scale;
        sum.y *= scale;
        sum.z *= scale;
        sum.w *= scale;
        dst[g * sd1_4 + i4] = sum;
    }

    float amax = fmaxf(fmaxf(fabsf(sum.x), fabsf(sum.y)), fmaxf(fabsf(sum.z), fabsf(sum.w)));
    amax = warp_reduce_max<8>(amax);
    const float d_inv = amax == 0.0f ? 0.0f : 127.0f / amax;
    char4 q;
    q.x = roundf(sum.x * d_inv);
    q.y = roundf(sum.y * d_inv);
    q.z = roundf(sum.z * d_inv);
    q.w = roundf(sum.w * d_inv);
    const float d = amax == 0.0f ? 0.0f : 1.0f / d_inv;

    const int unit_idx = int(blockIdx.x) >> 3;
    const int s        = int(blockIdx.x) & 7;
    const int k        = lane8 * 4;
    int4 * yg = dst_q8 + int64_t(unit_idx) * MMQ_FEW_Q8_1_INT4;
    ((int *) (yg + (s / 2) * WARP_SIZE + 4 * g + (k % 16) / 4))[2 * (s % 2) + k / 16] = *(const int *) &q;
    if (lane8 == 0) {
        int4 * ds = yg + 4 * WARP_SIZE + 4 * (g / 2) + s / 2;
        ((float *) ds)[2 * (s % 2) + g % 2] = d;
    }
}

// Patch 0052 (Wave 6B-2): 5/6-op fused [SCALE ->] SIGMOID -> SCALE -> DSV4_HC_POST -> RMS_NORM -> MUL(2D w_norm)!
// Grid = (hc, n_tokens), Block = (256, 1, 1). Computes res_hc in registers, writes BOTH res_hc AND rms_norm(res_hc)*w_norm!
template <bool gated>
static __global__ void dsv4_hc_post_rms_norm_mul_f32_vec4(
        const float4 * __restrict__ x,
        const float4 * __restrict__ residual,
        const float  * __restrict__ post,
        const float4 * __restrict__ norm_w,
        float4       * __restrict__ dst_hc,
        float4       * __restrict__ dst_xn,
        int64_t n_embd4,
        int64_t sx1_4,
        int64_t sr1_4,
        int64_t sr2_4,
        int64_t sp0,
        int64_t sp1,
        int64_t sn1_4,
        int64_t sdh1_4,
        int64_t sdh2_4,
        int64_t sdx1_4,
        int64_t sdx2_4,
        float   gate_scale_in,
        float   gate_scale_out,
        float   eps) {
    ggml_cuda_pdl_lc();
    constexpr int BLOCK   = 256;
    constexpr int VPT_MAX = 4; // up to 4096 floats
    const int     tid     = threadIdx.x;
    const int64_t idst    = (int64_t) blockIdx.x;
    const int64_t it      = (int64_t) blockIdx.y;
    ggml_cuda_pdl_sync();

    float p = post[idst * sp0 + it * sp1];
    if constexpr (gated) {
        p = gate_scale_out / (1.0f + __expf(-(gate_scale_in * p)));
    }

    const float4 * x_it  = x        + it * sx1_4;
    const float4 * r_row = residual + it * sr2_4  + idst * sr1_4;
    float4       * d_hc  = dst_hc   + it * sdh2_4 + idst * sdh1_4;

    float4 regs[VPT_MAX];
    float sum_sq = 0.0f;
#pragma unroll
    for (int k = 0; k < VPT_MAX; ++k) {
        const int64_t i4 = tid + k * BLOCK;
        if (i4 < n_embd4) {
            const float4 xv = x_it[i4];
            const float4 rv = r_row[i4];
            const float4 r  = make_float4(
                fmaf(xv.x, p, rv.x),
                fmaf(xv.y, p, rv.y),
                fmaf(xv.z, p, rv.z),
                fmaf(xv.w, p, rv.w));
            d_hc[i4] = r;
            regs[k]  = r;
            sum_sq += r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
        }
    }

    __shared__ float warp_sums[BLOCK / 32];
    const int lane = tid & 31;
    const int warp = tid >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum_sq += __shfl_xor_sync(0xFFFFFFFFu, sum_sq, off);
    }
    if (lane == 0) {
        warp_sums[warp] = sum_sq;
    }
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (BLOCK / 32)) ? warp_sums[lane] : 0.0f;
#pragma unroll
        for (int off = (BLOCK / 64); off > 0; off >>= 1) {
            v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
        }
        if (lane == 0) {
            warp_sums[0] = rsqrtf(v / (float) (n_embd4 * 4) + eps);
        }
    }
    __syncthreads();
    const float rms_scale = warp_sums[0];

    const float4 * nw_row = norm_w + idst * sn1_4;
    float4       * d_xn   = dst_xn + it * sdx2_4 + idst * sdx1_4;
#pragma unroll
    for (int k = 0; k < VPT_MAX; ++k) {
        const int64_t i4 = tid + k * BLOCK;
        if (i4 < n_embd4) {
            const float4 m = nw_row[i4];
            d_xn[i4] = make_float4(
                regs[k].x * rms_scale * m.x,
                regs[k].y * rms_scale * m.y,
                regs[k].z * rms_scale * m.z,
                regs[k].w * rms_scale * m.w);
        }
    }
}

// Vectorized float4 2D-grid fast path for dsv4_hc_post (Patch 0037):
// Loads x (float4) ONCE across all hc streams, computes __expf() ONCE per stream, zero 64-bit div/mod!
template <bool has_comb, bool gated>
static __global__ void dsv4_hc_post_f32_vec4(
        const float4 * __restrict__ x,
        const float4 * __restrict__ residual,
        const float  * __restrict__ post,
        const float  * __restrict__ comb,
        float4       * __restrict__ dst,
        int64_t n_embd4,
        int64_t hc,
        int64_t sx1_4,
        int64_t sr1_4,
        int64_t sr2_4,
        int64_t sp0,
        int64_t sp1,
        int64_t sc0,
        int64_t sc1,
        int64_t sc2,
        int64_t sd1_4,
        int64_t sd2_4,
        float gate_scale_in,
        float gate_scale_out) {
    ggml_cuda_pdl_lc();
    const int64_t i4 = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t it = (int64_t) blockIdx.y;
    if (i4 >= n_embd4) {
        return;
    }
    ggml_cuda_pdl_sync();

    const float4 xv = x[it * sx1_4 + i4];
    const float4 * r_it = residual + it * sr2_4 + i4;
    float4 * d_it = dst + it * sd2_4 + i4;

    if constexpr (has_comb) {
        float4 r_reg[8];
        for (int64_t isrc = 0; isrc < hc; ++isrc) {
            r_reg[isrc] = r_it[isrc * sr1_4];
        }
        for (int64_t idst = 0; idst < hc; ++idst) {
            float p = post[idst * sp0 + it * sp1];
            if constexpr (gated) {
                p = gate_scale_out / (1.0f + __expf(-(gate_scale_in * p)));
            }
            float4 s = make_float4(xv.x * p, xv.y * p, xv.z * p, xv.w * p);
            for (int64_t isrc = 0; isrc < hc; ++isrc) {
                const float c = comb[idst * sc0 + isrc * sc1 + it * sc2];
                s.x = fmaf(r_reg[isrc].x, c, s.x);
                s.y = fmaf(r_reg[isrc].y, c, s.y);
                s.z = fmaf(r_reg[isrc].z, c, s.z);
                s.w = fmaf(r_reg[isrc].w, c, s.w);
            }
            d_it[idst * sd1_4] = s;
        }
    } else {
        for (int64_t idst = 0; idst < hc; ++idst) {
            float p = post[idst * sp0 + it * sp1];
            if constexpr (gated) {
                p = gate_scale_out / (1.0f + __expf(-(gate_scale_in * p)));
            }
            const float4 rv = r_it[idst * sr1_4];
            d_it[idst * sd1_4] = make_float4(
                    fmaf(xv.x, p, rv.x),
                    fmaf(xv.y, p, rv.y),
                    fmaf(xv.z, p, rv.z),
                    fmaf(xv.w, p, rv.w));
        }
    }
}

// gated: post = gate_scale_out*sigmoid(gate_scale_in*post), the fused SCALE -> SIGMOID -> SCALE chain of qwen4exp
template <bool has_comb, bool gated, typename T>
static __global__ void dsv4_hc_post(
        const T * x,
        const T * residual,
        const T * post,
        const T * comb,
        T * dst,
        int64_t n_embd,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx0,
        int64_t sx1,
        int64_t sr0,
        int64_t sr1,
        int64_t sr2,
        int64_t sp0,
        int64_t sp1,
        int64_t sc0,
        int64_t sc1,
        int64_t sc2,
        int64_t sd0,
        int64_t sd1,
        int64_t sd2,
        float gate_scale_in,
        float gate_scale_out) {
    ggml_cuda_pdl_lc();
    const int64_t ir = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t nr = n_embd * hc * n_tokens;

    if (ir >= nr) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t i0   = ir % n_embd;
    const int64_t idst = (ir / n_embd) % hc;
    const int64_t it   = ir / (n_embd * hc);

    float p = ggml_cuda_cast<float>(post[idst*sp0 + it*sp1]);
    if constexpr (gated) {
        p = gate_scale_out * (1.0f / (1.0f + expf(-(gate_scale_in * p))));
    }

    float sum = ggml_cuda_cast<float>(x[i0*sx0 + it*sx1]) * p;
    if constexpr (has_comb) {
        for (int64_t isrc = 0; isrc < hc; ++isrc) {
            sum += ggml_cuda_cast<float>(residual[i0*sr0 + isrc*sr1 + it*sr2]) * ggml_cuda_cast<float>(comb[idst*sc0 + isrc*sc1 + it*sc2]);
        }
    } else {
        sum += ggml_cuda_cast<float>(residual[i0*sr0 + idst*sr1 + it*sr2]);
    }

    dst[i0*sd0 + idst*sd1 + it*sd2] = ggml_cuda_cast<T>(sum);
}

// fused dst = scale_out*sigmoid(x*scale_in + base) + bias_out
static __global__ void dsv4_hc_weights_f32(
        const float * x,
        const float * scale_in,
        const float * base,
        float * dst,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx1,
        int64_t sd1,
        float scale_out,
        float bias_out) {
    ggml_cuda_pdl_lc();
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= hc * n_tokens) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t ih = i % hc;
    const int64_t it = i / hc;

    const float v = x[ih + it*sx1] * scale_in[0] + base[ih];
    dst[ih + it*sd1] = scale_out / (1.0f + expf(-v)) + bias_out;
}

void ggml_cuda_op_dsv4_hc_weights(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * scale_in,
        const ggml_tensor * base, ggml_tensor * dst) {
    const int64_t hc       = x->ne[0];
    const int64_t n_tokens = x->ne[1];

    const int block_size = 256;
    const int64_t nr = hc * n_tokens;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(dsv4_hc_weights_f32, launch_params,
            (const float *) x->data, (const float *) scale_in->data, (const float *) base->data, (float *) dst->data,
            hc, n_tokens,
            (int64_t) (x->nb[1] / sizeof(float)), (int64_t) (dst->nb[1] / sizeof(float)),
            ggml_get_op_params_f32(dst, 0), ggml_get_op_params_f32(dst, 1));
}

void ggml_cuda_op_dsv4_hc_comb(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * mixes = dst->src[0];
    const ggml_tensor * scale = dst->src[1];
    const ggml_tensor * base  = dst->src[2];

    GGML_ASSERT(mixes->type == GGML_TYPE_F32);
    GGML_ASSERT(scale->type == GGML_TYPE_F32);
    GGML_ASSERT(base->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    constexpr int64_t hc_mix_dim = (2 + DSV4_HC)*DSV4_HC;

    GGML_ASSERT(mixes->ne[0] == hc_mix_dim);
    GGML_ASSERT(dst->ne[0] == DSV4_HC);
    GGML_ASSERT(dst->ne[1] == DSV4_HC);
    GGML_ASSERT(dst->ne[2] == mixes->ne[1]);
    GGML_ASSERT(scale->ne[0] >= 3);
    GGML_ASSERT(base->ne[0] == hc_mix_dim);

    GGML_TENSOR_LOCALS(size_t, nbm, mixes, nb);
    GGML_TENSOR_LOCALS(size_t, nbs, scale, nb);
    GGML_TENSOR_LOCALS(size_t, nbb, base,  nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,   nb);

    const int64_t n_tokens = mixes->ne[1];
    const float eps = ggml_get_op_params_f32(dst, 0);
    const int32_t n_iter = ggml_get_op_params_i32(dst, 1);

    const int block_size = 256;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((n_tokens + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(dsv4_hc_comb_f32, launch_params,
            (const float *) mixes->data, (const float *) scale->data, (const float *) base->data, (float *) dst->data,
            n_tokens,
            nbm0 / sizeof(float), nbm1 / sizeof(float),
            nbs0 / sizeof(float),
            nbb0 / sizeof(float),
            nbd0 / sizeof(float), nbd1 / sizeof(float), nbd2 / sizeof(float),
            eps, n_iter);
}

template <typename T>
static void dsv4_hc_pre_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * weights_scale) {
    const ggml_tensor * x = dst->src[0];

    // when fused, read the raw weights from before the MUL -> ADD -> SIGMOID -> SCALE chain
    const bool          affine  = weights_scale != nullptr;
    const ggml_tensor * add     = affine ? weights_scale->src[0]->src[0] : nullptr;
    const ggml_tensor * mul     = affine ? add->src[0] : nullptr;
    const ggml_tensor * weights = affine ? mul->src[0] : dst->src[1];

    GGML_ASSERT(x->type == dst->type);
    GGML_ASSERT(weights->type == dst->type);

    GGML_TENSOR_LOCALS(size_t, nbx, x,       nb);
    GGML_TENSOR_LOCALS(size_t, nbw, weights, nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,     nb);

    const int64_t n_embd   = x->ne[0];
    const int64_t hc       = x->ne[1];
    const int64_t n_tokens = x->ne[2];

    const float scale = ggml_get_op_params_f32(dst, 0);
    const bool  gated = ggml_get_op_params_i32(dst, 1) != 0;

    const int block_size = 256;
    const int64_t sx0 = nbx0 / sizeof(T);
    const int64_t sx1 = nbx1 / sizeof(T);
    const int64_t sx2 = nbx2 / sizeof(T);
    const int64_t sw0 = nbw0 / sizeof(T);
    const int64_t sw1 = nbw1 / sizeof(T);
    const int64_t sw2 = nbw2 / sizeof(T);
    const int64_t sd0 = nbd0 / sizeof(T);
    const int64_t sd1 = nbd1 / sizeof(T);

    if constexpr (std::is_same_v<T, float>) {
        const bool aligned_vec4 = !affine && (n_embd % 4 == 0) && (n_tokens <= 65535) &&
            sx0 == 1 && sd0 == 1 && (sx1 % 4 == 0) && (sx2 % 4 == 0) && (sd1 % 4 == 0) &&
            (((uintptr_t) x->data & 15) == 0) && (((uintptr_t) dst->data & 15) == 0) &&
            (!gated || (sw0 == 1 && (sw1 % 4 == 0) && (sw2 % 4 == 0) && (((uintptr_t) weights->data & 15) == 0)));
        if (aligned_vec4) {
            // Patch 0052 (Wave 6B-1): Direct Q8_1 (D4) pre-quantization into mmq_few cache (kills 80 quantize launches/step!)
            static const bool hc_pre_q8_en = []() {
                const char * e = getenv("GGML_CUDA_HC_PRE_Q8");
                return !e || e[0] == '\0' || atoi(e) != 0;
            }();
            if (hc_pre_q8_en && gated && ctx.curr_stream_no == 0 && (n_embd % 256) == 0 &&
                n_tokens >= 2 && n_tokens <= 8 && dst->ne[2] == 1 && dst->ne[3] == 1) {
                if (int4 * dst_q8 = ggml_cuda_mmq_few_alloc_prequant_d4_slot(ctx.device, dst, ctx.stream())) {
                    const dim3 block_dims(64, 1, 1);
                    const dim3 grid_dims((unsigned) (n_embd / 32), 1, 1);
                    const ggml_cuda_kernel_launch_params lp(grid_dims, block_dims, 0, ctx.stream());
                    ggml_cuda_kernel_launch(dsv4_hc_pre_f32_vec4_q8, lp,
                            (const float4 *) x->data, (const float4 *) weights->data, (float4 *) dst->data, dst_q8,
                            n_embd >> 2, hc, (int) n_tokens, sx1 >> 2, sx2 >> 2, sw1 >> 2, sw2 >> 2, sd1 >> 2, scale);
                    return;
                }
            }
            const int64_t n_embd4 = n_embd >> 2;
            const dim3 block_dims(block_size, 1, 1);
            const dim3 grid_dims((n_embd4 + block_size - 1) / block_size, n_tokens, 1);
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());
            auto kernel = gated ? dsv4_hc_pre_f32_vec4<true> : dsv4_hc_pre_f32_vec4<false>;
            ggml_cuda_kernel_launch(kernel, launch_params,
                    (const float4 *) x->data, (const float *) weights->data, (float4 *) dst->data,
                    n_embd4, hc, sx1 >> 2, sx2 >> 2, sw0, sw1, sw2, sd1 >> 2, scale);
            return;
        }
    }

    const int64_t nr = n_embd * n_tokens;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    GGML_ASSERT(!(gated && affine));

    auto kernel = gated ? dsv4_hc_pre<true, false, T> : (affine ? dsv4_hc_pre<false, true, T> : dsv4_hc_pre<false, false, T>);
    ggml_cuda_kernel_launch(kernel, launch_params,
            (const T *) x->data, (const T *) weights->data, (T *) dst->data,
            n_embd, hc, n_tokens,
            nbx0 / sizeof(T), nbx1 / sizeof(T), nbx2 / sizeof(T),
            nbw0 / sizeof(T), nbw1 / sizeof(T), nbw2 / sizeof(T),
            nbd0 / sizeof(T), nbd1 / sizeof(T),
            scale,
            affine ? (const float *) mul->src[1]->data : nullptr, affine ? (const float *) add->src[1]->data : nullptr,
            affine ? ggml_get_op_params_f32(weights_scale, 0) : 1.0f, affine ? ggml_get_op_params_f32(weights_scale, 1) : 0.0f);
}

// Patch 0049: Fused DSV4_HC_PRE -> RMS_NORM -> MUL(norm_weight) in registers (1 CTA per token, 256 threads, VPT <= 4 -> n_embd <= 4096)
template <bool gated>
static __global__ void dsv4_hc_pre_rms_norm_mul_f32_vec4(
        const float4 * __restrict__ x,
        const float  * __restrict__ weights,
        const float4 * __restrict__ norm_w,
        float4       * __restrict__ dst,
        int64_t n_embd4,
        int64_t hc,
        int64_t sx1_4,
        int64_t sx2_4,
        int64_t sw0,
        int64_t sw1,
        int64_t sw2,
        int64_t sd1_4,
        float   hc_scale,
        float   eps) {
    ggml_cuda_pdl_lc();
    const int tid = threadIdx.x; // 0..255
    const int64_t it = (int64_t) blockIdx.x;
    ggml_cuda_pdl_sync();

    constexpr int BLOCK = 256;
    constexpr int VPT_MAX = 4; // covers n_embd4 <= 1024 (n_embd <= 4096)
    float4 xs[VPT_MAX];
    float sum_sq = 0.0f;

    const float4 * x_it = x + it * sx2_4;
#pragma unroll
    for (int k = 0; k < VPT_MAX; ++k) {
        const int64_t i4 = tid + k * BLOCK;
        if (i4 < n_embd4) {
            float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const float4 * x_ptr = x_it + i4;
            if constexpr (gated) {
                const float4 * w_it = ((const float4 *) weights) + it * (sw2 >> 2) + i4;
                const int64_t sw1_4 = sw1 >> 2;
                for (int64_t ih = 0; ih < hc; ++ih) {
                    const float4 xv = x_ptr[ih * sx1_4];
                    const float4 wv = w_it[ih * sw1_4];
                    s.x += xv.x / (1.0f + __expf(-wv.x));
                    s.y += xv.y / (1.0f + __expf(-wv.y));
                    s.z += xv.z / (1.0f + __expf(-wv.z));
                    s.w += xv.w / (1.0f + __expf(-wv.w));
                }
            } else {
                const float * w_it = weights + it * sw1;
                for (int64_t ih = 0; ih < hc; ++ih) {
                    const float4 xv = x_ptr[ih * sx1_4];
                    const float  wv = w_it[ih * sw0];
                    s.x = fmaf(xv.x, wv, s.x);
                    s.y = fmaf(xv.y, wv, s.y);
                    s.z = fmaf(xv.z, wv, s.z);
                    s.w = fmaf(xv.w, wv, s.w);
                }
            }
            s.x *= hc_scale;
            s.y *= hc_scale;
            s.z *= hc_scale;
            s.w *= hc_scale;
            xs[k] = s;
            sum_sq += s.x*s.x + s.y*s.y + s.z*s.z + s.w*s.w;
        }
    }

    // Block-wide sum reduction (8 warps)
    __shared__ float warp_sums[BLOCK / 32];
    const int lane = tid & 31;
    const int warp = tid >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum_sq += __shfl_xor_sync(0xFFFFFFFFu, sum_sq, off);
    }
    if (lane == 0) {
        warp_sums[warp] = sum_sq;
    }
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (BLOCK / 32)) ? warp_sums[lane] : 0.0f;
#pragma unroll
        for (int off = (BLOCK / 64); off > 0; off >>= 1) {
            v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
        }
        if (lane == 0) {
            warp_sums[0] = rsqrtf(v / (float) (n_embd4 * 4) + eps);
        }
    }
    __syncthreads();
    const float rms_scale = warp_sums[0];

    float4 * dst_it = dst + it * sd1_4;
#pragma unroll
    for (int k = 0; k < VPT_MAX; ++k) {
        const int64_t i4 = tid + k * BLOCK;
        if (i4 < n_embd4) {
            const float4 m = norm_w[i4];
            dst_it[i4] = make_float4(
                xs[k].x * rms_scale * m.x,
                xs[k].y * rms_scale * m.y,
                xs[k].z * rms_scale * m.z,
                xs[k].w * rms_scale * m.w);
        }
    }
}

void ggml_cuda_op_dsv4_hc_pre_rms_norm_mul(ggml_backend_cuda_context & ctx,
        const ggml_tensor * hc_pre, const ggml_tensor * rms_norm, ggml_tensor * mul_dst) {
    const ggml_tensor * x       = hc_pre->src[0];
    const ggml_tensor * weights = hc_pre->src[1];
    const ggml_tensor * norm_w  = (mul_dst->src[0] == rms_norm) ? mul_dst->src[1] : mul_dst->src[0];

    const int64_t n_embd   = x->ne[0];
    const int64_t hc       = x->ne[1];
    const int64_t n_tokens = x->ne[2];

    const float hc_scale = ggml_get_op_params_f32(hc_pre, 0);
    const bool  gated    = ggml_get_op_params_i32(hc_pre, 1) != 0;
    const float eps      = ggml_get_op_params_f32(rms_norm, 0);

    const int64_t sx1 = x->nb[1] / sizeof(float);
    const int64_t sx2 = x->nb[2] / sizeof(float);
    const int64_t sw0 = weights->nb[0] / sizeof(float);
    const int64_t sw1 = weights->nb[1] / sizeof(float);
    const int64_t sw2 = weights->nb[2] / sizeof(float);
    const int64_t sd1 = mul_dst->nb[1] / sizeof(float);

    const dim3 block_dims(256, 1, 1);
    const dim3 grid_dims((unsigned) n_tokens, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params(grid_dims, block_dims, 0, ctx.stream());
    auto kernel = gated ? dsv4_hc_pre_rms_norm_mul_f32_vec4<true> : dsv4_hc_pre_rms_norm_mul_f32_vec4<false>;
    ggml_cuda_kernel_launch(kernel, launch_params,
            (const float4 *) x->data, (const float *) weights->data,
            (const float4 *) norm_w->data, (float4 *) mul_dst->data,
            n_embd >> 2, hc, sx1 >> 2, sx2 >> 2, sw0, sw1, sw2, sd1 >> 2,
            hc_scale, eps);
}

void ggml_cuda_op_dsv4_hc_pre(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * weights_scale) {
    // the fused weights chain is F32 only
    GGML_ASSERT(weights_scale == nullptr || dst->type == GGML_TYPE_F32);
    switch (dst->type) {
        case GGML_TYPE_F32:
            dsv4_hc_pre_cuda<float>(ctx, dst, weights_scale);
            break;
        case GGML_TYPE_BF16:
            dsv4_hc_pre_cuda<nv_bfloat16>(ctx, dst, nullptr);
            break;
        default:
            GGML_ABORT("unsupported type: %s", ggml_type_name(dst->type));
    }
}

template <typename T>
static void dsv4_hc_post_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate_scale_in, const ggml_tensor * gate_scale_out) {
    const ggml_tensor * x        = dst->src[0];
    const ggml_tensor * residual = dst->src[1];
    const ggml_tensor * comb     = dst->src[3];

    // when fused, read the raw post weights from before the [SCALE ->] SIGMOID -> SCALE chain
    const bool          gated = gate_scale_out != nullptr;
    const ggml_tensor * post  = gated
        ? (gate_scale_in != nullptr ? gate_scale_in->src[0] : gate_scale_out->src[0]->src[0])
        : dst->src[2];

    const float gate_in  = (gated && gate_scale_in != nullptr) ? ggml_get_op_params_f32(gate_scale_in,  0) : 1.0f;
    const float gate_out = gated ? ggml_get_op_params_f32(gate_scale_out, 0) : 1.0f;

    GGML_ASSERT(x->type == dst->type);
    GGML_ASSERT(residual->type == dst->type);
    GGML_ASSERT(post->type == dst->type);
    GGML_ASSERT(comb == nullptr || comb->type == dst->type);

    GGML_TENSOR_LOCALS(size_t, nbx, x,        nb);
    GGML_TENSOR_LOCALS(size_t, nbr, residual, nb);
    GGML_TENSOR_LOCALS(size_t, nbp, post,     nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,      nb);

    const size_t nbc0 = comb ? comb->nb[0] : 0;
    const size_t nbc1 = comb ? comb->nb[1] : 0;
    const size_t nbc2 = comb ? comb->nb[2] : 0;

    const int64_t n_embd   = x->ne[0];
    const int64_t n_tokens = x->ne[1];
    const int64_t hc       = residual->ne[1];

    const int block_size = 256;
    const int64_t sx0 = nbx0 / sizeof(T), sx1 = nbx1 / sizeof(T);
    const int64_t sr0 = nbr0 / sizeof(T), sr1 = nbr1 / sizeof(T), sr2 = nbr2 / sizeof(T);
    const int64_t sp0 = nbp0 / sizeof(T), sp1 = nbp1 / sizeof(T);
    const int64_t sc0 = nbc0 / sizeof(T), sc1 = nbc1 / sizeof(T), sc2 = nbc2 / sizeof(T);
    const int64_t sd0 = nbd0 / sizeof(T), sd1 = nbd1 / sizeof(T), sd2 = nbd2 / sizeof(T);

    if constexpr (std::is_same_v<T, float>) {
        const bool aligned_vec4 = !affine && (n_embd % 4 == 0) && (n_tokens <= 65535) && (hc <= 8) &&
            sx0 == 1 && sr0 == 1 && sd0 == 1 &&
            (sx1 % 4 == 0) && (sr1 % 4 == 0) && (sr2 % 4 == 0) && (sd1 % 4 == 0) && (sd2 % 4 == 0) &&
            (((uintptr_t) x->data & 15) == 0) && (((uintptr_t) residual->data & 15) == 0) && (((uintptr_t) dst->data & 15) == 0);
        if (aligned_vec4) {
            const int64_t n_embd4 = n_embd >> 2;
            const dim3 block_dims(block_size, 1, 1);
            const dim3 grid_dims((n_embd4 + block_size - 1) / block_size, n_tokens, 1);
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());
            auto kernel = comb ? (gated ? dsv4_hc_post_f32_vec4<true,  true> : dsv4_hc_post_f32_vec4<true,  false>)
                               : (gated ? dsv4_hc_post_f32_vec4<false, true> : dsv4_hc_post_f32_vec4<false, false>);
            ggml_cuda_kernel_launch(kernel, launch_params,
                    (const float4 *) x->data, (const float4 *) residual->data,
                    (const float *) post->data, comb ? (const float *) comb->data : nullptr, (float4 *) dst->data,
                    n_embd4, hc, sx1 >> 2, sr1 >> 2, sr2 >> 2, sp0, sp1, sc0, sc1, sc2, sd1 >> 2, sd2 >> 2,
                    gate_in, gate_out);
            return;
        }
    }

    const int64_t nr = n_embd * hc * n_tokens;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    auto kernel = comb ? (gated ? dsv4_hc_post<true,  true, T> : dsv4_hc_post<true,  false, T>)
                       : (gated ? dsv4_hc_post<false, true, T> : dsv4_hc_post<false, false, T>);
    ggml_cuda_kernel_launch(kernel, launch_params,
            (const T *) x->data, (const T *) residual->data,
            (const T *) post->data, comb ? (const T *) comb->data : nullptr, (T *) dst->data,
            n_embd, hc, n_tokens,
            sx0, sx1,
            sr0, sr1, sr2,
            sp0, sp1,
            sc0, sc1, sc2,
            sd0, sd1, sd2,
            gate_in, gate_out);
}

void ggml_cuda_op_dsv4_hc_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate_scale_in, const ggml_tensor * gate_scale_out) {
    switch (dst->type) {
        case GGML_TYPE_F32:
            dsv4_hc_post_cuda<float>(ctx, dst, gate_scale_in, gate_scale_out);
            break;
        case GGML_TYPE_BF16:
            dsv4_hc_post_cuda<nv_bfloat16>(ctx, dst, gate_scale_in, gate_scale_out);
            break;
        default:
            GGML_ABORT("unsupported type: %s", ggml_type_name(dst->type));
    }
}

void ggml_cuda_op_dsv4_hc_post_rms_norm_mul(ggml_backend_cuda_context & ctx,
        ggml_tensor * hc_post, const ggml_tensor * rms_norm, ggml_tensor * mul_dst,
        const ggml_tensor * gate_scale_in, const ggml_tensor * gate_scale_out) {
    const ggml_tensor * x        = hc_post->src[0];
    const ggml_tensor * residual = hc_post->src[1];
    const ggml_tensor * post     = gate_scale_in  ? gate_scale_in->src[0] :
                                   gate_scale_out ? gate_scale_out->src[0]->src[0] : hc_post->src[2];
    const ggml_tensor * norm_w   = (mul_dst->src[0] == rms_norm) ? mul_dst->src[1] : mul_dst->src[0];

    const bool  gated = gate_scale_out != nullptr;
    const float gs_in = gate_scale_in  ? ggml_get_op_params_f32(gate_scale_in,  0) : 1.0f;
    const float gs_ou = gate_scale_out ? ggml_get_op_params_f32(gate_scale_out, 0) : 1.0f;
    const float eps   = ggml_get_op_params_f32(rms_norm, 0);

    const int64_t n_embd   = x->ne[0];
    const int64_t hc       = residual->ne[1];
    const int64_t n_tokens = x->ne[1];

    const int64_t sx1  = x->nb[1]        / sizeof(float);
    const int64_t sr1  = residual->nb[1] / sizeof(float);
    const int64_t sr2  = residual->nb[2] / sizeof(float);
    const int64_t sp0  = post->nb[0]     / sizeof(float);
    const int64_t sp1  = post->nb[1]     / sizeof(float);
    const int64_t sn1  = norm_w->nb[1]   / sizeof(float);
    const int64_t sdh1 = hc_post->nb[1]  / sizeof(float);
    const int64_t sdh2 = hc_post->nb[2]  / sizeof(float);
    const int64_t sdx1 = mul_dst->nb[1]  / sizeof(float);
    const int64_t sdx2 = mul_dst->nb[2]  / sizeof(float);

    const dim3 block_dims(256, 1, 1);
    const dim3 grid_dims((unsigned) hc, (unsigned) n_tokens, 1);
    const ggml_cuda_kernel_launch_params lp(grid_dims, block_dims, 0, ctx.stream());
    auto kernel = gated ? dsv4_hc_post_rms_norm_mul_f32_vec4<true> : dsv4_hc_post_rms_norm_mul_f32_vec4<false>;
    ggml_cuda_kernel_launch(kernel, lp,
            (const float4 *) x->data, (const float4 *) residual->data, (const float *) post->data,
            (const float4 *) norm_w->data, (float4 *) hc_post->data, (float4 *) mul_dst->data,
            n_embd >> 2, sx1 >> 2, sr1 >> 2, sr2 >> 2, sp0, sp1,
            (norm_w->ne[1] > 1) ? (sn1 >> 2) : 0, sdh1 >> 2, sdh2 >> 2, sdx1 >> 2, sdx2 >> 2,
            gs_in, gs_ou, eps);
}
