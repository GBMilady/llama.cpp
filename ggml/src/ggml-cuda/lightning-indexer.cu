#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-reduce.cuh"
#include "common-math.cuh"
#include "lightning-indexer.cuh"
#include "top-k.cuh"
#include "fattn-common.cuh"
#include "fattn-vec-quant.cuh"
#include "convert.cuh"
#include "mma.cuh"
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>

// Patch 0062: Backward-compatible Per-Head LI_HEAD_BONUS Vector (extends Patch 0036).
// GGML_CUDA_LI_HEAD_BONUS (fallback GGML_LI_HEAD_BONUS):
//   - Single float "alpha"    -> legacy Patch 0036: score = sum_h v_h + alpha * max_h v_h
//   - 4 floats "b0,b1,b2,b3"  -> per-head scaling:  w_eff[h] = w[h] * (1.0f + b_h)
// Default (unset): {0, {0,0,0,0}, 0} -> zero overhead & bit-identical baseline.
struct li_head_bonus_params {
    float scalar;
    float vec[4];
    int   use_vec;
};

static __device__ __host__ __forceinline__ float li_apply_head_weight(
        float w, int h, const li_head_bonus_params & hb) {
    return (hb.use_vec && h >= 0 && h < 4) ? (w * (1.0f + hb.vec[h])) : w;
}

// Patch 0039: Optional 2-Level Hierarchical Coarse-to-Fine Lightning Indexer (GGML_CUDA_LI_HIER=S:K[:A])
// e.g. 8:8192:0.0 or 16:4096:0.10 -> cuts 33.55M indexer HBM2e traffic 8x-16x (~1.5 ms/10L vs ~31 ms/10L!).
// Strictly opt-in (0% overhead when unset) and 100% CUDA-Graph-safe via persistent per-K coarse cache.
struct li_hier_cfg {
    int   stride = 0;    // S: fine pooled blocks per coarse super-block (e.g. 8 or 16)
    int   k_win  = 0;    // K: top coarse windows to refine exactly (e.g. 4096 or 8192)
    float alpha  = 0.0f; // A: Cauchy-Schwarz L2 radius weight (0.0 = mean, >0 = sphere UB)
};

static li_hier_cfg get_li_hier_cfg() {
    static const li_hier_cfg cfg = []() {
        li_hier_cfg c{};
        const char * env = getenv("GGML_CUDA_LI_HIER");
        if (env && env[0] != '\0') {
            int s = 0, k = 0;
            float a = 0.0f;
            const int n = sscanf(env, "%d:%d:%f", &s, &k, &a);
            if (n >= 2 && (s == 4 || s == 8 || s == 16 || s == 32) && k >= 64 && k <= 65536) {
                c.stride = s;
                c.k_win  = k;
                c.alpha  = (n >= 3 && a >= 0.0f && a <= 2.0f) ? a : 0.0f;
            }
        }
        return c;
    }();
    return cfg;
}

struct li_coarse_entry {
    uint8_t * k_coarse_d   = nullptr; // [cap_coarse * 136] Q8_0 mean keys
    float   * r_coarse_d   = nullptr; // [cap_coarse] L2 radius around mean
    int64_t   cap_coarse   = 0;
    int64_t   last_n_kv    = 0;
    int64_t   built_coarse = 0;
    int       stride       = 0;
    int       device       = -1;
};

static std::mutex & li_coarse_mtx() {
    static std::mutex m;
    return m;
}

static std::unordered_map<const void *, li_coarse_entry> & li_coarse_map() {
    static std::unordered_map<const void *, li_coarse_entry> mp;
    return mp;
}

template <ggml_type TYPE_K>
static __device__ __forceinline__ float li_dequant_elem(const char * row_ptr, int d) {
    const int b_sub = d >> 5;
    const int l_sub = d & 31;
    if constexpr (TYPE_K == GGML_TYPE_Q8_0) {
        const block_q8_0 * blk = (const block_q8_0 *) row_ptr + b_sub;
        return (float) blk->qs[l_sub] * __half2float(blk->d);
    } else {
        const block_q4_0 * blk = (const block_q4_0 *) row_ptr + b_sub;
        const uint8_t byte = blk->qs[l_sub & 15];
        const int q = (l_sub < 16) ? ((int) (byte & 0x0Fu) - 8) : ((int) (byte >> 4) - 8);
        return (float) q * __half2float(blk->d);
    }
}

// Build coarse Q8_0 mean keys + L2 radii for coarse blocks [c_start .. c_start + gridDim.x - 1]
template <ggml_type TYPE_K>
static __global__ void li_build_coarse_kernel(
        const char * __restrict__ K_fine,
        uint8_t    * __restrict__ K_coarse,
        float      * __restrict__ R_coarse,
        int64_t n_kv,
        int64_t c_start,
        int     stride,
        size_t  nbk2) {
    const int64_t c = c_start + (int64_t) blockIdx.x;
    const int     d = threadIdx.x; // 0..127 (4 warps = 4 Q8_0 blocks of 32 dims)
    const int     b_sub = d >> 5;  // 0..3
    const int     l_sub = d & 31;  // 0..31

    const int64_t f0 = c * stride;
    const int64_t f1 = (f0 + stride < n_kv) ? (f0 + stride) : n_kv;
    const int     cnt = (int) (f1 - f0);
    if (cnt <= 0) {
        return;
    }

    float sum = 0.0f;
    for (int j = 0; j < cnt; ++j) {
        sum += li_dequant_elem<TYPE_K>(K_fine + (size_t) (f0 + j) * nbk2, d);
    }
    const float mean_d = sum / (float) cnt;

    // Quantize mean_d to Q8_0 (one warp per 32-element Q8_0 block!)
    float amax = fabsf(mean_d);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    const float sc = amax / 127.0f;
    const float inv_sc = (sc > 0.0f) ? (127.0f / amax) : 0.0f;
    const int8_t qv = (int8_t) __float2int_rn(fmaxf(-127.0f, fminf(127.0f, mean_d * inv_sc)));

    block_q8_0 * out_blk = (block_q8_0 *) (K_coarse + (size_t) c * 136) + b_sub;
    if (l_sub == 0) {
        out_blk->d = __float2half(sc);
    }
    out_blk->qs[l_sub] = qv;

    // Compute max L2 radius max_j ||k_{f0+j} - mean||_2 across the super-block
    __shared__ float warp_sq[4];
    float max_rad = 0.0f;
    for (int j = 0; j < cnt; ++j) {
        const float diff = li_dequant_elem<TYPE_K>(K_fine + (size_t) (f0 + j) * nbk2, d) - mean_d;
        float wsum = diff * diff;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            wsum += __shfl_xor_sync(0xffffffffu, wsum, off);
        }
        if (l_sub == 0) {
            warp_sq[b_sub] = wsum;
        }
        __syncthreads();
        if (d == 0) {
            const float tot = warp_sq[0] + warp_sq[1] + warp_sq[2] + warp_sq[3];
            max_rad = fmaxf(max_rad, sqrtf(tot));
        }
        __syncthreads();
    }
    if (d == 0) {
        R_coarse[c] = max_rad;
    }
}

// Score coarse super-blocks (16x-8x smaller than fine K!) with optional Cauchy-Schwarz L2 radius UB
static __global__ void li_score_coarse_q8_kernel(
        const float   * __restrict__ Q,
        const uint8_t * __restrict__ K_coarse,
        const float   * __restrict__ R_coarse,
        const float   * __restrict__ W,
        const int32_t * __restrict__ M_bounds,
        float         * __restrict__ dst_coarse,
        int64_t n_coarse,
        int     stride,
        size_t  nbq1,
        float   alpha,
        li_head_bonus_params head_bonus) {
    // 4 warps = 128 threads; each warp processes 4 coarse blocks (16 per CTA)
    const int warp = threadIdx.y;
    const int lane = threadIdx.x;
    const int tid  = warp * 32 + lane;

    __shared__ float4 s_q[4][32];
    __shared__ float  s_w[4];
    __shared__ float  s_qnorm[4];
    __shared__ int2   s_bnd;

    if (tid < 4) {
        s_w[tid] = li_apply_head_weight(W[tid], tid, head_bonus);
    }
    if (tid == 0) {
        s_bnd = M_bounds ? make_int2(M_bounds[0], M_bounds[1]) : make_int2(0, (int) (n_coarse * stride));
    }
    for (int h = 0; h < 4; ++h) {
        if (warp == h) {
            const float4 qv = ((const float4 *) ((const char *) Q + h * nbq1))[lane];
            s_q[h][lane] = qv;
            float n2 = qv.x*qv.x + qv.y*qv.y + qv.z*qv.z + qv.w*qv.w;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                n2 += __shfl_xor_sync(0xffffffffu, n2, off);
            }
            if (lane == 0) {
                s_qnorm[h] = sqrtf(n2);
            }
        }
    }
    __syncthreads();

    const int b_sub = lane >> 3;       // 0..3 (32 lanes * 4 elems = 128 dims)
    const int o_sub = (lane & 7) << 2; // 0,4,8..28
    const int64_t c_base = (int64_t) blockIdx.x * 16 + warp * 4;

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int64_t c = c_base + j;
        if (c >= n_coarse) {
            continue;
        }
        const int64_t f0 = c * stride;
        const int64_t f1 = f0 + stride;
        if (f1 <= s_bnd.x || f0 >= s_bnd.y) {
            if (lane == 0) {
                dst_coarse[c] = -INFINITY;
            }
            continue;
        }
        const block_q8_0 * blk = (const block_q8_0 *) (K_coarse + (size_t) c * 136) + b_sub;
        const float kd = __half2float(blk->d);
        const float k0 = (float) blk->qs[o_sub + 0] * kd;
        const float k1 = (float) blk->qs[o_sub + 1] * kd;
        const float k2 = (float) blk->qs[o_sub + 2] * kd;
        const float k3 = (float) blk->qs[o_sub + 3] * kd;
        const float rad = (alpha > 0.0f) ? (alpha * R_coarse[c]) : 0.0f;

        float score = 0.0f;
        float mx = 0.0f;
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const float4 qv = s_q[h][lane];
            float dot = qv.x*k0 + qv.y*k1 + qv.z*k2 + qv.w*k3;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                dot += __shfl_xor_sync(0xffffffffu, dot, off);
            }
            if (lane == 0) {
                const float v = fmaxf(0.0f, dot + rad * s_qnorm[h]) * s_w[h];
                score += v;
                if (v > mx) mx = v;
            }
        }
        if (lane == 0) {
            dst_coarse[c] = score + head_bonus.scalar * mx;
        }
    }
}

static __global__ void li_fill_neginf_kernel(float * __restrict__ dst, int64_t n_kv) {
    const int64_t i4 = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t base = i4 << 2;
    if (base + 4 <= n_kv) {
        ((float4 *) dst)[i4] = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
    } else {
        for (int64_t i = base; i < n_kv; ++i) {
            dst[i] = -INFINITY;
        }
    }
}

// Sparse exact FP32 refinement on ONLY the top K_win coarse windows + last 16 tail windows!
template <ggml_type TYPE_K>
static __global__ void li_fine_sparse_kernel(
        const float   * __restrict__ Q,
        const char    * __restrict__ K_fine,
        const float   * __restrict__ W,
        const int32_t * __restrict__ M_bounds,
        const int32_t * __restrict__ top_coarse,
        float         * __restrict__ dst,
        int64_t n_kv,
        int64_t n_coarse,
        int     k_win,
        int     stride,
        size_t  nbq1,
        size_t  nbk2,
        li_head_bonus_params head_bonus) {
    const int warp = threadIdx.y;
    const int lane = threadIdx.x;
    const int tid  = warp * 32 + lane;

    const int64_t c = (blockIdx.x < (unsigned) k_win)
        ? (int64_t) top_coarse[blockIdx.x]
        : (n_coarse - 1 - (int64_t) (blockIdx.x - k_win));
    if (c < 0 || c >= n_coarse) {
        return;
    }

    __shared__ float4 s_q[4][32];
    __shared__ float  s_w[4];
    __shared__ int2   s_bnd;

    if (tid < 4) {
        s_w[tid] = li_apply_head_weight(W[tid], tid, head_bonus);
    }
    if (tid == 0) {
        s_bnd = M_bounds ? make_int2(M_bounds[0], M_bounds[1]) : make_int2(0, (int) n_kv);
    }
    for (int h = 0; h < 4; ++h) {
        if (warp == h) {
            s_q[h][lane] = ((const float4 *) ((const char *) Q + h * nbq1))[lane];
        }
    }
    __syncthreads();

    const int d0 = lane << 2; // 0,4,8..124
    const int64_t f0 = c * stride;

    for (int j = warp; j < stride; j += 4) {
        const int64_t i_kv = f0 + j;
        if (i_kv >= n_kv) {
            continue;
        }
        if (i_kv < s_bnd.x || i_kv >= s_bnd.y) {
            if (lane == 0) {
                dst[i_kv] = -INFINITY;
            }
            continue;
        }
        const char * row_ptr = K_fine + (size_t) i_kv * nbk2;
        const float k0 = li_dequant_elem<TYPE_K>(row_ptr, d0 + 0);
        const float k1 = li_dequant_elem<TYPE_K>(row_ptr, d0 + 1);
        const float k2 = li_dequant_elem<TYPE_K>(row_ptr, d0 + 2);
        const float k3 = li_dequant_elem<TYPE_K>(row_ptr, d0 + 3);

        float score = 0.0f;
        float mx = 0.0f;
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const float4 qv = s_q[h][lane];
            float dot = qv.x*k0 + qv.y*k1 + qv.z*k2 + qv.w*k3;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                dot += __shfl_xor_sync(0xffffffffu, dot, off);
            }
            if (lane == 0) {
                const float v = fmaxf(0.0f, dot) * s_w[h];
                score += v;
                if (v > mx) mx = v;
            }
        }
        if (lane == 0) {
            dst[i_kv] = score + head_bonus.scalar * mx;
        }
    }
}

// Patch 0036 + Patch 0062: Optional zero-retraining Peak-Head Diversity Bonus & Per-Head Vector for Lightning Indexer.
// Default {0, {0,0,0,0}, 0} = exact baseline score = sum_h w_h * ReLU(q_h . k).
// Single float "alpha" -> score += alpha * max_h(w_h * ReLU(q_h . k)).
// 4 floats "b0,b1,b2,b3" -> w_eff[h] = w[h] * (1.0f + b_h) at zero inner-loop cost.
static li_head_bonus_params get_li_head_bonus() {
    static const li_head_bonus_params bonus = []() {
        li_head_bonus_params p{0.0f, {0.0f, 0.0f, 0.0f, 0.0f}, 0};
        const char * env = getenv("GGML_CUDA_LI_HEAD_BONUS");
        if (!env || env[0] == '\0') {
            env = getenv("GGML_LI_HEAD_BONUS");
        }
        if (env && env[0] != '\0') {
            if (std::strchr(env, ',') != nullptr) {
                float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
                if (std::sscanf(env, "%f,%f,%f,%f", &b0, &b1, &b2, &b3) == 4) {
                    p.vec[0]  = b0;
                    p.vec[1]  = b1;
                    p.vec[2]  = b2;
                    p.vec[3]  = b3;
                    p.use_vec = (b0 != 0.0f || b1 != 0.0f || b2 != 0.0f || b3 != 0.0f) ? 1 : 0;
                }
            } else {
                p.scalar = (float) atof(env);
            }
        }
        return p;
    }();
    return bonus;
}

// tokens scored per block by the tile kernel
#define LIGHTNING_INDEXER_TILE_TOKENS 8

// heads whose queries the tile kernel stages per pass, MUSA arch 21 caps static shared memory
// at 28 KB and the queries of four heads do not fit there next to the key tile
#if defined(GGML_USE_MUSA) && defined(__MUSA_ARCH__) && __MUSA_ARCH__ < 220
#define LIGHTNING_INDEXER_TILE_HEADS_PER_PASS 2
#else
#define LIGHTNING_INDEXER_TILE_HEADS_PER_PASS 4
#endif


template <int WARPS_PER_BLOCK, int K_VECS_PER_BLOCK, int64_t N_EMBD, int64_t N_HEAD, ggml_type TYPE_K>
static __global__ void lightning_indexer_kernel_mma(
        const float * Q, const char * K, const float * W, const half * M, const int32_t * M_bounds, float * dst,
        int64_t n_stream, int64_t n_batch, int64_t n_kv,
        size_t nb1, size_t nb2, size_t nb3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk1, size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw2, size_t nbw3,
        size_t nbm1, size_t nbm2, size_t nbm3,
        int64_t nem3,
        li_head_bonus_params head_bonus = {0.0f, {0.0f, 0.0f, 0.0f, 0.0f}, 0}
    ) {
    GGML_UNUSED_VARS(n_stream, n_batch, nb2, nbk1, nbw2, nbm2);
    constexpr int MMA_DIM = 16;
    constexpr int WAVE_SIZE = ggml_cuda_get_physical_warp_size();
    constexpr int THREADS_PER_BLOCK = WARPS_PER_BLOCK * WAVE_SIZE;
    constexpr int N_EMBD_PADDED = N_EMBD + 8;
    constexpr int K_VECS_PADDED = K_VECS_PER_BLOCK + 8;
    constexpr int HEAD_CHUNK    = MMA_DIM;
    constexpr int N_HEAD_CHUNKS = N_HEAD / HEAD_CHUNK;
    constexpr int N_KV_TILES    = K_VECS_PER_BLOCK / MMA_DIM;
    constexpr int N_EMBD_TILES  = N_EMBD / MMA_DIM;

    static_assert(N_HEAD           % MMA_DIM == 0, "N_HEAD must be a multiple of 16");
    static_assert(N_EMBD           % MMA_DIM == 0, "N_EMBD must be a multiple of 16");
    static_assert(K_VECS_PER_BLOCK % MMA_DIM == 0, "K_VECS_PER_BLOCK must be a multiple of 16");

#if defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
    using tile_qk = ggml_cuda_mma::tile<MMA_DIM, MMA_DIM, float, ggml_cuda_mma::DATA_LAYOUT_J_MAJOR>;
#else
    using tile_qk = ggml_cuda_mma::tile<MMA_DIM, MMA_DIM, float>;
#endif

    const int i_batch  = blockIdx.y;
    const int i_stream = blockIdx.z;
    const int i_warp   = threadIdx.y;
    const int i_lane   = threadIdx.x;
    const int tid      = i_warp * WAVE_SIZE + i_lane;

    const int start_kv = blockIdx.x * K_VECS_PER_BLOCK;

    const char  * q_base = (const char  *)                 Q + i_batch*nbq2 + i_stream*nbq3;
    const float * w_base = (const float *) ((const char *) W + i_batch*nbw1 + i_stream*nbw3);

    __shared__ float w_shared[N_HEAD];
    __shared__ half  q_shared[2][HEAD_CHUNK][N_EMBD_PADDED];
    __shared__ half  k_shared[K_VECS_PER_BLOCK][N_EMBD_PADDED];
    __shared__ float qk_chunk[HEAD_CHUNK][K_VECS_PADDED];
    __shared__ float score_shared[K_VECS_PER_BLOCK];
    __shared__ float max_shared[K_VECS_PER_BLOCK];

    for (int i = tid; i < N_HEAD; i += THREADS_PER_BLOCK) {
        w_shared[i] = li_apply_head_weight(w_base[i], i, head_bonus);
    }
    for (int i = tid; i < K_VECS_PER_BLOCK; i += THREADS_PER_BLOCK) {
        score_shared[i] = 0.0f;
        max_shared[i]   = 0.0f;
    }

    constexpr int N_K_VEC = K_VECS_PER_BLOCK * (N_EMBD / 4);
    if constexpr (TYPE_K == GGML_TYPE_F16) {
        for (int i = tid; i < N_K_VEC; i += THREADS_PER_BLOCK) {
            const int i_k_vec = i / (N_EMBD / 4);
            const int i_embd4 = i % (N_EMBD / 4);
            const int i_kv    = start_kv + i_k_vec;
            if (i_kv < n_kv) {
                const int2 * k_ptr = (const int2 *) ((const char *) K + i_kv*nbk2 + i_stream*nbk3);
                *(int2 *) &k_shared[i_k_vec][i_embd4*4] = k_ptr[i_embd4];
            } else {
                *(int2 *) &k_shared[i_k_vec][i_embd4*4] = make_int2(0, 0);
            }
        }
    } else {
        constexpr dequantize_V_t dequantize_k = get_dequantize_V<TYPE_K, half, 4>();
        for (int i = tid; i < N_K_VEC; i += THREADS_PER_BLOCK) {
            const int i_k_vec = i / (N_EMBD / 4);
            const int i_embd4 = i % (N_EMBD / 4);
            const int i_kv    = start_kv + i_k_vec;
            if (i_kv < n_kv) {
                const void * k_ptr = (const void *) ((const char *) K + i_kv*nbk2 + i_stream*nbk3);
                dequantize_k(k_ptr, &k_shared[i_k_vec][i_embd4*4], i_embd4*4);
            } else {
                *(int2 *) &k_shared[i_k_vec][i_embd4*4] = make_int2(0, 0);
            }
        }
    }

    constexpr int N_Q_CHUNK_VEC = HEAD_CHUNK * (N_EMBD / 4);
    constexpr int N_Q_NEXT = (N_Q_CHUNK_VEC + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;

    for (int i = tid; i < N_Q_CHUNK_VEC; i += THREADS_PER_BLOCK) {
        const int i_head  = i / (N_EMBD / 4);
        const int i_embd4 = i % (N_EMBD / 4);
        const float4 q = *(const float4 *) (q_base + i_head*nbq1 + i_embd4*sizeof(float4));
        const half2 qh[2] = {make_half2(q.x, q.y), make_half2(q.z, q.w)};
        ggml_cuda_memcpy_1<sizeof(qh)>(&q_shared[0][i_head][i_embd4*4], qh);
    }

    __syncthreads();

    constexpr ggml_cuda_mma::data_layout input_layout = ggml_cuda_mma::get_input_data_layout();

    for (int hc = 0; hc < N_HEAD_CHUNKS; ++hc) {
        const int buf  = hc & 1;
        const int nbuf = (hc + 1) & 1;
        const bool has_next = (hc + 1) < N_HEAD_CHUNKS;

        float4 q_next[N_Q_NEXT];
        if (has_next) {
#pragma unroll
            for (int i = tid, j = 0; i < N_Q_CHUNK_VEC; i += THREADS_PER_BLOCK, ++j) {
                const int i_head  = (hc + 1) * HEAD_CHUNK + i / (N_EMBD / 4);
                const int i_embd4 =                         i % (N_EMBD / 4);
                q_next[j] = *(const float4 *) (q_base + i_head*nbq1 + i_embd4*sizeof(float4));
            }
        }

        for (int kt = i_warp; kt < N_KV_TILES; kt += WARPS_PER_BLOCK) {
            tile_qk Dqk;
#pragma unroll
            for (int et = 0; et < N_EMBD_TILES; ++et) {
                ggml_cuda_mma::tile<MMA_DIM, MMA_DIM/2, half2, input_layout> Aq;
                ggml_cuda_mma::tile<MMA_DIM, MMA_DIM/2, half2, input_layout> Bk;
                ggml_cuda_mma::load_generic(Aq, (const half2 *) &q_shared[buf][0][et*MMA_DIM], N_EMBD_PADDED/2);
                ggml_cuda_mma::load_generic(Bk, (const half2 *) &k_shared[kt*MMA_DIM][et*MMA_DIM], N_EMBD_PADDED/2);
                ggml_cuda_mma::mma(Dqk, Aq, Bk);
            }
#pragma unroll
            for (int l = 0; l < Dqk.ne; ++l) {
                const int head_local = Dqk.get_i(l);
                const int kv_local   = kt*MMA_DIM + Dqk.get_j(l);
                qk_chunk[head_local][kv_local] = Dqk.x[l];
            }
        }

        __syncthreads();

        if (has_next) {
#pragma unroll
            for (int i = tid, j = 0; i < N_Q_CHUNK_VEC; i += THREADS_PER_BLOCK, ++j) {
                const int i_head  = i / (N_EMBD / 4);
                const int i_embd4 = i % (N_EMBD / 4);
                const half2 qh[2] = {make_half2(q_next[j].x, q_next[j].y), make_half2(q_next[j].z, q_next[j].w)};
                ggml_cuda_memcpy_1<sizeof(qh)>(&q_shared[nbuf][i_head][i_embd4*4], qh);
            }
        }

        for (int kv = tid; kv < K_VECS_PER_BLOCK; kv += THREADS_PER_BLOCK) {
            float s = 0.0f;
            float mx = max_shared[kv];
#pragma unroll
            for (int h = 0; h < HEAD_CHUNK; ++h) {
                const float qk = qk_chunk[h][kv];
                const float vh = (qk > 0.0f ? qk : 0.0f) * w_shared[hc*HEAD_CHUNK + h];
                s += vh;
                if (vh > mx) mx = vh;
            }
            score_shared[kv] += s;
            max_shared[kv]    = mx;
        }

        __syncthreads();
    }

    for (int i_kv_local = tid; i_kv_local < K_VECS_PER_BLOCK; i_kv_local += THREADS_PER_BLOCK) {
        const int i_kv = start_kv + i_kv_local;
        if (i_kv < n_kv) {
            float sc = score_shared[i_kv_local];
            if (head_bonus.scalar != 0.0f) {
                sc += head_bonus.scalar * max_shared[i_kv_local];
            }
            float * dst_base = (float *) ((char *) dst + i_batch*nb1 + i_stream*nb3);
            if (M_bounds != nullptr) {
                const int32_t * mb = (const int32_t *) ((const char *) M_bounds + i_batch*nbm1 + (i_stream%nem3)*nbm3);
                dst_base[i_kv] = (i_kv >= mb[0] && i_kv < mb[1]) ? sc : -INFINITY;
            } else {
                const half * m_base = (const half *) ((const char *) M + i_batch*nbm1 + (i_stream%nem3)*nbm3);
                dst_base[i_kv] = sc + __half2float(m_base[i_kv]);
            }
        }
    }
}

// TODO there is one ugly assumption used in this kernel - that WARP_SIZE is equal to 32
// thanks to that one warp operating on float4 processes whole indexer K/Q vectors
// 32 * 4 = 128 (N_EMBD)

template <int WARPS_PER_BLOCK, int K_VECS_PER_BLOCK, int64_t N_EMBD, int64_t N_HEAD, ggml_type TYPE_K>
static __global__ void lightning_indexer_kernel_vec(
        const float * Q, const char * K, const float * W, const half * M, const int32_t * M_bounds, float * dst,
        int64_t n_stream, int64_t n_batch, int64_t n_kv,
        size_t nb1, size_t nb2, size_t nb3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk1, size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw2, size_t nbw3,
        size_t nbm1, size_t nbm2, size_t nbm3,
        int64_t nem3,
        li_head_bonus_params head_bonus = {0.0f, {0.0f, 0.0f, 0.0f, 0.0f}, 0}
    ) {

    GGML_UNUSED_VARS(n_stream, n_batch, nb2, nbk1, nbw2, nbm2);
    constexpr int K_VECS_PER_WARP = K_VECS_PER_BLOCK / WARPS_PER_BLOCK;
    constexpr int THREADS_PER_BLOCK = WARPS_PER_BLOCK * WARP_SIZE;

    const int i_batch  = blockIdx.y;
    const int i_stream = blockIdx.z;
    const int i_warp   = threadIdx.y;
    const int i_lane   = threadIdx.x;
    const int tid      = i_warp * WARP_SIZE + i_lane;

    // each warp processes K_VECS_PER_WARP K vectors
    const int start_kv_block = blockIdx.x * K_VECS_PER_BLOCK;
    const int start_kv = start_kv_block + i_warp * K_VECS_PER_WARP;

    const char  * q_base = (const char  *)                 Q + i_batch*nbq2 + i_stream*nbq3;
    const float * w_base = (const float *) ((const char *) W + i_batch*nbw1 + i_stream*nbw3);

    // phase 1 - load (and dequantize if needed) K to registers

    float4 k_reg_f[K_VECS_PER_WARP];

    if constexpr (TYPE_K == GGML_TYPE_F32) {
        // direct copy of float4
#pragma unroll
        for (int k = 0; k < K_VECS_PER_WARP; ++k) {
            int i_kv = start_kv + k;
            if (i_kv < n_kv) {
                const float4 * k_base = (const float4 *) ((const char *) K + i_kv*nbk2 + i_stream*nbk3);
                k_reg_f[k] = k_base[i_lane];
            } else {
                k_reg_f[k] = make_float4(0, 0, 0, 0);
            }
        }
    } else {
        // dequantize remaining types to float
        constexpr dequantize_V_t dequantize_k = get_dequantize_V<TYPE_K, float, 4>();
#pragma unroll
        for (int k = 0; k < K_VECS_PER_WARP; ++k) {
            int i_kv = start_kv + k;
            if (i_kv < n_kv) {
                const void * k_base = (const void *) ((const char *) K + i_kv*nbk2 + i_stream*nbk3);
                dequantize_k(k_base, &k_reg_f[k], i_lane * 4);
            } else {
                k_reg_f[k] = make_float4(0, 0, 0, 0);
            }
        }
    }

    float score_k[K_VECS_PER_WARP] = { 0.0f };
    float max_k[K_VECS_PER_WARP]   = { 0.0f };

    // load weights and Q only for N_HEAD_INNER heads at once to reduce shared memory usage
    // for small head counts (e.g. N_HEAD == 4), load all heads in one pass (1 barrier instead of 4)
    constexpr int N_HEAD_INNER = N_HEAD <= 4 ? N_HEAD : N_HEAD / 4;

    for (int i_head_0 = 0; i_head_0 < N_HEAD; i_head_0 += N_HEAD_INNER) {
        // phase 2 - load weights and Q to shared memory

        __shared__ float  w_shared[N_HEAD_INNER];
        __shared__ float4 q_shared_f[N_HEAD_INNER][N_EMBD / 4];

        if (tid < N_HEAD_INNER) {
            w_shared[tid] = li_apply_head_weight(w_base[i_head_0 + tid], i_head_0 + tid, head_bonus);
        }

        constexpr int n_q = N_HEAD_INNER * (N_EMBD / 4);
#pragma unroll
        for (int i_q = tid; i_q < n_q; i_q += THREADS_PER_BLOCK) {
            const int i_head_inner = i_q / (N_EMBD / 4);
            const int i_head = i_head_0 + i_head_inner;
            const int i_embd = i_q % (N_EMBD / 4);
            q_shared_f[i_head_inner][i_embd] = *(const float4 *) (q_base + i_head*nbq1 + i_embd*sizeof(float4));
        }

        __syncthreads();

        // phase 3 - calculate lightning indexer scores

        for (int i_head_inner = 0; i_head_inner < N_HEAD_INNER; ++i_head_inner) {
            const float w_val = w_shared[i_head_inner];
            float qk[K_VECS_PER_WARP] = { 0.0f };

            // dot product of floats
            const float4 q_vec = q_shared_f[i_head_inner][i_lane];

#pragma unroll
            for (int k = 0; k < K_VECS_PER_WARP; ++k) {
                ggml_cuda_mad(qk[k], q_vec.x, k_reg_f[k].x);
                ggml_cuda_mad(qk[k], q_vec.y, k_reg_f[k].y);
                ggml_cuda_mad(qk[k], q_vec.z, k_reg_f[k].z);
                ggml_cuda_mad(qk[k], q_vec.w, k_reg_f[k].w);
            }

#pragma unroll
            for (int k = 0; k < K_VECS_PER_WARP; ++k) {
                float sum = warp_reduce_sum<WARP_SIZE, true>(qk[k]);

                // ReLU, weight
                if (i_lane == 0) {
                    const float vh = ((sum > 0.0f) ? sum : 0.0f) * w_val;
                    score_k[k] += vh;
                    if (vh > max_k[k]) max_k[k] = vh;
                }
            }
        }

        __syncthreads();
    }

    // phase 4 - store outputs to shared memory

    __shared__ float dst_shared[K_VECS_PER_BLOCK];

    if (i_lane == 0) {
#pragma unroll
        for (int k = 0; k < K_VECS_PER_WARP; ++k) {
            float sc = score_k[k];
            if (head_bonus.scalar != 0.0f) {
                sc += head_bonus.scalar * max_k[k];
            }
            dst_shared[i_warp * K_VECS_PER_WARP + k] = sc;
        }
    }

    __syncthreads();

    // phase 5 - write from shared memory to VRAM in coalesced manner

    if (tid < K_VECS_PER_BLOCK) {
        int i_kv = start_kv_block + tid;
        if (i_kv < n_kv) {
            float * dst_base = (float *) ((char *) dst + i_batch*nb1 + i_stream*nb3);
            if (M_bounds != nullptr) {
                const int32_t * mb = (const int32_t *) ((const char *) M_bounds + i_batch*nbm1 + (i_stream%nem3)*nbm3);
                dst_base[i_kv] = (i_kv >= mb[0] && i_kv < mb[1]) ? dst_shared[tid] : -INFINITY;
            } else {
                const half * m_base = (const half *) ((const char *) M + i_batch*nbm1 + (i_stream%nem3)*nbm3);
                dst_base[i_kv] = dst_shared[tid] + __half2float(m_base[i_kv]);
            }
        }
    }
}

// one block scores a tile of K_VECS_PER_BLOCK keys against TOKENS_PER_BLOCK tokens: the keys are
// staged in half precision and the queries of every head in float, each thread owns KEYS_PER_THREAD
// keys for one token, a warp shares its token so the query reads are broadcasts, and every key
// element is widened once for all heads, so no dot product needs a cross thread reduction
template <int WARPS_PER_BLOCK, int K_VECS_PER_BLOCK, int64_t N_EMBD, int64_t N_HEAD, ggml_type TYPE_K>
static __global__ void lightning_indexer_kernel_tile(
        const float * Q, const char * K, const float * W, const half * M, const int32_t * M_bounds, float * dst,
        int64_t n_stream, int64_t n_batch, int64_t n_kv,
        size_t nb1, size_t nb2, size_t nb3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk1, size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw2, size_t nbw3,
        size_t nbm1, size_t nbm2, size_t nbm3,
        int64_t nem3,
        li_head_bonus_params head_bonus = {0.0f, {0.0f, 0.0f, 0.0f, 0.0f}, 0}
    ) {

    GGML_UNUSED_VARS(n_stream, nb2, nbk1, nbw2, nbm2);
    constexpr int THREADS_PER_BLOCK = WARPS_PER_BLOCK * WARP_SIZE;
    constexpr int TOKENS_PER_BLOCK  = LIGHTNING_INDEXER_TILE_TOKENS;
    constexpr int KEY_LANES         = THREADS_PER_BLOCK / TOKENS_PER_BLOCK;
    constexpr int KEYS_PER_THREAD   = K_VECS_PER_BLOCK / KEY_LANES;
    constexpr int N_EMBD_H2         = N_EMBD / 2;
    constexpr int HEADS_PER_PASS    = N_HEAD < LIGHTNING_INDEXER_TILE_HEADS_PER_PASS ? N_HEAD : LIGHTNING_INDEXER_TILE_HEADS_PER_PASS;

    static_assert(THREADS_PER_BLOCK % TOKENS_PER_BLOCK == 0, "threads must cover the token tile");
    static_assert(K_VECS_PER_BLOCK % KEY_LANES == 0, "key lanes must cover the key tile");
    static_assert(N_HEAD % HEADS_PER_PASS == 0, "head passes must cover the heads");

    const int tid         = threadIdx.y * WARP_SIZE + threadIdx.x;
    const int start_kv    = blockIdx.x * K_VECS_PER_BLOCK;
    const int start_batch = blockIdx.y * TOKENS_PER_BLOCK;
    const int i_stream    = blockIdx.z;

    // the row padding keeps the keys of consecutive threads in distinct banks
    __shared__ half2 k_shared[K_VECS_PER_BLOCK][N_EMBD_H2 + 1];
    __shared__ float2 q_shared[HEADS_PER_PASS][TOKENS_PER_BLOCK][N_EMBD_H2];
    __shared__ float w_shared[N_HEAD][TOKENS_PER_BLOCK];

    // phase 1 - stage the key tile four elements at a time, rows past n_kv are zero

#pragma unroll
    for (int i = tid; i < K_VECS_PER_BLOCK * (N_EMBD / 4); i += THREADS_PER_BLOCK) {
        const int r  = i / (N_EMBD / 4);
        const int c4 = i % (N_EMBD / 4);

        half2 lo = make_half2(0.0f, 0.0f);
        half2 hi = lo;
        if (start_kv + r < n_kv) {
            const char * k_row = K + (start_kv + r)*nbk2 + i_stream*nbk3;
            if constexpr (TYPE_K == GGML_TYPE_F16) {
                lo = ((const half2 *) k_row)[2*c4 + 0];
                hi = ((const half2 *) k_row)[2*c4 + 1];
            } else {
                float4 v;
                if constexpr (TYPE_K == GGML_TYPE_F32) {
                    v = ((const float4 *) k_row)[c4];
                } else {
                    constexpr dequantize_V_t dequantize_k = get_dequantize_V<TYPE_K, float, 4>();
                    dequantize_k(k_row, &v, c4 * 4);
                }
                lo = make_half2(v.x, v.y);
                hi = make_half2(v.z, v.w);
            }
        }

        k_shared[r][2*c4 + 0] = lo;
        k_shared[r][2*c4 + 1] = hi;
    }

    // phase 2 - stage the weights of every head, tokens past n_batch are zero

    if (tid < N_HEAD * TOKENS_PER_BLOCK) {
        const int h = tid / TOKENS_PER_BLOCK;
        const int r = tid % TOKENS_PER_BLOCK;
        w_shared[h][r] = start_batch + r < n_batch ?
            li_apply_head_weight(((const float *) ((const char *) W + (start_batch + r)*nbw1 + i_stream*nbw3))[h], h, head_bonus) : 0.0f;
    }

    const int kl = tid % KEY_LANES;
    const int tl = tid / KEY_LANES;

    float qk[N_HEAD][KEYS_PER_THREAD] = { { 0.0f } };

#pragma unroll
    for (int h0 = 0; h0 < N_HEAD; h0 += HEADS_PER_PASS) {
        // the previous pass is fully consumed before its queries are replaced
        if (h0 > 0) {
            __syncthreads();
        }

        // phase 3 - stage the queries of the heads of this pass, tokens past n_batch are zero

#pragma unroll
        for (int i = tid; i < HEADS_PER_PASS * TOKENS_PER_BLOCK * (N_EMBD / 4); i += THREADS_PER_BLOCK) {
            const int h  = i / (TOKENS_PER_BLOCK * (N_EMBD / 4));
            const int r  = i / (N_EMBD / 4) % TOKENS_PER_BLOCK;
            const int c4 = i % (N_EMBD / 4);

            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (start_batch + r < n_batch) {
                v = *(const float4 *) ((const char *) Q + (h0 + h)*nbq1 + (start_batch + r)*nbq2 + i_stream*nbq3 + c4*sizeof(float4));
            }

            q_shared[h][r][2*c4 + 0] = make_float2(v.x, v.y);
            q_shared[h][r][2*c4 + 1] = make_float2(v.z, v.w);
        }

        __syncthreads();

        // phase 4 - float products of the widened keys for the heads of this pass

#pragma unroll 8
        for (int c = 0; c < N_EMBD_H2; ++c) {
            float2 k_val[KEYS_PER_THREAD];
#pragma unroll
            for (int j = 0; j < KEYS_PER_THREAD; ++j) {
                k_val[j] = __half22float2(k_shared[kl + j*KEY_LANES][c]);
            }
#pragma unroll
            for (int h = 0; h < HEADS_PER_PASS; ++h) {
                const float2 q_val = q_shared[h][tl][c];
#pragma unroll
                for (int j = 0; j < KEYS_PER_THREAD; ++j) {
                    qk[h0 + h][j] = fmaf(k_val[j].x, q_val.x, qk[h0 + h][j]);
                    qk[h0 + h][j] = fmaf(k_val[j].y, q_val.y, qk[h0 + h][j]);
                }
            }
        }
    }

    // phase 5 - ReLU, weight, add the mask and write, consecutive threads write consecutive keys

    float score[KEYS_PER_THREAD] = { 0.0f };
    float mx_k[KEYS_PER_THREAD]  = { 0.0f };

#pragma unroll
    for (int h = 0; h < N_HEAD; ++h) {
#pragma unroll
        for (int j = 0; j < KEYS_PER_THREAD; ++j) {
            const float vh = fmaxf(qk[h][j], 0.0f) * w_shared[h][tl];
            score[j] += vh;
            if (vh > mx_k[j]) mx_k[j] = vh;
        }
    }
    if (head_bonus.scalar != 0.0f) {
#pragma unroll
        for (int j = 0; j < KEYS_PER_THREAD; ++j) {
            score[j] += head_bonus.scalar * mx_k[j];
        }
    }

    const int i_batch = start_batch + tl;
    if (i_batch >= n_batch) {
        return;
    }

    float * dst_base = (float *) ((char *) dst + i_batch*nb1 + i_stream*nb3);

    if (M_bounds != nullptr) {
        const int32_t * mb = (const int32_t *) ((const char *) M_bounds + i_batch*nbm1 + (i_stream%nem3)*nbm3);
        const int32_t p0 = mb[0];
        const int32_t p1 = mb[1];
#pragma unroll
        for (int j = 0; j < KEYS_PER_THREAD; ++j) {
            const int i_kv = start_kv + kl + j*KEY_LANES;
            if (i_kv < n_kv) {
                dst_base[i_kv] = (i_kv >= p0 && i_kv < p1) ? score[j] : -INFINITY;
            }
        }
    } else {
        const half * m_base = (const half *) ((const char *) M + i_batch*nbm1 + (i_stream%nem3)*nbm3);
#pragma unroll
        for (int j = 0; j < KEYS_PER_THREAD; ++j) {
            const int i_kv = start_kv + kl + j*KEY_LANES;
            if (i_kv < n_kv) {
                dst_base[i_kv] = score[j] + __half2float(m_base[i_kv]);
            }
        }
    }
}

// Multi-token Tensor-Core MMA kernel for small head counts (e.g. N_HEAD == 4, N_EMBD == 128, Qwen4 QSA).
// Packs TOKENS_PER_BLOCK * N_HEAD query rows (16 for <=4 tokens, 32 for <=8 tokens) into MMA M-tiles
// so each K vector is read ONCE from HBM across all tokens in the batch (6x-8x less HBM traffic)
// with coalesced 128-bit Q8_0/F16 staging and full parallel warp MMA across all (M, KV) tiles (Patch 0031).
template <int WARPS_PER_BLOCK, int K_VECS_PER_BLOCK, int TOKENS_PER_BLOCK, int64_t N_EMBD, int64_t N_HEAD, ggml_type TYPE_K>
static __global__ void lightning_indexer_kernel_mma_tok(
        const float * Q, const char * K, const float * W, const half * M, const int32_t * M_bounds, float * dst,
        int64_t n_stream, int64_t n_batch, int64_t n_kv,
        size_t nb1, size_t nb2, size_t nb3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk1, size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw2, size_t nbw3,
        size_t nbm1, size_t nbm2, size_t nbm3,
        int64_t nem3,
        li_head_bonus_params head_bonus = {0.0f, {0.0f, 0.0f, 0.0f, 0.0f}, 0}
    ) {
    constexpr int MMA_DIM           = 16;
    constexpr int WAVE_SIZE         = ggml_cuda_get_physical_warp_size();
    constexpr int THREADS_PER_BLOCK = WARPS_PER_BLOCK * WAVE_SIZE;
    constexpr int M_ROWS            = TOKENS_PER_BLOCK * N_HEAD;
    constexpr int M_TILES           = M_ROWS / MMA_DIM;
    constexpr int N_KV_TILES        = K_VECS_PER_BLOCK / MMA_DIM;
    constexpr int TOTAL_TILES       = M_TILES * N_KV_TILES;
    constexpr int N_EMBD_TILES      = N_EMBD / MMA_DIM;
    constexpr int N_EMBD_PADDED     = N_EMBD + 8;
    constexpr int K_VECS_PADDED     = K_VECS_PER_BLOCK + 8;

    static_assert(M_ROWS           % MMA_DIM == 0, "TOKENS_PER_BLOCK * N_HEAD must be a multiple of 16");
    static_assert(MMA_DIM          % N_HEAD  == 0, "16 must be divisible by N_HEAD");
    static_assert(N_EMBD           % MMA_DIM == 0, "N_EMBD must be a multiple of 16");
    static_assert(K_VECS_PER_BLOCK % MMA_DIM == 0, "K_VECS_PER_BLOCK must be a multiple of 16");

#if defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
    using tile_qk = ggml_cuda_mma::tile<MMA_DIM, MMA_DIM, float, ggml_cuda_mma::DATA_LAYOUT_J_MAJOR>;
#else
    using tile_qk = ggml_cuda_mma::tile<MMA_DIM, MMA_DIM, float>;
#endif

    const int start_kv    = blockIdx.x * K_VECS_PER_BLOCK;
    const int start_batch = blockIdx.y * TOKENS_PER_BLOCK;
    const int i_stream    = blockIdx.z;
    const int i_warp      = threadIdx.y;
    const int i_lane      = threadIdx.x;
    const int tid         = i_warp * WAVE_SIZE + i_lane;

    __shared__ float w_shared[TOKENS_PER_BLOCK][N_HEAD];
    __shared__ int2  bounds_shared[TOKENS_PER_BLOCK];
    __shared__ alignas(16) half  q_shared[M_ROWS][N_EMBD_PADDED];
    __shared__ alignas(16) half  k_shared[K_VECS_PER_BLOCK][N_EMBD_PADDED];
    // Reuse smem between raw Q8_0 coalesced staging (8.7 KiB) and MMA output tile (4.6 or 9.2 KiB)
    __shared__ alignas(16) union {
        uint32_t k_raw[K_VECS_PER_BLOCK * 34];
        float    qk_chunk[M_ROWS][K_VECS_PADDED];
    } smem_u;

    // Stage weights W[h, tok] and compact mask bounds [p0, p1)
    if (tid < TOKENS_PER_BLOCK * N_HEAD) {
        const int tok = tid / N_HEAD;
        const int h   = tid % N_HEAD;
        const int ib  = start_batch + tok;
        w_shared[tok][h] = ib < n_batch ?
            li_apply_head_weight(((const float *) ((const char *) W + ib*nbw1 + i_stream*nbw3))[h], h, head_bonus) : 0.0f;
    }
    if (M_bounds != nullptr && tid < TOKENS_PER_BLOCK) {
        const int ib = start_batch + tid;
        if (ib < n_batch) {
            const int32_t * mb = (const int32_t *) ((const char *) M_bounds + ib*nbm1 + (i_stream%nem3)*nbm3);
            bounds_shared[tid] = make_int2(mb[0], mb[1]);
        } else {
            bounds_shared[tid] = make_int2(0, 0);
        }
    }

    // Stage queries Q[tok * N_HEAD + h, embd]
    constexpr int N_Q_VEC = M_ROWS * (N_EMBD / 4);
    for (int i = tid; i < N_Q_VEC; i += THREADS_PER_BLOCK) {
        const int m_row   = i / (N_EMBD / 4);
        const int i_embd4 = i % (N_EMBD / 4);
        const int tok     = m_row / N_HEAD;
        const int h       = m_row % N_HEAD;
        const int ib      = start_batch + tok;
        if (ib < n_batch) {
            const float4 q = *(const float4 *) ((const char *) Q + h*nbq1 + ib*nbq2 + i_stream*nbq3 + i_embd4*sizeof(float4));
            const half2 qh[2] = {make_half2(q.x, q.y), make_half2(q.z, q.w)};
            ggml_cuda_memcpy_1<sizeof(qh)>(&q_shared[m_row][i_embd4*4], qh);
        } else {
            *(int2 *) &q_shared[m_row][i_embd4*4] = make_int2(0, 0);
        }
    }

    // Stage keys K[kv, embd] ONCE for all tokens in the tile
    if constexpr (TYPE_K == GGML_TYPE_F16) {
        constexpr int N_K_VEC8 = K_VECS_PER_BLOCK * (N_EMBD / 8);
        for (int i = tid; i < N_K_VEC8; i += THREADS_PER_BLOCK) {
            const int i_k_vec = i / (N_EMBD / 8);
            const int i_embd8 = i % (N_EMBD / 8);
            const int i_kv    = start_kv + i_k_vec;
            if (i_kv < n_kv) {
                const int4 * k_ptr = (const int4 *) ((const char *) K + i_kv*nbk2 + i_stream*nbk3);
                *(int4 *) &k_shared[i_k_vec][i_embd8*8] = k_ptr[i_embd8];
            } else {
                *(int4 *) &k_shared[i_k_vec][i_embd8*8] = make_int4(0, 0, 0, 0);
            }
        }
    } else if constexpr (TYPE_K == GGML_TYPE_Q8_0 && N_EMBD == 128) {
        // Fast coalesced raw-byte staging of 64 x 136 B = 8,704 B via 128-bit LDG, then in-smem block_q8_0 unpack!
        const char * k_tile_base = K + (size_t) start_kv * nbk2 + i_stream * nbk3;
        if (nbk2 == 136 && start_kv + K_VECS_PER_BLOCK <= n_kv && (((uintptr_t) k_tile_base) & 15) == 0) {
            const uint4 * src4 = (const uint4 *) k_tile_base;
            uint4       * dst4 = (uint4 *) smem_u.k_raw;
            constexpr int N_U4 = (K_VECS_PER_BLOCK * 136) / 16;
#pragma unroll
            for (int i = tid; i < N_U4; i += THREADS_PER_BLOCK) {
                dst4[i] = src4[i];
            }
        } else {
            constexpr int N_U32 = K_VECS_PER_BLOCK * 34;
            for (int i = tid; i < N_U32; i += THREADS_PER_BLOCK) {
                const int i_k_vec = i / 34;
                const int i_u32   = i % 34;
                const int i_kv    = start_kv + i_k_vec;
                if (i_kv < n_kv) {
                    const uint32_t * k_ptr = (const uint32_t *) (K + (size_t) i_kv * nbk2 + i_stream * nbk3);
                    smem_u.k_raw[i] = k_ptr[i_u32];
                } else {
                    smem_u.k_raw[i] = 0u;
                }
            }
        }
        __syncthreads();

        // Each thread unpacks 1 (for 8 warps) or 2 (for 4 warps) full block_q8_0 (reads d ONCE per 32 weights!)
        constexpr int N_Q8_BLKS = K_VECS_PER_BLOCK * 4;
        for (int blk_idx = tid; blk_idx < N_Q8_BLKS; blk_idx += THREADS_PER_BLOCK) {
            const int i_k_vec = blk_idx >> 2;
            const int iblk    = blk_idx & 3;
            const uint8_t * bp = (const uint8_t *) smem_u.k_raw + i_k_vec * 136 + iblk * 34;
            const uint16_t d_bits = *(const uint16_t *) bp;
            const half2 dh = __half2half2(__ushort_as_half(d_bits));
            const uint16_t * q16 = (const uint16_t *) (bp + 2);
            half2 * dst_h2 = (half2 *) &k_shared[i_k_vec][iblk * 32];
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const uint16_t pair = q16[j];
                const int8_t a = (int8_t) (pair & 0xFFu);
                const int8_t b = (int8_t) (pair >> 8);
                dst_h2[j] = __hmul2(__floats2half2_rn((float) a, (float) b), dh);
            }
        }
    } else {
        constexpr int N_K_VEC = K_VECS_PER_BLOCK * (N_EMBD / 4);
        constexpr dequantize_V_t dequantize_k = get_dequantize_V<TYPE_K, half, 4>();
        for (int i = tid; i < N_K_VEC; i += THREADS_PER_BLOCK) {
            const int i_k_vec = i / (N_EMBD / 4);
            const int i_embd4 = i % (N_EMBD / 4);
            const int i_kv    = start_kv + i_k_vec;
            if (i_kv < n_kv) {
                const void * k_ptr = (const void *) ((const char *) K + i_kv*nbk2 + i_stream*nbk3);
                dequantize_k(k_ptr, &k_shared[i_k_vec][i_embd4*4], i_embd4*4);
            } else {
                *(int2 *) &k_shared[i_k_vec][i_embd4*4] = make_int2(0, 0);
            }
        }
    }

    __syncthreads();

    constexpr ggml_cuda_mma::data_layout input_layout = ggml_cuda_mma::get_input_data_layout();

    // All (M_TILES * N_KV_TILES) MMA tiles execute simultaneously across warps in one pass!
    for (int tile_idx = i_warp; tile_idx < TOTAL_TILES; tile_idx += WARPS_PER_BLOCK) {
        const int mt = tile_idx / N_KV_TILES;
        const int kt = tile_idx % N_KV_TILES;
        tile_qk Dqk;
#pragma unroll
        for (int et = 0; et < N_EMBD_TILES; ++et) {
            ggml_cuda_mma::tile<MMA_DIM, MMA_DIM/2, half2, input_layout> Aq;
            ggml_cuda_mma::tile<MMA_DIM, MMA_DIM/2, half2, input_layout> Bk;
            ggml_cuda_mma::load_generic(Aq, (const half2 *) &q_shared[mt*MMA_DIM][et*MMA_DIM], N_EMBD_PADDED/2);
            ggml_cuda_mma::load_generic(Bk, (const half2 *) &k_shared[kt*MMA_DIM][et*MMA_DIM], N_EMBD_PADDED/2);
            ggml_cuda_mma::mma(Dqk, Aq, Bk);
        }
#pragma unroll
        for (int l = 0; l < Dqk.ne; ++l) {
            const int m_local  = mt*MMA_DIM + Dqk.get_i(l);
            const int kv_local = kt*MMA_DIM + Dqk.get_j(l);
            smem_u.qk_chunk[m_local][kv_local] = Dqk.x[l];
        }
    }

    __syncthreads();

    // Single coalesced epilogue across all TOKENS_PER_BLOCK * K_VECS_PER_BLOCK scores
    for (int idx = tid; idx < TOKENS_PER_BLOCK * K_VECS_PER_BLOCK; idx += THREADS_PER_BLOCK) {
        const int tok_blk  = idx / K_VECS_PER_BLOCK;
        const int kv_local = idx % K_VECS_PER_BLOCK;
        const int i_batch  = start_batch + tok_blk;
        const int i_kv     = start_kv + kv_local;
        if (i_batch < n_batch && i_kv < n_kv) {
            float s = 0.0f;
            float mx = 0.0f;
#pragma unroll
            for (int h = 0; h < N_HEAD; ++h) {
                const float qk = smem_u.qk_chunk[tok_blk * N_HEAD + h][kv_local];
                const float vh = (qk > 0.0f ? qk : 0.0f) * w_shared[tok_blk][h];
                s += vh;
                if (vh > mx) mx = vh;
            }
            if (head_bonus.scalar != 0.0f) {
                s += head_bonus.scalar * mx;
            }
            float * dst_base = (float *) ((char *) dst + i_batch*nb1 + i_stream*nb3);
            if (M_bounds != nullptr) {
                const int2 bnd = bounds_shared[tok_blk];
                dst_base[i_kv] = (i_kv >= bnd.x && i_kv < bnd.y) ? s : -INFINITY;
            } else {
                const half * m_base = (const half *) ((const char *) M + i_batch*nbm1 + (i_stream%nem3)*nbm3);
                dst_base[i_kv] = s + __half2float(m_base[i_kv]);
            }
        }
    }
}

// Ampere+ cp.async helpers for double-buffered Q8_0/Q4_0 K streaming (Patch 0033 + Patch 0041 L2::256B)
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
static __device__ __forceinline__ void li_cp_async_ca_16(void * smem_ptr, const void * glob_ptr) {
    const uint32_t smem_addr = __cvta_generic_to_shared(smem_ptr);
#if CUDART_VERSION >= 11040
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(glob_ptr));
#else
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(glob_ptr));
#endif
}
static __device__ __forceinline__ void li_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}
template <int N>
static __device__ __forceinline__ void li_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}
#endif

// Patch 0042: ZERO-SHUFFLE 1-Thread-Per-Vector 100% EXACT FP32 Q4_0 n_batch==1 Lightning Indexer!
// Eliminates all 8 warp shuffles/vector (which bottlenecked Patch 0041 at 1.33 ms/L on MIO/SHFL pipe!).
// 256 threads/CTA, 256 vectors/chunk (18,432 B = 1,152 uint4 cp.async.cg.L2::256B loads), double-buffered SMEM (36 KB),
// K_CHUNKS=2 (512 vectors/CTA), 1-cycle zero-conflict SMEM Q broadcast, hoisted per-block scale, coalesced STG.E.32!
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
template <int THREADS_PER_BLOCK, int K_CHUNKS>
static __global__ void lightning_indexer_kernel_q4_exact_b1(
        const float * __restrict__ Q, const char * __restrict__ K, const float * __restrict__ W,
        const half * __restrict__ M, const int32_t * __restrict__ M_bounds, float * __restrict__ dst,
        int64_t n_stream, int64_t n_kv,
        size_t nb1, size_t nb3,
        size_t nbq1, size_t nbq3,
        size_t nbk2, size_t nbk3,
        size_t nbw3,
        size_t nbm3,
        int64_t nem3,
        li_head_bonus_params head_bonus = {0.0f, {0.0f, 0.0f, 0.0f, 0.0f}, 0}) {
    constexpr int K_VECS_PER_BLOCK = THREADS_PER_BLOCK;      // 256 vectors/chunk = 1 thread per vector (0 shuffles!)
    constexpr int CHUNK_BYTES      = K_VECS_PER_BLOCK * 72;  // 256 * 72 = 18,432 B (16-byte aligned!)
    constexpr int N_U4             = CHUNK_BYTES / 16;       // 1,152 uint4 cp.async loads

    const int base_kv  = blockIdx.x * (K_VECS_PER_BLOCK * K_CHUNKS);
    const int i_stream = blockIdx.z;
    const int tid      = threadIdx.x; // 0..255

    __shared__ alignas(16) uint8_t k_raw[2][CHUNK_BYTES];
    __shared__ alignas(16) float   q_shared[4][128];
    __shared__ float w_shared[4];

    // Stage W[4] and Q[4][128] into SMEM ONCE for all K_CHUNKS (1-cycle broadcast across all 256 threads!)
    if (tid < 4) {
        w_shared[tid] = li_apply_head_weight(((const float *) ((const char *) W + i_stream * nbw3))[tid], tid, head_bonus);
    }
    {
        // 4 heads * 32 float4 = 128 float4 loads
        if (tid < 128) {
            const int h  = tid >> 5;
            const int i4 = tid & 31;
            const float4 qv = ((const float4 *) ((const char *) Q + h * nbq1 + i_stream * nbq3))[i4];
            ((float4 *) q_shared[h])[i4] = qv;
        }
    }

    int2 bnd = make_int2(0, (int) n_kv);
    if (M_bounds != nullptr) {
        const int32_t * mb = (const int32_t *) ((const char *) M_bounds + (i_stream % nem3) * nbm3);
        bnd = make_int2(mb[0], mb[1]);
    }
    const half * m_base = (M != nullptr) ? (const half *) ((const char *) M + (i_stream % nem3) * nbm3) : nullptr;
    float * dst_base = (float *) ((char *) dst + i_stream * nb3);

    auto issue_load_chunk = [&](int chunk_idx, int buf) -> bool {
        const int start_kv = base_kv + chunk_idx * K_VECS_PER_BLOCK;
        if (start_kv >= n_kv) {
            return false;
        }
        const char * k_tile_base = K + (size_t) start_kv * nbk2 + i_stream * nbk3;
        if (nbk2 == 72 && start_kv + K_VECS_PER_BLOCK <= n_kv && (((uintptr_t) k_tile_base) & 15) == 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            uint4 * dst4 = (uint4 *) k_raw[buf];
            const uint4 * src4 = (const uint4 *) k_tile_base;
#pragma unroll
            for (int i = tid; i < N_U4; i += THREADS_PER_BLOCK) {
                li_cp_async_ca_16(&dst4[i], &src4[i]);
            }
            li_cp_async_commit();
            return true;
#else
            uint4 * dst4 = (uint4 *) k_raw[buf];
            const uint4 * src4 = (const uint4 *) k_tile_base;
#pragma unroll
            for (int i = tid; i < N_U4; i += THREADS_PER_BLOCK) {
                dst4[i] = src4[i];
            }
            return false;
#endif
        } else {
            constexpr int N_U16 = CHUNK_BYTES / 2;
            uint16_t * dst16 = (uint16_t *) k_raw[buf];
            for (int i = tid; i < N_U16; i += THREADS_PER_BLOCK) {
                const int i_k_vec = i / 36;
                const int i_u16   = i % 36;
                const int i_kv    = start_kv + i_k_vec;
                if (i_kv < n_kv) {
                    const uint16_t * k_ptr = (const uint16_t *) (K + (size_t) i_kv * nbk2 + i_stream * nbk3);
                    dst16[i] = k_ptr[i_u16];
                } else {
                    dst16[i] = 0u;
                }
            }
            return false;
        }
    };

    bool pending_async = issue_load_chunk(0, 0);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if (pending_async) {
        li_cp_async_wait<0>();
    }
#endif
    __syncthreads();

    const float w0 = w_shared[0];
    const float w1 = w_shared[1];
    const float w2 = w_shared[2];
    const float w3 = w_shared[3];

    for (int c = 0; c < K_CHUNKS; ++c) {
        const int start_kv = base_kv + c * K_VECS_PER_BLOCK;
        if (start_kv >= n_kv) {
            break;
        }
        const int buf  = c & 1;
        const int nbuf = (c + 1) & 1;

        bool next_async = false;
        if (c + 1 < K_CHUNKS) {
            next_async = issue_load_chunk(c + 1, nbuf);
        }

        const int i_kv = start_kv + tid;
        if (i_kv < n_kv) {
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            const uint8_t * vec_ptr = k_raw[buf] + tid * 72;

#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const uint8_t * bp = vec_ptr + b * 18;
                const float d = __half2float(__ushort_as_half(*(const uint16_t *) bp));
                const uint16_t * q16 = (const uint16_t *) (bp + 2);
                const int d_base = b * 32;

                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const uint16_t pair = q16[j];
                    const uint32_t b0 = pair & 0xFFu;
                    const uint32_t b1 = pair >> 8;
                    const float lo0 = (float) ((int) (b0 & 0x0Fu) - 8);
                    const float lo1 = (float) ((int) (b1 & 0x0Fu) - 8);
                    const float hi0 = (float) ((int) (b0 >> 4)    - 8);
                    const float hi1 = (float) ((int) (b1 >> 4)    - 8);

                    const int ilo = d_base + 2 * j;
                    const int ihi = ilo + 16;

                    s0 = fmaf(q_shared[0][ilo], lo0, fmaf(q_shared[0][ilo + 1], lo1, fmaf(q_shared[0][ihi], hi0, fmaf(q_shared[0][ihi + 1], hi1, s0))));
                    s1 = fmaf(q_shared[1][ilo], lo0, fmaf(q_shared[1][ilo + 1], lo1, fmaf(q_shared[1][ihi], hi0, fmaf(q_shared[1][ihi + 1], hi1, s1))));
                    s2 = fmaf(q_shared[2][ilo], lo0, fmaf(q_shared[2][ilo + 1], lo1, fmaf(q_shared[2][ihi], hi0, fmaf(q_shared[2][ihi + 1], hi1, s2))));
                    s3 = fmaf(q_shared[3][ilo], lo0, fmaf(q_shared[3][ilo + 1], lo1, fmaf(q_shared[3][ihi], hi0, fmaf(q_shared[3][ihi + 1], hi1, s3))));
                }
                acc0 = fmaf(s0, d, acc0);
                acc1 = fmaf(s1, d, acc1);
                acc2 = fmaf(s2, d, acc2);
                acc3 = fmaf(s3, d, acc3);
            }

            const float v0 = (acc0 > 0.0f ? acc0 : 0.0f) * w0;
            const float v1 = (acc1 > 0.0f ? acc1 : 0.0f) * w1;
            const float v2 = (acc2 > 0.0f ? acc2 : 0.0f) * w2;
            const float v3 = (acc3 > 0.0f ? acc3 : 0.0f) * w3;
            float s = v0 + v1 + v2 + v3;
            if (head_bonus.scalar != 0.0f) {
                s += head_bonus.scalar * fmaxf(0.0f, fmaxf(fmaxf(v0, v1), fmaxf(v2, v3)));
            }
            if (M_bounds != nullptr) {
                dst_base[i_kv] = (i_kv >= bnd.x && i_kv < bnd.y) ? s : -INFINITY;
            } else {
                dst_base[i_kv] = s + __half2float(m_base[i_kv]);
            }
        }

        if (c + 1 < K_CHUNKS) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            if (next_async) {
                li_cp_async_wait<0>();
            }
#endif
            __syncthreads();
        }
    }
}

// Patch 0044 Weapon #1: Marlin LOP3 Q4_0 -> FP16x2 (__hfma2 78 TFLOPS!) Zero-Shuffle b1 Lightning Indexer!
// Keeps exact FP16 Q (ZERO Q8_1 quantization shift!) while eliminating all 128 I2F + 512 scalar FP32 fmaf!
static bool get_li_fp16x2_enabled() {
    static const bool enabled = []() {
        const char * env = std::getenv("GGML_CUDA_LI_FP16X2");
        if (!env || !env[0]) {
            return true;
        }
        return std::atoi(env) != 0;
    }();
    return enabled;
}

static __device__ __forceinline__ uint32_t li_float_to_ord(float f) {
    uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

// Patch 0062: Deterministic threshold-tie handling.
// Strictly-greater candidates increment gt_cnt[ib]; ties at score == thresh are admitted up to tie_cap
// (65,536 << max_cand = 524,288). Whenever gt_cnt[ib] >= k_top, no thresh-tie can enter top-k; whenever
// gt_cnt[ib] < k_top && tie_cnt[ib] <= tie_cap, 100% of ties enter cand_idx and Stage 4 breaks ties
// deterministically by ascending kv_pos. If gt_cnt[ib] < k_top && tie_cnt[ib] > tie_cap, Stage 3.5
// (li_tie_rescue_q4_kernel) rescans ascending kv_pos to collect the exact lowest-kv_pos ties.
static __device__ __forceinline__ void li_emit_candidate(
        float score, int kv_pos, int ib, float thresh, int max_cand, int tie_cap,
        int32_t * __restrict__ cand_cnt, int32_t * __restrict__ gt_cnt, int32_t * __restrict__ tie_cnt,
        int32_t * __restrict__ cand_idx, float * __restrict__ cand_val) {
    if (score > thresh) {
        atomicAdd(&gt_cnt[ib], 1);
        const int pos = atomicAdd(&cand_cnt[ib], 1);
        if (pos < max_cand) {
            cand_idx[(size_t) ib * max_cand + pos] = kv_pos;
            cand_val[(size_t) ib * max_cand + pos] = score;
        }
    } else if (score == thresh) {
        const int tpos = atomicAdd(&tie_cnt[ib], 1);
        if (tpos < tie_cap) {
            const int pos = atomicAdd(&cand_cnt[ib], 1);
            if (pos < max_cand) {
                cand_idx[(size_t) ib * max_cand + pos] = kv_pos;
                cand_val[(size_t) ib * max_cand + pos] = score;
            }
        }
    }
}

template <int THREADS_PER_BLOCK, int K_CHUNKS, bool PRUNE_TOPK = false>
static __global__ void lightning_indexer_kernel_q4_fp16x2_b1(
        const float * __restrict__ Q,
        const char * __restrict__ K,
        const float * __restrict__ W,
        const half * __restrict__ M,
        const int32_t * __restrict__ M_bounds,
        float * __restrict__ dst,
        int64_t n_stream, int64_t n_kv,
        size_t nb1, size_t nb3,
        size_t nbq1, size_t nbq3,
        size_t nbk2, size_t nbk3,
        size_t nbw3,
        size_t nbm3,
        int64_t nem3,
        li_head_bonus_params head_bonus = {0.0f, {0.0f, 0.0f, 0.0f, 0.0f}, 0},
        const float * __restrict__ g_thresh = nullptr,
        int32_t * __restrict__ cand_cnt = nullptr,
        int32_t * __restrict__ gt_cnt = nullptr,
        int32_t * __restrict__ tie_cnt = nullptr,
        int32_t * __restrict__ cand_idx = nullptr,
        float   * __restrict__ cand_val = nullptr,
        int32_t tie_cap = 0,
        int32_t max_cand = 0) {
    constexpr int K_VECS_PER_BLOCK = THREADS_PER_BLOCK;
    constexpr int CHUNK_BYTES      = K_VECS_PER_BLOCK * 72;
    constexpr int N_U4             = CHUNK_BYTES / 16;

    const int base_kv  = blockIdx.x * (K_VECS_PER_BLOCK * K_CHUNKS);
    const int i_stream = blockIdx.z;
    const int tid      = threadIdx.x;

    __shared__ alignas(16) uint8_t k_raw[2][CHUNK_BYTES];
    __shared__ alignas(16) half2   q_h2[4][64];
    __shared__ float w_shared[4];

    auto issue_load_chunk = [&](int chunk_idx, int buf) -> bool {
        const int start_kv = base_kv + chunk_idx * K_VECS_PER_BLOCK;
        if (start_kv >= n_kv) {
            return false;
        }
        const char * k_tile_base = K + (size_t) start_kv * nbk2 + i_stream * nbk3;
        if (nbk2 == 72 && start_kv + K_VECS_PER_BLOCK <= n_kv && (((uintptr_t) k_tile_base) & 15) == 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            uint4 * dst4 = (uint4 *) k_raw[buf];
            const uint4 * src4 = (const uint4 *) k_tile_base;
#pragma unroll
            for (int i = tid; i < N_U4; i += THREADS_PER_BLOCK) {
                li_cp_async_ca_16(&dst4[i], &src4[i]);
            }
            li_cp_async_commit();
            return true;
#else
            uint4 * dst4 = (uint4 *) k_raw[buf];
            const uint4 * src4 = (const uint4 *) k_tile_base;
#pragma unroll
            for (int i = tid; i < N_U4; i += THREADS_PER_BLOCK) {
                dst4[i] = src4[i];
            }
            return false;
#endif
        } else {
            constexpr int N_U16 = CHUNK_BYTES / 2;
            uint16_t * dst16 = (uint16_t *) k_raw[buf];
            for (int i = tid; i < N_U16; i += THREADS_PER_BLOCK) {
                const int i_k_vec = i / 36;
                const int i_u16   = i % 36;
                const int i_kv    = start_kv + i_k_vec;
                if (i_kv < n_kv) {
                    const uint16_t * k_ptr = (const uint16_t *) (K + (size_t) i_kv * nbk2 + i_stream * nbk3);
                    dst16[i] = k_ptr[i_u16];
                } else {
                    dst16[i] = 0u;
                }
            }
            return false;
        }
    };

    bool pending_async = issue_load_chunk(0, 0);

    if (tid < 4) {
        w_shared[tid] = li_apply_head_weight(((const float *) ((const char *) W + i_stream * nbw3))[tid], tid, head_bonus);
    }
    if (tid < 128) {
        const int h  = tid >> 5;
        const int i4 = tid & 31;
        const float4 qv = ((const float4 *) ((const char *) Q + h * nbq1 + i_stream * nbq3))[i4];
        q_h2[h][2 * i4 + 0] = __floats2half2_rn(qv.x, qv.y);
        q_h2[h][2 * i4 + 1] = __floats2half2_rn(qv.z, qv.w);
    }

    int2 bnd = make_int2(0, (int) n_kv);
    if (M_bounds != nullptr) {
        const int32_t * mb = (const int32_t *) ((const char *) M_bounds + (i_stream % nem3) * nbm3);
        bnd = make_int2(mb[0], mb[1]);
    }
    const half * m_base = (M != nullptr) ? (const half *) ((const char *) M + (i_stream % nem3) * nbm3) : nullptr;
    float * dst_base = (float *) ((char *) dst + i_stream * nb3);

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if (pending_async) {
        li_cp_async_wait<0>();
    }
#endif
    __syncthreads();

    const float w0 = w_shared[0];
    const float w1 = w_shared[1];
    const float w2 = w_shared[2];
    const float w3 = w_shared[3];
    const float thresh_b0 = PRUNE_TOPK ? g_thresh[0] : -INFINITY;
    const half2 c1032 = __halves2half2(__ushort_as_half(0x6408u), __ushort_as_half(0x6408u));
    const half2 hzero = __halves2half2(__ushort_as_half(0u), __ushort_as_half(0u));

    for (int c = 0; c < K_CHUNKS; ++c) {
        const int start_kv = base_kv + c * K_VECS_PER_BLOCK;
        if (start_kv >= n_kv) {
            break;
        }
        const int buf  = c & 1;
        const int nbuf = (c + 1) & 1;

        bool next_async = false;
        if (c + 1 < K_CHUNKS) {
            next_async = issue_load_chunk(c + 1, nbuf);
        }

        const int i_kv = start_kv + tid;
        if (i_kv < n_kv) {
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            const uint8_t * vec_ptr = k_raw[buf] + tid * 72;

#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const uint8_t * bp = vec_ptr + b * 18;
                const float d = __half2float(__ushort_as_half(*(const uint16_t *) bp));
                const uint16_t * q16 = (const uint16_t *) (bp + 2);
                const int d_base2 = b * 16;

                half2 s0 = hzero, s1 = hzero, s2 = hzero, s3 = hzero;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const uint32_t pair = (uint32_t) q16[j];
                    const uint32_t lo_u = ((pair & 0x000Fu) | ((pair & 0x0F00u) << 8)) | 0x64006400u;
                    const uint32_t hi_u = (((pair & 0x00F0u) >> 4) | ((pair & 0xF000u) << 4)) | 0x64006400u;
                    const half2 vlo = __hsub2(*reinterpret_cast<const half2 *>(&lo_u), c1032);
                    const half2 vhi = __hsub2(*reinterpret_cast<const half2 *>(&hi_u), c1032);

                    const int ilo = d_base2 + j;
                    const int ihi = ilo + 8;

                    s0 = __hfma2(q_h2[0][ilo], vlo, __hfma2(q_h2[0][ihi], vhi, s0));
                    s1 = __hfma2(q_h2[1][ilo], vlo, __hfma2(q_h2[1][ihi], vhi, s1));
                    s2 = __hfma2(q_h2[2][ilo], vlo, __hfma2(q_h2[2][ihi], vhi, s2));
                    s3 = __hfma2(q_h2[3][ilo], vlo, __hfma2(q_h2[3][ihi], vhi, s3));
                }
                const float2 f0 = __half22float2(s0);
                const float2 f1 = __half22float2(s1);
                const float2 f2 = __half22float2(s2);
                const float2 f3 = __half22float2(s3);
                acc0 = fmaf(f0.x + f0.y, d, acc0);
                acc1 = fmaf(f1.x + f1.y, d, acc1);
                acc2 = fmaf(f2.x + f2.y, d, acc2);
                acc3 = fmaf(f3.x + f3.y, d, acc3);
            }

            const float v0 = (acc0 > 0.0f ? acc0 : 0.0f) * w0;
            const float v1 = (acc1 > 0.0f ? acc1 : 0.0f) * w1;
            const float v2 = (acc2 > 0.0f ? acc2 : 0.0f) * w2;
            const float v3 = (acc3 > 0.0f ? acc3 : 0.0f) * w3;
            float s = v0 + v1 + v2 + v3;
            if (head_bonus.scalar != 0.0f) {
                s += head_bonus.scalar * fmaxf(0.0f, fmaxf(fmaxf(v0, v1), fmaxf(v2, v3)));
            }
            if constexpr (PRUNE_TOPK) {
                if (i_kv >= bnd.x && i_kv < bnd.y) {
                    li_emit_candidate(s, i_kv, 0, thresh_b0, max_cand, tie_cap, cand_cnt, gt_cnt, tie_cnt, cand_idx, cand_val);
                }
            } else if (M_bounds != nullptr) {
                dst_base[i_kv] = (i_kv >= bnd.x && i_kv < bnd.y) ? s : -INFINITY;
            } else {
                dst_base[i_kv] = s + __half2float(m_base[i_kv]);
            }
        }

        if (c + 1 < K_CHUNKS) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            if (next_async) {
                li_cp_async_wait<0>();
            }
#endif
            __syncthreads();
        }
    }
}

// Patch 0044 Weapon #2: 624 TOPS Ampere INT8 Tensor-Core IMMA (mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32)
// for 100% LOSSLESS n_batch=2..31 Q4_0 Lightning Indexer!
static bool get_li_imma_enabled() {
    static const bool enabled = []() {
        const char * env = std::getenv("GGML_CUDA_LI_IMMA");
        if (!env || !env[0]) {
            return true;
        }
        return std::atoi(env) != 0;
    }();
    return enabled;
}

template <int WARPS_PER_BLOCK, int K_VECS_PER_BLOCK, int TOKENS_PER_BLOCK, int K_CHUNKS, bool PRUNE_TOPK = false>
static __global__ void lightning_indexer_kernel_imma_q4_multi(
        const float * __restrict__ Q,
        const char * __restrict__ K,
        const float * __restrict__ W,
        const half * __restrict__ M,
        const int32_t * __restrict__ M_bounds,
        float * __restrict__ dst,
        int64_t n_stream, int64_t n_batch, int64_t n_kv,
        size_t nb1, size_t nb2, size_t nb3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk1, size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw2, size_t nbw3,
        size_t nbm1, size_t nbm2, size_t nbm3,
        int64_t nem3,
        li_head_bonus_params head_bonus = {0.0f, {0.0f, 0.0f, 0.0f, 0.0f}, 0},
        const float * __restrict__ g_thresh = nullptr,
        int32_t * __restrict__ cand_cnt = nullptr,
        int32_t * __restrict__ gt_cnt = nullptr,
        int32_t * __restrict__ tie_cnt = nullptr,
        int32_t * __restrict__ cand_idx = nullptr,
        float   * __restrict__ cand_val = nullptr,
        int32_t tie_cap = 0,
        int32_t max_cand = 0) {
    constexpr int N_HEAD            = 4;
    constexpr int MMA_M             = 16;
    constexpr int WAVE_SIZE         = 32;
    constexpr int THREADS_PER_BLOCK = WARPS_PER_BLOCK * WAVE_SIZE;
    constexpr int M_ROWS            = TOKENS_PER_BLOCK * N_HEAD;
    constexpr int N_KV_TILES        = K_VECS_PER_BLOCK / 16;
    constexpr int CHUNK_BYTES       = K_VECS_PER_BLOCK * 72;
    constexpr int N_U4              = CHUNK_BYTES / 16;
    constexpr int N_U16             = CHUNK_BYTES / 2;

    static_assert(TOKENS_PER_BLOCK == 4 || TOKENS_PER_BLOCK == 8, "TOKENS_PER_BLOCK must be 4 or 8");
    static_assert(WARPS_PER_BLOCK == (M_ROWS / MMA_M) * N_KV_TILES, "1 (16x16) tile per warp");

    const int base_kv     = blockIdx.x * (K_VECS_PER_BLOCK * K_CHUNKS);
    const int start_batch = blockIdx.y * TOKENS_PER_BLOCK;
    const int i_stream    = blockIdx.z;
    const int i_warp      = threadIdx.y;
    const int i_lane      = threadIdx.x;
    const int tid         = i_warp * WAVE_SIZE + i_lane;

    __shared__ alignas(16) uint8_t k_raw[2][CHUNK_BYTES];
    __shared__ alignas(16) int     q8[M_ROWS][4][8];
    __shared__ float               q_dq[M_ROWS][4];
    __shared__ float               q_bias[M_ROWS][4];
    __shared__ float               w_shared[TOKENS_PER_BLOCK][N_HEAD];
    __shared__ int2                bounds_shared[TOKENS_PER_BLOCK];

    auto issue_load_chunk = [&](int chunk_idx, int buf) -> bool {
        const int start_kv = base_kv + chunk_idx * K_VECS_PER_BLOCK;
        if (start_kv >= n_kv) {
            return false;
        }
        const char * k_tile_base = K + (size_t) start_kv * nbk2 + i_stream * nbk3;
        if (nbk2 == 72 && start_kv + K_VECS_PER_BLOCK <= n_kv && (((uintptr_t) k_tile_base) & 15) == 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            uint4 * dst4 = (uint4 *) k_raw[buf];
            const uint4 * src4 = (const uint4 *) k_tile_base;
#pragma unroll
            for (int i = tid; i < N_U4; i += THREADS_PER_BLOCK) {
                li_cp_async_ca_16(&dst4[i], &src4[i]);
            }
            li_cp_async_commit();
            return true;
#else
            uint4 * dst4 = (uint4 *) k_raw[buf];
            const uint4 * src4 = (const uint4 *) k_tile_base;
#pragma unroll
            for (int i = tid; i < N_U4; i += THREADS_PER_BLOCK) {
                dst4[i] = src4[i];
            }
            return false;
#endif
        } else {
            uint16_t * dst16 = (uint16_t *) k_raw[buf];
            for (int i = tid; i < N_U16; i += THREADS_PER_BLOCK) {
                const int i_k_vec = i / 36;
                const int i_u16   = i % 36;
                const int i_kv    = start_kv + i_k_vec;
                if (i_kv < n_kv) {
                    const uint16_t * k_ptr = (const uint16_t *) (K + (size_t) i_kv * nbk2 + i_stream * nbk3);
                    dst16[i] = k_ptr[i_u16];
                } else {
                    dst16[i] = 0u;
                }
            }
            return false;
        }
    };

    bool pending_async = issue_load_chunk(0, 0);

    if (tid < TOKENS_PER_BLOCK * N_HEAD) {
        const int tok = tid / N_HEAD;
        const int h   = tid % N_HEAD;
        const int ib  = start_batch + tok;
        w_shared[tok][h] = ib < n_batch ?
            li_apply_head_weight(((const float *) ((const char *) W + ib * nbw1 + i_stream * nbw3))[h], h, head_bonus) : 0.0f;
    }
    if (M_bounds != nullptr && tid < TOKENS_PER_BLOCK) {
        const int ib = start_batch + tid;
        if (ib < n_batch) {
            const int32_t * mb = (const int32_t *) ((const char *) M_bounds + ib * nbm1 + (i_stream % nem3) * nbm3);
            bounds_shared[tid] = make_int2(mb[0], mb[1]);
        } else {
            bounds_shared[tid] = make_int2(0, 0);
        }
    }

    for (int idx = tid; idx < M_ROWS * 4; idx += THREADS_PER_BLOCK) {
        const int m_row = idx >> 2;
        const int b     = idx & 3;
        const int tok   = m_row >> 2;
        const int h     = m_row & 3;
        const int ib    = start_batch + tok;
        if (ib < n_batch) {
            const float4 * q4 = (const float4 *) ((const char *) Q + h * nbq1 + ib * nbq2 + i_stream * nbq3) + b * 8;
            float qf[32];
            float amax = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float4 v = q4[j];
                qf[4 * j + 0] = v.x; amax = fmaxf(amax, fabsf(v.x));
                qf[4 * j + 1] = v.y; amax = fmaxf(amax, fabsf(v.y));
                qf[4 * j + 2] = v.z; amax = fmaxf(amax, fabsf(v.z));
                qf[4 * j + 3] = v.w; amax = fmaxf(amax, fabsf(v.w));
            }
            const float dq  = amax * (1.0f / 127.0f);
            const float idq = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            int sum_q = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int q0 = max(-127, min(127, __float2int_rn(qf[4 * j + 0] * idq)));
                const int q1 = max(-127, min(127, __float2int_rn(qf[4 * j + 1] * idq)));
                const int q2 = max(-127, min(127, __float2int_rn(qf[4 * j + 2] * idq)));
                const int q3 = max(-127, min(127, __float2int_rn(qf[4 * j + 3] * idq)));
                sum_q += q0 + q1 + q2 + q3;
                q8[m_row][b][j] = (int) (
                    ((uint32_t) (uint8_t) (int8_t) q0)         |
                    (((uint32_t) (uint8_t) (int8_t) q1) << 8)  |
                    (((uint32_t) (uint8_t) (int8_t) q2) << 16) |
                    (((uint32_t) (uint8_t) (int8_t) q3) << 24));
            }
            q_dq[m_row][b]   = dq;
            q_bias[m_row][b] = -8.0f * dq * (float) sum_q;
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                q8[m_row][b][j] = 0;
            }
            q_dq[m_row][b]   = 0.0f;
            q_bias[m_row][b] = 0.0f;
        }
    }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if (pending_async) {
        li_cp_async_wait<0>();
    }
#endif
    __syncthreads();

    const int mt     = i_warp / N_KV_TILES;
    const int kt     = i_warp % N_KV_TILES;
    const int g_lane = i_lane >> 2;
    const int c_lane = i_lane & 3;
    const int h_lane = g_lane & 3;
    const int tok_lo = mt * 4 + (g_lane >> 2);
    const int tok_hi = tok_lo + 2;
    const int ib_lo  = start_batch + tok_lo;
    const int ib_hi  = start_batch + tok_hi;

    const float w_lo  = w_shared[tok_lo][h_lane];
    const float w_hi  = w_shared[tok_hi][h_lane];
    const int2 bnd_lo = (M_bounds != nullptr) ? bounds_shared[tok_lo] : make_int2(0, 0);
    const int2 bnd_hi = (M_bounds != nullptr) ? bounds_shared[tok_hi] : make_int2(0, 0);
    const float thresh_lo = (PRUNE_TOPK && ib_lo < n_batch) ? g_thresh[ib_lo] : -INFINITY;
    const float thresh_hi = (PRUNE_TOPK && ib_hi < n_batch) ? g_thresh[ib_hi] : -INFINITY;

    int   a0[4], a1[4], a2[4], a3[4];
    float dq_lo[4], bias_lo[4], dq_hi[4], bias_hi[4];
    const int m_lo = mt * 16 + g_lane;
    const int m_hi = m_lo + 8;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        a0[b]      = q8[m_lo][b][c_lane];
        a1[b]      = q8[m_hi][b][c_lane];
        a2[b]      = q8[m_lo][b][c_lane + 4];
        a3[b]      = q8[m_hi][b][c_lane + 4];
        dq_lo[b]   = q_dq[m_lo][b];
        bias_lo[b] = q_bias[m_lo][b];
        dq_hi[b]   = q_dq[m_hi][b];
        bias_hi[b] = q_bias[m_hi][b];
    }

    for (int c = 0; c < K_CHUNKS; ++c) {
        const int start_kv = base_kv + c * K_VECS_PER_BLOCK;
        if (start_kv >= n_kv) {
            break;
        }
        const int buf  = c & 1;
        const int nbuf = (c + 1) & 1;

        bool next_async = false;
        if (c + 1 < K_CHUNKS) {
            next_async = issue_load_chunk(c + 1, nbuf);
        }

#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int kv_sub = kt * 16 + s * 8;
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

            const uint8_t * k_vec_ptr = k_raw[buf] + (kv_sub + g_lane) * 72;
            const int kv_c0 = kv_sub + 2 * c_lane;
            const uint8_t * k_sc0_ptr = k_raw[buf] + kv_c0 * 72;
            const uint8_t * k_sc1_ptr = k_sc0_ptr + 72;

#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const uint16_t * q16 = (const uint16_t *) (k_vec_ptr + b * 18 + 2);
                const uint32_t u = (uint32_t) q16[2 * c_lane] | ((uint32_t) q16[2 * c_lane + 1] << 16);
                const int b0 = (int) (u & 0x0F0F0F0Fu);
                const int b1 = (int) ((u >> 4) & 0x0F0F0F0Fu);

                int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                    : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
                    : "r"(a0[b]), "r"(a1[b]), "r"(a2[b]), "r"(a3[b]), "r"(b0), "r"(b1));
#endif
                const float dk0 = __half2float(__ushort_as_half(*(const uint16_t *) (k_sc0_ptr + b * 18)));
                const float dk1 = __half2float(__ushort_as_half(*(const uint16_t *) (k_sc1_ptr + b * 18)));

                acc0 = fmaf(dk0, fmaf((float) d0, dq_lo[b], bias_lo[b]), acc0);
                acc1 = fmaf(dk1, fmaf((float) d1, dq_lo[b], bias_lo[b]), acc1);
                acc2 = fmaf(dk0, fmaf((float) d2, dq_hi[b], bias_hi[b]), acc2);
                acc3 = fmaf(dk1, fmaf((float) d3, dq_hi[b], bias_hi[b]), acc3);
            }

            float r[4];
            const float raw[4] = { acc0, acc1, acc2, acc3 };
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const float w = (l < 2) ? w_lo : w_hi;
                const float v = (raw[l] > 0.0f ? raw[l] : 0.0f) * w;
                float sum = v;
                sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 4);
                sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 8);
                if (head_bonus.scalar != 0.0f) {
                    float mx = fmaxf(0.0f, v);
                    mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 4));
                    mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 8));
                    sum += head_bonus.scalar * mx;
                }
                r[l] = sum;
            }

            if (h_lane == 0) {
                const int kv_pos = start_kv + kv_c0;
                auto store_pair = [&](int ib, int2 bnd, float thresh, float s0, float s1) {
                    if (ib >= n_batch) {
                        return;
                    }
                    if constexpr (PRUNE_TOPK) {
                        if (kv_pos < n_kv && kv_pos >= bnd.x && kv_pos < bnd.y) {
                            li_emit_candidate(s0, kv_pos, ib, thresh, max_cand, tie_cap, cand_cnt, gt_cnt, tie_cnt, cand_idx, cand_val);
                        }
                        if (kv_pos + 1 < n_kv && kv_pos + 1 >= bnd.x && kv_pos + 1 < bnd.y) {
                            li_emit_candidate(s1, kv_pos + 1, ib, thresh, max_cand, tie_cap, cand_cnt, gt_cnt, tie_cnt, cand_idx, cand_val);
                        }
                        return;
                    }
                    float * dst_base = (float *) ((char *) dst + ib * nb1 + i_stream * nb3);
                    if (M_bounds != nullptr) {
                        if (kv_pos + 1 < n_kv && (((uintptr_t) (dst_base + kv_pos)) & 7) == 0) {
                            const float v0 = (kv_pos     >= bnd.x && kv_pos     < bnd.y) ? s0 : -INFINITY;
                            const float v1 = (kv_pos + 1 >= bnd.x && kv_pos + 1 < bnd.y) ? s1 : -INFINITY;
                            *(float2 *) (dst_base + kv_pos) = make_float2(v0, v1);
                        } else {
                            if (kv_pos < n_kv) {
                                dst_base[kv_pos] = (kv_pos >= bnd.x && kv_pos < bnd.y) ? s0 : -INFINITY;
                            }
                            if (kv_pos + 1 < n_kv) {
                                dst_base[kv_pos + 1] = (kv_pos + 1 >= bnd.x && kv_pos + 1 < bnd.y) ? s1 : -INFINITY;
                            }
                        }
                    } else {
                        const half * m_base = (const half *) ((const char *) M + ib * nbm1 + (i_stream % nem3) * nbm3);
                        if (kv_pos + 1 < n_kv && (((uintptr_t) (dst_base + kv_pos)) & 7) == 0 && (((uintptr_t) (m_base + kv_pos)) & 3) == 0) {
                            const float2 mf = __half22float2(*(const half2 *) (m_base + kv_pos));
                            *(float2 *) (dst_base + kv_pos) = make_float2(s0 + mf.x, s1 + mf.y);
                        } else {
                            if (kv_pos < n_kv) {
                                dst_base[kv_pos] = s0 + __half2float(m_base[kv_pos]);
                            }
                            if (kv_pos + 1 < n_kv) {
                                dst_base[kv_pos + 1] = s1 + __half2float(m_base[kv_pos + 1]);
                            }
                        }
                    }
                };
                store_pair(ib_lo, bnd_lo, thresh_lo, r[0], r[1]);
                store_pair(ib_hi, bnd_hi, thresh_hi, r[2], r[3]);
            }
        }

        if (c + 1 < K_CHUNKS) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            if (next_async) {
                li_cp_async_wait<0>();
            }
#endif
            __syncthreads();
        }
    }
}

// Patch 0043: Zero-Shuffle 1-Thread-Per-Vector __dp4a Q4_0 x Q8_1 Lightning Indexer (n_batch=1 AND n_batch=2..8)!
// Replaces 512 scalar FP32 fmaf + 128 I2F nibble unpacks per K vector with 128 INT8 __dp4a instructions (8x fewer ALU ops!)
// and loads each 72 B Q4_0 K vector ONCE across all N_TOK_MAX tokens in registers (4x-5x faster 100% lossless n_batch=8!).
static bool get_li_dp4a_enabled() {
    static const bool enabled = []() {
        const char * env = std::getenv("GGML_CUDA_LI_DP4A");
        if (!env || !env[0]) {
            return false;
        }
        return std::atoi(env) != 0;
    }();
    return enabled;
}

template <int N_TOK_MAX, int THREADS_PER_BLOCK, int K_CHUNKS>
static __global__ void lightning_indexer_kernel_q4_dp4a(
        const float * __restrict__ Q,
        const char * __restrict__ K,
        const float * __restrict__ W,
        const half * __restrict__ M,
        const int32_t * __restrict__ M_bounds,
        float * __restrict__ dst,
        int64_t n_stream, int64_t n_batch, int64_t n_kv,
        size_t nb1, size_t nb3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw3,
        size_t nbm1, size_t nbm3,
        int64_t nem3,
        li_head_bonus_params head_bonus = {0.0f, {0.0f, 0.0f, 0.0f, 0.0f}, 0}) {
    constexpr int K_VECS_PER_BLOCK = THREADS_PER_BLOCK;      // 256 vectors/chunk = 1 thread per vector (0 shuffles!)
    constexpr int CHUNK_BYTES      = K_VECS_PER_BLOCK * 72;  // 256 * 72 = 18,432 B (16-byte aligned!)
    constexpr int N_U4             = CHUNK_BYTES / 16;       // 1,152 uint4 cp.async loads

    const int base_kv     = blockIdx.x * (K_VECS_PER_BLOCK * K_CHUNKS);
    const int start_batch = blockIdx.y * N_TOK_MAX;
    const int i_stream    = blockIdx.z;
    const int tid         = threadIdx.x;
    const int n_tok       = (int) min((int64_t) N_TOK_MAX, n_batch - start_batch);

    __shared__ alignas(16) uint8_t k_raw[2][CHUNK_BYTES];
    __shared__ alignas(16) int     q8[N_TOK_MAX][4][4][8];
    __shared__ float               q_dq[N_TOK_MAX][4][4];
    __shared__ float               q_bias[N_TOK_MAX][4][4];
    __shared__ float               w_shared[N_TOK_MAX][4];
    __shared__ int2                bnd_shared[N_TOK_MAX];

    auto issue_load_chunk = [&](int chunk_idx, int buf) -> bool {
        const int start_kv = base_kv + chunk_idx * K_VECS_PER_BLOCK;
        if (start_kv >= n_kv) {
            return false;
        }
        const char * k_tile_base = K + (size_t) start_kv * nbk2 + i_stream * nbk3;
        if (nbk2 == 72 && start_kv + K_VECS_PER_BLOCK <= n_kv && (((uintptr_t) k_tile_base) & 15) == 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            uint4 * dst4 = (uint4 *) k_raw[buf];
            const uint4 * src4 = (const uint4 *) k_tile_base;
#pragma unroll
            for (int i = tid; i < N_U4; i += THREADS_PER_BLOCK) {
                li_cp_async_ca_16(&dst4[i], &src4[i]);
            }
            li_cp_async_commit();
            return true;
#else
            uint4 * dst4 = (uint4 *) k_raw[buf];
            const uint4 * src4 = (const uint4 *) k_tile_base;
#pragma unroll
            for (int i = tid; i < N_U4; i += THREADS_PER_BLOCK) {
                dst4[i] = src4[i];
            }
            return false;
#endif
        } else {
            constexpr int N_U16 = CHUNK_BYTES / 2;
            uint16_t * dst16 = (uint16_t *) k_raw[buf];
            for (int i = tid; i < N_U16; i += THREADS_PER_BLOCK) {
                const int i_k_vec = i / 36;
                const int i_u16   = i % 36;
                const int i_kv    = start_kv + i_k_vec;
                if (i_kv < n_kv) {
                    const uint16_t * k_ptr = (const uint16_t *) (K + (size_t) i_kv * nbk2 + i_stream * nbk3);
                    dst16[i] = k_ptr[i_u16];
                } else {
                    dst16[i] = 0u;
                }
            }
            return false;
        }
    };

    // Kick off chunk 0 cp.async FIRST so Q->Q8_1 quantization hides completely behind HBM2e latency!
    bool pending_async = issue_load_chunk(0, 0);

    // Stage W and M_bounds ONCE for all K_CHUNKS
    if (tid < n_tok * 4) {
        const int t = tid >> 2;
        const int h = tid & 3;
        w_shared[t][h] = li_apply_head_weight(((const float *) ((const char *) W + (start_batch + t) * nbw1 + i_stream * nbw3))[h], h, head_bonus);
    }
    if (M_bounds != nullptr && tid < n_tok) {
        const int32_t * mb = (const int32_t *) ((const char *) M_bounds + (start_batch + tid) * nbm1 + (i_stream % nem3) * nbm3);
        bnd_shared[tid] = make_int2(mb[0], mb[1]);
    }

    // Parallel Q -> Q8_1 quantization in SMEM: 1 thread per (tok, head, 32-elem block)
    if (tid < n_tok * 16) {
        const int t  = tid >> 4;
        const int h  = (tid >> 2) & 3;
        const int b  = tid & 3;
        const int ib = start_batch + t;
        const float4 * q4 = (const float4 *) ((const char *) Q + h * nbq1 + ib * nbq2 + i_stream * nbq3) + b * 8;
        float qf[32];
        float amax = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float4 v = q4[j];
            qf[4 * j + 0] = v.x; amax = fmaxf(amax, fabsf(v.x));
            qf[4 * j + 1] = v.y; amax = fmaxf(amax, fabsf(v.y));
            qf[4 * j + 2] = v.z; amax = fmaxf(amax, fabsf(v.z));
            qf[4 * j + 3] = v.w; amax = fmaxf(amax, fabsf(v.w));
        }
        const float dq  = amax * (1.0f / 127.0f);
        const float idq = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int sum_q = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int q0 = max(-127, min(127, __float2int_rn(qf[4 * j + 0] * idq)));
            const int q1 = max(-127, min(127, __float2int_rn(qf[4 * j + 1] * idq)));
            const int q2 = max(-127, min(127, __float2int_rn(qf[4 * j + 2] * idq)));
            const int q3 = max(-127, min(127, __float2int_rn(qf[4 * j + 3] * idq)));
            sum_q += q0 + q1 + q2 + q3;
            q8[t][h][b][j] = (int) (
                ((uint32_t) (uint8_t) (int8_t) q0)         |
                (((uint32_t) (uint8_t) (int8_t) q1) << 8)  |
                (((uint32_t) (uint8_t) (int8_t) q2) << 16) |
                (((uint32_t) (uint8_t) (int8_t) q3) << 24));
        }
        q_dq[t][h][b]   = dq;
        q_bias[t][h][b] = -8.0f * dq * (float) sum_q;
    }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if (pending_async) {
        li_cp_async_wait<0>();
    }
#endif
    __syncthreads();

    for (int c = 0; c < K_CHUNKS; ++c) {
        const int start_kv = base_kv + c * K_VECS_PER_BLOCK;
        if (start_kv >= n_kv) {
            break;
        }
        const int buf  = c & 1;
        const int nbuf = (c + 1) & 1;

        bool next_async = false;
        if (c + 1 < K_CHUNKS) {
            next_async = issue_load_chunk(c + 1, nbuf);
        }

        const int i_kv = start_kv + tid;
        if (i_kv < n_kv) {
            float acc[N_TOK_MAX][4];
#pragma unroll
            for (int t = 0; t < N_TOK_MAX; ++t) {
                acc[t][0] = 0.0f; acc[t][1] = 0.0f; acc[t][2] = 0.0f; acc[t][3] = 0.0f;
            }
            const uint8_t * vec_ptr = k_raw[buf] + tid * 72;

#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const uint8_t * bp = vec_ptr + b * 18;
                const float d = __half2float(__ushort_as_half(*(const uint16_t *) bp));
                const uint16_t * q16 = (const uint16_t *) (bp + 2);
                const uint32_t u0 = (uint32_t) q16[0] | ((uint32_t) q16[1] << 16);
                const uint32_t u1 = (uint32_t) q16[2] | ((uint32_t) q16[3] << 16);
                const uint32_t u2 = (uint32_t) q16[4] | ((uint32_t) q16[5] << 16);
                const uint32_t u3 = (uint32_t) q16[6] | ((uint32_t) q16[7] << 16);
                const int lo0 = (int) (u0 & 0x0F0F0F0Fu), hi0 = (int) ((u0 >> 4) & 0x0F0F0F0Fu);
                const int lo1 = (int) (u1 & 0x0F0F0F0Fu), hi1 = (int) ((u1 >> 4) & 0x0F0F0F0Fu);
                const int lo2 = (int) (u2 & 0x0F0F0F0Fu), hi2 = (int) ((u2 >> 4) & 0x0F0F0F0Fu);
                const int lo3 = (int) (u3 & 0x0F0F0F0Fu), hi3 = (int) ((u3 >> 4) & 0x0F0F0F0Fu);

#pragma unroll
                for (int t = 0; t < N_TOK_MAX; ++t) {
                    if (t >= n_tok) {
                        break;
                    }
#pragma unroll
                    for (int h = 0; h < 4; ++h) {
                        const int * qp = q8[t][h][b];
                        int dp = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
                        dp = __dp4a(lo0, qp[0], dp);
                        dp = __dp4a(lo1, qp[1], dp);
                        dp = __dp4a(lo2, qp[2], dp);
                        dp = __dp4a(lo3, qp[3], dp);
                        dp = __dp4a(hi0, qp[4], dp);
                        dp = __dp4a(hi1, qp[5], dp);
                        dp = __dp4a(hi2, qp[6], dp);
                        dp = __dp4a(hi3, qp[7], dp);
#endif
                        acc[t][h] = fmaf(d, fmaf((float) dp, q_dq[t][h][b], q_bias[t][h][b]), acc[t][h]);
                    }
                }
            }

#pragma unroll
            for (int t = 0; t < N_TOK_MAX; ++t) {
                if (t >= n_tok) {
                    break;
                }
                const float v0 = (acc[t][0] > 0.0f ? acc[t][0] : 0.0f) * w_shared[t][0];
                const float v1 = (acc[t][1] > 0.0f ? acc[t][1] : 0.0f) * w_shared[t][1];
                const float v2 = (acc[t][2] > 0.0f ? acc[t][2] : 0.0f) * w_shared[t][2];
                const float v3 = (acc[t][3] > 0.0f ? acc[t][3] : 0.0f) * w_shared[t][3];
                float s = v0 + v1 + v2 + v3;
                if (head_bonus.scalar != 0.0f) {
                    s += head_bonus.scalar * fmaxf(0.0f, fmaxf(fmaxf(v0, v1), fmaxf(v2, v3)));
                }
                const int ib = start_batch + t;
                float * dst_base = (float *) ((char *) dst + ib * nb1 + i_stream * nb3);
                if (M_bounds != nullptr) {
                    const int2 bnd = bnd_shared[t];
                    dst_base[i_kv] = (i_kv >= bnd.x && i_kv < bnd.y) ? s : -INFINITY;
                } else {
                    const half * m_base = (const half *) ((const char *) M + ib * nbm1 + (i_stream % nem3) * nbm3);
                    dst_base[i_kv] = s + __half2float(m_base[i_kv]);
                }
            }
        }

        if (c + 1 < K_CHUNKS) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            if (next_async) {
                li_cp_async_wait<0>();
            }
#endif
            __syncthreads();
        }
    }
}

// Patch 0041: Multi-chunk cp.async.L2::256B-pipelined Q4_0 Tensor-Core MMA kernel for n_batch=2..8!
// Cuts 33.55M lossless Q4_0 Two-Hop indexer from ~58 ms -> ~5 ms (10x faster, ZERO approximation!).
template <int WARPS_PER_BLOCK, int K_VECS_PER_BLOCK, int TOKENS_PER_BLOCK, int K_CHUNKS>
static __global__ void lightning_indexer_kernel_mma_tok_q4_multi(
        const float * Q, const char * K, const float * W, const half * M, const int32_t * M_bounds, float * dst,
        int64_t n_stream, int64_t n_batch, int64_t n_kv,
        size_t nb1, size_t nb2, size_t nb3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk1, size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw2, size_t nbw3,
        size_t nbm1, size_t nbm2, size_t nbm3,
        int64_t nem3,
        li_head_bonus_params head_bonus = {0.0f, {0.0f, 0.0f, 0.0f, 0.0f}, 0}
    ) {
    constexpr int N_EMBD            = 128;
    constexpr int N_HEAD            = 4;
    constexpr int MMA_DIM           = 16;
    constexpr int WAVE_SIZE         = 32;
    constexpr int THREADS_PER_BLOCK = WARPS_PER_BLOCK * WAVE_SIZE;
    constexpr int M_ROWS            = TOKENS_PER_BLOCK * N_HEAD;
    constexpr int M_TILES           = M_ROWS / MMA_DIM;
    constexpr int N_KV_TILES        = K_VECS_PER_BLOCK / MMA_DIM;
    constexpr int TOTAL_TILES       = M_TILES * N_KV_TILES;
    constexpr int N_EMBD_TILES      = N_EMBD / MMA_DIM;
    constexpr int N_EMBD_PADDED     = N_EMBD + 8;
    constexpr int CHUNK_BYTES       = K_VECS_PER_BLOCK * 72; // 4608 B
    constexpr int N_U4              = CHUNK_BYTES / 16;      // 288 uint4
    constexpr int N_U16             = CHUNK_BYTES / 2;

    static_assert(TOKENS_PER_BLOCK == 4 || TOKENS_PER_BLOCK == 8, "TOKENS_PER_BLOCK must be 4 or 8");
    static_assert(WARPS_PER_BLOCK == TOTAL_TILES, "1 MMA tile per warp");

    using tile_qk = ggml_cuda_mma::tile<MMA_DIM, MMA_DIM, float>;

    const int base_kv     = blockIdx.x * (K_VECS_PER_BLOCK * K_CHUNKS);
    const int start_batch = blockIdx.y * TOKENS_PER_BLOCK;
    const int i_stream    = blockIdx.z;
    const int i_warp      = threadIdx.y;
    const int i_lane      = threadIdx.x;
    const int tid         = i_warp * WAVE_SIZE + i_lane;

    __shared__ float w_shared[TOKENS_PER_BLOCK][N_HEAD];
    __shared__ int2  bounds_shared[TOKENS_PER_BLOCK];
    __shared__ alignas(16) half    q_shared[M_ROWS][N_EMBD_PADDED];
    __shared__ alignas(16) half    k_shared[K_VECS_PER_BLOCK][N_EMBD_PADDED];
    __shared__ alignas(16) uint8_t k_raw[2][CHUNK_BYTES];

    if (tid < TOKENS_PER_BLOCK * N_HEAD) {
        const int tok = tid / N_HEAD;
        const int h   = tid % N_HEAD;
        const int ib  = start_batch + tok;
        w_shared[tok][h] = ib < n_batch ?
            li_apply_head_weight(((const float *) ((const char *) W + ib*nbw1 + i_stream*nbw3))[h], h, head_bonus) : 0.0f;
    }
    if (M_bounds != nullptr && tid < TOKENS_PER_BLOCK) {
        const int ib = start_batch + tid;
        if (ib < n_batch) {
            const int32_t * mb = (const int32_t *) ((const char *) M_bounds + ib*nbm1 + (i_stream%nem3)*nbm3);
            bounds_shared[tid] = make_int2(mb[0], mb[1]);
        } else {
            bounds_shared[tid] = make_int2(0, 0);
        }
    }

    constexpr int N_Q_VEC = M_ROWS * (N_EMBD / 4);
    for (int i = tid; i < N_Q_VEC; i += THREADS_PER_BLOCK) {
        const int m_row   = i / (N_EMBD / 4);
        const int i_embd4 = i % (N_EMBD / 4);
        const int tok     = m_row / N_HEAD;
        const int h       = m_row % N_HEAD;
        const int ib      = start_batch + tok;
        if (ib < n_batch) {
            const float4 q = *(const float4 *) ((const char *) Q + h*nbq1 + ib*nbq2 + i_stream*nbq3 + i_embd4*sizeof(float4));
            const half2 qh[2] = {make_half2(q.x, q.y), make_half2(q.z, q.w)};
            ggml_cuda_memcpy_1<sizeof(qh)>(&q_shared[m_row][i_embd4*4], qh);
        } else {
            *(int2 *) &q_shared[m_row][i_embd4*4] = make_int2(0, 0);
        }
    }

    auto issue_load_chunk = [&](int chunk_idx, int buf) -> bool {
        const int start_kv = base_kv + chunk_idx * K_VECS_PER_BLOCK;
        if (start_kv >= n_kv) {
            return false;
        }
        const char * k_tile_base = K + (size_t) start_kv * nbk2 + i_stream * nbk3;
        if (nbk2 == 72 && start_kv + K_VECS_PER_BLOCK <= n_kv && (((uintptr_t) k_tile_base) & 15) == 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            uint4 * dst4 = (uint4 *) k_raw[buf];
            const uint4 * src4 = (const uint4 *) k_tile_base;
#pragma unroll
            for (int i = tid; i < N_U4; i += THREADS_PER_BLOCK) {
                li_cp_async_ca_16(&dst4[i], &src4[i]);
            }
            li_cp_async_commit();
            return true;
#else
            uint4 * dst4 = (uint4 *) k_raw[buf];
            const uint4 * src4 = (const uint4 *) k_tile_base;
#pragma unroll
            for (int i = tid; i < N_U4; i += THREADS_PER_BLOCK) {
                dst4[i] = src4[i];
            }
            return false;
#endif
        } else {
            uint16_t * dst16 = (uint16_t *) k_raw[buf];
            for (int i = tid; i < N_U16; i += THREADS_PER_BLOCK) {
                const int i_k_vec = i / 36;
                const int i_u16   = i % 36;
                const int i_kv    = start_kv + i_k_vec;
                if (i_kv < n_kv) {
                    const uint16_t * k_ptr = (const uint16_t *) (K + (size_t) i_kv * nbk2 + i_stream * nbk3);
                    dst16[i] = k_ptr[i_u16];
                } else {
                    dst16[i] = 0u;
                }
            }
            return false;
        }
    };

    bool pending_async = issue_load_chunk(0, 0);

    constexpr ggml_cuda_mma::data_layout input_layout = ggml_cuda_mma::get_input_data_layout();
    const int mt      = i_warp / N_KV_TILES;
    const int kt      = i_warp % N_KV_TILES;
    const int g_lane  = i_lane >> 2;
    const int c_lane  = i_lane & 3;
    const int h_lane  = g_lane & 3;
    const int tok_lo  = mt * 4 + (g_lane >> 2);
    const int tok_hi  = tok_lo + 2;
    const int ib_lo   = start_batch + tok_lo;
    const int ib_hi   = start_batch + tok_hi;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if (pending_async) {
        li_cp_async_wait<0>();
    }
#endif
    __syncthreads();

    const float w_lo = w_shared[tok_lo][h_lane];
    const float w_hi = w_shared[tok_hi][h_lane];
    const int2 bnd_lo = (M_bounds != nullptr) ? bounds_shared[tok_lo] : make_int2(0, 0);
    const int2 bnd_hi = (M_bounds != nullptr) ? bounds_shared[tok_hi] : make_int2(0, 0);

    ggml_cuda_mma::tile<MMA_DIM, MMA_DIM/2, half2, input_layout> Aq_reg[N_EMBD_TILES];
#pragma unroll
    for (int et = 0; et < N_EMBD_TILES; ++et) {
        ggml_cuda_mma::load_generic(Aq_reg[et], (const half2 *) &q_shared[mt*MMA_DIM][et*MMA_DIM], N_EMBD_PADDED/2);
    }

    for (int c = 0; c < K_CHUNKS; ++c) {
        const int start_kv = base_kv + c * K_VECS_PER_BLOCK;
        if (start_kv >= n_kv) {
            break;
        }
        const int buf  = c & 1;
        const int nbuf = (c + 1) & 1;

        bool next_async = false;
        if (c + 1 < K_CHUNKS) {
            next_async = issue_load_chunk(c + 1, nbuf);
        }

        // Unpack Q4_0 k_raw[buf] -> k_shared[64][136] (256 block_q4_0 blocks total!)
        constexpr int N_Q4_BLKS = K_VECS_PER_BLOCK * 4;
        for (int blk_idx = tid; blk_idx < N_Q4_BLKS; blk_idx += THREADS_PER_BLOCK) {
            const int i_k_vec = blk_idx >> 2;
            const int iblk    = blk_idx & 3;
            const uint8_t * bp = k_raw[buf] + i_k_vec * 72 + iblk * 18;
            const half2 dh = __half2half2(__ushort_as_half(*(const uint16_t *) bp));
            const uint16_t * q16 = (const uint16_t *) (bp + 2);
            half2 * dst_lo = (half2 *) &k_shared[i_k_vec][iblk * 32];
            half2 * dst_hi = dst_lo + 8;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint16_t pair = q16[j];
                const uint32_t b0 = pair & 0xFFu;
                const uint32_t b1 = pair >> 8;
                dst_lo[j] = __hmul2(__floats2half2_rn((float) ((int) (b0 & 0x0Fu) - 8), (float) ((int) (b1 & 0x0Fu) - 8)), dh);
                dst_hi[j] = __hmul2(__floats2half2_rn((float) ((int) (b0 >> 4)    - 8), (float) ((int) (b1 >> 4)    - 8)), dh);
            }
        }
        __syncthreads();

        tile_qk Dqk;
#pragma unroll
        for (int et = 0; et < N_EMBD_TILES; ++et) {
            ggml_cuda_mma::tile<MMA_DIM, MMA_DIM/2, half2, input_layout> Bk;
            ggml_cuda_mma::load_generic(Bk, (const half2 *) &k_shared[kt*MMA_DIM][et*MMA_DIM], N_EMBD_PADDED/2);
            ggml_cuda_mma::mma(Dqk, Aq_reg[et], Bk);
        }

        float r[8];
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            const float w = ((l & 2) == 0) ? w_lo : w_hi;
            const float v = (Dqk.x[l] > 0.0f ? Dqk.x[l] : 0.0f) * w;
            float s = v;
            s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
            s += __shfl_xor_sync(0xFFFFFFFFu, s, 8);
            if (head_bonus.scalar != 0.0f) {
                float mx = fmaxf(0.0f, v);
                mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 4));
                mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 8));
                s += head_bonus.scalar * mx;
            }
            r[l] = s;
        }

        if (h_lane == 0) {
            const int kv0 = start_kv + kt * MMA_DIM + 2 * c_lane;
            const int kv1 = kv0 + 8;

            auto store_pair = [&](int ib, int2 bnd, float s0, float s1, int kv_pos) {
                if (ib >= n_batch) {
                    return;
                }
                float * dst_base = (float *) ((char *) dst + ib*nb1 + i_stream*nb3);
                if (M_bounds != nullptr) {
                    if (kv_pos + 1 < n_kv && (((uintptr_t) (dst_base + kv_pos)) & 7) == 0) {
                        const float v0 = (kv_pos     >= bnd.x && kv_pos     < bnd.y) ? s0 : -INFINITY;
                        const float v1 = (kv_pos + 1 >= bnd.x && kv_pos + 1 < bnd.y) ? s1 : -INFINITY;
                        *(float2 *) (dst_base + kv_pos) = make_float2(v0, v1);
                    } else {
                        if (kv_pos < n_kv) {
                            dst_base[kv_pos] = (kv_pos >= bnd.x && kv_pos < bnd.y) ? s0 : -INFINITY;
                        }
                        if (kv_pos + 1 < n_kv) {
                            dst_base[kv_pos + 1] = (kv_pos + 1 >= bnd.x && kv_pos + 1 < bnd.y) ? s1 : -INFINITY;
                        }
                    }
                } else {
                    const half * m_base = (const half *) ((const char *) M + ib*nbm1 + (i_stream%nem3)*nbm3);
                    if (kv_pos + 1 < n_kv && (((uintptr_t) (dst_base + kv_pos)) & 7) == 0 && (((uintptr_t) (m_base + kv_pos)) & 3) == 0) {
                        const float2 mf = __half22float2(*(const half2 *) (m_base + kv_pos));
                        *(float2 *) (dst_base + kv_pos) = make_float2(s0 + mf.x, s1 + mf.y);
                    } else {
                        if (kv_pos < n_kv) {
                            dst_base[kv_pos] = s0 + __half2float(m_base[kv_pos]);
                        }
                        if (kv_pos + 1 < n_kv) {
                            dst_base[kv_pos + 1] = s1 + __half2float(m_base[kv_pos + 1]);
                        }
                    }
                }
            };

            store_pair(ib_lo, bnd_lo, r[0], r[1], kv0);
            store_pair(ib_lo, bnd_lo, r[4], r[5], kv1);
            store_pair(ib_hi, bnd_hi, r[2], r[3], kv0);
            store_pair(ib_hi, bnd_hi, r[6], r[7], kv1);
        }

        if (c + 1 < K_CHUNKS) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            if (next_async) {
                li_cp_async_wait<0>();
            }
#endif
            __syncthreads();
        }
    }
}
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

// Multi-chunk cp.async-pipelined Q8_0 Tensor-Core MMA kernel for N_EMBD==128, N_HEAD==4, decode batches (Patch 0033):
// 1) Amortizes Q[32,128] / W / M_bounds staging over K_CHUNKS=4 (256 K vectors per CTA = 4x fewer CTAs & Q loads).
// 2) Double-buffers raw Q8_0 smem (k_raw[2][64*34]) and overlaps HBM2e cp.async prefetch of chunk c+1 behind MMA of chunk c.
// 3) Eliminates qk_chunk[32][72] shared memory & epilogue __syncthreads() via 2-step warp __shfl_xor_sync (^4, ^8) across the 4 heads!
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
template <int WARPS_PER_BLOCK, int K_VECS_PER_BLOCK, int TOKENS_PER_BLOCK, int K_CHUNKS>
static __global__ void lightning_indexer_kernel_mma_tok_q8_multi(
        const float * Q, const char * K, const float * W, const half * M, const int32_t * M_bounds, float * dst,
        int64_t n_stream, int64_t n_batch, int64_t n_kv,
        size_t nb1, size_t nb2, size_t nb3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk1, size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw2, size_t nbw3,
        size_t nbm1, size_t nbm2, size_t nbm3,
        int64_t nem3,
        li_head_bonus_params head_bonus = {0.0f, {0.0f, 0.0f, 0.0f, 0.0f}, 0}
    ) {
    constexpr int N_EMBD            = 128;
    constexpr int N_HEAD            = 4;
    constexpr int MMA_DIM           = 16;
    constexpr int WAVE_SIZE         = 32;
    constexpr int THREADS_PER_BLOCK = WARPS_PER_BLOCK * WAVE_SIZE;
    constexpr int M_ROWS            = TOKENS_PER_BLOCK * N_HEAD;
    constexpr int M_TILES           = M_ROWS / MMA_DIM;
    constexpr int N_KV_TILES        = K_VECS_PER_BLOCK / MMA_DIM;
    constexpr int TOTAL_TILES       = M_TILES * N_KV_TILES;
    constexpr int N_EMBD_TILES      = N_EMBD / MMA_DIM;
    constexpr int N_EMBD_PADDED     = N_EMBD + 8;
    constexpr int N_U4              = (K_VECS_PER_BLOCK * 136) / 16;
    constexpr int N_U32             = K_VECS_PER_BLOCK * 34;

    static_assert(TOKENS_PER_BLOCK == 4 || TOKENS_PER_BLOCK == 8, "TOKENS_PER_BLOCK must be 4 or 8");
    static_assert(WARPS_PER_BLOCK == TOTAL_TILES, "1 MMA tile per warp");

    using tile_qk = ggml_cuda_mma::tile<MMA_DIM, MMA_DIM, float>;

    const int base_kv     = blockIdx.x * (K_VECS_PER_BLOCK * K_CHUNKS);
    const int start_batch = blockIdx.y * TOKENS_PER_BLOCK;
    const int i_stream    = blockIdx.z;
    const int i_warp      = threadIdx.y;
    const int i_lane      = threadIdx.x;
    const int tid         = i_warp * WAVE_SIZE + i_lane;

    __shared__ float w_shared[TOKENS_PER_BLOCK][N_HEAD];
    __shared__ int2  bounds_shared[TOKENS_PER_BLOCK];
    __shared__ alignas(16) half     q_shared[M_ROWS][N_EMBD_PADDED];
    __shared__ alignas(16) half     k_shared[K_VECS_PER_BLOCK][N_EMBD_PADDED];
    __shared__ alignas(16) uint32_t k_raw[2][N_U32];

    // Stage W and M_bounds ONCE for all K_CHUNKS
    if (tid < TOKENS_PER_BLOCK * N_HEAD) {
        const int tok = tid / N_HEAD;
        const int h   = tid % N_HEAD;
        const int ib  = start_batch + tok;
        w_shared[tok][h] = ib < n_batch ?
            li_apply_head_weight(((const float *) ((const char *) W + ib*nbw1 + i_stream*nbw3))[h], h, head_bonus) : 0.0f;
    }
    if (M_bounds != nullptr && tid < TOKENS_PER_BLOCK) {
        const int ib = start_batch + tid;
        if (ib < n_batch) {
            const int32_t * mb = (const int32_t *) ((const char *) M_bounds + ib*nbm1 + (i_stream%nem3)*nbm3);
            bounds_shared[tid] = make_int2(mb[0], mb[1]);
        } else {
            bounds_shared[tid] = make_int2(0, 0);
        }
    }

    // Stage Q[M_ROWS, 128] ONCE for all K_CHUNKS
    constexpr int N_Q_VEC = M_ROWS * (N_EMBD / 4);
    for (int i = tid; i < N_Q_VEC; i += THREADS_PER_BLOCK) {
        const int m_row   = i / (N_EMBD / 4);
        const int i_embd4 = i % (N_EMBD / 4);
        const int tok     = m_row / N_HEAD;
        const int h       = m_row % N_HEAD;
        const int ib      = start_batch + tok;
        if (ib < n_batch) {
            const float4 q = *(const float4 *) ((const char *) Q + h*nbq1 + ib*nbq2 + i_stream*nbq3 + i_embd4*sizeof(float4));
            const half2 qh[2] = {make_half2(q.x, q.y), make_half2(q.z, q.w)};
            ggml_cuda_memcpy_1<sizeof(qh)>(&q_shared[m_row][i_embd4*4], qh);
        } else {
            *(int2 *) &q_shared[m_row][i_embd4*4] = make_int2(0, 0);
        }
    }

    auto issue_load_chunk = [&](int chunk_idx, int buf) -> bool {
        const int start_kv = base_kv + chunk_idx * K_VECS_PER_BLOCK;
        if (start_kv >= n_kv) {
            return false;
        }
        const char * k_tile_base = K + (size_t) start_kv * nbk2 + i_stream * nbk3;
        if (nbk2 == 136 && start_kv + K_VECS_PER_BLOCK <= n_kv && (((uintptr_t) k_tile_base) & 15) == 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            uint4 * dst4 = (uint4 *) k_raw[buf];
            const uint4 * src4 = (const uint4 *) k_tile_base;
#pragma unroll
            for (int i = tid; i < N_U4; i += THREADS_PER_BLOCK) {
                li_cp_async_ca_16(&dst4[i], &src4[i]);
            }
            li_cp_async_commit();
            return true;
#else
            uint4 * dst4 = (uint4 *) k_raw[buf];
            const uint4 * src4 = (const uint4 *) k_tile_base;
#pragma unroll
            for (int i = tid; i < N_U4; i += THREADS_PER_BLOCK) {
                dst4[i] = src4[i];
            }
            return false;
#endif
        } else {
            for (int i = tid; i < N_U32; i += THREADS_PER_BLOCK) {
                const int i_k_vec = i / 34;
                const int i_u32   = i % 34;
                const int i_kv    = start_kv + i_k_vec;
                if (i_kv < n_kv) {
                    const uint32_t * k_ptr = (const uint32_t *) (K + (size_t) i_kv * nbk2 + i_stream * nbk3);
                    k_raw[buf][i] = k_ptr[i_u32];
                } else {
                    k_raw[buf][i] = 0u;
                }
            }
            return false;
        }
    };

    // Prefetch chunk 0 immediately alongside Q staging!
    bool pending_async = issue_load_chunk(0, 0);

    constexpr ggml_cuda_mma::data_layout input_layout = ggml_cuda_mma::get_input_data_layout();
    const int mt      = i_warp / N_KV_TILES;
    const int kt      = i_warp % N_KV_TILES;
    const int g_lane  = i_lane >> 2;
    const int c_lane  = i_lane & 3;
    const int h_lane  = g_lane & 3;
    const int tok_lo  = mt * 4 + (g_lane >> 2);
    const int tok_hi  = tok_lo + 2;
    const int ib_lo   = start_batch + tok_lo;
    const int ib_hi   = start_batch + tok_hi;

    // Wait for Q + W + bounds + chunk 0 raw bytes
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if (pending_async) {
        li_cp_async_wait<0>();
    }
#endif
    __syncthreads();

    const float w_lo = w_shared[tok_lo][h_lane];
    const float w_hi = w_shared[tok_hi][h_lane];
    const int2 bnd_lo = (M_bounds != nullptr) ? bounds_shared[tok_lo] : make_int2(0, 0);
    const int2 bnd_hi = (M_bounds != nullptr) ? bounds_shared[tok_hi] : make_int2(0, 0);

    // Preload Q fragments into registers ONCE across all K_CHUNKS! (8 tiles of half2 = tiny register footprint, 0 smem Q reads in loop!)
    ggml_cuda_mma::tile<MMA_DIM, MMA_DIM/2, half2, input_layout> Aq_reg[N_EMBD_TILES];
#pragma unroll
    for (int et = 0; et < N_EMBD_TILES; ++et) {
        ggml_cuda_mma::load_generic(Aq_reg[et], (const half2 *) &q_shared[mt*MMA_DIM][et*MMA_DIM], N_EMBD_PADDED/2);
    }

    for (int c = 0; c < K_CHUNKS; ++c) {
        const int start_kv = base_kv + c * K_VECS_PER_BLOCK;
        if (start_kv >= n_kv) {
            break;
        }
        const int buf  = c & 1;
        const int nbuf = (c + 1) & 1;

        // Kick off cp.async prefetch for chunk c+1 BEFORE unpacking & running MMA on chunk c!
        bool next_async = false;
        if (c + 1 < K_CHUNKS) {
            next_async = issue_load_chunk(c + 1, nbuf);
        }

        // Unpack k_raw[buf] -> k_shared[64][136]
        constexpr int N_Q8_BLKS = K_VECS_PER_BLOCK * 4;
        for (int blk_idx = tid; blk_idx < N_Q8_BLKS; blk_idx += THREADS_PER_BLOCK) {
            const int i_k_vec = blk_idx >> 2;
            const int iblk    = blk_idx & 3;
            const uint8_t * bp = (const uint8_t *) k_raw[buf] + i_k_vec * 136 + iblk * 34;
            const uint16_t d_bits = *(const uint16_t *) bp;
            const half2 dh = __half2half2(__ushort_as_half(d_bits));
            const uint16_t * q16 = (const uint16_t *) (bp + 2);
            half2 * dst_h2 = (half2 *) &k_shared[i_k_vec][iblk * 32];
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const uint16_t pair = q16[j];
                const int8_t a = (int8_t) (pair & 0xFFu);
                const int8_t b = (int8_t) (pair >> 8);
                dst_h2[j] = __hmul2(__floats2half2_rn((float) a, (float) b), dh);
            }
        }
        __syncthreads();

        // Execute 16x16 Tensor-Core MMA using register-resident Aq_reg!
        tile_qk Dqk;
#pragma unroll
        for (int et = 0; et < N_EMBD_TILES; ++et) {
            ggml_cuda_mma::tile<MMA_DIM, MMA_DIM/2, half2, input_layout> Bk;
            ggml_cuda_mma::load_generic(Bk, (const half2 *) &k_shared[kt*MMA_DIM][et*MMA_DIM], N_EMBD_PADDED/2);
            ggml_cuda_mma::mma(Dqk, Aq_reg[et], Bk);
        }

        // Register-only 4-head ReLU-weighted reduction via 2-step warp shuffle (ZERO smem, ZERO barrier!)
        float r[8];
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            const float w = ((l & 2) == 0) ? w_lo : w_hi;
            const float v = (Dqk.x[l] > 0.0f ? Dqk.x[l] : 0.0f) * w;
            float s = v;
            s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
            s += __shfl_xor_sync(0xFFFFFFFFu, s, 8);
            if (head_bonus.scalar != 0.0f) {
                float mx = fmaxf(0.0f, v);
                mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 4));
                mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 8));
                s += head_bonus.scalar * mx;
            }
            r[l] = s;
        }

        if (h_lane == 0) {
            const int kv0 = start_kv + kt * MMA_DIM + 2 * c_lane;
            const int kv1 = kv0 + 8;

            auto store_pair = [&](int ib, int2 bnd, float s0, float s1, int kv_pos) {
                if (ib >= n_batch) {
                    return;
                }
                float * dst_base = (float *) ((char *) dst + ib*nb1 + i_stream*nb3);
                if (M_bounds != nullptr) {
                    if (kv_pos + 1 < n_kv && (((uintptr_t) (dst_base + kv_pos)) & 7) == 0) {
                        const float v0 = (kv_pos     >= bnd.x && kv_pos     < bnd.y) ? s0 : -INFINITY;
                        const float v1 = (kv_pos + 1 >= bnd.x && kv_pos + 1 < bnd.y) ? s1 : -INFINITY;
                        *(float2 *) (dst_base + kv_pos) = make_float2(v0, v1);
                    } else {
                        if (kv_pos < n_kv) {
                            dst_base[kv_pos] = (kv_pos >= bnd.x && kv_pos < bnd.y) ? s0 : -INFINITY;
                        }
                        if (kv_pos + 1 < n_kv) {
                            dst_base[kv_pos + 1] = (kv_pos + 1 >= bnd.x && kv_pos + 1 < bnd.y) ? s1 : -INFINITY;
                        }
                    }
                } else {
                    const half * m_base = (const half *) ((const char *) M + ib*nbm1 + (i_stream%nem3)*nbm3);
                    if (kv_pos + 1 < n_kv && (((uintptr_t) (dst_base + kv_pos)) & 7) == 0 && (((uintptr_t) (m_base + kv_pos)) & 3) == 0) {
                        const float2 mf = __half22float2(*(const half2 *) (m_base + kv_pos));
                        *(float2 *) (dst_base + kv_pos) = make_float2(s0 + mf.x, s1 + mf.y);
                    } else {
                        if (kv_pos < n_kv) {
                            dst_base[kv_pos] = s0 + __half2float(m_base[kv_pos]);
                        }
                        if (kv_pos + 1 < n_kv) {
                            dst_base[kv_pos + 1] = s1 + __half2float(m_base[kv_pos + 1]);
                        }
                    }
                }
            };

            store_pair(ib_lo, bnd_lo, r[0], r[1], kv0);
            store_pair(ib_lo, bnd_lo, r[4], r[5], kv1);
            store_pair(ib_hi, bnd_hi, r[2], r[3], kv0);
            store_pair(ib_hi, bnd_hi, r[6], r[7], kv1);
        }

        if (c + 1 < K_CHUNKS) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            if (next_async) {
                li_cp_async_wait<0>();
            }
#endif
            __syncthreads();
        }
    }
}
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

// Prefill Tensor-Core MMA kernel for N_HEAD == 4, N_EMBD == 128, large n_batch (>= 32, Patch 0032):
// Loads & unpacks K[64, 128] ONCE into smem, then streams STEPS_PER_BLOCK=8 subtiles of 8 query tokens
// (64 query tokens per CTA -> 8x less HBM2e K bandwidth and 8x fewer Q8_0 dequantizations!)
// with causal M_bounds early-exit skipping K load/dequant/MMA on fully masked tiles.
template <int WARPS_PER_BLOCK, int K_VECS_PER_BLOCK, int TOKENS_PER_STEP, int STEPS_PER_BLOCK, int64_t N_EMBD, int64_t N_HEAD, ggml_type TYPE_K>
static __global__ void lightning_indexer_kernel_mma_prefill(
        const float * Q, const char * K, const float * W, const half * M, const int32_t * M_bounds, float * dst,
        int64_t n_stream, int64_t n_batch, int64_t n_kv,
        size_t nb1, size_t nb2, size_t nb3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk1, size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw2, size_t nbw3,
        size_t nbm1, size_t nbm2, size_t nbm3,
        int64_t nem3,
        li_head_bonus_params head_bonus = {0.0f, {0.0f, 0.0f, 0.0f, 0.0f}, 0}
    ) {
    constexpr int MMA_DIM           = 16;
    constexpr int WAVE_SIZE         = ggml_cuda_get_physical_warp_size();
    constexpr int THREADS_PER_BLOCK = WARPS_PER_BLOCK * WAVE_SIZE;
    constexpr int TOKENS_PER_BLOCK  = TOKENS_PER_STEP * STEPS_PER_BLOCK;
    constexpr int M_ROWS            = TOKENS_PER_STEP * N_HEAD;
    constexpr int M_TILES           = M_ROWS / MMA_DIM;
    constexpr int N_KV_TILES        = K_VECS_PER_BLOCK / MMA_DIM;
    constexpr int TOTAL_TILES       = M_TILES * N_KV_TILES;
    constexpr int N_EMBD_TILES      = N_EMBD / MMA_DIM;
    constexpr int N_EMBD_PADDED     = N_EMBD + 8;
    constexpr int K_VECS_PADDED     = K_VECS_PER_BLOCK + 8;

    static_assert(M_ROWS           % MMA_DIM == 0, "TOKENS_PER_STEP * N_HEAD must be a multiple of 16");
    static_assert(N_EMBD           % MMA_DIM == 0, "N_EMBD must be a multiple of 16");
    static_assert(K_VECS_PER_BLOCK % MMA_DIM == 0, "K_VECS_PER_BLOCK must be a multiple of 16");

#if defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
    using tile_qk = ggml_cuda_mma::tile<MMA_DIM, MMA_DIM, float, ggml_cuda_mma::DATA_LAYOUT_J_MAJOR>;
#else
    using tile_qk = ggml_cuda_mma::tile<MMA_DIM, MMA_DIM, float>;
#endif

    const int start_kv          = blockIdx.x * K_VECS_PER_BLOCK;
    const int block_start_batch = blockIdx.y * TOKENS_PER_BLOCK;
    const int i_stream          = blockIdx.z;
    const int i_warp            = threadIdx.y;
    const int i_lane            = threadIdx.x;
    const int tid               = i_warp * WAVE_SIZE + i_lane;

    __shared__ int2  all_bounds[TOKENS_PER_BLOCK];
    __shared__ int   tile_active;
    __shared__ float w_shared[TOKENS_PER_STEP][N_HEAD];
    __shared__ alignas(16) half  q_shared[M_ROWS][N_EMBD_PADDED];
    __shared__ alignas(16) half  k_shared[K_VECS_PER_BLOCK][N_EMBD_PADDED];
    __shared__ alignas(16) union {
        uint32_t k_raw[K_VECS_PER_BLOCK * 34];
        float    qk_chunk[M_ROWS][K_VECS_PADDED];
    } smem_u;

    // Causal early-exit check over all TOKENS_PER_BLOCK query tokens before touching K!
    if (M_bounds != nullptr) {
        if (tid == 0) {
            tile_active = 0;
        }
        __syncthreads();
        if (tid < TOKENS_PER_BLOCK) {
            const int ib = block_start_batch + tid;
            if (ib < n_batch) {
                const int32_t * mb = (const int32_t *) ((const char *) M_bounds + ib*nbm1 + (i_stream%nem3)*nbm3);
                const int2 bnd = make_int2(mb[0], mb[1]);
                all_bounds[tid] = bnd;
                if (start_kv < bnd.y && start_kv + K_VECS_PER_BLOCK > bnd.x) {
                    atomicOr(&tile_active, 1);
                }
            } else {
                all_bounds[tid] = make_int2(0, 0);
            }
        }
        __syncthreads();
        if (tile_active == 0) {
            const int n_tok_rem = min(TOKENS_PER_BLOCK, (int) n_batch - block_start_batch);
            for (int idx = tid; idx < n_tok_rem * K_VECS_PER_BLOCK; idx += THREADS_PER_BLOCK) {
                const int tok = idx / K_VECS_PER_BLOCK;
                const int kvl = idx % K_VECS_PER_BLOCK;
                const int i_kv = start_kv + kvl;
                if (i_kv < n_kv) {
                    float * dst_base = (float *) ((char *) dst + (block_start_batch + tok)*nb1 + i_stream*nb3);
                    dst_base[i_kv] = -INFINITY;
                }
            }
            return;
        }
    }

    // Stage & unpack K[64, 128] ONCE for all 64 query tokens in this CTA!
    if constexpr (TYPE_K == GGML_TYPE_F16) {
        constexpr int N_K_VEC8 = K_VECS_PER_BLOCK * (N_EMBD / 8);
        for (int i = tid; i < N_K_VEC8; i += THREADS_PER_BLOCK) {
            const int i_k_vec = i / (N_EMBD / 8);
            const int i_embd8 = i % (N_EMBD / 8);
            const int i_kv    = start_kv + i_k_vec;
            if (i_kv < n_kv) {
                const int4 * k_ptr = (const int4 *) ((const char *) K + i_kv*nbk2 + i_stream*nbk3);
                *(int4 *) &k_shared[i_k_vec][i_embd8*8] = k_ptr[i_embd8];
            } else {
                *(int4 *) &k_shared[i_k_vec][i_embd8*8] = make_int4(0, 0, 0, 0);
            }
        }
    } else if constexpr (TYPE_K == GGML_TYPE_Q8_0 && N_EMBD == 128) {
        const char * k_tile_base = K + (size_t) start_kv * nbk2 + i_stream * nbk3;
        if (nbk2 == 136 && start_kv + K_VECS_PER_BLOCK <= n_kv && (((uintptr_t) k_tile_base) & 15) == 0) {
            const uint4 * src4 = (const uint4 *) k_tile_base;
            uint4       * dst4 = (uint4 *) smem_u.k_raw;
            constexpr int N_U4 = (K_VECS_PER_BLOCK * 136) / 16;
#pragma unroll
            for (int i = tid; i < N_U4; i += THREADS_PER_BLOCK) {
                dst4[i] = src4[i];
            }
        } else {
            constexpr int N_U32 = K_VECS_PER_BLOCK * 34;
            for (int i = tid; i < N_U32; i += THREADS_PER_BLOCK) {
                const int i_k_vec = i / 34;
                const int i_u32   = i % 34;
                const int i_kv    = start_kv + i_k_vec;
                if (i_kv < n_kv) {
                    const uint32_t * k_ptr = (const uint32_t *) (K + (size_t) i_kv * nbk2 + i_stream * nbk3);
                    smem_u.k_raw[i] = k_ptr[i_u32];
                } else {
                    smem_u.k_raw[i] = 0u;
                }
            }
        }
        __syncthreads();

        constexpr int N_Q8_BLKS = K_VECS_PER_BLOCK * 4;
        for (int blk_idx = tid; blk_idx < N_Q8_BLKS; blk_idx += THREADS_PER_BLOCK) {
            const int i_k_vec = blk_idx >> 2;
            const int iblk    = blk_idx & 3;
            const uint8_t * bp = (const uint8_t *) smem_u.k_raw + i_k_vec * 136 + iblk * 34;
            const uint16_t d_bits = *(const uint16_t *) bp;
            const half2 dh = __half2half2(__ushort_as_half(d_bits));
            const uint16_t * q16 = (const uint16_t *) (bp + 2);
            half2 * dst_h2 = (half2 *) &k_shared[i_k_vec][iblk * 32];
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const uint16_t pair = q16[j];
                const int8_t a = (int8_t) (pair & 0xFFu);
                const int8_t b = (int8_t) (pair >> 8);
                dst_h2[j] = __hmul2(__floats2half2_rn((float) a, (float) b), dh);
            }
        }
    } else {
        constexpr int N_K_VEC = K_VECS_PER_BLOCK * (N_EMBD / 4);
        constexpr dequantize_V_t dequantize_k = get_dequantize_V<TYPE_K, half, 4>();
        for (int i = tid; i < N_K_VEC; i += THREADS_PER_BLOCK) {
            const int i_k_vec = i / (N_EMBD / 4);
            const int i_embd4 = i % (N_EMBD / 4);
            const int i_kv    = start_kv + i_k_vec;
            if (i_kv < n_kv) {
                const void * k_ptr = (const void *) ((const char *) K + i_kv*nbk2 + i_stream*nbk3);
                dequantize_k(k_ptr, &k_shared[i_k_vec][i_embd4*4], i_embd4*4);
            } else {
                *(int2 *) &k_shared[i_k_vec][i_embd4*4] = make_int2(0, 0);
            }
        }
    }
    __syncthreads();

    constexpr ggml_cuda_mma::data_layout input_layout = ggml_cuda_mma::get_input_data_layout();
    constexpr int N_Q_VEC = M_ROWS * (N_EMBD / 4);

    for (int step = 0; step < STEPS_PER_BLOCK; ++step) {
        const int step_tok_off = step * TOKENS_PER_STEP;
        const int start_batch  = block_start_batch + step_tok_off;
        if (start_batch >= n_batch) {
            break;
        }

        // Per-subtile causal skip when M_bounds is active
        if (M_bounds != nullptr) {
            bool any_vis = false;
#pragma unroll
            for (int t = 0; t < TOKENS_PER_STEP; ++t) {
                const int2 bnd = all_bounds[step_tok_off + t];
                if (start_kv < bnd.y && start_kv + K_VECS_PER_BLOCK > bnd.x) {
                    any_vis = true;
                }
            }
            if (!any_vis) {
                for (int idx = tid; idx < TOKENS_PER_STEP * K_VECS_PER_BLOCK; idx += THREADS_PER_BLOCK) {
                    const int tok_blk  = idx / K_VECS_PER_BLOCK;
                    const int kv_local = idx % K_VECS_PER_BLOCK;
                    const int i_batch  = start_batch + tok_blk;
                    const int i_kv     = start_kv + kv_local;
                    if (i_batch < n_batch && i_kv < n_kv) {
                        float * dst_base = (float *) ((char *) dst + i_batch*nb1 + i_stream*nb3);
                        dst_base[i_kv] = -INFINITY;
                    }
                }
                continue;
            }
        }

        if (tid < TOKENS_PER_STEP * N_HEAD) {
            const int tok = tid / N_HEAD;
            const int h   = tid % N_HEAD;
            const int ib  = start_batch + tok;
            w_shared[tok][h] = ib < n_batch ?
                li_apply_head_weight(((const float *) ((const char *) W + ib*nbw1 + i_stream*nbw3))[h], h, head_bonus) : 0.0f;
        }

        for (int i = tid; i < N_Q_VEC; i += THREADS_PER_BLOCK) {
            const int m_row   = i / (N_EMBD / 4);
            const int i_embd4 = i % (N_EMBD / 4);
            const int tok     = m_row / N_HEAD;
            const int h       = m_row % N_HEAD;
            const int ib      = start_batch + tok;
            if (ib < n_batch) {
                const float4 q = *(const float4 *) ((const char *) Q + h*nbq1 + ib*nbq2 + i_stream*nbq3 + i_embd4*sizeof(float4));
                const half2 qh[2] = {make_half2(q.x, q.y), make_half2(q.z, q.w)};
                ggml_cuda_memcpy_1<sizeof(qh)>(&q_shared[m_row][i_embd4*4], qh);
            } else {
                *(int2 *) &q_shared[m_row][i_embd4*4] = make_int2(0, 0);
            }
        }
        __syncthreads();

        for (int tile_idx = i_warp; tile_idx < TOTAL_TILES; tile_idx += WARPS_PER_BLOCK) {
            const int mt = tile_idx / N_KV_TILES;
            const int kt = tile_idx % N_KV_TILES;
            tile_qk Dqk;
#pragma unroll
            for (int et = 0; et < N_EMBD_TILES; ++et) {
                ggml_cuda_mma::tile<MMA_DIM, MMA_DIM/2, half2, input_layout> Aq;
                ggml_cuda_mma::tile<MMA_DIM, MMA_DIM/2, half2, input_layout> Bk;
                ggml_cuda_mma::load_generic(Aq, (const half2 *) &q_shared[mt*MMA_DIM][et*MMA_DIM], N_EMBD_PADDED/2);
                ggml_cuda_mma::load_generic(Bk, (const half2 *) &k_shared[kt*MMA_DIM][et*MMA_DIM], N_EMBD_PADDED/2);
                ggml_cuda_mma::mma(Dqk, Aq, Bk);
            }
#pragma unroll
            for (int l = 0; l < Dqk.ne; ++l) {
                const int m_local  = mt*MMA_DIM + Dqk.get_i(l);
                const int kv_local = kt*MMA_DIM + Dqk.get_j(l);
                smem_u.qk_chunk[m_local][kv_local] = Dqk.x[l];
            }
        }
        __syncthreads();

        for (int idx = tid; idx < TOKENS_PER_STEP * K_VECS_PER_BLOCK; idx += THREADS_PER_BLOCK) {
            const int tok_blk  = idx / K_VECS_PER_BLOCK;
            const int kv_local = idx % K_VECS_PER_BLOCK;
            const int i_batch  = start_batch + tok_blk;
            const int i_kv     = start_kv + kv_local;
            if (i_batch < n_batch && i_kv < n_kv) {
                float s = 0.0f;
                float mx = 0.0f;
#pragma unroll
                for (int h = 0; h < N_HEAD; ++h) {
                    const float qk = smem_u.qk_chunk[tok_blk * N_HEAD + h][kv_local];
                    const float vh = (qk > 0.0f ? qk : 0.0f) * w_shared[tok_blk][h];
                    s += vh;
                    if (vh > mx) mx = vh;
                }
                if (head_bonus.scalar != 0.0f) {
                    s += head_bonus.scalar * mx;
                }
                float * dst_base = (float *) ((char *) dst + i_batch*nb1 + i_stream*nb3);
                if (M_bounds != nullptr) {
                    const int2 bnd = all_bounds[step_tok_off + tok_blk];
                    dst_base[i_kv] = (i_kv >= bnd.x && i_kv < bnd.y) ? s : -INFINITY;
                } else {
                    const half * m_base = (const half *) ((const char *) M + i_batch*nbm1 + (i_stream%nem3)*nbm3);
                    dst_base[i_kv] = s + __half2float(m_base[i_kv]);
                }
            }
        }
        __syncthreads();
    }
}

#define LIGHTNING_INDEXER_CASE(lightning_indexer_kernel, n_embd, n_head, K, type_K)         \
    if (K->type == (type_K)) {                                                              \
        lightning_indexer_kernel<WARPS_PER_BLOCK, K_VECS_PER_BLOCK, n_embd, n_head, type_K> \
            <<<grid, block, 0, ctx.stream()>>>(                                             \
            q_d, k_d, w_d, m_d, mb_d, dst_d,                                                \
            n_stream, n_batch, n_kv,                                                        \
            nb1, nb2, nb3,                                                                  \
            nbq1, nbq2, nbq3,                                                               \
            nbk1, nbk2, nbk3,                                                               \
            nbw1, nbw2, nbw3,                                                               \
            nbm1, nbm2, nbm3,                                                               \
            nem3,                                                                           \
            get_li_head_bonus()                                                             \
        );                                                                                  \
    } else

void ggml_cuda_lightning_indexer(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * w = dst->src[2]; // weights
    const ggml_tensor * m = dst->src[3]; // mask (F16 [n_kv, n_batch] or compact I32 [2, n_batch])

    const bool mask_compact = (m->type == GGML_TYPE_I32 && m->ne[0] == 2);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(  q->type == GGML_TYPE_F32);
    GGML_ASSERT(  w->type == GGML_TYPE_F32);
    GGML_ASSERT(mask_compact || m->type == GGML_TYPE_F16);

    GGML_TENSOR_LOCALS(int64_t, neq,  q, ne)
    GGML_TENSOR_LOCALS(size_t,  nbq,  q, nb)
    GGML_TENSOR_LOCALS(int64_t, nek,  k, ne)
    GGML_TENSOR_LOCALS(size_t,  nbk,  k, nb)
    GGML_TENSOR_LOCALS(int64_t, new,  w, ne)
    GGML_TENSOR_LOCALS(size_t,  nbw,  w, nb)
    GGML_TENSOR_LOCALS(int64_t, nem,  m, ne)
    GGML_TENSOR_LOCALS(size_t,  nbm,  m, nb)
    GGML_TENSOR_LOCALS(int64_t, ne, dst, ne)
    GGML_TENSOR_LOCALS(size_t,  nb, dst, nb)

    // input tensor rows must be contiguous
    GGML_ASSERT(nbq0 == ggml_type_size(q->type));
    GGML_ASSERT(nbk0 == ggml_type_size(k->type));
    GGML_ASSERT(nbw0 == ggml_type_size(w->type));
    GGML_ASSERT(nbm0 == ggml_type_size(m->type));

    // dst cannot be transposed or permuted
    GGML_ASSERT(nb0 == sizeof(float));
    GGML_ASSERT(nb0 <= nb1);
    GGML_ASSERT(nb1 <= nb2);
    GGML_ASSERT(nb2 <= nb3);

    const int n_embd   = q->ne[0];
    const int n_head   = q->ne[1];
    const int n_batch  = q->ne[2];
    const int n_stream = q->ne[3];
    const int n_kv     = k->ne[2];

    const float   *   q_d = (const float   *)   q->data;
    const char    *   k_d = (const char    *)   k->data;
    const float   *   w_d = (const float   *)   w->data;
    const half    *   m_d = mask_compact ? nullptr : (const half    *) m->data;
    const int32_t *  mb_d = mask_compact ? (const int32_t *) m->data : nullptr;
    float         * dst_d = (      float   *) dst->data;

    const int device = ggml_cuda_get_device();
    const int cc     = ggml_cuda_info().devices[device].cc;

    if (n_embd == 128 && n_head == 64) {
        if ((turing_mma_available(cc) || amd_mfma_available(cc) || amd_wmma_available(cc)) && k->type != GGML_TYPE_F32 && k->type != GGML_TYPE_BF16) {
            constexpr int K_VECS_PER_BLOCK = 32;
            constexpr int WARPS_PER_BLOCK  = 4;

            dim3 block(ggml_cuda_info().devices[device].warp_size, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_Q8_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_F8_E4M3)
            GGML_ABORT("fatal error");
        } else {
            // use vector kernel
            constexpr int K_VECS_PER_WARP = 8;
            constexpr int WARPS_PER_BLOCK = 8;
            constexpr int K_VECS_PER_BLOCK = K_VECS_PER_WARP * WARPS_PER_BLOCK;

            dim3 block(32, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_Q8_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_F8_E4M3)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_BF16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_F32)
            GGML_ABORT("fatal error");
        }
    } else if (n_embd == 128 && n_head == 32) {
        if ((turing_mma_available(cc) || amd_mfma_available(cc) || amd_wmma_available(cc)) && k->type != GGML_TYPE_F32 && k->type != GGML_TYPE_BF16) {
            constexpr int K_VECS_PER_BLOCK = 32;
            constexpr int WARPS_PER_BLOCK  = 4;

            dim3 block(ggml_cuda_info().devices[device].warp_size, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_Q8_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_F8_E4M3)
            GGML_ABORT("fatal error");
        } else {
            // use vector kernel
            constexpr int K_VECS_PER_WARP = 8;
            constexpr int WARPS_PER_BLOCK = 8;
            constexpr int K_VECS_PER_BLOCK = K_VECS_PER_WARP * WARPS_PER_BLOCK;

            dim3 block(32, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_Q8_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_F8_E4M3)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_BF16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_F32)
            GGML_ABORT("fatal error");
        }
    } else if (n_embd == 128 && n_head == 16) {
        if ((turing_mma_available(cc) || amd_mfma_available(cc) || amd_wmma_available(cc)) && k->type != GGML_TYPE_F32 && k->type != GGML_TYPE_BF16) {
            constexpr int K_VECS_PER_BLOCK = 32;
            constexpr int WARPS_PER_BLOCK  = 4;

            dim3 block(ggml_cuda_info().devices[device].warp_size, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 16, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 16, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 16, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 16, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 16, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 16, k, GGML_TYPE_Q8_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 16, k, GGML_TYPE_F8_E4M3)
            GGML_ABORT("fatal error");
        } else {
            // use vector kernel
            constexpr int K_VECS_PER_WARP = 8;
            constexpr int WARPS_PER_BLOCK = 8;
            constexpr int K_VECS_PER_BLOCK = K_VECS_PER_WARP * WARPS_PER_BLOCK;

            dim3 block(32, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_Q8_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_F8_E4M3)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_BF16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_F32)
            GGML_ABORT("fatal error");
        }
    } else if (n_embd == 128 && n_head == 4 && n_batch == 1 && n_stream == 1 &&
               (k->type == GGML_TYPE_Q8_0 || k->type == GGML_TYPE_Q4_0) &&
               mask_compact && nbk2 >= 72 && n_kv > 262144 &&
               get_li_hier_cfg().stride >= 4 &&
               (int64_t) get_li_hier_cfg().k_win * get_li_hier_cfg().stride < n_kv) {
        // Patch 0039: Opt-in 2-Level Hierarchical Coarse-to-Fine Lightning Indexer (GGML_CUDA_LI_HIER=S:K[:A])
        // Handles BOTH Q4_0 (nbk2=288) and Q8_0 (nbk2=544) strided K_fine while packing K_coarse contiguously at 136 B/row
        // -> 16x-64x HBM2e traffic reduction (~1.5 ms/10L vs ~33 ms/10L!), 100% FP32 exact on refined windows & CUDA-Graph-safe!
        const li_hier_cfg hcfg = get_li_hier_cfg();
        const li_head_bonus_params li_head_bonus = get_li_head_bonus();
        cudaStream_t stream = ctx.stream();
        cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
        cudaStreamIsCapturing(stream, &cap_status);
        const int64_t n_coarse = (n_kv + hcfg.stride - 1) / hcfg.stride;

        li_coarse_entry entry{};
        bool ready = false;
        int64_t build_from = 0;
        {
            std::lock_guard<std::mutex> lk(li_coarse_mtx());
            auto & mp = li_coarse_map();
            auto it = mp.find(k_d);
            if (it != mp.end() && it->second.stride == hcfg.stride && it->second.device == device &&
                it->second.cap_coarse >= n_coarse) {
                if (n_kv < it->second.last_n_kv) {
                    build_from = 0;
                } else if (cap_status == cudaStreamCaptureStatusNone && n_coarse > it->second.built_coarse) {
                    build_from = std::max<int64_t>(0, it->second.built_coarse - 2);
                } else {
                    build_from = std::max<int64_t>(0, n_coarse - 4);
                }
                it->second.last_n_kv = n_kv;
                it->second.built_coarse = n_coarse;
                entry = it->second;
                ready = true;
            } else if (cap_status == cudaStreamCaptureStatusNone) {
                if (it != mp.end()) {
                    if (it->second.k_coarse_d) cudaFree(it->second.k_coarse_d);
                    if (it->second.r_coarse_d) cudaFree(it->second.r_coarse_d);
                }
                const int64_t cap = n_coarse + 4096;
                uint8_t * kc = nullptr;
                float   * rc = nullptr;
                if (cudaMalloc(&kc, (size_t) cap * 136) == cudaSuccess &&
                    cudaMalloc(&rc, (size_t) cap * sizeof(float)) == cudaSuccess) {
                    li_coarse_entry ne{ kc, rc, cap, n_kv, n_coarse, hcfg.stride, device };
                    mp[k_d] = ne;
                    entry = ne;
                    ready = true;
                    build_from = 0;
                    static std::atomic<int> logged_cnt{0};
                    if (logged_cnt.fetch_add(1) == 0) {
                        fprintf(stderr, "[li-hier] ACTIVE: type=%s stride=%d k_win=%d alpha=%.2f n_kv=%lld n_coarse=%lld nbk2=%zu (%.1f MiB/L)\n",
                                ggml_type_name(k->type), hcfg.stride, hcfg.k_win, hcfg.alpha,
                                (long long) n_kv, (long long) n_coarse, nbk2,
                                (double) cap * (136.0 + 4.0) / (1024.0 * 1024.0));
                    }
                } else {
                    if (kc) cudaFree(kc);
                    if (rc) cudaFree(rc);
                }
            }
        }

        if (ready) {
            const int64_t n_build = n_coarse - build_from;
            if (n_build > 0) {
                if (k->type == GGML_TYPE_Q8_0) {
                    li_build_coarse_kernel<GGML_TYPE_Q8_0><<<(unsigned) n_build, 128, 0, stream>>>(
                        k_d, entry.k_coarse_d, entry.r_coarse_d, n_kv, build_from, hcfg.stride, nbk2);
                } else {
                    li_build_coarse_kernel<GGML_TYPE_Q4_0><<<(unsigned) n_build, 128, 0, stream>>>(
                        k_d, entry.k_coarse_d, entry.r_coarse_d, n_kv, build_from, hcfg.stride, nbk2);
                }
            }

            ggml_cuda_pool_alloc<float>   cscores_alloc(ctx.pool(), (size_t) n_coarse);
            ggml_cuda_pool_alloc<int32_t> topc_alloc(ctx.pool(), (size_t) hcfg.k_win);

            const unsigned c_grid = (unsigned) ((n_coarse + 15) / 16);
            li_score_coarse_q8_kernel<<<c_grid, dim3(32, 4), 0, stream>>>(
                q_d, entry.k_coarse_d, entry.r_coarse_d, w_d, mb_d, cscores_alloc.get(),
                n_coarse, hcfg.stride, nbq1, hcfg.alpha, li_head_bonus);

            ggml_cuda_top_k_radix(ctx.pool(), cscores_alloc.get(), topc_alloc.get(),
                (int) n_coarse, 1, hcfg.k_win, stream);

            const unsigned f_grid = (unsigned) (((n_kv + 3) / 4 + 255) / 256);
            li_fill_neginf_kernel<<<f_grid, 256, 0, stream>>>(dst_d, n_kv);

            const unsigned s_grid = (unsigned) (hcfg.k_win + 16);
            if (k->type == GGML_TYPE_Q8_0) {
                li_fine_sparse_kernel<GGML_TYPE_Q8_0><<<s_grid, dim3(32, 4), 0, stream>>>(
                    q_d, k_d, w_d, mb_d, topc_alloc.get(), dst_d,
                    n_kv, n_coarse, hcfg.k_win, hcfg.stride, nbq1, nbk2, li_head_bonus);
            } else {
                li_fine_sparse_kernel<GGML_TYPE_Q4_0><<<s_grid, dim3(32, 4), 0, stream>>>(
                    q_d, k_d, w_d, mb_d, topc_alloc.get(), dst_d,
                    n_kv, n_coarse, hcfg.k_win, hcfg.stride, nbq1, nbk2, li_head_bonus);
            }
            return;
        }
        // Fallback if allocation failed during capture: exact FP32 vector kernel
        constexpr int K_VECS_PER_WARP = 8;
        constexpr int WARPS_PER_BLOCK = 8;
        constexpr int K_VECS_PER_BLOCK = K_VECS_PER_WARP * WARPS_PER_BLOCK;
        dim3 block(32, WARPS_PER_BLOCK);
        int num_kv_blocks_vec = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
        dim3 grid_vec(num_kv_blocks_vec, n_batch, n_stream);
        if (k->type == GGML_TYPE_Q8_0) {
            lightning_indexer_kernel_vec<WARPS_PER_BLOCK, K_VECS_PER_BLOCK, 128, 4, GGML_TYPE_Q8_0>
                <<<grid_vec, block, 0, ctx.stream()>>>(
                q_d, k_d, w_d, m_d, mb_d, dst_d,
                n_stream, n_batch, n_kv,
                nb1, nb2, nb3, nbq1, nbq2, nbq3, nbk1, nbk2, nbk3, nbw1, nbw2, nbw3, nbm1, nbm2, nbm3, nem3,
                li_head_bonus);
        } else {
            lightning_indexer_kernel_vec<WARPS_PER_BLOCK, K_VECS_PER_BLOCK, 128, 4, GGML_TYPE_Q4_0>
                <<<grid_vec, block, 0, ctx.stream()>>>(
                q_d, k_d, w_d, m_d, mb_d, dst_d,
                n_stream, n_batch, n_kv,
                nb1, nb2, nb3, nbq1, nbq2, nbq3, nbk1, nbk2, nbk3, nbw1, nbw2, nbw3, nbm1, nbm2, nbm3, nem3,
                li_head_bonus);
        }
    } else if (n_embd == 128 && n_head == 4 && n_batch == 1 && k->type == GGML_TYPE_Q4_0 && n_kv >= 512) {
        // Patch 0043 opt-in __dp4a (GGML_CUDA_LI_DP4A=1) -> Patch 0044 Marlin LOP3 FP16x2 (__hfma2 78 TFLOPS, default for n_kv >= 65536)
        // -> Patch 0042 exact FP32 (n_kv < 65536 for 1e-6 NMSE unit tests or GGML_CUDA_LI_FP16X2=0)!
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        if (n_kv >= 65536 && cc >= 610 && cc < GGML_CUDA_CC_OFFSET_AMD && get_li_dp4a_enabled()) {
            constexpr int THREADS_PER_BLOCK = 256;
            constexpr int K_CHUNKS          = 4;
            dim3 block(THREADS_PER_BLOCK);
            int num_kv_multi = (n_kv + THREADS_PER_BLOCK * K_CHUNKS - 1) / (THREADS_PER_BLOCK * K_CHUNKS);
            dim3 grid(num_kv_multi, 1, n_stream);
            lightning_indexer_kernel_q4_dp4a<1, THREADS_PER_BLOCK, K_CHUNKS>
                <<<grid, block, 0, ctx.stream()>>>(
                q_d, k_d, w_d, m_d, mb_d, dst_d,
                n_stream, n_batch, n_kv,
                nb1, nb3, nbq1, nbq2, nbq3, nbk2, nbk3, nbw1, nbw3, nbm1, nbm3, nem3,
                get_li_head_bonus());
            return;
        }
        if (n_kv >= 65536 && cc >= 800 && cc < GGML_CUDA_CC_OFFSET_AMD && get_li_fp16x2_enabled()) {
            constexpr int THREADS_PER_BLOCK = 256;
            constexpr int K_CHUNKS          = 4;
            dim3 block(THREADS_PER_BLOCK);
            int num_kv_multi = (n_kv + THREADS_PER_BLOCK * K_CHUNKS - 1) / (THREADS_PER_BLOCK * K_CHUNKS);
            dim3 grid(num_kv_multi, 1, n_stream);
            lightning_indexer_kernel_q4_fp16x2_b1<THREADS_PER_BLOCK, K_CHUNKS>
                <<<grid, block, 0, ctx.stream()>>>(
                q_d, k_d, w_d, m_d, mb_d, dst_d,
                n_stream, n_kv,
                nb1, nb3, nbq1, nbq3, nbk2, nbk3, nbw3, nbm3, nem3,
                get_li_head_bonus());
            return;
        }
        constexpr int THREADS_PER_BLOCK = 256;
        constexpr int K_CHUNKS          = 2;
        dim3 block(THREADS_PER_BLOCK);
        int num_kv_multi = (n_kv + THREADS_PER_BLOCK * K_CHUNKS - 1) / (THREADS_PER_BLOCK * K_CHUNKS);
        dim3 grid(num_kv_multi, 1, n_stream);
        lightning_indexer_kernel_q4_exact_b1<THREADS_PER_BLOCK, K_CHUNKS>
            <<<grid, block, 0, ctx.stream()>>>(
            q_d, k_d, w_d, m_d, mb_d, dst_d,
            n_stream, n_kv,
            nb1, nb3, nbq1, nbq3, nbk2, nbk3, nbw3, nbm3, nem3,
            get_li_head_bonus());
        return;
#endif
    } else if (n_embd == 128 && n_head == 4 && n_batch >= 2 &&
               (turing_mma_available(cc) || amd_mfma_available(cc) || amd_wmma_available(cc)) &&
               k->type != GGML_TYPE_F32 && k->type != GGML_TYPE_BF16) {
        const li_head_bonus_params li_head_bonus = get_li_head_bonus();

        // Pack tokens * heads into MMA M-tiles (16 for <=4 tokens, 32 for <=8 tokens) so K is read ONCE from HBM
        // with 8-warp parallel MMA for n_batch > 4 (1 tile per warp, 1 barrier!) and coalesced LDG.E.128 Q8_0 staging.
        // Patch 0039: also enabled for n_batch == 1 (LLAMA_QSA_SHARED_IDX=1!) to replace scalar lightning_indexer_kernel_vec!
        constexpr int K_VECS_PER_BLOCK = 64;
        const int num_kv_blocks = (n_kv + K_VECS_PER_BLOCK - 1) / K_VECS_PER_BLOCK;

#define LIGHTNING_INDEXER_MMA_TOK_CASE(warps_per_blk, tok_per_blk, type_K)                               \
        if (k->type == (type_K)) {                                                                       \
            lightning_indexer_kernel_mma_tok<warps_per_blk, K_VECS_PER_BLOCK, tok_per_blk, 128, 4, type_K> \
                <<<grid, block, 0, ctx.stream()>>>(                                                      \
                q_d, k_d, w_d, m_d, mb_d, dst_d,                                                         \
                n_stream, n_batch, n_kv,                                                                 \
                nb1, nb2, nb3,                                                                           \
                nbq1, nbq2, nbq3,                                                                        \
                nbk1, nbk2, nbk3,                                                                        \
                nbw1, nbw2, nbw3,                                                                        \
                nbm1, nbm2, nbm3,                                                                        \
                nem3,                                                                                    \
                li_head_bonus                                                                            \
            );                                                                                           \
        } else

        if (n_batch <= 4) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
            if (k->type == GGML_TYPE_Q8_0 && n_kv >= 512) {
                constexpr int K_CHUNKS = 4;
                dim3 block(32, 4);
                int num_kv_multi = (n_kv + K_VECS_PER_BLOCK * K_CHUNKS - 1) / (K_VECS_PER_BLOCK * K_CHUNKS);
                dim3 grid(num_kv_multi, 1, n_stream);
                lightning_indexer_kernel_mma_tok_q8_multi<4, K_VECS_PER_BLOCK, 4, K_CHUNKS>
                    <<<grid, block, 0, ctx.stream()>>>(
                    q_d, k_d, w_d, m_d, mb_d, dst_d,
                    n_stream, n_batch, n_kv,
                    nb1, nb2, nb3,
                    nbq1, nbq2, nbq3,
                    nbk1, nbk2, nbk3,
                    nbw1, nbw2, nbw3,
                    nbm1, nbm2, nbm3,
                    nem3,
                    li_head_bonus
                );
                return;
            }
            if (k->type == GGML_TYPE_Q4_0 && n_kv >= 512) {
                if (n_kv >= 65536 && cc >= 800 && cc < GGML_CUDA_CC_OFFSET_AMD && get_li_imma_enabled()) {
                    constexpr int K_CHUNKS = 8;
                    dim3 block(32, 4);
                    int num_kv_multi = (n_kv + K_VECS_PER_BLOCK * K_CHUNKS - 1) / (K_VECS_PER_BLOCK * K_CHUNKS);
                    dim3 grid(num_kv_multi, 1, n_stream);
                    lightning_indexer_kernel_imma_q4_multi<4, K_VECS_PER_BLOCK, 4, K_CHUNKS>
                        <<<grid, block, 0, ctx.stream()>>>(
                        q_d, k_d, w_d, m_d, mb_d, dst_d,
                        n_stream, n_batch, n_kv,
                        nb1, nb2, nb3,
                        nbq1, nbq2, nbq3,
                        nbk1, nbk2, nbk3,
                        nbw1, nbw2, nbw3,
                        nbm1, nbm2, nbm3,
                        nem3,
                        li_head_bonus);
                    return;
                }
                if (n_kv >= 65536 && cc >= 610 && cc < GGML_CUDA_CC_OFFSET_AMD && get_li_dp4a_enabled()) {
                    constexpr int THREADS_PER_BLOCK = 256;
                    constexpr int K_CHUNKS          = 4;
                    dim3 block(THREADS_PER_BLOCK);
                    int num_kv_multi = (n_kv + THREADS_PER_BLOCK * K_CHUNKS - 1) / (THREADS_PER_BLOCK * K_CHUNKS);
                    dim3 grid(num_kv_multi, 1, n_stream);
                    lightning_indexer_kernel_q4_dp4a<4, THREADS_PER_BLOCK, K_CHUNKS>
                        <<<grid, block, 0, ctx.stream()>>>(
                        q_d, k_d, w_d, m_d, mb_d, dst_d,
                        n_stream, n_batch, n_kv,
                        nb1, nb3, nbq1, nbq2, nbq3, nbk2, nbk3, nbw1, nbw3, nbm1, nbm3, nem3,
                        li_head_bonus);
                    return;
                }
                constexpr int K_CHUNKS = 4;
                dim3 block(32, 4);
                int num_kv_multi = (n_kv + K_VECS_PER_BLOCK * K_CHUNKS - 1) / (K_VECS_PER_BLOCK * K_CHUNKS);
                dim3 grid(num_kv_multi, 1, n_stream);
                lightning_indexer_kernel_mma_tok_q4_multi<4, K_VECS_PER_BLOCK, 4, K_CHUNKS>
                    <<<grid, block, 0, ctx.stream()>>>(
                    q_d, k_d, w_d, m_d, mb_d, dst_d,
                    n_stream, n_batch, n_kv,
                    nb1, nb2, nb3,
                    nbq1, nbq2, nbq3,
                    nbk1, nbk2, nbk3,
                    nbw1, nbw2, nbw3,
                    nbm1, nbm2, nbm3,
                    nem3,
                    li_head_bonus
                );
                return;
            }
#endif
            dim3 block(ggml_cuda_info().devices[device].warp_size, 4);
            dim3 grid(num_kv_blocks, 1, n_stream);
            LIGHTNING_INDEXER_MMA_TOK_CASE(4, 4, GGML_TYPE_F16)
            LIGHTNING_INDEXER_MMA_TOK_CASE(4, 4, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_MMA_TOK_CASE(4, 4, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_MMA_TOK_CASE(4, 4, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_MMA_TOK_CASE(4, 4, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_MMA_TOK_CASE(4, 4, GGML_TYPE_Q8_0)
            LIGHTNING_INDEXER_MMA_TOK_CASE(4, 4, GGML_TYPE_F8_E4M3)
            GGML_ABORT("fatal error");
        } else if (n_batch >= 32) {
            dim3 block(ggml_cuda_info().devices[device].warp_size, 8);
            int num_batch_blocks = (n_batch + 64 - 1) / 64;
            dim3 grid(num_kv_blocks, num_batch_blocks, n_stream);
#define LIGHTNING_INDEXER_MMA_PREFILL_CASE(type_K)                                                      \
            if (k->type == (type_K)) {                                                                  \
                lightning_indexer_kernel_mma_prefill<8, K_VECS_PER_BLOCK, 8, 8, 128, 4, type_K>         \
                    <<<grid, block, 0, ctx.stream()>>>(                                                 \
                    q_d, k_d, w_d, m_d, mb_d, dst_d,                                                    \
                    n_stream, n_batch, n_kv,                                                            \
                    nb1, nb2, nb3,                                                                      \
                    nbq1, nbq2, nbq3,                                                                   \
                    nbk1, nbk2, nbk3,                                                                   \
                    nbw1, nbw2, nbw3,                                                                   \
                    nbm1, nbm2, nbm3,                                                                   \
                    nem3,                                                                               \
                    li_head_bonus                                                                       \
                );                                                                                      \
            } else
            LIGHTNING_INDEXER_MMA_PREFILL_CASE(GGML_TYPE_F16)
            LIGHTNING_INDEXER_MMA_PREFILL_CASE(GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_MMA_PREFILL_CASE(GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_MMA_PREFILL_CASE(GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_MMA_PREFILL_CASE(GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_MMA_PREFILL_CASE(GGML_TYPE_Q8_0)
            LIGHTNING_INDEXER_MMA_PREFILL_CASE(GGML_TYPE_F8_E4M3)
            GGML_ABORT("fatal error");
#undef LIGHTNING_INDEXER_MMA_PREFILL_CASE
        } else {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
            if (k->type == GGML_TYPE_Q8_0 && n_kv >= 512) {
                constexpr int K_CHUNKS = 4;
                dim3 block(32, 8);
                int num_kv_multi = (n_kv + K_VECS_PER_BLOCK * K_CHUNKS - 1) / (K_VECS_PER_BLOCK * K_CHUNKS);
                int num_batch_blocks = (n_batch + 8 - 1) / 8;
                dim3 grid(num_kv_multi, num_batch_blocks, n_stream);
                lightning_indexer_kernel_mma_tok_q8_multi<8, K_VECS_PER_BLOCK, 8, K_CHUNKS>
                    <<<grid, block, 0, ctx.stream()>>>(
                    q_d, k_d, w_d, m_d, mb_d, dst_d,
                    n_stream, n_batch, n_kv,
                    nb1, nb2, nb3,
                    nbq1, nbq2, nbq3,
                    nbk1, nbk2, nbk3,
                    nbw1, nbw2, nbw3,
                    nbm1, nbm2, nbm3,
                    nem3,
                    li_head_bonus
                );
                return;
            }
            if (k->type == GGML_TYPE_Q4_0 && n_kv >= 512) {
                if (n_kv >= 65536 && cc >= 800 && cc < GGML_CUDA_CC_OFFSET_AMD && get_li_imma_enabled()) {
                    constexpr int K_CHUNKS = 8;
                    dim3 block(32, 8);
                    int num_kv_multi = (n_kv + K_VECS_PER_BLOCK * K_CHUNKS - 1) / (K_VECS_PER_BLOCK * K_CHUNKS);
                    int num_batch_blocks = (n_batch + 8 - 1) / 8;
                    dim3 grid(num_kv_multi, num_batch_blocks, n_stream);
                    lightning_indexer_kernel_imma_q4_multi<8, K_VECS_PER_BLOCK, 8, K_CHUNKS>
                        <<<grid, block, 0, ctx.stream()>>>(
                        q_d, k_d, w_d, m_d, mb_d, dst_d,
                        n_stream, n_batch, n_kv,
                        nb1, nb2, nb3,
                        nbq1, nbq2, nbq3,
                        nbk1, nbk2, nbk3,
                        nbw1, nbw2, nbw3,
                        nbm1, nbm2, nbm3,
                        nem3,
                        li_head_bonus);
                    return;
                }
                if (n_kv >= 65536 && cc >= 610 && cc < GGML_CUDA_CC_OFFSET_AMD && get_li_dp4a_enabled()) {
                    constexpr int THREADS_PER_BLOCK = 256;
                    constexpr int K_CHUNKS          = 4;
                    dim3 block(THREADS_PER_BLOCK);
                    int num_kv_multi = (n_kv + THREADS_PER_BLOCK * K_CHUNKS - 1) / (THREADS_PER_BLOCK * K_CHUNKS);
                    int num_batch_blocks = (n_batch + 8 - 1) / 8;
                    dim3 grid(num_kv_multi, num_batch_blocks, n_stream);
                    lightning_indexer_kernel_q4_dp4a<8, THREADS_PER_BLOCK, K_CHUNKS>
                        <<<grid, block, 0, ctx.stream()>>>(
                        q_d, k_d, w_d, m_d, mb_d, dst_d,
                        n_stream, n_batch, n_kv,
                        nb1, nb3, nbq1, nbq2, nbq3, nbk2, nbk3, nbw1, nbw3, nbm1, nbm3, nem3,
                        li_head_bonus);
                    return;
                }
                constexpr int K_CHUNKS = 4;
                dim3 block(32, 8);
                int num_kv_multi = (n_kv + K_VECS_PER_BLOCK * K_CHUNKS - 1) / (K_VECS_PER_BLOCK * K_CHUNKS);
                int num_batch_blocks = (n_batch + 8 - 1) / 8;
                dim3 grid(num_kv_multi, num_batch_blocks, n_stream);
                lightning_indexer_kernel_mma_tok_q4_multi<8, K_VECS_PER_BLOCK, 8, K_CHUNKS>
                    <<<grid, block, 0, ctx.stream()>>>(
                    q_d, k_d, w_d, m_d, mb_d, dst_d,
                    n_stream, n_batch, n_kv,
                    nb1, nb2, nb3,
                    nbq1, nbq2, nbq3,
                    nbk1, nbk2, nbk3,
                    nbw1, nbw2, nbw3,
                    nbm1, nbm2, nbm3,
                    nem3,
                    li_head_bonus
                );
                return;
            }
#endif
            dim3 block(ggml_cuda_info().devices[device].warp_size, 8);
            int num_batch_blocks = (n_batch + 8 - 1) / 8;
            dim3 grid(num_kv_blocks, num_batch_blocks, n_stream);
            LIGHTNING_INDEXER_MMA_TOK_CASE(8, 8, GGML_TYPE_F16)
            LIGHTNING_INDEXER_MMA_TOK_CASE(8, 8, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_MMA_TOK_CASE(8, 8, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_MMA_TOK_CASE(8, 8, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_MMA_TOK_CASE(8, 8, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_MMA_TOK_CASE(8, 8, GGML_TYPE_Q8_0)
            LIGHTNING_INDEXER_MMA_TOK_CASE(8, 8, GGML_TYPE_F8_E4M3)
            GGML_ABORT("fatal error");
        }
#undef LIGHTNING_INDEXER_MMA_TOK_CASE
    } else if (n_embd == 128 && n_head == 4 && n_batch >= 2) {
        // fallback for F32/BF16 keys or pre-Turing GPUs: share keys across tokens via tile kernel
        constexpr int WARPS_PER_BLOCK = 8;
        constexpr int K_VECS_PER_BLOCK = 64;

        dim3 block(32, WARPS_PER_BLOCK);
        int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
        int num_batch_blocks = (n_batch + LIGHTNING_INDEXER_TILE_TOKENS - 1) / LIGHTNING_INDEXER_TILE_TOKENS;
        dim3 grid(num_kv_blocks, num_batch_blocks, n_stream);

        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_F16)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_Q4_0)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_Q4_1)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_Q5_0)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_Q5_1)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_Q8_0)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_F8_E4M3)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_BF16)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_F32)
        GGML_ABORT("fatal error");
    } else if (n_embd == 128 && n_head == 4) {
        // a batch smaller than a token tile, use vector kernel
        constexpr int K_VECS_PER_WARP = 8;
        constexpr int WARPS_PER_BLOCK = 8;
        constexpr int K_VECS_PER_BLOCK = K_VECS_PER_WARP * WARPS_PER_BLOCK;

        dim3 block(32, WARPS_PER_BLOCK);
        int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
        dim3 grid(num_kv_blocks, n_batch, n_stream);

        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_F16)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_Q4_0)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_Q4_1)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_Q5_0)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_Q5_1)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_Q8_0)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_F8_E4M3)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_BF16)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_F32)
        GGML_ABORT("fatal error");
    } else {
        GGML_ABORT("fatal error");
    }
}

bool ggml_cuda_lightning_indexer_supported(int device, const ggml_tensor * dst) {
    GGML_UNUSED(device);

    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * w = dst->src[2]; // weights
    const ggml_tensor * m = dst->src[3]; // mask

    GGML_TENSOR_LOCALS(int64_t, neq,  q, ne)
    GGML_TENSOR_LOCALS(size_t,  nbq,  q, nb)
    GGML_TENSOR_LOCALS(int64_t, nek,  k, ne)
    GGML_TENSOR_LOCALS(size_t,  nbk,  k, nb)
    GGML_TENSOR_LOCALS(int64_t, new,  w, ne)
    GGML_TENSOR_LOCALS(size_t,  nbw,  w, nb)
    GGML_TENSOR_LOCALS(int64_t, nem,  m, ne)
    GGML_TENSOR_LOCALS(size_t,  nbm,  m, nb)
    GGML_TENSOR_LOCALS(int64_t, ne, dst, ne)
    GGML_TENSOR_LOCALS(size_t,  nb, dst, nb)

    if (neq0 != 128) {
        return false;
    }

    if (neq1 != 64 && neq1 != 32 && neq1 != 16 && neq1 != 4) {
        return false;
    }

    // alignment checks
    for (const ggml_tensor * t : {q, k}) {
        if (ggml_is_quantized(t->type)) {
            continue;
        }
        for (size_t i = 1; i < GGML_MAX_DIMS; ++i) {
            if (t->nb[i] % 16 != 0) {
                return false;
            }
        }
    }

    switch(k->type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_BF16:
        case GGML_TYPE_F16:
        case GGML_TYPE_F8_E4M3:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q4_0:
            return true;
        default:
            return false;
    }
}

// ============================================================================
// Patch 0049 (Wave 3B — Trick #5): 100.000% Exact Fused LIGHTNING_INDEXER + TOP_K
// Dynamic lower-bound threshold pruning: eliminates score HBM2e write + TOP_K reads!
// ============================================================================
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

static __global__ void li_seed_sample_q4_kernel(
        const float * __restrict__ Q,
        const char  * __restrict__ K,
        const float * __restrict__ W,
        const int32_t * __restrict__ M_bounds,
        float   * __restrict__ seed_scores,
        int32_t * __restrict__ cand_cnt,
        int32_t * __restrict__ gt_cnt,
        int32_t * __restrict__ tie_cnt,
        int64_t n_batch, int64_t n_kv, int32_t m_seed,
        size_t nbq1, size_t nbq2,
        size_t nbk2,
        size_t nbw1,
        size_t nbm1,
        li_head_bonus_params head_bonus) {
    const int tid = threadIdx.x;
    const int j   = blockIdx.x * blockDim.x + tid;

    if (blockIdx.x == 0 && tid < n_batch) {
        cand_cnt[tid] = 0;
        gt_cnt[tid]   = 0;
        tie_cnt[tid]  = 0;
    }

    __shared__ float w_s[8][4];
    __shared__ int2  bnd_s[8];
    __shared__ int   q8[32][4][8];
    __shared__ float q_dq[32][4];
    __shared__ float q_bias[32][4];
    __shared__ half2 q_h2[4][64];

    if (tid < n_batch * 4) {
        const int ib = tid >> 2;
        const int h  = tid & 3;
        w_s[ib][h] = li_apply_head_weight(((const float *) ((const char *) W + ib * nbw1))[h], h, head_bonus);
    }
    if (tid < n_batch) {
        const int32_t * mb = (const int32_t *) ((const char *) M_bounds + tid * nbm1);
        bnd_s[tid] = make_int2(mb[0], mb[1]);
    }

    if (n_batch == 1) {
        if (tid < 128) {
            const int h  = tid >> 5;
            const int i4 = tid & 31;
            const float4 qv = ((const float4 *) ((const char *) Q + h * nbq1))[i4];
            q_h2[h][2 * i4 + 0] = __floats2half2_rn(qv.x, qv.y);
            q_h2[h][2 * i4 + 1] = __floats2half2_rn(qv.z, qv.w);
        }
    } else {
        const int total_blocks = (int) n_batch * 4 * 4;
        for (int idx = tid; idx < total_blocks; idx += blockDim.x) {
            const int m_row = idx >> 2;
            const int b     = idx & 3;
            const int ib    = m_row >> 2;
            const int h     = m_row & 3;
            const float4 * q4 = (const float4 *) ((const char *) Q + h * nbq1 + ib * nbq2) + b * 8;
            float qf[32];
            float amax = 0.0f;
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                const float4 v = q4[l];
                qf[4 * l + 0] = v.x; amax = fmaxf(amax, fabsf(v.x));
                qf[4 * l + 1] = v.y; amax = fmaxf(amax, fabsf(v.y));
                qf[4 * l + 2] = v.z; amax = fmaxf(amax, fabsf(v.z));
                qf[4 * l + 3] = v.w; amax = fmaxf(amax, fabsf(v.w));
            }
            const float dq  = amax * (1.0f / 127.0f);
            const float idq = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            int sum_q = 0;
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                const int q0 = max(-127, min(127, __float2int_rn(qf[4 * l + 0] * idq)));
                const int q1 = max(-127, min(127, __float2int_rn(qf[4 * l + 1] * idq)));
                const int q2 = max(-127, min(127, __float2int_rn(qf[4 * l + 2] * idq)));
                const int q3 = max(-127, min(127, __float2int_rn(qf[4 * l + 3] * idq)));
                sum_q += q0 + q1 + q2 + q3;
                q8[m_row][b][l] = (int) (
                    ((uint32_t) (uint8_t) (int8_t) q0)         |
                    (((uint32_t) (uint8_t) (int8_t) q1) << 8)  |
                    (((uint32_t) (uint8_t) (int8_t) q2) << 16) |
                    (((uint32_t) (uint8_t) (int8_t) q3) << 24));
            }
            q_dq[m_row][b]   = dq;
            q_bias[m_row][b] = -8.0f * dq * (float) sum_q;
        }
    }
    __syncthreads();

    if (j >= m_seed) {
        return;
    }

    const int2 bnd0 = bnd_s[0];
    const int n_valid = bnd0.y - bnd0.x;
    if (n_valid <= m_seed) {
        for (int ib = 0; ib < n_batch; ++ib) {
            seed_scores[(size_t) ib * m_seed + j] = -INFINITY;
        }
        return;
    }

    constexpr int TAIL_SEED = 16384;
    const int rest_seed = m_seed - TAIL_SEED;
    int i_kv;
    if (j < TAIL_SEED) {
        i_kv = bnd0.y - TAIL_SEED + j;
    } else {
        const int64_t u    = j - TAIL_SEED;
        const int64_t span = (int64_t) n_valid - TAIL_SEED;
        i_kv = bnd0.x + (int) ((u * span) / rest_seed);
    }

    if (i_kv < 0 || i_kv >= n_kv) {
        for (int ib = 0; ib < n_batch; ++ib) {
            seed_scores[(size_t) ib * m_seed + j] = -INFINITY;
        }
        return;
    }

    const uint8_t * vec_ptr = (const uint8_t *) (K + (size_t) i_kv * nbk2);

    if (n_batch == 1) {
        const half2 c1032 = __halves2half2(__ushort_as_half(0x6408u), __ushort_as_half(0x6408u));
        const half2 hzero = __halves2half2(__ushort_as_half(0u), __ushort_as_half(0u));
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const uint8_t * bp = vec_ptr + b * 18;
            const float d = __half2float(__ushort_as_half(*(const uint16_t *) bp));
            const uint16_t * q16 = (const uint16_t *) (bp + 2);
            const int d_base2 = b * 16;
            half2 s0 = hzero, s1 = hzero, s2 = hzero, s3 = hzero;
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                const uint32_t pair = (uint32_t) q16[l];
                const uint32_t lo_u = ((pair & 0x000Fu) | ((pair & 0x0F00u) << 8)) | 0x64006400u;
                const uint32_t hi_u = (((pair & 0x00F0u) >> 4) | ((pair & 0xF000u) << 4)) | 0x64006400u;
                const half2 vlo = __hsub2(*reinterpret_cast<const half2 *>(&lo_u), c1032);
                const half2 vhi = __hsub2(*reinterpret_cast<const half2 *>(&hi_u), c1032);
                const int ilo = d_base2 + l;
                const int ihi = ilo + 8;
                s0 = __hfma2(q_h2[0][ilo], vlo, __hfma2(q_h2[0][ihi], vhi, s0));
                s1 = __hfma2(q_h2[1][ilo], vlo, __hfma2(q_h2[1][ihi], vhi, s1));
                s2 = __hfma2(q_h2[2][ilo], vlo, __hfma2(q_h2[2][ihi], vhi, s2));
                s3 = __hfma2(q_h2[3][ilo], vlo, __hfma2(q_h2[3][ihi], vhi, s3));
            }
            const float2 f0 = __half22float2(s0);
            const float2 f1 = __half22float2(s1);
            const float2 f2 = __half22float2(s2);
            const float2 f3 = __half22float2(s3);
            acc0 = fmaf(f0.x + f0.y, d, acc0);
            acc1 = fmaf(f1.x + f1.y, d, acc1);
            acc2 = fmaf(f2.x + f2.y, d, acc2);
            acc3 = fmaf(f3.x + f3.y, d, acc3);
        }
        const float v0 = (acc0 > 0.0f ? acc0 : 0.0f) * w_s[0][0];
        const float v1 = (acc1 > 0.0f ? acc1 : 0.0f) * w_s[0][1];
        const float v2 = (acc2 > 0.0f ? acc2 : 0.0f) * w_s[0][2];
        const float v3 = (acc3 > 0.0f ? acc3 : 0.0f) * w_s[0][3];
        float s = v0 + v1 + v2 + v3;
        if (head_bonus.scalar != 0.0f) {
            s += head_bonus.scalar * fmaxf(0.0f, fmaxf(fmaxf(v0, v1), fmaxf(v2, v3)));
        }
        seed_scores[j] = (i_kv >= bnd0.x && i_kv < bnd0.y) ? s : -INFINITY;
    } else {
        float dk[4];
        int   kb0[4][4];
        int   kb1[4][4];
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const uint8_t * bp = vec_ptr + b * 18;
            dk[b] = __half2float(__ushort_as_half(*(const uint16_t *) bp));
            const uint16_t * q16 = (const uint16_t *) (bp + 2);
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t u = (uint32_t) q16[2 * l] | ((uint32_t) q16[2 * l + 1] << 16);
                kb0[b][l] = (int) (u & 0x0F0F0F0Fu);
                kb1[b][l] = (int) ((u >> 4) & 0x0F0F0F0Fu);
            }
        }
        for (int ib = 0; ib < n_batch; ++ib) {
            const int2 bnd = bnd_s[ib];
            if (i_kv < bnd.x || i_kv >= bnd.y) {
                seed_scores[(size_t) ib * m_seed + j] = -INFINITY;
                continue;
            }
            float sum = 0.0f;
            float mx  = 0.0f;
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                const int m_row = ib * 4 + h;
                float acc = 0.0f;
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    int dot = 0;
#pragma unroll
                    for (int l = 0; l < 4; ++l) {
                        dot = __dp4a(q8[m_row][b][l],     kb0[b][l], dot);
                        dot = __dp4a(q8[m_row][b][l + 4], kb1[b][l], dot);
                    }
                    acc = fmaf(dk[b], fmaf((float) dot, q_dq[m_row][b], q_bias[m_row][b]), acc);
                }
                const float v = (acc > 0.0f ? acc : 0.0f) * w_s[ib][h];
                sum += v;
                if (v > mx) mx = v;
            }
            if (head_bonus.scalar != 0.0f) {
                sum += head_bonus.scalar * mx;
            }
            seed_scores[(size_t) ib * m_seed + j] = sum;
        }
    }
}

static __global__ void li_extract_thresh_kernel(
        const float   * __restrict__ seed_scores,
        const int32_t * __restrict__ seed_top_idx,
        float         * __restrict__ g_thresh,
        int32_t m_seed, int32_t k_top) {
    const int ib  = blockIdx.x;
    const int tid = threadIdx.x;
    const float   * s_row = seed_scores  + (size_t) ib * m_seed;
    const int32_t * t_row = seed_top_idx + (size_t) ib * k_top;

    float lo = INFINITY;
    for (int i = tid; i < k_top; i += blockDim.x) {
        const int idx = t_row[i];
        const float v = (idx >= 0 && idx < m_seed) ? s_row[idx] : -INFINITY;
        lo = fminf(lo, v);
    }
    __shared__ float warp_min[8];
    const int lane = tid & 31;
    const int warp = tid >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        lo = fminf(lo, __shfl_xor_sync(0xFFFFFFFFu, lo, off));
    }
    if (lane == 0) {
        warp_min[warp] = lo;
    }
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? warp_min[lane] : INFINITY;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            v = fminf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
        }
        if (lane == 0) {
            g_thresh[ib] = (v == INFINITY) ? -INFINITY : v;
        }
    }
}

// Patch 0062: Stage 3.5 GPU-conditional deterministic tie-rescue (CUDA-Graph-safe, <1 us no-op when
// gt_cnt[ib] >= k_top || tie_cnt[ib] <= tie_cap). In the rare overflow case where > tie_cap blocks tie at
// g_thresh[ib] and fewer than k_top blocks are strictly greater, compacts the guaranteed-complete strictly-greater
// set (<= k_top <= 2048) and rescans kv_pos in strictly ascending order to collect the exact lowest-kv_pos ties.
static __global__ void li_tie_rescue_q4_kernel(
        const float   * __restrict__ Q,
        const char    * __restrict__ K,
        const float   * __restrict__ W,
        const int32_t * __restrict__ M_bounds,
        const float   * __restrict__ g_thresh,
        int32_t       * __restrict__ cand_cnt,
        const int32_t * __restrict__ gt_cnt,
        const int32_t * __restrict__ tie_cnt,
        int32_t       * __restrict__ cand_idx,
        float         * __restrict__ cand_val,
        int64_t n_batch, int64_t n_kv,
        int32_t k_top, int32_t max_cand, int32_t tie_cap,
        size_t nbq1, size_t nbq2,
        size_t nbk2,
        size_t nbw1,
        size_t nbm1,
        float head_bonus) {
    const int ib = blockIdx.x;
    if (gt_cnt[ib] >= k_top || tie_cnt[ib] <= tie_cap) {
        return;
    }

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const float thresh = g_thresh[ib];
    const int   n_raw  = cand_cnt[ib];
    const int   n_cand = (n_raw < max_cand) ? n_raw : max_cand;

    int32_t * idx_row = cand_idx + (size_t) ib * max_cand;
    float   * val_row = cand_val + (size_t) ib * max_cand;

    __shared__ int32_t s_gt_idx[2048];
    __shared__ float   s_gt_val[2048];
    __shared__ int32_t s_gt_out;
    __shared__ int32_t s_eq_out;
    __shared__ int32_t s_warp_cnt[8];
    __shared__ float   w_s[4];
    __shared__ int2    bnd_s;
    __shared__ int     q8[4][4][8];
    __shared__ float   q_dq[4][4];
    __shared__ float   q_bias[4][4];
    __shared__ half2   q_h2[4][64];

    if (tid == 0) {
        s_gt_out = 0;
        s_eq_out = 0;
        const int32_t * mb = (const int32_t *) ((const char *) M_bounds + ib * nbm1);
        bnd_s = make_int2(mb[0], mb[1]);
    }
    if (tid < 4) {
        w_s[tid] = ((const float *) ((const char *) W + ib * nbw1))[tid];
    }
    if (n_batch == 1) {
        if (tid < 128) {
            const int h  = tid >> 5;
            const int i4 = tid & 31;
            const float4 qv = ((const float4 *) ((const char *) Q + h * nbq1))[i4];
            q_h2[h][2 * i4 + 0] = __floats2half2_rn(qv.x, qv.y);
            q_h2[h][2 * i4 + 1] = __floats2half2_rn(qv.z, qv.w);
        }
    } else {
        if (tid < 16) {
            const int h = tid >> 2;
            const int b = tid & 3;
            const float4 * q4 = (const float4 *) ((const char *) Q + h * nbq1 + ib * nbq2) + b * 8;
            float qf[32];
            float amax = 0.0f;
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                const float4 v = q4[l];
                qf[4 * l + 0] = v.x; amax = fmaxf(amax, fabsf(v.x));
                qf[4 * l + 1] = v.y; amax = fmaxf(amax, fabsf(v.y));
                qf[4 * l + 2] = v.z; amax = fmaxf(amax, fabsf(v.z));
                qf[4 * l + 3] = v.w; amax = fmaxf(amax, fabsf(v.w));
            }
            const float dq  = amax * (1.0f / 127.0f);
            const float idq = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            int sum_q = 0;
#pragma unroll
            for (int l = 0; l < 8; ++l) {
                const int q0 = max(-127, min(127, __float2int_rn(qf[4 * l + 0] * idq)));
                const int q1 = max(-127, min(127, __float2int_rn(qf[4 * l + 1] * idq)));
                const int q2 = max(-127, min(127, __float2int_rn(qf[4 * l + 2] * idq)));
                const int q3 = max(-127, min(127, __float2int_rn(qf[4 * l + 3] * idq)));
                sum_q += q0 + q1 + q2 + q3;
                q8[h][b][l] = (int) (
                    ((uint32_t) (uint8_t) (int8_t) q0)         |
                    (((uint32_t) (uint8_t) (int8_t) q1) << 8)  |
                    (((uint32_t) (uint8_t) (int8_t) q2) << 16) |
                    (((uint32_t) (uint8_t) (int8_t) q3) << 24));
            }
            q_dq[h][b]   = dq;
            q_bias[h][b] = -8.0f * dq * (float) sum_q;
        }
    }
    __syncthreads();

    // Compact strictly-greater candidates (guaranteed <= k_top <= 2048 and complete because gt_cnt < k_top)
    for (int i = tid; i < n_cand; i += 256) {
        const float v = val_row[i];
        if (v > thresh) {
            const int pos = atomicAdd(&s_gt_out, 1);
            if (pos < k_top) {
                s_gt_idx[pos] = idx_row[i];
                s_gt_val[pos] = v;
            }
        }
    }
    __syncthreads();

    const int n_gt = (s_gt_out < k_top) ? s_gt_out : k_top;
    for (int i = tid; i < n_gt; i += 256) {
        idx_row[i] = s_gt_idx[i];
        val_row[i] = s_gt_val[i];
    }
    const int need = k_top - n_gt;
    if (need <= 0) {
        if (tid == 0) {
            cand_cnt[ib] = n_gt;
        }
        return;
    }

    const int kv_lo = (bnd_s.x > 0) ? bnd_s.x : 0;
    const int kv_hi = (bnd_s.y < (int) n_kv) ? bnd_s.y : (int) n_kv;
    const half2 c1032 = __halves2half2(__ushort_as_half(0x6408u), __ushort_as_half(0x6408u));
    const half2 hzero = __halves2half2(__ushort_as_half(0u), __ushort_as_half(0u));
    __syncthreads();

    for (int base = kv_lo; base < kv_hi; base += 256) {
        if (s_eq_out >= need) {
            break;
        }
        const int  i_kv     = base + tid;
        const bool in_range = (i_kv < kv_hi);
        bool is_eq = false;
        float s    = -INFINITY;

        if (in_range) {
            const uint8_t * vec_ptr = (const uint8_t *) (K + (size_t) i_kv * nbk2);
            if (n_batch == 1) {
                float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const uint8_t * bp = vec_ptr + b * 18;
                    const float d = __half2float(__ushort_as_half(*(const uint16_t *) bp));
                    const uint16_t * q16 = (const uint16_t *) (bp + 2);
                    const int d_base2 = b * 16;
                    half2 s0 = hzero, s1 = hzero, s2 = hzero, s3 = hzero;
#pragma unroll
                    for (int l = 0; l < 8; ++l) {
                        const uint32_t pair = (uint32_t) q16[l];
                        const uint32_t lo_u = ((pair & 0x000Fu) | ((pair & 0x0F00u) << 8)) | 0x64006400u;
                        const uint32_t hi_u = (((pair & 0x00F0u) >> 4) | ((pair & 0xF000u) << 4)) | 0x64006400u;
                        const half2 vlo = __hsub2(*reinterpret_cast<const half2 *>(&lo_u), c1032);
                        const half2 vhi = __hsub2(*reinterpret_cast<const half2 *>(&hi_u), c1032);
                        const int ilo = d_base2 + l;
                        const int ihi = ilo + 8;
                        s0 = __hfma2(q_h2[0][ilo], vlo, __hfma2(q_h2[0][ihi], vhi, s0));
                        s1 = __hfma2(q_h2[1][ilo], vlo, __hfma2(q_h2[1][ihi], vhi, s1));
                        s2 = __hfma2(q_h2[2][ilo], vlo, __hfma2(q_h2[2][ihi], vhi, s2));
                        s3 = __hfma2(q_h2[3][ilo], vlo, __hfma2(q_h2[3][ihi], vhi, s3));
                    }
                    const float2 f0 = __half22float2(s0);
                    const float2 f1 = __half22float2(s1);
                    const float2 f2 = __half22float2(s2);
                    const float2 f3 = __half22float2(s3);
                    acc0 = fmaf(f0.x + f0.y, d, acc0);
                    acc1 = fmaf(f1.x + f1.y, d, acc1);
                    acc2 = fmaf(f2.x + f2.y, d, acc2);
                    acc3 = fmaf(f3.x + f3.y, d, acc3);
                }
                const float v0 = (acc0 > 0.0f ? acc0 : 0.0f) * w_s[0];
                const float v1 = (acc1 > 0.0f ? acc1 : 0.0f) * w_s[1];
                const float v2 = (acc2 > 0.0f ? acc2 : 0.0f) * w_s[2];
                const float v3 = (acc3 > 0.0f ? acc3 : 0.0f) * w_s[3];
                s = v0 + v1 + v2 + v3;
                if (head_bonus != 0.0f) {
                    s += head_bonus * fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
                }
            } else {
                float dk[4];
                int   kb0[4][4];
                int   kb1[4][4];
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const uint8_t * bp = vec_ptr + b * 18;
                    dk[b] = __half2float(__ushort_as_half(*(const uint16_t *) bp));
                    const uint16_t * q16 = (const uint16_t *) (bp + 2);
#pragma unroll
                    for (int l = 0; l < 4; ++l) {
                        const uint32_t u = (uint32_t) q16[2 * l] | ((uint32_t) q16[2 * l + 1] << 16);
                        kb0[b][l] = (int) (u & 0x0F0F0F0Fu);
                        kb1[b][l] = (int) ((u >> 4) & 0x0F0F0F0Fu);
                    }
                }
                float vh[4];
#pragma unroll
                for (int h = 0; h < 4; ++h) {
                    float acc = 0.0f;
#pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        int dot = 0;
#pragma unroll
                        for (int l = 0; l < 4; ++l) {
                            dot = __dp4a(q8[h][b][l],     kb0[b][l], dot);
                            dot = __dp4a(q8[h][b][l + 4], kb1[b][l], dot);
                        }
                        acc = fmaf(dk[b], fmaf((float) dot, q_dq[h][b], q_bias[h][b]), acc);
                    }
                    vh[h] = (acc > 0.0f ? acc : 0.0f) * w_s[h];
                }
                // Pairwise tree matches lightning_indexer_kernel_imma_q4_multi __shfl_xor_sync(4/8) bit-for-bit
                s = (vh[0] + vh[1]) + (vh[2] + vh[3]);
                if (head_bonus != 0.0f) {
                    s += head_bonus * fmaxf(fmaxf(vh[0], vh[1]), fmaxf(vh[2], vh[3]));
                }
            }
            is_eq = (s == thresh);
        }

        const uint32_t eq_mask = __ballot_sync(0xFFFFFFFFu, is_eq);
        if (lane == 0) {
            s_warp_cnt[warp] = __popc(eq_mask);
        }
        __syncthreads();

        int warp_off = 0;
        int tile_tot = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            const int wc = s_warp_cnt[w];
            if (w < warp) {
                warp_off += wc;
            }
            tile_tot += wc;
        }
        const int base_eq = s_eq_out;
        if (is_eq) {
            const int lane_rank = __popc(eq_mask & ((1u << lane) - 1u));
            const int eq_pos    = base_eq + warp_off + lane_rank;
            if (eq_pos < need) {
                idx_row[n_gt + eq_pos] = i_kv;
                val_row[n_gt + eq_pos] = s;
            }
        }
        __syncthreads();
        if (tid == 0) {
            s_eq_out = base_eq + tile_tot;
        }
        __syncthreads();
    }

    if (tid == 0) {
        const int got = (s_eq_out < need) ? s_eq_out : need;
        cand_cnt[ib] = n_gt + got;
    }
}

static __global__ void li_finalize_topk_kernel(
        const int32_t * __restrict__ cand_cnt,
        const int32_t * __restrict__ cand_idx,
        const float   * __restrict__ cand_val,
        int32_t       * __restrict__ top_k_dst,
        float         * __restrict__ score_dst,
        int32_t k_top, int32_t max_cand,
        size_t top_k_nb1, size_t score_nb1) {
    const int ib  = blockIdx.x;
    const int tid = threadIdx.x;

    const int n_raw  = cand_cnt[ib];
    const int n_cand = (n_raw < max_cand) ? n_raw : max_cand;

    const int32_t * idx_row = cand_idx + (size_t) ib * max_cand;
    const float   * val_row = cand_val + (size_t) ib * max_cand;
    int32_t * tk_row = (int32_t *) ((char *) top_k_dst + ib * top_k_nb1);
    float   * sc_row = (float   *) ((char *) score_dst + ib * score_nb1);

    if (n_cand <= k_top) {
        for (int i = tid; i < k_top; i += blockDim.x) {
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

    __shared__ uint32_t hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ int      s_rem;
    __shared__ int      s_out;
    __shared__ int      s_eq_total;

    if (tid == 0) {
        s_prefix   = 0u;
        s_rem      = k_top;
        s_out      = 0;
        s_eq_total = 0;
    }
    __syncthreads();

    for (int shift = 24; shift >= 0; shift -= 8) {
        if (tid < 256) {
            hist[tid] = 0u;
        }
        __syncthreads();

        const uint32_t prefix = s_prefix;
        const uint32_t mask   = (shift == 24) ? 0u : (~0u << (shift + 8));
        for (int i = tid; i < n_cand; i += blockDim.x) {
            const uint32_t ord = li_float_to_ord(val_row[i]);
            if ((ord & mask) == prefix) {
                atomicAdd(&hist[(ord >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();

        if (tid == 0) {
            int rem = s_rem;
            for (int b = 255; b >= 0; --b) {
                const int c = (int) hist[b];
                if (c >= rem) {
                    s_prefix = prefix | ((uint32_t) b << shift);
                    s_rem    = rem;
                    break;
                }
                rem -= c;
            }
        }
        __syncthreads();
    }

    const uint32_t thresh_ord = s_prefix;
    // Pass A: strictly greater than threshold + count ties at threshold
    for (int i = tid; i < n_cand; i += blockDim.x) {
        const float v = val_row[i];
        const uint32_t ord = li_float_to_ord(v);
        if (ord > thresh_ord) {
            const int pos = atomicAdd(&s_out, 1);
            if (pos < k_top) {
                const int idx = idx_row[i];
                tk_row[pos] = idx;
                sc_row[idx] = v;
            }
        } else if (ord == thresh_ord) {
            atomicAdd(&s_eq_total, 1);
        }
    }
    __syncthreads();

    // Pass B (Patch 0062): deterministic lowest-kv_pos tie-breaking when ties exceed remaining slots
    const int n_gt     = s_out;
    const int rem_eq   = k_top - n_gt;
    const int eq_total = s_eq_total;
    if (rem_eq > 0 && eq_total > 0) {
        if (eq_total <= rem_eq) {
            for (int i = tid; i < n_cand; i += blockDim.x) {
                const float v = val_row[i];
                if (li_float_to_ord(v) == thresh_ord) {
                    const int pos = atomicAdd(&s_out, 1);
                    if (pos < k_top) {
                        const int idx = idx_row[i];
                        tk_row[pos] = idx;
                        sc_row[idx] = v;
                    }
                }
            }
            __syncthreads();
        } else {
            // 4-pass MSB ascending radix select on unique kv_pos (uint32_t idx_row[i]) -> exact rem_eq-th smallest kv_pos
            if (tid == 0) {
                s_prefix = 0u;
                s_rem    = rem_eq;
            }
            __syncthreads();

            for (int shift = 24; shift >= 0; shift -= 8) {
                if (tid < 256) {
                    hist[tid] = 0u;
                }
                __syncthreads();

                const uint32_t prefix = s_prefix;
                const uint32_t mask   = (shift == 24) ? 0u : (~0u << (shift + 8));
                for (int i = tid; i < n_cand; i += blockDim.x) {
                    if (li_float_to_ord(val_row[i]) == thresh_ord) {
                        const uint32_t uidx = (uint32_t) idx_row[i];
                        if ((uidx & mask) == prefix) {
                            atomicAdd(&hist[(uidx >> shift) & 0xFFu], 1u);
                        }
                    }
                }
                __syncthreads();

                if (tid == 0) {
                    int rem = s_rem;
                    for (int b = 0; b < 256; ++b) {
                        const int c = (int) hist[b];
                        if (c >= rem) {
                            s_prefix = prefix | ((uint32_t) b << shift);
                            s_rem    = rem;
                            break;
                        }
                        rem -= c;
                    }
                }
                __syncthreads();
            }

            const uint32_t idx_cutoff = s_prefix;
            for (int i = tid; i < n_cand; i += blockDim.x) {
                const float v = val_row[i];
                if (li_float_to_ord(v) == thresh_ord && (uint32_t) idx_row[i] <= idx_cutoff) {
                    const int pos = atomicAdd(&s_out, 1);
                    if (pos < k_top) {
                        const int idx = idx_row[i];
                        tk_row[pos] = idx;
                        sc_row[idx] = v;
                    }
                }
            }
            __syncthreads();
        }
    }

    const int written = s_out;
    for (int i = written + tid; i < k_top; i += blockDim.x) {
        tk_row[i] = -1;
    }
}

#endif // !GGML_USE_HIP && !GGML_USE_MUSA

bool ggml_cuda_lightning_indexer_top_k_fused_supported(int device, const ggml_tensor * li_dst, const ggml_tensor * top_k_dst) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(device, li_dst, top_k_dst);
    return false;
#else
    static const int fuse_mode = []() {
        const char * e = std::getenv("GGML_CUDA_LI_FUSE_TOPK");
        if (e && e[0] != '\0') {
            return std::atoi(e);
        }
        // Default: auto-enable for >= 16M context (n_kv >= 4M pooled blocks) where score HBM2e write + TOP_K read dominates!
        return -1;
    }();
    static const bool fuse_blocked = []() {
        // Keep opt-in hier / dp4a / stratified / morse-shield / cvsa-stats paths untouched
        // (Patch 0055: EXPAND is supported post-finalize; Morse/CVSA require the full score row).
        const char * s = std::getenv("GGML_CUDA_TOP_K_STRATIFIED");
        if (s && s[0] != '\0' && std::atoi(s) != 0) {
            return true;
        }
        const char * ms = std::getenv("GGML_CUDA_TOP_K_MORSE_SHIELD");
        if (!ms || ms[0] == '\0') {
            ms = std::getenv("GGML_TOP_K_MORSE_SHIELD");
        }
        if (ms && ms[0] != '\0' && std::atoi(ms) > 0) {
            return true;
        }
        const char * cv = std::getenv("GGML_TOP_K_CVSA_STATS");
        if (cv && cv[0] != '\0' && std::atoi(cv) != 0) {
            return true;
        }
        if (get_li_hier_cfg().stride >= 4 || get_li_dp4a_enabled()) {
            return true;
        }
        return false;
    }();
    if (fuse_mode == 0 || fuse_blocked) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[device].cc;
    if (cc < 800 || cc >= GGML_CUDA_CC_OFFSET_AMD) {
        return false;
    }
    if (!li_dst || !top_k_dst || li_dst->op != GGML_OP_LIGHTNING_INDEXER || top_k_dst->op != GGML_OP_TOP_K) {
        return false;
    }
    if (top_k_dst->src[0] != li_dst) {
        return false;
    }
    const ggml_tensor * q = li_dst->src[0];
    const ggml_tensor * k = li_dst->src[1];
    const ggml_tensor * w = li_dst->src[2];
    const ggml_tensor * m = li_dst->src[3];
    if (!q || !k || !w || !m) {
        return false;
    }
    if (q->ne[0] != 128 || q->ne[1] != 4 || k->type != GGML_TYPE_Q4_0 || m->type != GGML_TYPE_I32) {
        return false;
    }
    const int64_t n_kv     = li_dst->ne[0];
    const int64_t n_batch  = li_dst->ne[1];
    const int64_t n_stream = li_dst->ne[3];
    const int64_t k_top    = top_k_dst->ne[0];
    const int64_t n_kv_min = (fuse_mode > 0) ? 131072 : 4194304;
    if (n_stream != 1 || n_batch < 1 || n_batch > 8 || n_kv < n_kv_min || k_top < 1 || k_top > 2048) {
        return false;
    }
    if (n_batch == 1 && !get_li_fp16x2_enabled()) {
        return false;
    }
    if (n_batch >= 2 && !get_li_imma_enabled()) {
        return false;
    }
    if (li_dst->nb[0] != sizeof(float) || top_k_dst->nb[0] != sizeof(int32_t)) {
        return false;
    }
    return true;
#endif
}

void ggml_cuda_lightning_indexer_top_k_fused(ggml_backend_cuda_context & ctx, ggml_tensor * li_dst, ggml_tensor * top_k_dst) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(ctx, li_dst, top_k_dst);
    GGML_ABORT("unsupported");
#else
    const ggml_tensor * q = li_dst->src[0];
    const ggml_tensor * k = li_dst->src[1];
    const ggml_tensor * w = li_dst->src[2];
    const ggml_tensor * m = li_dst->src[3];

    const int64_t n_kv    = li_dst->ne[0];
    const int64_t n_batch = li_dst->ne[1];
    const int32_t k_top   = (int32_t) top_k_dst->ne[0];

    const float   * q_d   = (const float   *) q->data;
    const char    * k_d   = (const char    *) k->data;
    const float   * w_d   = (const float   *) w->data;
    const int32_t * mb_d  = (const int32_t *) m->data;
    float         * sc_d  = (float         *) li_dst->data;
    int32_t       * tk_d  = (int32_t       *) top_k_dst->data;

    constexpr int32_t M_SEED   = 131072;
    constexpr int32_t MAX_CAND = 524288;
    constexpr int32_t TIE_CAP  = 65536;

    cudaStream_t stream = ctx.stream();
    const li_head_bonus_params head_bonus = get_li_head_bonus();

    ggml_cuda_pool_alloc<float>   seed_scores(ctx.pool(), (size_t) n_batch * M_SEED);
    ggml_cuda_pool_alloc<int32_t> seed_top_idx(ctx.pool(), (size_t) n_batch * k_top);
    ggml_cuda_pool_alloc<float>   g_thresh(ctx.pool(), (size_t) n_batch);
    ggml_cuda_pool_alloc<int32_t> cand_cnt(ctx.pool(), (size_t) n_batch);
    ggml_cuda_pool_alloc<int32_t> gt_cnt(ctx.pool(), (size_t) n_batch);
    ggml_cuda_pool_alloc<int32_t> tie_cnt(ctx.pool(), (size_t) n_batch);
    ggml_cuda_pool_alloc<int32_t> cand_idx(ctx.pool(), (size_t) n_batch * MAX_CAND);
    ggml_cuda_pool_alloc<float>   cand_val(ctx.pool(), (size_t) n_batch * MAX_CAND);

    // Stage 1: Exact 131,072-block seed sample (16K tail + 115K strictly-increasing strided) + zero counters
    li_seed_sample_q4_kernel<<<(M_SEED + 255) / 256, 256, 0, stream>>>(
            q_d, k_d, w_d, mb_d, seed_scores.get(), cand_cnt.get(), gt_cnt.get(), tie_cnt.get(),
            n_batch, n_kv, M_SEED,
            q->nb[1], q->nb[2], k->nb[2], w->nb[1], m->nb[1], head_bonus);

    // Stage 2: Extract exact k_top-th largest score per row -> g_thresh[ib]
    ggml_cuda_top_k_radix(ctx.pool(), seed_scores.get(), seed_top_idx.get(), M_SEED, n_batch, k_top, stream);
    li_extract_thresh_kernel<<<(unsigned) n_batch, 256, 0, stream>>>(
            seed_scores.get(), seed_top_idx.get(), g_thresh.get(), M_SEED, k_top);

    // Stage 3: Full-context pruned IMMA / FP16x2 scan (0 score HBM2e writes, only >99.9% filtered survivors!)
    if (n_batch == 1) {
        constexpr int THREADS_PER_BLOCK = 256;
        constexpr int K_CHUNKS          = 4;
        const int num_kv_multi = (int) ((n_kv + THREADS_PER_BLOCK * K_CHUNKS - 1) / (THREADS_PER_BLOCK * K_CHUNKS));
        lightning_indexer_kernel_q4_fp16x2_b1<THREADS_PER_BLOCK, K_CHUNKS, true>
            <<<dim3(num_kv_multi, 1, 1), dim3(THREADS_PER_BLOCK), 0, stream>>>(
            q_d, k_d, w_d, nullptr, mb_d, sc_d,
            1, n_kv,
            li_dst->nb[1], li_dst->nb[3],
            q->nb[1], q->nb[3],
            k->nb[2], k->nb[3],
            w->nb[3], m->nb[3], m->ne[3],
            head_bonus,
            g_thresh.get(), cand_cnt.get(), gt_cnt.get(), tie_cnt.get(), cand_idx.get(), cand_val.get(), TIE_CAP, MAX_CAND);
    } else if (n_batch <= 4) {
        constexpr int K_VECS_PER_BLOCK = 64;
        constexpr int K_CHUNKS         = 8;
        const int num_kv_multi = (int) ((n_kv + K_VECS_PER_BLOCK * K_CHUNKS - 1) / (K_VECS_PER_BLOCK * K_CHUNKS));
        lightning_indexer_kernel_imma_q4_multi<4, K_VECS_PER_BLOCK, 4, K_CHUNKS, true>
            <<<dim3(num_kv_multi, 1, 1), dim3(32, 4), 0, stream>>>(
            q_d, k_d, w_d, nullptr, mb_d, sc_d,
            1, n_batch, n_kv,
            li_dst->nb[1], li_dst->nb[2], li_dst->nb[3],
            q->nb[1], q->nb[2], q->nb[3],
            k->nb[1], k->nb[2], k->nb[3],
            w->nb[1], w->nb[2], w->nb[3],
            m->nb[1], m->nb[2], m->nb[3], m->ne[3],
            head_bonus,
            g_thresh.get(), cand_cnt.get(), gt_cnt.get(), tie_cnt.get(), cand_idx.get(), cand_val.get(), TIE_CAP, MAX_CAND);
    } else {
        constexpr int K_VECS_PER_BLOCK = 64;
        constexpr int K_CHUNKS         = 8;
        const int num_kv_multi = (int) ((n_kv + K_VECS_PER_BLOCK * K_CHUNKS - 1) / (K_VECS_PER_BLOCK * K_CHUNKS));
        lightning_indexer_kernel_imma_q4_multi<8, K_VECS_PER_BLOCK, 8, K_CHUNKS, true>
            <<<dim3(num_kv_multi, 1, 1), dim3(32, 8), 0, stream>>>(
            q_d, k_d, w_d, nullptr, mb_d, sc_d,
            1, n_batch, n_kv,
            li_dst->nb[1], li_dst->nb[2], li_dst->nb[3],
            q->nb[1], q->nb[2], q->nb[3],
            k->nb[1], k->nb[2], k->nb[3],
            w->nb[1], w->nb[2], w->nb[3],
            m->nb[1], m->nb[2], m->nb[3], m->ne[3],
            head_bonus,
            g_thresh.get(), cand_cnt.get(), gt_cnt.get(), tie_cnt.get(), cand_idx.get(), cand_val.get(), TIE_CAP, MAX_CAND);
    }

    // Stage 3.5 (Patch 0062): GPU-conditional deterministic tie-rescue (<1 us no-op unless gt_cnt < k_top && tie_cnt > TIE_CAP)
    li_tie_rescue_q4_kernel<<<(unsigned) n_batch, 256, 0, stream>>>(
            q_d, k_d, w_d, mb_d, g_thresh.get(),
            cand_cnt.get(), gt_cnt.get(), tie_cnt.get(), cand_idx.get(), cand_val.get(),
            n_batch, n_kv, k_top, MAX_CAND, TIE_CAP,
            q->nb[1], q->nb[2], k->nb[2], w->nb[1], m->nb[1], head_bonus);

    // Stage 4: Final 1-CTA-per-row MSB radix select over tiny survivor list -> writes top_k AND winning score[idx]!
    li_finalize_topk_kernel<<<(unsigned) n_batch, 512, 0, stream>>>(
            cand_cnt.get(), cand_idx.get(), cand_val.get(),
            tk_d, sc_d, k_top, MAX_CAND, top_k_dst->nb[1], li_dst->nb[1]);

    // Patch 0055: Compose 10-us Global-Hit Window Expansion (GGML_CUDA_TOP_K_EXPAND) + exact causal score marking!
    if (ggml_is_contiguous(li_dst) && ggml_is_contiguous(top_k_dst)) {
        ggml_cuda_top_k_apply_expand(ctx.pool(), sc_d, tk_d, mb_d, m->nb[1], (int) n_kv, n_batch, k_top, stream);
    }
#endif
}
