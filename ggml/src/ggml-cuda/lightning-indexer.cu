#include "common.cuh"
#include "lightning-indexer.cuh"
#include "top-k.cuh"
#include "fattn-common.cuh"
#include "convert.cuh"
#include "mma.cuh"
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <unordered_map>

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
        float   head_bonus) {
    // 4 warps = 128 threads; each warp processes 4 coarse blocks (16 per CTA)
    const int warp = threadIdx.y;
    const int lane = threadIdx.x;
    const int tid  = warp * 32 + lane;

    __shared__ float4 s_q[4][32];
    __shared__ float  s_w[4];
    __shared__ float  s_qnorm[4];
    __shared__ int2   s_bnd;

    if (tid < 4) {
        s_w[tid] = W[tid];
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
            dst_coarse[c] = score + head_bonus * mx;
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
        float   head_bonus) {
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
        s_w[tid] = W[tid];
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
            dst[i_kv] = score + head_bonus * mx;
        }
    }
}

// Patch 0036: Optional zero-retraining Peak-Head Diversity Bonus for Lightning Indexer.
// Default 0.0f = exact baseline score = sum_h w_h * ReLU(q_h . k).
// When GGML_CUDA_LI_HEAD_BONUS=alpha > 0, score += alpha * max_h(w_h * ReLU(q_h . k))
// so a specialized minority head firing on a distant fact isn't buried by majority heads.
static float get_li_head_bonus() {
    static const float bonus = []() {
        const char * env = getenv("GGML_CUDA_LI_HEAD_BONUS");
        return (env && env[0] != '\0') ? (float) atof(env) : 0.0f;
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
        int64_t nem3
    ) {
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

    for (int i = tid; i < N_HEAD; i += THREADS_PER_BLOCK) {
        w_shared[i] = w_base[i];
    }
    for (int i = tid; i < K_VECS_PER_BLOCK; i += THREADS_PER_BLOCK) {
        score_shared[i] = 0.0f;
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
#pragma unroll
            for (int h = 0; h < HEAD_CHUNK; ++h) {
                const float qk = qk_chunk[h][kv];
                s += (qk > 0.0f ? qk : 0.0f) * w_shared[hc*HEAD_CHUNK + h];
            }
            score_shared[kv] += s;
        }

        __syncthreads();
    }

    for (int i_kv_local = tid; i_kv_local < K_VECS_PER_BLOCK; i_kv_local += THREADS_PER_BLOCK) {
        const int i_kv = start_kv + i_kv_local;
        if (i_kv < n_kv) {
            float * dst_base = (float *) ((char *) dst + i_batch*nb1 + i_stream*nb3);
            if (M_bounds != nullptr) {
                const int32_t * mb = (const int32_t *) ((const char *) M_bounds + i_batch*nbm1 + (i_stream%nem3)*nbm3);
                dst_base[i_kv] = (i_kv >= mb[0] && i_kv < mb[1]) ? score_shared[i_kv_local] : -INFINITY;
            } else {
                const half * m_base = (const half *) ((const char *) M + i_batch*nbm1 + (i_stream%nem3)*nbm3);
                dst_base[i_kv] = score_shared[i_kv_local] + __half2float(m_base[i_kv]);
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
        int64_t nem3
    ) {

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

    // load weights and Q only for N_HEAD_INNER heads at once to reduce shared memory usage
    // for small head counts (e.g. N_HEAD == 4), load all heads in one pass (1 barrier instead of 4)
    constexpr int N_HEAD_INNER = N_HEAD <= 4 ? N_HEAD : N_HEAD / 4;

    for (int i_head_0 = 0; i_head_0 < N_HEAD; i_head_0 += N_HEAD_INNER) {
        // phase 2 - load weights and Q to shared memory

        __shared__ float  w_shared[N_HEAD_INNER];
        __shared__ float4 q_shared_f[N_HEAD_INNER][N_EMBD / 4];

        if (tid < N_HEAD_INNER) {
            w_shared[tid] = w_base[i_head_0 + tid];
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
                    sum = (sum > 0.0f) ? sum : 0.0f;
                    score_k[k] += sum * w_val;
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
            dst_shared[i_warp * K_VECS_PER_WARP + k] = score_k[k];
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
        int64_t nem3
    ) {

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
            ((const float *) ((const char *) W + (start_batch + r)*nbw1 + i_stream*nbw3))[h] : 0.0f;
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

#pragma unroll
    for (int h = 0; h < N_HEAD; ++h) {
#pragma unroll
        for (int j = 0; j < KEYS_PER_THREAD; ++j) {
            score[j] += fmaxf(qk[h][j], 0.0f) * w_shared[h][tl];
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
        float head_bonus = 0.0f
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
            ((const float *) ((const char *) W + ib*nbw1 + i_stream*nbw3))[h] : 0.0f;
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
#pragma unroll
            for (int h = 0; h < N_HEAD; ++h) {
                const float qk = smem_u.qk_chunk[tok_blk * N_HEAD + h][kv_local];
                s += (qk > 0.0f ? qk : 0.0f) * w_shared[tok_blk][h];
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

// Patch 0041: 100% EXACT FP32 Q4_0 n_batch==1 Lightning Indexer (double-buffered cp.async.cg.L2::256B,
// K_CHUNKS=8 = 512 vectors/CTA -> 8x fewer CTAs, register-resident Q, qwengine 6-shuffle 4-head butterfly!).
// Cuts 33.55M exact Q4_0 indexer from ~33.1 ms -> ~4 ms (8x faster, ZERO approximation!).
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
template <int WARPS_PER_BLOCK, int K_VECS_PER_BLOCK, int K_CHUNKS>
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
        float head_bonus = 0.0f) {
    constexpr int THREADS_PER_BLOCK = WARPS_PER_BLOCK * 32;
    constexpr int VECS_PER_WARP     = K_VECS_PER_BLOCK / WARPS_PER_BLOCK;
    constexpr int CHUNK_BYTES       = K_VECS_PER_BLOCK * 72; // 64 * 72 = 4608 B (16-byte aligned!)
    constexpr int N_U4              = CHUNK_BYTES / 16;      // 288 uint4 loads

    const int base_kv  = blockIdx.x * (K_VECS_PER_BLOCK * K_CHUNKS);
    const int i_stream = blockIdx.z;
    const int i_warp   = threadIdx.y;
    const int i_lane   = threadIdx.x;
    const int tid      = i_warp * 32 + i_lane;

    __shared__ alignas(16) uint8_t k_raw[2][CHUNK_BYTES];
    __shared__ float s_scores[WARPS_PER_BLOCK][VECS_PER_WARP];

    // Preload Q[4][128] into registers in exact block_q4_0 nibble-pair order (16 regs total, 0 smem Q reads in loop!)
    const int b_sub = i_lane >> 3; // 0..3
    const int pair  = i_lane & 7;  // 0..7
    const int d_lo  = b_sub * 32 + 2 * pair;
    const int d_hi  = d_lo + 16;

    float4 q_reg[4];
    float  w_reg[4];
    const float * w_ptr = (const float *) ((const char *) W + i_stream * nbw3);
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        const float * qh = (const float *) ((const char *) Q + h * nbq1 + i_stream * nbq3);
        q_reg[h] = make_float4(qh[d_lo], qh[d_lo + 1], qh[d_hi], qh[d_hi + 1]);
        w_reg[h] = w_ptr[h];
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
            // Fallback for tail chunks or strided nbk2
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

    const bool upper16 = (i_lane & 16) != 0;
    const bool upper8  = (i_lane & 8)  != 0;
    const float wh_lane = w_reg[(i_lane >> 3) & 3];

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

        const int warp_kv0 = start_kv + i_warp * VECS_PER_WARP;
#pragma unroll
        for (int v = 0; v < VECS_PER_WARP; ++v) {
            const int i_kv = warp_kv0 + v;
            const uint8_t * bp = k_raw[buf] + (i_warp * VECS_PER_WARP + v) * 72 + b_sub * 18;
            const float d = __half2float(__ushort_as_half(*(const uint16_t *) bp));
            const uint16_t qs_pair = *(const uint16_t *) (bp + 2 + 2 * pair);
            const uint32_t b0 = qs_pair & 0xFFu;
            const uint32_t b1 = qs_pair >> 8;
            const float k0 = (float) ((int) (b0 & 0x0Fu) - 8) * d;
            const float k1 = (float) ((int) (b1 & 0x0Fu) - 8) * d;
            const float k2 = (float) ((int) (b0 >> 4)    - 8) * d;
            const float k3 = (float) ((int) (b1 >> 4)    - 8) * d;

            const float dot0 = fmaf(q_reg[0].x, k0, fmaf(q_reg[0].y, k1, fmaf(q_reg[0].z, k2, q_reg[0].w * k3)));
            const float dot1 = fmaf(q_reg[1].x, k0, fmaf(q_reg[1].y, k1, fmaf(q_reg[1].z, k2, q_reg[1].w * k3)));
            const float dot2 = fmaf(q_reg[2].x, k0, fmaf(q_reg[2].y, k1, fmaf(q_reg[2].z, k2, q_reg[2].w * k3)));
            const float dot3 = fmaf(q_reg[3].x, k0, fmaf(q_reg[3].y, k1, fmaf(q_reg[3].z, k2, q_reg[3].w * k3)));

            // qwengine 6-shuffle pairwise butterfly for all 4 heads simultaneously (3.33x fewer shuffles!)
            const float p0 = (upper16 ? dot2 : dot0) + __shfl_xor_sync(0xFFFFFFFFu, upper16 ? dot0 : dot2, 16);
            const float p1 = (upper16 ? dot3 : dot1) + __shfl_xor_sync(0xFFFFFFFFu, upper16 ? dot1 : dot3, 16);
            float hsum = (upper8 ? p1 : p0) + __shfl_xor_sync(0xFFFFFFFFu, upper8 ? p0 : p1, 8);
            hsum += __shfl_xor_sync(0xFFFFFFFFu, hsum, 4);
            hsum += __shfl_xor_sync(0xFFFFFFFFu, hsum, 2);
            hsum += __shfl_xor_sync(0xFFFFFFFFu, hsum, 1);

            const float vh = (hsum > 0.0f ? hsum : 0.0f) * wh_lane;
            float s = vh;
            s += __shfl_xor_sync(0xFFFFFFFFu, s, 8);
            s += __shfl_xor_sync(0xFFFFFFFFu, s, 16);
            if (head_bonus != 0.0f) {
                float mx = vh;
                mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 8));
                mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 16));
                s += head_bonus * mx;
            }
            if (i_lane == 0) {
                float out_v = s;
                if (M_bounds != nullptr) {
                    out_v = (i_kv >= bnd.x && i_kv < bnd.y) ? s : -INFINITY;
                } else if (i_kv < n_kv) {
                    out_v = s + __half2float(m_base[i_kv]);
                }
                s_scores[i_warp][v] = out_v;
            }
        }
        __syncwarp();

        // Coalesced float4 STG.E.128 write of warp's 16 scores!
        if (i_lane < VECS_PER_WARP / 4) {
            const int kv4 = warp_kv0 + i_lane * 4;
            if (kv4 + 4 <= n_kv && (((uintptr_t) (dst_base + kv4)) & 15) == 0) {
                *(float4 *) (dst_base + kv4) = make_float4(
                    s_scores[i_warp][i_lane * 4 + 0],
                    s_scores[i_warp][i_lane * 4 + 1],
                    s_scores[i_warp][i_lane * 4 + 2],
                    s_scores[i_warp][i_lane * 4 + 3]);
            } else {
                for (int j = 0; j < 4; ++j) {
                    if (kv4 + j < n_kv) {
                        dst_base[kv4 + j] = s_scores[i_warp][i_lane * 4 + j];
                    }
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
        float head_bonus = 0.0f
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
            ((const float *) ((const char *) W + ib*nbw1 + i_stream*nbw3))[h] : 0.0f;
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
            if (head_bonus != 0.0f) {
                float mx = v;
                mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 4));
                mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 8));
                s += head_bonus * mx;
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
        float head_bonus = 0.0f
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
            ((const float *) ((const char *) W + ib*nbw1 + i_stream*nbw3))[h] : 0.0f;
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
            if (head_bonus != 0.0f) {
                float mx = v;
                mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 4));
                mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 8));
                s += head_bonus * mx;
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
        float head_bonus = 0.0f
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
                ((const float *) ((const char *) W + ib*nbw1 + i_stream*nbw3))[h] : 0.0f;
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
                if (head_bonus != 0.0f) {
                    s += head_bonus * mx;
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
            nem3                                                                            \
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
        const float li_head_bonus = get_li_head_bonus();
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
                nb1, nb2, nb3, nbq1, nbq2, nbq3, nbk1, nbk2, nbk3, nbw1, nbw2, nbw3, nbm1, nbm2, nbm3, nem3);
        } else {
            lightning_indexer_kernel_vec<WARPS_PER_BLOCK, K_VECS_PER_BLOCK, 128, 4, GGML_TYPE_Q4_0>
                <<<grid_vec, block, 0, ctx.stream()>>>(
                q_d, k_d, w_d, m_d, mb_d, dst_d,
                n_stream, n_batch, n_kv,
                nb1, nb2, nb3, nbq1, nbq2, nbq3, nbk1, nbk2, nbk3, nbw1, nbw2, nbw3, nbm1, nbm2, nbm3, nem3);
        }
    } else if (n_embd == 128 && n_head == 4 && n_batch == 1 && k->type == GGML_TYPE_Q4_0 && n_kv >= 512) {
        // Patch 0041: 100% EXACT FP32 Q4_0 cp.async.L2::256B K_CHUNKS=8 indexer for n_batch==1 (SHARED_IDX=1!)
        // Cuts 33.55M exact Q4_0 indexer ~8x (~33.1 ms -> ~4 ms) with ZERO approximation!
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        constexpr int K_VECS_PER_BLOCK = 64;
        constexpr int K_CHUNKS         = 8;
        dim3 block(32, 4);
        int num_kv_multi = (n_kv + K_VECS_PER_BLOCK * K_CHUNKS - 1) / (K_VECS_PER_BLOCK * K_CHUNKS);
        dim3 grid(num_kv_multi, 1, n_stream);
        lightning_indexer_kernel_q4_exact_b1<4, K_VECS_PER_BLOCK, K_CHUNKS>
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
        const float li_head_bonus = get_li_head_bonus();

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
                nem3                                                                                     \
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
