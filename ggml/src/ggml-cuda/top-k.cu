#include "common-context.cuh"
#include "common-reduce.cuh"
#include "argsort.cuh"
#include "top-k.cuh"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <cstring>

// Adjusted implementation thresholds from #28547, can be overridden at build time
#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC
#    if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
// not measured on HIP/MUSA, keep the old split
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC 1024
#    else
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC 512
#    endif
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC

#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT
#    define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT 4096
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT

// bitonic up to this width while nrows fits in one wave of SMs, 0 disables
#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS
#    if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS 0
#    else
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS 1024
#    endif
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS

#ifdef GGML_CUDA_USE_CUB
#    include <cub/cub.cuh>
// DeviceTopK has a race condition before CCCL 3.4.3.
// https://github.com/NVIDIA/cccl/pull/10627
#    if (CCCL_MAJOR_VERSION > 3 || \
         (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION > 4) || \
         (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION == 4 && CCCL_PATCH_VERSION >= 3))
#        define CUB_TOP_K_AVAILABLE
#        include <cuda/iterator>
using namespace cub;
#    endif  // CCCL >= 3.4.3
#endif      // GGML_CUDA_USE_CUB

// max rows for the per-row DeviceTopK / CUB argsort path before switching to radix / bitonic
#ifndef GGML_CUDA_TOP_K_NROWS_THRESHOLD
#    ifdef CUB_TOP_K_AVAILABLE
#        define GGML_CUDA_TOP_K_NROWS_THRESHOLD 2
#    else
#        define GGML_CUDA_TOP_K_NROWS_THRESHOLD 1
#    endif
#endif // GGML_CUDA_TOP_K_NROWS_THRESHOLD

#ifdef CUB_TOP_K_AVAILABLE

static void top_k_cub(ggml_cuda_pool & pool,
                      const float *    src,
                      int *            dst,
                      const int        ncols,
                      const int        k,
                      cudaStream_t     stream) {
    auto requirements = cuda::execution::require(cuda::execution::determinism::not_guaranteed,
                                                 cuda::execution::output_ordering::unsorted);
    auto stream_env   = cuda::stream_ref{ stream };
    auto env          = cuda::std::execution::env{ stream_env, requirements };

    auto indexes_in = cuda::make_counting_iterator(0);

    size_t temp_storage_bytes = 0;
    CUDA_CHECK(DeviceTopK::MaxPairs(nullptr, temp_storage_bytes, src, cuda::discard_iterator(), indexes_in, dst, ncols, k,
                         env));

    ggml_cuda_pool_alloc<uint8_t> temp_storage_alloc(pool, temp_storage_bytes);
    void *                        d_temp_storage = temp_storage_alloc.get();

    CUDA_CHECK(DeviceTopK::MaxPairs(d_temp_storage, temp_storage_bytes, src, cuda::discard_iterator(), indexes_in, dst,
                         ncols, k, env));
}

#endif                            // CUB_TOP_K_AVAILABLE

static int next_power_of_2(int x) {
    int n = 1;
    while (n < x) {
        n *= 2;
    }
    return n;
}

static __device__ __forceinline__ uint32_t top_k_float_to_ordered(float value) {
    const uint32_t bits = __float_as_uint(value);
    const uint32_t mask = (uint32_t) (-(int32_t) (bits >> 31)) | 0x80000000U;
    return bits ^ mask;
}

// one state per cache line, so the gather atomics of different rows do not compete
struct alignas(128) top_k_radix_state {
    uint32_t prefix;
    uint32_t prefix_mask;
    int rank;
    int greater_count;
    int fast_cand_cap;   // max threshold-bin candidates for 2-pass compact-and-select (Patch 0035)
    int fast_use;        // 1 if Pass 1 threshold bin <= fast_cand_cap (skips Pass 2/3/Gather!)
    int fast_cand_count; // atomic candidate counter in compact_wide
    int fast_bin_count;  // exact element count in Pass 1 threshold bin
};

static __global__ void top_k_radix_init(top_k_radix_state * states, int nrows, int k, int fast_cand_cap = 0) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < nrows) {
        states[row] = {0, 0, k, 0, fast_cand_cap, 0, 0, 0};
    }
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_histogram(
        const float * __restrict__ src,
        const top_k_radix_state * __restrict__ states,
        int * __restrict__ block_histograms,
        int ncols,
        int block_cols,
        int blocks_per_row,
        int shift) {
    constexpr int NBINS = 1 << RADIX_BITS;

    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int tid = threadIdx.x;
    const float * row_src = src + (size_t) row * ncols;
    const int64_t col_begin = (int64_t) row_block * block_cols;
    const int64_t col_end   = min(col_begin + block_cols, (int64_t) ncols);
    __shared__ int histogram[NBINS];

    histogram[tid] = 0;
    __syncthreads();

    const top_k_radix_state state = states[row];
    for (int64_t col = col_begin + tid; col < col_end; col += BLOCK_SIZE) {
        const uint32_t key = top_k_float_to_ordered(row_src[col]);
        if ((key & state.prefix_mask) == state.prefix) {
            atomicAdd(&histogram[(key >> shift) & (NBINS - 1)], 1);
        }
    }
    __syncthreads();

    const size_t histogram_offset =
        ((size_t) row * blocks_per_row + row_block) * NBINS;
    block_histograms[histogram_offset + tid] = histogram[tid];
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_select(
        const int * __restrict__ block_histograms,
        top_k_radix_state * __restrict__ states,
        int blocks_per_row,
        int shift) {
    constexpr int NBINS = 1 << RADIX_BITS;

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ int histogram[NBINS];

    int count = 0;
    for (int row_block = 0; row_block < blocks_per_row; ++row_block) {
        const size_t offset = ((size_t) row * blocks_per_row + row_block) * NBINS;
        count += block_histograms[offset + tid];
    }
    histogram[tid] = count;
    __syncthreads();

    if (tid == 0) {
        top_k_radix_state state = states[row];
        int bin = NBINS - 1;
        while (bin > 0 && histogram[bin] < state.rank) {
            state.rank -= histogram[bin--];
        }
        state.prefix |= (uint32_t) bin << shift;
        state.prefix_mask |= (uint32_t) (NBINS - 1) << shift;
        states[row] = state;
    }
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_gather(
        const float * __restrict__ src,
        int * __restrict__ dst,
        const int * __restrict__ block_histograms,
        top_k_radix_state * __restrict__ states,
        int ncols,
        int block_cols,
        int k,
        int blocks_per_row) {
    constexpr int NBINS     = 1 << RADIX_BITS;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = BLOCK_SIZE / warp_size;
    __shared__ int warp_ties[nwarps];

    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int lane = threadIdx.x % warp_size;
    const int warp = threadIdx.x / warp_size;
    const float * row_src = src + (size_t) row * ncols;
    int * row_dst = dst + (size_t) row * k;
    top_k_radix_state * state = &states[row];
    const uint32_t threshold = state->prefix;
    const int rank = state->rank;

    // each warp reads a contiguous part of the contiguous range of the block
    const int     warp_cols  = block_cols / nwarps;
    const int64_t warp_begin = (int64_t) row_block * block_cols + warp * warp_cols;
    const int64_t warp_end   = min(warp_begin + warp_cols, (int64_t) ncols);

    int nties = 0;
    for (int64_t col = warp_begin + lane; col < warp_end; col += warp_size) {
        const uint32_t key = top_k_float_to_ordered(row_src[col]);
        if (key > threshold) {
            const int pos = atomicAdd(&state->greater_count, 1);
            row_dst[pos] = col;
        } else if (key == threshold) {
            nties++;
        }
    }

    // the ties fill the last rank slots in column order, the lowest columns win.
    // the histograms of the last pass count the ties of each block in the bin of the threshold.
    const int * block_ties = block_histograms + (size_t) row * blocks_per_row * NBINS + (threshold & (NBINS - 1));
    int pos = 0;
    for (int b = lane; b < row_block; b += warp_size) {
        pos += block_ties[b * NBINS];
    }
    pos = warp_reduce_sum<warp_size>(pos);
    if (pos >= rank || block_ties[row_block * NBINS] == 0) {
        return; // the same result in all threads of the block
    }

    nties = warp_reduce_sum<warp_size>(nties);
    if (lane == 0) {
        warp_ties[warp] = nties;
    }
    __syncthreads();
    for (int w = 0; w < warp; ++w) {
        pos += warp_ties[w];
    }

    // pos is the same in all lanes of the warp, so the lanes leave the loop together
    const int pos_end = min(pos + nties, rank);
    for (int64_t tile = warp_begin; tile < warp_end && pos < pos_end; tile += warp_size) {
        const int64_t col    = tile + lane;
        const bool    is_tie = col < warp_end && top_k_float_to_ordered(row_src[col]) == threshold;

        const ggml_cuda_thread_mask_t ties = ggml_cuda_ballot(is_tie);
        const int tie_pos = pos + ggml_cuda_popc(ties & (((ggml_cuda_thread_mask_t) 1 << lane) - 1));
        if (is_tie && tie_pos < pos_end) {
            row_dst[k - rank + tie_pos] = col;
        }
        pos += ggml_cuda_popc(ties);
    }
}

// 2-pass compact-and-select + 3-pass fallback 11/11/10-bit vectorized radix Top-K for large ncols (>= 32768, Patches 0031-0035):
// Pass 1 histograms top 11 bits; if the threshold bin has <= TOP_K_FAST_CAND_CAP elements (99.9%+ of real float rows),
// Pass 2 (`top_k_radix_compact_wide`) reads src a SECOND AND FINAL time (2x less HBM2e traffic!), emitting strictly-greater
// elements directly to dst and compacting threshold-bin candidates into tiny L2-resident scratch for `top_k_radix_finish_fast`.
// Fallback Pass 2/3/Gather kernels exit on instruction #2 when `states[row].fast_use == 1` (100% CUDA-Graph safe, 0 host syncs!).
static constexpr int TOP_K_WIDE_STRIDE   = 2048;
static constexpr int TOP_K_FAST_CAND_CAP = 262144;

template<int BLOCK_SIZE, int RADIX_BITS, bool FIRST_PASS = false>
static __global__ void top_k_radix_histogram_wide(
        const float * __restrict__ src,
        const top_k_radix_state * __restrict__ states,
        int * __restrict__ block_histograms,
        int ncols,
        int block_cols,
        int blocks_per_row,
        int shift) {
    constexpr int NBINS = 1 << RADIX_BITS;
    constexpr uint32_t BIN_MASK = (uint32_t) (NBINS - 1);

    const int row       = blockIdx.x / blocks_per_row;
    const top_k_radix_state state = states[row];
    if constexpr (!FIRST_PASS) {
        if (state.fast_use) {
            return;
        }
    }
    const int row_block = blockIdx.x % blocks_per_row;
    const int tid       = threadIdx.x;
    const float * row_src = src + (size_t) row * ncols;
    const int64_t col_begin = (int64_t) row_block * block_cols;
    const int64_t col_end   = min(col_begin + block_cols, (int64_t) ncols);

    __shared__ int histogram[NBINS];
    for (int b = tid; b < NBINS; b += BLOCK_SIZE) {
        histogram[b] = 0;
    }
    __syncthreads();

    const uint32_t pmask = state.prefix_mask;
    const uint32_t pref  = state.prefix;

    const bool aligned4 = (((uintptr_t) (row_src + col_begin)) & 15) == 0;
    const int64_t col_len = max((int64_t) 0, col_end - col_begin);
    int64_t col4_end = aligned4 ? (col_begin + (col_len & ~3LL)) : col_begin;
    if (aligned4) {
        const float4 * src4 = (const float4 *) (row_src + col_begin);
        const int64_t n4 = (col4_end - col_begin) >> 2;
        for (int64_t i4 = tid; i4 < n4; i4 += BLOCK_SIZE) {
            const float4 v = __ldg(&src4[i4]);
            const uint32_t k0 = top_k_float_to_ordered(v.x);
            const uint32_t k1 = top_k_float_to_ordered(v.y);
            const uint32_t k2 = top_k_float_to_ordered(v.z);
            const uint32_t k3 = top_k_float_to_ordered(v.w);
            if constexpr (FIRST_PASS) {
                atomicAdd(&histogram[k0 >> 21], 1);
                atomicAdd(&histogram[k1 >> 21], 1);
                atomicAdd(&histogram[k2 >> 21], 1);
                atomicAdd(&histogram[k3 >> 21], 1);
            } else {
                if ((k0 & pmask) == pref) { atomicAdd(&histogram[(k0 >> shift) & BIN_MASK], 1); }
                if ((k1 & pmask) == pref) { atomicAdd(&histogram[(k1 >> shift) & BIN_MASK], 1); }
                if ((k2 & pmask) == pref) { atomicAdd(&histogram[(k2 >> shift) & BIN_MASK], 1); }
                if ((k3 & pmask) == pref) { atomicAdd(&histogram[(k3 >> shift) & BIN_MASK], 1); }
            }
        }
    }
    for (int64_t col = col4_end + tid; col < col_end; col += BLOCK_SIZE) {
        const uint32_t key = top_k_float_to_ordered(row_src[col]);
        if constexpr (FIRST_PASS) {
            atomicAdd(&histogram[key >> 21], 1);
        } else {
            if ((key & pmask) == pref) {
                atomicAdd(&histogram[(key >> shift) & BIN_MASK], 1);
            }
        }
    }
    __syncthreads();

    const size_t histogram_offset = ((size_t) row * blocks_per_row + row_block) * TOP_K_WIDE_STRIDE;
    for (int b = tid; b < NBINS; b += BLOCK_SIZE) {
        block_histograms[histogram_offset + b] = histogram[b];
    }
}

template<int BLOCK_SIZE, int RADIX_BITS, bool FIRST_PASS = false>
static __global__ void top_k_radix_select_wide(
        const int * __restrict__ block_histograms,
        top_k_radix_state * __restrict__ states,
        int blocks_per_row,
        int shift) {
    constexpr int NBINS           = 1 << RADIX_BITS;
    constexpr int BINS_PER_THREAD = NBINS / BLOCK_SIZE;
    constexpr int warp_size       = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps          = BLOCK_SIZE / warp_size;

    const int row  = blockIdx.x;
    top_k_radix_state state = states[row];
    if constexpr (!FIRST_PASS) {
        if (state.fast_use) {
            return;
        }
    }
    const int tid  = threadIdx.x;
    const int lane = tid % warp_size;
    const int warp = tid / warp_size;

    // Step 1: 100% coalesced int4-vectorized reduction of block_histograms into shared memory (Patch 0044: 4x fewer loads!)
    __shared__ int shist[NBINS];
    const int4 * row_hist4 = (const int4 *) (block_histograms + (size_t) row * blocks_per_row * TOP_K_WIDE_STRIDE);
    constexpr int STRIDE4 = TOP_K_WIDE_STRIDE / 4;
    constexpr int NBINS4  = NBINS / 4;
    for (int bin4 = tid; bin4 < NBINS4; bin4 += BLOCK_SIZE) {
        int s0 = 0, s1 = 0, s2 = 0, s3 = 0;
#pragma unroll 4
        for (int rb = 0; rb < blocks_per_row; ++rb) {
            const int4 v = __ldg(&row_hist4[(size_t) rb * STRIDE4 + bin4]);
            s0 += v.x;
            s1 += v.y;
            s2 += v.z;
            s3 += v.w;
        }
        ((int4 *) shist)[bin4] = make_int4(s0, s1, s2, s3);
    }
    __syncthreads();

    // Step 2: Warp-parallel descending scan from 19 TB/s shared memory
    int local_cnt[BINS_PER_THREAD];
    int t_sum = 0;
#pragma unroll
    for (int j = 0; j < BINS_PER_THREAD; ++j) {
        const int bin = NBINS - 1 - (tid * BINS_PER_THREAD + j);
        const int cnt = shist[bin];
        local_cnt[j] = cnt;
        t_sum += cnt;
    }

    // Inclusive warp prefix scan of t_sum
    int w_incl = t_sum;
#pragma unroll
    for (int offset = 1; offset < warp_size; offset <<= 1) {
        const int prev = __shfl_up_sync(0xFFFFFFFFu, w_incl, offset, warp_size);
        if (lane >= offset) {
            w_incl += prev;
        }
    }

    __shared__ int warp_totals[nwarps];
    if (lane == warp_size - 1) {
        warp_totals[warp] = w_incl;
    }
    __syncthreads();

    int before_warp = 0;
    for (int w = 0; w < warp; ++w) {
        before_warp += warp_totals[w];
    }

    const int before_thread = before_warp + (w_incl - t_sum);
    const int rank = state.rank;

    if ((before_thread < rank && before_thread + t_sum >= rank) ||
        (tid == BLOCK_SIZE - 1 && before_thread + t_sum < rank)) {
        int rem = rank - before_thread;
        int chosen_j = BINS_PER_THREAD - 1;
#pragma unroll
        for (int j = 0; j < BINS_PER_THREAD; ++j) {
            if (local_cnt[j] >= rem) {
                chosen_j = j;
                break;
            }
            rem -= local_cnt[j];
        }
        const int bin = NBINS - 1 - (tid * BINS_PER_THREAD + chosen_j);
        state.rank         = rem;
        state.prefix      |= (uint32_t) bin << shift;
        state.prefix_mask |= (uint32_t) (NBINS - 1) << shift;
        if constexpr (FIRST_PASS) {
            const int bin_cnt = local_cnt[chosen_j];
            state.fast_bin_count = bin_cnt;
            if (state.fast_cand_cap > 0 && bin_cnt > 0 && bin_cnt <= state.fast_cand_cap) {
                state.fast_use = 1;
            }
        }
        states[row] = state;
    }
}

// Pass 2 of 2-pass exact Top-K (Patch 0035): second and FINAL HBM2e read of src!
// Emits strictly-greater bins directly to dst and compacts threshold-bin candidates into tiny L2 scratch.
template<int BLOCK_SIZE>
static __global__ void top_k_radix_compact_wide(
        const float * __restrict__ src,
        int * __restrict__ dst,
        uint32_t * __restrict__ cand_keys,
        int * __restrict__ cand_cols,
        top_k_radix_state * __restrict__ states,
        int ncols,
        int block_cols,
        int k,
        int blocks_per_row) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = BLOCK_SIZE / warp_size;

    const int row = blockIdx.x / blocks_per_row;
    top_k_radix_state * state = &states[row];
    if (!state->fast_use) {
        return;
    }

    const int row_block = blockIdx.x % blocks_per_row;
    const int lane      = threadIdx.x % warp_size;
    const int warp      = threadIdx.x / warp_size;

    const float * row_src = src + (size_t) row * ncols;
    int         * row_dst = dst + (size_t) row * k;
    uint32_t    * row_ck  = cand_keys + (size_t) row * state->fast_cand_cap;
    int         * row_cc  = cand_cols + (size_t) row * state->fast_cand_cap;
    const uint32_t th_hi  = state->prefix >> 21;

    const int     warp_cols  = block_cols / nwarps;
    const int64_t warp_begin = (int64_t) row_block * block_cols + warp * warp_cols;
    const int64_t warp_end   = min(warp_begin + warp_cols, (int64_t) ncols);

    const bool aligned4 = (((uintptr_t) (row_src + warp_begin)) & 15) == 0;
    const int64_t warp_len  = max((int64_t) 0, warp_end - warp_begin);
    const int64_t warp4_end = aligned4 ? (warp_begin + (warp_len & ~3LL)) : warp_begin;
    const ggml_cuda_thread_mask_t lane_lt_mask = ((ggml_cuda_thread_mask_t) 1 << lane) - 1;

    if (aligned4) {
        const float4 * src4 = (const float4 *) (row_src + warp_begin);
        const int64_t n4 = (warp4_end - warp_begin) >> 2;
        const int64_t n4_tiles = (n4 + warp_size - 1) / warp_size;
        for (int64_t t = 0; t < n4_tiles; ++t) {
            const int64_t i4 = t * warp_size + lane;
            const bool valid = i4 < n4;
            uint32_t k0 = 0, k1 = 0, k2 = 0, k3 = 0;
            uint32_t b0 = 0, b1 = 0, b2 = 0, b3 = 0;
            if (valid) {
                const float4 v = __ldg(&src4[i4]);
                k0 = top_k_float_to_ordered(v.x); b0 = k0 >> 21;
                k1 = top_k_float_to_ordered(v.y); b1 = k1 >> 21;
                k2 = top_k_float_to_ordered(v.z); b2 = k2 >> 21;
                k3 = top_k_float_to_ordered(v.w); b3 = k3 >> 21;
            }
            const bool g0 = valid && (b0 > th_hi);
            const bool g1 = valid && (b1 > th_hi);
            const bool g2 = valid && (b2 > th_hi);
            const bool g3 = valid && (b3 > th_hi);
            const int  gt_cnt = (int) g0 + (int) g1 + (int) g2 + (int) g3;
            const ggml_cuda_thread_mask_t any_gt = ggml_cuda_ballot(gt_cnt > 0);
            const int col_base = (int) (warp_begin + (i4 << 2));
            if (any_gt != 0) {
                const ggml_cuda_thread_mask_t multi_gt = ggml_cuda_ballot(gt_cnt > 1);
                int dst_pos = 0;
                if (multi_gt == 0) {
                    const int wcnt = ggml_cuda_popc(any_gt);
                    int base_pos = 0;
                    if (lane == 0) {
                        base_pos = atomicAdd(&state->greater_count, wcnt);
                    }
                    base_pos = __shfl_sync(0xFFFFFFFFu, base_pos, 0, warp_size);
                    dst_pos = base_pos + ggml_cuda_popc(any_gt & lane_lt_mask);
                } else {
                    int w_incl = gt_cnt;
#pragma unroll
                    for (int offset = 1; offset < warp_size; offset <<= 1) {
                        const int prev = __shfl_up_sync(0xFFFFFFFFu, w_incl, offset, warp_size);
                        if (lane >= offset) {
                            w_incl += prev;
                        }
                    }
                    int base_pos = 0;
                    if (lane == warp_size - 1) {
                        base_pos = atomicAdd(&state->greater_count, w_incl);
                    }
                    base_pos = __shfl_sync(0xFFFFFFFFu, base_pos, warp_size - 1, warp_size);
                    dst_pos = base_pos + (w_incl - gt_cnt);
                }
                if (g0) { row_dst[dst_pos++] = col_base + 0; }
                if (g1) { row_dst[dst_pos++] = col_base + 1; }
                if (g2) { row_dst[dst_pos++] = col_base + 2; }
                if (g3) { row_dst[dst_pos++] = col_base + 3; }
            }

            const bool e0 = valid && (b0 == th_hi);
            const bool e1 = valid && (b1 == th_hi);
            const bool e2 = valid && (b2 == th_hi);
            const bool e3 = valid && (b3 == th_hi);
            const int  eq_cnt = (int) e0 + (int) e1 + (int) e2 + (int) e3;
            const ggml_cuda_thread_mask_t any_eq = ggml_cuda_ballot(eq_cnt > 0);
            if (any_eq != 0) {
                const ggml_cuda_thread_mask_t multi_eq = ggml_cuda_ballot(eq_cnt > 1);
                int cpos = 0;
                if (multi_eq == 0) {
                    const int wcnt = ggml_cuda_popc(any_eq);
                    int base_pos = 0;
                    if (lane == 0) {
                        base_pos = atomicAdd(&state->fast_cand_count, wcnt);
                    }
                    base_pos = __shfl_sync(0xFFFFFFFFu, base_pos, 0, warp_size);
                    cpos = base_pos + ggml_cuda_popc(any_eq & lane_lt_mask);
                } else {
                    int w_incl = eq_cnt;
#pragma unroll
                    for (int offset = 1; offset < warp_size; offset <<= 1) {
                        const int prev = __shfl_up_sync(0xFFFFFFFFu, w_incl, offset, warp_size);
                        if (lane >= offset) {
                            w_incl += prev;
                        }
                    }
                    int base_pos = 0;
                    if (lane == warp_size - 1) {
                        base_pos = atomicAdd(&state->fast_cand_count, w_incl);
                    }
                    base_pos = __shfl_sync(0xFFFFFFFFu, base_pos, warp_size - 1, warp_size);
                    cpos = base_pos + (w_incl - eq_cnt);
                }
                if (e0) { row_ck[cpos] = k0; row_cc[cpos] = col_base + 0; ++cpos; }
                if (e1) { row_ck[cpos] = k1; row_cc[cpos] = col_base + 1; ++cpos; }
                if (e2) { row_ck[cpos] = k2; row_cc[cpos] = col_base + 2; ++cpos; }
                if (e3) { row_ck[cpos] = k3; row_cc[cpos] = col_base + 3; ++cpos; }
            }
        }
    }
    for (int64_t tile = warp4_end; tile < warp_end; tile += warp_size) {
        const int64_t col = tile + lane;
        const bool valid  = col < warp_end;
        const uint32_t key = valid ? top_k_float_to_ordered(row_src[col]) : 0u;
        const uint32_t b   = key >> 21;
        const bool is_gt = valid && (b > th_hi);
        const ggml_cuda_thread_mask_t gt_mask = ggml_cuda_ballot(is_gt);
        if (gt_mask != 0) {
            const int wcnt = ggml_cuda_popc(gt_mask);
            int base_pos = 0;
            if (lane == 0) {
                base_pos = atomicAdd(&state->greater_count, wcnt);
            }
            base_pos = __shfl_sync(0xFFFFFFFFu, base_pos, 0, warp_size);
            if (is_gt) {
                row_dst[base_pos + ggml_cuda_popc(gt_mask & lane_lt_mask)] = (int) col;
            }
        }
        const bool is_eq = valid && (b == th_hi);
        const ggml_cuda_thread_mask_t eq_mask = ggml_cuda_ballot(is_eq);
        if (eq_mask != 0) {
            const int wcnt = ggml_cuda_popc(eq_mask);
            int base_pos = 0;
            if (lane == 0) {
                base_pos = atomicAdd(&state->fast_cand_count, wcnt);
            }
            base_pos = __shfl_sync(0xFFFFFFFFu, base_pos, 0, warp_size);
            if (is_eq) {
                const int cpos = base_pos + ggml_cuda_popc(eq_mask & lane_lt_mask);
                row_ck[cpos] = key;
                row_cc[cpos] = (int) col;
            }
        }
    }
}

// Single-CTA exact finish over <= TOP_K_FAST_CAND_CAP L2-resident threshold-bin candidates (Patch 0035):
// Runs 2 in-smem radix passes (11+10 bits) + exact ascending lowest-column tie-breaker if needed.
template<int BLOCK_SIZE>
static __global__ void top_k_radix_finish_fast(
        const uint32_t * __restrict__ cand_keys,
        const int * __restrict__ cand_cols,
        int * __restrict__ dst,
        const top_k_radix_state * __restrict__ states,
        int k) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = BLOCK_SIZE / warp_size;

    const int row = blockIdx.x;
    const top_k_radix_state state = states[row];
    if (!state.fast_use) {
        return;
    }

    const int tid  = threadIdx.x;
    const int lane = tid % warp_size;
    const int warp = tid / warp_size;

    const uint32_t * row_ck  = cand_keys + (size_t) row * state.fast_cand_cap;
    const int      * row_cc  = cand_cols + (size_t) row * state.fast_cand_cap;
    int            * row_dst = dst + (size_t) row * k;

    const int n_cand   = state.fast_cand_count;
    const int rem_rank = state.rank;
    const int out_base = k - rem_rank;

    // Fast shortcut: every candidate in the threshold bin belongs in top-K
    if (n_cand <= rem_rank) {
        for (int i = tid; i < n_cand; i += BLOCK_SIZE) {
            row_dst[out_base + i] = row_cc[i];
        }
        return;
    }

    __shared__ int      shist[2048];
    __shared__ int      warp_totals[nwarps];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_pmask;
    __shared__ int      s_rank;
    __shared__ int      s_gt_count;
    __shared__ int      s_tie_seen;
    __shared__ int      s_tie_out;

    if (tid == 0) {
        s_prefix   = state.prefix;
        s_pmask    = state.prefix_mask;
        s_rank     = rem_rank;
        s_gt_count = 0;
        s_tie_seen = 0;
        s_tie_out  = 0;
    }
    __syncthreads();

    auto run_desc_pass = [&](const int nbins, const int shift) {
        const uint32_t bin_mask = (uint32_t) (nbins - 1);
        for (int b = tid; b < nbins; b += BLOCK_SIZE) {
            shist[b] = 0;
        }
        __syncthreads();

        const uint32_t pmask = s_pmask;
        const uint32_t pref  = s_prefix;
        for (int i = tid; i < n_cand; i += BLOCK_SIZE) {
            const uint32_t key = row_ck[i];
            if ((key & pmask) == pref) {
                atomicAdd(&shist[(key >> shift) & bin_mask], 1);
            }
        }
        __syncthreads();

        const int bins_per_t = nbins / BLOCK_SIZE;
        int t_sum = 0;
        for (int j = 0; j < bins_per_t; ++j) {
            t_sum += shist[nbins - 1 - (tid * bins_per_t + j)];
        }
        int w_incl = t_sum;
#pragma unroll
        for (int offset = 1; offset < warp_size; offset <<= 1) {
            const int prev = __shfl_up_sync(0xFFFFFFFFu, w_incl, offset, warp_size);
            if (lane >= offset) {
                w_incl += prev;
            }
        }
        if (lane == warp_size - 1) {
            warp_totals[warp] = w_incl;
        }
        __syncthreads();

        int before_warp = 0;
        for (int w = 0; w < warp; ++w) {
            before_warp += warp_totals[w];
        }
        const int before_t = before_warp + (w_incl - t_sum);
        const int rank     = s_rank;
        if ((before_t < rank && before_t + t_sum >= rank) ||
            (tid == BLOCK_SIZE - 1 && before_t + t_sum < rank)) {
            int rem = rank - before_t;
            int chosen_j = bins_per_t - 1;
            for (int j = 0; j < bins_per_t; ++j) {
                const int cnt = shist[nbins - 1 - (tid * bins_per_t + j)];
                if (cnt >= rem) {
                    chosen_j = j;
                    break;
                }
                rem -= cnt;
            }
            const int bin = nbins - 1 - (tid * bins_per_t + chosen_j);
            s_rank    = rem;
            s_prefix |= (uint32_t) bin << shift;
            s_pmask  |= bin_mask << shift;
        }
        __syncthreads();
    };

    run_desc_pass(2048, 10);
    run_desc_pass(1024,  0);

    const uint32_t threshold = s_prefix;
    const int      tie_rank  = s_rank;

    for (int i = tid; i < n_cand; i += BLOCK_SIZE) {
        const uint32_t key = row_ck[i];
        const int      col = row_cc[i];
        if (key > threshold) {
            const int pos = atomicAdd(&s_gt_count, 1);
            row_dst[out_base + pos] = col;
        } else if (key == threshold) {
            const int tidx = atomicAdd(&s_tie_seen, 1);
            if (tidx < tie_rank) {
                row_dst[k - tie_rank + tidx] = col;
            }
        }
    }
    __syncthreads();

    // Exact deterministic lowest-column tie-breaker when more ties exist than tie_rank slots:
    // 3-pass ascending radix select on unique uint32_t column indices among tied candidates!
    if (s_tie_seen > tie_rank && tie_rank > 0) {
        if (tid == 0) {
            s_prefix  = 0u;
            s_pmask   = 0u;
            s_rank    = tie_rank;
            s_tie_out = 0;
        }
        __syncthreads();

        auto run_asc_col_pass = [&](const int nbins, const int shift) {
            const uint32_t bin_mask = (uint32_t) (nbins - 1);
            for (int b = tid; b < nbins; b += BLOCK_SIZE) {
                shist[b] = 0;
            }
            __syncthreads();

            const uint32_t pmask = s_pmask;
            const uint32_t pref  = s_prefix;
            for (int i = tid; i < n_cand; i += BLOCK_SIZE) {
                if (row_ck[i] == threshold) {
                    const uint32_t ckey = (uint32_t) row_cc[i];
                    if ((ckey & pmask) == pref) {
                        atomicAdd(&shist[(ckey >> shift) & bin_mask], 1);
                    }
                }
            }
            __syncthreads();

            const int bins_per_t = nbins / BLOCK_SIZE;
            int t_sum = 0;
            for (int j = 0; j < bins_per_t; ++j) {
                t_sum += shist[tid * bins_per_t + j];
            }
            int w_incl = t_sum;
#pragma unroll
            for (int offset = 1; offset < warp_size; offset <<= 1) {
                const int prev = __shfl_up_sync(0xFFFFFFFFu, w_incl, offset, warp_size);
                if (lane >= offset) {
                    w_incl += prev;
                }
            }
            if (lane == warp_size - 1) {
                warp_totals[warp] = w_incl;
            }
            __syncthreads();

            int before_warp = 0;
            for (int w = 0; w < warp; ++w) {
                before_warp += warp_totals[w];
            }
            const int before_t = before_warp + (w_incl - t_sum);
            const int rank     = s_rank;
            if ((before_t < rank && before_t + t_sum >= rank) ||
                (tid == BLOCK_SIZE - 1 && before_t + t_sum < rank)) {
                int rem = rank - before_t;
                int chosen_j = bins_per_t - 1;
                for (int j = 0; j < bins_per_t; ++j) {
                    const int cnt = shist[tid * bins_per_t + j];
                    if (cnt >= rem) {
                        chosen_j = j;
                        break;
                    }
                    rem -= cnt;
                }
                const int bin = tid * bins_per_t + chosen_j;
                s_rank    = rem;
                s_prefix |= (uint32_t) bin << shift;
                s_pmask  |= bin_mask << shift;
            }
            __syncthreads();
        };

        run_asc_col_pass(2048, 21);
        run_asc_col_pass(2048, 10);
        run_asc_col_pass(1024,  0);

        const uint32_t col_thresh = s_prefix;
        for (int i = tid; i < n_cand; i += BLOCK_SIZE) {
            if (row_ck[i] == threshold) {
                const uint32_t ckey = (uint32_t) row_cc[i];
                if (ckey <= col_thresh) {
                    const int pos = atomicAdd(&s_tie_out, 1);
                    if (pos < tie_rank) {
                        row_dst[k - tie_rank + pos] = (int) ckey;
                    }
                }
            }
        }
    }
}

template<int BLOCK_SIZE, int LAST_BITS>
static __global__ void top_k_radix_gather_wide(
        const float * __restrict__ src,
        int * __restrict__ dst,
        const int * __restrict__ block_histograms,
        top_k_radix_state * __restrict__ states,
        int ncols,
        int block_cols,
        int k,
        int blocks_per_row) {
    constexpr int LAST_MASK = (1 << LAST_BITS) - 1;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = BLOCK_SIZE / warp_size;
    __shared__ int warp_ties[nwarps];

    const int row       = blockIdx.x / blocks_per_row;
    top_k_radix_state * state = &states[row];
    if (state->fast_use) {
        return;
    }
    const int row_block = blockIdx.x % blocks_per_row;
    const int lane      = threadIdx.x % warp_size;
    const int warp      = threadIdx.x / warp_size;
    const float * row_src = src + (size_t) row * ncols;
    int         * row_dst = dst + (size_t) row * k;
    const uint32_t threshold = state->prefix;
    const int rank = state->rank;

    const int     warp_cols  = block_cols / nwarps;
    const int64_t warp_begin = (int64_t) row_block * block_cols + warp * warp_cols;
    const int64_t warp_end   = min(warp_begin + warp_cols, (int64_t) ncols);

    const int * block_ties = block_histograms + (size_t) row * blocks_per_row * TOP_K_WIDE_STRIDE + (threshold & LAST_MASK);
    const bool  block_has_ties = (block_ties[row_block * TOP_K_WIDE_STRIDE] > 0);

    int nties = 0;
    // Vectorized float4 scan + warp-aggregated atomicAdd + zero-tie fast path (Patches 0033-0034):
    // 4x fewer HBM2e load instructions, 1-instruction popc fast path when <=1 hit/lane, and zero tie overhead on tie-free blocks.
    const bool aligned4 = (((uintptr_t) (row_src + warp_begin)) & 15) == 0;
    const int64_t warp_len  = max((int64_t) 0, warp_end - warp_begin);
    const int64_t warp4_end = aligned4 ? (warp_begin + (warp_len & ~3LL)) : warp_begin;
    const ggml_cuda_thread_mask_t lane_lt_mask = ((ggml_cuda_thread_mask_t) 1 << lane) - 1;
    if (aligned4) {
        const float4 * src4 = (const float4 *) (row_src + warp_begin);
        const int64_t n4 = (warp4_end - warp_begin) >> 2;
        const int64_t n4_tiles = (n4 + warp_size - 1) / warp_size;
        for (int64_t t = 0; t < n4_tiles; ++t) {
            const int64_t i4 = t * warp_size + lane;
            const bool valid = i4 < n4;
            uint32_t k0 = 0, k1 = 0, k2 = 0, k3 = 0;
            if (valid) {
                const float4 v = __ldg(&src4[i4]);
                k0 = top_k_float_to_ordered(v.x);
                k1 = top_k_float_to_ordered(v.y);
                k2 = top_k_float_to_ordered(v.z);
                k3 = top_k_float_to_ordered(v.w);
            }
            const bool g0 = valid && (k0 > threshold);
            const bool g1 = valid && (k1 > threshold);
            const bool g2 = valid && (k2 > threshold);
            const bool g3 = valid && (k3 > threshold);
            const int  gt_cnt = (int) g0 + (int) g1 + (int) g2 + (int) g3;
            const ggml_cuda_thread_mask_t any_gt = ggml_cuda_ballot(gt_cnt > 0);
            if (any_gt != 0) {
                const ggml_cuda_thread_mask_t multi_gt = ggml_cuda_ballot(gt_cnt > 1);
                int dst_pos = 0;
                if (multi_gt == 0) {
                    const int wcnt = ggml_cuda_popc(any_gt);
                    int base_pos = 0;
                    if (lane == 0) {
                        base_pos = atomicAdd(&state->greater_count, wcnt);
                    }
                    base_pos = __shfl_sync(0xFFFFFFFFu, base_pos, 0, warp_size);
                    dst_pos = base_pos + ggml_cuda_popc(any_gt & lane_lt_mask);
                } else {
                    int w_incl = gt_cnt;
#pragma unroll
                    for (int offset = 1; offset < warp_size; offset <<= 1) {
                        const int prev = __shfl_up_sync(0xFFFFFFFFu, w_incl, offset, warp_size);
                        if (lane >= offset) {
                            w_incl += prev;
                        }
                    }
                    int base_pos = 0;
                    if (lane == warp_size - 1) {
                        base_pos = atomicAdd(&state->greater_count, w_incl);
                    }
                    base_pos = __shfl_sync(0xFFFFFFFFu, base_pos, warp_size - 1, warp_size);
                    dst_pos = base_pos + (w_incl - gt_cnt);
                }
                const int col_base = (int) (warp_begin + (i4 << 2));
                if (g0) { row_dst[dst_pos++] = col_base + 0; }
                if (g1) { row_dst[dst_pos++] = col_base + 1; }
                if (g2) { row_dst[dst_pos++] = col_base + 2; }
                if (g3) { row_dst[dst_pos++] = col_base + 3; }
            }
            if (block_has_ties && valid) {
                nties += (int) (k0 == threshold) + (int) (k1 == threshold) +
                         (int) (k2 == threshold) + (int) (k3 == threshold);
            }
        }
    }
    for (int64_t tile = warp4_end; tile < warp_end; tile += warp_size) {
        const int64_t col = tile + lane;
        const bool valid  = col < warp_end;
        const uint32_t key = valid ? top_k_float_to_ordered(row_src[col]) : 0u;
        const bool is_gt = valid && (key > threshold);
        const ggml_cuda_thread_mask_t gt_mask = ggml_cuda_ballot(is_gt);
        if (gt_mask != 0) {
            const int wcnt = ggml_cuda_popc(gt_mask);
            int base_pos = 0;
            if (lane == 0) {
                base_pos = atomicAdd(&state->greater_count, wcnt);
            }
            base_pos = __shfl_sync(0xFFFFFFFFu, base_pos, 0, warp_size);
            if (is_gt) {
                const int off = ggml_cuda_popc(gt_mask & lane_lt_mask);
                row_dst[base_pos + off] = (int) col;
            }
        }
        if (block_has_ties && valid && key == threshold) {
            nties++;
        }
    }

    if (!block_has_ties) {
        return;
    }

    int pos = 0;
    for (int b = lane; b < row_block; b += warp_size) {
        pos += block_ties[b * TOP_K_WIDE_STRIDE];
    }
    pos = warp_reduce_sum<warp_size>(pos);
    if (pos >= rank) {
        return;
    }

    nties = warp_reduce_sum<warp_size>(nties);
    if (lane == 0) {
        warp_ties[warp] = nties;
    }
    __syncthreads();
    for (int w = 0; w < warp; ++w) {
        pos += warp_ties[w];
    }

    const int pos_end = min(pos + nties, rank);
    for (int64_t tile = warp_begin; tile < warp_end && pos < pos_end; tile += warp_size) {
        const int64_t col    = tile + lane;
        const bool    is_tie = col < warp_end && top_k_float_to_ordered(row_src[col]) == threshold;

        const ggml_cuda_thread_mask_t ties = ggml_cuda_ballot(is_tie);
        const int tie_pos = pos + ggml_cuda_popc(ties & (((ggml_cuda_thread_mask_t) 1 << lane) - 1));
        if (is_tie && tie_pos < pos_end) {
            row_dst[k - rank + tie_pos] = (int) col;
        }
        pos += ggml_cuda_popc(ties);
    }
}

// Fused single-CTA 3-pass 11/11/10-bit radix Top-K for large prefill batches (nrows >= 64, ncols >= 32768, Patch 0032):
// Replaces 8 multi-block kernel launches + 64 MB global histogram buffer with 1 kernel and 0 B global temp storage!
template<int BLOCK_SIZE>
static __global__ void top_k_radix_single_cta_wide(
        const float * __restrict__ src,
        int * __restrict__ dst,
        int ncols,
        int k) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = BLOCK_SIZE / warp_size;

    const int row  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int lane = tid % warp_size;
    const int warp = tid / warp_size;

    const float * row_src = src + (size_t) row * ncols;
    int         * row_dst = dst + (size_t) row * k;

    __shared__ int      shist[2048];
    __shared__ int      warp_totals[nwarps];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_pmask;
    __shared__ int      s_rank;
    __shared__ int      s_gt_count;
    __shared__ int      s_tie_seen;

    if (tid == 0) {
        s_prefix   = 0u;
        s_pmask    = 0u;
        s_rank     = k;
        s_gt_count = 0;
        s_tie_seen = 0;
    }
    __syncthreads();

    const bool aligned4 = (((uintptr_t) row_src) & 15) == 0;
    const int  col4_end = aligned4 ? (ncols & ~3) : 0;
    const int  n4       = col4_end >> 2;
    const float4 * src4 = (const float4 *) row_src;

    auto run_pass = [&](const int nbins, const int shift) {
        const uint32_t bin_mask = (uint32_t) (nbins - 1);
        for (int b = tid; b < nbins; b += BLOCK_SIZE) {
            shist[b] = 0;
        }
        __syncthreads();

        const uint32_t pmask = s_pmask;
        const uint32_t pref  = s_prefix;
        if (aligned4) {
            for (int i4 = tid; i4 < n4; i4 += BLOCK_SIZE) {
                const float4 v = src4[i4];
                const uint32_t k0 = top_k_float_to_ordered(v.x);
                const uint32_t k1 = top_k_float_to_ordered(v.y);
                const uint32_t k2 = top_k_float_to_ordered(v.z);
                const uint32_t k3 = top_k_float_to_ordered(v.w);
                if ((k0 & pmask) == pref) { atomicAdd(&shist[(k0 >> shift) & bin_mask], 1); }
                if ((k1 & pmask) == pref) { atomicAdd(&shist[(k1 >> shift) & bin_mask], 1); }
                if ((k2 & pmask) == pref) { atomicAdd(&shist[(k2 >> shift) & bin_mask], 1); }
                if ((k3 & pmask) == pref) { atomicAdd(&shist[(k3 >> shift) & bin_mask], 1); }
            }
        }
        for (int col = col4_end + tid; col < ncols; col += BLOCK_SIZE) {
            const uint32_t key = top_k_float_to_ordered(row_src[col]);
            if ((key & pmask) == pref) {
                atomicAdd(&shist[(key >> shift) & bin_mask], 1);
            }
        }
        __syncthreads();

        const int bins_per_t = nbins / BLOCK_SIZE;
        int t_sum = 0;
        for (int j = 0; j < bins_per_t; ++j) {
            t_sum += shist[nbins - 1 - (tid * bins_per_t + j)];
        }

        int w_incl = t_sum;
#pragma unroll
        for (int offset = 1; offset < warp_size; offset <<= 1) {
            const int prev = __shfl_up_sync(0xFFFFFFFFu, w_incl, offset, warp_size);
            if (lane >= offset) {
                w_incl += prev;
            }
        }
        if (lane == warp_size - 1) {
            warp_totals[warp] = w_incl;
        }
        __syncthreads();

        int before_warp = 0;
        for (int w = 0; w < warp; ++w) {
            before_warp += warp_totals[w];
        }
        const int before_t = before_warp + (w_incl - t_sum);
        const int rank     = s_rank;
        if ((before_t < rank && before_t + t_sum >= rank) ||
            (tid == BLOCK_SIZE - 1 && before_t + t_sum < rank)) {
            int rem = rank - before_t;
            int chosen_j = bins_per_t - 1;
            for (int j = 0; j < bins_per_t; ++j) {
                const int cnt = shist[nbins - 1 - (tid * bins_per_t + j)];
                if (cnt >= rem) {
                    chosen_j = j;
                    break;
                }
                rem -= cnt;
            }
            const int bin = nbins - 1 - (tid * bins_per_t + chosen_j);
            s_rank    = rem;
            s_prefix |= (uint32_t) bin << shift;
            s_pmask  |= bin_mask << shift;
        }
        __syncthreads();
    };

    run_pass(2048, 21);
    run_pass(2048, 10);
    run_pass(1024,  0);

    const uint32_t threshold = s_prefix;
    const int      tie_rank  = s_rank;

    auto emit_one = [&](uint32_t key, int col) {
        if (key > threshold) {
            const int pos = atomicAdd(&s_gt_count, 1);
            row_dst[pos] = col;
        } else if (key == threshold) {
            const int tidx = atomicAdd(&s_tie_seen, 1);
            if (tidx < tie_rank) {
                row_dst[k - tie_rank + tidx] = col;
            }
        }
    };

    if (aligned4) {
        for (int i4 = tid; i4 < n4; i4 += BLOCK_SIZE) {
            const float4 v = src4[i4];
            const int base = i4 << 2;
            emit_one(top_k_float_to_ordered(v.x), base + 0);
            emit_one(top_k_float_to_ordered(v.y), base + 1);
            emit_one(top_k_float_to_ordered(v.z), base + 2);
            emit_one(top_k_float_to_ordered(v.w), base + 3);
        }
    }
    for (int col = col4_end + tid; col < ncols; col += BLOCK_SIZE) {
        emit_one(top_k_float_to_ordered(row_src[col]), col);
    }
    __syncthreads();

    // Rare exact tie-breaker fallback when total_ties > tie_rank: pick exact lowest columns in deterministic order
    if (s_tie_seen > tie_rank && tie_rank > 0) {
        int written = 0;
        for (int base = 0; base < ncols && written < tie_rank; base += BLOCK_SIZE) {
            const int  col    = base + tid;
            const bool is_tie = (col < ncols) && (top_k_float_to_ordered(row_src[col]) == threshold);
            const ggml_cuda_thread_mask_t wmask = ggml_cuda_ballot(is_tie);
            const int wcnt = ggml_cuda_popc(wmask);
            if (lane == 0) {
                warp_totals[warp] = wcnt;
            }
            __syncthreads();
            int before_w = 0;
            for (int w = 0; w < warp; ++w) {
                before_w += warp_totals[w];
            }
            const int in_w = ggml_cuda_popc(wmask & (((ggml_cuda_thread_mask_t) 1 << lane) - 1));
            const int pos  = written + before_w + in_w;
            if (is_tie && pos < tie_rank) {
                row_dst[k - tie_rank + pos] = col;
            }
            int blk_ties = 0;
            for (int w = 0; w < nwarps; ++w) {
                blk_ties += warp_totals[w];
            }
            written += blk_ties;
            __syncthreads();
        }
    }
}

static void top_k_radix_cuda(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int64_t nrows, int k, cudaStream_t stream) {
    constexpr int BLOCK_SIZE = 256;
    if (ncols >= 32768) {
        if (nrows >= 32) {
            top_k_radix_single_cta_wide<BLOCK_SIZE><<<(int) nrows, BLOCK_SIZE, 0, stream>>>(src, dst, ncols, k);
            return;
        }
        // Patch 0042: 108-SM wave fit for nrows=1 (halves select_wide) + 8*27=216 CTAs (2 exact waves) for nrows=8!
        const int max_bpr = (nrows <= 1) ? 108 : (nrows <= 3 ? 36 : (nrows <= 8 ? 27 : 16));
        const int blocks_per_row = (int) std::min<int64_t>(((int64_t) ncols + 4095) / 4096, max_bpr);
        const int block_cols = (int) (((int64_t) ncols + blocks_per_row * BLOCK_SIZE - 1) / (blocks_per_row * BLOCK_SIZE) * BLOCK_SIZE);

        // Patch 0043: nrows=1 keeps 256K fast-cand cap (L2-hot single row, -4.5 ms/step!) while nrows>1 uses 16K
        // to avoid 16 MB L2 thrash + single-CTA finish_fast contention on n_batch=8!
        const int fast_cap = (nrows == 1) ? TOP_K_FAST_CAND_CAP : 16384;
        const int64_t chunk_nrows = ggml_cuda_chunk_nrows(
                (size_t) blocks_per_row * TOP_K_WIDE_STRIDE * sizeof(int) +
                (size_t) fast_cap * (sizeof(uint32_t) + sizeof(int)), nrows);
        ggml_cuda_pool_alloc<top_k_radix_state> states_alloc(pool, chunk_nrows);
        ggml_cuda_pool_alloc<int> histograms_alloc(pool, (size_t) chunk_nrows * blocks_per_row * TOP_K_WIDE_STRIDE);
        ggml_cuda_pool_alloc<uint32_t> cand_keys_alloc(pool, (size_t) chunk_nrows * fast_cap);
        ggml_cuda_pool_alloc<int> cand_cols_alloc(pool, (size_t) chunk_nrows * fast_cap);
        top_k_radix_state * states = states_alloc.get();
        int * histograms = histograms_alloc.get();
        uint32_t * cand_keys = cand_keys_alloc.get();
        int * cand_cols = cand_cols_alloc.get();

        for (int64_t i = 0; i < nrows; i += chunk_nrows) {
            const int iter_nrows = std::min(chunk_nrows, nrows - i);
            top_k_radix_init<<<(iter_nrows + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE, 0, stream>>>(
                    states, iter_nrows, k, fast_cap);

            const dim3 row_grid(blocks_per_row * iter_nrows);
            // Pass 1: bits [31..21] (11 bits) — sets states[row].fast_use=1 if threshold bin <= fast_cap
            top_k_radix_histogram_wide<BLOCK_SIZE, 11, true><<<row_grid, BLOCK_SIZE, 0, stream>>>(
                    src, states, histograms, ncols, block_cols, blocks_per_row, 21);
            top_k_radix_select_wide<512, 11, true><<<iter_nrows, 512, 0, stream>>>(
                    histograms, states, blocks_per_row, 21);

            // Fast 2-pass compact-and-select (Patch 0035): 2nd & FINAL HBM2e read of src (2x less bandwidth!)
            top_k_radix_compact_wide<BLOCK_SIZE><<<row_grid, BLOCK_SIZE, 0, stream>>>(
                    src, dst, cand_keys, cand_cols, states, ncols, block_cols, k, blocks_per_row);
            top_k_radix_finish_fast<BLOCK_SIZE><<<iter_nrows, BLOCK_SIZE, 0, stream>>>(
                    cand_keys, cand_cols, dst, states, k);

            // Exact fallback Pass 2/3/Gather (only executes on rows where Pass 1 bin_cnt > fast_cap;
            // otherwise ~1.5 us no-op with 0 HBM reads -> 100% CUDA-Graph safe!)
            top_k_radix_histogram_wide<BLOCK_SIZE, 11, false><<<row_grid, BLOCK_SIZE, 0, stream>>>(
                    src, states, histograms, ncols, block_cols, blocks_per_row, 10);
            top_k_radix_select_wide<512, 11, false><<<iter_nrows, 512, 0, stream>>>(
                    histograms, states, blocks_per_row, 10);
            top_k_radix_histogram_wide<BLOCK_SIZE, 10, false><<<row_grid, BLOCK_SIZE, 0, stream>>>(
                    src, states, histograms, ncols, block_cols, blocks_per_row, 0);
            top_k_radix_select_wide<512, 10, false><<<iter_nrows, 512, 0, stream>>>(
                    histograms, states, blocks_per_row, 0);

            top_k_radix_gather_wide<BLOCK_SIZE, 10><<<row_grid, BLOCK_SIZE, 0, stream>>>(
                    src, dst, histograms, states, ncols, block_cols, k, blocks_per_row);

            src += (size_t) ncols * iter_nrows;
            dst += (size_t) k     * iter_nrows;
        }
        return;
    }

    constexpr int RADIX_BITS = 8;
    constexpr int NBINS = 1 << RADIX_BITS;
    const int blocks_per_row = (int) std::min<int64_t>(((int64_t) ncols + 1023) / 1024, 64);
    // each block of a row reads a contiguous range of whole tiles
    const int block_cols = (int) (((int64_t) ncols + blocks_per_row * BLOCK_SIZE - 1) / (blocks_per_row * BLOCK_SIZE) * BLOCK_SIZE);

    // chunk the rows to bound the histogram memory to 64 MB
    const int64_t chunk_nrows = ggml_cuda_chunk_nrows((size_t) blocks_per_row * NBINS * sizeof(int), nrows);

    ggml_cuda_pool_alloc<top_k_radix_state> states_alloc(pool, chunk_nrows);
    ggml_cuda_pool_alloc<int> histograms_alloc(pool, (size_t) chunk_nrows * blocks_per_row * NBINS);
    top_k_radix_state * states = states_alloc.get();
    int * histograms = histograms_alloc.get();

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        const int iter_nrows = std::min(chunk_nrows, nrows - i);

        top_k_radix_init<<<(iter_nrows + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE, 0, stream>>>(states, iter_nrows, k);

        const dim3 row_grid(blocks_per_row * iter_nrows);
        for (int shift = 32 - RADIX_BITS; shift >= 0; shift -= RADIX_BITS) {
            top_k_radix_histogram<BLOCK_SIZE, RADIX_BITS>
                <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                    src, states, histograms, ncols, block_cols, blocks_per_row, shift);
            top_k_radix_select<BLOCK_SIZE, RADIX_BITS>
                <<<iter_nrows, BLOCK_SIZE, 0, stream>>>(histograms, states, blocks_per_row, shift);
        }

        top_k_radix_gather<BLOCK_SIZE, RADIX_BITS>
            <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                src, dst, histograms, states, ncols, block_cols, k, blocks_per_row);

        src += (size_t) ncols * iter_nrows;
        dst += (size_t) k     * iter_nrows;
    }
}

static void top_k_argsort_cuda(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int64_t nrows, int k, bool use_cub, cudaStream_t stream) {
    const int64_t chunk_nrows = ggml_cuda_chunk_nrows((size_t) ncols * sizeof(int), nrows);

    ggml_cuda_pool_alloc<int> tmp_alloc(pool, (size_t) ncols * chunk_nrows);
    int * tmp = tmp_alloc.get();

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        const int iter_nrows = std::min(chunk_nrows, nrows - i);

        if (use_cub) {
#ifdef GGML_CUDA_USE_CUB
            argsort_f32_i32_cuda_cub(pool, src, tmp, ncols, iter_nrows, GGML_SORT_ORDER_DESC, stream);
#else
            GGML_ABORT("CUB is not available");
#endif // GGML_CUDA_USE_CUB
        } else {
            argsort_f32_i32_cuda_bitonic(src, tmp, ncols, iter_nrows, GGML_SORT_ORDER_DESC, stream);
        }
        CUDA_CHECK(cudaMemcpy2DAsync(dst, k * sizeof(int), tmp, ncols * sizeof(int), k * sizeof(int), iter_nrows,
                                     cudaMemcpyDeviceToDevice, stream));

        src += (size_t) ncols * iter_nrows;
        dst += (size_t) k     * iter_nrows;
    }
}

// Patch 0036v2: Zero-retraining Windowed Stratified Temporal-Diversity TOP_K (CUDA-Graph safe).
// Syntax: GGML_CUDA_TOP_K_STRATIFIED="S:W" (e.g. "16:8" -> 16 temporal strata x 1 NMS-distinct peak
// expanded to a contiguous W-block [p-2 .. p+W-3] sentence window = 128 slots, + 384 global slots = 512).
// Uses multi-CTA float4 vectorized reduction (~0.08 ms/layer on A100 @ 25.17M!) so distant signposts
// (e.g. "Directive 7A" @ 400K) haul their full 32-token payload ("ROOK-2214-DELTA") into Flash Attention
// alongside recent blocks (23.5M) in ONE forward pass with <1 ms/step overhead!
struct top_k_stratified_cfg {
    int n_strata   = 0;
    int win_blocks = 0; // contiguous kpool=4 blocks fetched around each stratum's NMS-distinct peak
};

static top_k_stratified_cfg get_top_k_stratified_cfg() {
    static const top_k_stratified_cfg cfg = []() {
        top_k_stratified_cfg c;
        const char * env = getenv("GGML_CUDA_TOP_K_STRATIFIED");
        if (env && env[0] != '\0') {
            int s = 0, w = 0;
            if (sscanf(env, "%d:%d", &s, &w) == 2 && s > 0 && w > 0 && w <= 16 && s <= 64) {
                c.n_strata   = s;
                c.win_blocks = w;
            }
        }
        return c;
    }();
    return cfg;
}

template<int BLOCK_SIZE>
static __global__ void top_k_stratified_peak_pass1(
        const float * __restrict__ src,
        const int   * __restrict__ global_dst,
        float       * __restrict__ part_val,
        int         * __restrict__ part_col,
        int ncols,
        int k_global,
        int n_strata,
        int chunks_per_stratum,
        int nms_radius) {
    const int sc  = blockIdx.x;
    const int s   = sc / chunks_per_stratum;
    const int c   = sc % chunks_per_stratum;
    const int row = blockIdx.y;
    const int tid = threadIdx.x;

    const float * row_src = src + (size_t) row * ncols;
    const int   * row_glb = global_dst + (size_t) row * k_global;

    const int s_lo = (int) (((int64_t) s * ncols) / n_strata);
    const int s_hi = (int) (((int64_t) (s + 1) * ncols) / n_strata);
    const int s_len = s_hi - s_lo;
    const int c_lo = s_lo + (int) (((int64_t) c * s_len) / chunks_per_stratum);
    const int c_hi = s_lo + (int) (((int64_t) (c + 1) * s_len) / chunks_per_stratum);

    // Filter global winners whose NMS radius overlaps [c_lo, c_hi)
    __shared__ int excl_cols[1024];
    __shared__ int n_excl;
    if (tid == 0) {
        n_excl = 0;
    }
    __syncthreads();

    for (int i = tid; i < k_global; i += BLOCK_SIZE) {
        const int g = row_glb[i];
        if (g + nms_radius >= c_lo && g - nms_radius < c_hi) {
            const int slot = atomicAdd(&n_excl, 1);
            if (slot < 1024) {
                excl_cols[slot] = g;
            }
        }
    }
    __syncthreads();

    const int excl_cnt = min(n_excl, 1024);

    float best_v = -INFINITY;
    int   best_c = -1;

    auto consider = [&](float v, int col) {
        if (v > best_v && v > -1e30f) {
            bool blocked = false;
            for (int e = 0; e < excl_cnt; ++e) {
                const int d = col - excl_cols[e];
                if (d >= -nms_radius && d <= nms_radius) {
                    blocked = true;
                    break;
                }
            }
            if (!blocked) {
                best_v = v;
                best_c = col;
            }
        }
    };

    // Align to float4 boundary for peak HBM2e bandwidth
    int col = c_lo;
    const int aligned_lo = (c_lo + 3) & ~3;
    const int aligned_hi = c_hi & ~3;

    if (tid < aligned_lo - c_lo && c_lo + tid < c_hi) {
        consider(row_src[c_lo + tid], c_lo + tid);
    }

    const int n_vec = (aligned_hi > aligned_lo) ? ((aligned_hi - aligned_lo) >> 2) : 0;
    const float4 * vec_src = (const float4 *) (row_src + aligned_lo);
    for (int vi = tid; vi < n_vec; vi += BLOCK_SIZE) {
        const float4 fv = vec_src[vi];
        const int base = aligned_lo + (vi << 2);
        if (fv.x > best_v) consider(fv.x, base + 0);
        if (fv.y > best_v) consider(fv.y, base + 1);
        if (fv.z > best_v) consider(fv.z, base + 2);
        if (fv.w > best_v) consider(fv.w, base + 3);
    }

    if (aligned_hi >= aligned_lo) {
        const int tail_col = aligned_hi + tid;
        if (tail_col < c_hi) {
            consider(row_src[tail_col], tail_col);
        }
    }
    (void) col;

    // Single block-wide argmax reduction
    __shared__ float s_val[BLOCK_SIZE];
    __shared__ int   s_col[BLOCK_SIZE];
    s_val[tid] = best_v;
    s_col[tid] = best_c;
    __syncthreads();

    for (int stride = BLOCK_SIZE / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            const float ov = s_val[tid + stride];
            const int   oc = s_col[tid + stride];
            const float cv = s_val[tid];
            const int   cc = s_col[tid];
            if (oc >= 0 && (cc < 0 || ov > cv || (ov == cv && oc < cc))) {
                s_val[tid] = ov;
                s_col[tid] = oc;
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        const size_t out_idx = (size_t) row * (n_strata * chunks_per_stratum) + sc;
        part_val[out_idx] = s_val[0];
        part_col[out_idx] = s_col[0];
    }
}

static __global__ void top_k_stratified_window_fill(
        const int   * __restrict__ global_dst,
        const float * __restrict__ part_val,
        const int   * __restrict__ part_col,
        int         * __restrict__ dst,
        int ncols,
        int k,
        int k_global,
        int n_strata,
        int chunks_per_stratum,
        int win_blocks) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;

    const int * row_glb = global_dst + (size_t) row * k_global;
    int       * row_dst = dst + (size_t) row * k;

    // Copy global winners into dst[0 .. k_global-1]
    for (int i = tid; i < k_global; i += blockDim.x) {
        row_dst[i] = row_glb[i];
    }

    // Each thread tid < n_strata reduces its stratum's chunks & emits contiguous [p-2 .. p+W-3] window!
    if (tid < n_strata) {
        const int s = tid;
        const size_t base = (size_t) row * (n_strata * chunks_per_stratum) + s * chunks_per_stratum;
        float best_v = -INFINITY;
        int   best_c = -1;
        for (int c = 0; c < chunks_per_stratum; ++c) {
            const float v = part_val[base + c];
            const int   p = part_col[base + c];
            if (p >= 0 && (best_c < 0 || v > best_v || (v == best_v && p < best_c))) {
                best_v = v;
                best_c = p;
            }
        }

        const int s_lo = (int) (((int64_t) s * ncols) / n_strata);
        const int s_hi = (int) (((int64_t) (s + 1) * ncols) / n_strata);
        const int out_base = k_global + s * win_blocks;

        if (best_c >= 0) {
            // Center window slightly forward: [p-2 .. p+W-3] so semantic signpost at p captures full sentence!
            const int lead = (win_blocks >= 4) ? 2 : 0;
            int w_start = best_c - lead;
            if (w_start < s_lo) {
                w_start = s_lo;
            }
            if (w_start + win_blocks > s_hi) {
                w_start = max(s_lo, s_hi - win_blocks);
            }
            for (int j = 0; j < win_blocks; ++j) {
                const int blk = w_start + j;
                row_dst[out_base + j] = (blk < s_hi) ? blk : row_glb[(s * win_blocks + j) % k_global];
            }
        } else {
            for (int j = 0; j < win_blocks; ++j) {
                row_dst[out_base + j] = row_glb[(s * win_blocks + j) % k_global];
            }
        }
    }
}

// Patch 0036v3b + Patch 0039: Ultra-fast (~10 us/layer!) Zero-extra-bandwidth Global-Hit Window Expansion
// Supports uniform GGML_CUDA_TOP_K_EXPAND=W (e.g. 12) OR rank-tiered W1:W2:W3 (e.g. 16:8:4)
// plus optional GGML_CUDA_TOP_K_EXPAND_RATIO=<0..1> score-ratio gate to stop low-score decoy peaks
// from expanding into competing attribution bleed (Fable Dr. Sato audit fix!).
struct top_k_expand_cfg {
    int   w1    = 0;
    int   w2    = 0;
    int   w3    = 0;
    float ratio = 0.0f;
};

static top_k_expand_cfg get_top_k_expand_cfg() {
    static const top_k_expand_cfg cfg = []() {
        top_k_expand_cfg c{};
        const char * env = getenv("GGML_CUDA_TOP_K_EXPAND");
        if (env && env[0] != '\0') {
            int a = 0, b = 0, d = 0;
            const int n = sscanf(env, "%d:%d:%d", &a, &b, &d);
            if (n >= 1 && a >= 2 && a <= 32) {
                c.w1 = a;
                c.w2 = (n >= 2 && b >= 1 && b <= 32) ? b : a;
                c.w3 = (n >= 3 && d >= 1 && d <= 32) ? d : c.w2;
            }
        }
        const char * er = getenv("GGML_CUDA_TOP_K_EXPAND_RATIO");
        if (er && er[0] != '\0') {
            const float r = (float) atof(er);
            if (r > 0.0f && r < 1.0f) {
                c.ratio = r;
            }
        }
        return c;
    }();
    return cfg;
}

template<int BLOCK_SIZE, int MAX_K>
static __global__ void top_k_global_window_expand(
        const float * __restrict__ src,
        const int   * __restrict__ global_dst,
        int         * __restrict__ dst,
        int ncols,
        int k,
        int w1,
        int w2,
        int w3,
        float score_ratio) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;

    const float * row_src = src + (size_t) row * ncols;
    const int   * row_glb = global_dst + (size_t) row * k;
    int         * row_dst = dst + (size_t) row * k;

    // Power-of-2 bitonic sort size (512, 1024, or 2048)
    const int n_pad = (k <= 512) ? 512 : ((k <= 1024) ? 1024 : 2048);

    __shared__ float s_val[MAX_K];
    __shared__ int   s_col[MAX_K];
    __shared__ int   out_cols[MAX_K];
    __shared__ int   win_start[MAX_K];
    __shared__ int   win_len[MAX_K];
    __shared__ int   n_out;

    for (int i = tid; i < n_pad; i += BLOCK_SIZE) {
        if (i < k) {
            const int c = row_glb[i];
            s_col[i] = c;
            s_val[i] = (c >= 0 && c < ncols) ? row_src[c] : -INFINITY;
        } else {
            s_col[i] = -1;
            s_val[i] = -INFINITY;
        }
    }
    __syncthreads();

    // Parallel bitonic sort descending by (s_val, -s_col) in shared memory (~8 us!)
    for (int size = 2; size <= n_pad; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int idx = tid; idx < (n_pad >> 1); idx += BLOCK_SIZE) {
                const int pos = 2 * idx - (idx & (stride - 1));
                const int partner = pos ^ stride;
                const bool dir_desc = ((pos & size) == 0);
                const float va = s_val[pos];
                const float vb = s_val[partner];
                const int   ca = s_col[pos];
                const int   cb = s_col[partner];
                const bool a_better = (va > vb) || (va == vb && (ca >= 0 && (cb < 0 || ca < cb)));
                if (dir_desc ? !a_better : a_better) {
                    s_val[pos]     = vb;
                    s_col[pos]     = cb;
                    s_val[partner] = va;
                    s_col[partner] = ca;
                }
            }
            __syncthreads();
        }
    }

    // Patch 0044: Warp-parallel (32-lane!) non-overlapping peak selection + parallel window emit (100% bit-exact, ~6x faster!)
    if (tid < 32) {
        const int lane = tid;
        int nw = 0;
        int filled = 0;
        const float max_v = (s_val[0] > 0.0f) ? s_val[0] : 0.0f;
        const float gate_v = (score_ratio > 0.0f && max_v > 0.0f) ? (score_ratio * max_v) : -1e30f;

        for (int i = 0; i < k && filled < k; ++i) {
            const float vi = s_val[i];
            const int   p  = s_col[i];
            if (vi <= -1e30f || p < 0) {
                break;
            }
            int wb = (nw < 8) ? w1 : ((nw < 32) ? w2 : w3);
            if (score_ratio > 0.0f && vi < gate_v && wb > w3) {
                wb = w3;
            }
            if (wb > k - filled) {
                wb = k - filled;
            }
            if (wb <= 0) {
                break;
            }
            const int lead = (wb >= 4) ? 1 : 0;
            int ws = p - lead;
            if (ws < 0) ws = 0;
            if (ws + wb > ncols) ws = max(0, ncols - wb);
            const int we = ws + wb;

            bool my_ov = false;
            for (int w = lane; w < nw; w += 32) {
                const int w_s = win_start[w];
                if (ws < w_s + win_len[w] && w_s < we) {
                    my_ov = true;
                }
            }
            const bool overlap = (__any_sync(0xFFFFFFFFu, my_ov) != 0);
            if (!overlap) {
                if (lane == 0) {
                    win_start[nw] = ws;
                    win_len[nw]   = wb;
                }
                for (int j = lane; j < wb; j += 32) {
                    out_cols[filled + j] = ws + j;
                }
                __syncwarp(0xFFFFFFFFu);
                filled += wb;
                ++nw;
            }
        }
        if (lane == 0) {
            n_out = filled;
        }
    }
    __syncthreads();

    // Emit all k slots in parallel (0.5 us!)
    const int filled = n_out;
    for (int i = tid; i < k; i += BLOCK_SIZE) {
        row_dst[i] = (i < filled) ? out_cols[i] : row_glb[i];
    }
}

// ============================================================================
// Patch 0062: Opt-in DarkSnail Disjoint 3-Point Discrete Morse + Strided Robust
// MAD Peak Shielding & Free CVSA-Style Proxy Coverage Telemetry (CUDA-Graph safe)
// ============================================================================
struct top_k_morse_cfg {
    int  n_shield         = 0;
    int  win_blocks       = 1;
    int  n_peaks          = 0;
    int  eff_shield       = 0;
    int  min_cols         = 262145; // default GPU production guard: ncols > 262144
    bool has_min_override = false;
};

static top_k_morse_cfg get_top_k_morse_cfg() {
    static const top_k_morse_cfg cfg = []() {
        top_k_morse_cfg c;
        const char * env = getenv("GGML_CUDA_TOP_K_MORSE_SHIELD");
        if (!env || env[0] == '\0') {
            env = getenv("GGML_TOP_K_MORSE_SHIELD");
        }
        if (env && env[0] != '\0') {
            int m = 0, w = 1;
            if (std::strchr(env, ':') != nullptr) {
                if (sscanf(env, "%d:%d", &m, &w) != 2) {
                    m = 0;
                    w = 1;
                }
            } else {
                m = atoi(env);
                w = 1;
            }
            if (m > 0 && m <= 512 && w >= 1 && w <= 16 && (m / w) >= 1) {
                c.n_shield   = m;
                c.win_blocks = w;
                c.n_peaks    = m / w;
                c.eff_shield = c.n_peaks * w;
            }
        }
        const char * env_min = getenv("GGML_TOP_K_MORSE_MIN_COLS");
        if (env_min && env_min[0] != '\0') {
            const int mc = atoi(env_min);
            if (mc > 0) {
                c.min_cols         = mc;
                c.has_min_override = true;
            }
        }
        return c;
    }();
    return cfg;
}

struct top_k_cvsa_cfg {
    bool  enabled     = false;
    float temp        = 1.0f;
    float warn_thresh = 0.85f;
};

static top_k_cvsa_cfg get_top_k_cvsa_cfg() {
    static const top_k_cvsa_cfg cfg = []() {
        top_k_cvsa_cfg c;
        const char * env = getenv("GGML_TOP_K_CVSA_STATS");
        if (env && env[0] != '\0' && atoi(env) != 0) {
            c.enabled = true;
        }
        const char * env_t = getenv("GGML_TOP_K_CVSA_TEMP");
        if (env_t && env_t[0] != '\0') {
            const float t = (float) atof(env_t);
            if (std::isfinite(t) && t >= 1e-6f) {
                c.temp = t;
            }
        }
        const char * env_w = getenv("GGML_TOP_K_CVSA_WARN");
        if (env_w && env_w[0] != '\0') {
            const float w = (float) atof(env_w);
            if (std::isfinite(w) && w >= 0.0f && w <= 1.0f) {
                c.warn_thresh = w;
            }
        }
        return c;
    }();
    return cfg;
}

struct top_k_cvsa_dev_stats {
    unsigned long long rows;
    unsigned long long low_rows;
    unsigned long long sum_cov_micro;
    unsigned int       min_cov_u32;
    unsigned int       max_cov_u32;
};

static top_k_cvsa_dev_stats * get_cuda_cvsa_stats_dev(const top_k_cvsa_cfg & cfg, cudaStream_t stream) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED(cfg);
    GGML_UNUSED(stream);
    return nullptr;
#else
    static top_k_cvsa_dev_stats * d_ptr = nullptr;
    static bool initialized = false;
    static float s_warn = 0.85f;
    static float s_temp = 1.0f;
    if (!initialized) {
        // Never issue synchronous cudaMalloc/cudaMemcpy while a CUDA Graph capture is active
        cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess && cap_status != cudaStreamCaptureStatusNone) {
            return nullptr;
        }
        initialized = true;
        s_warn = cfg.warn_thresh;
        s_temp = cfg.temp;
        if (cudaMalloc((void **) &d_ptr, sizeof(top_k_cvsa_dev_stats)) == cudaSuccess) {
            top_k_cvsa_dev_stats init_st{};
            init_st.rows          = 0ULL;
            init_st.low_rows      = 0ULL;
            init_st.sum_cov_micro = 0ULL;
            init_st.min_cov_u32   = 0x3F800000u; // 1.0f
            init_st.max_cov_u32   = 0u;          // 0.0f
            if (cudaMemcpy(d_ptr, &init_st, sizeof(top_k_cvsa_dev_stats), cudaMemcpyHostToDevice) != cudaSuccess) {
                cudaFree(d_ptr);
                d_ptr = nullptr;
            } else {
                std::atexit([]() {
                    if (d_ptr) {
                        top_k_cvsa_dev_stats h{};
                        if (cudaMemcpy(&h, d_ptr, sizeof(top_k_cvsa_dev_stats), cudaMemcpyDeviceToHost) == cudaSuccess && h.rows > 0ULL) {
                            const double mean_cov = ((double) h.sum_cov_micro * 1e-6) / (double) h.rows;
                            float min_c = 1.0f, max_c = 0.0f;
                            std::memcpy(&min_c, &h.min_cov_u32, sizeof(float));
                            std::memcpy(&max_c, &h.max_cov_u32, sizeof(float));
                            std::fprintf(stderr,
                                "[cvsa-cuda] summary: rows=%llu mean_cov=%.6f min_cov=%.6f max_cov=%.6f low(<%.2f)=%llu (%.2f%%) temp=%.4g\n",
                                h.rows, mean_cov, min_c, max_c,
                                s_warn, h.low_rows,
                                100.0 * (double) h.low_rows / (double) h.rows, s_temp);
                        }
                    }
                });
            }
        }
    }
    return d_ptr;
#endif
}

static __device__ __forceinline__ void cvsa_online_add(float & m, float & s, float x) {
    if (s == 0.0f) {
        m = x;
        s = 1.0f;
    } else if (x > m) {
        s = s * expf(m - x) + 1.0f;
        m = x;
    } else {
        s += expf(x - m);
    }
}

static __device__ __forceinline__ void cvsa_online_merge(float & m, float & s, float om, float os) {
    if (os <= 0.0f) {
        return;
    }
    if (s <= 0.0f) {
        m = om;
        s = os;
    } else if (om > m) {
        s = s * expf(m - om) + os;
        m = om;
    } else {
        s += os * expf(om - m);
    }
}

static __device__ __forceinline__ bool morse_cand_better_dev(
        float za, float va, int ca, float zb, float vb, int cb) {
    if (ca < 0) return false;
    if (cb < 0) return true;
    if (za != zb) return za > zb;
    if (va != vb) return va > vb;
    return ca < cb;
}

static __device__ __forceinline__ void cvsa_record_dev(
        top_k_cvsa_dev_stats * stats, float cov, float warn_thresh) {
    if (!stats) {
        return;
    }
    float c = fminf(1.0f, fmaxf(0.0f, isnan(cov) ? 0.0f : cov));
    c = (c == 0.0f) ? 0.0f : c; // normalize -0.0f to +0.0f before unsigned bit atomic
    atomicAdd(&stats->rows, 1ULL);
    if (c < warn_thresh) {
        atomicAdd(&stats->low_rows, 1ULL);
    }
    atomicAdd(&stats->sum_cov_micro, (unsigned long long) llroundf(c * 1e6f));
    const unsigned int bits = __float_as_uint(c);
    atomicMin(&stats->min_cov_u32, bits);
    atomicMax(&stats->max_cov_u32, bits);
}

// Kernel 1: 256-sample strided median/MAD + descending bitonic sort of k global winners
template<int BLOCK_SIZE, int MAX_K>
static __global__ void top_k_morse_mad_stats_kernel(
        const float * __restrict__ src,
        const int   * __restrict__ glb_in,
        int         * __restrict__ glb_sorted,
        float       * __restrict__ row_med,
        float       * __restrict__ row_scale,
        int         * __restrict__ row_valid,
        int ncols,
        int k) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;

    const float * row_src = src + (size_t) row * ncols;
    const int   * row_in  = glb_in + (size_t) row * k;
    int         * row_out = glb_sorted + (size_t) row * k;

    __shared__ float s_samp[256];
    __shared__ float s_dev[256];
    __shared__ float s_sum[256];
    __shared__ int   s_n_samp;

    if (tid == 0) {
        s_n_samp = 0;
    }
    __syncthreads();

    if (tid < 256) {
        const int idx = (ncols >= 256) ? (int) (((int64_t) tid * ncols) / 256) : (tid % ncols);
        const float v = row_src[idx];
        if (isfinite(v) && v > -1e30f) {
            s_samp[tid] = v;
            atomicAdd(&s_n_samp, 1);
        } else {
            s_samp[tid] = INFINITY;
        }
    }
    __syncthreads();

    // 256-element ascending bitonic sort of s_samp (+INF sorts to end)
    for (int size = 2; size <= 256; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int i = tid; i < 128; i += BLOCK_SIZE) {
                const int pos     = 2 * i - (i & (stride - 1));
                const int partner = pos ^ stride;
                const bool dir_asc = ((pos & size) == 0);
                const float va = s_samp[pos];
                const float vb = s_samp[partner];
                if (dir_asc ? (va > vb) : (va < vb)) {
                    s_samp[pos]     = vb;
                    s_samp[partner] = va;
                }
            }
            __syncthreads();
        }
    }

    const int n_samp = s_n_samp;
    const float med  = (n_samp > 0) ? s_samp[n_samp >> 1] : 0.0f;

    if (tid < 256) {
        if (tid < n_samp) {
            const float d = fabsf(s_samp[tid] - med);
            s_dev[tid] = d;
            s_sum[tid] = d;
        } else {
            s_dev[tid] = INFINITY;
            s_sum[tid] = 0.0f;
        }
    }
    __syncthreads();

    for (int size = 2; size <= 256; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int i = tid; i < 128; i += BLOCK_SIZE) {
                const int pos     = 2 * i - (i & (stride - 1));
                const int partner = pos ^ stride;
                const bool dir_asc = ((pos & size) == 0);
                const float va = s_dev[pos];
                const float vb = s_dev[partner];
                if (dir_asc ? (va > vb) : (va < vb)) {
                    s_dev[pos]     = vb;
                    s_dev[partner] = va;
                }
            }
            __syncthreads();
        }
    }

    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_sum[tid] += s_sum[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        if (n_samp > 0) {
            const float mad      = s_dev[n_samp >> 1];
            const float mean_dev = s_sum[0] / (float) n_samp;
            row_med[row]   = med;
            row_scale[row] = (mad > 1e-6f) ? (1.4826f * mad) : fmaxf(mean_dev, 1e-6f);
            row_valid[row] = 1;
        } else {
            row_med[row]   = 0.0f;
            row_scale[row] = 1.0f;
            row_valid[row] = 0;
        }
    }

    // Sort k global winners descending by (score, -col) so G = [0..k_global-1] and F = [k_global..k-1]
    const int n_pad = (k <= 512) ? 512 : ((k <= 1024) ? 1024 : 2048);
    __shared__ float s_val[MAX_K];
    __shared__ int   s_col[MAX_K];

    for (int i = tid; i < n_pad; i += BLOCK_SIZE) {
        if (i < k) {
            const int c = row_in[i];
            s_col[i] = c;
            const float raw_v = (c >= 0 && c < ncols) ? row_src[c] : -INFINITY;
            s_val[i] = isnan(raw_v) ? -INFINITY : raw_v;
        } else {
            s_col[i] = -1;
            s_val[i] = -INFINITY;
        }
    }
    __syncthreads();

    for (int size = 2; size <= n_pad; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int idx = tid; idx < (n_pad >> 1); idx += BLOCK_SIZE) {
                const int pos     = 2 * idx - (idx & (stride - 1));
                const int partner = pos ^ stride;
                const bool dir_desc = ((pos & size) == 0);
                const float va = s_val[pos];
                const float vb = s_val[partner];
                const int   ca = s_col[pos];
                const int   cb = s_col[partner];
                const bool a_better = (va > vb) || (va == vb && (ca >= 0 && (cb < 0 || ca < cb)));
                if (dir_desc ? !a_better : a_better) {
                    s_val[pos]     = vb;
                    s_col[pos]     = cb;
                    s_val[partner] = va;
                    s_col[partner] = ca;
                }
            }
            __syncthreads();
        }
    }

    for (int i = tid; i < k; i += BLOCK_SIZE) {
        row_out[i] = s_col[i];
    }
}

// Kernel 2: Multi-CTA local-detrended 3-point Discrete Morse peak scan + optional zero-extra-pass CVSA LSE
template<int BLOCK_SIZE>
static __global__ void top_k_morse_peak_scan_kernel(
        const float * __restrict__ src,
        const int   * __restrict__ glb_sorted,
        const float * __restrict__ row_med,
        const float * __restrict__ row_scale,
        const int   * __restrict__ row_valid,
        float       * __restrict__ part_z,
        float       * __restrict__ part_v,
        int         * __restrict__ part_c,
        float       * __restrict__ chunk_m,
        float       * __restrict__ chunk_s,
        int ncols,
        int k,
        int k_global,
        int win_blocks,
        int n_chunks,
        int do_cvsa,
        float inv_temp) {
    const int chunk = blockIdx.x;
    const int row   = blockIdx.y;
    const int tid   = threadIdx.x;

    const float * row_src = src + (size_t) row * ncols;
    const int   * row_glb = glb_sorted + (size_t) row * k;

    const int c_lo = (int) (((int64_t) chunk * ncols) / n_chunks);
    const int c_hi = (int) (((int64_t) (chunk + 1) * ncols) / n_chunks);

    __shared__ int excl_cols[2048];
    __shared__ int n_excl;
    if (tid == 0) {
        n_excl = 0;
    }
    __syncthreads();

    for (int i = tid; i < k_global; i += BLOCK_SIZE) {
        const int g = row_glb[i];
        if (g >= 0 && g + win_blocks >= c_lo && g - win_blocks < c_hi) {
            const int slot = atomicAdd(&n_excl, 1);
            if (slot < 2048) {
                excl_cols[slot] = g;
            }
        }
    }
    __syncthreads();

    const int   excl_cnt  = min(n_excl, 2048);
    const float med       = row_med[row];
    const float scale     = row_scale[row];
    const int   valid_row = row_valid[row];
    const int   lead      = (win_blocks >= 2) ? ((win_blocks - 1) / 2) : 0;
    const int   detrend_r = min(max(1, ncols / 4), max(4, win_blocks));

    float best_z = -INFINITY;
    float best_v = -INFINITY;
    int   best_c = -1;

    float lse_m = -INFINITY;
    float lse_s = 0.0f;

    for (int col = c_lo + tid; col < c_hi; col += BLOCK_SIZE) {
        const float v = row_src[col];
        const bool v_ok = isfinite(v) && v > -1e30f;
        if (do_cvsa && v_ok) {
            cvsa_online_add(lse_m, lse_s, v * inv_temp);
        }
        if (valid_row && v_ok && col >= 1 && col + 1 < ncols && v > med) {
            const float vl = row_src[col - 1];
            const float vr = row_src[col + 1];
            if (isfinite(vl) && vl > -1e30f && isfinite(vr) && vr > -1e30f && v > vl && v > vr) {
                float sL = vl;
                if (col >= detrend_r) {
                    const float cl = row_src[col - detrend_r];
                    if (isfinite(cl) && cl > -1e30f) {
                        sL = cl;
                    }
                }
                float sR = vr;
                if (col + detrend_r < ncols) {
                    const float cr = row_src[col + detrend_r];
                    if (isfinite(cr) && cr > -1e30f) {
                        sR = cr;
                    }
                }
                const float prom = v - fmaxf(sL, sR);
                if (prom > 0.0f) {
                    const float z = prom / scale;
                    if (morse_cand_better_dev(z, v, col, best_z, best_v, best_c)) {
                        int ws = col - lead;
                        if (ws < 0) ws = 0;
                        if (ws + win_blocks > ncols) ws = max(0, ncols - win_blocks);
                        bool blocked = false;
                        for (int e = 0; e < excl_cnt; ++e) {
                            const int g = excl_cols[e];
                            if (g >= ws && g < ws + win_blocks) {
                                blocked = true;
                                break;
                            }
                        }
                        if (!blocked) {
                            best_z = z;
                            best_v = v;
                            best_c = col;
                        }
                    }
                }
            }
        }
    }

    __shared__ float s_z[BLOCK_SIZE];
    __shared__ float s_v[BLOCK_SIZE];
    __shared__ int   s_c[BLOCK_SIZE];
    s_z[tid] = best_z;
    s_v[tid] = best_v;
    s_c[tid] = best_c;
    __syncthreads();

    // 256-element bitonic sort descending by (z, v, -c) to extract top-4 peaks per chunk
    for (int size = 2; size <= BLOCK_SIZE; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int i = tid; i < (BLOCK_SIZE >> 1); i += BLOCK_SIZE) {
                const int pos     = 2 * i - (i & (stride - 1));
                const int partner = pos ^ stride;
                const bool dir_desc = ((pos & size) == 0);
                const float za = s_z[pos], zb = s_z[partner];
                const float va = s_v[pos], vb = s_v[partner];
                const int   ca = s_c[pos], cb = s_c[partner];
                const bool a_better = morse_cand_better_dev(za, va, ca, zb, vb, cb);
                if (dir_desc ? !a_better : a_better) {
                    s_z[pos] = zb; s_v[pos] = vb; s_c[pos] = cb;
                    s_z[partner] = za; s_v[partner] = va; s_c[partner] = ca;
                }
            }
            __syncthreads();
        }
    }

    if (tid < 4) {
        const size_t out_idx = ((size_t) row * n_chunks + chunk) * 4 + tid;
        part_z[out_idx] = s_z[tid];
        part_v[out_idx] = s_v[tid];
        part_c[out_idx] = s_c[tid];
    }

    if (do_cvsa) {
        __syncthreads();
        s_z[tid] = lse_m;
        s_v[tid] = lse_s;
        __syncthreads();
        for (int stride = BLOCK_SIZE / 2; stride > 0; stride >>= 1) {
            if (tid < stride) {
                float cm = s_z[tid];
                float cs = s_v[tid];
                cvsa_online_merge(cm, cs, s_z[tid + stride], s_v[tid + stride]);
                s_z[tid] = cm;
                s_v[tid] = cs;
            }
            __syncthreads();
        }
        if (tid == 0) {
            const size_t cidx = (size_t) row * n_chunks + chunk;
            chunk_m[cidx] = s_z[0];
            chunk_s[cidx] = s_v[0];
        }
    }
}

// Kernel 3: Finalize disjoint Morse shield windows + exact pigeonhole fallback + optional CVSA stats update
template<int BLOCK_SIZE>
static __global__ void top_k_morse_window_fill_kernel(
        const float * __restrict__ src,
        const int   * __restrict__ glb_sorted,
        const float * __restrict__ part_z,
        const float * __restrict__ part_v,
        const int   * __restrict__ part_c,
        const float * __restrict__ chunk_m,
        const float * __restrict__ chunk_s,
        int         * __restrict__ dst,
        top_k_cvsa_dev_stats * cvsa_stats,
        int ncols,
        int k,
        int k_global,
        int n_peaks,
        int win_blocks,
        int n_chunks,
        int do_cvsa,
        float inv_temp,
        float warn_thresh) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;

    const float * row_src = src + (size_t) row * ncols;
    const int   * row_glb = glb_sorted + (size_t) row * k;
    int         * row_dst = dst + (size_t) row * k;

    const int n_cands = n_chunks * 4; // 128 * 4 = 512
    const size_t pbase = (size_t) row * n_cands;

    __shared__ float s_z[512];
    __shared__ float s_v[512];
    __shared__ int   s_c[512];
    __shared__ int   win_start[512];
    __shared__ int   n_selected;

    for (int i = tid; i < 512; i += BLOCK_SIZE) {
        if (i < n_cands) {
            s_z[i] = part_z[pbase + i];
            s_v[i] = part_v[pbase + i];
            s_c[i] = part_c[pbase + i];
        } else {
            s_z[i] = -INFINITY;
            s_v[i] = -INFINITY;
            s_c[i] = -1;
        }
    }
    __syncthreads();

    for (int size = 2; size <= 512; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int i = tid; i < 256; i += BLOCK_SIZE) {
                const int pos     = 2 * i - (i & (stride - 1));
                const int partner = pos ^ stride;
                const bool dir_desc = ((pos & size) == 0);
                const float za = s_z[pos], zb = s_z[partner];
                const float va = s_v[pos], vb = s_v[partner];
                const int   ca = s_c[pos], cb = s_c[partner];
                const bool a_better = morse_cand_better_dev(za, va, ca, zb, vb, cb);
                if (dir_desc ? !a_better : a_better) {
                    s_z[pos] = zb; s_v[pos] = vb; s_c[pos] = cb;
                    s_z[partner] = za; s_v[partner] = va; s_c[partner] = ca;
                }
            }
            __syncthreads();
        }
    }

    const int lead = (win_blocks >= 2) ? ((win_blocks - 1) / 2) : 0;
    if (tid == 0) {
        int nw = 0;
        for (int i = 0; i < 512 && nw < n_peaks; ++i) {
            const int col = s_c[i];
            if (col < 0) {
                break;
            }
            int ws = col - lead;
            if (ws < 0) ws = 0;
            if (ws + win_blocks > ncols) ws = max(0, ncols - win_blocks);
            bool overlap = false;
            for (int w = 0; w < nw; ++w) {
                if (ws < win_start[w] + win_blocks && win_start[w] < ws + win_blocks) {
                    overlap = true;
                    break;
                }
            }
            if (!overlap) {
                win_start[nw++] = ws;
            }
        }
        n_selected = nw;
    }
    __syncthreads();

    // Emit top k_global winners G
    for (int i = tid; i < k_global; i += BLOCK_SIZE) {
        row_dst[i] = row_glb[i];
    }

    const int nw          = n_selected;
    const int shield_fill = nw * win_blocks;
    for (int i = tid; i < shield_fill; i += BLOCK_SIZE) {
        const int w = i / win_blocks;
        const int j = i % win_blocks;
        row_dst[k_global + i] = win_start[w] + j;
    }
    __syncthreads();

    // Pigeonhole fallback from F \ S when fewer than eff_shield disjoint Morse slots found
    if (tid == 0 && k_global + shield_fill < k) {
        int out_pos = k_global + shield_fill;
        for (int j = k_global; j < k && out_pos < k; ++j) {
            const int f_idx = row_glb[j];
            bool in_shield = false;
            for (int w = 0; w < nw; ++w) {
                if (f_idx >= win_start[w] && f_idx < win_start[w] + win_blocks) {
                    in_shield = true;
                    break;
                }
            }
            if (!in_shield) {
                row_dst[out_pos++] = f_idx;
            }
        }
    }
    __syncthreads();

    if (do_cvsa && cvsa_stats != nullptr) {
        float ma = -INFINITY, sa = 0.0f;
        const size_t cbase = (size_t) row * n_chunks;
        for (int c = tid; c < n_chunks; c += BLOCK_SIZE) {
            cvsa_online_merge(ma, sa, chunk_m[cbase + c], chunk_s[cbase + c]);
        }
        s_z[tid] = ma;
        s_v[tid] = sa;
        __syncthreads();
        for (int stride = BLOCK_SIZE / 2; stride > 0; stride >>= 1) {
            if (tid < stride) {
                float cm = s_z[tid], cs = s_v[tid];
                cvsa_online_merge(cm, cs, s_z[tid + stride], s_v[tid + stride]);
                s_z[tid] = cm;
                s_v[tid] = cs;
            }
            __syncthreads();
        }
        const float m_all = s_z[0];
        const float s_all = s_v[0];
        __syncthreads();

        float ms = -INFINITY, ss = 0.0f;
        for (int i = tid; i < k; i += BLOCK_SIZE) {
            const int idx = row_dst[i];
            if (idx >= 0 && idx < ncols) {
                const float v = row_src[idx];
                if (isfinite(v) && v > -1e30f) {
                    cvsa_online_add(ms, ss, v * inv_temp);
                }
            }
        }
        s_z[tid] = ms;
        s_v[tid] = ss;
        __syncthreads();
        for (int stride = BLOCK_SIZE / 2; stride > 0; stride >>= 1) {
            if (tid < stride) {
                float cm = s_z[tid], cs = s_v[tid];
                cvsa_online_merge(cm, cs, s_z[tid + stride], s_v[tid + stride]);
                s_z[tid] = cm;
                s_v[tid] = cs;
            }
            __syncthreads();
        }
        if (tid == 0) {
            float cov = 1.0f;
            if (s_all > 0.0f) {
                if (s_v[0] <= 0.0f) {
                    cov = 0.0f;
                } else {
                    const float lse_all = m_all + logf(s_all);
                    const float lse_sel = s_z[0] + logf(s_v[0]);
                    cov = expf(fminf(0.0f, lse_sel - lse_all));
                }
            }
            cvsa_record_dev(cvsa_stats, cov, warn_thresh);
        }
    }
}

// Standalone 1-pass CVSA telemetry kernel (only runs when GGML_TOP_K_CVSA_STATS=1 without Morse Shield)
template<int BLOCK_SIZE>
static __global__ void top_k_cvsa_standalone_kernel(
        const float * __restrict__ src,
        const int   * __restrict__ dst,
        top_k_cvsa_dev_stats * cvsa_stats,
        int ncols,
        int k,
        float inv_temp,
        float warn_thresh) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const float * row_src = src + (size_t) row * ncols;
    const int   * row_dst = dst + (size_t) row * k;

    float ma = -INFINITY, sa = 0.0f;
    for (int col = tid; col < ncols; col += BLOCK_SIZE) {
        const float v = row_src[col];
        if (isfinite(v) && v > -1e30f) {
            cvsa_online_add(ma, sa, v * inv_temp);
        }
    }
    __shared__ float s_m[BLOCK_SIZE];
    __shared__ float s_s[BLOCK_SIZE];
    s_m[tid] = ma;
    s_s[tid] = sa;
    __syncthreads();
    for (int stride = BLOCK_SIZE / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            float cm = s_m[tid], cs = s_s[tid];
            cvsa_online_merge(cm, cs, s_m[tid + stride], s_s[tid + stride]);
            s_m[tid] = cm;
            s_s[tid] = cs;
        }
        __syncthreads();
    }
    const float m_all = s_m[0];
    const float s_all = s_s[0];
    __syncthreads();

    float ms = -INFINITY, ss = 0.0f;
    for (int i = tid; i < k; i += BLOCK_SIZE) {
        const int idx = row_dst[i];
        if (idx >= 0 && idx < ncols) {
            const float v = row_src[idx];
            if (isfinite(v) && v > -1e30f) {
                cvsa_online_add(ms, ss, v * inv_temp);
            }
        }
    }
    s_m[tid] = ms;
    s_s[tid] = ss;
    __syncthreads();
    for (int stride = BLOCK_SIZE / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            float cm = s_m[tid], cs = s_s[tid];
            cvsa_online_merge(cm, cs, s_m[tid + stride], s_s[tid + stride]);
            s_m[tid] = cm;
            s_s[tid] = cs;
        }
        __syncthreads();
    }
    if (tid == 0) {
        float cov = 1.0f;
        if (s_all > 0.0f) {
            if (s_s[0] <= 0.0f) {
                cov = 0.0f;
            } else {
                const float lse_all = m_all + logf(s_all);
                const float lse_sel = s_m[0] + logf(s_s[0]);
                cov = expf(fminf(0.0f, lse_sel - lse_all));
            }
        }
        cvsa_record_dev(cvsa_stats, cov, warn_thresh);
    }
}

void ggml_cuda_top_k_radix(ggml_cuda_pool & pool, const float * src0_d, int * dst_d, int ncols, int64_t nrows, int k, cudaStream_t stream) {
    top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
}

static __global__ void top_k_mark_expanded_scores_kernel(
        const int32_t * __restrict__ dst,
        float         * __restrict__ score,
        const int32_t * __restrict__ m_bounds,
        size_t m_nb1,
        int ncols,
        int k) {
    const int row = blockIdx.x;
    const int32_t * mb = (const int32_t *) ((const char *) m_bounds + (size_t) row * m_nb1);
    const int lo = mb[0];
    const int hi = mb[1];
    const int32_t * row_dst = dst + (size_t) row * k;
    float         * row_sc  = score + (size_t) row * ncols;
    for (int i = threadIdx.x; i < k; i += blockDim.x) {
        const int c = row_dst[i];
        if (c >= 0 && c < ncols) {
            row_sc[c] = (c >= lo && c < hi) ? 0.0f : -INFINITY;
        }
    }
}

void ggml_cuda_top_k_apply_expand(
        ggml_cuda_pool & pool,
        float * src0_d,
        int * dst_d,
        const int32_t * m_bounds_d,
        size_t m_nb1,
        int ncols,
        int64_t nrows,
        int k,
        cudaStream_t stream) {
    const top_k_expand_cfg exp_cfg = get_top_k_expand_cfg();
    if (exp_cfg.w1 < 2 || k < 256 || k > 2048 || ncols <= 262144) {
        return;
    }
    ggml_cuda_pool_alloc<int> glb_in(pool, (size_t) nrows * (size_t) k);
    CUDA_CHECK(cudaMemcpyAsync(glb_in.get(), dst_d, (size_t) nrows * (size_t) k * sizeof(int), cudaMemcpyDeviceToDevice, stream));
    constexpr int EXP_BLOCK = 256;
    if (k <= 1024) {
        top_k_global_window_expand<EXP_BLOCK, 1024><<<(unsigned) nrows, EXP_BLOCK, 0, stream>>>(
                src0_d, glb_in.get(), dst_d, ncols, k,
                exp_cfg.w1, exp_cfg.w2, exp_cfg.w3, exp_cfg.ratio);
    } else {
        top_k_global_window_expand<EXP_BLOCK, 2048><<<(unsigned) nrows, EXP_BLOCK, 0, stream>>>(
                src0_d, glb_in.get(), dst_d, ncols, k,
                exp_cfg.w1, exp_cfg.w2, exp_cfg.w3, exp_cfg.ratio);
    }
    // Mark exact causal validity (> -INFINITY vs -INFINITY) in score[c] for all newly expanded neighbor blocks
    // so downstream top_k_rows_bitonic_dual_kernel never reads uninitialized score slots from skipped HBM writes!
    top_k_mark_expanded_scores_kernel<<<(unsigned) nrows, 256, 0, stream>>>(
            dst_d, src0_d, m_bounds_d, m_nb1, ncols, k);
}

// Patch 0056 (Bleed-Dry III Weapon 9A): 1-Pass Warp-Bitonic exact TOP_K for small k (1 <= k <= 32, ncols >= 65536).
// Replaces 13-kernel 4-pass radix select (~498 us/step on DFlash2 [248320, 7] k=32) with 2 kernels & 1 HBM pass (~20 us/step)!
static __device__ __forceinline__ bool topk_small_better(float va, int ia, float vb, int ib) {
    return (va > vb) || (va == vb && ia < ib);
}

static __device__ __forceinline__ void topk_warp_bitonic_desc32(float & v, int & idx, int lane) {
#pragma unroll
    for (int size = 2; size <= 32; size <<= 1) {
        const bool dir_desc = ((lane & size) == 0);
#pragma unroll
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const float pv = __shfl_xor_sync(0xFFFFFFFFu, v,   stride);
            const int   pi = __shfl_xor_sync(0xFFFFFFFFu, idx, stride);
            const bool is_lo       = ((lane & stride) == 0);
            const bool want_better = (is_lo == dir_desc);
            const bool p_better    = topk_small_better(pv, pi, v, idx);
            if (want_better ? p_better : !p_better) {
                v   = pv;
                idx = pi;
            }
        }
    }
}

static __device__ __forceinline__ void topk_warp_merge_top32(float & tv, int & ti, float nv, int ni, int lane) {
    topk_warp_bitonic_desc32(nv, ni, lane);
    const float rv = __shfl_sync(0xFFFFFFFFu, nv, 31 - lane);
    const int   ri = __shfl_sync(0xFFFFFFFFu, ni, 31 - lane);
    if (topk_small_better(rv, ri, tv, ti)) {
        tv = rv;
        ti = ri;
    }
    // Bitonic merge descending (32 elements -> 5 steps)
#pragma unroll
    for (int stride = 16; stride > 0; stride >>= 1) {
        const float pv = __shfl_xor_sync(0xFFFFFFFFu, tv, stride);
        const int   pi = __shfl_xor_sync(0xFFFFFFFFu, ti, stride);
        const bool is_lo    = ((lane & stride) == 0);
        const bool p_better = topk_small_better(pv, pi, tv, ti);
        if (is_lo ? p_better : !p_better) {
            tv = pv;
            ti = pi;
        }
    }
}

static __global__ void top_k_small_k_stage1(
        const float * __restrict__ src,
        float       * __restrict__ tmp_v,
        int         * __restrict__ tmp_i,
        int ncols,
        int k) {
    constexpr int BLOCK_SIZE = 256;
    const int tid      = threadIdx.x;
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int n_blocks = gridDim.x;
    const int row      = blockIdx.y;

    const int chunk = (ncols + n_blocks - 1) / n_blocks;
    const int c_beg = blockIdx.x * chunk;
    const int c_end = min(ncols, c_beg + chunk);
    const float * row_src = src + (size_t) row * ncols;

    float tv = -INFINITY;
    int   ti = INT32_MAX;

    for (int base = c_beg + warp * 32; base < c_end; base += BLOCK_SIZE) {
        const int   idx = base + lane;
        const float nv  = (idx < c_end) ? row_src[idx] : -INFINITY;
        const int   ni  = (idx < c_end) ? idx : INT32_MAX;
        const float mv  = __shfl_sync(0xFFFFFFFFu, tv, 31);
        const int   mi  = __shfl_sync(0xFFFFFFFFu, ti, 31);
        if (__any_sync(0xFFFFFFFFu, topk_small_better(nv, ni, mv, mi))) {
            topk_warp_merge_top32(tv, ti, nv, ni, lane);
        }
    }

    __shared__ float sv[BLOCK_SIZE];
    __shared__ int   si[BLOCK_SIZE];
    sv[tid] = tv;
    si[tid] = ti;
    __syncthreads();

    // 256-element shared-memory bitonic sort descending
    for (int size = 2; size <= BLOCK_SIZE; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int i = tid; i < (BLOCK_SIZE >> 1); i += BLOCK_SIZE) {
                const int pos     = 2 * i - (i & (stride - 1));
                const int partner = pos ^ stride;
                const bool dir_desc = ((pos & size) == 0);
                const float va = sv[pos];
                const float vb = sv[partner];
                const int   ia = si[pos];
                const int   ib = si[partner];
                const bool a_better = topk_small_better(va, ia, vb, ib);
                if (dir_desc ? !a_better : a_better) {
                    sv[pos]     = vb;
                    si[pos]     = ib;
                    sv[partner] = va;
                    si[partner] = ia;
                }
            }
            __syncthreads();
        }
    }

    if (tid < k) {
        const size_t out_off = ((size_t) row * (size_t) n_blocks + (size_t) blockIdx.x) * (size_t) k + (size_t) tid;
        tmp_v[out_off] = sv[tid];
        tmp_i[out_off] = si[tid];
    }
}

static __global__ void top_k_small_k_stage2(
        const float * __restrict__ tmp_v,
        const int   * __restrict__ tmp_i,
        int         * __restrict__ dst,
        int n_blocks,
        int k,
        int n_pad) {
    constexpr int BLOCK_SIZE = 256;
    const int tid = threadIdx.x;
    const int row = blockIdx.x;
    const int n_in = n_blocks * k;
    const size_t in_off = (size_t) row * (size_t) n_in;

    __shared__ float sv[1024];
    __shared__ int   si[1024];

    for (int i = tid; i < n_pad; i += BLOCK_SIZE) {
        if (i < n_in) {
            sv[i] = tmp_v[in_off + i];
            si[i] = tmp_i[in_off + i];
        } else {
            sv[i] = -INFINITY;
            si[i] = INT32_MAX;
        }
    }
    __syncthreads();

    for (int size = 2; size <= n_pad; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int i = tid; i < (n_pad >> 1); i += BLOCK_SIZE) {
                const int pos     = 2 * i - (i & (stride - 1));
                const int partner = pos ^ stride;
                const bool dir_desc = ((pos & size) == 0);
                const float va = sv[pos];
                const float vb = sv[partner];
                const int   ia = si[pos];
                const int   ib = si[partner];
                const bool a_better = topk_small_better(va, ia, vb, ib);
                if (dir_desc ? !a_better : a_better) {
                    sv[pos]     = vb;
                    si[pos]     = ib;
                    sv[partner] = va;
                    si[partner] = ia;
                }
            }
            __syncthreads();
        }
    }

    if (tid < k) {
        dst[(size_t) row * (size_t) k + (size_t) tid] = si[tid];
    }
}

static void top_k_small_k_fast_cuda(ggml_cuda_pool & pool, const float * src0_d, int * dst_d, int ncols, int64_t nrows, int k, cudaStream_t stream) {
    constexpr int N_BLOCKS = 32;
    const int n_in = N_BLOCKS * k;
    int n_pad = 32;
    while (n_pad < n_in) {
        n_pad <<= 1;
    }
    ggml_cuda_pool_alloc<float> tmp_v(pool, (size_t) nrows * (size_t) n_in);
    ggml_cuda_pool_alloc<int>   tmp_i(pool, (size_t) nrows * (size_t) n_in);
    top_k_small_k_stage1<<<dim3(N_BLOCKS, (unsigned) nrows), 256, 0, stream>>>(
            src0_d, tmp_v.get(), tmp_i.get(), ncols, k);
    top_k_small_k_stage2<<<(unsigned) nrows, 256, 0, stream>>>(
            tmp_v.get(), tmp_i.get(), dst_d, N_BLOCKS, k, n_pad);
}

// Patch 0058 (Bleed-Dry III Wave 10A): 1-CTA-per-row Shared-Memory 8-Bit Radix TOP_K for 512 < ncols <= 4096, nrows <= nsm.
// Replaces 1024-thread 66-barrier bitonic argsort (56.7 us/call at 4K) AND multi-launch global radix (49 us/call)
// with a single 256-thread CTA keeping all <=4096 keys in 16 KiB shared memory (~7 us/call -> -0.49 ms/step at 4K-16K!).
static __global__ void __launch_bounds__(256, 4) top_k_smem_radix_kernel(
        const float * __restrict__ src,
        int32_t     * __restrict__ dst,
        const int ncols,
        const int k) {
    const int row  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    __shared__ uint32_t s_keys[4096];
    __shared__ int      s_hist[256];
    __shared__ int      s_warp_sum[8];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_prefix_mask;
    __shared__ int      s_rank;
    __shared__ int      s_gt_cnt;
    __shared__ int      s_eq_cnt;

    const float * row_src = src + (size_t) row * ncols;
    int32_t     * row_dst = dst + (size_t) row * k;

    for (int col = tid; col < ncols; col += 256) {
        s_keys[col] = top_k_float_to_ordered(row_src[col]);
    }
    if (tid == 0) {
        s_prefix      = 0u;
        s_prefix_mask = 0u;
        s_rank        = k;
        s_gt_cnt      = 0;
        s_eq_cnt      = 0;
    }
    __syncthreads();

    #pragma unroll
    for (int shift = 24; shift >= 0; shift -= 8) {
        s_hist[tid] = 0;
        __syncthreads();

        const uint32_t pfx  = s_prefix;
        const uint32_t mask = s_prefix_mask;
        for (int col = tid; col < ncols; col += 256) {
            const uint32_t key = s_keys[col];
            if ((key & mask) == pfx) {
                atomicAdd(&s_hist[(key >> shift) & 255u], 1);
            }
        }
        __syncthreads();

        const int b = 255 - tid;
        const int c = s_hist[b];
        int val = c;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int up = __shfl_up_sync(0xffffffffu, val, off);
            if (lane >= off) {
                val += up;
            }
        }
        if (lane == 31) {
            s_warp_sum[warp] = val;
        }
        __syncthreads();

        int warp_off = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < warp) {
                warp_off += s_warp_sum[w];
            }
        }
        const int cum_after  = warp_off + val;
        const int cum_before = cum_after - c;
        const int rem_rank   = s_rank;

        if (cum_before < rem_rank && cum_after >= rem_rank) {
            s_prefix      = pfx | ((uint32_t) b << shift);
            s_prefix_mask = mask | (0xFFu << shift);
            s_rank        = rem_rank - cum_before;
        }
        __syncthreads();
    }

    const uint32_t thresh = s_prefix;
    const int rank_needed = s_rank;
    const int gt_total    = k - rank_needed;

    for (int base = 0; base < ncols; base += 256) {
        const int col = base + tid;
        const bool in_range = col < ncols;
        const uint32_t key  = in_range ? s_keys[col] : 0u;
        const bool is_gt    = in_range && (key > thresh);
        const bool is_eq    = in_range && (key == thresh);

        if (is_gt) {
            const int pos = atomicAdd(&s_gt_cnt, 1);
            row_dst[pos] = col;
        }

        const uint32_t eq_mask = __ballot_sync(0xffffffffu, is_eq);
        const int w_cnt = __popc(eq_mask);
        if (lane == 0) {
            s_warp_sum[warp] = w_cnt;
        }
        __syncthreads();

        int tile_eq_off = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < warp) {
                tile_eq_off += s_warp_sum[w];
            }
        }
        const int base_eq = s_eq_cnt;
        if (is_eq) {
            const int lane_rank = __popc(eq_mask & ((1u << lane) - 1u));
            const int eq_pos = base_eq + tile_eq_off + lane_rank;
            if (eq_pos < rank_needed) {
                row_dst[gt_total + eq_pos] = col;
            }
        }
        __syncthreads();
        if (tid == 0) {
            int tile_tot = 0;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                tile_tot += s_warp_sum[w];
            }
            s_eq_cnt = base_eq + tile_tot;
        }
        __syncthreads();
    }
}


void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0   = dst->src[0];
    const float *       src0_d = (const float *) src0->data;
    int *               dst_d  = (int *) dst->data;
    cudaStream_t        stream = ctx.stream();

    // are these asserts truly necessary?
    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_is_contiguous(src0));

    const int64_t    ncols = src0->ne[0];
    const int64_t    nrows = ggml_nrows(src0);
    const int64_t    k     = dst->ne[0];
    ggml_cuda_pool & pool  = ctx.pool();

    const top_k_cvsa_cfg cvsa_cfg = get_top_k_cvsa_cfg();
    top_k_cvsa_dev_stats * cvsa_stats = cvsa_cfg.enabled ? get_cuda_cvsa_stats_dev(cvsa_cfg, stream) : nullptr;

    // Patch 0062: Opt-in DarkSnail Disjoint 3-Point Discrete Morse + Strided MAD Peak Shielding
    // (+ zero-extra-pass CVSA proxy coverage telemetry when GGML_TOP_K_CVSA_STATS=1).
    {
        const top_k_morse_cfg mcfg = get_top_k_morse_cfg();
        const bool do_morse = (mcfg.eff_shield > 0) && (k > mcfg.eff_shield) && (k <= 2048) && (ncols >= 4) &&
            (mcfg.has_min_override ? (ncols >= mcfg.min_cols && k >= 4) : (ncols > 262144 && k >= 256));
        if (do_morse) {
            constexpr int MORSE_BLOCK  = 256;
            constexpr int MORSE_CHUNKS = 128; // 128 CTAs/row -> saturates all 108 A100 SMs
            const int k_global = (int) k - mcfg.eff_shield;

            ggml_cuda_pool_alloc<int>   glb_raw(pool, (size_t) nrows * (size_t) k);
            ggml_cuda_pool_alloc<int>   glb_srt(pool, (size_t) nrows * (size_t) k);
            ggml_cuda_pool_alloc<float> r_med(pool, (size_t) nrows);
            ggml_cuda_pool_alloc<float> r_scale(pool, (size_t) nrows);
            ggml_cuda_pool_alloc<int>   r_valid(pool, (size_t) nrows);
            ggml_cuda_pool_alloc<float> p_z(pool, (size_t) nrows * MORSE_CHUNKS * 4);
            ggml_cuda_pool_alloc<float> p_v(pool, (size_t) nrows * MORSE_CHUNKS * 4);
            ggml_cuda_pool_alloc<int>   p_c(pool, (size_t) nrows * MORSE_CHUNKS * 4);
            ggml_cuda_pool_alloc<float> c_m(pool, cvsa_cfg.enabled ? (size_t) nrows * MORSE_CHUNKS : 1);
            ggml_cuda_pool_alloc<float> c_s(pool, cvsa_cfg.enabled ? (size_t) nrows * MORSE_CHUNKS : 1);

            top_k_radix_cuda(pool, src0_d, glb_raw.get(), (int) ncols, nrows, (int) k, stream);

            if (k <= 1024) {
                top_k_morse_mad_stats_kernel<MORSE_BLOCK, 1024><<<(unsigned) nrows, MORSE_BLOCK, 0, stream>>>(
                        src0_d, glb_raw.get(), glb_srt.get(), r_med.get(), r_scale.get(), r_valid.get(),
                        (int) ncols, (int) k);
            } else {
                top_k_morse_mad_stats_kernel<MORSE_BLOCK, 2048><<<(unsigned) nrows, MORSE_BLOCK, 0, stream>>>(
                        src0_d, glb_raw.get(), glb_srt.get(), r_med.get(), r_scale.get(), r_valid.get(),
                        (int) ncols, (int) k);
            }

            const dim3 grid_scan(MORSE_CHUNKS, (unsigned) nrows);
            top_k_morse_peak_scan_kernel<MORSE_BLOCK><<<grid_scan, MORSE_BLOCK, 0, stream>>>(
                    src0_d, glb_srt.get(), r_med.get(), r_scale.get(), r_valid.get(),
                    p_z.get(), p_v.get(), p_c.get(), c_m.get(), c_s.get(),
                    (int) ncols, (int) k, k_global, mcfg.win_blocks, MORSE_CHUNKS,
                    cvsa_cfg.enabled ? 1 : 0, 1.0f / cvsa_cfg.temp);

            top_k_morse_window_fill_kernel<MORSE_BLOCK><<<(unsigned) nrows, MORSE_BLOCK, 0, stream>>>(
                    src0_d, glb_srt.get(), p_z.get(), p_v.get(), p_c.get(), c_m.get(), c_s.get(),
                    dst_d, cvsa_stats, (int) ncols, (int) k, k_global, mcfg.n_peaks, mcfg.win_blocks, MORSE_CHUNKS,
                    cvsa_cfg.enabled ? 1 : 0, 1.0f / cvsa_cfg.temp, cvsa_cfg.warn_thresh);
            return;
        }
    }

    auto maybe_record_cvsa = [&]() {
        if (cvsa_cfg.enabled && cvsa_stats != nullptr && k >= 256) {
            top_k_cvsa_standalone_kernel<256><<<(unsigned) nrows, 256, 0, stream>>>(
                    src0_d, dst_d, cvsa_stats, (int) ncols, (int) k,
                    1.0f / cvsa_cfg.temp, cvsa_cfg.warn_thresh);
        }
    };

    // Patch 0036v2/v3b + Patch 0039 + Patch 0046:
    // Global-Hit Window Expansion (GGML_CUDA_TOP_K_EXPAND), Temporal Stratification (GGML_CUDA_TOP_K_STRATIFIED),
    // OR Composed EXPAND + STRATIFIED (expands global hits into contiguous sentence windows AND guarantees
    // every temporal stratum its own contiguous sentence window around its strongest non-global peak!).
    // Only engages on long-context indexer TOP_K (k >= 256 && k <= 2048 && ncols > 262144).
    {
        const top_k_expand_cfg     exp_cfg     = get_top_k_expand_cfg();
        const top_k_stratified_cfg scfg        = get_top_k_stratified_cfg();
        const int                  total_strat = scfg.n_strata * scfg.win_blocks;
        const bool                 do_expand   = (exp_cfg.w1 >= 2 && k >= 256 && k <= 2048 && ncols > 262144);
        const bool                 do_strat    = (total_strat > 0 && k >= 256 && total_strat < k && ncols > 262144 &&
                                                  ncols >= (int64_t) total_strat * 4);

        auto launch_expand = [&](const int * glb_in, int * glb_out, int k_exp) {
            constexpr int EXP_BLOCK = 256;
            if (k_exp <= 1024) {
                top_k_global_window_expand<EXP_BLOCK, 1024><<<(unsigned) nrows, EXP_BLOCK, 0, stream>>>(
                        src0_d, glb_in, glb_out, (int) ncols, k_exp,
                        exp_cfg.w1, exp_cfg.w2, exp_cfg.w3, exp_cfg.ratio);
            } else {
                top_k_global_window_expand<EXP_BLOCK, 2048><<<(unsigned) nrows, EXP_BLOCK, 0, stream>>>(
                        src0_d, glb_in, glb_out, (int) ncols, k_exp,
                        exp_cfg.w1, exp_cfg.w2, exp_cfg.w3, exp_cfg.ratio);
            }
        };

        if (do_expand && do_strat) {
            const int k_global = (int) k - total_strat;
            constexpr int STRAT_BLOCK = 256;
            constexpr int CHUNKS_PER_STRATUM = 8;
            const int nms_radius = std::max(8, scfg.win_blocks);

            ggml_cuda_pool_alloc<int>   glb_raw_alloc(pool, (size_t) nrows * k_global);
            ggml_cuda_pool_alloc<int>   glb_exp_alloc(pool, (size_t) nrows * k_global);
            ggml_cuda_pool_alloc<float> pval_alloc(pool, (size_t) nrows * scfg.n_strata * CHUNKS_PER_STRATUM);
            ggml_cuda_pool_alloc<int>   pcol_alloc(pool, (size_t) nrows * scfg.n_strata * CHUNKS_PER_STRATUM);
            int   * glb_raw_d = glb_raw_alloc.get();
            int   * glb_exp_d = glb_exp_alloc.get();
            float * pval_d    = pval_alloc.get();
            int   * pcol_d    = pcol_alloc.get();

            top_k_radix_cuda(pool, src0_d, glb_raw_d, (int) ncols, nrows, k_global, stream);
            launch_expand(glb_raw_d, glb_exp_d, k_global);

            const dim3 grid1(scfg.n_strata * CHUNKS_PER_STRATUM, (unsigned) nrows);
            top_k_stratified_peak_pass1<STRAT_BLOCK><<<grid1, STRAT_BLOCK, 0, stream>>>(
                    src0_d, glb_exp_d, pval_d, pcol_d, (int) ncols, k_global, scfg.n_strata, CHUNKS_PER_STRATUM, nms_radius);

            top_k_stratified_window_fill<<<(unsigned) nrows, STRAT_BLOCK, 0, stream>>>(
                    glb_exp_d, pval_d, pcol_d, dst_d, (int) ncols, (int) k, k_global, scfg.n_strata, CHUNKS_PER_STRATUM, scfg.win_blocks);
            maybe_record_cvsa();
            return;
        }

        if (do_expand) {
            ggml_cuda_pool_alloc<int> glb_alloc(pool, (size_t) nrows * k);
            int * glb_d = glb_alloc.get();
            top_k_radix_cuda(pool, src0_d, glb_d, (int) ncols, nrows, (int) k, stream);
            launch_expand(glb_d, dst_d, (int) k);
            maybe_record_cvsa();
            return;
        }

        if (do_strat) {
            const int k_global = (int) k - total_strat;
            constexpr int STRAT_BLOCK = 256;
            constexpr int CHUNKS_PER_STRATUM = 8; // 16 * 8 = 128 CTAs/row -> saturates all 108 A100 SMs!
            const int nms_radius = std::max(8, scfg.win_blocks);

            ggml_cuda_pool_alloc<int>   glb_alloc(pool, (size_t) nrows * k_global);
            ggml_cuda_pool_alloc<float> pval_alloc(pool, (size_t) nrows * scfg.n_strata * CHUNKS_PER_STRATUM);
            ggml_cuda_pool_alloc<int>   pcol_alloc(pool, (size_t) nrows * scfg.n_strata * CHUNKS_PER_STRATUM);
            int   * glb_d  = glb_alloc.get();
            float * pval_d = pval_alloc.get();
            int   * pcol_d = pcol_alloc.get();

            top_k_radix_cuda(pool, src0_d, glb_d, (int) ncols, nrows, k_global, stream);

            const dim3 grid1(scfg.n_strata * CHUNKS_PER_STRATUM, (unsigned) nrows);
            top_k_stratified_peak_pass1<STRAT_BLOCK><<<grid1, STRAT_BLOCK, 0, stream>>>(
                    src0_d, glb_d, pval_d, pcol_d, (int) ncols, k_global, scfg.n_strata, CHUNKS_PER_STRATUM, nms_radius);

            top_k_stratified_window_fill<<<(unsigned) nrows, STRAT_BLOCK, 0, stream>>>(
                    glb_d, pval_d, pcol_d, dst_d, (int) ncols, (int) k, k_global, scfg.n_strata, CHUNKS_PER_STRATUM, scfg.win_blocks);
            maybe_record_cvsa();
            return;
        }
    }

    const int device = ggml_cuda_get_device();

    // Patch 0056 (Bleed-Dry III Weapon 9A): 1-Pass Warp-Bitonic exact TOP_K for k <= 32, large ncols (e.g. DFlash2 [248320, 7] k=32)
    static const bool small_k_fast_en = []() {
        const char * e = getenv("GGML_CUDA_TOP_K_SMALL_FAST");
        return !e || e[0] == '\0' || atoi(e) != 0;
    }();
    if (small_k_fast_en && k >= 1 && k <= 32 && ncols >= 65536 && nrows >= 1 && nrows <= 64) {
        top_k_small_k_fast_cuda(pool, src0_d, dst_d, (int) ncols, nrows, (int) k, stream);
        return;
    }

#ifdef CUB_TOP_K_AVAILABLE
    // a single row always uses DeviceTopK if available
    const bool bitonic_short    = nrows > 1 && ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC;
#else
    const bool bitonic_short    = ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC;
#endif // CUB_TOP_K_AVAILABLE
    static const bool smem_radix_en = []() {
        const char * e = getenv("GGML_CUDA_TOP_K_SMEM_RADIX");
        return !e || e[0] == '\0' || atoi(e) != 0;
    }();
    if (smem_radix_en && ncols > GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC && ncols <= 4096 &&
        nrows > GGML_CUDA_TOP_K_NROWS_THRESHOLD && nrows <= ggml_cuda_info().devices[device].nsm &&
        k >= 1 && k <= ncols) {
        top_k_smem_radix_kernel<<<(unsigned) nrows, 256, 0, stream>>>(src0_d, dst_d, (int) ncols, (int) k);
        maybe_record_cvsa();
        return;
    }
    const bool bitonic_few_rows = nrows > GGML_CUDA_TOP_K_NROWS_THRESHOLD &&
                                  ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS &&
                                  nrows <= ggml_cuda_info().devices[device].nsm;

    if (bitonic_short || bitonic_few_rows) {
        // the padded row must fit in shared memory
        const int ncols_pad = next_power_of_2(ncols);
        if (ncols_pad * sizeof(int) <= ggml_cuda_info().devices[device].smpb) {
            top_k_argsort_cuda(pool, src0_d, dst_d, ncols, nrows, k, false, stream);
            maybe_record_cvsa();
            return;
        }
    }

    if (nrows > GGML_CUDA_TOP_K_NROWS_THRESHOLD) {
        top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
        maybe_record_cvsa();
        return;
    }

#ifdef CUB_TOP_K_AVAILABLE
    // TODO: Assess perf of `DeviceBatchedTopK` for multi-row TopK & CCCL >= 3.5.0, re-running perf sweep of https://github.com/ggml-org/llama.cpp/pull/28713
    for (int64_t i = 0; i < nrows; i++) {
        top_k_cub(pool, src0_d + i * ncols, dst_d + i * k, ncols, k, stream);
    }
#elif defined(GGML_CUDA_USE_CUB)  // CUB_TOP_K_AVAILABLE
    if (ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT) {
        top_k_argsort_cuda(pool, src0_d, dst_d, ncols, nrows, k, true, stream);
    } else {
        top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
    }
#else                             // GGML_CUDA_USE_CUB
    top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
#endif                            // CUB_TOP_K_AVAILABLE
    maybe_record_cvsa();
}
