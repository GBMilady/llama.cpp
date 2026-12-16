#include "common.h"

constant bool FC_topk_moe_with_norm [[function_constant(FC_TOPK_MOE + 0)]];
constant int  FC_topk_moe_n_expert  [[function_constant(FC_TOPK_MOE + 1)]];
constant int  FC_topk_moe_top_k     [[function_constant(FC_TOPK_MOE + 2)]];
constant int  FC_topk_moe_gating    [[function_constant(FC_TOPK_MOE + 3)]];
constant bool FC_topk_moe_pbias     [[function_constant(FC_TOPK_MOE + 4)]];

constant int  FC_moe_reduce_n_expert_used [[function_constant(FC_MOE_REDUCE + 0)]];

// bitonic sort implementation following the CUDA kernels as reference
typedef void (argsort_t)(
        constant   ggml_metal_kargs_argsort & args,
        device   const char * src0,
        device      int32_t * dst,
        threadgroup int32_t * shmem_i32 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]);

template<ggml_sort_order order>
kernel void kernel_argsort_f32_i32(
        constant   ggml_metal_kargs_argsort & args,
        device   const char * src0,
        device      int32_t * dst,
        threadgroup int32_t * shmem_i32 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    // bitonic sort
    const int col = tpitg[0];
    const int ib  = tgpig[0] / args.ne01;

    const int i00 = ib*ntg.x;
    const int i01 = tgpig[0] % args.ne01;
    const int i02 = tgpig[1];
    const int i03 = tgpig[2];

    device const float * src0_row = (device const float *) (src0 + args.nb01*i01 + args.nb02*i02 + args.nb03*i03);

    // initialize indices
    shmem_i32[col] = i00 + col;

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int k = 2; k <= ntg.x; k *= 2) {
        for (int j = k / 2; j > 0; j /= 2) {
            int ixj = col ^ j;
            if (ixj > col) {
                if ((col & k) == 0) {
                    if (shmem_i32[col] >= args.ne00 ||
                       (shmem_i32[ixj] <  args.ne00 && (order == GGML_SORT_ORDER_ASC ?
                            src0_row[shmem_i32[col]] > src0_row[shmem_i32[ixj]] :
                            src0_row[shmem_i32[col]] < src0_row[shmem_i32[ixj]]))
                    ) {
                        SWAP(shmem_i32[col], shmem_i32[ixj]);
                    }
                } else {
                    if (shmem_i32[ixj] >= args.ne00 ||
                       (shmem_i32[col] <  args.ne00 && (order == GGML_SORT_ORDER_ASC ?
                            src0_row[shmem_i32[col]] < src0_row[shmem_i32[ixj]] :
                            src0_row[shmem_i32[col]] > src0_row[shmem_i32[ixj]]))
                    ) {
                        SWAP(shmem_i32[col], shmem_i32[ixj]);
                    }
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const int64_t i0 = ib*args.top_k;

    // copy the result to dst without the padding
    if (i0 + col < args.ne0 && col < args.top_k) {
        dst += i0 + args.ne0*i01 + args.ne0*args.ne1*i02 + args.ne0*args.ne1*args.ne2*i03;

        dst[col] = shmem_i32[col];
    }
}

template [[host_name("kernel_argsort_f32_i32_asc")]]  kernel argsort_t kernel_argsort_f32_i32<GGML_SORT_ORDER_ASC>;
template [[host_name("kernel_argsort_f32_i32_desc")]] kernel argsort_t kernel_argsort_f32_i32<GGML_SORT_ORDER_DESC>;

typedef void (argsort_merge_t)(
        constant   ggml_metal_kargs_argsort_merge & args,
        device const char    * src0,
        device const int32_t * tmp,
        device       int32_t * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]);

template<ggml_sort_order order>
kernel void kernel_argsort_merge_f32_i32(
        constant   ggml_metal_kargs_argsort_merge & args,
        device const char    * src0,
        device const int32_t * tmp,
        device       int32_t * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {

    const int im  = tgpig[0] / args.ne01;
    const int i01 = tgpig[0] % args.ne01;
    const int i02 = tgpig[1];
    const int i03 = tgpig[2];

    const int start = im * (2 * args.len);

    const int len0 = MIN(args.len, MAX(0, args.ne0 - (int)(start)));
    const int len1 = MIN(args.len, MAX(0, args.ne0 - (int)(start + args.len)));

    const int total = len0 + len1;

    device const int32_t * tmp0 = tmp + start
        + i01*args.ne0
        + i02*args.ne0*args.ne01
        + i03*args.ne0*args.ne01*args.ne02;

    device const int32_t * tmp1 = tmp0 + args.len;

    dst += start
        + i01*args.top_k
        + i02*args.top_k*args.ne01
        + i03*args.top_k*args.ne01*args.ne02;

    device const float * src0_row = (device const float *)(src0
        + args.nb01*i01
        + args.nb02*i02
        + args.nb03*i03);

    if (total == 0) {
        return;
    }

    const int chunk = (total + ntg.x - 1) / ntg.x;

    const int k0 = tpitg.x * chunk;
    const int k1 = MIN(MIN(k0 + chunk, total), args.top_k);

    if (k0 >= args.top_k) {
        return;
    }

    if (k0 >= total) {
        return;
    }

    int low  = k0 > len1 ? k0 - len1 : 0;
    int high = MIN(k0, len0);

    // binary-search partition (i, j) such that i + j = k
    while (low < high) {
        const int mid = (low + high) >> 1;

        const int32_t idx0 = tmp0[mid];
        const int32_t idx1 = tmp1[k0 - mid - 1];

        const float val0 = src0_row[idx0];
        const float val1 = src0_row[idx1];

        bool take_left;
        if (order == GGML_SORT_ORDER_ASC) {
            take_left = (val0 <= val1);
        } else {
            take_left = (val0 >= val1);
        }

        if (take_left) {
            low = mid + 1;
        } else {
            high = mid;
        }
    }

    int i = low;
    int j = k0 - i;

    // keep the merge fronts into registers
    int32_t idx0 = 0;
    float   val0 = 0.0f;
    if (i < len0) {
        idx0 = tmp0[i];
        val0 = src0_row[idx0];
    }

    int32_t idx1 = 0;
    float   val1 = 0.0f;
    if (j < len1) {
        idx1 = tmp1[j];
        val1 = src0_row[idx1];
    }

    for (int k = k0; k < k1; ++k) {
        int32_t out_idx;

        if (i >= len0) {
            while (k < k1) {
                dst[k++] = tmp1[j++];
            }
            break;
        } else if (j >= len1) {
            while (k < k1) {
                dst[k++] = tmp0[i++];
            }
            break;
        } else {
            bool take_left;

            if (order == GGML_SORT_ORDER_ASC) {
                take_left = (val0 <= val1);
            } else {
                take_left = (val0 >= val1);
            }

            if (take_left) {
                out_idx = idx0;
                ++i;
                if (i < len0) {
                    idx0 = tmp0[i];
                    val0 = src0_row[idx0];
                }
            } else {
                out_idx = idx1;
                ++j;
                if (j < len1) {
                    idx1 = tmp1[j];
                    val1 = src0_row[idx1];
                }
            }
        }

        dst[k] = out_idx;
    }
}

template [[host_name("kernel_argsort_merge_f32_i32_asc")]]  kernel argsort_merge_t kernel_argsort_merge_f32_i32<GGML_SORT_ORDER_ASC>;
template [[host_name("kernel_argsort_merge_f32_i32_desc")]] kernel argsort_merge_t kernel_argsort_merge_f32_i32<GGML_SORT_ORDER_DESC>;

static inline uint ggml_top_k_f2ui(float x) {
    uint y = as_type<uint>(x);
    if ((y & 0x80000000u) != 0u) {
        y ^= 0xFFFFFFFFu; // negative floats: flip all bits
    } else {
        y |= 0x80000000u; // positive floats: set the sign bit
    }
    return y;
}

kernel void kernel_top_k_f32_i32(
        constant   ggml_metal_kargs_top_k & args,
        device   const char * src0,
        device      int32_t * dst,
        threadgroup atomic_uint * histo     [[threadgroup(0)]],
        threadgroup        uint * sh_bucket [[threadgroup(1)]],
        threadgroup        uint * sh_above  [[threadgroup(2)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {

    const uint ncols = args.ne00;
    const uint top_k = args.top_k;
    const uint i01   = tgpig[0];
    const uint i02   = tgpig[1];
    const uint i03   = tgpig[2];

    device const float * src0_row = (device const float *) (src0 + args.nb01*i01 + args.nb02*i02 + args.nb03*i03);

    device int32_t * dst_row = dst + top_k*(i01 + args.ne01*i02 + args.ne01*args.ne02*i03);

    const uint tid = tpitg.x;
    const uint ntg_x = ntg.x;

    uint prefix  = 0;     // fixed high bits of the threshold key
    uint desired = top_k; // count still needed from the candidate range

    for (int shift = 24; shift >= 0; shift -= 8) {
        for (uint i = tid; i < 256; i += ntg_x) {
            atomic_store_explicit(&histo[i], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint hi_mask   = (shift + 8 >= 32) ? 0u : (0xFFFFFFFFu << uint(shift + 8));
        const uint prefix_hi = prefix & hi_mask;

        for (uint i = tid; i < ncols; i += ntg_x) {
            const uint key = ggml_top_k_f2ui(src0_row[i]);
            if ((key & hi_mask) == prefix_hi) {
                atomic_fetch_add_explicit(&histo[(key >> uint(shift)) & 0xFFu], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // top-down scan for the bucket holding the k-th value: each lane of the first
        // simdgroup sums 8 bins, the lane whose range reaches desired scans its own bins
        if (tid < 32) {
            const uint top = 255 - 8*tid;

            uint c[8];
            uint sum = 0;
            for (uint j = 0; j < 8; ++j) {
                c[j] = atomic_load_explicit(&histo[top - j], memory_order_relaxed);
                sum += c[j];
            }
            uint acc = simd_prefix_exclusive_sum(sum);

            const simd_vote::vote_t hit = simd_vote::vote_t(simd_ballot(acc + sum >= desired));
            if (tid == (uint) ctz(hit)) {
                uint b = top;
                for (uint j = 0; j < 8; ++j) {
                    if (acc + c[j] >= desired) {
                        b = top - j;
                        break;
                    }
                    acc += c[j];
                }
                *sh_bucket = b;
                *sh_above  = acc;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        prefix  |= *sh_bucket << uint(shift);
        desired -= *sh_above;

        // ensure every thread has consumed sh_bucket/sh_above before the next pass
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // deterministic compaction: rank the kept elements by column order, so the
    // result does not depend on the thread scheduling
    const uint threshold = prefix;

    // each warp scans a contiguous chunk of the row, and the lanes of the warp
    // interleave within the chunk with stride 32 to keep the accesses coalesced
    const uint lane  = tid & 31u;
    const uint wg    = tid >> 5u;
    const uint nw    = ntg_x >> 5u;
    const uint wlo   = wg*((ncols + nw - 1) / nw);
    const uint whi   = MIN(wlo + (ncols + nw - 1) / nw, ncols);
    const uint wlen  = wlo < whi ? whi - wlo : 0;
    const uint nstep = (wlen + 31) >> 5;

    uint ca = 0; // elements above the threshold in this lane's substream
    uint ct = 0; // elements tied with the threshold in this lane's substream
    for (uint i = wlo + lane; i < whi; i += 32u) {
        const uint key = ggml_top_k_f2ui(src0_row[i]);
        ca += (key >  threshold) ? 1u : 0u;
        ct += (key == threshold) ? 1u : 0u;
    }

    // per-warp totals into the now unused histogram, so that the first warp can
    // compute the exclusive base of each warp with a scan across its lanes
    const uint wca = simd_sum(ca);
    const uint wct = simd_sum(ct);
    if (lane == 0) {
        atomic_store_explicit(&histo[wg],      wca, memory_order_relaxed);
        atomic_store_explicit(&histo[32 + wg], wct, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 32) {
        const bool valid = tid < nw;
        const uint sa = valid ? atomic_load_explicit(&histo[tid],      memory_order_relaxed) : 0u;
        const uint st = valid ? atomic_load_explicit(&histo[32 + tid], memory_order_relaxed) : 0u;
        const uint ea = simd_prefix_exclusive_sum(sa);
        const uint et = simd_prefix_exclusive_sum(st);
        if (valid) {
            atomic_store_explicit(&histo[tid],      ea, memory_order_relaxed);
            atomic_store_explicit(&histo[32 + tid], et, memory_order_relaxed);
        }
        const uint ta = simd_sum(sa);
        const uint tt = simd_sum(st);
        if (tid == 0) {
            *sh_bucket = ta; // total above the threshold
            *sh_above  = tt; // total tied with the threshold
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint above_total = *sh_bucket;
    const uint tie_total   = *sh_above;
    const uint base_wa = atomic_load_explicit(&histo[wg],      memory_order_relaxed);
    const uint base_wt = above_total + atomic_load_explicit(&histo[32 + wg], memory_order_relaxed);

    // the lanes write their kept elements at lane-major ranks, which does not
    // depend on the thread scheduling. with more tied candidates than remaining
    // slots, the ties are instead ranked in column order with a per-step
    // cross-lane scan, so that the lowest tied indices are the ones kept
    const uint excl_a = simd_prefix_exclusive_sum(ca);
    const uint excl_t = simd_prefix_exclusive_sum(ct);

    if (tie_total <= top_k - above_total) {
        uint na = 0;
        uint nt = 0;
        for (uint i = wlo + lane; i < whi; i += 32u) {
            const uint key = ggml_top_k_f2ui(src0_row[i]);
            if (key > threshold) {
                dst_row[base_wa + excl_a + na] = (int32_t) i;
                ++na;
            } else if (key == threshold) {
                dst_row[base_wt + excl_t + nt] = (int32_t) i;
                ++nt;
            }
        }
    } else {
        uint na = 0;
        for (uint i = wlo + lane; i < whi; i += 32u) {
            if (ggml_top_k_f2ui(src0_row[i]) > threshold) {
                dst_row[base_wa + excl_a + na] = (int32_t) i;
                ++na;
            }
        }

        uint tt = 0; // tied elements in the earlier steps of this warp
        for (uint s = 0; s < nstep; ++s) {
            const uint i   = wlo + 32u*s + lane;
            const bool ok  = i < whi;
            const bool t   = ok && ggml_top_k_f2ui(src0_row[i]) == threshold;
            const uint pos = base_wt + tt + simd_prefix_exclusive_sum((uint) t);
            if (t && pos < top_k) {
                dst_row[pos] = (int32_t) i;
            }
            tt += simd_sum((uint) t);
        }
    }
}

// fused SOFT_MAX or sqrt(softplus) + top-k + GET_ROWS (+ optional norm/scale) for MoE routing.
// One SIMDgroup handles one token row; n_expert is limited to 1024 by the host.
kernel void kernel_topk_moe_f32(
        constant   ggml_metal_kargs_topk_moe & args,
        device const char * src0,
        device       float * weights,
        device      int32_t * ids,
        device const float * probs_bias,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]]) {
    const int row = (int) tgpig.x;
    if (row >= args.ne01) {
        return;
    }

    const int n_expert   = FC_topk_moe_n_expert;
    const int top_k      = FC_topk_moe_top_k;
    const int lane       = (int) tiisg;
    const int n_per_lane = (n_expert + 31) / 32;

    device const float * logits_row = (device const float *) (src0 + row * args.nb01);
    device       float * weights_row = weights + row * top_k;
    device      int32_t * ids_row   = ids + row * (args.nb1_ids / sizeof(int32_t));

    float wt[32];
    float output_weights[32];
    FOR_UNROLL (int i = 0; i < 32; ++i) {
        wt[i]            = -INFINITY;
        output_weights[i] = 0.0f;
    }

    for (int i = lane; i < n_expert; i += 32) {
        const float v = logits_row[i];
        wt[i / 32] = isnan(v) ? -FLT_MAX : v;
    }

    if (FC_topk_moe_gating == 1) {
        FOR_UNROLL (int i = 0; i < n_per_lane; ++i) {
            const float v = wt[i];
            wt[i] = sqrt(v > 20.0f ? v : log(1.0f + exp(v)));
        }
    } else if (FC_topk_moe_gating == 2) {
        FOR_UNROLL (int i = 0; i < n_per_lane; ++i) {
            wt[i] = 1.0f / (1.0f + exp(-wt[i]));
        }
    } else {
        // softmax over the expert logits
        float max_val = -INFINITY;
        FOR_UNROLL (int i = 0; i < n_per_lane; ++i) {
            max_val = max(max_val, wt[i]);
        }
        max_val = simd_max(max_val);

        float sum_val = 0.0f;
        FOR_UNROLL (int i = 0; i < n_per_lane; ++i) {
            wt[i] = exp(wt[i] - max_val);
            sum_val += wt[i];
        }
        sum_val = simd_sum(sum_val);

        const float inv_sum = 1.0f / sum_val;
        FOR_UNROLL (int i = 0; i < n_per_lane; ++i) {
            wt[i] *= inv_sum;
        }
    }

    // the ranking keys add the selection bias, the output weights stay unbiased
    float sel[32];
    if (FC_topk_moe_pbias) {
        FOR_UNROLL (int i = 0; i < n_per_lane; ++i) {
            const int expert = lane + i * 32;
            sel[i] = expert < n_expert ? wt[i] + probs_bias[expert] : -INFINITY;
        }
    }

    float wt_sum = 0.0f;

    for (int k = 0; k < top_k; ++k) {
        float best_val  = -INFINITY;
        float best_key  = -INFINITY;
        int   best_expert = -1;

        FOR_UNROLL (int i = 0; i < n_per_lane; ++i) {
            const int   expert = lane + i * 32;
            const float key    = FC_topk_moe_pbias ? sel[i] : wt[i];
            if (expert < n_expert && (key > best_key || (key == best_key && expert < best_expert))) {
                best_val    = wt[i];
                best_key    = key;
                best_expert = expert;
            }
        }

        FOR_UNROLL (int mask = 16; mask > 0; mask >>= 1) {
            const float val    = simd_shuffle_xor(best_val, mask);
            const float key    = simd_shuffle_xor(best_key, mask);
            const int   expert = simd_shuffle_xor(best_expert, mask);
            if (key > best_key || (key == best_key && expert < best_expert)) {
                best_val    = val;
                best_key    = key;
                best_expert = expert;
            }
        }

        if ((best_expert & 31) == lane) {
            wt[best_expert / 32] = -INFINITY;
            if (FC_topk_moe_pbias) {
                sel[best_expert / 32] = -INFINITY;
            }
        }

        if ((k & 31) == lane) {
            output_weights[k / 32] = best_val;
        }

        if ((best_expert & 31) == lane) {
            ids_row[k] = best_expert;
            if (FC_topk_moe_with_norm) {
                wt_sum += best_val;
            }
        }
    }

    if (FC_topk_moe_with_norm) {
        wt_sum = simd_sum(wt_sum);
        wt_sum = max(wt_sum, args.clamp) + args.bias;
        const float inv = 1.0f / wt_sum;
        FOR_UNROLL (int i = 0; i < n_per_lane; ++i) {
            output_weights[i] *= inv;
        }
    }

    FOR_UNROLL (int i = 0; i < n_per_lane; ++i) {
        const int idx = i * 32 + lane;
        if (idx < top_k) {
            weights_row[idx] = output_weights[i] * args.scale;
        }
    }
}

// fused MoE expert weighting + reduction: weighted = sum(experts[e] * weights[e]).
// The host guarantees all tensors are contiguous F32.
kernel void kernel_moe_reduce_f32(
        constant   ggml_metal_kargs_moe_reduce & args,
        device const float * experts,
        device const float * weights,
        device       float * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int64_t token = tgpig.x;
    const int64_t col   = (int64_t) tgpig.y * ntg.x + tpitg.x;
    if (token >= args.ne02 || col >= args.ne00) {
        return;
    }

    const int n_expert_used = FC_moe_reduce_n_expert_used;

    const int64_t base = token * (int64_t) n_expert_used * args.ne00 + col;
    float sum = 0.0f;
    FOR_UNROLL (int e = 0; e < n_expert_used; ++e) {
        sum += experts[base + e * args.ne00] * weights[token * n_expert_used + e];
    }
    dst[token * args.ne00 + col] = sum;
}

// Helper: insert candidate (ck, ci) across 32 lanes into distributed-register sorted top-K (K <= 32).
// Lanes 0..K-1 hold descending (kv, -ki); lanes K..31 hold (0u, 0x7FFFFFFF).
static inline void ggml_top_k_simd_batch_insert(
        const uint  K,
        const uint  lane,
        const uint  ck,
        const int   ci,
        const bool  inb,
        thread uint & kv,
        thread int  & ki,
        thread uint & thresh_k,
        thread int  & thresh_i) {
    const bool hit = inb && ((ck > thresh_k) || (ck == thresh_k && ci < thresh_i));
    uint mask = uint(simd_vote::vote_t(simd_ballot(hit)));
    while (mask != 0u) {
        const uint src_lane = (uint) ctz(mask);
        mask &= mask - 1u;
        const uint ins_k = simd_broadcast(ck, src_lane);
        const int  ins_i = simd_broadcast(ci, src_lane);
        if ((ins_k > thresh_k) || (ins_k == thresh_k && ins_i < thresh_i)) {
            const bool beat = (lane < K) && ((ins_k > kv) || (ins_k == kv && ins_i < ki));
            const uint beat_mask = uint(simd_vote::vote_t(simd_ballot(beat)));
            const uint pos = (uint) ctz(beat_mask);
            const uint prev_k = simd_shuffle_up(kv, 1);
            const int  prev_i = simd_shuffle_up(ki, 1);
            if (lane == pos) {
                kv = ins_k;
                ki = ins_i;
            } else if (lane > pos && lane < K) {
                kv = prev_k;
                ki = prev_i;
            }
            thresh_k = simd_broadcast(kv, K - 1);
            thresh_i = simd_broadcast(ki, K - 1);
        }
    }
}

// 2-stage parallel partial top-K (Stage 1): n_tiles threadgroups per row, 1 single DRAM pass!
// Each simdgroup (8 per TG = 256 threads) maintains its local top-K in distributed registers,
// then simdgroup 0 merges the 8 simdgroups and writes tile's top-K indices to tmp.
kernel void kernel_top_k_part1_f32_i32(
        constant ggml_metal_kargs_top_k_part & args,
        device const char * src0,
        device    int32_t * tmp,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort nsg   [[simdgroups_per_threadgroup]]) {
    const uint ncols   = (uint) args.ne00;
    const uint K       = (uint) args.top_k;
    const uint n_tiles = (uint) args.n_tiles;
    const uint tile_id = tgpig.x % n_tiles;
    const uint i01     = tgpig.x / n_tiles;
    const uint i02     = tgpig.y;
    const uint i03     = tgpig.z;

    device const float * src0_row = (device const float *) (src0 + args.nb01*i01 + args.nb02*i02 + args.nb03*i03);

    const uint tile_len = (ncols + n_tiles - 1u) / n_tiles;
    const uint t_lo     = tile_id * tile_len;
    const uint t_hi     = min(t_lo + tile_len, ncols);

    const uint sg_len   = ((t_hi > t_lo ? (t_hi - t_lo) : 0u) + nsg - 1u) / nsg;
    const uint sg_lo    = min(t_lo + (uint) sgitg * sg_len, t_hi);
    const uint sg_hi    = min(sg_lo + sg_len, t_hi);

    uint kv = 0u;
    int  ki = 0x7FFFFFFF;
    uint thresh_k = 0u;
    int  thresh_i = 0x7FFFFFFF;

    // Patch 0058: Coalesced 128-bit float4 scan with simd_any fast-skip (skips >99.5% of chunks in registers!)
    const bool aligned4 = (((uint64_t) (uintptr_t) src0_row) & 15u) == 0u;
    uint cur = sg_lo;
    if (aligned4 && sg_hi - sg_lo >= 160u) {
        const uint head_end = min((sg_lo + 3u) & ~3u, sg_hi);
        if (head_end > cur) {
            const uint col = cur + tiisg;
            const bool inb = col < head_end;
            const uint ck  = inb ? ggml_top_k_f2ui(src0_row[col]) : 0u;
            const int  ci  = inb ? (int) col : 0x7FFFFFFF;
            ggml_top_k_simd_batch_insert(K, tiisg, ck, ci, inb, kv, ki, thresh_k, thresh_i);
            cur = head_end;
        }
        const uint vec_end = cur + ((sg_hi - cur) & ~127u);
        for (; cur < vec_end; cur += 128u) {
            const uint col4 = cur + (uint) tiisg * 4u;
            const float4 v  = *(device const float4 *) (src0_row + col4);
            const uint k0   = ggml_top_k_f2ui(v.x);
            const uint k1   = ggml_top_k_f2ui(v.y);
            const uint k2   = ggml_top_k_f2ui(v.z);
            const uint k3   = ggml_top_k_f2ui(v.w);
            const uint kmax = max(max(k0, k1), max(k2, k3));
            if (simd_any(kmax >= thresh_k)) {
                ggml_top_k_simd_batch_insert(K, tiisg, k0, (int) (col4 + 0u), true, kv, ki, thresh_k, thresh_i);
                ggml_top_k_simd_batch_insert(K, tiisg, k1, (int) (col4 + 1u), true, kv, ki, thresh_k, thresh_i);
                ggml_top_k_simd_batch_insert(K, tiisg, k2, (int) (col4 + 2u), true, kv, ki, thresh_k, thresh_i);
                ggml_top_k_simd_batch_insert(K, tiisg, k3, (int) (col4 + 3u), true, kv, ki, thresh_k, thresh_i);
            }
        }
    }
    for (uint base = cur; base < sg_hi; base += 32u) {
        const uint col = base + tiisg;
        const bool inb = col < sg_hi;
        const uint ck  = inb ? ggml_top_k_f2ui(src0_row[col]) : 0u;
        const int  ci  = inb ? (int) col : 0x7FFFFFFF;
        ggml_top_k_simd_batch_insert(K, tiisg, ck, ci, inb, kv, ki, thresh_k, thresh_i);
    }

    threadgroup uint sh_k[8 * 32];
    threadgroup int  sh_i[8 * 32];

    sh_k[sgitg * 32 + tiisg] = kv;
    sh_i[sgitg * 32 + tiisg] = ki;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0) {
        for (ushort sg = 1; sg < nsg; ++sg) {
            const uint ck  = sh_k[sg * 32 + tiisg];
            const int  ci  = sh_i[sg * 32 + tiisg];
            const bool inb = (tiisg < K) && (ci != 0x7FFFFFFF);
            ggml_top_k_simd_batch_insert(K, tiisg, ck, ci, inb, kv, ki, thresh_k, thresh_i);
        }
        if (tiisg < K) {
            const uint64_t row_idx = (uint64_t) i01 + (uint64_t) args.ne01 * (i02 + (uint64_t) args.ne02 * i03);
            tmp[(row_idx * n_tiles + tile_id) * K + tiisg] = ki;
        }
    }
}

// 2-stage parallel partial top-K (Stage 2): 1 simdgroup per row merges n_tiles * K candidates.
kernel void kernel_top_k_part2_f32_i32(
        constant ggml_metal_kargs_top_k_part & args,
        device const char    * src0,
        device const int32_t * tmp,
        device       int32_t * dst,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint ncols   = (uint) args.ne00;
    const uint K       = (uint) args.top_k;
    const uint n_tiles = (uint) args.n_tiles;
    const uint i01     = tgpig.x;
    const uint i02     = tgpig.y;
    const uint i03     = tgpig.z;

    device const float * src0_row = (device const float *) (src0 + args.nb01*i01 + args.nb02*i02 + args.nb03*i03);
    const uint64_t row_idx = (uint64_t) i01 + (uint64_t) args.ne01 * (i02 + (uint64_t) args.ne02 * i03);
    device const int32_t * tmp_row = tmp + row_idx * n_tiles * K;
    device       int32_t * dst_row = dst + row_idx * K;

    const uint total = n_tiles * K;
    uint kv = 0u;
    int  ki = 0x7FFFFFFF;
    uint thresh_k = 0u;
    int  thresh_i = 0x7FFFFFFF;

    for (uint base = 0; base < total; base += 32u) {
        const uint p   = base + tiisg;
        const int  ci  = (p < total) ? tmp_row[p] : 0x7FFFFFFF;
        const bool inb = (ci >= 0 && (uint) ci < ncols);
        const uint ck  = inb ? ggml_top_k_f2ui(src0_row[ci]) : 0u;
        ggml_top_k_simd_batch_insert(K, tiisg, ck, ci, inb, kv, ki, thresh_k, thresh_i);
    }

    if (tiisg < K) {
        dst_row[tiisg] = ki;
    }
}

// =================================================================================================
// Vectorized float4 11/11/10-bit Radix-Select TOP_K:
//   - nrows >= 16 (prefill): single-TG per row (1 dispatch, 0 global scratch, 4 float4 passes!)
//   - nrows <  16 (decode / DFlash2): 32-TG/row parallel radix with float4 h0/h1/h2 (zero global
//     atomics in h2) + single float4 warp-atomic gather (eliminates count + tile_scan + double-read write!)
// Per-row scratch layout for multi-TG path (STRIDE_U32 = 36928 = 144.25 KiB/row, <= 15 rows -> <2.2 MB):
//   [0     .. 2047]  : hist0[2048]         (bits 31..21)
//   [2048  .. 4095]  : hist1[2048]         (bits 20..10)
//   [4096  .. 36863] : tile_h2[32][1024]   (per-tile bits 9..0, written directly without atomics)
//   [36864 .. 36895] : tile_tie_excl[32]   (exclusive prefix of threshold ties per tile)
//   [36896 .. 36903] : state[8] = { prefix0, rem0, prefix1, rem1, threshold, rank, tie_total, gt_cnt }
// =================================================================================================

constant uint PRADIX_STRIDE_U32  = 36928u;
constant uint PRADIX_OFF_HIST0   = 0u;
constant uint PRADIX_OFF_HIST1   = 2048u;
constant uint PRADIX_OFF_TILE_H2 = 4096u;
constant uint PRADIX_OFF_TILE_T  = 36864u;
constant uint PRADIX_OFF_STATE   = 36896u;

kernel void kernel_top_k_pradix_zero(
        constant ggml_metal_kargs_top_k_pradix & args,
        device uint * tmp,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tid   [[thread_index_in_threadgroup]]) {
    const uint64_t row_idx = (uint64_t) tgpig.x + (uint64_t) args.ne01 * (tgpig.y + (uint64_t) args.ne02 * tgpig.z);
    device uint * row_tmp = tmp + row_idx * PRADIX_STRIDE_U32;
    // Only zero hist0 + hist1 (4096 u32) and state (12 u32); tile_h2 is overwritten directly by h2 or cand_buf!
    for (uint i = tid; i < 4096u; i += 256u) {
        row_tmp[i] = 0u;
    }
    if (tid < 12u) {
        row_tmp[PRADIX_OFF_STATE + tid] = 0u;
    }
}

kernel void kernel_top_k_pradix_h0(
        constant ggml_metal_kargs_top_k_pradix & args,
        device const char * src0,
        device atomic_uint * tmp,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tid   [[thread_index_in_threadgroup]]) {
    const uint ncols   = (uint) args.ne00;
    const uint n_tiles = (uint) args.n_tiles;
    const uint tile_id = tgpig.x % n_tiles;
    const uint i01     = tgpig.x / n_tiles;
    const uint i02     = tgpig.y;
    const uint i03     = tgpig.z;

    device const float * src0_row = (device const float *) (src0 + args.nb01*i01 + args.nb02*i02 + args.nb03*i03);
    const uint64_t row_idx = (uint64_t) i01 + (uint64_t) args.ne01 * (i02 + (uint64_t) args.ne02 * i03);
    device atomic_uint * hist0 = tmp + row_idx * PRADIX_STRIDE_U32 + PRADIX_OFF_HIST0;

    const uint tile_len = (ncols + n_tiles - 1u) / n_tiles;
    const uint t_lo     = tile_id * tile_len;
    const uint t_hi     = min(t_lo + tile_len, ncols);

    threadgroup atomic_uint sh[2048];
    for (uint b = tid; b < 2048u; b += 256u) {
        atomic_store_explicit(&sh[b], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (t_lo < t_hi) {
        const uint mis   = ((uint) (((uintptr_t) (src0_row + t_lo)) & 15u)) >> 2u;
        const uint head  = min(t_hi, t_lo + ((4u - mis) & 3u));
        const uint body4 = (t_hi - head) >> 2u;
        const uint tail0 = head + (body4 << 2u);

        for (uint i = t_lo + tid; i < head; i += 256u) {
            atomic_fetch_add_explicit(&sh[ggml_top_k_f2ui(src0_row[i]) >> 21u], 1u, memory_order_relaxed);
        }
        device const float4 * src4 = (device const float4 *) (src0_row + head);
        for (uint i4 = tid; i4 < body4; i4 += 256u) {
            const float4 v = src4[i4];
            atomic_fetch_add_explicit(&sh[ggml_top_k_f2ui(v.x) >> 21u], 1u, memory_order_relaxed);
            atomic_fetch_add_explicit(&sh[ggml_top_k_f2ui(v.y) >> 21u], 1u, memory_order_relaxed);
            atomic_fetch_add_explicit(&sh[ggml_top_k_f2ui(v.z) >> 21u], 1u, memory_order_relaxed);
            atomic_fetch_add_explicit(&sh[ggml_top_k_f2ui(v.w) >> 21u], 1u, memory_order_relaxed);
        }
        for (uint i = tail0 + tid; i < t_hi; i += 256u) {
            atomic_fetch_add_explicit(&sh[ggml_top_k_f2ui(src0_row[i]) >> 21u], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint b = tid; b < 2048u; b += 256u) {
        const uint c = atomic_load_explicit(&sh[b], memory_order_relaxed);
        if (c != 0u) {
            atomic_fetch_add_explicit(&hist0[b], c, memory_order_relaxed);
        }
    }
}

kernel void kernel_top_k_pradix_h1(
        constant ggml_metal_kargs_top_k_pradix & args,
        device const char * src0,
        device atomic_uint * tmp,
        device int32_t * dst,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tid   [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint ncols   = (uint) args.ne00;
    const uint top_k   = (uint) args.top_k;
    const uint n_tiles = (uint) args.n_tiles;
    const uint tile_id = tgpig.x % n_tiles;
    const uint i01     = tgpig.x / n_tiles;
    const uint i02     = tgpig.y;
    const uint i03     = tgpig.z;

    device const float * src0_row = (device const float *) (src0 + args.nb01*i01 + args.nb02*i02 + args.nb03*i03);
    const uint64_t row_idx = (uint64_t) i01 + (uint64_t) args.ne01 * (i02 + (uint64_t) args.ne02 * i03);
    device atomic_uint * row_tmp    = tmp + row_idx * PRADIX_STRIDE_U32;
    device atomic_uint * hist1      = row_tmp + PRADIX_OFF_HIST1;
    const uint prefix0    = atomic_load_explicit(&row_tmp[PRADIX_OFF_STATE + 0u], memory_order_relaxed);
    const uint compact_ok = atomic_load_explicit(&row_tmp[PRADIX_OFF_STATE + 8u], memory_order_relaxed);

    const uint tile_len = (ncols + n_tiles - 1u) / n_tiles;
    const uint t_lo     = tile_id * tile_len;
    const uint t_hi     = min(t_lo + tile_len, ncols);

    threadgroup atomic_uint sh[2048];
    for (uint b = tid; b < 2048u; b += 256u) {
        atomic_store_explicit(&sh[b], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (t_lo < t_hi) {
        if (compact_ok != 0u) {
            // 2-Pass Compact-H1 fast path: write >prefix0 directly to dst_row and compact ==prefix0
            // into tile_h2 (16,384 uint2(key, col) slots = 128 KiB SLC-resident), skipping h2 & gather!
            device atomic_uint * gt_cnt_ptr   = row_tmp + PRADIX_OFF_STATE + 7u;
            device atomic_uint * cand_cnt_ptr = row_tmp + PRADIX_OFF_STATE + 9u;
            device uint2       * cand_buf     = (device uint2 *) (row_tmp + PRADIX_OFF_TILE_H2);
            device int32_t     * dst_row      = dst + row_idx * top_k;

            const uint tlen   = t_hi - t_lo;
            const uint wchunk = (tlen + 7u) >> 3u;
            const uint wlo    = min(t_lo + (uint) sgitg * wchunk, t_hi);
            const uint whi    = min(wlo + wchunk, t_hi);

            if (wlo < whi) {
                const uint mis   = ((uint) (((uintptr_t) (src0_row + wlo)) & 15u)) >> 2u;
                const uint head  = min(whi, wlo + ((4u - mis) & 3u));
                const uint body4 = (whi - head) >> 2u;
                const uint tail0 = head + (body4 << 2u);

                // Head scalar (0..3 elems)
                {
                    const uint idx = wlo + tiisg;
                    const bool ok  = idx < head;
                    const uint key = ok ? ggml_top_k_f2ui(src0_row[idx]) : 0u;
                    const uint p0  = key & 0xFFE00000u;
                    const bool gt  = ok && (p0 > prefix0);
                    const bool eq  = ok && (p0 == prefix0);
                    if (eq) { atomic_fetch_add_explicit(&sh[(key >> 10u) & 0x7FFu], 1u, memory_order_relaxed); }
                    if (simd_any(gt)) {
                        const uint wc  = simd_sum((uint) gt);
                        const uint off = simd_prefix_exclusive_sum((uint) gt);
                        uint base = 0u;
                        if (tiisg == 0) { base = atomic_fetch_add_explicit(gt_cnt_ptr, wc, memory_order_relaxed); }
                        base = simd_broadcast_first(base) + off;
                        if (gt) { dst_row[base] = (int32_t) idx; }
                    }
                    if (simd_any(eq)) {
                        const uint wc  = simd_sum((uint) eq);
                        const uint off = simd_prefix_exclusive_sum((uint) eq);
                        uint base = 0u;
                        if (tiisg == 0) { base = atomic_fetch_add_explicit(cand_cnt_ptr, wc, memory_order_relaxed); }
                        base = simd_broadcast_first(base) + off;
                        if (eq) { cand_buf[base] = uint2(key, idx); }
                    }
                }

                // Aligned float4 body (warp-uniform step count)
                device const float4 * src4 = (device const float4 *) (src0_row + head);
                const uint n4_steps = (body4 + 31u) >> 5u;
                for (uint s = 0u; s < n4_steps; ++s) {
                    const uint i4 = (s << 5u) + tiisg;
                    const bool ok = i4 < body4;
                    uint k0 = 0u, k1 = 0u, k2 = 0u, k3 = 0u;
                    if (ok) {
                        const float4 v = src4[i4];
                        k0 = ggml_top_k_f2ui(v.x);
                        k1 = ggml_top_k_f2ui(v.y);
                        k2 = ggml_top_k_f2ui(v.z);
                        k3 = ggml_top_k_f2ui(v.w);
                    }
                    const bool g0 = ok && ((k0 & 0xFFE00000u) > prefix0);
                    const bool g1 = ok && ((k1 & 0xFFE00000u) > prefix0);
                    const bool g2 = ok && ((k2 & 0xFFE00000u) > prefix0);
                    const bool g3 = ok && ((k3 & 0xFFE00000u) > prefix0);
                    const uint gcnt = (uint)g0 + (uint)g1 + (uint)g2 + (uint)g3;
                    if (simd_any(gcnt != 0u)) {
                        const uint wc  = simd_sum(gcnt);
                        const uint off = simd_prefix_exclusive_sum(gcnt);
                        uint base = 0u;
                        if (tiisg == 0) { base = atomic_fetch_add_explicit(gt_cnt_ptr, wc, memory_order_relaxed); }
                        uint p = simd_broadcast_first(base) + off;
                        const uint c0 = head + (i4 << 2u);
                        if (g0) { dst_row[p++] = (int32_t)(c0 + 0u); }
                        if (g1) { dst_row[p++] = (int32_t)(c0 + 1u); }
                        if (g2) { dst_row[p++] = (int32_t)(c0 + 2u); }
                        if (g3) { dst_row[p++] = (int32_t)(c0 + 3u); }
                    }

                    const bool e0 = ok && ((k0 & 0xFFE00000u) == prefix0);
                    const bool e1 = ok && ((k1 & 0xFFE00000u) == prefix0);
                    const bool e2 = ok && ((k2 & 0xFFE00000u) == prefix0);
                    const bool e3 = ok && ((k3 & 0xFFE00000u) == prefix0);
                    const uint ecnt = (uint)e0 + (uint)e1 + (uint)e2 + (uint)e3;
                    if (simd_any(ecnt != 0u)) {
                        if (e0) { atomic_fetch_add_explicit(&sh[(k0 >> 10u) & 0x7FFu], 1u, memory_order_relaxed); }
                        if (e1) { atomic_fetch_add_explicit(&sh[(k1 >> 10u) & 0x7FFu], 1u, memory_order_relaxed); }
                        if (e2) { atomic_fetch_add_explicit(&sh[(k2 >> 10u) & 0x7FFu], 1u, memory_order_relaxed); }
                        if (e3) { atomic_fetch_add_explicit(&sh[(k3 >> 10u) & 0x7FFu], 1u, memory_order_relaxed); }
                        const uint wc  = simd_sum(ecnt);
                        const uint off = simd_prefix_exclusive_sum(ecnt);
                        uint base = 0u;
                        if (tiisg == 0) { base = atomic_fetch_add_explicit(cand_cnt_ptr, wc, memory_order_relaxed); }
                        uint p = simd_broadcast_first(base) + off;
                        const uint c0 = head + (i4 << 2u);
                        if (e0) { cand_buf[p++] = uint2(k0, c0 + 0u); }
                        if (e1) { cand_buf[p++] = uint2(k1, c0 + 1u); }
                        if (e2) { cand_buf[p++] = uint2(k2, c0 + 2u); }
                        if (e3) { cand_buf[p++] = uint2(k3, c0 + 3u); }
                    }
                }

                // Tail scalar (0..3 elems)
                {
                    const uint idx = tail0 + tiisg;
                    const bool ok  = idx < whi;
                    const uint key = ok ? ggml_top_k_f2ui(src0_row[idx]) : 0u;
                    const uint p0  = key & 0xFFE00000u;
                    const bool gt  = ok && (p0 > prefix0);
                    const bool eq  = ok && (p0 == prefix0);
                    if (eq) { atomic_fetch_add_explicit(&sh[(key >> 10u) & 0x7FFu], 1u, memory_order_relaxed); }
                    if (simd_any(gt)) {
                        const uint wc  = simd_sum((uint) gt);
                        const uint off = simd_prefix_exclusive_sum((uint) gt);
                        uint base = 0u;
                        if (tiisg == 0) { base = atomic_fetch_add_explicit(gt_cnt_ptr, wc, memory_order_relaxed); }
                        base = simd_broadcast_first(base) + off;
                        if (gt) { dst_row[base] = (int32_t) idx; }
                    }
                    if (simd_any(eq)) {
                        const uint wc  = simd_sum((uint) eq);
                        const uint off = simd_prefix_exclusive_sum((uint) eq);
                        uint base = 0u;
                        if (tiisg == 0) { base = atomic_fetch_add_explicit(cand_cnt_ptr, wc, memory_order_relaxed); }
                        base = simd_broadcast_first(base) + off;
                        if (eq) { cand_buf[base] = uint2(key, idx); }
                    }
                }
            }
        } else {
            const uint mis   = ((uint) (((uintptr_t) (src0_row + t_lo)) & 15u)) >> 2u;
            const uint head  = min(t_hi, t_lo + ((4u - mis) & 3u));
            const uint body4 = (t_hi - head) >> 2u;
            const uint tail0 = head + (body4 << 2u);

            for (uint i = t_lo + tid; i < head; i += 256u) {
                const uint key = ggml_top_k_f2ui(src0_row[i]);
                if ((key & 0xFFE00000u) == prefix0) {
                    atomic_fetch_add_explicit(&sh[(key >> 10u) & 0x7FFu], 1u, memory_order_relaxed);
                }
            }
            device const float4 * src4 = (device const float4 *) (src0_row + head);
            for (uint i4 = tid; i4 < body4; i4 += 256u) {
                const float4 v  = src4[i4];
                const uint k0 = ggml_top_k_f2ui(v.x);
                const uint k1 = ggml_top_k_f2ui(v.y);
                const uint k2 = ggml_top_k_f2ui(v.z);
                const uint k3 = ggml_top_k_f2ui(v.w);
                if ((k0 & 0xFFE00000u) == prefix0) { atomic_fetch_add_explicit(&sh[(k0 >> 10u) & 0x7FFu], 1u, memory_order_relaxed); }
                if ((k1 & 0xFFE00000u) == prefix0) { atomic_fetch_add_explicit(&sh[(k1 >> 10u) & 0x7FFu], 1u, memory_order_relaxed); }
                if ((k2 & 0xFFE00000u) == prefix0) { atomic_fetch_add_explicit(&sh[(k2 >> 10u) & 0x7FFu], 1u, memory_order_relaxed); }
                if ((k3 & 0xFFE00000u) == prefix0) { atomic_fetch_add_explicit(&sh[(k3 >> 10u) & 0x7FFu], 1u, memory_order_relaxed); }
            }
            for (uint i = tail0 + tid; i < t_hi; i += 256u) {
                const uint key = ggml_top_k_f2ui(src0_row[i]);
                if ((key & 0xFFE00000u) == prefix0) {
                    atomic_fetch_add_explicit(&sh[(key >> 10u) & 0x7FFu], 1u, memory_order_relaxed);
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint b = tid; b < 2048u; b += 256u) {
        const uint c = atomic_load_explicit(&sh[b], memory_order_relaxed);
        if (c != 0u) {
            atomic_fetch_add_explicit(&hist1[b], c, memory_order_relaxed);
        }
    }
}

kernel void kernel_top_k_pradix_h2(
        constant ggml_metal_kargs_top_k_pradix & args,
        device const char * src0,
        device uint * tmp,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tid   [[thread_index_in_threadgroup]]) {
    const uint ncols   = (uint) args.ne00;
    const uint n_tiles = (uint) args.n_tiles;
    const uint tile_id = tgpig.x % n_tiles;
    const uint i01     = tgpig.x / n_tiles;
    const uint i02     = tgpig.y;
    const uint i03     = tgpig.z;

    device const float * src0_row = (device const float *) (src0 + args.nb01*i01 + args.nb02*i02 + args.nb03*i03);
    const uint64_t row_idx = (uint64_t) i01 + (uint64_t) args.ne01 * (i02 + (uint64_t) args.ne02 * i03);
    device uint * row_tmp = tmp + row_idx * PRADIX_STRIDE_U32;
    if (row_tmp[PRADIX_OFF_STATE + 8u] != 0u) {
        return;
    }
    device uint * tile_h2 = row_tmp + PRADIX_OFF_TILE_H2 + tile_id * 1024u;
    const uint prefix1    = row_tmp[PRADIX_OFF_STATE + 2u];

    const uint tile_len = (ncols + n_tiles - 1u) / n_tiles;
    const uint t_lo     = tile_id * tile_len;
    const uint t_hi     = min(t_lo + tile_len, ncols);

    threadgroup atomic_uint sh[1024];
    for (uint b = tid; b < 1024u; b += 256u) {
        atomic_store_explicit(&sh[b], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (t_lo < t_hi) {
        const uint mis   = ((uint) (((uintptr_t) (src0_row + t_lo)) & 15u)) >> 2u;
        const uint head  = min(t_hi, t_lo + ((4u - mis) & 3u));
        const uint body4 = (t_hi - head) >> 2u;
        const uint tail0 = head + (body4 << 2u);

        for (uint i = t_lo + tid; i < head; i += 256u) {
            const uint key = ggml_top_k_f2ui(src0_row[i]);
            if ((key & 0xFFFFFC00u) == prefix1) {
                atomic_fetch_add_explicit(&sh[key & 0x3FFu], 1u, memory_order_relaxed);
            }
        }
        device const float4 * src4 = (device const float4 *) (src0_row + head);
        for (uint i4 = tid; i4 < body4; i4 += 256u) {
            const float4 v  = src4[i4];
            const uint k0 = ggml_top_k_f2ui(v.x);
            const uint k1 = ggml_top_k_f2ui(v.y);
            const uint k2 = ggml_top_k_f2ui(v.z);
            const uint k3 = ggml_top_k_f2ui(v.w);
            if ((k0 & 0xFFFFFC00u) == prefix1) { atomic_fetch_add_explicit(&sh[k0 & 0x3FFu], 1u, memory_order_relaxed); }
            if ((k1 & 0xFFFFFC00u) == prefix1) { atomic_fetch_add_explicit(&sh[k1 & 0x3FFu], 1u, memory_order_relaxed); }
            if ((k2 & 0xFFFFFC00u) == prefix1) { atomic_fetch_add_explicit(&sh[k2 & 0x3FFu], 1u, memory_order_relaxed); }
            if ((k3 & 0xFFFFFC00u) == prefix1) { atomic_fetch_add_explicit(&sh[k3 & 0x3FFu], 1u, memory_order_relaxed); }
        }
        for (uint i = tail0 + tid; i < t_hi; i += 256u) {
            const uint key = ggml_top_k_f2ui(src0_row[i]);
            if ((key & 0xFFFFFC00u) == prefix1) {
                atomic_fetch_add_explicit(&sh[key & 0x3FFu], 1u, memory_order_relaxed);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Direct coalesced store (ZERO global atomics!)
    for (uint b = tid; b < 1024u; b += 256u) {
        tile_h2[b] = atomic_load_explicit(&sh[b], memory_order_relaxed);
    }
}

kernel void kernel_top_k_pradix_scan(
        constant ggml_metal_kargs_top_k_pradix & args,
        device uint * tmp,
        device int32_t * dst,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tid   [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint64_t row_idx = (uint64_t) tgpig.x + (uint64_t) args.ne01 * (tgpig.y + (uint64_t) args.ne02 * tgpig.z);
    device uint * row_tmp  = tmp + row_idx * PRADIX_STRIDE_U32;
    device uint * state    = row_tmp + PRADIX_OFF_STATE;

    const int  pass       = args.pass;
    const uint compact_ok = state[8];

    threadgroup uint sg_sums[8];
    threadgroup uint sg_excl[8];

    // 2-Pass Compact-H1 completion: resolve bits 9..0 + emit all remaining top_k from SLC-resident cand_buf!
    if (pass == 2 && compact_ok != 0u) {
        const uint top_k    = (uint) args.top_k;
        const uint prefix1  = state[2];
        const uint desired  = state[3];
        const uint cand_cnt = state[9];
        device const uint2 * cand    = (device const uint2 *) (row_tmp + PRADIX_OFF_TILE_H2);
        device int32_t     * dst_row = dst + row_idx * top_k;

        threadgroup atomic_uint sh[1024];
        for (uint b = tid; b < 1024u; b += 256u) {
            atomic_store_explicit(&sh[b], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = tid; i < cand_cnt; i += 256u) {
            const uint key = cand[i].x;
            if ((key & 0xFFFFFC00u) == prefix1) {
                atomic_fetch_add_explicit(&sh[key & 0x3FFu], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint top = 1023u - (uint) tid * 4u;
        uint c[4];
        uint s = 0u;
        for (uint j = 0u; j < 4u; ++j) {
            c[j] = atomic_load_explicit(&sh[top - j], memory_order_relaxed);
            s += c[j];
        }
        const uint sg_tot = simd_sum(s);
        if (tiisg == 0) { sg_sums[sgitg] = sg_tot; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg == 0) {
            const uint v = (tiisg < 8) ? sg_sums[tiisg] : 0u;
            const uint e = simd_prefix_exclusive_sum(v);
            if (tiisg < 8) { sg_excl[tiisg] = e; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup uint tg_thresh;
        threadgroup uint tg_rank;
        threadgroup uint tg_tie_tot;
        threadgroup atomic_uint tg_out_pos;
        if (tid == 0) {
            atomic_store_explicit(&tg_out_pos, state[7], memory_order_relaxed);
        }
        const uint acc = sg_excl[sgitg] + simd_prefix_exclusive_sum(s);
        if (acc < desired && acc + s >= desired) {
            uint cur = acc;
            uint b   = top;
            uint cnt = 0u;
            for (uint j = 0u; j < 4u; ++j) {
                if (cur + c[j] >= desired) {
                    b   = top - j;
                    cnt = c[j];
                    break;
                }
                cur += c[j];
            }
            tg_thresh  = prefix1 | b;
            tg_rank    = desired - cur;
            tg_tie_tot = cnt;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint threshold = tg_thresh;
        const uint rank      = tg_rank;
        const uint tie_tot   = tg_tie_tot;
        const bool fast_ties = (tie_tot == rank);

        // Emit all cand with key > threshold (and key == threshold when no excess ties!)
        const uint n_steps = (cand_cnt + 255u) >> 8u;
        for (uint st = 0u; st < n_steps; ++st) {
            const uint idx = (st << 8u) + tid;
            const bool ok  = idx < cand_cnt;
            uint2 kv = ok ? cand[idx] : uint2(0u, 0u);
            const bool hit = ok && (fast_ties ? (kv.x >= threshold) : (kv.x > threshold));
            if (simd_any(hit)) {
                const uint wc  = simd_sum((uint) hit);
                const uint off = simd_prefix_exclusive_sum((uint) hit);
                uint base = 0u;
                if (tiisg == 0) { base = atomic_fetch_add_explicit(&tg_out_pos, wc, memory_order_relaxed); }
                base = simd_broadcast_first(base) + off;
                if (hit) { dst_row[base] = (int32_t) kv.y; }
            }
        }

        // Exact lowest-column-index tie-break when tie_tot > rank (3-pass 10-bit ascending radix on col in sh[1024]!)
        if (!fast_ties && rank > 0u) {
            threadgroup uint tg_col_p;
            threadgroup uint tg_col_rem;
            if (tid == 0) {
                tg_col_p   = 0u;
                tg_col_rem = rank;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint rp = 0u; rp < 3u; ++rp) {
                const uint shift = (rp == 0u) ? 20u : ((rp == 1u) ? 10u : 0u);
                const uint mask  = (rp == 0u) ? 0u : ((rp == 1u) ? 0x3FF00000u : 0x3FFFFC00u);
                const uint pref  = tg_col_p;
                const uint rem   = tg_col_rem;

                for (uint b = tid; b < 1024u; b += 256u) {
                    atomic_store_explicit(&sh[b], 0u, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint i = tid; i < cand_cnt; i += 256u) {
                    const uint2 kv = cand[i];
                    if (kv.x == threshold && ((kv.y & mask) == pref)) {
                        atomic_fetch_add_explicit(&sh[(kv.y >> shift) & 0x3FFu], 1u, memory_order_relaxed);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                // Ascending prefix sum over bins 0..1023 (smallest column indices first!)
                const uint lo = (uint) tid * 4u;
                uint cc[4];
                uint ss = 0u;
                for (uint j = 0u; j < 4u; ++j) {
                    cc[j] = atomic_load_explicit(&sh[lo + j], memory_order_relaxed);
                    ss += cc[j];
                }
                const uint stot = simd_sum(ss);
                if (tiisg == 0) { sg_sums[sgitg] = stot; }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sgitg == 0) {
                    const uint v = (tiisg < 8) ? sg_sums[tiisg] : 0u;
                    const uint e = simd_prefix_exclusive_sum(v);
                    if (tiisg < 8) { sg_excl[tiisg] = e; }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const uint a = sg_excl[sgitg] + simd_prefix_exclusive_sum(ss);
                if (a < rem && a + ss >= rem) {
                    uint cur = a;
                    for (uint j = 0u; j < 4u; ++j) {
                        if (cur + cc[j] >= rem) {
                            tg_col_p   = pref | ((lo + j) << shift);
                            tg_col_rem = rem - cur;
                            break;
                        }
                        cur += cc[j];
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            const uint col_cut = tg_col_p;
            for (uint st = 0u; st < n_steps; ++st) {
                const uint idx = (st << 8u) + tid;
                const bool ok  = idx < cand_cnt;
                uint2 kv = ok ? cand[idx] : uint2(0u, 0u);
                const bool hit = ok && (kv.x == threshold) && (kv.y <= col_cut);
                if (simd_any(hit)) {
                    const uint wc  = simd_sum((uint) hit);
                    const uint off = simd_prefix_exclusive_sum((uint) hit);
                    uint base = 0u;
                    if (tiisg == 0) { base = atomic_fetch_add_explicit(&tg_out_pos, wc, memory_order_relaxed); }
                    base = simd_broadcast_first(base) + off;
                    if (hit) { dst_row[base] = (int32_t) kv.y; }
                }
            }
        }
        return;
    }

    const uint nbins   = (pass == 2) ? 1024u : 2048u;
    const uint M       = (pass == 2) ? 4u : 8u;
    const uint desired = (pass == 0) ? (uint) args.top_k : (pass == 1 ? state[1] : state[3]);

    const uint top = (nbins - 1u) - (uint) tid * M;

    uint c[8];
    uint s = 0u;
    if (pass == 2) {
        device const uint * tile_h2 = row_tmp + PRADIX_OFF_TILE_H2;
        const uint n_tiles = (uint) args.n_tiles;
        for (uint j = 0u; j < 4u; ++j) {
            const uint b = top - j;
            uint sum_b = 0u;
            for (uint t = 0u; t < n_tiles; ++t) {
                sum_b += tile_h2[t * 1024u + b];
            }
            c[j] = sum_b;
            s += sum_b;
        }
    } else {
        device const uint * hist = row_tmp + ((pass == 0) ? PRADIX_OFF_HIST0 : PRADIX_OFF_HIST1);
        for (uint j = 0u; j < 8u; ++j) {
            c[j] = hist[top - j];
            s += c[j];
        }
    }

    const uint sg_tot = simd_sum(s);
    threadgroup uint win_bin;
    if (tiisg == 0) {
        sg_sums[sgitg] = sg_tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0) {
        const uint v = (tiisg < 8) ? sg_sums[tiisg] : 0u;
        const uint e = simd_prefix_exclusive_sum(v);
        if (tiisg < 8) {
            sg_excl[tiisg] = e;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint acc = sg_excl[sgitg] + simd_prefix_exclusive_sum(s);
    if (acc < desired && acc + s >= desired) {
        uint cur = acc;
        uint b   = top;
        uint cnt = 0u;
        for (uint j = 0u; j < M; ++j) {
            if (cur + c[j] >= desired) {
                b   = top - j;
                cnt = c[j];
                break;
            }
            cur += c[j];
        }
        if (pass == 0) {
            state[0] = b << 21u;
            state[1] = desired - cur;
            // Enable 2-Pass Compact-H1 whenever pivot bucket fits in tile_h2 (16,384 uint2 slots)!
            state[8] = (cnt <= 16384u) ? 1u : 0u;
        } else if (pass == 1) {
            state[2] = state[0] | (b << 10u);
            state[3] = desired - cur;
        } else {
            state[4] = state[2] | b;   // exact 32-bit threshold
            state[5] = desired - cur;  // rank (# of ties needed from threshold bin)
            state[6] = cnt;            // tie_total (total count of elements == threshold)
            state[7] = 0u;             // gt_cnt atomic counter for gather
            win_bin  = b;
        }
    }

    if (pass == 2) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg == 0) {
            const uint n_tiles = (uint) args.n_tiles;
            const uint wb      = win_bin;
            const uint tt      = (tiisg < n_tiles) ? row_tmp[PRADIX_OFF_TILE_H2 + (uint) tiisg * 1024u + wb] : 0u;
            const uint excl    = simd_prefix_exclusive_sum(tt);
            if (tiisg < n_tiles) {
                row_tmp[PRADIX_OFF_TILE_T + tiisg] = excl;
            }
        }
    }
}

// Single-pass float4 warp-atomic gather (replaces count + tile_scan + double-read write!):
// - Fast path (tie_total == rank, 99.99% of scores): single float4 pass over [t_lo, t_hi), warp-aggregated atomicAdd.
// - Excess-tie path (tie_total > rank): single float4 pass emits > threshold, and ONLY tiles with ties < rank
//   emit exact lowest-column-index ties into dst[top_k - rank .. top_k - 1].
kernel void kernel_top_k_pradix_gather(
        constant ggml_metal_kargs_top_k_pradix & args,
        device const char * src0,
        device uint * tmp,
        device int32_t * dst,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tid   [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint ncols   = (uint) args.ne00;
    const uint top_k   = (uint) args.top_k;
    const uint n_tiles = (uint) args.n_tiles;
    const uint tile_id = tgpig.x % n_tiles;
    const uint i01     = tgpig.x / n_tiles;
    const uint i02     = tgpig.y;
    const uint i03     = tgpig.z;

    device const float * src0_row = (device const float *) (src0 + args.nb01*i01 + args.nb02*i02 + args.nb03*i03);
    const uint64_t row_idx = (uint64_t) i01 + (uint64_t) args.ne01 * (i02 + (uint64_t) args.ne02 * i03);
    device uint * row_tmp  = tmp + row_idx * PRADIX_STRIDE_U32;
    if (row_tmp[PRADIX_OFF_STATE + 8u] != 0u) {
        return;
    }
    device atomic_uint * gt_cnt_ptr = (device atomic_uint *) (row_tmp + PRADIX_OFF_STATE + 7u);
    device int32_t * dst_row = dst + row_idx * top_k;

    const uint threshold = row_tmp[PRADIX_OFF_STATE + 4u];
    const uint rank      = row_tmp[PRADIX_OFF_STATE + 5u];
    const uint tie_total = row_tmp[PRADIX_OFF_STATE + 6u];

    const uint tile_len = (ncols + n_tiles - 1u) / n_tiles;
    const uint t_lo     = tile_id * tile_len;
    const uint t_hi     = min(t_lo + tile_len, ncols);
    if (t_lo >= t_hi) {
        return;
    }

    const uint tlen   = t_hi - t_lo;
    const uint wchunk = (tlen + 7u) >> 3u;
    const uint wlo    = min(t_lo + (uint) sgitg * wchunk, t_hi);
    const uint whi    = min(wlo + wchunk, t_hi);

    const bool fast_no_excess_ties = (tie_total == rank);

    uint my_ties = 0u;
    if (wlo < whi) {
        const uint mis   = ((uint) (((uintptr_t) (src0_row + wlo)) & 15u)) >> 2u;
        const uint head  = min(whi, wlo + ((4u - mis) & 3u));
        const uint body4 = (whi - head) >> 2u;
        const uint tail0 = head + (body4 << 2u);

        // Head scalar (0..3 elems)
        {
            const uint idx = wlo + tiisg;
            const bool ok  = idx < head;
            const uint key = ok ? ggml_top_k_f2ui(src0_row[idx]) : 0u;
            const bool hit = ok && (fast_no_excess_ties ? (key >= threshold) : (key > threshold));
            if (!fast_no_excess_ties && ok && key == threshold) { ++my_ties; }
            if (simd_any(hit)) {
                const uint wc  = simd_sum((uint) hit);
                const uint off = simd_prefix_exclusive_sum((uint) hit);
                uint base = 0u;
                if (tiisg == 0) { base = atomic_fetch_add_explicit(gt_cnt_ptr, wc, memory_order_relaxed); }
                base = simd_broadcast_first(base) + off;
                if (hit) { dst_row[base] = (int32_t) idx; }
            }
        }

        // Aligned float4 body (warp-uniform step count for safe simd_any/simd_sum)
        device const float4 * src4 = (device const float4 *) (src0_row + head);
        const uint n4_steps = (body4 + 31u) >> 5u;
        for (uint s = 0u; s < n4_steps; ++s) {
            const uint i4 = (s << 5u) + tiisg;
            const bool ok = i4 < body4;
            uint k0 = 0u, k1 = 0u, k2 = 0u, k3 = 0u;
            if (ok) {
                const float4 v = src4[i4];
                k0 = ggml_top_k_f2ui(v.x);
                k1 = ggml_top_k_f2ui(v.y);
                k2 = ggml_top_k_f2ui(v.z);
                k3 = ggml_top_k_f2ui(v.w);
            }
            bool g0, g1, g2, g3;
            if (fast_no_excess_ties) {
                g0 = ok && (k0 >= threshold);
                g1 = ok && (k1 >= threshold);
                g2 = ok && (k2 >= threshold);
                g3 = ok && (k3 >= threshold);
            } else {
                g0 = ok && (k0 > threshold);
                g1 = ok && (k1 > threshold);
                g2 = ok && (k2 > threshold);
                g3 = ok && (k3 > threshold);
                if (ok) {
                    my_ties += (uint)(k0 == threshold) + (uint)(k1 == threshold) +
                               (uint)(k2 == threshold) + (uint)(k3 == threshold);
                }
            }
            const uint cnt = (uint) g0 + (uint) g1 + (uint) g2 + (uint) g3;
            if (simd_any(cnt != 0u)) {
                const uint wc  = simd_sum(cnt);
                const uint off = simd_prefix_exclusive_sum(cnt);
                uint base = 0u;
                if (tiisg == 0) { base = atomic_fetch_add_explicit(gt_cnt_ptr, wc, memory_order_relaxed); }
                base = simd_broadcast_first(base) + off;
                const uint c0 = head + (i4 << 2u);
                if (g0) { dst_row[base++] = (int32_t) (c0 + 0u); }
                if (g1) { dst_row[base++] = (int32_t) (c0 + 1u); }
                if (g2) { dst_row[base++] = (int32_t) (c0 + 2u); }
                if (g3) { dst_row[base++] = (int32_t) (c0 + 3u); }
            }
        }

        // Tail scalar (0..3 elems)
        {
            const uint idx = tail0 + tiisg;
            const bool ok  = idx < whi;
            const uint key = ok ? ggml_top_k_f2ui(src0_row[idx]) : 0u;
            const bool hit = ok && (fast_no_excess_ties ? (key >= threshold) : (key > threshold));
            if (!fast_no_excess_ties && ok && key == threshold) { ++my_ties; }
            if (simd_any(hit)) {
                const uint wc  = simd_sum((uint) hit);
                const uint off = simd_prefix_exclusive_sum((uint) hit);
                uint base = 0u;
                if (tiisg == 0) { base = atomic_fetch_add_explicit(gt_cnt_ptr, wc, memory_order_relaxed); }
                base = simd_broadcast_first(base) + off;
                if (hit) { dst_row[base] = (int32_t) idx; }
            }
        }
    }

    if (fast_no_excess_ties) {
        return;
    }

    const uint tile_tie_base = row_tmp[PRADIX_OFF_TILE_T + tile_id];
    const uint tile_tie_cnt  = row_tmp[PRADIX_OFF_TILE_H2 + tile_id * 1024u + (threshold & 0x3FFu)];
    if (tile_tie_cnt == 0u || tile_tie_base >= rank) {
        return;
    }

    const uint wt = simd_sum(my_ties);
    threadgroup uint sh_wt[8];
    if (tiisg == 0) {
        sh_wt[sgitg] = wt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint pos = tile_tie_base;
    for (ushort w = 0; w < sgitg; ++w) {
        pos += sh_wt[w];
    }
    const uint pos_end = min(pos + wt, rank);
    if (pos >= pos_end) {
        return;
    }

    const uint tie_dst_base = top_k - rank;
    const uint wlen   = (whi > wlo) ? (whi - wlo) : 0u;
    const uint nsteps = (wlen + 31u) >> 5u;
    for (uint s = 0u; s < nsteps && pos < pos_end; ++s) {
        const uint col    = wlo + (s << 5u) + tiisg;
        const bool is_tie = (col < whi) && (ggml_top_k_f2ui(src0_row[col]) == threshold);
        const uint ballot = (uint) simd_vote::vote_t(simd_ballot(is_tie));
        if (ballot != 0u) {
            const uint lane_mask = (1u << (uint) tiisg) - 1u;
            const uint tpos = pos + popcount(ballot & lane_mask);
            if (is_tie && tpos < pos_end) {
                dst_row[tie_dst_base + tpos] = (int32_t) col;
            }
            pos += popcount(ballot);
        }
    }
}
// Single-TG Prefill 3-pass float4 Radix-Select TOP_K (nrows >= 16, ncols >= 8192):
// 1 kernel dispatch total, 0 bytes global scratch, 8 KB TG histogram reused across all 3 passes!
kernel void kernel_top_k_pradix_single_tg(
        constant ggml_metal_kargs_top_k_pradix & args,
        device const char * src0,
        device int32_t * dst,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tid   [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint ncols = (uint) args.ne00;
    const uint top_k = (uint) args.top_k;
    const uint i01   = tgpig.x;
    const uint i02   = tgpig.y;
    const uint i03   = tgpig.z;

    device const float * src0_row = (device const float *) (src0 + args.nb01*i01 + args.nb02*i02 + args.nb03*i03);
    const uint64_t row_idx = (uint64_t) i01 + (uint64_t) args.ne01 * (i02 + (uint64_t) args.ne02 * i03);
    device int32_t * dst_row = dst + row_idx * top_k;

    threadgroup atomic_uint sh[2048];
    threadgroup uint sg_sums[8];
    threadgroup uint sg_excl[8];
    threadgroup uint sh_state[7]; // prefix0, rem0, prefix1, rem1, threshold, rank, tie_total
    threadgroup atomic_uint sh_gt_cnt;

    const uint mis   = ((uint) (((uintptr_t) src0_row) & 15u)) >> 2u;
    const uint head  = min(ncols, (4u - mis) & 3u);
    const uint body4 = (ncols - head) >> 2u;
    const uint tail0 = head + (body4 << 2u);
    device const float4 * src4 = (device const float4 *) (src0_row + head);

    // ---- Pass 0: bits 31..21 ----
    for (uint b = tid; b < 2048u; b += 256u) { atomic_store_explicit(&sh[b], 0u, memory_order_relaxed); }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < head; i += 256u) {
        atomic_fetch_add_explicit(&sh[ggml_top_k_f2ui(src0_row[i]) >> 21u], 1u, memory_order_relaxed);
    }
    for (uint i4 = tid; i4 < body4; i4 += 256u) {
        const float4 v = src4[i4];
        atomic_fetch_add_explicit(&sh[ggml_top_k_f2ui(v.x) >> 21u], 1u, memory_order_relaxed);
        atomic_fetch_add_explicit(&sh[ggml_top_k_f2ui(v.y) >> 21u], 1u, memory_order_relaxed);
        atomic_fetch_add_explicit(&sh[ggml_top_k_f2ui(v.z) >> 21u], 1u, memory_order_relaxed);
        atomic_fetch_add_explicit(&sh[ggml_top_k_f2ui(v.w) >> 21u], 1u, memory_order_relaxed);
    }
    for (uint i = tail0 + tid; i < ncols; i += 256u) {
        atomic_fetch_add_explicit(&sh[ggml_top_k_f2ui(src0_row[i]) >> 21u], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    {
        const uint top = 2047u - (uint) tid * 8u;
        uint c[8];
        uint s = 0u;
        for (uint j = 0u; j < 8u; ++j) { c[j] = atomic_load_explicit(&sh[top - j], memory_order_relaxed); s += c[j]; }
        const uint sg_tot = simd_sum(s);
        if (tiisg == 0) { sg_sums[sgitg] = sg_tot; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg == 0) {
            const uint e = simd_prefix_exclusive_sum((tiisg < 8) ? sg_sums[tiisg] : 0u);
            if (tiisg < 8) { sg_excl[tiisg] = e; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint acc = sg_excl[sgitg] + simd_prefix_exclusive_sum(s);
        if (acc < top_k && acc + s >= top_k) {
            uint cur = acc;
            for (uint j = 0u; j < 8u; ++j) {
                if (cur + c[j] >= top_k) {
                    sh_state[0] = (top - j) << 21u;
                    sh_state[1] = top_k - cur;
                    break;
                }
                cur += c[j];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ---- Pass 1: bits 20..10 ----
    const uint prefix0 = sh_state[0];
    const uint rem0    = sh_state[1];
    for (uint b = tid; b < 2048u; b += 256u) { atomic_store_explicit(&sh[b], 0u, memory_order_relaxed); }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < head; i += 256u) {
        const uint k = ggml_top_k_f2ui(src0_row[i]);
        if ((k & 0xFFE00000u) == prefix0) { atomic_fetch_add_explicit(&sh[(k >> 10u) & 0x7FFu], 1u, memory_order_relaxed); }
    }
    for (uint i4 = tid; i4 < body4; i4 += 256u) {
        const float4 v = src4[i4];
        const uint k0 = ggml_top_k_f2ui(v.x);
        const uint k1 = ggml_top_k_f2ui(v.y);
        const uint k2 = ggml_top_k_f2ui(v.z);
        const uint k3 = ggml_top_k_f2ui(v.w);
        if ((k0 & 0xFFE00000u) == prefix0) { atomic_fetch_add_explicit(&sh[(k0 >> 10u) & 0x7FFu], 1u, memory_order_relaxed); }
        if ((k1 & 0xFFE00000u) == prefix0) { atomic_fetch_add_explicit(&sh[(k1 >> 10u) & 0x7FFu], 1u, memory_order_relaxed); }
        if ((k2 & 0xFFE00000u) == prefix0) { atomic_fetch_add_explicit(&sh[(k2 >> 10u) & 0x7FFu], 1u, memory_order_relaxed); }
        if ((k3 & 0xFFE00000u) == prefix0) { atomic_fetch_add_explicit(&sh[(k3 >> 10u) & 0x7FFu], 1u, memory_order_relaxed); }
    }
    for (uint i = tail0 + tid; i < ncols; i += 256u) {
        const uint k = ggml_top_k_f2ui(src0_row[i]);
        if ((k & 0xFFE00000u) == prefix0) { atomic_fetch_add_explicit(&sh[(k >> 10u) & 0x7FFu], 1u, memory_order_relaxed); }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    {
        const uint top = 2047u - (uint) tid * 8u;
        uint c[8];
        uint s = 0u;
        for (uint j = 0u; j < 8u; ++j) { c[j] = atomic_load_explicit(&sh[top - j], memory_order_relaxed); s += c[j]; }
        const uint sg_tot = simd_sum(s);
        if (tiisg == 0) { sg_sums[sgitg] = sg_tot; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg == 0) {
            const uint e = simd_prefix_exclusive_sum((tiisg < 8) ? sg_sums[tiisg] : 0u);
            if (tiisg < 8) { sg_excl[tiisg] = e; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint acc = sg_excl[sgitg] + simd_prefix_exclusive_sum(s);
        if (acc < rem0 && acc + s >= rem0) {
            uint cur = acc;
            for (uint j = 0u; j < 8u; ++j) {
                if (cur + c[j] >= rem0) {
                    sh_state[2] = prefix0 | ((top - j) << 10u);
                    sh_state[3] = rem0 - cur;
                    break;
                }
                cur += c[j];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ---- Pass 2: bits 9..0 ----
    const uint prefix1 = sh_state[2];
    const uint rem1    = sh_state[3];
    for (uint b = tid; b < 1024u; b += 256u) { atomic_store_explicit(&sh[b], 0u, memory_order_relaxed); }
    if (tid == 0) { atomic_store_explicit(&sh_gt_cnt, 0u, memory_order_relaxed); }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < head; i += 256u) {
        const uint k = ggml_top_k_f2ui(src0_row[i]);
        if ((k & 0xFFFFFC00u) == prefix1) { atomic_fetch_add_explicit(&sh[k & 0x3FFu], 1u, memory_order_relaxed); }
    }
    for (uint i4 = tid; i4 < body4; i4 += 256u) {
        const float4 v = src4[i4];
        const uint k0 = ggml_top_k_f2ui(v.x);
        const uint k1 = ggml_top_k_f2ui(v.y);
        const uint k2 = ggml_top_k_f2ui(v.z);
        const uint k3 = ggml_top_k_f2ui(v.w);
        if ((k0 & 0xFFFFFC00u) == prefix1) { atomic_fetch_add_explicit(&sh[k0 & 0x3FFu], 1u, memory_order_relaxed); }
        if ((k1 & 0xFFFFFC00u) == prefix1) { atomic_fetch_add_explicit(&sh[k1 & 0x3FFu], 1u, memory_order_relaxed); }
        if ((k2 & 0xFFFFFC00u) == prefix1) { atomic_fetch_add_explicit(&sh[k2 & 0x3FFu], 1u, memory_order_relaxed); }
        if ((k3 & 0xFFFFFC00u) == prefix1) { atomic_fetch_add_explicit(&sh[k3 & 0x3FFu], 1u, memory_order_relaxed); }
    }
    for (uint i = tail0 + tid; i < ncols; i += 256u) {
        const uint k = ggml_top_k_f2ui(src0_row[i]);
        if ((k & 0xFFFFFC00u) == prefix1) { atomic_fetch_add_explicit(&sh[k & 0x3FFu], 1u, memory_order_relaxed); }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    {
        const uint top = 1023u - (uint) tid * 4u;
        uint c[4];
        uint s = 0u;
        for (uint j = 0u; j < 4u; ++j) { c[j] = atomic_load_explicit(&sh[top - j], memory_order_relaxed); s += c[j]; }
        const uint sg_tot = simd_sum(s);
        if (tiisg == 0) { sg_sums[sgitg] = sg_tot; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg == 0) {
            const uint e = simd_prefix_exclusive_sum((tiisg < 8) ? sg_sums[tiisg] : 0u);
            if (tiisg < 8) { sg_excl[tiisg] = e; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint acc = sg_excl[sgitg] + simd_prefix_exclusive_sum(s);
        if (acc < rem1 && acc + s >= rem1) {
            uint cur = acc;
            for (uint j = 0u; j < 4u; ++j) {
                if (cur + c[j] >= rem1) {
                    sh_state[4] = prefix1 | (top - j);
                    sh_state[5] = rem1 - cur;
                    sh_state[6] = c[j];
                    break;
                }
                cur += c[j];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ---- Pass 3: Single float4 warp-atomic gather (with TG-local atomic counter!) ----
    const uint threshold = sh_state[4];
    const uint rank      = sh_state[5];
    const uint tie_total = sh_state[6];
    const bool fast_no_excess_ties = (tie_total == rank);

    const uint wchunk = (ncols + 7u) >> 3u;
    const uint wlo    = min((uint) sgitg * wchunk, ncols);
    const uint whi    = min(wlo + wchunk, ncols);

    uint my_ties = 0u;
    if (wlo < whi) {
        const uint wmis   = ((uint) (((uintptr_t) (src0_row + wlo)) & 15u)) >> 2u;
        const uint whead  = min(whi, wlo + ((4u - wmis) & 3u));
        const uint wbody4 = (whi - whead) >> 2u;
        const uint wtail0 = whead + (wbody4 << 2u);

        {
            const uint idx = wlo + tiisg;
            const bool ok  = idx < whead;
            const uint key = ok ? ggml_top_k_f2ui(src0_row[idx]) : 0u;
            const bool hit = ok && (fast_no_excess_ties ? (key >= threshold) : (key > threshold));
            if (!fast_no_excess_ties && ok && key == threshold) { ++my_ties; }
            if (simd_any(hit)) {
                const uint wc  = simd_sum((uint) hit);
                const uint off = simd_prefix_exclusive_sum((uint) hit);
                uint base = 0u;
                if (tiisg == 0) { base = atomic_fetch_add_explicit(&sh_gt_cnt, wc, memory_order_relaxed); }
                base = simd_broadcast_first(base) + off;
                if (hit) { dst_row[base] = (int32_t) idx; }
            }
        }

        device const float4 * wsrc4 = (device const float4 *) (src0_row + whead);
        const uint n4_steps = (wbody4 + 31u) >> 5u;
        for (uint s = 0u; s < n4_steps; ++s) {
            const uint i4 = (s << 5u) + tiisg;
            const bool ok = i4 < wbody4;
            uint k0 = 0u, k1 = 0u, k2 = 0u, k3 = 0u;
            if (ok) {
                const float4 v = wsrc4[i4];
                k0 = ggml_top_k_f2ui(v.x);
                k1 = ggml_top_k_f2ui(v.y);
                k2 = ggml_top_k_f2ui(v.z);
                k3 = ggml_top_k_f2ui(v.w);
            }
            bool g0, g1, g2, g3;
            if (fast_no_excess_ties) {
                g0 = ok && (k0 >= threshold);
                g1 = ok && (k1 >= threshold);
                g2 = ok && (k2 >= threshold);
                g3 = ok && (k3 >= threshold);
            } else {
                g0 = ok && (k0 > threshold);
                g1 = ok && (k1 > threshold);
                g2 = ok && (k2 > threshold);
                g3 = ok && (k3 > threshold);
                if (ok) {
                    my_ties += (uint)(k0 == threshold) + (uint)(k1 == threshold) +
                               (uint)(k2 == threshold) + (uint)(k3 == threshold);
                }
            }
            const uint cnt = (uint) g0 + (uint) g1 + (uint) g2 + (uint) g3;
            if (simd_any(cnt != 0u)) {
                const uint wc  = simd_sum(cnt);
                const uint off = simd_prefix_exclusive_sum(cnt);
                uint base = 0u;
                if (tiisg == 0) { base = atomic_fetch_add_explicit(&sh_gt_cnt, wc, memory_order_relaxed); }
                base = simd_broadcast_first(base) + off;
                const uint c0 = whead + (i4 << 2u);
                if (g0) { dst_row[base++] = (int32_t) (c0 + 0u); }
                if (g1) { dst_row[base++] = (int32_t) (c0 + 1u); }
                if (g2) { dst_row[base++] = (int32_t) (c0 + 2u); }
                if (g3) { dst_row[base++] = (int32_t) (c0 + 3u); }
            }
        }

        {
            const uint idx = wtail0 + tiisg;
            const bool ok  = idx < whi;
            const uint key = ok ? ggml_top_k_f2ui(src0_row[idx]) : 0u;
            const bool hit = ok && (fast_no_excess_ties ? (key >= threshold) : (key > threshold));
            if (!fast_no_excess_ties && ok && key == threshold) { ++my_ties; }
            if (simd_any(hit)) {
                const uint wc  = simd_sum((uint) hit);
                const uint off = simd_prefix_exclusive_sum((uint) hit);
                uint base = 0u;
                if (tiisg == 0) { base = atomic_fetch_add_explicit(&sh_gt_cnt, wc, memory_order_relaxed); }
                base = simd_broadcast_first(base) + off;
                if (hit) { dst_row[base] = (int32_t) idx; }
            }
        }
    }

    if (fast_no_excess_ties) {
        return;
    }

    const uint wt = simd_sum(my_ties);
    if (tiisg == 0) { sg_sums[sgitg] = wt; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint pos = 0u;
    for (ushort w = 0; w < sgitg; ++w) { pos += sg_sums[w]; }
    const uint pos_end = min(pos + wt, rank);
    if (pos >= pos_end) {
        return;
    }

    const uint tie_dst_base = top_k - rank;
    const uint wlen   = (whi > wlo) ? (whi - wlo) : 0u;
    const uint nsteps = (wlen + 31u) >> 5u;
    for (uint s = 0u; s < nsteps && pos < pos_end; ++s) {
        const uint col    = wlo + (s << 5u) + tiisg;
        const bool is_tie = (col < whi) && (ggml_top_k_f2ui(src0_row[col]) == threshold);
        const uint ballot = (uint) simd_vote::vote_t(simd_ballot(is_tie));
        if (ballot != 0u) {
            const uint lane_mask = (1u << (uint) tiisg) - 1u;
            const uint tpos = pos + popcount(ballot & lane_mask);
            if (is_tie && tpos < pos_end) {
                dst_row[tie_dst_base + tpos] = (int32_t) col;
            }
            pos += popcount(ballot);
        }
    }
}

// Patch 0051: Port of CUDA Patches 0036/0036v3b/0046 —
// 1) In-place Bitonic Global-Hit Window Expansion (GGML_METAL_TOP_K_EXPAND=W, ~10 us/layer, 0 extra scratch!)
kernel void kernel_top_k_global_window_expand(
        constant ggml_metal_kargs_top_k_post & args,
        device const char    * src0,
        device       int32_t * dst,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]]) {
    constexpr int BLOCK_SIZE = 256;
    constexpr int MAX_K      = 2048;

    const int i01 = (int) tgpig.x;
    const int i02 = (int) tgpig.y;
    const int i03 = (int) tgpig.z;
    const int row = i01 + args.ne01 * (i02 + args.ne02 * i03);

    device const float   * row_src = (device const float *) (src0 + i01 * args.nb01 + i02 * args.nb02 + i03 * args.nb03);
    device       int32_t * row_dst = dst + (size_t) row * args.k;

    const int ncols      = args.ne00;
    const int k          = args.k;
    const int k_out      = args.k_global;
    const int win_blocks = args.win_blocks;
    const int n_pad      = (k <= 512) ? 512 : ((k <= 1024) ? 1024 : 2048);

    threadgroup float   s_val[MAX_K];
    threadgroup int32_t s_col[MAX_K];
    threadgroup int32_t win_start[MAX_K / 2];
    threadgroup int32_t n_selected;

    for (int i = (int) tiitg; i < n_pad; i += BLOCK_SIZE) {
        if (i < k) {
            const int32_t c = row_dst[i];
            s_col[i] = c;
            s_val[i] = (c >= 0 && c < ncols) ? row_src[c] : -INFINITY;
        } else {
            s_col[i] = -1;
            s_val[i] = -INFINITY;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Parallel bitonic sort descending by (s_val, -s_col)
    for (int size = 2; size <= n_pad; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int idx = (int) tiitg; idx < (n_pad >> 1); idx += BLOCK_SIZE) {
                const int pos     = 2 * idx - (idx & (stride - 1));
                const int partner = pos ^ stride;
                const bool dir_desc = ((pos & size) == 0);
                const float   va = s_val[pos];
                const float   vb = s_val[partner];
                const int32_t ca = s_col[pos];
                const int32_t cb = s_col[partner];
                const bool a_better = (va > vb) || (va == vb && (ca >= 0 && (cb < 0 || ca < cb)));
                if (dir_desc ? !a_better : a_better) {
                    s_val[pos]     = vb;
                    s_col[pos]     = cb;
                    s_val[partner] = va;
                    s_col[partner] = ca;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const int lead     = (win_blocks >= 4) ? 1 : 0;
    const int max_wins = min(MAX_K / 2, (k_out + win_blocks - 1) / win_blocks);
    if (tiitg == 0) {
        int nw = 0;
        for (int i = 0; i < k && nw < max_wins; ++i) {
            if (s_val[i] <= -1e30f || s_col[i] < 0) {
                break;
            }
            const int p = s_col[i];
            int ws = p - lead;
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
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int nw = n_selected;
    const int total_win_slots = nw * win_blocks;
    for (int i = (int) tiitg; i < k_out; i += BLOCK_SIZE) {
        if (i < total_win_slots) {
            const int w = i / win_blocks;
            const int j = i % win_blocks;
            row_dst[i] = win_start[w] + j;
        } else {
            row_dst[i] = s_col[i];
        }
    }
}

// 2) Stratified Temporal-Diversity Peak Scan Pass 1 (float4 coalesced scan + NMS exclusion against global winners)
kernel void kernel_top_k_stratified_peak_pass1(
        constant ggml_metal_kargs_top_k_post & args,
        device const char    * src0,
        device const int32_t * dst,
        device       char    * tmp,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]]) {
    constexpr int BLOCK_SIZE = 256;

    const int total_sc = args.n_strata * args.chunks_per_stratum;
    const int sc  = (int) tgpig.x % total_sc;
    const int i01 = (int) tgpig.x / total_sc;
    const int i02 = (int) tgpig.y;
    const int i03 = (int) tgpig.z;
    const int row = i01 + args.ne01 * (i02 + args.ne02 * i03);

    const int s = sc / args.chunks_per_stratum;
    const int c = sc % args.chunks_per_stratum;

    const int ncols      = args.ne00;
    const int k_global   = args.k_global;
    const int nms_radius = args.nms_radius;

    device const float   * row_src = (device const float *) (src0 + i01 * args.nb01 + i02 * args.nb02 + i03 * args.nb03);
    device const int32_t * row_glb = dst + (size_t) row * args.k;

    const int s_lo  = (int) (((int64_t) s * ncols) / args.n_strata);
    const int s_hi  = (int) (((int64_t) (s + 1) * ncols) / args.n_strata);
    const int s_len = s_hi - s_lo;
    const int c_lo  = s_lo + (int) (((int64_t) c * s_len) / args.chunks_per_stratum);
    const int c_hi  = s_lo + (int) (((int64_t) (c + 1) * s_len) / args.chunks_per_stratum);

    threadgroup int32_t     excl_cols[2048];
    threadgroup atomic_uint n_excl;
    if (tiitg == 0) {
        atomic_store_explicit(&n_excl, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int i = (int) tiitg; i < k_global; i += BLOCK_SIZE) {
        const int g = row_glb[i];
        if (g >= 0 && g + nms_radius >= c_lo && g - nms_radius < c_hi) {
            const uint slot = atomic_fetch_add_explicit(&n_excl, 1u, memory_order_relaxed);
            if (slot < 2048u) {
                excl_cols[slot] = g;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int excl_cnt = (int) min(atomic_load_explicit(&n_excl, memory_order_relaxed), 2048u);

    float   best_v = -INFINITY;
    int32_t best_c = -1;

    #define STRAT_CONSIDER(val_expr, col_expr) do { \
        const float _v = (val_expr); \
        const int _col = (col_expr); \
        if (_v > best_v && _v > -1e30f) { \
            bool _blocked = false; \
            for (int _e = 0; _e < excl_cnt; ++_e) { \
                const int _d = _col - excl_cols[_e]; \
                if (_d >= -nms_radius && _d <= nms_radius) { \
                    _blocked = true; \
                    break; \
                } \
            } \
            if (!_blocked) { \
                best_v = _v; \
                best_c = _col; \
            } \
        } \
    } while (0)

    const int aligned_lo = (c_lo + 3) & ~3;
    const int aligned_hi = c_hi & ~3;

    if ((int) tiitg < aligned_lo - c_lo && c_lo + (int) tiitg < c_hi) {
        STRAT_CONSIDER(row_src[c_lo + (int) tiitg], c_lo + (int) tiitg);
    }

    const int n_vec = (aligned_hi > aligned_lo) ? ((aligned_hi - aligned_lo) >> 2) : 0;
    device const float4 * vec_src = (device const float4 *) (row_src + aligned_lo);
    for (int vi = (int) tiitg; vi < n_vec; vi += BLOCK_SIZE) {
        const float4 fv = vec_src[vi];
        const int base = aligned_lo + (vi << 2);
        if (fv.x > best_v) STRAT_CONSIDER(fv.x, base + 0);
        if (fv.y > best_v) STRAT_CONSIDER(fv.y, base + 1);
        if (fv.z > best_v) STRAT_CONSIDER(fv.z, base + 2);
        if (fv.w > best_v) STRAT_CONSIDER(fv.w, base + 3);
    }

    if (aligned_hi >= aligned_lo) {
        const int tail_col = aligned_hi + (int) tiitg;
        if (tail_col < c_hi) {
            STRAT_CONSIDER(row_src[tail_col], tail_col);
        }
    }
    #undef STRAT_CONSIDER

    threadgroup float   s_val[BLOCK_SIZE];
    threadgroup int32_t s_col[BLOCK_SIZE];
    s_val[tiitg] = best_v;
    s_col[tiitg] = best_c;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int stride = BLOCK_SIZE / 2; stride > 0; stride >>= 1) {
        if ((int) tiitg < stride) {
            const float   ov = s_val[tiitg + stride];
            const int32_t oc = s_col[tiitg + stride];
            const float   cv = s_val[tiitg];
            const int32_t cc = s_col[tiitg];
            if (oc >= 0 && (cc < 0 || ov > cv || (ov == cv && oc < cc))) {
                s_val[tiitg] = ov;
                s_col[tiitg] = oc;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tiitg == 0) {
        const size_t nrows   = (size_t) args.ne01 * args.ne02 * args.ne03;
        const size_t n_slots = nrows * (size_t) total_sc;
        device float   * part_val = (device float   *) tmp;
        device int32_t * part_col = (device int32_t *) (part_val + n_slots);
        const size_t out_idx = (size_t) row * (size_t) total_sc + (size_t) sc;
        part_val[out_idx] = s_val[0];
        part_col[out_idx] = s_col[0];
    }
}

// 3) Stratified Temporal-Diversity Window Fill (writes S * strat_win slots into dst[k_global .. k-1])
kernel void kernel_top_k_stratified_window_fill(
        constant ggml_metal_kargs_top_k_post & args,
        device const char    * tmp,
        device       int32_t * dst,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]]) {
    const int i01 = (int) tgpig.x;
    const int i02 = (int) tgpig.y;
    const int i03 = (int) tgpig.z;
    const int row = i01 + args.ne01 * (i02 + args.ne02 * i03);

    const int total_sc = args.n_strata * args.chunks_per_stratum;
    const size_t nrows   = (size_t) args.ne01 * args.ne02 * args.ne03;
    const size_t n_slots = nrows * (size_t) total_sc;
    device const float   * part_val = (device const float   *) tmp;
    device const int32_t * part_col = (device const int32_t *) (part_val + n_slots);
    device       int32_t * row_dst  = dst + (size_t) row * args.k;

    threadgroup int32_t s_peak[64];
    if ((int) tiitg < args.n_strata) {
        const int s = (int) tiitg;
        float   bv = -INFINITY;
        int32_t bc = -1;
        const size_t base = (size_t) row * (size_t) total_sc + (size_t) s * (size_t) args.chunks_per_stratum;
        for (int c = 0; c < args.chunks_per_stratum; ++c) {
            const float   v  = part_val[base + c];
            const int32_t cl = part_col[base + c];
            if (cl >= 0 && (bc < 0 || v > bv || (v == bv && cl < bc))) {
                bv = v;
                bc = cl;
            }
        }
        s_peak[s] = bc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int sw   = args.strat_win;
    const int lead = (sw >= 4) ? 2 : ((sw >= 2) ? 1 : 0);
    const int n_strat_slots = args.n_strata * sw;
    for (int idx = (int) tiitg; idx < n_strat_slots; idx += 256) {
        const int out_pos = args.k_global + idx;
        if (out_pos < args.k) {
            const int s = idx / sw;
            const int j = idx % sw;
            const int p = s_peak[s];
            if (p >= 0) {
                int ws = p - lead;
                if (ws < 0) ws = 0;
                if (ws + sw > args.ne00) ws = max(0, args.ne00 - sw);
                row_dst[out_pos] = ws + j;
            }
        }
    }
}

// Patch 0057: Exact causal score marking after EXPAND on fused LIGHTNING_INDEXER + TOP_K
// Marks score[c] = (c >= lo && c < hi) ? 0.0f : -INFINITY for all k entries in top_k_dst
// so downstream top_k_rows_bitonic_dual never reads uninitialized score slots from skipped DRAM writes!
kernel void kernel_top_k_mark_expanded_scores(
        constant ggml_metal_kargs_top_k_mark & args,
        device const int32_t * top_k,
        device       char    * score,
        device const char    * m_bounds,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]]) {
    const int row = (int) tgpig.x;
    device const int32_t * mb      = (device const int32_t *) (m_bounds + (size_t) row * args.nb_m1);
    const int lo = mb[0];
    const int hi = mb[1];
    device const int32_t * row_dst = (device const int32_t *) ((device const char *) top_k + (size_t) row * args.nb_tk1);
    device       float   * row_sc  = (device       float   *) (score + (size_t) row * args.nb_sc1);

    for (int i = (int) tiitg; i < args.k; i += 256) {
        const int c = row_dst[i];
        if (c >= 0 && c < args.ncols) {
            row_sc[c] = (c >= lo && c < hi) ? 0.0f : -INFINITY;
        }
    }
}

// ============================================================================
// Patch 0062: DarkSnail Disjoint 3-Point Discrete Morse + Strided Robust MAD
// Peak Shielding & Free CVSA-Style Proxy Coverage Telemetry (Metal 3)
// ============================================================================
static inline void metal_cvsa_online_add(thread float & m, thread float & s, float x) {
    if (s == 0.0f) {
        m = x;
        s = 1.0f;
    } else if (x > m) {
        s = s * exp(m - x) + 1.0f;
        m = x;
    } else {
        s += exp(x - m);
    }
}

static inline void metal_cvsa_online_merge(thread float & m, thread float & s, float om, float os) {
    if (os <= 0.0f) {
        return;
    }
    if (s <= 0.0f) {
        m = om;
        s = os;
    } else if (om > m) {
        s = s * exp(m - om) + os;
        m = om;
    } else {
        s += os * exp(om - m);
    }
}

static inline bool metal_morse_cand_better(
        float za, float va, int32_t ca, float zb, float vb, int32_t cb) {
    if (ca < 0) return false;
    if (cb < 0) return true;
    if (za != zb) return za > zb;
    if (va != vb) return va > vb;
    return ca < cb;
}

static inline void metal_cvsa_record(
        device atomic_uint * stats, float cov, float warn_thresh) {
    float c = clamp(isnan(cov) ? 0.0f : cov, 0.0f, 1.0f);
    c = (c == 0.0f) ? 0.0f : c; // normalize -0.0f to +0.0f before unsigned bit atomic
    const uint32_t old_rows = atomic_fetch_add_explicit(&stats[0], 1u, memory_order_relaxed);
    if (old_rows == 0xFFFFFFFFu) {
        atomic_fetch_add_explicit(&stats[6], 1u, memory_order_relaxed);
    }
    if (c < warn_thresh) {
        const uint32_t old_low = atomic_fetch_add_explicit(&stats[1], 1u, memory_order_relaxed);
        if (old_low == 0xFFFFFFFFu) {
            atomic_fetch_add_explicit(&stats[7], 1u, memory_order_relaxed);
        }
    }
    const uint32_t milli = (uint32_t) rint(c * 1000.0f);
    const uint32_t old_sum = atomic_fetch_add_explicit(&stats[2], milli, memory_order_relaxed);
    if (old_sum + milli < old_sum) {
        atomic_fetch_add_explicit(&stats[5], 1u, memory_order_relaxed);
    }
    const uint32_t bits = as_type<uint32_t>(c);
    atomic_fetch_min_explicit(&stats[3], bits, memory_order_relaxed);
    atomic_fetch_max_explicit(&stats[4], bits, memory_order_relaxed);
}

// Kernel 1: 256-sample strided median/MAD + descending bitonic sort of k global winners
kernel void kernel_top_k_morse_mad_stats(
        constant ggml_metal_kargs_top_k_morse & args,
        device const char    * src0,
        device const int32_t * dst_in,
        device       int32_t * glb_sorted,
        device       float   * row_stats,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]]) {
    constexpr int BLOCK_SIZE = 256;
    constexpr int MAX_K      = 2048;

    const int i01 = (int) tgpig.x;
    const int i02 = (int) tgpig.y;
    const int i03 = (int) tgpig.z;
    const int row = i01 + args.ne01 * (i02 + args.ne02 * i03);

    device const float   * row_src = (device const float *) (src0 + i01 * args.nb01 + i02 * args.nb02 + i03 * args.nb03);
    device const int32_t * row_in  = dst_in + (size_t) row * args.k;
    device       int32_t * row_out = glb_sorted + (size_t) row * args.k;

    const int ncols = args.ne00;
    const int k     = args.k;

    threadgroup float       s_samp[256];
    threadgroup float       s_dev[256];
    threadgroup float       s_sum[256];
    threadgroup atomic_uint s_n_samp;

    if (tiitg == 0) {
        atomic_store_explicit(&s_n_samp, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    {
        const int idx = (ncols >= 256) ? (int) (((int64_t) tiitg * ncols) / 256) : ((int) tiitg % ncols);
        const float v = row_src[idx];
        if (isfinite(v) && v > -1e30f) {
            s_samp[tiitg] = v;
            atomic_fetch_add_explicit(&s_n_samp, 1u, memory_order_relaxed);
        } else {
            s_samp[tiitg] = INFINITY;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int size = 2; size <= 256; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int i = (int) tiitg; i < 128; i += BLOCK_SIZE) {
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
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const int n_samp = (int) atomic_load_explicit(&s_n_samp, memory_order_relaxed);
    const float med  = (n_samp > 0) ? s_samp[n_samp >> 1] : 0.0f;

    if ((int) tiitg < n_samp) {
        const float d = fabs(s_samp[tiitg] - med);
        s_dev[tiitg] = d;
        s_sum[tiitg] = d;
    } else {
        s_dev[tiitg] = INFINITY;
        s_sum[tiitg] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int size = 2; size <= 256; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int i = (int) tiitg; i < 128; i += BLOCK_SIZE) {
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
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    for (int stride = 128; stride > 0; stride >>= 1) {
        if ((int) tiitg < stride) {
            s_sum[tiitg] += s_sum[tiitg + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tiitg == 0) {
        if (n_samp > 0) {
            const float mad      = s_dev[n_samp >> 1];
            const float mean_dev = s_sum[0] / (float) n_samp;
            row_stats[row * 3 + 0] = med;
            row_stats[row * 3 + 1] = (mad > 1e-6f) ? (1.4826f * mad) : max(mean_dev, 1e-6f);
            row_stats[row * 3 + 2] = 1.0f;
        } else {
            row_stats[row * 3 + 0] = 0.0f;
            row_stats[row * 3 + 1] = 1.0f;
            row_stats[row * 3 + 2] = 0.0f;
        }
    }

    const int n_pad = (k <= 512) ? 512 : ((k <= 1024) ? 1024 : 2048);
    threadgroup float   s_val[MAX_K];
    threadgroup int32_t s_col[MAX_K];

    for (int i = (int) tiitg; i < n_pad; i += BLOCK_SIZE) {
        if (i < k) {
            const int32_t c = row_in[i];
            s_col[i] = c;
            const float raw_v = (c >= 0 && c < ncols) ? row_src[c] : -INFINITY;
            s_val[i] = isnan(raw_v) ? -INFINITY : raw_v;
        } else {
            s_col[i] = -1;
            s_val[i] = -INFINITY;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int size = 2; size <= n_pad; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int idx = (int) tiitg; idx < (n_pad >> 1); idx += BLOCK_SIZE) {
                const int pos     = 2 * idx - (idx & (stride - 1));
                const int partner = pos ^ stride;
                const bool dir_desc = ((pos & size) == 0);
                const float   va = s_val[pos];
                const float   vb = s_val[partner];
                const int32_t ca = s_col[pos];
                const int32_t cb = s_col[partner];
                const bool a_better = (va > vb) || (va == vb && (ca >= 0 && (cb < 0 || ca < cb)));
                if (dir_desc ? !a_better : a_better) {
                    s_val[pos]     = vb;
                    s_col[pos]     = cb;
                    s_val[partner] = va;
                    s_col[partner] = ca;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    for (int i = (int) tiitg; i < k; i += BLOCK_SIZE) {
        row_out[i] = s_col[i];
    }
}

// Kernel 2: Multi-TG local-detrended 3-point Discrete Morse peak scan + optional zero-extra-pass CVSA LSE
kernel void kernel_top_k_morse_peak_scan(
        constant ggml_metal_kargs_top_k_morse & args,
        device const char    * src0,
        device const int32_t * glb_sorted,
        device const float   * row_stats,
        device       float   * part_z,
        device       float   * part_v,
        device       int32_t * part_c,
        device       float   * chunk_ms,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]]) {
    constexpr int BLOCK_SIZE = 256;

    const int n_chunks = args.n_chunks;
    const int chunk    = (int) tgpig.x % n_chunks;
    const int i01      = (int) tgpig.x / n_chunks;
    const int i02      = (int) tgpig.y;
    const int i03      = (int) tgpig.z;
    const int row      = i01 + args.ne01 * (i02 + args.ne02 * i03);

    const int ncols      = args.ne00;
    const int k_global   = args.k_global;
    const int win_blocks = args.win_blocks;

    device const float   * row_src = (device const float *) (src0 + i01 * args.nb01 + i02 * args.nb02 + i03 * args.nb03);
    device const int32_t * row_glb = glb_sorted + (size_t) row * args.k;

    const int c_lo = (int) (((int64_t) chunk * ncols) / n_chunks);
    const int c_hi = (int) (((int64_t) (chunk + 1) * ncols) / n_chunks);

    threadgroup int32_t     excl_cols[2048];
    threadgroup atomic_uint n_excl;
    if (tiitg == 0) {
        atomic_store_explicit(&n_excl, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int i = (int) tiitg; i < k_global; i += BLOCK_SIZE) {
        const int g = row_glb[i];
        if (g >= 0 && g + win_blocks >= c_lo && g - win_blocks < c_hi) {
            const uint slot = atomic_fetch_add_explicit(&n_excl, 1u, memory_order_relaxed);
            if (slot < 2048u) {
                excl_cols[slot] = g;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int   excl_cnt  = (int) min(atomic_load_explicit(&n_excl, memory_order_relaxed), 2048u);
    const float med       = row_stats[row * 3 + 0];
    const float scale     = row_stats[row * 3 + 1];
    const bool  valid_row = (row_stats[row * 3 + 2] > 0.5f);
    const int   lead      = (win_blocks >= 2) ? ((win_blocks - 1) / 2) : 0;
    const int   detrend_r = min(max(1, ncols / 4), max(4, win_blocks));

    float   best_z = -INFINITY;
    float   best_v = -INFINITY;
    int32_t best_c = -1;

    float lse_m = -INFINITY;
    float lse_s = 0.0f;

    for (int col = c_lo + (int) tiitg; col < c_hi; col += BLOCK_SIZE) {
        const float v = row_src[col];
        const bool v_ok = isfinite(v) && v > -1e30f;
        if (args.do_cvsa && v_ok) {
            metal_cvsa_online_add(lse_m, lse_s, v * args.inv_temp);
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
                const float prom = v - max(sL, sR);
                if (prom > 0.0f) {
                    const float z = prom / scale;
                    if (metal_morse_cand_better(z, v, col, best_z, best_v, best_c)) {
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

    threadgroup float   s_z[BLOCK_SIZE];
    threadgroup float   s_v[BLOCK_SIZE];
    threadgroup int32_t s_c[BLOCK_SIZE];
    s_z[tiitg] = best_z;
    s_v[tiitg] = best_v;
    s_c[tiitg] = best_c;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int size = 2; size <= BLOCK_SIZE; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int i = (int) tiitg; i < (BLOCK_SIZE >> 1); i += BLOCK_SIZE) {
                const int pos     = 2 * i - (i & (stride - 1));
                const int partner = pos ^ stride;
                const bool dir_desc = ((pos & size) == 0);
                const float   za = s_z[pos], zb = s_z[partner];
                const float   va = s_v[pos], vb = s_v[partner];
                const int32_t ca = s_c[pos], cb = s_c[partner];
                const bool a_better = metal_morse_cand_better(za, va, ca, zb, vb, cb);
                if (dir_desc ? !a_better : a_better) {
                    s_z[pos] = zb; s_v[pos] = vb; s_c[pos] = cb;
                    s_z[partner] = za; s_v[partner] = va; s_c[partner] = ca;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (tiitg < 4) {
        const size_t out_idx = ((size_t) row * n_chunks + chunk) * 4 + (size_t) tiitg;
        part_z[out_idx] = s_z[tiitg];
        part_v[out_idx] = s_v[tiitg];
        part_c[out_idx] = s_c[tiitg];
    }

    if (args.do_cvsa) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        s_z[tiitg] = lse_m;
        s_v[tiitg] = lse_s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int stride = BLOCK_SIZE / 2; stride > 0; stride >>= 1) {
            if ((int) tiitg < stride) {
                float cm = s_z[tiitg];
                float cs = s_v[tiitg];
                metal_cvsa_online_merge(cm, cs, s_z[tiitg + stride], s_v[tiitg + stride]);
                s_z[tiitg] = cm;
                s_v[tiitg] = cs;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tiitg == 0) {
            const size_t cidx = ((size_t) row * n_chunks + chunk) * 2;
            chunk_ms[cidx + 0] = s_z[0];
            chunk_ms[cidx + 1] = s_v[0];
        }
    }
}

// Kernel 3: Finalize disjoint Morse shield windows + exact pigeonhole fallback + optional CVSA stats update
kernel void kernel_top_k_morse_window_fill(
        constant ggml_metal_kargs_top_k_morse & args,
        device const char       * src0,
        device const int32_t    * glb_sorted,
        device const float      * part_z,
        device const float      * part_v,
        device const int32_t    * part_c,
        device const float      * chunk_ms,
        device       int32_t    * dst,
        device       atomic_uint * cvsa_stats,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]]) {
    constexpr int BLOCK_SIZE = 256;

    const int i01 = (int) tgpig.x;
    const int i02 = (int) tgpig.y;
    const int i03 = (int) tgpig.z;
    const int row = i01 + args.ne01 * (i02 + args.ne02 * i03);

    const int ncols      = args.ne00;
    const int k          = args.k;
    const int k_global   = args.k_global;
    const int win_blocks = args.win_blocks;
    const int n_chunks   = args.n_chunks;
    const int n_cands    = n_chunks * 4;

    device const float   * row_src = (device const float *) (src0 + i01 * args.nb01 + i02 * args.nb02 + i03 * args.nb03);
    device const int32_t * row_glb = glb_sorted + (size_t) row * k;
    device       int32_t * row_dst = dst + (size_t) row * k;
    const size_t pbase = (size_t) row * n_cands;

    threadgroup float   s_z[512];
    threadgroup float   s_v[512];
    threadgroup int32_t s_c[512];
    threadgroup int32_t win_start[512];
    threadgroup int32_t n_selected;

    for (int i = (int) tiitg; i < 512; i += BLOCK_SIZE) {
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
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int size = 2; size <= 512; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int i = (int) tiitg; i < 256; i += BLOCK_SIZE) {
                const int pos     = 2 * i - (i & (stride - 1));
                const int partner = pos ^ stride;
                const bool dir_desc = ((pos & size) == 0);
                const float   za = s_z[pos], zb = s_z[partner];
                const float   va = s_v[pos], vb = s_v[partner];
                const int32_t ca = s_c[pos], cb = s_c[partner];
                const bool a_better = metal_morse_cand_better(za, va, ca, zb, vb, cb);
                if (dir_desc ? !a_better : a_better) {
                    s_z[pos] = zb; s_v[pos] = vb; s_c[pos] = cb;
                    s_z[partner] = za; s_v[partner] = va; s_c[partner] = ca;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const int lead = (win_blocks >= 2) ? ((win_blocks - 1) / 2) : 0;
    if (tiitg == 0) {
        int nw = 0;
        for (int i = 0; i < 512 && nw < args.n_peaks; ++i) {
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
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int i = (int) tiitg; i < k_global; i += BLOCK_SIZE) {
        row_dst[i] = row_glb[i];
    }

    const int nw          = n_selected;
    const int shield_fill = nw * win_blocks;
    for (int i = (int) tiitg; i < shield_fill; i += BLOCK_SIZE) {
        const int w = i / win_blocks;
        const int j = i % win_blocks;
        row_dst[k_global + i] = win_start[w] + j;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tiitg == 0 && k_global + shield_fill < k) {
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
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (args.do_cvsa) {
        float ma = -INFINITY, sa = 0.0f;
        const size_t cbase = (size_t) row * n_chunks;
        for (int c = (int) tiitg; c < n_chunks; c += BLOCK_SIZE) {
            const size_t off = (cbase + c) * 2;
            metal_cvsa_online_merge(ma, sa, chunk_ms[off + 0], chunk_ms[off + 1]);
        }
        s_z[tiitg] = ma;
        s_v[tiitg] = sa;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int stride = BLOCK_SIZE / 2; stride > 0; stride >>= 1) {
            if ((int) tiitg < stride) {
                float cm = s_z[tiitg], cs = s_v[tiitg];
                metal_cvsa_online_merge(cm, cs, s_z[tiitg + stride], s_v[tiitg + stride]);
                s_z[tiitg] = cm;
                s_v[tiitg] = cs;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const float m_all = s_z[0];
        const float s_all = s_v[0];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float ms = -INFINITY, ss = 0.0f;
        for (int i = (int) tiitg; i < k; i += BLOCK_SIZE) {
            const int idx = row_dst[i];
            if (idx >= 0 && idx < ncols) {
                const float v = row_src[idx];
                if (isfinite(v) && v > -1e30f) {
                    metal_cvsa_online_add(ms, ss, v * args.inv_temp);
                }
            }
        }
        s_z[tiitg] = ms;
        s_v[tiitg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int stride = BLOCK_SIZE / 2; stride > 0; stride >>= 1) {
            if ((int) tiitg < stride) {
                float cm = s_z[tiitg], cs = s_v[tiitg];
                metal_cvsa_online_merge(cm, cs, s_z[tiitg + stride], s_v[tiitg + stride]);
                s_z[tiitg] = cm;
                s_v[tiitg] = cs;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tiitg == 0) {
            float cov = 1.0f;
            if (s_all > 0.0f) {
                if (s_v[0] <= 0.0f) {
                    cov = 0.0f;
                } else {
                    const float lse_all = m_all + log(s_all);
                    const float lse_sel = s_z[0] + log(s_v[0]);
                    cov = exp(min(0.0f, lse_sel - lse_all));
                }
            }
            metal_cvsa_record(cvsa_stats, cov, args.warn_thresh);
        }
    }
}

// Standalone 1-pass CVSA telemetry kernel (when GGML_TOP_K_CVSA_STATS=1 without Morse Shield)
kernel void kernel_top_k_cvsa_standalone(
        constant ggml_metal_kargs_top_k_morse & args,
        device const char        * src0,
        device const int32_t     * dst,
        device       atomic_uint * cvsa_stats,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]]) {
    constexpr int BLOCK_SIZE = 256;
    const int i01 = (int) tgpig.x;
    const int i02 = (int) tgpig.y;
    const int i03 = (int) tgpig.z;
    const int row = i01 + args.ne01 * (i02 + args.ne02 * i03);

    const int ncols = args.ne00;
    const int k     = args.k;
    device const float   * row_src = (device const float *) (src0 + i01 * args.nb01 + i02 * args.nb02 + i03 * args.nb03);
    device const int32_t * row_dst = dst + (size_t) row * k;

    float ma = -INFINITY, sa = 0.0f;
    for (int col = (int) tiitg; col < ncols; col += BLOCK_SIZE) {
        const float v = row_src[col];
        if (isfinite(v) && v > -1e30f) {
            metal_cvsa_online_add(ma, sa, v * args.inv_temp);
        }
    }
    threadgroup float s_m[BLOCK_SIZE];
    threadgroup float s_s[BLOCK_SIZE];
    s_m[tiitg] = ma;
    s_s[tiitg] = sa;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int stride = BLOCK_SIZE / 2; stride > 0; stride >>= 1) {
        if ((int) tiitg < stride) {
            float cm = s_m[tiitg], cs = s_s[tiitg];
            metal_cvsa_online_merge(cm, cs, s_m[tiitg + stride], s_s[tiitg + stride]);
            s_m[tiitg] = cm;
            s_s[tiitg] = cs;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float m_all = s_m[0];
    const float s_all = s_s[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float ms = -INFINITY, ss = 0.0f;
    for (int i = (int) tiitg; i < k; i += BLOCK_SIZE) {
        const int idx = row_dst[i];
        if (idx >= 0 && idx < ncols) {
            const float v = row_src[idx];
            if (isfinite(v) && v > -1e30f) {
                metal_cvsa_online_add(ms, ss, v * args.inv_temp);
            }
        }
    }
    s_m[tiitg] = ms;
    s_s[tiitg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int stride = BLOCK_SIZE / 2; stride > 0; stride >>= 1) {
        if ((int) tiitg < stride) {
            float cm = s_m[tiitg], cs = s_s[tiitg];
            metal_cvsa_online_merge(cm, cs, s_m[tiitg + stride], s_s[tiitg + stride]);
            s_m[tiitg] = cm;
            s_s[tiitg] = cs;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tiitg == 0) {
        float cov = 1.0f;
        if (s_all > 0.0f) {
            if (s_s[0] <= 0.0f) {
                cov = 0.0f;
            } else {
                const float lse_all = m_all + log(s_all);
                const float lse_sel = s_m[0] + log(s_s[0]);
                cov = exp(min(0.0f, lse_sel - lse_all));
            }
        }
        metal_cvsa_record(cvsa_stats, cov, args.warn_thresh);
    }
}
