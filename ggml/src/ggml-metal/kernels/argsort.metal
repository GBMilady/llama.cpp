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

    for (uint base = sg_lo; base < sg_hi; base += 32u) {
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
// Multi-TG Parallel 11/11/10-bit Radix-Select TOP_K (Patch 0022: k > 32, ncols >= 8192, nrows <= 64)
// Eliminates single-TG serialization (17/18 GPU cores idle) for QSA 256K-1M TOP_K(k=512).
// Per-row scratch layout (STRIDE_U32 = 5248 = 20.5 KiB/row):
//   [0    .. 2047] : hist0[2048]      (bits 31..21)
//   [2048 .. 4095] : hist1[2048]      (bits 20..10)
//   [4096 .. 5119] : hist2[1024]      (bits  9..0 )
//   [5120 .. 5151] : tile_above[32]
//   [5152 .. 5183] : tile_tie[32]
//   [5184 .. 5191] : state[8] = { prefix0, rem0, prefix1, rem1, threshold, above_total, tie_total, 0 }
// =================================================================================================

constant uint PRADIX_STRIDE_U32  = 5248u;
constant uint PRADIX_OFF_HIST0   = 0u;
constant uint PRADIX_OFF_HIST1   = 2048u;
constant uint PRADIX_OFF_HIST2   = 4096u;
constant uint PRADIX_OFF_TILE_A  = 5120u;
constant uint PRADIX_OFF_TILE_T  = 5152u;
constant uint PRADIX_OFF_STATE   = 5184u;

kernel void kernel_top_k_pradix_zero(
        constant ggml_metal_kargs_top_k_pradix & args,
        device uint * tmp,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tid   [[thread_index_in_threadgroup]]) {
    const uint64_t row_idx = (uint64_t) tgpig.x + (uint64_t) args.ne01 * (tgpig.y + (uint64_t) args.ne02 * tgpig.z);
    device uint * row_tmp = tmp + row_idx * PRADIX_STRIDE_U32;
    for (uint i = tid; i < PRADIX_OFF_STATE + 8u; i += 256u) {
        row_tmp[i] = 0u;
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

    for (uint i = t_lo + tid; i < t_hi; i += 256u) {
        const uint b = ggml_top_k_f2ui(src0_row[i]) >> 21u;
        atomic_fetch_add_explicit(&sh[b], 1u, memory_order_relaxed);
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
    device atomic_uint * row_tmp = tmp + row_idx * PRADIX_STRIDE_U32;
    device atomic_uint * hist1   = row_tmp + PRADIX_OFF_HIST1;
    const uint prefix0 = atomic_load_explicit(&row_tmp[PRADIX_OFF_STATE + 0u], memory_order_relaxed);

    const uint tile_len = (ncols + n_tiles - 1u) / n_tiles;
    const uint t_lo     = tile_id * tile_len;
    const uint t_hi     = min(t_lo + tile_len, ncols);

    threadgroup atomic_uint sh[2048];
    for (uint b = tid; b < 2048u; b += 256u) {
        atomic_store_explicit(&sh[b], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = t_lo + tid; i < t_hi; i += 256u) {
        const uint key = ggml_top_k_f2ui(src0_row[i]);
        if ((key & 0xFFE00000u) == prefix0) {
            atomic_fetch_add_explicit(&sh[(key >> 10u) & 0x7FFu], 1u, memory_order_relaxed);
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
    device atomic_uint * row_tmp = tmp + row_idx * PRADIX_STRIDE_U32;
    device atomic_uint * hist2   = row_tmp + PRADIX_OFF_HIST2;
    const uint prefix1 = atomic_load_explicit(&row_tmp[PRADIX_OFF_STATE + 2u], memory_order_relaxed);

    const uint tile_len = (ncols + n_tiles - 1u) / n_tiles;
    const uint t_lo     = tile_id * tile_len;
    const uint t_hi     = min(t_lo + tile_len, ncols);

    threadgroup atomic_uint sh[1024];
    for (uint b = tid; b < 1024u; b += 256u) {
        atomic_store_explicit(&sh[b], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = t_lo + tid; i < t_hi; i += 256u) {
        const uint key = ggml_top_k_f2ui(src0_row[i]);
        if ((key & 0xFFFFFC00u) == prefix1) {
            atomic_fetch_add_explicit(&sh[key & 0x3FFu], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint b = tid; b < 1024u; b += 256u) {
        const uint c = atomic_load_explicit(&sh[b], memory_order_relaxed);
        if (c != 0u) {
            atomic_fetch_add_explicit(&hist2[b], c, memory_order_relaxed);
        }
    }
}

kernel void kernel_top_k_pradix_scan(
        constant ggml_metal_kargs_top_k_pradix & args,
        device uint * tmp,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tid   [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint64_t row_idx = (uint64_t) tgpig.x + (uint64_t) args.ne01 * (tgpig.y + (uint64_t) args.ne02 * tgpig.z);
    device uint * row_tmp  = tmp + row_idx * PRADIX_STRIDE_U32;
    device uint * state    = row_tmp + PRADIX_OFF_STATE;

    const int  pass    = args.pass;
    const uint nbins   = (pass == 2) ? 1024u : 2048u;
    const uint M       = (pass == 2) ? 4u : 8u;
    const uint h_off   = (pass == 0) ? PRADIX_OFF_HIST0 : (pass == 1 ? PRADIX_OFF_HIST1 : PRADIX_OFF_HIST2);
    const uint desired = (pass == 0) ? (uint) args.top_k : (pass == 1 ? state[1] : state[3]);

    device const uint * hist = row_tmp + h_off;
    const uint top = (nbins - 1u) - (uint) tid * M;

    uint c[8];
    uint s = 0u;
    for (uint j = 0u; j < M; ++j) {
        c[j] = hist[top - j];
        s += c[j];
    }

    const uint sg_tot = simd_sum(s);
    threadgroup uint sg_sums[8];
    threadgroup uint sg_excl[8];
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
        for (uint j = 0u; j < M; ++j) {
            if (cur + c[j] >= desired) {
                b = top - j;
                break;
            }
            cur += c[j];
        }
        if (pass == 0) {
            state[0] = b << 21u;
            state[1] = desired - cur;
        } else if (pass == 1) {
            state[2] = state[0] | (b << 10u);
            state[3] = desired - cur;
        } else {
            state[4] = state[2] | b;
        }
    }
}

kernel void kernel_top_k_pradix_count(
        constant ggml_metal_kargs_top_k_pradix & args,
        device const char * src0,
        device uint * tmp,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tid   [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint ncols   = (uint) args.ne00;
    const uint n_tiles = (uint) args.n_tiles;
    const uint tile_id = tgpig.x % n_tiles;
    const uint i01     = tgpig.x / n_tiles;
    const uint i02     = tgpig.y;
    const uint i03     = tgpig.z;

    device const float * src0_row = (device const float *) (src0 + args.nb01*i01 + args.nb02*i02 + args.nb03*i03);
    const uint64_t row_idx = (uint64_t) i01 + (uint64_t) args.ne01 * (i02 + (uint64_t) args.ne02 * i03);
    device uint * row_tmp  = tmp + row_idx * PRADIX_STRIDE_U32;
    const uint threshold   = row_tmp[PRADIX_OFF_STATE + 4u];

    const uint tile_len = (ncols + n_tiles - 1u) / n_tiles;
    const uint t_lo     = tile_id * tile_len;
    const uint t_hi     = min(t_lo + tile_len, ncols);

    uint ca = 0u;
    uint ct = 0u;
    for (uint i = t_lo + tid; i < t_hi; i += 256u) {
        const uint key = ggml_top_k_f2ui(src0_row[i]);
        ca += (key >  threshold) ? 1u : 0u;
        ct += (key == threshold) ? 1u : 0u;
    }

    const uint wca = simd_sum(ca);
    const uint wct = simd_sum(ct);
    threadgroup uint sh_a[8];
    threadgroup uint sh_t[8];
    if (tiisg == 0) {
        sh_a[sgitg] = wca;
        sh_t[sgitg] = wct;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0) {
        const uint sa = (tiisg < 8) ? sh_a[tiisg] : 0u;
        const uint st = (tiisg < 8) ? sh_t[tiisg] : 0u;
        const uint ta = simd_sum(sa);
        const uint tt = simd_sum(st);
        if (tiisg == 0) {
            row_tmp[PRADIX_OFF_TILE_A + tile_id] = ta;
            row_tmp[PRADIX_OFF_TILE_T + tile_id] = tt;
        }
    }
}

kernel void kernel_top_k_pradix_tile_scan(
        constant ggml_metal_kargs_top_k_pradix & args,
        device uint * tmp,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tid   [[thread_index_in_threadgroup]]) {
    const uint64_t row_idx = (uint64_t) tgpig.x + (uint64_t) args.ne01 * (tgpig.y + (uint64_t) args.ne02 * tgpig.z);
    device uint * row_tmp  = tmp + row_idx * PRADIX_STRIDE_U32;
    const uint n_tiles     = (uint) args.n_tiles;

    const bool valid = tid < n_tiles;
    const uint sa = valid ? row_tmp[PRADIX_OFF_TILE_A + tid] : 0u;
    const uint st = valid ? row_tmp[PRADIX_OFF_TILE_T + tid] : 0u;
    const uint ea = simd_prefix_exclusive_sum(sa);
    const uint et = simd_prefix_exclusive_sum(st);
    const uint ta = simd_sum(sa);
    const uint tt = simd_sum(st);
    if (valid) {
        row_tmp[PRADIX_OFF_TILE_A + tid] = ea;
        row_tmp[PRADIX_OFF_TILE_T + tid] = et;
    }
    if (tid == 0) {
        row_tmp[PRADIX_OFF_STATE + 5u] = ta;
        row_tmp[PRADIX_OFF_STATE + 6u] = tt;
    }
}

kernel void kernel_top_k_pradix_write(
        constant ggml_metal_kargs_top_k_pradix & args,
        device const char * src0,
        device const uint * tmp,
        device    int32_t * dst,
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
    device const uint * row_tmp = tmp + row_idx * PRADIX_STRIDE_U32;
    device    int32_t * dst_row = dst + row_idx * top_k;

    const uint threshold   = row_tmp[PRADIX_OFF_STATE + 4u];
    const uint above_total = row_tmp[PRADIX_OFF_STATE + 5u];
    const uint tie_total   = row_tmp[PRADIX_OFF_STATE + 6u];
    const uint base_ta     = row_tmp[PRADIX_OFF_TILE_A + tile_id];
    const uint base_tt     = above_total + row_tmp[PRADIX_OFF_TILE_T + tile_id];

    const uint tile_len = (ncols + n_tiles - 1u) / n_tiles;
    const uint t_lo     = tile_id * tile_len;
    const uint t_hi     = min(t_lo + tile_len, ncols);
    const uint tlen     = (t_hi > t_lo) ? (t_hi - t_lo) : 0u;

    const uint nw     = 8u;
    const uint wchunk = (tlen + nw - 1u) / nw;
    const uint wlo    = min(t_lo + (uint) sgitg * wchunk, t_hi);
    const uint whi    = min(wlo + wchunk, t_hi);
    const uint wlen   = (whi > wlo) ? (whi - wlo) : 0u;
    const uint nstep  = (wlen + 31u) >> 5u;

    uint ca = 0u;
    uint ct = 0u;
    for (uint i = wlo + tiisg; i < whi; i += 32u) {
        const uint key = ggml_top_k_f2ui(src0_row[i]);
        ca += (key >  threshold) ? 1u : 0u;
        ct += (key == threshold) ? 1u : 0u;
    }

    const uint wca = simd_sum(ca);
    const uint wct = simd_sum(ct);
    threadgroup uint sh_a[8];
    threadgroup uint sh_t[8];
    if (tiisg == 0) {
        sh_a[sgitg] = wca;
        sh_t[sgitg] = wct;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0) {
        const uint sa = (tiisg < 8) ? sh_a[tiisg] : 0u;
        const uint st = (tiisg < 8) ? sh_t[tiisg] : 0u;
        const uint ea = simd_prefix_exclusive_sum(sa);
        const uint et = simd_prefix_exclusive_sum(st);
        if (tiisg < 8) {
            sh_a[tiisg] = ea;
            sh_t[tiisg] = et;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint base_wa = base_ta + sh_a[sgitg];
    const uint base_wt = base_tt + sh_t[sgitg];
    const uint excl_a  = simd_prefix_exclusive_sum(ca);
    const uint excl_t  = simd_prefix_exclusive_sum(ct);

    if (tie_total <= top_k - above_total) {
        uint na = 0u;
        uint nt = 0u;
        for (uint i = wlo + tiisg; i < whi; i += 32u) {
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
        uint na = 0u;
        for (uint i = wlo + tiisg; i < whi; i += 32u) {
            if (ggml_top_k_f2ui(src0_row[i]) > threshold) {
                dst_row[base_wa + excl_a + na] = (int32_t) i;
                ++na;
            }
        }
        if (base_wt < top_k) {
            uint tt = 0u;
            for (uint s = 0u; s < nstep; ++s) {
                const uint i   = wlo + 32u * s + tiisg;
                const bool ok  = i < whi;
                const bool t   = ok && ggml_top_k_f2ui(src0_row[i]) == threshold;
                const uint pos = base_wt + tt + simd_prefix_exclusive_sum((uint) t);
                if (t && pos < top_k) {
                    dst_row[pos] = (int32_t) i;
                }
                tt += simd_sum((uint) t);
                if (base_wt + tt >= top_k) {
                    break;
                }
            }
        }
    }
}
