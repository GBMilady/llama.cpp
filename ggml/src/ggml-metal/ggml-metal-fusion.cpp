#include "ggml-metal-fusion.h"

#include "ggml-metal-common.h"
#include "ggml-metal-device.h"

#include "ggml-backend-impl.h"
#include "ggml-impl.h"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <set>
#include <string>
#include <vector>

// derive the non-empty op sequence from the raw `ops_all` sequence
static std::vector<ggml_op> ggml_metal_fusion_filter_ops(const std::vector<ggml_op> & ops_all) {
    std::vector<ggml_op> ops;

    for (ggml_op op : ops_all) {
        if (!ggml_op_is_empty(op)) {
            ops.push_back(op);
        }
    }

    return ops;
}

struct ggml_metal_fusion {
    ggml_metal_fusion_id id;

    std::vector<ggml_op> ops;     // non-empty op sequence, derived from ops_all
    std::vector<ggml_op> ops_all; // full raw op sequence (may include empty RESHAPE/VIEW nodes)
    std::vector<int>     outs;    // additional fused output nodes, relative to ops

    // if unsafe: the generic chain/shape + ggml_can_fuse_subgraph checks are skipped and the
    // check callback below is the sole validator (used for patterns that are not elision chains,
    // e.g. the gdn + cache-cpy write-through fusion)
    bool unsafe;

    // extra backend constraints on top of ggml_can_fuse_subgraph
    // nodes[j] is the j-th node of the pattern; node_idxs[idx + j] is its raw graph index
    bool (*check)(const struct ggml_metal_fusion   * fusion,
                  const struct ggml_tensor * const * nodes,
                  const struct ggml_cgraph         * gf,
                  const int                        * node_idxs,
                        int                          idx,
                        ggml_metal_fusion_mode       mode);

    ggml_metal_fusion(
            ggml_metal_fusion_id id,
            const std::vector<ggml_op> & ops_all,
            const std::vector<int> & outs,
            bool unsafe,
            bool (*check)(const struct ggml_metal_fusion   * fusion,
                          const struct ggml_tensor * const * nodes,
                          const struct ggml_cgraph         * gf,
                          const int                        * node_idxs,
                                int                          idx,
                                ggml_metal_fusion_mode       mode))
        : id(id),
          ops(ggml_metal_fusion_filter_ops(ops_all)),
          ops_all(ops_all),
          outs(outs),
          unsafe(unsafe),
          check(check) {
    }
};

ggml_metal_fusion_id ggml_metal_fusion_get_id(const ggml_metal_fusion * fusion) {
    return fusion->id;
}

// ---- helpers -------------------------------------------------------------

// true if two tensors live in the same Metal buffer (in STRUCTURAL mode, only checks the backend buffer)
static bool ggml_metal_fusion_same_buffer(const ggml_tensor * a, const ggml_tensor * b, ggml_metal_fusion_mode mode) {
    if (!a || !b) {
        return false;
    }

    ggml_backend_buffer_t ba = a->view_src ? a->view_src->buffer : a->buffer;
    ggml_backend_buffer_t bb = b->view_src ? b->view_src->buffer : b->buffer;

    if (ba != bb) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_STRUCTURAL) {
        return true;
    }

    ggml_metal_buffer_t ca = (ggml_metal_buffer_t) ba->context;
    ggml_metal_buffer_t cb = (ggml_metal_buffer_t) bb->context;

    return ggml_metal_buffer_get_id(ca, a).metal == ggml_metal_buffer_get_id(cb, b).metal;
}

// true if the memory of two tensors overlaps in the same Metal buffer
static bool ggml_metal_fusion_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    ggml_backend_buffer_t ba = a->view_src ? a->view_src->buffer : a->buffer;
    ggml_backend_buffer_t bb = b->view_src ? b->view_src->buffer : b->buffer;

    const ggml_metal_buffer_id bid_a = ggml_metal_buffer_get_id((ggml_metal_buffer_t) ba->context, a);
    const ggml_metal_buffer_id bid_b = ggml_metal_buffer_get_id((ggml_metal_buffer_t) bb->context, b);

    if (bid_a.metal == nullptr || bid_a.metal != bid_b.metal) {
        return false;
    }

    return bid_a.offs <= bid_b.offs
        ? bid_b.offs - bid_a.offs < ggml_nbytes(a)
        : bid_a.offs - bid_b.offs < ggml_nbytes(b);
}

// ---- pattern checks ------------------------------------------------------

// NORM/RMS_NORM + MUL + ADD: the weight/bias of each fused step must match the norm input
// width and be contiguous rows; the fused nodes stay F32 or, for RMS_NORM, BF16 with an F32
// mul weight and an F32 or BF16 add operand
static bool ggml_metal_fusion_check_norm(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(mode);

    GGML_ASSERT(fusion->ops.size() >= 2);

    // the fused kernel stores only the last node; each elided intermediate must be consumed
    // exactly once, else a second use (e.g. mul(a, a)) reads a buffer that is never written
    const int n_ops = (int) fusion->ops.size();
    for (int j = 0; j < n_ops - 1; j++) {
        if (ggml_node_get_use_count(gf, node_idxs[idx + j]) != 1) {
            return false;
        }
    }

    if (fusion->id == GGML_METAL_FUSION_NORM_SCALE) {
        GGML_ASSERT(fusion->ops.size() == 2);

        const ggml_tensor * scale = nodes[1];
        if (scale->op != GGML_OP_SCALE || scale->src[0] != nodes[0] || scale->src[1] ||
            scale->type != GGML_TYPE_F32) {
            return false;
        }

        return true;
    }

    for (int j = 1; j < n_ops; j++) {
        // MUL/ADD are commutative, the previous node can be either operand
        const ggml_tensor * src = nodes[j]->src[0] == nodes[j - 1] ? nodes[j]->src[1] : nodes[j]->src[0];

        // the weight/bias must have the same row width as the norm input
        if (src->ne[0] != nodes[0]->ne[0]) {
            return false;
        }

        if (!ggml_is_contiguous_rows(src)) {
            return false;
        }

        // the mul operand is a norm weight, which model files store as F32;
        // the add operand is an F32 bias or a residual with the type of x
        const ggml_type type = nodes[0]->type;
        if (type != GGML_TYPE_F32 && type != GGML_TYPE_BF16) {
            return false;
        }

        if (nodes[j]->op == GGML_OP_MUL) {
            if (src->type != GGML_TYPE_F32) {
                return false;
            }
        } else if (src->type != GGML_TYPE_F32 && src->type != type) {
            return false;
        }

        if (nodes[j]->type != type) {
            return false;
        }
    }

    return true;
}

// SSM_CONV + UNARY (silu)
static bool ggml_metal_fusion_check_ssm_conv_silu(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);
    GGML_UNUSED(gf);
    GGML_UNUSED(node_idxs);
    GGML_UNUSED(idx);
    GGML_UNUSED(mode);

    const ggml_tensor * conv = nodes[0];
    const ggml_tensor * un   = nodes[1];

    if (conv->op != GGML_OP_SSM_CONV || un->op != GGML_OP_UNARY || un->src[0] != conv || un->src[1]) {
        return false;
    }

    if (ggml_get_unary_op(un) != GGML_UNARY_OP_SILU) {
        return false;
    }

    if (conv->type != GGML_TYPE_F32 || un->type != GGML_TYPE_F32 || !ggml_is_contiguous_rows(un)) {
        return false;
    }

    return true;
}

// ADD x N: each ADD reads the previous ADD as src0, and all addends must share layout and buffer
static bool ggml_metal_fusion_check_add_chain(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(gf);
    GGML_UNUSED(node_idxs);
    GGML_UNUSED(idx);
    GGML_ASSERT(fusion->ops.size() >= 2);

    for (int j = 1; j < (int) fusion->ops.size(); j++) {
        if (nodes[j]->src[0] != nodes[j - 1]) {
            return false;
        }

        if (!ggml_are_same_layout(nodes[j]->src[1], nodes[j - 1]->src[1])) {
            return false;
        }

        if (!ggml_metal_fusion_same_buffer(nodes[j]->src[1], nodes[0]->src[1], mode)) {
            return false;
        }
    }

    return true;
}

// GATED_DELTA_NET + CPY: the trailing cpy scatters the gdn state snapshots into the recurrent
// cache, so the gdn kernel writes them straight to the cache and the cpy is elided.
// mirrors ggml_metal_op_can_fuse_gdn_cache (PR #25788). the gdn output has other consumers (the
// attn scores view), so unlike the other patterns this is not an elision chain: the structural
// checks live entirely in this callback (unsafe = true).
static bool ggml_metal_fusion_check_gdn_cache(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);
    GGML_UNUSED(gf);
    GGML_UNUSED(node_idxs);
    GGML_UNUSED(idx);

    const ggml_tensor * gdn = nodes[0];
    const ggml_tensor * cpy = nodes[1];

    // the kernel skips the snapshot tail, so the gdn output must not be a graph output
    if (gdn->type != GGML_TYPE_F32 || (gdn->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return false;
    }

    if (cpy->op != GGML_OP_CPY || (cpy->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return false;
    }

    const int64_t S_v      = gdn->src[2]->ne[0];
    const int64_t H        = gdn->src[2]->ne[1];
    const int64_t n_tokens = gdn->src[2]->ne[2];
    const int64_t n_seqs   = gdn->src[2]->ne[3];
    const int64_t K        = ggml_get_op_params_i32(gdn, 0);
    const size_t  tail_off = ggml_row_size(GGML_TYPE_F32, S_v * H * n_tokens * n_seqs);

    const int64_t D         = S_v * S_v * H;
    const int64_t n_written = std::min<int64_t>(n_tokens, K);

    const ggml_tensor * src = cpy->src[0]; // gdn snapshot tail view
    const ggml_tensor * dst = cpy->src[1]; // cache view

    // src must be this gdn's snapshot tail (contiguous, at the tail offset)
    if (src->op != GGML_OP_VIEW || src->view_src != gdn ||
        src->view_offs != tail_off || !ggml_is_contiguous(src)) {
        return false;
    }

    const int64_t expected_ne[GGML_MAX_DIMS] = { D, n_seqs, n_written, 1 };
    if (dst->type != GGML_TYPE_F32 ||
        !std::equal(expected_ne, expected_ne + GGML_MAX_DIMS, dst->ne) ||
        dst->nb[0] != ggml_type_size(GGML_TYPE_F32) ||
        dst->nb[1] != ggml_row_size(GGML_TYPE_F32, D)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        // the cache must be allocated so the kernel can write straight to its buffer
        if (dst->data == nullptr) {
            return false;
        }
    }

    return true;
}

// MUL + SIN + SQR + MUL + ADD (snake activation)
static bool ggml_metal_fusion_check_snake(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);
    GGML_UNUSED(mode);
    GGML_UNUSED(gf);
    GGML_UNUSED(node_idxs);
    GGML_UNUSED(idx);

    const ggml_tensor * mul0     = nodes[0];
    const ggml_tensor * sin_node = nodes[1];
    const ggml_tensor * sqr      = nodes[2];
    const ggml_tensor * mul1     = nodes[3];
    const ggml_tensor * add      = nodes[4];

    // x carries the full activation shape, a is the broadcast operand
    const ggml_tensor * x = ggml_are_same_shape(mul0, mul0->src[0]) ? mul0->src[0] : mul0->src[1];
    const ggml_tensor * a = (x == mul0->src[0]) ? mul0->src[1] : mul0->src[0];

    // mul1 reads sqr and inv_b in either operand order
    const ggml_tensor * inv_b = (mul1->src[0] == sqr) ? mul1->src[1] : mul1->src[0];

    // closure check: the trailing add reads the same x as the leading mul
    const ggml_tensor * x_in_add = (add->src[0] == mul1) ? add->src[1] : add->src[0];

    // x is in the supported whitelist and every chain intermediate shares x's type.
    // a and inv_b bind as device const float * in the kernel, so they stay F32.
    const bool types_ok =
        (x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_F16 || x->type == GGML_TYPE_BF16) &&
        (a->type    == GGML_TYPE_F32) && (inv_b->type    == GGML_TYPE_F32) &&
        (mul0->type == x->type)       && (sin_node->type == x->type) &&
        (sqr->type  == x->type)       && (mul1->type     == x->type) &&
        (add->type  == x->type);

    // a / inv_b collapse to [1, C, 1, 1], x and add stay 2D
    const bool shape_ok = ggml_are_same_shape(a, inv_b) && a->ne[0] == 1 && a->ne[1] == x->ne[1];
    const bool dim_ok =
        (x->ne[2]     == 1) && (x->ne[3]     == 1) &&
        (add->ne[2]   == 1) && (add->ne[3]   == 1) &&
        (a->ne[2]     == 1) && (a->ne[3]     == 1) &&
        (inv_b->ne[2] == 1) && (inv_b->ne[3] == 1);

    // kernel reads x[idx] and a[c] / inv_b[c] linearly, so every operand is contiguous
    const bool contig_ok =
        ggml_is_contiguous(x) && ggml_is_contiguous(add) &&
        ggml_is_contiguous(a) && ggml_is_contiguous(inv_b);

    return types_ok && shape_ok && dim_ok && contig_ok && x_in_add == x;
}

#define GGML_METAL_TOPK_MOE_MAX_EXPERTS 1024

static const std::vector<ggml_op> ops_topk_moe = {
    GGML_OP_SOFT_MAX, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS
};
static const std::vector<ggml_op> ops_topk_moe_scale = {
    GGML_OP_SOFT_MAX, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS, GGML_OP_SCALE
};
static const std::vector<ggml_op> ops_topk_moe_norm = {
    GGML_OP_SOFT_MAX, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE
};
static const std::vector<ggml_op> ops_topk_moe_norm_scale = {
    GGML_OP_SOFT_MAX, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE, GGML_OP_SCALE
};
static const std::vector<ggml_op> ops_topk_moe_norm_bias = {
    GGML_OP_SOFT_MAX, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_SCALE, GGML_OP_DIV, GGML_OP_RESHAPE
};
static const std::vector<ggml_op> ops_topk_moe_norm_scale_bias = {
    GGML_OP_SOFT_MAX, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_SCALE, GGML_OP_DIV, GGML_OP_RESHAPE, GGML_OP_SCALE
};

static const std::vector<ggml_op> ops_topk_moe_sp = {
    GGML_OP_UNARY, GGML_OP_SQRT, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS
};
static const std::vector<ggml_op> ops_topk_moe_sp_scale = {
    GGML_OP_UNARY, GGML_OP_SQRT, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS, GGML_OP_SCALE
};
static const std::vector<ggml_op> ops_topk_moe_sp_norm = {
    GGML_OP_UNARY, GGML_OP_SQRT, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE
};
static const std::vector<ggml_op> ops_topk_moe_sp_norm_scale = {
    GGML_OP_UNARY, GGML_OP_SQRT, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE, GGML_OP_SCALE
};
static const std::vector<ggml_op> ops_topk_moe_sp_norm_bias = {
    GGML_OP_UNARY, GGML_OP_SQRT, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_SCALE, GGML_OP_DIV, GGML_OP_RESHAPE
};
static const std::vector<ggml_op> ops_topk_moe_sp_norm_scale_bias = {
    GGML_OP_UNARY, GGML_OP_SQRT, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_SCALE, GGML_OP_DIV, GGML_OP_RESHAPE, GGML_OP_SCALE
};

static const std::vector<ggml_op> ops_topk_moe_sig = {
    GGML_OP_UNARY, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS
};
static const std::vector<ggml_op> ops_topk_moe_sig_scale = {
    GGML_OP_UNARY, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS, GGML_OP_SCALE
};
static const std::vector<ggml_op> ops_topk_moe_sig_norm = {
    GGML_OP_UNARY, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE
};
static const std::vector<ggml_op> ops_topk_moe_sig_norm_scale = {
    GGML_OP_UNARY, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE, GGML_OP_SCALE
};
static const std::vector<ggml_op> ops_topk_moe_sig_norm_bias = {
    GGML_OP_UNARY, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_SCALE, GGML_OP_DIV, GGML_OP_RESHAPE
};
static const std::vector<ggml_op> ops_topk_moe_sig_norm_scale_bias = {
    GGML_OP_UNARY, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_SCALE, GGML_OP_DIV, GGML_OP_RESHAPE, GGML_OP_SCALE
};

static bool ggml_metal_fusion_check_topk_moe(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_ASSERT(fusion->ops.size() >= 3);
    GGML_UNUSED(nodes);

    const int n_ops = (int) fusion->ops.size();

    bool with_norm = false;
    for (int j = 0; j < n_ops; ++j) {
        with_norm |= fusion->ops[j] == GGML_OP_SUM_ROWS;
    }
    const bool with_scale = fusion->ops[n_ops - 1] == GGML_OP_SCALE;

    // the fusion table operates on the non-empty node sequence; the raw graph also
    // contains the RESHAPE/VIEW nodes that the fused kernel elides.
    const std::vector<ggml_op> & ops_all = fusion->ops_all;

    const int raw_start = node_idxs[idx];
    int       raw_end   = node_idxs[idx + n_ops - 1];

    // the norm variant ends with a RESHAPE that the non-empty sequence filters out;
    // include it so the output use-count check sees the real final routing tensor
    if (with_norm && !with_scale) {
        if (raw_end + 1 >= gf->n_nodes) {
            return false;
        }
        const ggml_tensor * trailing_reshape = gf->nodes[raw_end + 1];
        if (trailing_reshape->op != GGML_OP_RESHAPE || trailing_reshape->src[0] != gf->nodes[raw_end]) {
            return false;
        }
        raw_end++;
    }

    const int raw_count = raw_end - raw_start + 1;
    if (raw_count != (int) ops_all.size()) {
        return false;
    }

    int raw_idxs[GGML_METAL_FUSION_MAX];
    for (int i = 0; i < raw_count; ++i) {
        raw_idxs[i] = raw_start + i;
        if (gf->nodes[raw_start + i]->op != ops_all[i]) {
            return false;
        }
    }

    const ggml_tensor * first = gf->nodes[raw_start];
    const ggml_tensor * out   = gf->nodes[raw_end];

    // the unary chains start at the sigmoid or the softplus node and rank biased scores
    const bool with_unary = first->op == GGML_OP_UNARY;
    const bool with_sp    = with_unary && ggml_get_unary_op(first) == GGML_UNARY_OP_SOFTPLUS;
    const bool with_sig   = with_unary && ggml_get_unary_op(first) == GGML_UNARY_OP_SIGMOID;

    if (with_unary && !with_sp && !with_sig) {
        return false;
    }

    const ggml_tensor * probs;          // the scoring output
    const ggml_tensor * scores;         // the node the argsort ranks (adds the bias for the unary chains)
    const ggml_tensor * probs_reshaped;
    const ggml_tensor * argsort;
    const ggml_tensor * ids;
    const ggml_tensor * get_rows;
    const ggml_tensor * logits = first->src[0];
    int ids_off;

    if (with_unary) {
        // the softplus chains add a SQRT node, the sigmoid chains start at the sigmoid node
        const int base = with_sp ? 1 : 0;

        probs          = gf->nodes[raw_start + base + 0];
        probs_reshaped = gf->nodes[raw_start + base + 1];
        scores         = gf->nodes[raw_start + base + 2];
        argsort        = gf->nodes[raw_start + base + 3];
        ids            = gf->nodes[raw_start + base + 4];
        get_rows       = gf->nodes[raw_start + base + 5];
        ids_off        = base + 4;

        if (scores->op != GGML_OP_ADD || scores->src[0] != probs ||
            (with_sp && (probs->op != GGML_OP_SQRT || probs->src[0] != first))) {
            return false;
        }

        // the selection bias is a per-expert vector shared by all rows
        const ggml_tensor * bias = scores->src[1];
        if (bias->type != GGML_TYPE_F32 || scores->type != GGML_TYPE_F32 || !ggml_is_contiguous(bias) ||
            bias->ne[0] != probs->ne[0] || bias->ne[1] != 1 || bias->ne[2] != 1 || bias->ne[3] != 1) {
            return false;
        }
    } else {
        probs          = first;
        scores         = first;
        probs_reshaped = gf->nodes[raw_start + 1];
        argsort        = gf->nodes[raw_start + 2];
        ids            = gf->nodes[raw_start + 3];
        get_rows       = gf->nodes[raw_start + 4];
        ids_off        = 3;

        // the fused kernel implements plain softmax only
        float scale    = 1.0f;
        float max_bias = 0.0f;
        memcpy(&scale,    ((const int32_t *) first->op_params) + 0, sizeof(scale));
        memcpy(&max_bias, ((const int32_t *) first->op_params) + 1, sizeof(max_bias));
        if (scale != 1.0f || max_bias != 0.0f || first->src[1] || first->src[2]) {
            return false;
        }
    }

    if (logits->type != GGML_TYPE_F32 || probs->type != GGML_TYPE_F32 ||
        out->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32) {
        return false;
    }

    const int64_t n_expert      = logits->ne[0];
    const int64_t n_tokens      = logits->ne[1];
    const int64_t n_expert_used = ids->ne[0];

    // note: n_tokens == 0 (no-output batch) must match so that the packing stays shape-independent
    if (n_expert <= 0 || n_expert_used <= 0 || n_expert_used > n_expert ||
        n_expert > GGML_METAL_TOPK_MOE_MAX_EXPERTS || n_expert_used > GGML_METAL_TOPK_MOE_MAX_EXPERTS) {
        return false;
    }

    if (logits->ne[2] != 1 || logits->ne[3] != 1 ||
        ids->ne[1] != n_tokens || ids->ne[2] != 1 || ids->ne[3] != 1 ||
        out->ne[0] != 1 || out->ne[1] != n_expert_used || out->ne[2] != n_tokens || out->ne[3] != 1) {
        return false;
    }

    if (!ggml_is_contiguous(logits) || !ggml_is_contiguous(out) ||
        ids->nb[0] != ggml_type_size(GGML_TYPE_I32) ||
        ids->nb[1] != ggml_type_size(GGML_TYPE_I32) * n_expert) {
        return false;
    }

    // the top-k gathers the unbiased scores, the argsort ranks the biased ones
    if (probs_reshaped->src[0] != probs || argsort->src[0] != scores ||
        ids->src[0] != argsort || get_rows->src[0] != probs_reshaped || get_rows->src[1] != ids) {
        return false;
    }

    if (with_norm) {
        const int norm_off = with_unary ? 6 + (with_sp ? 1 : 0) : 5;

        const ggml_tensor * weights_reshaped = gf->nodes[raw_start + norm_off + 0];
        const ggml_tensor * sum_rows         = gf->nodes[raw_start + norm_off + 1];
        const ggml_tensor * denom            = gf->nodes[raw_start + norm_off + 2];
        const ggml_tensor * div              = gf->nodes[raw_start + norm_off + 3];
        const ggml_tensor * out_reshaped     = gf->nodes[raw_start + norm_off + 4];

        if (weights_reshaped->src[0] != get_rows || sum_rows->src[0] != weights_reshaped ||
            denom->src[0] != sum_rows || div->src[0] != weights_reshaped || div->src[1] != denom ||
            out_reshaped->src[0] != div) {
            return false;
        }

        // the kernel applies the sum adjustment as a lower clamp or an additive bias, never a scale
        if (denom->op == GGML_OP_SCALE && ggml_get_op_params_f32(denom, 0) != 1.0f) {
            return false;
        }

        if (with_scale && out->src[0] != out_reshaped) {
            return false;
        }
    } else if (with_scale && out->src[0] != get_rows) {
        return false;
    }

    const int outputs[2] = { raw_start + ids_off, raw_end };
    if (!ggml_can_fuse_subgraph_ext(gf, raw_idxs, raw_count, ops_all.data(), outputs, 2)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        if (!logits->data || !out->data || !ids->data) {
            return false;
        }
    }

    return true;
}

#define GGML_METAL_MOE_REDUCE_MAX_EXPERTS 16

struct ggml_metal_moe_reduce_match {
    const ggml_tensor * experts;
    const ggml_tensor * weights;
    const ggml_tensor * dst;
    int node_count;
};

static bool ggml_metal_fusion_match_moe_reduce(
        const ggml_cgraph * gf, int node_idx, const std::vector<ggml_op> & ops_all,
        ggml_metal_moe_reduce_match * match) {
    if (match == nullptr || node_idx < 0 || node_idx + (int) ops_all.size() > gf->n_nodes) {
        return false;
    }

    const ggml_tensor * mul = gf->nodes[node_idx];
    if (mul->op != GGML_OP_MUL || mul->type != GGML_TYPE_F32) {
        return false;
    }

    // MUL, then one VIEW per expert, then one ADD per additional expert
    const int raw_count     = (int) ops_all.size();
    const int n_expert_used = raw_count / 2;

    if (n_expert_used < 2 || n_expert_used > GGML_METAL_MOE_REDUCE_MAX_EXPERTS ||
        raw_count != 2 * n_expert_used) {
        return false;
    }

    int n_views = 0;
    while (node_idx + 1 + n_views < gf->n_nodes &&
           gf->nodes[node_idx + 1 + n_views]->op == GGML_OP_VIEW) {
        n_views++;
    }

    if (n_views != n_expert_used) {
        return false;
    }

    for (int i = n_expert_used + 1; i < raw_count; ++i) {
        if (gf->nodes[node_idx + i]->op != GGML_OP_ADD) {
            return false;
        }
    }

    int raw_idxs[GGML_METAL_FUSION_MAX];
    for (int i = 0; i < raw_count; ++i) {
        raw_idxs[i] = node_idx + i;
        if (gf->nodes[node_idx + i]->op != ops_all[i]) {
            return false;
        }
    }

    const ggml_tensor * experts = mul->src[0];
    const ggml_tensor * weights = mul->src[1];
    const ggml_tensor * dst     = gf->nodes[node_idx + raw_count - 1];

    if (experts->type != GGML_TYPE_F32 || weights->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }

    const int64_t n_embd   = experts->ne[0];
    const int64_t n_tokens = experts->ne[2];

    // note: n_tokens == 0 (no-output batch) must match so that the packing stays shape-independent
    if (n_embd <= 0 || experts->ne[1] != n_expert_used || experts->ne[3] != 1 ||
        weights->ne[0] != 1 || weights->ne[1] != n_expert_used || weights->ne[2] != n_tokens || weights->ne[3] != 1 ||
        dst->ne[0] != n_embd || dst->ne[1] != n_tokens || dst->ne[2] != 1 || dst->ne[3] != 1) {
        return false;
    }

    if (!ggml_is_contiguous(experts) || !ggml_is_contiguous(weights) || !ggml_is_contiguous(dst)) {
        return false;
    }

    for (int i = 1; i <= n_expert_used; ++i) {
        const ggml_tensor * view = gf->nodes[node_idx + i];
        if (view->view_src != mul || view->src[0] != mul ||
            view->view_offs != (size_t) (i - 1) * mul->nb[1] ||
            view->ne[0] != n_embd || view->ne[1] != n_tokens ||
            view->nb[1] != mul->nb[2]) {
            return false;
        }
    }

    const ggml_tensor * prev_add = nullptr;
    for (int j = 1; j < n_expert_used; ++j) {
        const ggml_tensor * add = gf->nodes[node_idx + n_expert_used + j];
        const ggml_tensor * rhs = gf->nodes[node_idx + j + 1];
        const ggml_tensor * lhs = j == 1 ? gf->nodes[node_idx + 1] : prev_add;
        if (add->src[0] != lhs || add->src[1] != rhs) {
            return false;
        }
        prev_add = add;
    }

    const int outputs[1] = { node_idx + raw_count - 1 };
    if (!ggml_can_fuse_subgraph_ext(gf, raw_idxs, raw_count, ops_all.data(), outputs, 1)) {
        return false;
    }

    match->experts    = experts;
    match->weights    = weights;
    match->dst        = dst;
    match->node_count = raw_count;
    return true;
}

static bool ggml_metal_fusion_check_moe_reduce(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(nodes);

    ggml_metal_moe_reduce_match match;
    if (!ggml_metal_fusion_match_moe_reduce(gf, node_idxs[idx], fusion->ops_all, &match)) {
        return false;
    }

    if ((int) fusion->ops.size() != match.experts->ne[1]) {
        return false;
    }

    const int raw_end = node_idxs[idx] + match.node_count - 1;
    if (node_idxs[idx + (int) fusion->ops.size() - 1] != raw_end) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        if (!match.experts->data || !match.weights->data || !match.dst->data) {
            return false;
        }

        // the fused kernel reads experts and weights while writing dst, so dst must not overlap either input
        if (ggml_metal_fusion_overlap(match.dst, match.experts) || ggml_metal_fusion_overlap(match.dst, match.weights)) {
            return false;
        }
    }

    return true;
}

// true if t is or views a tensor in a buffer marked as weights, such as a bias; the model loader marks its buffers before
// any graph is optimized, and tensors in unmarked or not yet allocated buffers count as non-weights in both phases
static bool ggml_metal_tensor_is_weight(const struct ggml_tensor * t) {
    const ggml_tensor * base = t->view_src != NULL ? t->view_src : t;

    return base->buffer != NULL && ggml_backend_buffer_get_usage(base->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
}

static const struct ggml_tensor * ggml_metal_mul_mat_add_operand(const struct ggml_tensor * mm, const struct ggml_tensor * add) {
    if (add->op != GGML_OP_ADD || (add->src[0] == mm) == (add->src[1] == mm)) {
        return NULL;
    }

    const ggml_tensor * other = add->src[0] == mm ? add->src[1] : add->src[0];

    const bool ok = other->type == GGML_TYPE_F32 && add->type == GGML_TYPE_F32 && !ggml_metal_tensor_is_weight(other);

    return ok ? other : NULL;
}

static const struct ggml_tensor * ggml_metal_mul_mat_add_residual(const struct ggml_tensor * mm, const struct ggml_tensor * add) {
    const ggml_tensor * res = ggml_metal_mul_mat_add_operand(mm, add);

    const bool ok = res != NULL && ggml_are_same_shape(res, mm) &&
        ggml_is_contiguous(res) && ggml_is_contiguous(mm) && ggml_is_contiguous(add);

    return ok ? res : NULL;
}

// MUL_MAT + ADD of an f32 non-weight: the reorder packs it without reading row counts, so ubatch sizes share one order;
// the encoder fuses only a same-shape residual in the few-row MMA store, which the sum may overlap only in place
static bool ggml_metal_fusion_check_hc_post_sigmoid(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);
    GGML_UNUSED(gf);
    GGML_UNUSED(node_idxs);
    GGML_UNUSED(idx);
    GGML_UNUSED(mode);

    const ggml_tensor * sig   = nodes[0];
    const ggml_tensor * scale = nodes[1];
    const ggml_tensor * post  = nodes[2];

    if (ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID) {
        return false;
    }

    if (sig->src[0]->type != GGML_TYPE_F32 || sig->type != GGML_TYPE_F32 ||
        scale->type != GGML_TYPE_F32 || post->type != GGML_TYPE_F32) {
        return false;
    }

    if (scale->src[0] != sig) {
        return false;
    }

    const float s = ggml_get_op_params_f32(scale, 0);
    const float b = ggml_get_op_params_f32(scale, 1);
    if (s != 2.0f || b != 0.0f) {
        return false;
    }

    // nocomb DSV4_HC_POST consuming scale output as src[2]
    if (post->src[2] != scale || post->src[3] != nullptr) {
        return false;
    }

    if (post->src[1]->ne[1] != 4) {
        return false;
    }

    return true;
}

static bool ggml_metal_fusion_check_hc_post_sigmoid_rms_norm_mul(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    const ggml_tensor * sig   = nodes[0];
    const ggml_tensor * scale = nodes[1];
    const ggml_tensor * post  = nodes[2];
    const ggml_tensor * rms   = nodes[3];
    const ggml_tensor * mul   = nodes[4];

    if (ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID) {
        return false;
    }
    if (scale->src[0] != sig || ggml_get_op_params_f32(scale, 0) != 2.0f || ggml_get_op_params_f32(scale, 1) != 0.0f) {
        return false;
    }
    if (post->src[2] != scale || post->src[3] != nullptr || post->src[1]->ne[1] != 4) {
        return false;
    }
    if (rms->src[0] != post) {
        return false;
    }
    if (mul->src[0] != rms && mul->src[1] != rms) {
        return false;
    }
    const ggml_tensor * x        = post->src[0];
    const ggml_tensor * residual = post->src[1];
    const ggml_tensor * inject   = sig->src[0];
    const ggml_tensor * w_norm   = (mul->src[0] == rms) ? mul->src[1] : mul->src[0];
    if (!x || !residual || !inject || !w_norm) {
        return false;
    }
    if (inject->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32 || residual->type != GGML_TYPE_F32 ||
        w_norm->type != GGML_TYPE_F32 || post->type != GGML_TYPE_F32 || rms->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32) {
        return false;
    }
    if ((x->ne[0] & 3) != 0 || x->ne[0] <= 0 || x->ne[2] != 1 || x->ne[3] != 1 ||
        residual->ne[0] != x->ne[0] || residual->ne[2] != x->ne[1] || residual->ne[3] != 1 ||
        post->ne[0] != x->ne[0] || post->ne[1] != 4 || post->ne[2] != x->ne[1] || post->ne[3] != 1 ||
        mul->ne[0] != x->ne[0] || mul->ne[1] != 4 || mul->ne[2] != x->ne[1] || mul->ne[3] != 1 ||
        w_norm->ne[0] != x->ne[0] || (w_norm->ne[1] != 1 && w_norm->ne[1] != 4) || w_norm->ne[2] != 1 || w_norm->ne[3] != 1) {
        return false;
    }
    if (x->nb[0] != sizeof(float) || residual->nb[0] != sizeof(float) || w_norm->nb[0] != sizeof(float) ||
        post->nb[0] != sizeof(float) || mul->nb[0] != sizeof(float) ||
        (x->nb[1] & 15) != 0 || (residual->nb[1] & 15) != 0 || (residual->nb[2] & 15) != 0 ||
        (w_norm->nb[1] & 15) != 0 || (post->nb[1] & 15) != 0 || (post->nb[2] & 15) != 0 ||
        (mul->nb[1] & 15) != 0 || (mul->nb[2] & 15) != 0) {
        return false;
    }

    const int raw0 = node_idxs[idx];
    for (int k = 1; k < 5; ++k) {
        if (node_idxs[idx + k] != raw0 + k) {
            return false;
        }
    }
    const int outputs[2] = { raw0 + 2, raw0 + 4 };
    if (!ggml_can_fuse_subgraph_ext(gf, node_idxs + idx, 5, fusion->ops.data(), outputs, 2)) {
        return false;
    }
    if (mode == GGML_METAL_FUSION_FULL) {
        if (ggml_metal_fusion_overlap(mul, post) || ggml_metal_fusion_overlap(mul, x) ||
            ggml_metal_fusion_overlap(mul, residual) || ggml_metal_fusion_overlap(mul, inject) ||
            ggml_metal_fusion_overlap(mul, w_norm) || ggml_metal_fusion_overlap(post, x) ||
            ggml_metal_fusion_overlap(post, inject) || ggml_metal_fusion_overlap(post, w_norm)) {
            return false;
        }
    }
    return true;
}

static bool ggml_metal_fusion_check_mul_mat_add(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(gf);
    GGML_UNUSED(node_idxs);
    GGML_UNUSED(idx);
    GGML_UNUSED(fusion);

    const ggml_tensor * mm  = nodes[0];
    const ggml_tensor * add = nodes[1];

    if (ggml_get_src_scale(mm, 0) != nullptr) {
        return false;
    }

    if (ggml_metal_mul_mat_add_operand(mm, add) == nullptr ||
        !ggml_metal_op_mul_mat_may_use_mma(mm)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_STRUCTURAL) {
        return true;
    }

    const ggml_tensor * res = ggml_metal_mul_mat_add_residual(mm, add);

    if (res == nullptr || !ggml_metal_op_mul_mat_use_mma(mm)) {
        return false;
    }

    return !ggml_metal_fusion_overlap(add, mm->src[0]) && !ggml_metal_fusion_overlap(add, mm->src[1]) &&
        (add->data == res->data || !ggml_metal_fusion_overlap(add, res));
}

static bool ggml_metal_fusion_check_shexp_gate_add(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);
    GGML_UNUSED(mode);

    const ggml_tensor * sig = nodes[0];
    const ggml_tensor * mul = nodes[1];
    const ggml_tensor * add = nodes[2];

    if (ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID) {
        return false;
    }

    const ggml_tensor * gate_in = sig->src[0];
    if (!gate_in || gate_in->type != GGML_TYPE_F32 || sig->type != GGML_TYPE_F32 ||
        mul->type != GGML_TYPE_F32 || add->type != GGML_TYPE_F32) {
        return false;
    }

    if (sig->ne[0] != 1 || sig->ne[2] != 1 || sig->ne[3] != 1 ||
        !ggml_is_contiguous(gate_in) || !ggml_is_contiguous(sig)) {
        return false;
    }

    const ggml_tensor * shexp = (mul->src[1] == sig) ? mul->src[0] : (mul->src[0] == sig ? mul->src[1] : nullptr);
    if (!shexp || shexp->type != GGML_TYPE_F32 || !ggml_is_contiguous(shexp) ||
        shexp->ne[1] != sig->ne[1] || shexp->ne[2] != 1 || shexp->ne[3] != 1) {
        return false;
    }

    const ggml_tensor * moe = (add->src[1] == mul) ? add->src[0] : (add->src[0] == mul ? add->src[1] : nullptr);
    if (!moe || moe->type != GGML_TYPE_F32 || !ggml_is_contiguous(moe) || !ggml_is_contiguous(add) ||
        !ggml_are_same_shape(moe, shexp) || !ggml_are_same_shape(add, shexp)) {
        return false;
    }

    const int raw0 = node_idxs[idx];
    if (node_idxs[idx + 1] != raw0 + 1 || node_idxs[idx + 2] != raw0 + 2) {
        return false;
    }

    const int outputs[1] = { node_idxs[idx + 2] };
    return ggml_can_fuse_subgraph_ext(gf, node_idxs + idx, 3, fusion->ops.data(), outputs, 1);
}

static bool ggml_metal_fusion_check_gdn_gate(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(mode);

    const ggml_tensor * add = nodes[0];
    const ggml_tensor * sp  = nodes[1];
    const ggml_tensor * mul = nodes[2];

    if (ggml_get_unary_op(sp) != GGML_UNARY_OP_SOFTPLUS) {
        return false;
    }

    const ggml_tensor * alpha = add->src[0];
    const ggml_tensor * dt    = add->src[1];
    const ggml_tensor * a     = mul->src[1];
    if (!alpha || !dt || !a || sp->src[0] != add || mul->src[0] != sp) {
        return false;
    }

    if (alpha->type != GGML_TYPE_F32 || dt->type != GGML_TYPE_F32 || a->type != GGML_TYPE_F32 ||
        add->type != GGML_TYPE_F32 || sp->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32) {
        return false;
    }

    if (alpha->ne[3] != 1 || alpha->nb[0] != sizeof(float) ||
        !ggml_is_contiguous(dt) || !ggml_is_contiguous(a) || !ggml_is_contiguous(mul)) {
        return false;
    }

    if (dt->ne[0] != alpha->ne[0] || dt->ne[1] != 1 || dt->ne[2] != 1 || dt->ne[3] != 1 ||
        a->ne[0]  != alpha->ne[0] || a->ne[1]  != 1 || a->ne[2]  != 1 || a->ne[3]  != 1) {
        return false;
    }

    const int raw0 = node_idxs[idx];
    if (node_idxs[idx + 1] != raw0 + 1 || node_idxs[idx + 2] != raw0 + 2) {
        return false;
    }

    const int outputs[1] = { node_idxs[idx + 2] };
    return ggml_can_fuse_subgraph_ext(gf, node_idxs + idx, 3, fusion->ops.data(), outputs, 1);
}

static bool ggml_metal_fusion_check_hc_scale_silu(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(mode);

    const ggml_tensor * scale = nodes[0];
    const ggml_tensor * silu  = nodes[1];

    if (ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU) {
        return false;
    }

    if (ggml_get_op_params_f32(scale, 1) != 0.0f) {
        return false; // bias must be 0
    }

    const ggml_tensor * src = scale->src[0];
    if (!src || src->type != GGML_TYPE_F32 || scale->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32) {
        return false;
    }

    if (scale->ne[2] != 1 || scale->ne[3] != 1 || silu->ne[2] != 1 || silu->ne[3] != 1 ||
        !ggml_is_contiguous(src) || !ggml_is_contiguous(scale) || !ggml_is_contiguous(silu)) {
        return false;
    }

    const ggml_tensor * s_in = silu->src[0];
    if (s_in == scale) {
        if (!ggml_are_same_shape(silu, scale)) {
            return false;
        }
    } else if (s_in && s_in->op == GGML_OP_VIEW && s_in->view_src == scale &&
               s_in->view_offs == 0 && s_in->ne[0] <= scale->ne[0] &&
               s_in->ne[1] == scale->ne[1] && s_in->nb[0] == sizeof(float) && s_in->nb[1] == scale->nb[1]) {
        // prefix slice view of scaled tensor (e.g. lo = lo_inject[0..n_lo-1])
    } else {
        return false;
    }

    const int raw_start = node_idxs[idx];
    const int raw_end   = node_idxs[idx + 1];
    const int raw_count = raw_end - raw_start + 1;
    if (raw_count != (int) fusion->ops_all.size()) {
        return false;
    }
    int raw_idxs[4];
    for (int i = 0; i < raw_count; ++i) {
        raw_idxs[i] = raw_start + i;
        if (gf->nodes[raw_start + i]->op != fusion->ops_all[i]) {
            return false;
        }
    }

    // Both scale and silu outputs remain valid (scale output feeds inject view)
    const int outputs[2] = { raw_start, raw_end };
    return ggml_can_fuse_subgraph_ext(gf, raw_idxs, raw_count, fusion->ops_all.data(), outputs, 2);
}

// RMS_NORM + MUL(w) + UNARY(sigmoid, gate) + MUL (Gated Delta Net build_norm_gated)
static bool ggml_metal_fusion_check_rms_norm_mul_sigmoid_mul(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(mode);

    const ggml_tensor * norm = nodes[0];
    const ggml_tensor * mulw = nodes[1];
    const ggml_tensor * sig  = nodes[2];
    const ggml_tensor * mulg = nodes[3];

    if (norm->op != GGML_OP_RMS_NORM || ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID) {
        return false;
    }

    if (norm->type != GGML_TYPE_F32 || mulw->type != GGML_TYPE_F32 ||
        sig->type  != GGML_TYPE_F32 || mulg->type != GGML_TYPE_F32) {
        return false;
    }

    if (!ggml_are_same_shape(norm, mulw) || !ggml_are_same_shape(norm, sig) || !ggml_are_same_shape(norm, mulg)) {
        return false;
    }

    if (mulw->src[0] != norm && mulw->src[1] != norm) {
        return false;
    }
    if (!((mulg->src[0] == mulw && mulg->src[1] == sig) || (mulg->src[1] == mulw && mulg->src[0] == sig))) {
        return false;
    }

    const ggml_tensor * w = (mulw->src[0] == norm) ? mulw->src[1] : mulw->src[0];
    const ggml_tensor * g = sig->src[0];
    if (!w || !g || w->type != GGML_TYPE_F32 || g->type != GGML_TYPE_F32) {
        return false;
    }

    if (!ggml_is_contiguous_rows(norm->src[0]) ||
        !ggml_is_contiguous_rows(w) || w->ne[0] != norm->ne[0] ||
        !ggml_is_contiguous_rows(g) || g->ne[0] != norm->ne[0]) {
        return false;
    }

    const int raw_start = node_idxs[idx];
    const int raw_end   = node_idxs[idx + 3];
    const int raw_count = raw_end - raw_start + 1;
    if (raw_count != (int) fusion->ops_all.size() || raw_count > GGML_METAL_FUSION_MAX) {
        return false;
    }
    for (int i = 0; i < raw_count; ++i) {
        const ggml_tensor * nd = gf->nodes[raw_start + i];
        if (nd->op != fusion->ops_all[i]) {
            return false;
        }
        // Intervening VIEWs (e.g. z -> z_2d on qkvz) are read-only metadata views of an external tensor;
        // ensure they don't alias intermediate fused outputs (norm/mulw) and aren't graph outputs.
        if (nd->op == GGML_OP_VIEW) {
            if ((nd->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || nd->view_src == norm || nd->view_src == mulw) {
                return false;
            }
        }
    }

    const int comp_idxs[4] = { node_idxs[idx], node_idxs[idx + 1], node_idxs[idx + 2], node_idxs[idx + 3] };
    const ggml_op comp_ops[4] = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_UNARY, GGML_OP_MUL };
    const int outputs[1] = { raw_end };
    return ggml_can_fuse_subgraph_ext(gf, comp_idxs, 4, comp_ops, outputs, 1);
}

// UNARY(sigmoid) + MUL (contiguous same-shape F32 elementwise gate)
static bool ggml_metal_fusion_check_sigmoid_mul(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);
    GGML_UNUSED(gf);
    GGML_UNUSED(node_idxs);
    GGML_UNUSED(idx);
    GGML_UNUSED(mode);

    const ggml_tensor * sig = nodes[0];
    const ggml_tensor * mul = nodes[1];

    if (ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID) {
        return false;
    }

    const ggml_tensor * g = sig->src[0];
    const ggml_tensor * x = (mul->src[0] == sig) ? mul->src[1] : mul->src[0];
    if (!g || !x || g->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_are_same_shape(g, x) || !ggml_are_same_shape(x, mul)) {
        return false;
    }
    return ggml_is_contiguous(g) && ggml_is_contiguous(x) && ggml_is_contiguous(mul);
}

static bool ggml_metal_fusion_check_silu_mul(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);
    GGML_UNUSED(mode);

    const ggml_tensor * act = nodes[0];
    const ggml_tensor * mul = nodes[1];

    if (ggml_get_unary_op(act) != GGML_UNARY_OP_SILU) {
        return false;
    }
    if (ggml_node_get_use_count(gf, node_idxs[idx + 0]) != 1) {
        return false;
    }
    if (act->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32) {
        return false;
    }
    const ggml_tensor * g = act->src[0];
    const ggml_tensor * x = (mul->src[0] == act) ? mul->src[1] : mul->src[0];
    if (!g || !x || g->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_are_same_shape(g, x) || !ggml_are_same_shape(x, mul)) {
        return false;
    }
    return ggml_is_contiguous(g) && ggml_is_contiguous(x) && ggml_is_contiguous(mul);
}

// Fused MoE Q4_K MUL_MAT_ID(gate) + MUL_MAT_ID(up) + GLU(swiglu) (in either gate/up node order)
static bool ggml_metal_fusion_check_mul_mat_id_gate_up_swiglu(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);
    GGML_UNUSED(mode);

    const ggml_tensor * m0  = nodes[0];
    const ggml_tensor * m1  = nodes[1];
    const ggml_tensor * glu = nodes[2];

    if (m0->op != GGML_OP_MUL_MAT_ID || m1->op != GGML_OP_MUL_MAT_ID || glu->op != GGML_OP_GLU) {
        return false;
    }
    if (ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU) {
        return false;
    }
    // Only pure split SwiGLU (src[0]=gate, src[1]=up, not swapped, no clamp/alpha)
    if (glu->src[1] == nullptr) {
        return false;
    }
    const int32_t swapped = ggml_get_op_params_i32(glu, 1);
    if (swapped != 0) {
        return false;
    }
    const bool m0_is_gate = (glu->src[0] == m0 && glu->src[1] == m1);
    const bool m1_is_gate = (glu->src[0] == m1 && glu->src[1] == m0);
    if (!m0_is_gate && !m1_is_gate) {
        return false;
    }
    if (ggml_node_get_use_count(gf, node_idxs[idx + 0]) != 1 ||
        ggml_node_get_use_count(gf, node_idxs[idx + 1]) != 1) {
        return false;
    }
    if (m0->src[1] != m1->src[1] || m0->src[2] != m1->src[2]) {
        return false;
    }
    if (ggml_get_src_scale(m0, 0) != nullptr || ggml_get_src_scale(m1, 0) != nullptr) {
        return false;
    }
    const ggml_tensor * w0  = m0->src[0];
    const ggml_tensor * w1  = m1->src[0];
    const ggml_tensor * x   = m0->src[1];
    const ggml_tensor * ids = m0->src[2];
    if (!w0 || !w1 || !x || !ids) {
        return false;
    }
    const bool supported_w =
        (w0->type == GGML_TYPE_Q4_K || w0->type == GGML_TYPE_Q3_K || w0->type == GGML_TYPE_Q2_K) &&
        w0->type == w1->type;
    if (!supported_w ||
        x->type  != GGML_TYPE_F32  || ids->type != GGML_TYPE_I32 ||
        m0->type != GGML_TYPE_F32  || m1->type  != GGML_TYPE_F32 || glu->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_are_same_shape(w0, w1) || !ggml_are_same_stride(w0, w1)) {
        return false;
    }
    if (ggml_is_transposed(w0) || ggml_is_transposed(w1) || ggml_is_transposed(x)) {
        return false;
    }
    if (w0->ne[3] != 1 || x->ne[3] != 1) {
        return false;
    }
    // Decode / speculative verify regime (ne21 <= 16; >=17 uses grouped/MMA) with K >= 1024 (% 256 == 0)
    if (w0->ne[0] < 1024 || (w0->ne[0] % 256) != 0 || ids->ne[1] > 16) {
        return false;
    }
    if (!ggml_is_contiguous(glu)) {
        return false;
    }
    return true;
}

// Fused CONT(transposed [n_cols, channels]) + SSM_CONV(nc=4) + UNARY(silu):
// Reads channel-major cols directly with coalesced float4 loads, eliminating 30x CONT transpose dispatches/step!
static bool ggml_metal_fusion_check_cont_ssm_conv_silu(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);
    GGML_UNUSED(mode);

    const ggml_tensor * cont = nodes[0];
    const ggml_tensor * conv = nodes[1];
    const ggml_tensor * un   = nodes[2];

    if (cont->op != GGML_OP_CONT || conv->op != GGML_OP_SSM_CONV || un->op != GGML_OP_UNARY) {
        return false;
    }
    if (ggml_get_unary_op(un) != GGML_UNARY_OP_SILU) {
        return false;
    }
    if (conv->src[0] != cont || un->src[0] != conv) {
        return false;
    }
    if (ggml_node_get_use_count(gf, node_idxs[idx + 0]) != 1 ||
        ggml_node_get_use_count(gf, node_idxs[idx + 1]) != 1) {
        return false;
    }
    const ggml_tensor * src = cont->src[0];
    const ggml_tensor * c   = conv->src[1];
    if (!src || !c) {
        return false;
    }
    if (src->type != GGML_TYPE_F32 || c->type != GGML_TYPE_F32 ||
        cont->type != GGML_TYPE_F32 || conv->type != GGML_TYPE_F32 || un->type != GGML_TYPE_F32) {
        return false;
    }
    // Transposed 2D/3D F32 view: ne[0]=n_cols, ne[1]=channels (contiguous, nb[1]==4, %4==0), nb[0]%16==0
    if (src->ne[3] != 1 || cont->ne[3] != 1 || conv->ne[3] != 1) {
        return false;
    }
    if (src->ne[0] != cont->ne[0] || src->ne[1] != cont->ne[1] || src->ne[2] != cont->ne[2]) {
        return false;
    }
    if (src->nb[1] != sizeof(float) || src->nb[0] < (size_t) src->ne[1] * sizeof(float) || (src->nb[0] % 16) != 0) {
        return false;
    }
    if ((src->ne[1] % 4) != 0 || (src->nb[2] % 16) != 0) {
        return false;
    }
    if (c->ne[0] != 4 || c->ne[1] != src->ne[1] || !ggml_is_contiguous(c)) {
        return false;
    }
    if (!ggml_is_contiguous(un) || un->ne[0] != src->ne[1]) {
        return false;
    }
    return true;
}

// 7-op fused CONT(transpose) + SSM_CONV(nc=4) + SiLU + q_conv(RMS_NORM+SCALE) + k_conv(RMS_NORM+SCALE) (30x GDN!):
static bool ggml_metal_fusion_check_cont_ssm_conv_silu_qk_l2(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    const ggml_tensor * cont    = nodes[0];
    const ggml_tensor * conv    = nodes[1];
    const ggml_tensor * un      = nodes[2];
    const ggml_tensor * rms_q   = nodes[3];
    const ggml_tensor * scale_q = nodes[4];
    const ggml_tensor * rms_k   = nodes[5];
    const ggml_tensor * scale_k = nodes[6];

    if (cont->op != GGML_OP_CONT || conv->op != GGML_OP_SSM_CONV || un->op != GGML_OP_UNARY ||
        rms_q->op != GGML_OP_RMS_NORM || scale_q->op != GGML_OP_SCALE ||
        rms_k->op != GGML_OP_RMS_NORM || scale_k->op != GGML_OP_SCALE) {
        return false;
    }
    if (ggml_get_unary_op(un) != GGML_UNARY_OP_SILU) {
        return false;
    }
    if (conv->src[0] != cont || un->src[0] != conv || scale_q->src[0] != rms_q || scale_k->src[0] != rms_k) {
        return false;
    }
    if (ggml_get_op_params_f32(scale_q, 1) != 0.0f || ggml_get_op_params_f32(scale_k, 1) != 0.0f) {
        return false;
    }
    if (ggml_node_get_use_count(gf, node_idxs[idx + 0]) != 1 ||
        ggml_node_get_use_count(gf, node_idxs[idx + 1]) != 1 ||
        ggml_node_get_use_count(gf, node_idxs[idx + 3]) != 1 ||
        ggml_node_get_use_count(gf, node_idxs[idx + 5]) != 1) {
        return false;
    }
    const ggml_tensor * src = cont->src[0];
    const ggml_tensor * c   = conv->src[1];
    const ggml_tensor * qv  = rms_q->src[0];
    const ggml_tensor * kv  = rms_k->src[0];
    if (!src || !c || !qv || !kv) {
        return false;
    }
    if (src->type != GGML_TYPE_F32 || c->type != GGML_TYPE_F32 ||
        cont->type != GGML_TYPE_F32 || conv->type != GGML_TYPE_F32 || un->type != GGML_TYPE_F32 ||
        qv->type != GGML_TYPE_F32 || kv->type != GGML_TYPE_F32 ||
        rms_q->type != GGML_TYPE_F32 || scale_q->type != GGML_TYPE_F32 ||
        rms_k->type != GGML_TYPE_F32 || scale_k->type != GGML_TYPE_F32) {
        return false;
    }
    if (src->ne[3] != 1 || cont->ne[3] != 1 || conv->ne[3] != 1 ||
        src->ne[0] != cont->ne[0] || src->ne[1] != cont->ne[1] || src->ne[2] != cont->ne[2] ||
        src->nb[1] != sizeof(float) || src->nb[0] < (size_t) src->ne[1] * sizeof(float) || (src->nb[0] % 16) != 0 ||
        (src->ne[1] % 128) != 0 || (src->nb[2] % 16) != 0 ||
        c->ne[0] != 4 || c->ne[1] != src->ne[1] || !ggml_is_contiguous(c) ||
        !ggml_is_contiguous(un) || un->ne[0] != src->ne[1]) {
        return false;
    }
    // qv = VIEW(un, offs=0, [128, n_q, ne1, ne2]), kv = VIEW(un, offs=n_q*128*4, [128, n_k, ne1, ne2])
    if (qv->op != GGML_OP_VIEW || qv->view_src != un || qv->view_offs != 0 ||
        kv->op != GGML_OP_VIEW || kv->view_src != un ||
        qv->ne[0] != 128 || kv->ne[0] != 128 ||
        qv->ne[2] != un->ne[1] || qv->ne[3] != un->ne[2] ||
        kv->ne[2] != un->ne[1] || kv->ne[3] != un->ne[2] ||
        qv->nb[0] != sizeof(float) || qv->nb[1] != 128 * sizeof(float) || qv->nb[2] != un->nb[1] ||
        kv->nb[0] != sizeof(float) || kv->nb[1] != 128 * sizeof(float) || kv->nb[2] != un->nb[1] ||
        kv->view_offs != (size_t) qv->ne[1] * 128 * sizeof(float) ||
        (qv->ne[1] + kv->ne[1]) * 128 > un->ne[0] ||
        !ggml_is_contiguous(scale_q) || !ggml_is_contiguous(scale_k)) {
        return false;
    }
    const int raw_start = node_idxs[idx + 0];
    const int raw_end   = node_idxs[idx + 6];
    const int raw_count = raw_end - raw_start + 1;
    if (raw_count != (int) fusion->ops_all.size() || raw_count > GGML_METAL_FUSION_MAX) {
        return false;
    }
    for (int i = 0; i < raw_count; ++i) {
        const ggml_tensor * nd = gf->nodes[raw_start + i];
        if (nd->op != fusion->ops_all[i]) {
            return false;
        }
        if (nd->op == GGML_OP_VIEW) {
            if ((nd->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || nd->view_src == cont || nd->view_src == conv ||
                nd->view_src == rms_q || nd->view_src == rms_k) {
                return false;
            }
        }
    }
    if (mode == GGML_METAL_FUSION_FULL) {
        if (ggml_metal_fusion_overlap(un, scale_q) || ggml_metal_fusion_overlap(un, scale_k) ||
            ggml_metal_fusion_overlap(scale_q, scale_k) ||
            ggml_metal_fusion_overlap(un, src) || ggml_metal_fusion_overlap(un, c) ||
            ggml_metal_fusion_overlap(scale_q, src) || ggml_metal_fusion_overlap(scale_q, c) ||
            ggml_metal_fusion_overlap(scale_k, src) || ggml_metal_fusion_overlap(scale_k, c)) {
            return false;
        }
    }
    return true;
}

// Fused Q8_0 few-row MMA MUL_MAT(gate) + MUL_MAT(up) + GLU(swiglu) (e.g. 40x Qwen4 shared experts):
// Shares src1 (y) loads & mb MMA fragments across both gate and up, eliminating 80 dispatches/step!
static bool ggml_metal_fusion_check_mul_mat_q8_0_gate_up_swiglu(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);
    GGML_UNUSED(mode);

    const ggml_tensor * m0  = nodes[0];
    const ggml_tensor * m1  = nodes[1];
    const ggml_tensor * glu = nodes[2];

    if (m0->op != GGML_OP_MUL_MAT || m1->op != GGML_OP_MUL_MAT || glu->op != GGML_OP_GLU) {
        return false;
    }
    if (ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || glu->src[1] == nullptr) {
        return false;
    }
    if (ggml_get_op_params_i32(glu, 1) != 0) {
        return false;
    }
    const bool m0_is_gate = (glu->src[0] == m0 && glu->src[1] == m1);
    const bool m1_is_gate = (glu->src[0] == m1 && glu->src[1] == m0);
    if (!m0_is_gate && !m1_is_gate) {
        return false;
    }
    if (ggml_node_get_use_count(gf, node_idxs[idx + 0]) != 1 ||
        ggml_node_get_use_count(gf, node_idxs[idx + 1]) != 1) {
        return false;
    }
    if (m0->src[1] != m1->src[1]) {
        return false;
    }
    if (ggml_get_src_scale(m0, 0) != nullptr || ggml_get_src_scale(m1, 0) != nullptr) {
        return false;
    }
    const ggml_tensor * w0 = m0->src[0];
    const ggml_tensor * w1 = m1->src[0];
    const ggml_tensor * x  = m0->src[1];
    if (!w0 || !w1 || !x) {
        return false;
    }
    const bool is_q8 = (w0->type == GGML_TYPE_Q8_0 && w1->type == GGML_TYPE_Q8_0);
    const bool is_q4k = (w0->type == GGML_TYPE_Q4_K && w1->type == GGML_TYPE_Q4_K && (w0->ne[0] % 256) == 0);
    if ((!is_q8 && !is_q4k) ||
        x->type  != GGML_TYPE_F32  || m0->type != GGML_TYPE_F32 ||
        m1->type != GGML_TYPE_F32  || glu->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_are_same_shape(w0, w1) || !ggml_are_same_stride(w0, w1)) {
        return false;
    }
    if (!ggml_metal_op_mul_mat_may_use_mma(m0) || !ggml_metal_op_mul_mat_may_use_mma(m1)) {
        return false;
    }
    // Single-tile rt=1 (2 <= ne11 <= 8) with ne00 % 32 == 0 and ne12 == 1, ne13 == 1
    if (x->ne[1] < 2 || x->ne[1] > 8 || x->ne[2] != 1 || x->ne[3] != 1 || w0->ne[2] != 1 || w0->ne[3] != 1) {
        return false;
    }
    if (w0->ne[0] < 256 || (w0->ne[0] % 32) != 0 || !ggml_is_contiguous(glu)) {
        return false;
    }
    return true;
}

// Patch 0103 (M2): Prefill (ne11 >= 9) fused MUL_MAT(gate) + MUL_MAT(up) + GLU(swiglu)
// using Apple9 dual-pipe 0xcf MMA (FP32 pipe) + FP16 ALU dequant & SwiGLU epilogue.
// GGML_METAL_DUALPIPE_SWIGLU: 0=off, 1=F16 only (default ON, +18.7-21.8%), 2=F16+Q8_0+BF16.
static bool ggml_metal_fusion_check_mul_mat_dualpipe_swiglu(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);
    GGML_UNUSED(mode);

    static const int dp_mode = []() {
        const char * v = getenv("GGML_METAL_DUALPIPE_SWIGLU");
        if (!v || v[0] == '\0') return 1; // default ON for proven F16 (+18.7-21.8%)
        return atoi(v);
    }();
    if (dp_mode <= 0) {
        return false;
    }

    const ggml_tensor * m0  = nodes[0];
    const ggml_tensor * m1  = nodes[1];
    const ggml_tensor * glu = nodes[2];

    if (m0->op != GGML_OP_MUL_MAT || m1->op != GGML_OP_MUL_MAT || glu->op != GGML_OP_GLU) {
        return false;
    }
    if (ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || glu->src[1] == nullptr) {
        return false;
    }
    if (ggml_get_op_params_i32(glu, 1) != 0) {
        return false;
    }
    const bool m0_is_gate = (glu->src[0] == m0 && glu->src[1] == m1);
    const bool m1_is_gate = (glu->src[0] == m1 && glu->src[1] == m0);
    if (!m0_is_gate && !m1_is_gate) {
        return false;
    }
    if (ggml_node_get_use_count(gf, node_idxs[idx + 0]) != 1 ||
        ggml_node_get_use_count(gf, node_idxs[idx + 1]) != 1) {
        return false;
    }
    if (m0->src[1] != m1->src[1]) {
        return false;
    }
    if (ggml_get_src_scale(m0, 0) != nullptr || ggml_get_src_scale(m1, 0) != nullptr) {
        return false;
    }
    const ggml_tensor * w0 = m0->src[0];
    const ggml_tensor * w1 = m1->src[0];
    const ggml_tensor * x  = m0->src[1];
    if (!w0 || !w1 || !x) {
        return false;
    }
    const bool is_f16  = (w0->type == GGML_TYPE_F16  && w1->type == GGML_TYPE_F16);
    const bool is_more = (dp_mode >= 2) &&
        ((w0->type == GGML_TYPE_Q8_0 && w1->type == GGML_TYPE_Q8_0) ||
         (w0->type == GGML_TYPE_BF16 && w1->type == GGML_TYPE_BF16));
    if ((!is_f16 && !is_more) ||
        x->type != GGML_TYPE_F32 || m0->type != GGML_TYPE_F32 ||
        m1->type != GGML_TYPE_F32 || glu->type != GGML_TYPE_F32) {
        return false;
    }
    if (ggml_is_transposed(w0) || ggml_is_transposed(w1) || ggml_is_transposed(x)) {
        return false;
    }
    if (!ggml_are_same_shape(w0, w1) || !ggml_are_same_stride(w0, w1)) {
        return false;
    }
    if (x->nb[0] != sizeof(float) || !ggml_is_contiguous(glu)) {
        return false;
    }
    // Enforce contiguous inner weight stride & 16-byte float4 / 8-byte half4 alignment required by MSL loads
    if (w0->nb[0] != ggml_type_size(w0->type) ||
        (w0->nb[1] & 7) != 0 || ((uintptr_t) w0->data & 7) != 0 || ((uintptr_t) w1->data & 7) != 0 ||
        (x->nb[1] & 15) != 0 || ((uintptr_t) x->data & 15) != 0) {
        return false;
    }
    // Prefill batch (ne11 > 16) — strictly disjoint from few-row MMA (GGML_METAL_MMA_ROWS_MAX = 16)
    if (x->ne[1] <= 16 || x->ne[2] != 1 || x->ne[3] != 1 || w0->ne[2] != 1 || w0->ne[3] != 1) {
        return false;
    }
    if (w0->ne[0] < 64 || (w0->ne[0] % 32) != 0) {
        return false;
    }
    return true;
}

// Fused MUL_MAT(w_up, lo) + [RESHAPE...] + DSV4_HC_PRE(gated, hc=4):
// Eliminates 75x DSV4_HC_PRE dispatches & ~41 MB/step of hc_gate DRAM R+W traffic (direct register sigmoid-mix!)
static bool ggml_metal_fusion_check_mul_mat_dsv4_hc_pre_gated(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    const ggml_tensor * mm  = nodes[0];
    const ggml_tensor * pre = nodes[1];

    if (mm->op != GGML_OP_MUL_MAT || pre->op != GGML_OP_DSV4_HC_PRE) {
        return false;
    }
    if (ggml_get_op_params_i32(pre, 1) == 0) {
        return false; // must be gated DSV4_HC_PRE
    }
    if (ggml_get_src_scale(mm, 0) != nullptr) {
        return false;
    }
    const ggml_tensor * w  = mm->src[0];
    const ggml_tensor * lo = mm->src[1];
    const ggml_tensor * xn = pre->src[0];
    const ggml_tensor * g  = pre->src[1];
    if (!w || !lo || !xn || !g) {
        return false;
    }
    const bool is_bf16 = (w->type == GGML_TYPE_BF16 && (w->ne[0] % 64) == 0);
    const bool is_q8_0 = (w->type == GGML_TYPE_Q8_0 && (w->ne[0] % 32) == 0);
    if ((!is_bf16 && !is_q8_0) ||
        lo->type != GGML_TYPE_F32 || mm->type != GGML_TYPE_F32 ||
        xn->type != GGML_TYPE_F32 || pre->type != GGML_TYPE_F32) {
        return false;
    }
    if (lo->ne[1] < 2 || lo->ne[1] > 16 || lo->ne[2] != 1 || lo->ne[3] != 1 ||
        w->ne[2] != 1 || w->ne[3] != 1) {
        return false;
    }
    if (is_q8_0 && lo->ne[1] > 8 && (w->ne[0] % 64) != 0) {
        return false;
    }
    if (xn->ne[1] != 4 || xn->ne[2] != lo->ne[1] || xn->ne[3] != 1 ||
        w->ne[1] != 4 * xn->ne[0] || pre->ne[0] != xn->ne[0] || pre->ne[1] != lo->ne[1] ||
        pre->ne[2] != 1 || pre->ne[3] != 1) {
        return false;
    }
    if (lo->nb[0] != sizeof(float) || xn->nb[0] != sizeof(float) || pre->nb[0] != sizeof(float)) {
        return false;
    }
    const bool g_is_mm = (g == mm) || (g->op == GGML_OP_RESHAPE && g->view_src == mm && g->view_offs == 0);
    if (!g_is_mm || g->ne[0] != xn->ne[0] || g->ne[1] != 4 || g->ne[2] != lo->ne[1]) {
        return false;
    }
    if (!ggml_metal_op_mul_mat_may_use_mma(mm)) {
        return false;
    }

    const int raw_start = node_idxs[idx];
    const int raw_end   = node_idxs[idx + 1];
    const int raw_count = raw_end - raw_start + 1;
    if (raw_count != (int) fusion->ops_all.size() || raw_count > GGML_METAL_FUSION_MAX) {
        return false;
    }
    for (int i = 0; i < raw_count; ++i) {
        const ggml_tensor * nd = gf->nodes[raw_start + i];
        if (nd->op != fusion->ops_all[i]) {
            return false;
        }
        if (nd->op == GGML_OP_RESHAPE) {
            if ((nd->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
                return false;
            }
        }
    }
    if ((mm->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || ggml_node_get_use_count(gf, raw_start) != 1) {
        return false;
    }
    if (g != mm) {
        // verify RESHAPE(mm) is only consumed by pre
        int g_raw = -1;
        for (int i = 1; i < raw_count - 1; ++i) {
            if (gf->nodes[raw_start + i] == g) {
                g_raw = raw_start + i;
                break;
            }
        }
        if (g_raw < 0 || ggml_node_get_use_count(gf, g_raw) != 1) {
            return false;
        }
    }
    if (mode == GGML_METAL_FUSION_FULL) {
        if (ggml_metal_fusion_overlap(pre, w) || ggml_metal_fusion_overlap(pre, lo) ||
            ggml_metal_fusion_overlap(pre, xn)) {
            return false;
        }
    }
    return true;
}

// Fused MUL_MAT(BF16/Q8_0 w_down_inject) + SCALE(0.25) + [VIEW] + UNARY(silu) (80x/step -> -80 dispatches!)
static bool ggml_metal_fusion_check_mul_mat_hc_scale_silu(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    const ggml_tensor * mm    = nodes[0];
    const ggml_tensor * scale = nodes[1];
    const ggml_tensor * silu  = nodes[2];

    if (mm->op != GGML_OP_MUL_MAT || scale->op != GGML_OP_SCALE || silu->op != GGML_OP_UNARY) {
        return false;
    }
    if (ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU || scale->src[0] != mm ||
        ggml_get_op_params_f32(scale, 1) != 0.0f || ggml_get_src_scale(mm, 0) != nullptr) {
        return false;
    }
    const ggml_tensor * w = mm->src[0];
    const ggml_tensor * x = mm->src[1];
    if (!w || !x) {
        return false;
    }
    const bool is_bf16 = (w->type == GGML_TYPE_BF16 && (w->ne[0] % 64) == 0);
    const bool is_q8_0 = (w->type == GGML_TYPE_Q8_0 && (w->ne[0] % 32) == 0);
    if ((!is_bf16 && !is_q8_0) ||
        x->type != GGML_TYPE_F32 || mm->type != GGML_TYPE_F32 ||
        scale->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32) {
        return false;
    }
    if (x->ne[1] < 2 || x->ne[1] > 16 || x->ne[2] != 1 || x->ne[3] != 1 ||
        w->ne[2] != 1 || w->ne[3] != 1 || (is_q8_0 && x->ne[1] > 8 && (w->ne[0] % 64) != 0)) {
        return false;
    }
    if (x->nb[0] != sizeof(float) || !ggml_is_contiguous(scale) || !ggml_is_contiguous(silu) ||
        scale->ne[2] != 1 || scale->ne[3] != 1 || silu->ne[2] != 1 || silu->ne[3] != 1) {
        return false;
    }
    const ggml_tensor * s_in = silu->src[0];
    if (s_in == scale) {
        if (!ggml_are_same_shape(silu, scale)) {
            return false;
        }
    } else if (s_in && s_in->op == GGML_OP_VIEW && s_in->view_src == scale &&
               s_in->view_offs == 0 && s_in->ne[0] <= scale->ne[0] &&
               s_in->ne[1] == scale->ne[1] && s_in->nb[0] == sizeof(float) && s_in->nb[1] == scale->nb[1]) {
        // prefix slice view of scaled tensor (lo = lo_inject[0..255])
    } else {
        return false;
    }
    if (!ggml_metal_op_mul_mat_may_use_mma(mm)) {
        return false;
    }
    const int raw_start = node_idxs[idx + 0];
    const int raw_end   = node_idxs[idx + 2];
    const int raw_count = raw_end - raw_start + 1;
    if (raw_count != (int) fusion->ops_all.size() || raw_count > GGML_METAL_FUSION_MAX) {
        return false;
    }
    for (int i = 0; i < raw_count; ++i) {
        const ggml_tensor * nd = gf->nodes[raw_start + i];
        if (nd->op != fusion->ops_all[i]) {
            return false;
        }
        if (nd->op == GGML_OP_VIEW) {
            if ((nd->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || nd->view_src == mm) {
                return false;
            }
        }
    }
    if ((mm->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || ggml_node_get_use_count(gf, raw_start) != 1) {
        return false;
    }
    if (mode == GGML_METAL_FUSION_FULL) {
        if (ggml_metal_fusion_overlap(scale, silu) || ggml_metal_fusion_overlap(scale, w) ||
            ggml_metal_fusion_overlap(scale, x) || ggml_metal_fusion_overlap(silu, w) ||
            ggml_metal_fusion_overlap(silu, x)) {
            return false;
        }
    }
    return true;
}

static bool ggml_metal_fusion_check_top_k_rows_dual(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);
    GGML_UNUSED(gf);
    GGML_UNUSED(node_idxs);
    GGML_UNUSED(idx);

    static const bool enabled = []() {
        const char * e = getenv("GGML_METAL_TOP_K_ROWS_DUAL");
        return !e || e[0] == '\0' || atoi(e) != 0;
    }();
    if (!enabled) {
        return false;
    }

    const ggml_tensor * n0 = nodes[0];
    const ggml_tensor * n1 = nodes[1];
    const char * id0 = ggml_internal_op_id(n0);
    const char * id1 = ggml_internal_op_id(n1);
    if (!id0 || !id1 || strcmp(id0, "ggml_internal_top_k_rows") != 0 || strcmp(id1, "ggml_internal_top_k_rows") != 0) {
        return false;
    }
    if (!((n0->type == GGML_TYPE_I32 && n1->type == GGML_TYPE_F16) ||
          (n0->type == GGML_TYPE_F16 && n1->type == GGML_TYPE_I32))) {
        return false;
    }
    if (n0->src[0] != n1->src[0] || n0->src[1] != n1->src[1] ||
        n0->src[2] != n1->src[2] || n0->src[3] != n1->src[3]) {
        return false;
    }
    if (!ggml_are_same_shape(n0, n1)) {
        return false;
    }
    if (n0->nb[0] != ggml_type_size(n0->type) || n1->nb[0] != ggml_type_size(n1->type)) {
        return false;
    }
    if (ggml_get_op_params_i32(n0, GGML_INTERNAL_OP_PARAMS + 0) != ggml_get_op_params_i32(n1, GGML_INTERNAL_OP_PARAMS + 0)) {
        return false;
    }
    if (ggml_get_op_params_i32(n0, GGML_INTERNAL_OP_PARAMS + 1) > 1 ||
        ggml_get_op_params_i32(n1, GGML_INTERNAL_OP_PARAMS + 1) > 1) {
        return false;
    }
    if (!n0->src[0] || n0->src[0]->ne[0] <= 0 || n0->src[0]->ne[0] > 2048) {
        return false;
    }
    if (mode == GGML_METAL_FUSION_FULL) {
        if (ggml_metal_fusion_overlap(n0, n1)) {
            return false;
        }
        for (int s = 0; s < 4; ++s) {
            if (n0->src[s] && (ggml_metal_fusion_overlap(n0, n0->src[s]) || ggml_metal_fusion_overlap(n1, n0->src[s]))) {
                return false;
            }
        }
    }
    return true;
}

static bool ggml_metal_fusion_check_dsv4_hc_pre_rms_norm_mul(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);
    GGML_UNUSED(gf);
    GGML_UNUSED(node_idxs);
    GGML_UNUSED(idx);

    static const bool enabled = []() {
        const char * e = getenv("GGML_METAL_HC_PRE_NORM_FUSE");
        return !e || e[0] == '\0' || atoi(e) != 0;
    }();
    if (!enabled) {
        return false;
    }

    const ggml_tensor * hc_pre   = nodes[0];
    const ggml_tensor * rms_norm = nodes[1];
    const ggml_tensor * mul_dst  = nodes[2];

    const ggml_tensor * x       = hc_pre->src[0];
    const ggml_tensor * weights = hc_pre->src[1];
    const ggml_tensor * norm_w  = (mul_dst->src[0] == rms_norm) ? mul_dst->src[1] :
                                  (mul_dst->src[1] == rms_norm) ? mul_dst->src[0] : nullptr;
    if (!x || !weights || !norm_w) {
        return false;
    }
    if (rms_norm->src[0] != hc_pre) {
        return false;
    }
    if (hc_pre->type != GGML_TYPE_F32 || rms_norm->type != GGML_TYPE_F32 || mul_dst->type != GGML_TYPE_F32 ||
        x->type != GGML_TYPE_F32 || weights->type != GGML_TYPE_F32 || norm_w->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_are_same_shape(hc_pre, mul_dst) || x->ne[3] != 1) {
        return false;
    }
    if (norm_w->ne[0] != x->ne[0] || norm_w->ne[1] != 1 || norm_w->ne[2] != 1 || norm_w->ne[3] != 1 || !ggml_is_contiguous(norm_w)) {
        return false;
    }
    const bool gated = ggml_get_op_params_i32(hc_pre, 1) != 0;
    if ((x->ne[0] & 3) != 0 || x->ne[0] <= 0 || x->ne[0] > 4096 || x->ne[2] <= 0) {
        return false;
    }
    if (x->nb[0] != sizeof(float) || mul_dst->nb[0] != sizeof(float) ||
        (x->nb[1] & 15) != 0 || (x->nb[2] & 15) != 0 || (mul_dst->nb[1] & 15) != 0) {
        return false;
    }
    if (gated && (weights->nb[0] != sizeof(float) || (weights->nb[1] & 15) != 0 || (weights->nb[2] & 15) != 0)) {
        return false;
    }
    if (mode == GGML_METAL_FUSION_FULL) {
        if (((uintptr_t) x->data & 15) != 0 || ((uintptr_t) mul_dst->data & 15) != 0 || ((uintptr_t) norm_w->data & 15) != 0) {
            return false;
        }
        if (gated && ((uintptr_t) weights->data & 15) != 0) {
            return false;
        }
        if (ggml_metal_fusion_overlap(mul_dst, x) || ggml_metal_fusion_overlap(mul_dst, weights) ||
            ggml_metal_fusion_overlap(mul_dst, norm_w)) {
            return false;
        }
    }
    return true;
}

// Patch 0057: Fused LIGHTNING_INDEXER + TOP_K (+ optional in-place EXPAND + exact causal score marking)
static bool ggml_metal_fusion_check_lightning_indexer_top_k(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);
    GGML_UNUSED(gf);
    GGML_UNUSED(node_idxs);
    GGML_UNUSED(idx);

    static const int fuse_mode = []() {
        const char * e = getenv("GGML_METAL_LI_FUSE_TOPK");
        if (e && e[0] != '\0') {
            return atoi(e);
        }
        // Default: auto-enable on long context (>= 1M tokens -> n_kv >= 262,144 pooled blocks, >= 168 MB score DRAM traffic)
        return -1;
    }();
    static const bool fuse_blocked = []() {
        // STRATIFIED, MORSE_SHIELD, and CVSA_STATS scan the full score array, so keep them on the unfused path.
        // EXPAND=W IS composed in-place post-finalize with exact causal score marking!
        const char * s = getenv("GGML_METAL_TOP_K_STRATIFIED");
        if (!s || s[0] == '\0') {
            s = getenv("GGML_CUDA_TOP_K_STRATIFIED");
        }
        if (s && s[0] != '\0' && atoi(s) != 0) {
            return true;
        }
        const char * ms = getenv("GGML_METAL_TOP_K_MORSE_SHIELD");
        if (!ms || ms[0] == '\0') {
            ms = getenv("GGML_CUDA_TOP_K_MORSE_SHIELD");
        }
        if (!ms || ms[0] == '\0') {
            ms = getenv("GGML_TOP_K_MORSE_SHIELD");
        }
        if (ms && ms[0] != '\0' && atoi(ms) > 0) {
            return true;
        }
        const char * cv = getenv("GGML_TOP_K_CVSA_STATS");
        if (cv && cv[0] != '\0' && atoi(cv) != 0) {
            return true;
        }
        return false;
    }();
    if (fuse_mode == 0 || fuse_blocked) {
        return false;
    }

    const ggml_tensor * li_dst    = nodes[0];
    const ggml_tensor * top_k_dst = nodes[1];
    if (!li_dst || !top_k_dst || top_k_dst->src[0] != li_dst) {
        return false;
    }

    const ggml_tensor * q = li_dst->src[0];
    const ggml_tensor * k = li_dst->src[1];
    const ggml_tensor * w = li_dst->src[2];
    const ggml_tensor * m = li_dst->src[3];
    if (!q || !k || !w || !m) {
        return false;
    }
    if (q->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 ||
        li_dst->type != GGML_TYPE_F32 || top_k_dst->type != GGML_TYPE_I32) {
        return false;
    }
    if (q->ne[0] != 128 || q->ne[1] != 4) {
        return false;
    }
    if (k->type != GGML_TYPE_Q4_0 && k->type != GGML_TYPE_Q8_0) {
        return false;
    }
    if (m->type != GGML_TYPE_I32 || m->ne[0] != 2) {
        return false;
    }
    if (li_dst->nb[0] != sizeof(float) || top_k_dst->nb[0] != sizeof(int32_t)) {
        return false;
    }

    const int64_t n_kv     = li_dst->ne[0];
    const int64_t n_batch  = li_dst->ne[1];
    const int64_t n_stream = li_dst->ne[3];
    const int64_t k_top    = top_k_dst->ne[0];
    if (n_stream != 1 || li_dst->ne[2] != 1 || top_k_dst->ne[2] != 1 || top_k_dst->ne[3] != 1) {
        return false;
    }
    if (n_batch < 1 || n_batch > 8 || top_k_dst->ne[1] != n_batch) {
        return false;
    }
    // Apple9 24 MB SLC law: auto-enable when score_dst = n_kv * n_batch * 4 B >= 16 MiB
    // (B=8 @ >=2.1M, B=4 @ >=4.19M, B=2 @ >=8.39M); force from n_kv >= 65536 with GGML_METAL_LI_FUSE_TOPK=1.
    const bool size_ok = (fuse_mode > 0)
        ? (n_kv >= 65536)
        : (n_kv >= 524288 && n_kv * n_batch >= 4194304);
    if (!size_ok || k_top < 1 || k_top > 2048) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        if (ggml_metal_fusion_overlap(li_dst, top_k_dst)) {
            return false;
        }
        for (int s = 0; s < 4; ++s) {
            if (ggml_metal_fusion_overlap(top_k_dst, li_dst->src[s]) ||
                ggml_metal_fusion_overlap(li_dst,    li_dst->src[s])) {
                return false;
            }
        }
    }
    return true;
}

// ---- patterns ------------------------------------------------------------

static const std::vector<ggml_op> ops_norm_mul         = { GGML_OP_NORM, GGML_OP_MUL };
static const std::vector<ggml_op> ops_norm_mul_add     = { GGML_OP_NORM, GGML_OP_MUL, GGML_OP_ADD };
static const std::vector<ggml_op> ops_norm_scale       = { GGML_OP_NORM, GGML_OP_SCALE };
static const std::vector<ggml_op> ops_rms_norm_mul     = { GGML_OP_RMS_NORM, GGML_OP_MUL };
static const std::vector<ggml_op> ops_rms_norm_mul_add = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD };
static const std::vector<ggml_op> ops_rms_norm_scale   = { GGML_OP_RMS_NORM, GGML_OP_SCALE };

static const std::vector<ggml_op> ops_add_2 = { GGML_OP_ADD, GGML_OP_ADD };
static const std::vector<ggml_op> ops_add_3 = { GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD };
static const std::vector<ggml_op> ops_add_4 = { GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD };
static const std::vector<ggml_op> ops_add_5 = { GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD };
static const std::vector<ggml_op> ops_add_6 = { GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD };
static const std::vector<ggml_op> ops_add_7 = { GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD };
static const std::vector<ggml_op> ops_snake = { GGML_OP_MUL, GGML_OP_SIN, GGML_OP_SQR, GGML_OP_MUL, GGML_OP_ADD };

static const std::vector<ggml_op> ops_gdn_cache = { GGML_OP_GATED_DELTA_NET, GGML_OP_CPY };

static const std::vector<ggml_op> ops_ssm_conv_silu = { GGML_OP_SSM_CONV, GGML_OP_UNARY };

static const std::vector<ggml_op> ops_moe_reduce_2 = {
    GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_ADD
};
static const std::vector<ggml_op> ops_moe_reduce_3 = {
    GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_ADD, GGML_OP_ADD
};
static const std::vector<ggml_op> ops_moe_reduce_4 = {
    GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW,
    GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD
};
static const std::vector<ggml_op> ops_moe_reduce_5 = {
    GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW,
    GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD
};
static const std::vector<ggml_op> ops_moe_reduce_6 = {
    GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW,
    GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD
};
static const std::vector<ggml_op> ops_moe_reduce_7 = {
    GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW,
    GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD
};
static const std::vector<ggml_op> ops_moe_reduce_8 = {
    GGML_OP_MUL,
    GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW,
    GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD
};
static const std::vector<ggml_op> ops_moe_reduce_9 = {
    GGML_OP_MUL,
    GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW,
    GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD
};
static const std::vector<ggml_op> ops_moe_reduce_10 = {
    GGML_OP_MUL,
    GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW,
    GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD
};
static const std::vector<ggml_op> ops_moe_reduce_12 = {
    GGML_OP_MUL,
    GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW,
    GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD
};
static const std::vector<ggml_op> ops_moe_reduce_14 = {
    GGML_OP_MUL,
    GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW,
    GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD
};
static const std::vector<ggml_op> ops_moe_reduce_16 = {
    GGML_OP_MUL,
    GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW,
    GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD
};

static const std::vector<ggml_op> ops_mul_mat_add = { GGML_OP_MUL_MAT, GGML_OP_ADD };
static const std::vector<ggml_op> ops_hc_post_sigmoid_rms_norm_mul = { GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST, GGML_OP_RMS_NORM, GGML_OP_MUL };
static const std::vector<ggml_op> ops_hc_post_sigmoid = { GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST };
static const std::vector<ggml_op> ops_shexp_gate_add  = { GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD };
static const std::vector<ggml_op> ops_gdn_gate        = { GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL };
static const std::vector<ggml_op> ops_hc_scale_silu_view = { GGML_OP_SCALE, GGML_OP_VIEW, GGML_OP_UNARY };
static const std::vector<ggml_op> ops_hc_scale_silu      = { GGML_OP_SCALE, GGML_OP_UNARY };
static const std::vector<ggml_op> ops_rms_norm_mul_sig_mul       = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_UNARY, GGML_OP_MUL };
static const std::vector<ggml_op> ops_rms_norm_mul_view_sig_mul  = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_UNARY, GGML_OP_MUL };
static const std::vector<ggml_op> ops_rms_norm_mul_view2_sig_mul = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_UNARY, GGML_OP_MUL };
static const std::vector<ggml_op> ops_sigmoid_mul                = { GGML_OP_UNARY, GGML_OP_MUL };
static const std::vector<ggml_op> ops_mul_mat_id_gate_up_swiglu  = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU };
static const std::vector<ggml_op> ops_cont_ssm_conv_silu_qk_l2    = { GGML_OP_CONT, GGML_OP_SSM_CONV, GGML_OP_UNARY, GGML_OP_VIEW, GGML_OP_RMS_NORM, GGML_OP_SCALE, GGML_OP_VIEW, GGML_OP_RMS_NORM, GGML_OP_SCALE };
static const std::vector<ggml_op> ops_cont_ssm_conv_silu         = { GGML_OP_CONT, GGML_OP_SSM_CONV, GGML_OP_UNARY };
static const std::vector<ggml_op> ops_mul_mat_q8_0_gate_up_swiglu = { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU };
static const std::vector<ggml_op> ops_mul_mat_hc_scale_silu_view  = { GGML_OP_MUL_MAT, GGML_OP_SCALE, GGML_OP_VIEW, GGML_OP_UNARY };
static const std::vector<ggml_op> ops_mul_mat_hc_scale_silu       = { GGML_OP_MUL_MAT, GGML_OP_SCALE, GGML_OP_UNARY };
static const std::vector<ggml_op> ops_mul_mat_hc_pre_r2           = { GGML_OP_MUL_MAT, GGML_OP_RESHAPE, GGML_OP_RESHAPE, GGML_OP_DSV4_HC_PRE };
static const std::vector<ggml_op> ops_mul_mat_hc_pre_r1           = { GGML_OP_MUL_MAT, GGML_OP_RESHAPE, GGML_OP_DSV4_HC_PRE };
static const std::vector<ggml_op> ops_mul_mat_hc_pre              = { GGML_OP_MUL_MAT, GGML_OP_DSV4_HC_PRE };
static const std::vector<ggml_op> ops_top_k_rows_dual             = { GGML_OP_CUSTOM, GGML_OP_CUSTOM };
static const std::vector<ggml_op> ops_dsv4_hc_pre_rms_norm_mul    = { GGML_OP_DSV4_HC_PRE, GGML_OP_RMS_NORM, GGML_OP_MUL };
static const std::vector<ggml_op> ops_lightning_indexer_top_k     = { GGML_OP_LIGHTNING_INDEXER, GGML_OP_TOP_K };

static const std::vector<ggml_metal_fusion> ggml_metal_fusions = {
    { GGML_METAL_FUSION_NORM_MUL,     ops_norm_mul,         {}, false, ggml_metal_fusion_check_norm },
    { GGML_METAL_FUSION_NORM_MUL_ADD, ops_norm_mul_add,     {}, false, ggml_metal_fusion_check_norm },
    { GGML_METAL_FUSION_NORM_SCALE,   ops_norm_scale,       {}, false, ggml_metal_fusion_check_norm },
    { GGML_METAL_FUSION_NORM_MUL,     ops_rms_norm_mul,     {}, false, ggml_metal_fusion_check_norm },
    { GGML_METAL_FUSION_NORM_MUL_ADD, ops_rms_norm_mul_add, {}, false, ggml_metal_fusion_check_norm },
    { GGML_METAL_FUSION_NORM_SCALE,   ops_rms_norm_scale,   {}, false, ggml_metal_fusion_check_norm },

    { GGML_METAL_FUSION_ADD_CHAIN, ops_add_2, {}, false, ggml_metal_fusion_check_add_chain },
    { GGML_METAL_FUSION_ADD_CHAIN, ops_add_3, {}, false, ggml_metal_fusion_check_add_chain },
    { GGML_METAL_FUSION_ADD_CHAIN, ops_add_4, {}, false, ggml_metal_fusion_check_add_chain },
    { GGML_METAL_FUSION_ADD_CHAIN, ops_add_5, {}, false, ggml_metal_fusion_check_add_chain },
    { GGML_METAL_FUSION_ADD_CHAIN, ops_add_6, {}, false, ggml_metal_fusion_check_add_chain },
    { GGML_METAL_FUSION_ADD_CHAIN, ops_add_7, {}, false, ggml_metal_fusion_check_add_chain },

    { GGML_METAL_FUSION_SNAKE, ops_snake, {}, false, ggml_metal_fusion_check_snake },

    { GGML_METAL_FUSION_GDN_CACHE, ops_gdn_cache, {}, true, ggml_metal_fusion_check_gdn_cache },

    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe,                     {1}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_scale,               {1}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_norm,                {1}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_norm_scale,          {1}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_norm_bias,           {1}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_norm_scale_bias,     {1}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sp,                  {3}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sp_scale,            {3}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sp_norm,             {3}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sp_norm_scale,       {3}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sp_norm_bias,        {3}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sp_norm_scale_bias,  {3}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sig,                 {2}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sig_scale,           {2}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sig_norm,            {2}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sig_norm_scale,      {2}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sig_norm_bias,       {2}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sig_norm_scale_bias, {2}, true, ggml_metal_fusion_check_topk_moe },

    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_2, {}, true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_3, {}, true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_4, {}, true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_5, {}, true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_6, {}, true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_7, {}, true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_8, {}, true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_9, {}, true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_10, {}, true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_12, {}, true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_14, {}, true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_16, {}, true, ggml_metal_fusion_check_moe_reduce },

    { GGML_METAL_FUSION_SSM_CONV_SILU, ops_ssm_conv_silu, {}, false, ggml_metal_fusion_check_ssm_conv_silu },

    { GGML_METAL_FUSION_MUL_MAT_ADD, ops_mul_mat_add, {}, false, ggml_metal_fusion_check_mul_mat_add },

    { GGML_METAL_FUSION_HC_POST_SIGMOID_RMS_NORM_MUL, ops_hc_post_sigmoid_rms_norm_mul, {2}, true, ggml_metal_fusion_check_hc_post_sigmoid_rms_norm_mul },
    { GGML_METAL_FUSION_HC_POST_SIGMOID, ops_hc_post_sigmoid,    {},  true, ggml_metal_fusion_check_hc_post_sigmoid },
    { GGML_METAL_FUSION_SHEXP_GATE_ADD,  ops_shexp_gate_add,     {},  true, ggml_metal_fusion_check_shexp_gate_add },
    { GGML_METAL_FUSION_GDN_GATE,        ops_gdn_gate,           {},  true, ggml_metal_fusion_check_gdn_gate },
    { GGML_METAL_FUSION_HC_SCALE_SILU,   ops_hc_scale_silu_view, {0}, true, ggml_metal_fusion_check_hc_scale_silu },
    { GGML_METAL_FUSION_HC_SCALE_SILU,   ops_hc_scale_silu,      {0}, true, ggml_metal_fusion_check_hc_scale_silu },
    { GGML_METAL_FUSION_RMS_NORM_MUL_SIGMOID_MUL, ops_rms_norm_mul_view2_sig_mul, {}, true,  ggml_metal_fusion_check_rms_norm_mul_sigmoid_mul },
    { GGML_METAL_FUSION_RMS_NORM_MUL_SIGMOID_MUL, ops_rms_norm_mul_view_sig_mul,  {}, true,  ggml_metal_fusion_check_rms_norm_mul_sigmoid_mul },
    { GGML_METAL_FUSION_RMS_NORM_MUL_SIGMOID_MUL, ops_rms_norm_mul_sig_mul,       {}, true,  ggml_metal_fusion_check_rms_norm_mul_sigmoid_mul },
    { GGML_METAL_FUSION_SIGMOID_MUL,              ops_sigmoid_mul,                {}, false, ggml_metal_fusion_check_sigmoid_mul },
    { GGML_METAL_FUSION_SILU_MUL,                 ops_sigmoid_mul,                {}, false, ggml_metal_fusion_check_silu_mul },
    { GGML_METAL_FUSION_MUL_MAT_ID_GATE_UP_SWIGLU, ops_mul_mat_id_gate_up_swiglu, {}, true,  ggml_metal_fusion_check_mul_mat_id_gate_up_swiglu },
    { GGML_METAL_FUSION_CONT_SSM_CONV_SILU_QK_L2,  ops_cont_ssm_conv_silu_qk_l2,  {2, 4}, true, ggml_metal_fusion_check_cont_ssm_conv_silu_qk_l2 },
    { GGML_METAL_FUSION_CONT_SSM_CONV_SILU,        ops_cont_ssm_conv_silu,        {}, true,  ggml_metal_fusion_check_cont_ssm_conv_silu },
    { GGML_METAL_FUSION_MUL_MAT_Q8_0_GATE_UP_SWIGLU, ops_mul_mat_q8_0_gate_up_swiglu, {}, true, ggml_metal_fusion_check_mul_mat_q8_0_gate_up_swiglu },
    { GGML_METAL_FUSION_MUL_MAT_DUALPIPE_SWIGLU,     ops_mul_mat_q8_0_gate_up_swiglu, {}, true, ggml_metal_fusion_check_mul_mat_dualpipe_swiglu },
    { GGML_METAL_FUSION_MUL_MAT_HC_SCALE_SILU,       ops_mul_mat_hc_scale_silu_view,  {1}, true, ggml_metal_fusion_check_mul_mat_hc_scale_silu },
    { GGML_METAL_FUSION_MUL_MAT_HC_SCALE_SILU,       ops_mul_mat_hc_scale_silu,       {1}, true, ggml_metal_fusion_check_mul_mat_hc_scale_silu },
    { GGML_METAL_FUSION_MUL_MAT_DSV4_HC_PRE_GATED,   ops_mul_mat_hc_pre_r2,           {}, true, ggml_metal_fusion_check_mul_mat_dsv4_hc_pre_gated },
    { GGML_METAL_FUSION_MUL_MAT_DSV4_HC_PRE_GATED,   ops_mul_mat_hc_pre_r1,           {}, true, ggml_metal_fusion_check_mul_mat_dsv4_hc_pre_gated },
    { GGML_METAL_FUSION_MUL_MAT_DSV4_HC_PRE_GATED,   ops_mul_mat_hc_pre,              {}, true, ggml_metal_fusion_check_mul_mat_dsv4_hc_pre_gated },
    { GGML_METAL_FUSION_TOP_K_ROWS_DUAL,             ops_top_k_rows_dual,             {0}, true, ggml_metal_fusion_check_top_k_rows_dual },
    { GGML_METAL_FUSION_DSV4_HC_PRE_RMS_NORM_MUL,    ops_dsv4_hc_pre_rms_norm_mul,    {},  true, ggml_metal_fusion_check_dsv4_hc_pre_rms_norm_mul },
    { GGML_METAL_FUSION_LIGHTNING_INDEXER_TOP_K,     ops_lightning_indexer_top_k,     {0}, true, ggml_metal_fusion_check_lightning_indexer_top_k },
};

// ---- alloc deps -----------------------------------------------------------

static bool ggml_metal_fusion_match_raw_pattern(
        const ggml_cgraph * gf, int node_idx, const std::vector<ggml_op> & ops) {
    if (node_idx < 0 || node_idx + (int) ops.size() > gf->n_nodes) {
        return false;
    }

    for (int i = 0; i < (int) ops.size(); ++i) {
        if (gf->nodes[node_idx + i]->op != ops[i]) {
            return false;
        }
    }

    return true;
}

static void ggml_metal_fusion_add_pattern_alloc_deps(
        void * user_data,
        void (*add_alloc_dep)(void *, ggml_tensor *, ggml_tensor *),
        ggml_cgraph * gf,
        const ggml_metal_fusion * fusion,
        int node_idx) {
    const int last_node = node_idx + (int) fusion->ops_all.size() - 1;

    // keep all external inputs alive until the fused output
    std::set<ggml_tensor *> seen;
    for (int j = 0; j < (int) fusion->ops_all.size(); ++j) {
        ggml_tensor * node = gf->nodes[node_idx + j];
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            ggml_tensor * src = node->src[s];
            if (src && seen.insert(src).second) {
                add_alloc_dep(user_data, src, gf->nodes[last_node]);
            }
        }
        seen.insert(node);
    }
}

void ggml_metal_fusion_add_alloc_deps(
        void * user_data,
        void (*add_alloc_dep)(void *, ggml_tensor *, ggml_tensor *),
        ggml_cgraph * gf) {
    for (int i = 0; i < gf->n_nodes; ++i) {
        const ggml_metal_fusion * best = nullptr;
        int best_raw = 0;

        for (const ggml_metal_fusion & fusion : ggml_metal_fusions) {
            if ((int) fusion.ops_all.size() <= best_raw) {
                continue;
            }
            if (ggml_metal_fusion_match_raw_pattern(gf, i, fusion.ops_all)) {
                best = &fusion;
                best_raw = (int) fusion.ops_all.size();
            }
        }

        if (best) {
            ggml_metal_fusion_add_pattern_alloc_deps(user_data, add_alloc_dep, gf, best, i);
            i += best_raw - 1;
        }
    }
}

// ---- shared fusion info ---------------------------------------------------

static std::string ggml_metal_fusion_label(const ggml_metal_fusion * fusion) {
    GGML_ASSERT(fusion != nullptr);

    std::string label;
    for (int j = 0; j < (int) fusion->ops.size(); j++) {
        if (j > 0) {
            label += '+';
        }
        label += ggml_op_name(fusion->ops[j]);
    }
    return label;
}

struct ggml_metal_fusion_info {
    std::vector<std::string> labels;
    std::vector<uint64_t>    counts;
    bool enabled;
    bool stats;
    bool labels_set;
    int  debug;
};

struct ggml_metal_fusion_info * ggml_metal_fusion_info_init(bool enabled, int debug) {
    ggml_metal_fusion_info * finfo = new ggml_metal_fusion_info;
    finfo->enabled    = enabled;
    finfo->stats      = debug > 0;
    finfo->labels_set = false;
    finfo->debug      = debug;

    if (finfo->stats) {
        ggml_metal_fusion_info_labels_init(finfo);
    }

    return finfo;
}

void ggml_metal_fusion_info_free(ggml_metal_fusion_info * finfo) {
    delete finfo;
}

bool ggml_metal_fusion_info_enabled(const ggml_metal_fusion_info * finfo) {
    return finfo->enabled;
}

bool ggml_metal_fusion_info_stats(const ggml_metal_fusion_info * finfo) {
    return finfo->stats;
}

int ggml_metal_fusion_info_debug(const ggml_metal_fusion_info * finfo) {
    return finfo->debug;
}

int ggml_metal_fusion_info_n_fusions(const ggml_metal_fusion_info * finfo) {
    return (int) finfo->labels.size();
}

const char * ggml_metal_fusion_info_label(const ggml_metal_fusion_info * finfo, int idx) {
    GGML_ASSERT(idx >= 0 && idx < (int) finfo->labels.size());
    return finfo->labels[idx].c_str();
}

uint64_t ggml_metal_fusion_info_count(const ggml_metal_fusion_info * finfo, int idx) {
    GGML_ASSERT(idx >= 0 && idx < (int) finfo->counts.size());
    return finfo->counts[idx];
}

void ggml_metal_fusion_info_count_fusion(ggml_metal_fusion_info * finfo, const ggml_metal_fusion * fusion) {
    if (!finfo->stats || fusion == nullptr) {
        return;
    }

    const ptrdiff_t idx = fusion - ggml_metal_fusions.data();
    if (idx >= 0 && idx < (ptrdiff_t) finfo->counts.size()) {
        finfo->counts[idx]++;
    }
}

void ggml_metal_fusion_info_set_enabled(ggml_metal_fusion_info * finfo, bool enabled) {
    finfo->enabled = enabled;
}

void ggml_metal_fusion_info_labels_init(ggml_metal_fusion_info * finfo) {
    if (finfo->labels_set) {
        return;
    }

    finfo->labels.clear();
    finfo->counts.assign(ggml_metal_fusions.size(), 0);
    finfo->labels.reserve(ggml_metal_fusions.size());

    for (const ggml_metal_fusion & fusion : ggml_metal_fusions) {
        finfo->labels.emplace_back(ggml_metal_fusion_label(&fusion));
    }

    finfo->labels_set = true;
}

void ggml_metal_fusion_info_stats_init(ggml_metal_fusion_info * finfo) {
    finfo->stats = true;
    ggml_metal_fusion_info_labels_init(finfo);
}

void ggml_metal_fusion_info_stats_reset(ggml_metal_fusion_info * finfo) {
    std::fill(finfo->counts.begin(), finfo->counts.end(), 0);
}

int ggml_metal_fusion_info_stats_get(const ggml_metal_fusion_info * finfo, const char ** labels, uint64_t * counts, int n) {
    const int n_fusions = (int) finfo->labels.size();

    if (labels == nullptr) {
        return n_fusions;
    }

    const int n_fill = std::min(n, n_fusions);
    for (int i = 0; i < n_fill; i++) {
        labels[i] = finfo->labels[i].c_str();
        if (counts != nullptr) {
            counts[i] = finfo->counts[i];
        }
    }

    return n_fill;
}

// ---- memory-range checks -------------------------------------------------

// reject fusions where an external source overlaps any fused output. the fused
// kernels elide intermediate nodes, so only sources that are not part of the
// fused subgraph can cause read/write races with the output.
static bool ggml_metal_fusion_check_memory_ranges(
        const ggml_metal_fusion      * fusion,
        const ggml_tensor * const    * nodes,
        int                            node_count) {
    // some fused kernels write through a tensor that also appears as a source (e.g. the gdn
    // cache cpy), so a source that is the same memory as the output is not an external read
    // source
    auto same_memory = [](const ggml_tensor * a, const ggml_tensor * b) {
        if (a->data && b->data && a->data == b->data) {
            return true;
        }
        for (const ggml_tensor * v = a; v; v = v->view_src) {
            if (v == b) {
                return true;
            }
        }
        for (const ggml_tensor * v = b; v; v = v->view_src) {
            if (v == a) {
                return true;
            }
        }
        return false;
    };

    auto nodes_overlap = [](const ggml_tensor * a, const ggml_tensor * b) {
        if (!a || !b || !a->data || !b->data || !a->buffer || !b->buffer) {
            return false;
        }

        if (a->buffer != b->buffer) {
            return false;
        }

        const int64_t a_start = (int64_t) a->data;
        const int64_t a_end   = a_start + ggml_backend_buft_get_alloc_size(a->buffer->buft, a);
        const int64_t b_start = (int64_t) b->data;
        const int64_t b_end   = b_start + ggml_backend_buft_get_alloc_size(b->buffer->buft, b);

        return (b_start <= a_start && a_start < b_end) ||
               (a_start <= b_start && b_start < a_end);
    };

    auto is_intermediate = [](const ggml_tensor * src, const ggml_tensor * const * nodes, int j) {
        for (int k = 0; k < j; ++k) {
            if (src == nodes[k]) {
                return true;
            }
            for (const ggml_tensor * view_src = src->view_src; view_src; view_src = view_src->view_src) {
                if (view_src == nodes[k]) {
                    return true;
                }
            }
        }
        return false;
    };

    auto check_dst = [&](const ggml_tensor * dst) {
        for (int j = 0; j < node_count; ++j) {
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                const ggml_tensor * src = nodes[j]->src[s];
                if (!src || src->op == GGML_OP_NONE || same_memory(src, dst)) {
                    continue;
                }

                if (nodes_overlap(dst, src) && !is_intermediate(src, nodes, j)) {
                    return false;
                }
            }
        }
        return true;
    };

    if (!check_dst(nodes[node_count - 1])) {
        return false;
    }

    for (int offset : fusion->outs) {
        GGML_ASSERT(offset >= 0 && offset < node_count);
        if (!check_dst(nodes[offset])) {
            return false;
        }
    }

    return true;
}

// ---- queries -------------------------------------------------------------

// find the longest pattern matching the node sequence starting at idx
// (idx is a position in node_idxs, which maps to graph node indices)
const ggml_metal_fusion * ggml_metal_fusion_next(
        const ggml_cgraph * gf,
        const int * node_idxs,
        int n_idxs,
        int idx,
        ggml_metal_fusion_mode mode,
        int * n_out) {
    const ggml_metal_fusion * res = nullptr;
    int best = 1;

    for (const ggml_metal_fusion & fusion : ggml_metal_fusions) {
        const int n_ops = (int) fusion.ops.size();

        // only look for a longer match than the current best
        if (n_ops <= best) {
            continue;
        }
        if (idx + n_ops > n_idxs) {
            continue;
        }

        const ggml_tensor * nodes[GGML_METAL_FUSION_MAX];

        // the op sequence must match exactly
        bool ok = true;
        for (int j = 0; j < n_ops; j++) {
            nodes[j] = gf->nodes[node_idxs[idx + j]];
            if (nodes[j]->op != fusion.ops[j]) {
                ok = false;
                break;
            }
        }
        if (!ok) {
            continue;
        }

        if (!fusion.unsafe) {
            // common element-wise chain constraints: each node reads the previous one,
            // and all nodes have the same shape
            for (int j = 1; j < n_ops && ok; j++) {
                if (nodes[j]->src[0] != nodes[j - 1] && nodes[j]->src[1] != nodes[j - 1]) {
                    ok = false;
                    break;
                }
                if (!ggml_are_same_shape(nodes[j], nodes[j - 1])) {
                    ok = false;
                    break;
                }
            }
            if (!ok) {
                continue;
            }

            // primary output is the last node; additional outputs come from fusion.outs
            int outputs_buf[GGML_METAL_FUSION_MAX];
            outputs_buf[0] = node_idxs[idx + n_ops - 1];
            for (size_t i = 0; i < fusion.outs.size(); ++i) {
                const int out_offset = fusion.outs[i];
                GGML_ASSERT(out_offset >= 0 && out_offset < n_ops);
                outputs_buf[i + 1] = node_idxs[idx + out_offset];
            }

            const int n_outputs = 1 + (int) fusion.outs.size();

            // structural subgraph checks (op sequence, elidable uses, view containment)
            if (!ggml_can_fuse_subgraph_ext(gf, node_idxs + idx, n_ops, fusion.ops.data(), outputs_buf, n_outputs)) {
                continue;
            }
        }

        // pattern-specific checks (the sole validator for unsafe patterns)
        if (fusion.check && !fusion.check(&fusion, nodes, gf, node_idxs, idx, mode)) {
            continue;
        }

        // the compute phase has allocated tensors and can detect aliasing between
        // external sources and fused outputs; the optimizer phase cannot do this yet
        if (mode == GGML_METAL_FUSION_FULL &&
                !ggml_metal_fusion_check_memory_ranges(&fusion, nodes, n_ops)) {
            continue;
        }

        best = n_ops;
        res = &fusion;
    }

    *n_out = best;

    return res;
}

// optimize phase: maximum number of nodes starting at idx (a raw sequential graph index) that
// could be fused, chaining patterns back-to-back. matching runs on the same filtered (view
// transparent) node sequence that the compute phase uses, so the returned count is the raw index
// span from idx to the last matched node (intermediate views are packed along).
int ggml_metal_fusion_max(const ggml_cgraph * gf, int idx) {
    // a view node cannot start a pattern - pack it alone
    if (ggml_op_is_empty(gf->nodes[idx]->op)) {
        return 1;
    }

    // collect the non-view node indices starting at idx; 0-element tensors are included so
    // that empty graphs pack like their non-empty counterparts (see ggml_metal_fusion_filter_ops)
    int idxs[GGML_METAL_FUSION_MAX];
    int n_idxs = 0;
    for (int i = idx; i < gf->n_nodes && n_idxs < GGML_METAL_FUSION_MAX; i++) {
        if (!ggml_op_is_empty(gf->nodes[i]->op)) {
            idxs[n_idxs++] = i;
        }
    }
    if (n_idxs == 0) {
        return 1;
    }

    int total = 0;
    int i_f = 0;

    while (i_f < n_idxs && total < GGML_METAL_FUSION_MAX) {
        int len = 1;
        const ggml_metal_fusion * fusion = ggml_metal_fusion_next(gf, idxs, n_idxs, i_f, GGML_METAL_FUSION_STRUCTURAL, &len);
        if (!fusion || total + len > GGML_METAL_FUSION_MAX) {
            break;
        }

        total += len;
        i_f += len;
    }

    if (i_f == 0) {
        return 1;
    }

    // map the matched non-empty nodes back to the raw index span (views are included)
    return std::min(GGML_METAL_FUSION_MAX, idxs[i_f - 1] - idx + 1);
}
