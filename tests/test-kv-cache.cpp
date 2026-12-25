#include "llama-io.h"
#include "llama-kv-cache.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-model.h"

#include <algorithm>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

static void init_model(llama_model & model, uint32_t n_layer) {
    model.hparams = {};
    model.hparams.n_layer_all = n_layer;
    model.hparams.n_embd_head_k_full = 4;
    model.hparams.n_embd_head_v_full = 4;
    model.hparams.n_head_arr.fill(1);
    model.hparams.n_head_kv_arr.fill(1);
    std::iota(model.hparams.kv_source_impl.begin(), model.hparams.kv_source_impl.end(), 0);
    model.layers.resize(n_layer);
}

int main() {
    for (int bit = 0; bit < 64; ++bit) {
        GGML_ASSERT(ctz64(uint64_t{1} << bit) == bit);
        GGML_ASSERT(ctz64(UINT64_MAX << bit) == bit);
    }

    {
        llama_kv_cells cells;
        cells.resize(128);
        auto add = [&](uint32_t i, llama_pos pos, llama_seq_id seq) {
            cells.pos_set(i, pos);
            cells.seq_add(i, seq);
        };

        add(70, 10, 0);
        cells.seq_add(70, 1);
        add(71, 11, 0);
        add( 2, 12, 0);
        add( 5, 10, 1);
        add( 4, 12, 1);

        std::vector<int32_t> rows(5*5);
        cells.get_seq_cells({ {{0}, -1}, {{1}, -1}, {{0}, 11}, {{2}, -1}, {{0, 1}, -1} }, rows.data(), 5);
        const std::vector<int32_t> expected = {
            70, 71,  2, -1, -1,
             5, 70,  4, -1, -1,
            71,  2, -1, -1, -1,
            -1, -1, -1, -1, -1,
             2,  4,  5, 70, 71,
        };
        GGML_ASSERT(rows == expected);
    }

    llama_backend_init();

    {
        std::string errors;
        llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
            if (level == GGML_LOG_LEVEL_ERROR) {
                *static_cast<std::string *>(user_data) += text;
            }
        }, &errors);

        for (llm_arch arch : { LLM_ARCH_DEEPSEEK2, LLM_ARCH_DEEPSEEK32, LLM_ARCH_DEEPSEEK4,
                LLM_ARCH_DEEPSEEK41, LLM_ARCH_GLM_DSA, LLM_ARCH_GLM_LOOP, LLM_ARCH_GLM5_NEXT, LLM_ARCH_DOTS3NOTE,
                LLM_ARCH_MISTRAL_LARGE4, LLM_ARCH_HY_V4, LLM_ARCH_MINIMAX_M3, LLM_ARCH_QWEN4EXP,
                LLM_ARCH_DFLASH }) {
            std::unique_ptr<llama_model> model(llama_model_create(arch, llama_model_default_params()));
            init_model(*model, 1);
            if (arch == LLM_ARCH_DEEPSEEK2) {
                model->hparams.n_embd_head_k_mla_impl = 4;
                model->hparams.n_embd_head_v_mla_impl = 4;
            }

            for (ggml_type type_k : { GGML_TYPE_F16, GGML_TYPE_F8_E4M3 }) {
                for (ggml_type type_v : { GGML_TYPE_F16, GGML_TYPE_F8_E4M3 }) {
                    if (type_k == GGML_TYPE_F16 && type_v == GGML_TYPE_F16) {
                        continue;
                    }
                    auto params = llama_context_default_params();
                    params.type_k = type_k;
                    params.type_v = type_v;
                    errors.clear();
                    llama_context * ctx = llama_init_from_model(model.get(), params);
                    GGML_ASSERT(ctx == nullptr);
                    if (type_k == type_v || (!model->hparams.is_mla() && arch != LLM_ARCH_DEEPSEEK4 && arch != LLM_ARCH_DEEPSEEK41)) {
                        GGML_ASSERT(errors.find("FP8 cache is not supported for architecture") != std::string::npos);
                    } else {
                        GGML_ASSERT(errors.find("model does not support different K") != std::string::npos);
                    }
                }
            }
        }

        llama_log_set(nullptr, nullptr);
    }

    {
        std::unique_ptr<llama_model> target(llama_model_create(LLM_ARCH_GEMMA4, llama_model_default_params()));
        std::unique_ptr<llama_model> assistant(llama_model_create(LLM_ARCH_GEMMA4_ASSISTANT, llama_model_default_params()));
        init_model(*target, 3);
        init_model(*assistant, 2);

        ggml_context_ptr ctx(ggml_init({ 4096, nullptr, false }));
        target->layers[2].k_cache_s = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
        target->layers[2].v_cache_s = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
        assistant->layers[0].k_cache_s = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
        assistant->layers[0].v_cache_s = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
        assistant->layers[1].k_cache_s = assistant->layers[0].k_cache_s;
        assistant->layers[1].v_cache_s = assistant->layers[0].v_cache_s;
        *static_cast<float *>(target->layers[2].k_cache_s->data) = 0.5f;
        *static_cast<float *>(target->layers[2].v_cache_s->data) = 0.25f;
        *static_cast<float *>(assistant->layers[0].k_cache_s->data) = 2.0f;
        *static_cast<float *>(assistant->layers[0].v_cache_s->data) = 4.0f;

        for (ggml_type type_k : { GGML_TYPE_F16, GGML_TYPE_F8_E4M3 }) {
            for (ggml_type type_v : { GGML_TYPE_F16, GGML_TYPE_F8_E4M3 }) {
                llama_kv_cache source(*target, false, target->hparams, type_k, type_v,
                        false, false, true, 32, 1, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr,
                        [](uint32_t il) { return il == 0 ? 2 : -1; }, nullptr);
                llama_kv_cache shared(*assistant, false, assistant->hparams, type_k, type_v,
                        false, false, true, 32, 1, 0, LLAMA_SWA_TYPE_NONE, &source, nullptr, nullptr,
                        [](int32_t il) { return il == 0 ? 2 : 1; });

                GGML_ASSERT(source.get_k_scale(2) == (type_k == GGML_TYPE_F8_E4M3 ? target->layers[2].k_cache_s : nullptr));
                GGML_ASSERT(source.get_v_scale(2) == (type_v == GGML_TYPE_F8_E4M3 ? target->layers[2].v_cache_s : nullptr));
                GGML_ASSERT(source.get_k_scale(0) == source.get_k_scale(2));
                GGML_ASSERT(source.get_v_scale(0) == source.get_v_scale(2));
                GGML_ASSERT(shared.get_k_storage(0) == source.get_k_storage(2));
                GGML_ASSERT(shared.get_k_scale(0) == source.get_k_scale(2));
                GGML_ASSERT(shared.get_v_scale(0) == source.get_v_scale(2));
                GGML_ASSERT(shared.get_k_scale(1) == nullptr);
                GGML_ASSERT(shared.get_v_scale(1) == nullptr);
            }
        }
    }

    // seq_rm removes [p0, p1) of one sequence, a negative bound is open
    {
        std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
        init_model(*model, 1);

        llama_kv_cache kv(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                false, false, true, 32, 2, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);

        // returns the first cell that takes the tokens
        auto add = [&](llama_seq_id seq_id, llama_pos p0, uint32_t n) {
            std::vector<llama_token>    token(n, 1);
            std::vector<llama_pos>      pos(n);
            std::vector<int32_t>        n_seq_id(n, 1);
            std::vector<llama_seq_id *> seq_ids(n, &seq_id);
            std::iota(pos.begin(), pos.end(), p0);

            llama_ubatch ubatch = {};
            ubatch.n_tokens     = n;
            ubatch.n_seq_tokens = n;
            ubatch.n_seqs       = 1;
            ubatch.n_seqs_unq   = 1;
            ubatch.n_pos        = 1;
            ubatch.token        = token.data();
            ubatch.pos          = pos.data();
            ubatch.n_seq_id     = n_seq_id.data();
            ubatch.seq_id       = seq_ids.data();
            ubatch.seq_id_unq   = &seq_id;

            const auto sinfo = kv.find_slot(ubatch, false);
            GGML_ASSERT(!sinfo.empty());
            kv.apply_ubatch(sinfo, ubatch);

            return sinfo.head();
        };

        GGML_ASSERT(add(0, 0, 8) == 0);
        GGML_ASSERT(add(1, 0, 4) == 8);

        // the tail of sequence 0, the other sequence keeps its cells
        GGML_ASSERT(kv.seq_rm(0, 5, -1));
        GGML_ASSERT(kv.seq_pos_min(0) == 0 && kv.seq_pos_max(0) == 4);
        GGML_ASSERT(kv.seq_pos_min(1) == 0 && kv.seq_pos_max(1) == 3);

        // the next tokens go to the lowest freed cell
        GGML_ASSERT(add(0, 5, 2) == 5);

        // p1 is not part of the range
        GGML_ASSERT(kv.seq_rm(0, -1, 2));
        GGML_ASSERT(kv.seq_pos_min(0) == 2 && kv.seq_pos_max(0) == 6);
        GGML_ASSERT(kv.seq_rm(0, 6, 6));
        GGML_ASSERT(kv.seq_pos_max(0) == 6);

        // freed cells are taken in cell order, so a higher position can sit in a lower cell
        GGML_ASSERT(add(0, 7, 3) == 0);
        GGML_ASSERT(kv.seq_rm(0, 6, -1));
        GGML_ASSERT(add(0, 6, 1) == 0);

        // a cell shared with another sequence stays for that sequence
        kv.seq_cp(0, 1, 5, -1);
        GGML_ASSERT(kv.seq_rm(0, 5, -1));
        GGML_ASSERT(kv.seq_pos_max(0) == 4 && kv.seq_pos_max(1) == 6);

        // every cell of a repeated position is removed
        add(0, 5, 1);
        add(0, 5, 1);
        GGML_ASSERT(kv.seq_rm(0, 5, 6));
        GGML_ASSERT(kv.seq_pos_max(0) == 4);
    }

    // SWA cells shared by several sequences (e.g. after seq_cp in a unified cache) must be reused once they
    // are masked for all of their sequences, otherwise they stay occupied forever
    // ref: https://github.com/ggml-org/llama.cpp/issues/32258
    {
        std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
        init_model(*model, 1);

        const uint32_t kv_size = 8;
        const uint32_t n_swa   = 4;

        llama_kv_cache kv(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                false, false, true, kv_size, 2, n_swa, LLAMA_SWA_TYPE_STANDARD, nullptr, nullptr, nullptr, nullptr);
        GGML_ASSERT(kv.get_size() == kv_size);

        auto add = [&](llama_seq_id seq_id, llama_pos pos) {
            llama_token  token    = 0;
            int32_t      n_seq_id = 1;
            llama_seq_id seq_ids[1] = { seq_id };
            llama_seq_id * seq_id_ptr = seq_ids;
            int32_t      seq_idx[LLAMA_MAX_SEQ];
            int8_t       output   = 1;
            std::fill(seq_idx, seq_idx + LLAMA_MAX_SEQ, -1);
            seq_idx[seq_id] = 0;

            llama_ubatch ubatch = {};
            ubatch.b_equal_seqs = 1;
            ubatch.n_tokens     = 1;
            ubatch.n_seq_tokens = 1;
            ubatch.n_seqs       = 1;
            ubatch.n_seqs_unq   = 1;
            ubatch.n_pos        = 1;
            ubatch.token        = &token;
            ubatch.pos          = &pos;
            ubatch.n_seq_id     = &n_seq_id;
            ubatch.seq_id       = &seq_id_ptr;
            ubatch.seq_id_unq   = seq_ids;
            ubatch.seq_idx      = seq_idx;
            ubatch.output       = &output;

            const auto sinfo = kv.find_slot(ubatch, false);
            if (sinfo.empty()) {
                return false;
            }
            kv.apply_ubatch(sinfo, ubatch);
            return true;
        };

        // shared prefix [0, 1] of seq 0 and seq 1
        GGML_ASSERT(add(0, 0));
        GGML_ASSERT(add(0, 1));
        kv.seq_cp(0, 1, -1, -1);

        // fill the rest of the cache with tokens of each sequence that are still inside the window
        for (llama_pos pos = 2; pos < 5; ++pos) {
            GGML_ASSERT(add(0, pos));
            GGML_ASSERT(add(1, pos));
        }

        // the cache is full and only the shared cells are masked for both sequences
        for (llama_pos pos = 5; pos < 16; ++pos) {
            GGML_ASSERT(add(0, pos));
            GGML_ASSERT(add(1, pos));
            GGML_ASSERT(kv.seq_pos_max(0) == pos && kv.seq_pos_max(1) == pos);
            GGML_ASSERT(kv.seq_pos_min(0) == kv.seq_pos_min(1));
            GGML_ASSERT(kv.seq_pos_max(0) - kv.seq_pos_min(0) + 1 >= (llama_pos) n_swa);
        }
    }

    // Dynamic KV cache grow: non-destructive cell metadata + tensor data preservation
    {
        std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
        init_model(*model, 2);

        llama_kv_cache kv(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                false, false, true, 256, 2, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);
        GGML_ASSERT(kv.get_size() == 256);
        GGML_ASSERT(kv.get_kv_size() == 256);

        // populate 128 cells for seq 0
        {
            const uint32_t n = 128;
            llama_seq_id seq_id = 0;
            std::vector<llama_token>    token(n, 42);
            std::vector<llama_pos>      pos(n);
            std::vector<int32_t>        n_seq_id(n, 1);
            std::vector<llama_seq_id *> seq_ids(n, &seq_id);
            std::iota(pos.begin(), pos.end(), 0);

            llama_ubatch ubatch = {};
            ubatch.n_tokens     = n;
            ubatch.n_seq_tokens = n;
            ubatch.n_seqs       = 1;
            ubatch.n_seqs_unq   = 1;
            ubatch.n_pos        = 1;
            ubatch.token        = token.data();
            ubatch.pos          = pos.data();
            ubatch.n_seq_id     = n_seq_id.data();
            ubatch.seq_id       = seq_ids.data();
            ubatch.seq_id_unq   = &seq_id;

            const auto sinfo = kv.find_slot(ubatch, false);
            GGML_ASSERT(!sinfo.empty() && sinfo.head() == 0);
            kv.apply_ubatch(sinfo, ubatch);
        }

        // stamp sentinel bytes into layer 0 K rows [0..127]
        ggml_tensor * k0_before = kv.get_k_storage(0);
        const size_t row_bytes  = k0_before->nb[1];
        std::vector<uint8_t> expected(128 * row_bytes);
        for (size_t i = 0; i < expected.size(); ++i) {
            expected[i] = (uint8_t) ((i * 131 + 17) & 0xff);
        }
        ggml_backend_tensor_set(k0_before, expected.data(), 0, expected.size());

        // grow 256 -> 512
        GGML_ASSERT(kv.resize(512));
        GGML_ASSERT(kv.get_size() == 512);
        GGML_ASSERT(kv.get_kv_size() == 512);
        GGML_ASSERT(kv.seq_pos_min(0) == 0);
        GGML_ASSERT(kv.seq_pos_max(0) == 127);

        // verify exact byte preservation on active rows and zero-fill on new rows
        ggml_tensor * k0_after = kv.get_k_storage(0);
        GGML_ASSERT(k0_after != k0_before);
        std::vector<uint8_t> actual(128 * row_bytes);
        ggml_backend_tensor_get(k0_after, actual.data(), 0, actual.size());
        GGML_ASSERT(actual == expected);

        std::vector<uint8_t> tail(128 * row_bytes, 0xaa);
        ggml_backend_tensor_get(k0_after, tail.data(), 256 * row_bytes, tail.size());
        GGML_ASSERT(std::all_of(tail.begin(), tail.end(), [](uint8_t b) { return b == 0; }));

        // verify cells beyond old capacity (e.g. cell 300) can now be populated & queried via seq_bits
        {
            const uint32_t n = 200;
            llama_seq_id seq_id = 0;
            std::vector<llama_token>    token(n, 7);
            std::vector<llama_pos>      pos(n);
            std::vector<int32_t>        n_seq_id(n, 1);
            std::vector<llama_seq_id *> seq_ids(n, &seq_id);
            std::iota(pos.begin(), pos.end(), 128);

            llama_ubatch ubatch = {};
            ubatch.n_tokens     = n;
            ubatch.n_seq_tokens = n;
            ubatch.n_seqs       = 1;
            ubatch.n_seqs_unq   = 1;
            ubatch.n_pos        = 1;
            ubatch.token        = token.data();
            ubatch.pos          = pos.data();
            ubatch.n_seq_id     = n_seq_id.data();
            ubatch.seq_id       = seq_ids.data();
            ubatch.seq_id_unq   = &seq_id;

            const auto sinfo = kv.find_slot(ubatch, false);
            GGML_ASSERT(!sinfo.empty() && sinfo.head() == 128);
            kv.apply_ubatch(sinfo, ubatch);
            GGML_ASSERT(kv.seq_pos_max(0) == 327);
            GGML_ASSERT(kv.get_cells(0).get_used() == 328);
        }

        // reject non-growing resize
        GGML_ASSERT(!kv.resize(512));
        GGML_ASSERT(!kv.resize(256));
    }

    // Dynamic KV cache grow on compact_idx QSA indexer cache (pooled k + raw ring)
    {
        std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_QWEN4EXP, llama_model_default_params()));
        init_model(*model, 1);
        model->hparams.indexer_head_size = 32;
        model->hparams.indexer_kpool     = 4;
        model->hparams.indexer_kpool_row = 2;
        model->hparams.n_embd_head_k_full     = 64;
        model->hparams.n_embd_head_k_mla_impl = 32;
        model->hparams.n_embd_head_v_mla_impl = 32;

        llama_kv_cache idx(*model, false, model->hparams, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0,
                false, false, true, 8192, 1, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr, "idx_");
        GGML_ASSERT(idx.is_compact_idx());
        GGML_ASSERT(idx.get_size() == 8192);
        GGML_ASSERT(idx.get_compact_pool_size() == (8192 / 4) + llama_kv_cache::COMPACT_POOL_PAD);

        // insert 64 cells -> 16 pools
        {
            const uint32_t n = 64;
            llama_seq_id seq_id = 0;
            std::vector<llama_token>    token(n, 1);
            std::vector<llama_pos>      pos(n);
            std::vector<int32_t>        n_seq_id(n, 1);
            std::vector<llama_seq_id *> seq_ids(n, &seq_id);
            std::iota(pos.begin(), pos.end(), 0);

            llama_ubatch ubatch = {};
            ubatch.n_tokens     = n;
            ubatch.n_seq_tokens = n;
            ubatch.n_seqs       = 1;
            ubatch.n_seqs_unq   = 1;
            ubatch.n_pos        = 1;
            ubatch.token        = token.data();
            ubatch.pos          = pos.data();
            ubatch.n_seq_id     = n_seq_id.data();
            ubatch.seq_id       = seq_ids.data();
            ubatch.seq_id_unq   = &seq_id;

            const auto sinfo = idx.find_slot(ubatch, false);
            GGML_ASSERT(!sinfo.empty());
            idx.apply_ubatch(sinfo, ubatch);
        }

        ggml_tensor * kp_before = idx.get_k_storage(0);
        ggml_tensor * kr_before = idx.get_k_raw_ring(0);
        const size_t pool_bytes = 16 * kp_before->nb[1];
        const size_t ring_bytes = ggml_nbytes(kr_before);

        std::vector<uint8_t> exp_pool(pool_bytes);
        std::vector<uint8_t> exp_ring(ring_bytes);
        for (size_t i = 0; i < exp_pool.size(); ++i) exp_pool[i] = (uint8_t) ((i * 37 + 5) & 0xff);
        for (size_t i = 0; i < exp_ring.size(); ++i) exp_ring[i] = (uint8_t) ((i * 53 + 9) & 0xff);
        ggml_backend_tensor_set(kp_before, exp_pool.data(), 0, exp_pool.size());
        ggml_backend_tensor_set(kr_before, exp_ring.data(), 0, exp_ring.size());

        // grow 8192 -> 16384
        GGML_ASSERT(idx.resize(16384));
        GGML_ASSERT(idx.get_size() == 16384);
        GGML_ASSERT(idx.get_compact_pool_size() == (16384 / 4) + llama_kv_cache::COMPACT_POOL_PAD);

        std::vector<uint8_t> act_pool(pool_bytes);
        std::vector<uint8_t> act_ring(ring_bytes);
        ggml_backend_tensor_get(idx.get_k_storage(0),  act_pool.data(), 0, act_pool.size());
        ggml_backend_tensor_get(idx.get_k_raw_ring(0), act_ring.data(), 0, act_ring.size());
        GGML_ASSERT(act_pool == exp_pool);
        GGML_ASSERT(act_ring == exp_ring);
    }

    // llama_kv_calc_grow_target edge cases
    {
        GGML_ASSERT(llama_kv_calc_grow_target(256,   257,    1024)   == 512);
        GGML_ASSERT(llama_kv_calc_grow_target(256,   600,    1024)   == 1024);
        GGML_ASSERT(llama_kv_calc_grow_target(12000, 12001,  100000) == 24064);
        GGML_ASSERT(llama_kv_calc_grow_target(12000, 30000,  100000) == 48128);
        GGML_ASSERT(llama_kv_calc_grow_target(60000, 70000,  100000) == 100000);
        GGML_ASSERT(llama_kv_calc_grow_target(256,   5000,   1000)   == 1000);
        GGML_ASSERT(llama_kv_calc_grow_target(0,     100,    512)    == 256);
        GGML_ASSERT(llama_kv_calc_grow_target(100,   200,    250)    == 250);
        GGML_ASSERT(llama_kv_calc_grow_target(256,   512,    0)      == 0);
        GGML_ASSERT(llama_kv_calc_grow_target(UINT32_MAX - 10u, UINT32_MAX, UINT32_MAX) == UINT32_MAX);
    }

    // Atomic dual-cache resize during hybrid-idx state_read (corrupt checkpoint after growth keeps mem_attn/mem_idx sizes equal)
    {
        struct vec_io_write : llama_io_write_i {
            std::vector<uint8_t> buf;

            void write(const void * src, size_t size) override {
                const auto * p = static_cast<const uint8_t *>(src);
                buf.insert(buf.end(), p, p + size);
            }

            void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
                const size_t pos = buf.size();
                buf.resize(pos + size);
                ggml_backend_tensor_get(tensor, buf.data() + pos, offset, size);
            }

            size_t n_bytes() override { return buf.size(); }
        };

        struct vec_io_read : llama_io_read_i {
            const uint8_t * data;
            size_t len;
            size_t pos = 0;

            vec_io_read(const uint8_t * d, size_t l) : data(d), len(l) {}

            void read(void * dst, size_t size) override {
                if (pos + size > len) {
                    throw std::runtime_error("truncated stream");
                }
                std::memcpy(dst, data + pos, size);
                pos += size;
            }

            void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
                if (pos + size > len) {
                    throw std::runtime_error("truncated tensor stream");
                }
                ggml_backend_tensor_set(tensor, data + pos, offset, size);
                pos += size;
            }

            size_t n_bytes() override { return pos; }
        };

        std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_QWEN4EXP, llama_model_default_params()));
        init_model(*model, 1);
        model->hparams.indexer_head_size = 4;
        model->hparams.indexer_kpool     = 0;
        model->hparams.indexer_kpool_row = 1;

        const auto filter_attn = [](int32_t il) { return il == 0; };
        const auto filter_recr = [](int32_t)    { return false; };
        const auto filter_idx  = [](int32_t il) { return il == 0; };

        llama_memory_hybrid_idx src(*model, false,
                GGML_TYPE_F16, GGML_TYPE_F16, false, 512, 0, LLAMA_SWA_TYPE_NONE,
                GGML_TYPE_F32, GGML_TYPE_F32, 1,
                1, 1, false, false, true,
                filter_attn, filter_recr, filter_idx);

        // populate 300 cells in both mem_attn and mem_idx on src
        {
            const uint32_t n = 300;
            llama_seq_id seq_id = 0;
            std::vector<llama_token>    token(n, 11);
            std::vector<llama_pos>      pos(n);
            std::vector<int32_t>        n_seq_id(n, 1);
            std::vector<llama_seq_id *> seq_ids(n, &seq_id);
            std::iota(pos.begin(), pos.end(), 0);

            llama_ubatch ubatch = {};
            ubatch.n_tokens     = n;
            ubatch.n_seq_tokens = n;
            ubatch.n_seqs       = 1;
            ubatch.n_seqs_unq   = 1;
            ubatch.n_pos        = 1;
            ubatch.token        = token.data();
            ubatch.pos          = pos.data();
            ubatch.n_seq_id     = n_seq_id.data();
            ubatch.seq_id       = seq_ids.data();
            ubatch.seq_id_unq   = &seq_id;

            const auto sinfo = src.get_mem_attn()->find_slot(ubatch, false);
            GGML_ASSERT(!sinfo.empty());
            src.get_mem_attn()->apply_ubatch(sinfo, ubatch);
            src.get_mem_idx()->apply_ubatch(sinfo, ubatch);
        }

        vec_io_write writer;
        src.state_write(writer, 0);

        // Case 1: corrupt/truncated stream during mem_attn tensor data AFTER growth 256 -> 512
        {
            llama_memory_hybrid_idx dst(*model, false,
                    GGML_TYPE_F16, GGML_TYPE_F16, false, 256, 0, LLAMA_SWA_TYPE_NONE,
                    GGML_TYPE_F32, GGML_TYPE_F32, 1,
                    1, 1, false, false, true,
                    filter_attn, filter_recr, filter_idx);
            dst.set_kv_size_max(1024);

            // truncate after mem_attn meta (~3608 bytes) and partway into mem_attn K data
            const size_t trunc_len = std::min(writer.buf.size() - 1, (size_t) 4200);
            vec_io_read reader(writer.buf.data(), trunc_len);

            bool threw = false;
            try {
                dst.state_read(reader, 0);
            } catch (const std::exception &) {
                threw = true;
            }
            GGML_ASSERT(threw);
            // both caches grew atomically together and dropped the failed sequence cleanly
            GGML_ASSERT(dst.get_mem_attn()->get_size() == 512);
            GGML_ASSERT(dst.get_mem_idx()->get_size()  == 512);
            GGML_ASSERT(dst.get_mem_attn()->get_cells(0).get_used() == 0);
            GGML_ASSERT(dst.get_mem_idx()->get_cells(0).get_used()  == 0);
        }

        // Case 2: valid stream grows both mem_attn and mem_idx 256 -> 512 and restores all 300 cells
        {
            llama_memory_hybrid_idx dst(*model, false,
                    GGML_TYPE_F16, GGML_TYPE_F16, false, 256, 0, LLAMA_SWA_TYPE_NONE,
                    GGML_TYPE_F32, GGML_TYPE_F32, 1,
                    1, 1, false, false, true,
                    filter_attn, filter_recr, filter_idx);
            dst.set_kv_size_max(1024);

            vec_io_read reader(writer.buf.data(), writer.buf.size());
            dst.state_read(reader, 0);

            GGML_ASSERT(dst.get_mem_attn()->get_size() == 512);
            GGML_ASSERT(dst.get_mem_idx()->get_size()  == 512);
            GGML_ASSERT(dst.get_mem_attn()->get_cells(0).get_used() == 300);
            GGML_ASSERT(dst.get_mem_idx()->get_cells(0).get_used()  == 300);
            GGML_ASSERT(dst.get_mem_attn()->seq_pos_max(0) == 299);
            GGML_ASSERT(dst.get_mem_idx()->seq_pos_max(0)  == 299);
        }
    }

    llama_backend_free();
    return 0;
}
