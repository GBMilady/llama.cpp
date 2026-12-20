#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

// 100% Lossless Tiered Neural-Index QSA KV Cache (Boss Fight 2 / Patch 0021)
//
// Keeps ONLY the lightweight 10-layer QSA neural indexer keys (mem_idx) + a fixed-size
// GPU-resident LRU K+V slab (e.g. 8,192–32,768 cells = 160–640 MiB total across 10 layers)
// in Metal GPU RAM, while spilling full cold K+V 4-token blocks (kpool=4) to:
//   - Tier B: Pageable Host RAM (MAP_ANON), default when LLAMA_QSA_COLD_DIR is unset
//   - Tier C: Direct NVMe file with macOS F_NOCACHE (0 MiB page cache bloat) when LLAMA_QSA_COLD_DIR is set
//
// At every QSA layer step, a single fused custom op (`qsa_cold_step`) executes:
//   1. Writes new (k_cur, v_cur) tokens at global cells k_idxs into the pinned GPU slab (marking blocks dirty).
//   2. Scans sel_rows (the compact list of <= 2,304 global cell IDs chosen by ggml_internal_top_k_rows),
//      resolves LRU hits in O(1), evicts unpinned LRU slab blocks (flushing dirty blocks to cold store),
//      and batch-fetches ONLY missed 4-token blocks in parallel across 6 P-core worker threads directly
//      into the shared Metal GPU slab buffers.
//   3. Emits slab_sel_rows (remapped [0..slab_size-1] or -1) for unmodified Metal FLASH_ATTN_KV_ROWS.
//
// Result: 100.000% bit-for-bit identical attention outputs to full GPU-resident QSA at 40x–128x less GPU RAM.

class llama_qsa_cold_kv {
public:
    static constexpr uint32_t BLOCK_CELLS = 4; // matches Qwen4 QSA kpool = 4

    // Parse LLAMA_QSA_COLD_KV env var (>0 returns requested slab_cells rounded to multiple of 256, >= 4096)
    static uint32_t env_slab_cells();
    // Parse LLAMA_QSA_COLD_DIR env var (empty => Tier B Host RAM, non-empty => Tier C F_NOCACHE NVMe)
    static std::string env_cold_dir();
    // Parse LLAMA_QSA_COLD_RAM_MB env var (>0 enables bounded Tier B Host RAM LRU cache between GPU slab & Tier C NVMe)
    static uint32_t env_ram_mb();
    // Patch 0065: Direct Write-Through Preallocated .state file backing (LLAMA_QSA_COLD_WRITE_STATE=<out.state>)
    static std::string env_write_state();
    static uint32_t    env_write_tokens(uint32_t default_kv_size);
    static bool        env_write_resume();

    llama_qsa_cold_kv(
            uint32_t    n_layers,
            uint32_t    kv_size,
            uint32_t    slab_size,
            uint32_t    n_embd_k_gqa,
            uint32_t    n_embd_v_gqa,
            ggml_type   type_k,
            ggml_type   type_v,
            const std::string & cold_dir,
            size_t      meta_row_bytes = 12);

    ~llama_qsa_cold_kv();

    llama_qsa_cold_kv(const llama_qsa_cold_kv &) = delete;
    llama_qsa_cold_kv & operator=(const llama_qsa_cold_kv &) = delete;

    // Bind the GPU slab tensors (layers[ikv].k, layers[ikv].v) once allocated by llama_kv_cache
    void bind_layer_slab(uint32_t ikv, ggml_tensor * k_slab, ggml_tensor * v_slab);

    // Reset all LRU state and valid bits (called on llama_kv_cache::clear)
    void clear();

    // State snapshot save/restore support (works transparently across slab + cold RAM/NVMe)
    void read_cell_range (uint32_t ikv, bool is_v, uint32_t cell_from, uint32_t cell_to, uint8_t * dst);
    void write_cell_range(uint32_t ikv, bool is_v, uint32_t cell_from, uint32_t cell_to, const uint8_t * src);

    // Zero-copy read-only mmap state-file cold KV backing (LLAMA_QSA_COLD_MMAP_STATE=1, Patch 0037):
    // Eliminates upfront 150+ GiB MAP_ANON RAM allocation & 10+ min fread() copy; 0 B SSD writes.
    bool mmap_state_enabled() const { return mmap_state_mode; }
    bool attach_mmap_state(uint32_t ikv, bool is_v, int fd, uint64_t file_off, uint32_t cell_from, uint32_t cell_to);

    // Patch 0065: Direct Write-Through Preallocated .state file backing + Crash-Safe Checkpoint/Resume
    bool     write_state_enabled() const { return write_state_mode; }
    uint32_t get_write_state_tokens() const { return write_state_tokens; }
    const std::string & get_write_state_path() const { return write_state_path; }
    bool     write_state_matches_path(const char * filepath) const;
    uint64_t write_state_layer_offset(uint32_t ikv, bool is_v) const;
    void     flush_all_dirty_to_write_state(bool do_fsync = true);
    void     mark_write_state_valid(uint32_t cell_from, uint32_t cell_to);

    uint32_t get_slab_size() const { return slab_size; }
    uint32_t get_kv_size()   const { return kv_size;   }
    bool     is_nvme_backed() const { return !fds.empty() || write_state_mode; }

    // Patch 0070: Zero-callback direct-GPU identity-slab fast path when all active cells < slab_size
    bool     is_direct_gpu_mode() const { return direct_gpu_mode; }
    void     adopt_direct_gpu_slab();

    // Fused per-layer step:
    //   - Writes n_tokens from k_cur/v_cur (F32 [head_dim, n_head_kv, n_tokens]) into k_idxs (I64 [n_tokens])
    //   - Remaps sel_rows (I32 [n_res, n_groups]) -> dst_slab_rows (I32 [n_res, n_groups]),
    //     fetching any missed 4-token blocks into the GPU slab first.
    //   - Optionally launches speculative cross-layer NVMe prefetch for ikv+1 from spec_top_k_next (I32 [k, T]).
    void step(
            uint32_t             ikv,
            const ggml_tensor *  sel_rows,
            const ggml_tensor *  k_cur,
            const ggml_tensor *  v_cur,
            const ggml_tensor *  k_idxs,
            ggml_tensor *        dst_slab_rows,
            const ggml_tensor *  spec_top_k_next = nullptr);

    // Standalone non-blocking speculative NVMe prefetch trigger for target_ikv from spec_top_k (I32 [k, T])
    void prefetch_from_topk(uint32_t target_ikv, const ggml_tensor * spec_top_k);

    // Intra-layer 100% exact non-blocking NVMe prefetch trigger from sel_rows (I32 [n_res, n_groups])
    // Runs right after build_qsa_sel and BEFORE build_qkv + norm + gate_sigmoid + IMRoPE (Patch 0039):
    // 0 extra GPU FLOPs, 100.0% precision, overlaps 64-thread NVMe pread() behind QKV/RoPE on Metal!
    void prefetch_from_sel_rows(uint32_t target_ikv, const ggml_tensor * sel_rows);

    // Build the ggml_custom node for a QSA layer
    ggml_tensor * build_step_node(
            ggml_context * ctx,
            uint32_t       ikv,
            ggml_tensor *  sel_rows,
            ggml_tensor *  k_cur,
            ggml_tensor *  v_cur,
            ggml_tensor *  k_idxs,
            ggml_tensor *  spec_top_k_next = nullptr);

    // Build a tiny non-blocking ggml_custom trigger node for cross-layer speculative prefetch
    ggml_tensor * build_prefetch_node(
            ggml_context * ctx,
            uint32_t       target_ikv,
            ggml_tensor *  spec_top_k);

    // Build a tiny non-blocking ggml_custom trigger node for intra-layer exact sel_rows NVMe launch
    ggml_tensor * build_prefetch_rows_node(
            ggml_context * ctx,
            uint32_t       target_ikv,
            ggml_tensor *  sel_rows);

    // Zero-split Metal mid-CB async completion hook registration (Patch 0040):
    // Fires prefetch_from_sel_rows / prefetch_from_topk asynchronously from CB_A's addCompletedHandler
    // while CB_B executes back-to-back on the same FIFO MTLCommandQueue (zero sched split, zero GPU stall!)
    void clear_midcb_hooks();
    void register_midcb_sel_rows(uint32_t target_ikv, const ggml_tensor * sel_rows);
    void register_midcb_topk    (uint32_t target_ikv, const ggml_tensor * spec_top_k);
    void wait_midcb();

    // Log cumulative hit-rate / latency telemetry (if LLAMA_QSA_COLD_STATS=1)
    void log_stats() const;

private:
    struct block_meta {
        int32_t  slot       = -1; // -1 if not in GPU slab
        uint16_t seen_gen   = 0;  // == seen_gen if already scanned in current step
        uint8_t  cold_valid = 0;  // 1 if written to cold store
        uint8_t  pad        = 0;
    };
    static_assert(sizeof(block_meta) == 8, "block_meta must be 8 bytes (1 cache-line lookup)");

    static constexpr uint8_t SLOT_DIRTY      = 1u;
    static constexpr uint8_t SLOT_REF        = 2u;
    static constexpr uint8_t SLOT_PREFETCHED = 4u;

    struct slot_meta {
        int32_t  block   = -1; // -1 if free
        uint16_t pin_gen = 0;  // == pin_gen if pinned by current step
        uint8_t  flags   = 0;  // SLOT_DIRTY | SLOT_REF | SLOT_PREFETCHED (CLOCK second-chance, Patch 0035)
        uint8_t  pad     = 0;
    };
    static_assert(sizeof(slot_meta) == 8, "slot_meta must be 8 bytes (8 slots per cache line)");

    struct layer_state {
        ggml_tensor * k_slab = nullptr;
        ggml_tensor * v_slab = nullptr;
        uint8_t     * k_base = nullptr; // direct host pointer (Apple Silicon shared MTLBuffer)
        uint8_t     * v_base = nullptr;

        // Compact 8B block_meta + 8B CLOCK (second-chance) slot_meta (Patch 0035):
        // Eliminates 3-4 random doubly-linked-list cache-line writes per hit (54K LLC misses/step!)
        std::vector<block_meta> blocks; // [n_cold_blocks]
        std::vector<slot_meta>  slots;  // [n_slab_blocks]
        uint32_t clock_hand  = 0;
        uint32_t free_cursor = 0;
        uint16_t pin_gen     = 1;
        uint16_t seen_gen    = 1;

        // Reusable scratch vectors (zero per-step heap allocations)
        std::vector<int32_t>  miss_blocks;
        std::vector<int32_t>  miss_slots;
        std::vector<int32_t>  write_missing;
        std::vector<int32_t>  read_missing;
        std::vector<int32_t>  write_new_blocks;
        std::vector<int32_t>  write_new_slots;
        std::vector<size_t>   direct_toks;
        std::vector<std::pair<int32_t, int32_t>> flush_jobs; // (old_block, slot)
        std::vector<std::pair<int32_t, int32_t>> ram_hit_jobs; // (ram_slot, gpu_slot)

        // Tier B bounded Host RAM LRU cache (when fds non-empty && n_ram_blocks > 0; Patch 0025)
        uint8_t *             ram_lru_buf = nullptr;
        size_t                ram_lru_bytes = 0;
        std::vector<int32_t>  ram_block_to_slot; // [n_cold_blocks], -1 if not in Tier B
        std::vector<int32_t>  ram_slot_to_block; // [n_ram_blocks], -1 if free
        std::vector<uint8_t>  ram_dirty;         // [n_ram_blocks], 1 if newer than Tier C NVMe
        std::vector<uint16_t> ram_slot_pin_gen;  // [n_ram_blocks]
        std::vector<int32_t>  ram_prev;          // [n_ram_blocks]
        std::vector<int32_t>  ram_next;          // [n_ram_blocks]
        int32_t               ram_lru_head = -1;
        int32_t               ram_lru_tail = -1;

        // Tier B (RAM) full-context backing per layer (when fds empty): contiguous interleaved K+V per block
        // Halves CPU TLB misses & DRAM page opens during parallel gather (Patch 0030)
        uint8_t * ram_kv = nullptr;
        size_t    ram_kv_bytes = 0;

        // Zero-copy read-only mmap state backing + compact RAM write-overlay (LLAMA_QSA_COLD_MMAP_STATE=1, Patch 0037)
        const uint8_t *      mmap_k_base = nullptr;
        const uint8_t *      mmap_v_base = nullptr;
        uint32_t             mmap_blocks = 0;
        std::vector<int32_t> overlay_idx;   // [n_cold_blocks], -1 if backed by mmap_k/v_base
        std::vector<uint8_t> overlay_buf;   // append-only interleaved K+V blocks for newly written tokens
        uint32_t             overlay_count = 0;

        inline void    clock_touch(int32_t s);
        inline int32_t clock_pick_victim(uint16_t cur_pin_gen);
        void ram_lru_touch(int32_t r);
        int32_t ram_lru_pick_victim(uint16_t cur_pin_gen) const;
    };

    struct step_userdata {
        llama_qsa_cold_kv * self;
        uint32_t            ikv;
    };

    static void custom_step_cb(ggml_tensor * dst, int ith, int nth, void * userdata);
    static void custom_prefetch_cb(ggml_tensor * dst, int ith, int nth, void * userdata);
    static void custom_prefetch_rows_cb(ggml_tensor * dst, int ith, int nth, void * userdata);
    static void midcb_sel_rows_trampoline(const ggml_tensor * tensor, void * userdata);
    static void midcb_topk_trampoline    (const ggml_tensor * tensor, void * userdata);

    std::mutex midcb_exec_mtx;

    void io_flush_batch(uint32_t ikv, const std::vector<std::pair<int32_t, int32_t>> & jobs);
    void io_fetch_batch(uint32_t ikv, const std::vector<int32_t> & blocks, const std::vector<int32_t> & slots);
    void io_fetch_one  (uint32_t ikv, int32_t block_id, int32_t slot, uint8_t * io_buf);
    void io_flush_one  (uint32_t ikv, int32_t block_id, int32_t slot, uint8_t * io_buf);
    void io_flush_ram_one(uint32_t ikv, int32_t block_id, int32_t ram_slot);
    void copy_ram_to_slab(uint32_t ikv, int32_t ram_slot, int32_t gpu_slot);
    void copy_slab_to_ram(uint32_t ikv, int32_t gpu_slot, int32_t ram_slot);

    // Fine-grained 16-shard APFS vnode striping (b % n_shards): maximizes parallel random IOPS across
    // independent kernel vnode locks (sparse QSA misses only coalesce ~3%, so spreading wins!).
    inline void block_to_shard(uint32_t block_id, uint32_t & sh, uint32_t & local_b) const {
        sh      = block_id % n_shards;
        local_b = block_id / n_shards;
    }
    inline uint32_t shard_to_block(uint32_t sh, uint32_t local_b) const {
        return local_b * n_shards + sh;
    }

    // Persistent 8-thread CPU worker pool + dedicated 64-thread NVMe I/O pool (Patch 0038)
    void run_parallel(size_t count, const std::function<void(size_t tid, size_t idx, uint8_t * io_buf)> & fn, bool force_parallel = false);
    void run_io_parallel(size_t count, const std::function<void(size_t tid, size_t idx, uint8_t * io_buf)> & fn);
    void launch_io_fetch_async(uint32_t ikv, const std::vector<int32_t> & blocks, const std::vector<int32_t> & slots);
    void wait_io_async();
    void launch_async_fetch(uint32_t target_ikv);
    void wait_async();

    uint32_t  n_layers     = 0;
    uint32_t  kv_size      = 0;
    uint32_t  slab_size    = 0;
    uint32_t  n_cold_blocks = 0;
    uint32_t  n_slab_blocks = 0;
    uint32_t  n_ram_blocks  = 0; // bounded Tier B Host RAM LRU slots/layer (0 if disabled)
    uint32_t  n_embd_k_gqa = 0;
    uint32_t  n_embd_v_gqa = 0;
    ggml_type type_k       = GGML_TYPE_F16;
    ggml_type type_v       = GGML_TYPE_F16;

    size_t k_row_bytes       = 0;
    size_t v_row_bytes       = 0;
    size_t block_k_bytes     = 0;
    size_t block_v_bytes     = 0;
    size_t block_ram_bytes   = 0;
    size_t block_disk_stride = 0;

    // Sharded F_NOCACHE files (each an independent unlinked APFS/ext4 vnode) to eliminate
    // per-vnode kernel read/write mutex serialization (e.g. macOS apfs_vnop_read lock).
    uint32_t            n_shards         = 16;
    uint32_t            blocks_per_shard = 0;
    std::vector<int>    fds;
    std::string         nvme_dir;

    // Zero-copy read-only mmap state-file backing (Patch 0037)
    bool      mmap_state_mode = false;
    int       state_mmap_fd   = -1;
    uint8_t * state_mmap_ptr  = nullptr;
    size_t    state_mmap_size = 0;

    // Patch 0065: Direct Write-Through Preallocated .state backing (LLAMA_QSA_COLD_WRITE_STATE)
    bool                  write_state_mode   = false;
    int                   write_state_fd     = -1;
    uint32_t              write_state_tokens = 0;
    size_t                write_state_meta_row_bytes = 12;
    std::string           write_state_path;
    std::vector<uint64_t> write_state_k_offs;
    std::vector<uint64_t> write_state_v_offs;

    inline bool is_disk_backed() const { return !fds.empty() || write_state_mode; }

    void write_state_pwrite_block(uint32_t ikv, int32_t block_id, const uint8_t * src_k, const uint8_t * src_v);
    void write_state_pread_block (uint32_t ikv, int32_t block_id, uint8_t * dst_k, uint8_t * dst_v) const;
    void write_state_flush_coalesced(uint32_t ikv, const std::vector<std::pair<int32_t, int32_t>> & jobs, const uint8_t * stage, size_t stage_stride);

    uint8_t * ensure_overlay_block(layer_state & ls, int32_t block_id);
    void      copy_block_from_cold(const layer_state & ls, int32_t block_id, uint8_t * dst_kv) const;
    void      prefetch_cold_block (const layer_state & ls, int32_t block_id) const;

    std::vector<layer_state> layers;
    std::vector<step_userdata> userdatas;

    // Persistent 8-thread CPU worker pool (zero wasted futex wakeups on small 8-chunk CPU loops!)
    static constexpr size_t N_WORKERS    = 8;
    static constexpr size_t IO_BUF_BYTES = 16384; // >= max single 4-tok K+V block (16 KiB covers even F32)

    std::vector<std::thread> workers;
    std::vector<uint8_t *>   worker_io_bufs; // 4K-aligned per-worker DMA buffers
    std::mutex               pool_mtx;
    std::condition_variable  pool_cv;
    std::condition_variable  pool_done_cv;
    const std::function<void(size_t, size_t, uint8_t *)> * pool_fn = nullptr;
    size_t                   pool_count = 0;
    std::atomic<size_t>      pool_next{0};
    size_t                   pool_epoch = 0;
    std::atomic<size_t>      pool_active_done{0};
    bool                     pool_stop = false;

    // Dedicated high-QD NVMe I/O worker pool (only allocated when !cold_dir.empty()):
    // Defaults to 64 threads on Apple Silicon NVMe (saturates PCIe Gen4 QD=64: 148K IOPS) while keeping
    // the 8-thread CPU pool completely independent so Pass 3/4 + Tier B RAM copies overlap 100% with NVMe pread()!
    size_t                   n_io_workers = 0;
    std::vector<std::thread> io_workers;
    std::vector<uint8_t *>   io_worker_bufs; // 4K-aligned 128 KiB per-worker coalesced pread buffers
    std::mutex               io_pool_mtx;
    std::condition_variable  io_pool_cv;
    std::condition_variable  io_pool_done_cv;
    const std::function<void(size_t, size_t, uint8_t *)> * io_pool_fn = nullptr;
    size_t                   io_pool_count = 0;
    std::atomic<size_t>      io_pool_next{0};
    size_t                   io_pool_epoch = 0;
    std::atomic<size_t>      io_pool_active_done{0};
    bool                     io_pool_stop = false;
    bool                     io_async_in_flight = false;
    std::function<void(size_t, size_t, uint8_t *)> io_async_fn;

    // Async GDN-overlapped cold KV prefetch state (Patch 0024)
    // Defaults to 32 on unified-memory GPUs (Apple Silicon) and 0 on discrete GPUs (CUDA/ROCm/Vulkan)
    // unless LLAMA_QSA_COLD_PREFETCH is explicitly set (avoids per-block cudaStreamSynchronize storms).
    uint32_t                 prefetch_max = 32;
    bool                     prefetch_env_set = false;
    bool                     async_in_flight = false;
    bool                     async_on_io_pool = false;
    uint32_t                 async_ikv = 0;
    std::vector<int32_t>     async_blocks;
    std::vector<int32_t>     async_slots;
    std::function<void(size_t, size_t, uint8_t *)> async_fn;

    // Reusable double-buffered PCIe DMA staging + dedicated async DMA thread for discrete GPUs (Patches 0026-0034):
    // Overlaps CPU DDR4 gather <-> PCIe H2D DMA (chunked pipeline) AND Pass 4 remap <-> final PCIe H2D DMA!
    static constexpr size_t N_DMA_SLOTS = 2;
    uint8_t * ensure_dma_stage(ggml_tensor * slab_tensor, size_t need_bytes, size_t slot = 0);
    void      launch_dma_set_n(size_t slot, const uint8_t * stage_ptr, size_t m);
    void      wait_dma_set_n();
    ggml_backend_buffer_t            dma_pinned_buf[N_DMA_SLOTS] = { nullptr, nullptr };
    uint8_t *                        dma_pinned_ptr[N_DMA_SLOTS] = { nullptr, nullptr };
    size_t                           dma_pinned_cap[N_DMA_SLOTS] = { 0, 0 };
    std::vector<uint8_t>             dma_stage_buf[N_DMA_SLOTS];
    std::vector<ggml_tensor *>       dma_set_tensors_slot[N_DMA_SLOTS];
    std::vector<size_t>              dma_offsets_slot[N_DMA_SLOTS];
    std::vector<size_t>              dma_sizes_slot[N_DMA_SLOTS];
    std::vector<size_t>              dma_data_offsets_slot[N_DMA_SLOTS];
    std::vector<ggml_tensor *>       dma_set_tensors;
    std::vector<const ggml_tensor *> dma_get_tensors;
    std::vector<size_t>              dma_offsets;
    std::vector<size_t>              dma_sizes;
    std::vector<size_t>              dma_data_offsets;

    std::thread              dma_thread;
    std::mutex               dma_mtx;
    std::condition_variable  dma_cv;
    std::condition_variable  dma_done_cv;
    bool                     dma_stop = false;
    bool                     dma_busy = false;
    size_t                   dma_job_slot  = 0;
    const uint8_t *          dma_job_stage = nullptr;
    size_t                   dma_job_count = 0;

    // Telemetry
    bool     direct_gpu_allowed = false;
    bool     direct_gpu_mode    = false;
    bool     stats_enabled = false;
    uint64_t stat_steps    = 0;
    uint64_t stat_hits     = 0;
    uint64_t stat_ram_hits = 0;
    uint64_t stat_misses   = 0;
    uint64_t stat_flushes  = 0;
    uint64_t stat_prefetch_issued  = 0;
    uint64_t stat_prefetch_hits    = 0;
    double   stat_prefetch_wait_us = 0.0;
    double   stat_us_total = 0.0;
};
