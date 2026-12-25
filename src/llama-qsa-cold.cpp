#include "llama-qsa-cold.h"

#include "llama-impl.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <stdexcept>

#if defined(__APPLE__) || defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif
#if defined(__APPLE__)
#include <dlfcn.h>
#include <pthread.h>
#include <pthread/qos.h>
#include <sys/resource.h>
#endif

namespace {
using midcb_cb_fn_t       = void (*)(const ggml_tensor *, void *);
using midcb_register_fn_t = void (*)(const ggml_tensor *, midcb_cb_fn_t, void *, void *);
using midcb_clear_fn_t    = void (*)(void *);
using midcb_wait_all_fn_t = void (*)(void);

struct midcb_api {
    midcb_register_fn_t reg  = nullptr;
    midcb_clear_fn_t    clr  = nullptr;
    midcb_wait_all_fn_t wait = nullptr;

    static const midcb_api & get() {
        static const midcb_api inst = []() {
            midcb_api a;
#if defined(__APPLE__)
            a.reg  = (midcb_register_fn_t) dlsym(RTLD_DEFAULT, "ggml_metal_midcb_register");
            a.clr  = (midcb_clear_fn_t)    dlsym(RTLD_DEFAULT, "ggml_metal_midcb_clear");
            a.wait = (midcb_wait_all_fn_t) dlsym(RTLD_DEFAULT, "ggml_metal_midcb_wait_all");
#endif
            return a;
        }();
        return inst;
    }
};
} // namespace

uint32_t llama_qsa_cold_kv::env_slab_cells() {
    const char * env = getenv("LLAMA_QSA_COLD_KV");
    if (!env || env[0] == '\0') {
        return 0;
    }
    long v = std::strtol(env, nullptr, 10);
    if (v <= 0) {
        return 0;
    }
    uint32_t cells = (uint32_t) std::max<long>(4096, v);
    cells = GGML_PAD(cells, 256u);
    return cells;
}

std::string llama_qsa_cold_kv::env_cold_dir() {
    const char * env = getenv("LLAMA_QSA_COLD_DIR");
    return (env && env[0] != '\0') ? std::string(env) : std::string();
}

uint32_t llama_qsa_cold_kv::env_ram_mb() {
    const char * env = getenv("LLAMA_QSA_COLD_RAM_MB");
    if (!env || env[0] == '\0') {
        return 0;
    }
    const long v = std::strtol(env, nullptr, 10);
    return v > 0 ? (uint32_t) std::min<long>(v, 65536) : 0u;
}

std::string llama_qsa_cold_kv::env_write_state() {
    const char * env = getenv("LLAMA_QSA_COLD_WRITE_STATE");
    return (env && env[0] != '\0') ? std::string(env) : std::string();
}

uint32_t llama_qsa_cold_kv::env_write_tokens(uint32_t default_kv_size) {
    const char * env = getenv("LLAMA_QSA_COLD_WRITE_TOKENS");
    if (!env || env[0] == '\0') {
        return default_kv_size;
    }
    const long long v = std::strtoll(env, nullptr, 10);
    if (v <= 0) {
        return default_kv_size;
    }
    return (uint32_t) std::min<uint64_t>((uint64_t) v, (uint64_t) default_kv_size);
}

bool llama_qsa_cold_kv::env_write_resume() {
    const char * env = getenv("LLAMA_QSA_COLD_WRITE_RESUME");
    return env && env[0] != '\0' && std::atoi(env) != 0;
}

static void convert_f32_row(ggml_type dst_type, const float * src, void * dst, int64_t n) {
    if (dst_type == GGML_TYPE_F16) {
        ggml_fp32_to_fp16_row(src, (ggml_fp16_t *) dst, n);
    } else if (dst_type == GGML_TYPE_F32) {
        memcpy(dst, src, (size_t) n * sizeof(float));
    } else {
        ggml_quantize_chunk(dst_type, src, dst, 0, 1, n, nullptr);
    }
}

inline void llama_qsa_cold_kv::layer_state::clock_touch(int32_t s) {
    slots[s].flags |= SLOT_REF;
}

inline int32_t llama_qsa_cold_kv::layer_state::clock_pick_victim(uint16_t cur_pin_gen) {
    const uint32_t n = (uint32_t) slots.size();
    slot_meta * __restrict__ smeta = slots.data();
    // O(1) fast path during initial slab fill before first wrap
    while (free_cursor < n) {
        const uint32_t s = free_cursor++;
        if (smeta[s].block < 0 && smeta[s].pin_gen != cur_pin_gen) {
            return (int32_t) s;
        }
    }
    // Linear hardware-prefetched CLOCK (second-chance) sweep over 8B slot_meta (8 slots/cache line)
    uint32_t hand = clock_hand;
    for (uint32_t iter = 0; iter < 2u * n; ++iter) {
        auto & sm = smeta[hand];
        if (sm.pin_gen != cur_pin_gen) {
            if ((sm.flags & SLOT_REF) == 0u) {
                const int32_t victim = (int32_t) hand;
                clock_hand = (hand + 1u < n) ? (hand + 1u) : 0u;
                return victim;
            }
            sm.flags &= (uint8_t) ~SLOT_REF;
        }
        hand = (hand + 1u < n) ? (hand + 1u) : 0u;
    }
    return -1;
}

void llama_qsa_cold_kv::layer_state::ram_lru_touch(int32_t r) {
    if (r == ram_lru_head) {
        return;
    }
    const int32_t p = ram_prev[r];
    const int32_t n = ram_next[r];
    if (p >= 0) {
        ram_next[p] = n;
    }
    if (n >= 0) {
        ram_prev[n] = p;
    } else {
        ram_lru_tail = p;
    }
    ram_prev[r] = -1;
    ram_next[r] = ram_lru_head;
    if (ram_lru_head >= 0) {
        ram_prev[ram_lru_head] = r;
    } else {
        ram_lru_tail = r;
    }
    ram_lru_head = r;
}

int32_t llama_qsa_cold_kv::layer_state::ram_lru_pick_victim(uint16_t cur_pin_gen) const {
    int32_t r = ram_lru_tail;
    while (r >= 0) {
        if (ram_slot_pin_gen[r] != cur_pin_gen) {
            return r;
        }
        r = ram_prev[r];
    }
    return -1;
}

llama_qsa_cold_kv::llama_qsa_cold_kv(
        uint32_t    n_layers,
        uint32_t    kv_size,
        uint32_t    slab_size,
        uint32_t    n_embd_k_gqa,
        uint32_t    n_embd_v_gqa,
        ggml_type   type_k,
        ggml_type   type_v,
        const std::string & cold_dir,
        size_t      meta_row_bytes) :
    n_layers(n_layers),
    kv_size(kv_size),
    slab_size(slab_size),
    n_cold_blocks((kv_size + BLOCK_CELLS - 1) / BLOCK_CELLS),
    n_slab_blocks(slab_size / BLOCK_CELLS),
    n_embd_k_gqa(n_embd_k_gqa),
    n_embd_v_gqa(n_embd_v_gqa),
    type_k(type_k),
    type_v(type_v),
    write_state_meta_row_bytes(meta_row_bytes) {
    GGML_ASSERT(slab_size >= BLOCK_CELLS && slab_size % BLOCK_CELLS == 0);

    k_row_bytes       = ggml_row_size(type_k, n_embd_k_gqa);
    v_row_bytes       = ggml_row_size(type_v, n_embd_v_gqa);
    block_k_bytes     = BLOCK_CELLS * k_row_bytes;
    block_v_bytes     = BLOCK_CELLS * v_row_bytes;
    block_ram_bytes   = block_k_bytes + block_v_bytes;
#if defined(__APPLE__) || defined(__linux__)
    // Default 4 KiB alignment maximizes random direct/F_NOCACHE decode IOPS (avoids 3-page straddle);
    // compact exact packing (LLAMA_QSA_COLD_PACK=1, auto-enabled for >1M contexts) cuts disk 1.88x for Q8_0 (4352B vs 8192B)
    const char * env_pack = getenv("LLAMA_QSA_COLD_PACK");
    const bool use_pack = env_pack ? (atoi(env_pack) != 0) : (kv_size > 1048576u);
    block_disk_stride = use_pack ? block_ram_bytes : GGML_PAD(block_ram_bytes, 4096u);
#else
    block_disk_stride = GGML_PAD(block_ram_bytes, 4096u);
#endif
    GGML_ASSERT(block_disk_stride <= IO_BUF_BYTES);

    const char * env_stats = getenv("LLAMA_QSA_COLD_STATS");
    stats_enabled = env_stats && atoi(env_stats) != 0;

    if (const char * env_pf = getenv("LLAMA_QSA_COLD_PREFETCH")) {
        const long v = std::strtol(env_pf, nullptr, 10);
        prefetch_max = v > 0 ? (uint32_t) std::min<long>(v, 512) : 0u;
        prefetch_env_set = true;
    }
    async_blocks.reserve(512);
    async_slots.reserve(512);

    // Allocate 4 KiB-aligned per-worker DMA buffers and launch persistent 8-thread CPU worker pool
    // (kept strictly at N_WORKERS=8 so small CPU loops never trigger 64-thread Mach futex storms).
    worker_io_bufs.resize(N_WORKERS, nullptr);
    for (size_t t = 0; t < N_WORKERS; ++t) {
        void * ptr = nullptr;
        if (posix_memalign(&ptr, 4096, IO_BUF_BYTES) != 0 || !ptr) {
            throw std::runtime_error("llama_qsa_cold_kv: posix_memalign failed");
        }
        memset(ptr, 0, IO_BUF_BYTES);
        worker_io_bufs[t] = (uint8_t *) ptr;
    }

    workers.reserve(N_WORKERS);
    for (size_t tid = 0; tid < N_WORKERS; ++tid) {
        workers.emplace_back([this, tid]() {
#if defined(__APPLE__)
            pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
            size_t local_epoch = 0;
            while (true) {
                const std::function<void(size_t, size_t, uint8_t *)> * fn = nullptr;
                size_t count = 0;
                {
                    std::unique_lock<std::mutex> lk(pool_mtx);
                    pool_cv.wait(lk, [&]() { return pool_stop || pool_epoch != local_epoch; });
                    if (pool_stop) {
                        return;
                    }
                    local_epoch = pool_epoch;
                    fn = pool_fn;
                    count = pool_count;
                }
                uint8_t * io_buf = worker_io_bufs[tid];
                while (true) {
                    const size_t idx = pool_next.fetch_add(1, std::memory_order_relaxed);
                    if (idx >= count) {
                        break;
                    }
                    (*fn)(tid, idx, io_buf);
                }
                if (pool_active_done.fetch_add(1, std::memory_order_acq_rel) + 1 == N_WORKERS) {
                    std::lock_guard<std::mutex> lk(pool_mtx);
                    pool_done_cv.notify_one();
                }
            }
        });
    }

    // Dedicated high-QD NVMe I/O worker pool (Patch 0038 + Patch 0065): spawned for cold_dir OR write_state_mode.
    // On Apple Silicon NVMe, defaults to 64 threads for 16-shard cold_dir and 16 threads for single-file write_state.
    write_state_path = env_write_state();
    write_state_mode = !write_state_path.empty();
    if (!cold_dir.empty() || write_state_mode) {
#if defined(__APPLE__)
        n_io_workers = write_state_mode ? 16 : 64;
#else
        n_io_workers = 16;
#endif
        if (const char * env_io = getenv("LLAMA_QSA_COLD_IO_THREADS")) {
            const long v = std::strtol(env_io, nullptr, 10);
            if (v >= 1 && v <= 128) {
                n_io_workers = (size_t) v;
            }
        }
        io_worker_bufs.resize(n_io_workers, nullptr);
        for (size_t t = 0; t < n_io_workers; ++t) {
            void * ptr = nullptr;
            if (posix_memalign(&ptr, 4096, IO_BUF_BYTES) != 0 || !ptr) {
                throw std::runtime_error("llama_qsa_cold_kv: posix_memalign (io_worker_bufs) failed");
            }
            memset(ptr, 0, IO_BUF_BYTES);
            io_worker_bufs[t] = (uint8_t *) ptr;
        }
        io_workers.reserve(n_io_workers);
        for (size_t tid = 0; tid < n_io_workers; ++tid) {
            io_workers.emplace_back([this, tid]() {
#if defined(__APPLE__)
                // Synchronous cold-KV read workers are joined by the foreground decode thread on misses,
                // so keep USER_INTERACTIVE by default (QOS_CLASS_BACKGROUND triggers XNU IOPOL_THROTTLE
                // disk sleeps & un-inheritable CV priority inversion). Opt-in via LLAMA_APPLE_BG_IO_QOS=1
                // pairs BACKGROUND QoS with IOPOL_PASSIVE to avoid VFS disk throttling.
                const char * bg_env = std::getenv("LLAMA_APPLE_BG_IO_QOS");
                const bool use_bg_qos = (bg_env != nullptr && bg_env[0] != '\0' && std::atoi(bg_env) != 0);
                pthread_set_qos_class_self_np(use_bg_qos ? QOS_CLASS_BACKGROUND : QOS_CLASS_USER_INTERACTIVE, 0);
                if (use_bg_qos) {
                    setiopolicy_np(IOPOL_TYPE_DISK, IOPOL_SCOPE_THREAD, IOPOL_PASSIVE);
                }
#endif
                size_t local_epoch = 0;
                while (true) {
                    const std::function<void(size_t, size_t, uint8_t *)> * fn = nullptr;
                    size_t count = 0;
                    {
                        std::unique_lock<std::mutex> lk(io_pool_mtx);
                        io_pool_cv.wait(lk, [&]() { return io_pool_stop || io_pool_epoch != local_epoch; });
                        if (io_pool_stop) {
                            return;
                        }
                        local_epoch = io_pool_epoch;
                        fn = io_pool_fn;
                        count = io_pool_count;
                    }
                    uint8_t * io_buf = io_worker_bufs[tid];
                    while (true) {
                        const size_t idx = io_pool_next.fetch_add(1, std::memory_order_relaxed);
                        if (idx >= count) {
                            break;
                        }
                        (*fn)(tid, idx, io_buf);
                    }
                    if (io_pool_active_done.fetch_add(1, std::memory_order_acq_rel) + 1 == n_io_workers) {
                        std::lock_guard<std::mutex> lk(io_pool_mtx);
                        io_pool_done_cv.notify_one();
                    }
                }
            });
        }
    }

    layers.resize(n_layers);
    userdatas.resize(n_layers);

    if (write_state_mode) {
#if defined(__APPLE__) || defined(__linux__)
        write_state_tokens = env_write_tokens(kv_size);
        const bool resume  = env_write_resume();

        // Exact byte offsets matching llama_context::state_seq_save_file(seq_id=0, tokens, write_state_tokens)
        // [magic(4)+ver(4)+n_tok(4)+tokens(4*N)] + [n_stream(4)+cell_count(4)+meta(meta_row_bytes*N)+v_trans(4)+n_layer(4)+n_rot_k(4)+n_rot_v(4)]
        const uint64_t kv_data_base   = 36ULL + (4ULL + (uint64_t) write_state_meta_row_bytes) * (uint64_t) write_state_tokens;
        const uint64_t k_layer_stride = 12ULL + (uint64_t) write_state_tokens * (uint64_t) k_row_bytes;
        const uint64_t v_layer_stride = 12ULL + (uint64_t) write_state_tokens * (uint64_t) v_row_bytes;
        const uint64_t v_data_base    = kv_data_base + (uint64_t) n_layers * k_layer_stride;
        const off_t    prealloc_bytes = (off_t) (v_data_base + (uint64_t) n_layers * v_layer_stride);

        write_state_k_offs.resize(n_layers);
        write_state_v_offs.resize(n_layers);
        for (uint32_t i = 0; i < n_layers; ++i) {
            write_state_k_offs[i] = kv_data_base + (uint64_t) i * k_layer_stride + 12ULL;
            write_state_v_offs[i] = v_data_base  + (uint64_t) i * v_layer_stride + 12ULL;
        }

        const int open_flags = resume ? (O_RDWR | O_CREAT) : (O_RDWR | O_CREAT | O_TRUNC);
        write_state_fd = open(write_state_path.c_str(), open_flags, 0644);
        if (write_state_fd < 0) {
            throw std::runtime_error(std::string("llama_qsa_cold_kv: failed to open write-through state ") +
                    write_state_path + ": " + strerror(errno));
        }
#if defined(__APPLE__)
        if (fcntl(write_state_fd, F_NOCACHE, 1) != 0) {
            LLAMA_LOG_WARN("%s: fcntl(F_NOCACHE) failed on write-through state: %s\n", __func__, strerror(errno));
        }
        fcntl(write_state_fd, F_RDAHEAD, 0);
#endif
        struct stat st{};
        if (fstat(write_state_fd, &st) != 0) {
            close(write_state_fd);
            write_state_fd = -1;
            throw std::runtime_error("llama_qsa_cold_kv: fstat failed on write-through state");
        }
        if (!resume || st.st_size < prealloc_bytes) {
            if (ftruncate(write_state_fd, prealloc_bytes) != 0) {
                close(write_state_fd);
                write_state_fd = -1;
                throw std::runtime_error(std::string("llama_qsa_cold_kv: ftruncate failed on write-through state: ") + strerror(errno));
            }
        }

        // Compact RAM write-overlay for any extra decode tokens generated past write_state_tokens
        for (uint32_t i = 0; i < n_layers; ++i) {
            layers[i].overlay_idx.assign(n_cold_blocks, -1);
            layers[i].overlay_count = 0;
        }

        // Optional bounded Tier B Host RAM LRU cache between GPU slab & write-through .state
        const uint32_t ram_mb = env_ram_mb();
        if (ram_mb > 0 && n_layers > 0) {
            const size_t per_layer_budget = ((size_t) ram_mb * 1024ULL * 1024ULL) / (size_t) n_layers;
            n_ram_blocks = (uint32_t) std::min<size_t>(n_cold_blocks, per_layer_budget / block_ram_bytes);
            if (n_ram_blocks < 256u) {
                n_ram_blocks = 0;
            }
        }
        if (n_ram_blocks > 0) {
            const size_t per_layer_bytes = (size_t) n_ram_blocks * block_ram_bytes;
            for (uint32_t i = 0; i < n_layers; ++i) {
                void * pr = mmap(nullptr, per_layer_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
                if (pr == MAP_FAILED) {
                    throw std::runtime_error("llama_qsa_cold_kv: mmap(Tier B RAM LRU) failed");
                }
                layers[i].ram_lru_buf   = (uint8_t *) pr;
                layers[i].ram_lru_bytes = per_layer_bytes;
            }
        }
        LLAMA_LOG_INFO("%s: Patch 0065 Write-Through Preallocated .state initialized (%s): path=%s, prealloc_tokens=%u / kv_size=%u (%.2f GiB KV region), Tier A GPU slab=%u cells (%.2f MiB), Tier B RAM LRU=%u cells (%.2f MiB)\n",
                __func__,
                resume ? "RESUME" : "FRESH",
                write_state_path.c_str(),
                write_state_tokens,
                kv_size,
                (double) prealloc_bytes / (1024.0 * 1024.0 * 1024.0),
                slab_size,
                (double) n_layers * (double) slab_size * (double) (k_row_bytes + v_row_bytes) / (1024.0 * 1024.0),
                n_ram_blocks * BLOCK_CELLS,
                (double) n_layers * (double) n_ram_blocks * (double) block_ram_bytes / (1024.0 * 1024.0));
#else
        throw std::runtime_error("llama_qsa_cold_kv: LLAMA_QSA_COLD_WRITE_STATE not supported on this OS");
#endif
    } else if (!cold_dir.empty()) {
#if defined(__APPLE__) || defined(__linux__)
        n_shards = 16;
        if (const char * env_sh = getenv("LLAMA_QSA_COLD_SHARDS")) {
            const long v = std::strtol(env_sh, nullptr, 10);
            if (v >= 1 && v <= 64) {
                n_shards = (uint32_t) v;
            }
        }
        blocks_per_shard = (n_cold_blocks + n_shards - 1u) / n_shards;
        nvme_dir = cold_dir;
        fds.assign(n_shards, -1);

        const off_t shard_bytes = (off_t) n_layers * (off_t) blocks_per_shard * (off_t) block_disk_stride;
        for (uint32_t sh = 0; sh < n_shards; ++sh) {
            char path_buf[1024];
            snprintf(path_buf, sizeof(path_buf), "%s/qsa_cold_%d_%p_s%02u.bin",
                    cold_dir.c_str(), (int) getpid(), (const void *) this, sh);
            const int sfd = open(path_buf, O_RDWR | O_CREAT | O_EXCL, 0600);
            if (sfd < 0) {
                for (int prev_fd : fds) {
                    if (prev_fd >= 0) close(prev_fd);
                }
                fds.clear();
                throw std::runtime_error(std::string("llama_qsa_cold_kv: failed to open ") + path_buf + ": " + strerror(errno));
            }
            // Immediately unlink so OS reclaims disk space even on crash/SIGKILL
            unlink(path_buf);
#if defined(__APPLE__)
            if (fcntl(sfd, F_NOCACHE, 1) != 0) {
                LLAMA_LOG_WARN("%s: fcntl(F_NOCACHE) failed on shard %u: %s\n", __func__, sh, strerror(errno));
            }
            // Disable APFS speculative read-ahead on random 4-8 KiB cold KV block pread()s!
            fcntl(sfd, F_RDAHEAD, 0);
#endif
            if (ftruncate(sfd, shard_bytes) != 0) {
                close(sfd);
                for (int prev_fd : fds) {
                    if (prev_fd >= 0) close(prev_fd);
                }
                fds.clear();
                throw std::runtime_error(std::string("llama_qsa_cold_kv: ftruncate failed: ") + strerror(errno));
            }
            fds[sh] = sfd;
        }
        const double total_gib = ((double) n_shards * (double) shard_bytes) / (1024.0 * 1024.0 * 1024.0);

        // Optional bounded Tier B Host RAM LRU cache between GPU slab (Tier A) and 16-shard NVMe (Tier C) (Patch 0025)
        const uint32_t ram_mb = env_ram_mb();
        if (ram_mb > 0 && n_layers > 0) {
            const size_t per_layer_budget = ((size_t) ram_mb * 1024ULL * 1024ULL) / (size_t) n_layers;
            n_ram_blocks = (uint32_t) std::min<size_t>(n_cold_blocks, per_layer_budget / block_ram_bytes);
            if (n_ram_blocks < 256u) {
                n_ram_blocks = 0;
            }
        }
        if (n_ram_blocks > 0) {
            const size_t per_layer_bytes = (size_t) n_ram_blocks * block_ram_bytes;
            for (uint32_t i = 0; i < n_layers; ++i) {
                void * pr = mmap(nullptr, per_layer_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
                if (pr == MAP_FAILED) {
                    throw std::runtime_error("llama_qsa_cold_kv: mmap(Tier B RAM LRU) failed");
                }
#if defined(__linux__) && defined(MADV_HUGEPAGE)
                static const bool use_thp = []() {
                    const char * e = getenv("LLAMA_QSA_COLD_THP");
                    return e != nullptr && atoi(e) != 0;
                }();
                if (use_thp) {
                    madvise(pr, per_layer_bytes, MADV_HUGEPAGE);
                }
#endif
                layers[i].ram_lru_buf   = (uint8_t *) pr;
                layers[i].ram_lru_bytes = per_layer_bytes;
            }
        }
        LLAMA_LOG_INFO("%s: Tier C F_NOCACHE NVMe cold store initialized: %u layers, %u cold cells (%u blocks x %zu B = %.2f GiB across %u vnode shards), Tier A GPU slab = %u cells (%.2f MiB), Tier B RAM LRU = %u cells (%.2f MiB)\n",
                __func__, n_layers, kv_size, n_cold_blocks, block_disk_stride,
                total_gib, n_shards,
                slab_size,
                (double) n_layers * (double) slab_size * (double) (k_row_bytes + v_row_bytes) / (1024.0 * 1024.0),
                n_ram_blocks * BLOCK_CELLS,
                (double) n_layers * (double) n_ram_blocks * (double) block_ram_bytes / (1024.0 * 1024.0));
#else
        throw std::runtime_error("llama_qsa_cold_kv: NVMe cold dir not supported on this OS");
#endif
    } else {
#if defined(__APPLE__) || defined(__linux__)
        const char * env_mmap_state = getenv("LLAMA_QSA_COLD_MMAP_STATE");
        mmap_state_mode = env_mmap_state != nullptr && atoi(env_mmap_state) != 0;
#endif
        if (mmap_state_mode) {
            for (uint32_t i = 0; i < n_layers; ++i) {
                layers[i].overlay_idx.assign(n_cold_blocks, -1);
                layers[i].overlay_buf.reserve(1024 * block_ram_bytes);
                layers[i].overlay_count = 0;
            }
            LLAMA_LOG_INFO("%s: Zero-copy Read-Only mmap State cold store initialized (Patch 0037): %u layers, %u cold cells (0 GiB upfront anon RAM, 0 B SSD writes), GPU slab = %u cells (%.2f MiB)\n",
                    __func__, n_layers, kv_size, slab_size,
                    (double) n_layers * (double) slab_size * (double) (k_row_bytes + v_row_bytes) / (1024.0 * 1024.0));
        } else {
            const size_t per_layer_kv = (size_t) n_cold_blocks * block_ram_bytes;
            for (uint32_t i = 0; i < n_layers; ++i) {
#if defined(__APPLE__) || defined(__linux__)
                void * pkv = mmap(nullptr, per_layer_kv, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
                if (pkv == MAP_FAILED) {
                    throw std::runtime_error("llama_qsa_cold_kv: mmap(MAP_ANON) failed");
                }
#if defined(__linux__) && defined(MADV_HUGEPAGE)
                static const bool use_thp = []() {
                    const char * e = getenv("LLAMA_QSA_COLD_THP");
                    return e != nullptr && atoi(e) != 0;
                }();
                if (use_thp) {
                    madvise(pkv, per_layer_kv, MADV_HUGEPAGE);
                }
#endif
                layers[i].ram_kv       = (uint8_t *) pkv;
                layers[i].ram_kv_bytes = per_layer_kv;
#else
                layers[i].ram_kv       = (uint8_t *) calloc(1, per_layer_kv);
                layers[i].ram_kv_bytes = per_layer_kv;
#endif
            }
            LLAMA_LOG_INFO("%s: Tier B Pageable Host RAM cold store initialized (interleaved KV): %u layers, %u cold cells (%.2f GiB virtual), GPU slab = %u cells (%.2f MiB)\n",
                    __func__, n_layers, kv_size,
                    (double) n_layers * (double) per_layer_kv / (1024.0 * 1024.0 * 1024.0),
                    slab_size,
                    (double) n_layers * (double) slab_size * (double) (k_row_bytes + v_row_bytes) / (1024.0 * 1024.0));
        }
    }

    for (uint32_t i = 0; i < n_layers; ++i) {
        auto & ls = layers[i];
        ls.blocks.assign(n_cold_blocks, block_meta{});
        ls.slots.assign(n_slab_blocks, slot_meta{});
        ls.clock_hand  = 0;
        ls.free_cursor = 0;
        ls.pin_gen     = 1;
        ls.seen_gen    = 1;
        ls.miss_blocks.reserve(1024);
        ls.miss_slots.reserve(1024);
        ls.write_missing.reserve(1024);
        ls.read_missing.reserve(1024);
        ls.write_new_blocks.reserve(1024);
        ls.write_new_slots.reserve(1024);
        ls.direct_toks.reserve(1024);
        ls.flush_jobs.reserve(1024);
        ls.ram_hit_jobs.reserve(1024);

        if (n_ram_blocks > 0) {
            ls.ram_block_to_slot.assign(n_cold_blocks, -1);
            ls.ram_slot_to_block.assign(n_ram_blocks, -1);
            ls.ram_dirty.assign(n_ram_blocks, 0);
            ls.ram_slot_pin_gen.assign(n_ram_blocks, 0);
            ls.ram_prev.resize(n_ram_blocks);
            ls.ram_next.resize(n_ram_blocks);
            for (uint32_t r = 0; r < n_ram_blocks; ++r) {
                ls.ram_prev[r] = (int32_t) r - 1;
                ls.ram_next[r] = (r + 1 < n_ram_blocks) ? (int32_t) (r + 1) : -1;
            }
            ls.ram_lru_head = 0;
            ls.ram_lru_tail = (int32_t) n_ram_blocks - 1;
        }

        userdatas[i] = { this, i };
    }

    // Start dedicated persistent DMA thread for overlapped gather<->DMA and Pass 4<->DMA (Patch 0034)
    dma_thread = std::thread([this]() {
#if defined(__APPLE__)
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
        while (true) {
            size_t slot = 0;
            const uint8_t * stage_ptr = nullptr;
            size_t m = 0;
            {
                std::unique_lock<std::mutex> lk(dma_mtx);
                dma_cv.wait(lk, [&]() { return dma_stop || dma_busy; });
                if (dma_stop) {
                    return;
                }
                slot      = dma_job_slot;
                stage_ptr = dma_job_stage;
                m         = dma_job_count;
            }
            if (m > 0 && stage_ptr != nullptr) {
                ggml_backend_tensor_set_n(
                        dma_set_tensors_slot[slot].data(),
                        stage_ptr,
                        dma_offsets_slot[slot].data(),
                        dma_sizes_slot[slot].data(),
                        dma_data_offsets_slot[slot].data(),
                        m);
            }
            {
                std::lock_guard<std::mutex> lk(dma_mtx);
                dma_busy = false;
            }
            dma_done_cv.notify_one();
        }
    });

    // Patch 0070: Zero-callback direct-GPU identity-slab fast path while all active cells < slab_size
    {
        const char * env_direct = getenv("LLAMA_QSA_COLD_DIRECT_GPU");
        const bool want_direct = (env_direct == nullptr || env_direct[0] == '\0') ? true : (atoi(env_direct) != 0);
        direct_gpu_allowed = want_direct && !mmap_state_mode && !write_state_mode;
        direct_gpu_mode    = direct_gpu_allowed;
        if (direct_gpu_mode) {
            LLAMA_LOG_INFO("%s: Patch 0070 direct-GPU fast path active for cells < %u (0 CPU callbacks until slab boundary)\n",
                    __func__, slab_size);
        }
    }
}

llama_qsa_cold_kv::~llama_qsa_cold_kv() {
    clear_midcb_hooks();
    wait_midcb();
    wait_async();
    wait_io_async();
    wait_dma_set_n();
    log_stats();

    {
        std::lock_guard<std::mutex> lk(dma_mtx);
        dma_stop = true;
    }
    dma_cv.notify_one();
    if (dma_thread.joinable()) {
        dma_thread.join();
    }

    if (!io_workers.empty()) {
        {
            std::lock_guard<std::mutex> lk(io_pool_mtx);
            io_pool_stop = true;
        }
        io_pool_cv.notify_all();
        for (auto & th : io_workers) {
            if (th.joinable()) {
                th.join();
            }
        }
        for (uint8_t * p : io_worker_bufs) {
            free(p);
        }
    }

    {
        std::lock_guard<std::mutex> lk(pool_mtx);
        pool_stop = true;
    }
    pool_cv.notify_all();
    for (auto & th : workers) {
        if (th.joinable()) {
            th.join();
        }
    }
    for (uint8_t * p : worker_io_bufs) {
        free(p);
    }

    for (size_t s = 0; s < N_DMA_SLOTS; ++s) {
        if (dma_pinned_buf[s]) {
            ggml_backend_buffer_free(dma_pinned_buf[s]);
            dma_pinned_buf[s] = nullptr;
            dma_pinned_ptr[s] = nullptr;
            dma_pinned_cap[s] = 0;
        }
    }

    for (int sfd : fds) {
        if (sfd >= 0) {
            close(sfd);
        }
    }
    fds.clear();
#if defined(__APPLE__) || defined(__linux__)
    if (state_mmap_ptr) {
        munmap(state_mmap_ptr, state_mmap_size);
        state_mmap_ptr  = nullptr;
        state_mmap_size = 0;
    }
    if (state_mmap_fd >= 0) {
        close(state_mmap_fd);
        state_mmap_fd = -1;
    }
    if (write_state_fd >= 0) {
        close(write_state_fd);
        write_state_fd = -1;
    }
#endif
    for (auto & ls : layers) {
#if defined(__APPLE__) || defined(__linux__)
        if (ls.ram_kv) {
            munmap(ls.ram_kv, ls.ram_kv_bytes);
            ls.ram_kv = nullptr;
        }
        if (ls.ram_lru_buf) {
            munmap(ls.ram_lru_buf, ls.ram_lru_bytes);
            ls.ram_lru_buf = nullptr;
        }
#else
        free(ls.ram_kv);
#endif
    }
}

static uint8_t * try_host_accessible_ptr(ggml_tensor * t) {
    if (!t || !t->buffer || !t->data) {
        return nullptr;
    }
    if (ggml_backend_buffer_is_host(t->buffer)) {
        return (uint8_t *) t->data;
    }
#if defined(__APPLE__)
    // Apple Silicon unified memory: Metal shared/mapped buffers ("MTL0", "MTL0_Mapped", or legacy "Metal")
    // expose direct CPU-accessible pointers. Exclude "_Private" GPU-only buffers.
    // On discrete GPUs (CUDA/ROCm/Vulkan), ggml_backend_buffer_get_base() returns a device pointer
    // that must NOT be dereferenced on the CPU.
    const char * bname = ggml_backend_buffer_name(t->buffer);
    if (bname &&
        (std::strstr(bname, "Metal") != nullptr || std::strncmp(bname, "MTL", 3) == 0) &&
        std::strstr(bname, "Private") == nullptr &&
        ggml_backend_buffer_get_base(t->buffer) != nullptr) {
        return (uint8_t *) t->data;
    }
#endif
    return nullptr;
}

void llama_qsa_cold_kv::bind_layer_slab(uint32_t ikv, ggml_tensor * k_slab, ggml_tensor * v_slab) {
    GGML_ASSERT(ikv < n_layers);
    auto & ls = layers[ikv];
    ls.k_slab = k_slab;
    ls.v_slab = v_slab;
    ls.k_base = try_host_accessible_ptr(k_slab);
    ls.v_base = try_host_accessible_ptr(v_slab);
}

void llama_qsa_cold_kv::adopt_direct_gpu_slab() {
    if (!direct_gpu_mode) {
        return;
    }
    direct_gpu_mode = false;
    for (auto & ls : layers) {
        for (uint32_t b = 0; b < n_slab_blocks; ++b) {
            ls.blocks[b].slot       = (int32_t) b;
            ls.blocks[b].cold_valid = 0;
            ls.slots[b].block       = (int32_t) b;
            ls.slots[b].pin_gen     = 0;
            ls.slots[b].flags       = SLOT_DIRTY | SLOT_REF;
        }
        ls.free_cursor = n_slab_blocks;
        ls.clock_hand  = 0;
    }
    LLAMA_LOG_INFO("%s: adopted %u direct-GPU identity slab cells into Tiered QSA (crossed slab boundary)\n",
            __func__, slab_size);
}

void llama_qsa_cold_kv::clear() {
    wait_midcb();
    wait_async();
    wait_io_async();
    wait_dma_set_n();
    direct_gpu_mode = direct_gpu_allowed;
    for (auto & ls : layers) {
        std::fill(ls.blocks.begin(), ls.blocks.end(), block_meta{});
        std::fill(ls.slots.begin(), ls.slots.end(), slot_meta{});
        ls.clock_hand  = 0;
        ls.free_cursor = 0;
        ls.pin_gen     = 1;
        ls.seen_gen    = 1;
        if (mmap_state_mode || write_state_mode) {
            ls.mmap_k_base   = nullptr;
            ls.mmap_v_base   = nullptr;
            ls.mmap_blocks   = 0;
            std::fill(ls.overlay_idx.begin(), ls.overlay_idx.end(), -1);
            ls.overlay_buf.clear();
            ls.overlay_count = 0;
        }
        if (n_ram_blocks > 0) {
            std::fill(ls.ram_block_to_slot.begin(), ls.ram_block_to_slot.end(), -1);
            std::fill(ls.ram_slot_to_block.begin(), ls.ram_slot_to_block.end(), -1);
            std::fill(ls.ram_dirty.begin(), ls.ram_dirty.end(), 0);
            std::fill(ls.ram_slot_pin_gen.begin(), ls.ram_slot_pin_gen.end(), 0);
            for (uint32_t r = 0; r < n_ram_blocks; ++r) {
                ls.ram_prev[r] = (int32_t) r - 1;
                ls.ram_next[r] = (r + 1 < n_ram_blocks) ? (int32_t) (r + 1) : -1;
            }
            ls.ram_lru_head = 0;
            ls.ram_lru_tail = (int32_t) n_ram_blocks - 1;
        }
    }
}

static bool pread_all(int fd, uint8_t * buf, size_t len, off_t off) {
    size_t done = 0;
    while (done < len) {
        const ssize_t nr = pread(fd, buf + done, len - done, off + (off_t) done);
        if (nr <= 0) {
            return false;
        }
        done += (size_t) nr;
    }
    return true;
}

static bool pwrite_all(int fd, const uint8_t * buf, size_t len, off_t off) {
    size_t done = 0;
    while (done < len) {
        const ssize_t nw = pwrite(fd, buf + done, len - done, off + (off_t) done);
        if (nw <= 0) {
            return false;
        }
        done += (size_t) nw;
    }
    return true;
}

bool llama_qsa_cold_kv::write_state_matches_path(const char * filepath) const {
#if defined(__APPLE__) || defined(__linux__)
    if (!write_state_mode || write_state_fd < 0 || !filepath || filepath[0] == '\0') {
        return false;
    }
    struct stat st_fd{};
    struct stat st_path{};
    if (fstat(write_state_fd, &st_fd) != 0) {
        return false;
    }
    if (stat(filepath, &st_path) == 0) {
        return st_fd.st_dev == st_path.st_dev && st_fd.st_ino == st_path.st_ino;
    }
    return write_state_path == filepath;
#else
    GGML_UNUSED(filepath);
    return false;
#endif
}

uint64_t llama_qsa_cold_kv::write_state_layer_offset(uint32_t ikv, bool is_v) const {
    GGML_ASSERT(write_state_mode && ikv < n_layers);
    return is_v ? write_state_v_offs[ikv] : write_state_k_offs[ikv];
}

void llama_qsa_cold_kv::write_state_pwrite_block(uint32_t ikv, int32_t block_id, const uint8_t * src_k, const uint8_t * src_v) {
    auto & ls = layers[ikv];
    const uint32_t cell0 = (uint32_t) block_id * BLOCK_CELLS;
    if (cell0 >= write_state_tokens) {
        const int32_t oidx = ls.overlay_idx[block_id];
        GGML_ASSERT(oidx >= 0);
        uint8_t * dst = ls.overlay_buf.data() + (size_t) oidx * block_ram_bytes;
        memcpy(dst,                 src_k, block_k_bytes);
        memcpy(dst + block_k_bytes, src_v, block_v_bytes);
        return;
    }
#if defined(__APPLE__) || defined(__linux__)
    const uint32_t n_rows = std::min<uint32_t>(BLOCK_CELLS, write_state_tokens - cell0);
    const size_t k_len = (size_t) n_rows * k_row_bytes;
    const size_t v_len = (size_t) n_rows * v_row_bytes;
    const off_t  k_off = (off_t) (write_state_k_offs[ikv] + (uint64_t) cell0 * (uint64_t) k_row_bytes);
    const off_t  v_off = (off_t) (write_state_v_offs[ikv] + (uint64_t) cell0 * (uint64_t) v_row_bytes);
    const bool ok_k = pwrite_all(write_state_fd, src_k, k_len, k_off);
    const bool ok_v = pwrite_all(write_state_fd, src_v, v_len, v_off);
    GGML_ASSERT(ok_k && ok_v);
#if defined(__linux__)
    posix_fadvise(write_state_fd, k_off, (off_t) k_len, POSIX_FADV_DONTNEED);
    posix_fadvise(write_state_fd, v_off, (off_t) v_len, POSIX_FADV_DONTNEED);
#endif
#else
    GGML_UNUSED(src_k); GGML_UNUSED(src_v);
#endif
}

void llama_qsa_cold_kv::write_state_pread_block(uint32_t ikv, int32_t block_id, uint8_t * dst_k, uint8_t * dst_v) const {
    const auto & ls = layers[ikv];
    const uint32_t cell0 = (uint32_t) block_id * BLOCK_CELLS;
    if (cell0 >= write_state_tokens) {
        const int32_t oidx = ls.overlay_idx[block_id];
        if (oidx >= 0) {
            const uint8_t * src = ls.overlay_buf.data() + (size_t) oidx * block_ram_bytes;
            memcpy(dst_k, src,                 block_k_bytes);
            memcpy(dst_v, src + block_k_bytes, block_v_bytes);
        } else {
            memset(dst_k, 0, block_k_bytes);
            memset(dst_v, 0, block_v_bytes);
        }
        return;
    }
#if defined(__APPLE__) || defined(__linux__)
    const uint32_t n_rows = std::min<uint32_t>(BLOCK_CELLS, write_state_tokens - cell0);
    const size_t k_len = (size_t) n_rows * k_row_bytes;
    const size_t v_len = (size_t) n_rows * v_row_bytes;
    const off_t  k_off = (off_t) (write_state_k_offs[ikv] + (uint64_t) cell0 * (uint64_t) k_row_bytes);
    const off_t  v_off = (off_t) (write_state_v_offs[ikv] + (uint64_t) cell0 * (uint64_t) v_row_bytes);
    const bool ok_k = pread_all(write_state_fd, dst_k, k_len, k_off);
    const bool ok_v = pread_all(write_state_fd, dst_v, v_len, v_off);
    GGML_ASSERT(ok_k && ok_v);
    if (n_rows < BLOCK_CELLS) {
        memset(dst_k + k_len, 0, block_k_bytes - k_len);
        memset(dst_v + v_len, 0, block_v_bytes - v_len);
    }
#else
    GGML_UNUSED(dst_k); GGML_UNUSED(dst_v);
#endif
}

void llama_qsa_cold_kv::write_state_flush_coalesced(
        uint32_t ikv,
        const std::vector<std::pair<int32_t, int32_t>> & jobs,
        const uint8_t * stage,
        size_t stage_stride) {
    if (jobs.empty()) {
        return;
    }
    auto & ls = layers[ikv];
    // Pre-allocate overlay blocks serially for any blocks past write_state_tokens
    for (const auto & jb : jobs) {
        if ((uint32_t) jb.first * BLOCK_CELLS >= write_state_tokens) {
            ensure_overlay_block(ls, jb.first);
        }
    }

    // Build index order sorted by block_id so contiguous eviction runs coalesce into large sequential pwrite()s
    struct flush_ref {
        int32_t block_id;
        int32_t slot;
        size_t  job_idx;
    };
    std::vector<flush_ref> order;
    order.reserve(jobs.size());
    for (size_t i = 0; i < jobs.size(); ++i) {
        order.push_back({jobs[i].first, jobs[i].second, i});
    }
    std::sort(order.begin(), order.end(), [](const flush_ref & a, const flush_ref & b) {
        return a.block_id < b.block_id;
    });

    const uint32_t full_blocks = write_state_tokens / BLOCK_CELLS;
    constexpr size_t MAX_RUN = 256;

    // Partition into contiguous runs of full write-state blocks vs tail/overlay singles
    std::vector<std::pair<size_t, size_t>> runs;
    runs.reserve(order.size());
    size_t idx = 0;
    while (idx < order.size()) {
        const uint32_t b0 = (uint32_t) order[idx].block_id;
        size_t end = idx + 1;
        if (b0 < full_blocks) {
            while (end < order.size() && (end - idx) < MAX_RUN &&
                   (uint32_t) order[end].block_id == (uint32_t) order[end - 1].block_id + 1u &&
                   (uint32_t) order[end].block_id < full_blocks) {
                ++end;
            }
        }
        runs.emplace_back(idx, end);
        idx = end;
    }

    auto exec_run = [&](size_t r_idx) {
        const size_t i0 = runs[r_idx].first;
        const size_t i1 = runs[r_idx].second;
        const size_t cnt = i1 - i0;
        const int32_t b0 = order[i0].block_id;

        if (cnt == 1 || (uint32_t) b0 >= full_blocks) {
            const auto & fr = order[i0];
            if (stage) {
                const uint8_t * s = stage + fr.job_idx * stage_stride;
                write_state_pwrite_block(ikv, fr.block_id, s, s + block_k_bytes);
            } else {
                const size_t k_off = (size_t) fr.slot * block_k_bytes;
                const size_t v_off = (size_t) fr.slot * block_v_bytes;
                write_state_pwrite_block(ikv, fr.block_id, ls.k_base + k_off, ls.v_base + v_off);
            }
            return;
        }
#if defined(__APPLE__) || defined(__linux__)
        const size_t k_bytes = cnt * block_k_bytes;
        const size_t v_bytes = cnt * block_v_bytes;
        std::vector<uint8_t> k_buf(k_bytes);
        std::vector<uint8_t> v_buf(v_bytes);
        for (size_t k = 0; k < cnt; ++k) {
            const auto & fr = order[i0 + k];
            if (stage) {
                const uint8_t * s = stage + fr.job_idx * stage_stride;
                memcpy(k_buf.data() + k * block_k_bytes, s,                 block_k_bytes);
                memcpy(v_buf.data() + k * block_v_bytes, s + block_k_bytes, block_v_bytes);
            } else {
                memcpy(k_buf.data() + k * block_k_bytes, ls.k_base + (size_t) fr.slot * block_k_bytes, block_k_bytes);
                memcpy(v_buf.data() + k * block_v_bytes, ls.v_base + (size_t) fr.slot * block_v_bytes, block_v_bytes);
            }
        }
        const uint64_t cell0 = (uint64_t) b0 * BLOCK_CELLS;
        const off_t k_off = (off_t) (write_state_k_offs[ikv] + cell0 * (uint64_t) k_row_bytes);
        const off_t v_off = (off_t) (write_state_v_offs[ikv] + cell0 * (uint64_t) v_row_bytes);
        const bool ok_k = pwrite_all(write_state_fd, k_buf.data(), k_bytes, k_off);
        const bool ok_v = pwrite_all(write_state_fd, v_buf.data(), v_bytes, v_off);
        GGML_ASSERT(ok_k && ok_v);
#if defined(__linux__)
        posix_fadvise(write_state_fd, k_off, (off_t) k_bytes, POSIX_FADV_DONTNEED);
        posix_fadvise(write_state_fd, v_off, (off_t) v_bytes, POSIX_FADV_DONTNEED);
#endif
#endif
    };

    if (runs.size() >= 4 && !io_workers.empty()) {
        run_io_parallel(runs.size(), [&](size_t /*tid*/, size_t r_idx, uint8_t * /*io_buf*/) {
            exec_run(r_idx);
        });
    } else {
        for (size_t r_idx = 0; r_idx < runs.size(); ++r_idx) {
            exec_run(r_idx);
        }
    }
}

void llama_qsa_cold_kv::flush_all_dirty_to_write_state(bool do_fsync) {
    if (!write_state_mode || write_state_fd < 0) {
        return;
    }
    wait_midcb();
    wait_async();
    wait_io_async();
    wait_dma_set_n();

    uint64_t total_flushed = 0;
    for (uint32_t ikv = 0; ikv < n_layers; ++ikv) {
        auto & ls = layers[ikv];
        // Refresh host ptrs in case flush is called before first step()
        if (!ls.k_base && ls.k_slab) {
            ls.k_base = try_host_accessible_ptr(ls.k_slab);
            ls.v_base = try_host_accessible_ptr(ls.v_slab);
        }
        // 1. Flush any dirty Tier B RAM LRU blocks first
        if (n_ram_blocks > 0) {
            for (uint32_t r = 0; r < n_ram_blocks; ++r) {
                const int32_t b = ls.ram_slot_to_block[r];
                if (b >= 0 && ls.ram_dirty[r]) {
                    const uint8_t * src = ls.ram_lru_buf + (size_t) r * block_ram_bytes;
                    if ((uint32_t) b * BLOCK_CELLS >= write_state_tokens) {
                        ensure_overlay_block(ls, b);
                    }
                    write_state_pwrite_block(ikv, b, src, src + block_k_bytes);
                    ls.blocks[b].cold_valid = 1;
                    ls.ram_dirty[r] = 0;
                    ++total_flushed;
                }
            }
        }
        // 2. Collect all dirty GPU slab slots and flush via coalesced sequential pwrite
        std::vector<std::pair<int32_t, int32_t>> dirty_jobs;
        for (uint32_t s = 0; s < n_slab_blocks; ++s) {
            const int32_t b = ls.slots[s].block;
            if (b >= 0 && (ls.slots[s].flags & SLOT_DIRTY)) {
                dirty_jobs.emplace_back(b, (int32_t) s);
            }
        }
        if (!dirty_jobs.empty()) {
            io_flush_batch(ikv, dirty_jobs);
            for (const auto & jb : dirty_jobs) {
                ls.slots[jb.second].flags &= (uint8_t) ~SLOT_DIRTY;
                ls.blocks[jb.first].cold_valid = 1;
            }
            total_flushed += dirty_jobs.size();
        }
    }
#if defined(__APPLE__) || defined(__linux__)
    if (do_fsync) {
        fsync(write_state_fd);
    }
#endif
    LLAMA_LOG_INFO("%s: flushed %llu dirty QSA cold KV blocks to write-through state (%s, fsync=%d)\n",
            __func__, (unsigned long long) total_flushed, write_state_path.c_str(), do_fsync ? 1 : 0);
}

void llama_qsa_cold_kv::mark_write_state_valid(uint32_t cell_from, uint32_t cell_to) {
    if (!write_state_mode || cell_from >= cell_to) {
        return;
    }
    const uint32_t b0 = cell_from / BLOCK_CELLS;
    const uint32_t b1 = std::min<uint32_t>(n_cold_blocks, (cell_to + BLOCK_CELLS - 1u) / BLOCK_CELLS);
    for (uint32_t ikv = 0; ikv < n_layers; ++ikv) {
        auto & ls = layers[ikv];
        for (uint32_t b = b0; b < b1; ++b) {
            ls.blocks[b].cold_valid = 1;
        }
    }
}

bool llama_qsa_cold_kv::attach_mmap_state(uint32_t ikv, bool is_v, int fd, uint64_t file_off, uint32_t cell_from, uint32_t cell_to) {
#if defined(__APPLE__) || defined(__linux__)
    if (!mmap_state_mode || !fds.empty() || ikv >= n_layers || fd < 0 || cell_from != 0 || cell_to > kv_size) {
        return false;
    }
    const uint32_t full_blocks = cell_to / BLOCK_CELLS;
    if (full_blocks == 0) {
        return false;
    }
    direct_gpu_mode    = false;
    direct_gpu_allowed = false;
    const size_t row_bytes = is_v ? v_row_bytes : k_row_bytes;
    const uint64_t need_end = file_off + (uint64_t) full_blocks * (uint64_t) BLOCK_CELLS * (uint64_t) row_bytes;

    if (!state_mmap_ptr) {
        struct stat st {};
        if (fstat(fd, &st) != 0 || st.st_size <= 0 || (uint64_t) st.st_size < need_end) {
            return false;
        }
        const int dfd = dup(fd);
        if (dfd < 0) {
            return false;
        }
        void * p = mmap(nullptr, (size_t) st.st_size, PROT_READ, MAP_SHARED, dfd, 0);
        if (p == MAP_FAILED) {
            close(dfd);
            return false;
        }
        madvise(p, (size_t) st.st_size, MADV_RANDOM);
        state_mmap_fd   = dfd;
        state_mmap_ptr  = (uint8_t *) p;
        state_mmap_size = (size_t) st.st_size;
        LLAMA_LOG_INFO("%s: attached read-only zero-copy mmap state (%.2f GiB, 0 B SSD writes, MADV_RANDOM)\n",
                __func__, (double) state_mmap_size / (1024.0 * 1024.0 * 1024.0));
    } else if (need_end > (uint64_t) state_mmap_size) {
        return false;
    }

    auto & ls = layers[ikv];
    if (is_v) {
        ls.mmap_v_base = state_mmap_ptr + file_off;
    } else {
        ls.mmap_k_base = state_mmap_ptr + file_off;
    }
    if (ls.mmap_blocks == 0 || full_blocks < ls.mmap_blocks) {
        ls.mmap_blocks = full_blocks;
    }
    for (uint32_t b = 0; b < full_blocks; ++b) {
        ls.blocks[b].cold_valid = 1;
        ls.overlay_idx[b] = -1;
        const int32_t s = ls.blocks[b].slot;
        if (s >= 0) {
            ls.blocks[b].slot = -1;
            ls.slots[s].block = -1;
            ls.slots[s].flags = 0;
        }
    }
    return true;
#else
    GGML_UNUSED_VARS(ikv, is_v, fd, file_off, cell_from, cell_to);
    return false;
#endif
}

uint8_t * llama_qsa_cold_kv::ensure_overlay_block(layer_state & ls, int32_t block_id) {
    int32_t oidx = ls.overlay_idx[block_id];
    if (oidx >= 0) {
        return ls.overlay_buf.data() + (size_t) oidx * block_ram_bytes;
    }
    oidx = (int32_t) ls.overlay_count++;
    ls.overlay_idx[block_id] = oidx;
    const size_t new_size = (size_t) ls.overlay_count * block_ram_bytes;
    if (ls.overlay_buf.capacity() < new_size) {
        ls.overlay_buf.reserve(std::max(new_size, ls.overlay_buf.capacity() * 2));
    }
    ls.overlay_buf.resize(new_size);
    uint8_t * dst = ls.overlay_buf.data() + (size_t) oidx * block_ram_bytes;
    if ((uint32_t) block_id < ls.mmap_blocks && ls.mmap_k_base && ls.mmap_v_base) {
        memcpy(dst,                 ls.mmap_k_base + (size_t) block_id * block_k_bytes, block_k_bytes);
        memcpy(dst + block_k_bytes, ls.mmap_v_base + (size_t) block_id * block_v_bytes, block_v_bytes);
    } else {
        memset(dst, 0, block_ram_bytes);
    }
    return dst;
}

void llama_qsa_cold_kv::copy_block_from_cold(const layer_state & ls, int32_t block_id, uint8_t * dst_kv) const {
    if (!mmap_state_mode) {
        memcpy(dst_kv, ls.ram_kv + (size_t) block_id * block_ram_bytes, block_ram_bytes);
        return;
    }
    const int32_t oidx = ls.overlay_idx[block_id];
    if (oidx >= 0) {
        memcpy(dst_kv, ls.overlay_buf.data() + (size_t) oidx * block_ram_bytes, block_ram_bytes);
    } else if ((uint32_t) block_id < ls.mmap_blocks && ls.mmap_k_base && ls.mmap_v_base) {
        memcpy(dst_kv,                 ls.mmap_k_base + (size_t) block_id * block_k_bytes, block_k_bytes);
        memcpy(dst_kv + block_k_bytes, ls.mmap_v_base + (size_t) block_id * block_v_bytes, block_v_bytes);
    } else {
        memset(dst_kv, 0, block_ram_bytes);
    }
}

void llama_qsa_cold_kv::prefetch_cold_block(const layer_state & ls, int32_t block_id) const {
    if (!mmap_state_mode) {
        const uint8_t * pf = ls.ram_kv + (size_t) block_id * block_ram_bytes;
        __builtin_prefetch(pf, 0, 0);
        __builtin_prefetch(pf + 1024, 0, 0);
        __builtin_prefetch(pf + 2048, 0, 0);
        __builtin_prefetch(pf + 3072, 0, 0);
        return;
    }
    const int32_t oidx = ls.overlay_idx[block_id];
    if (oidx >= 0) {
        const uint8_t * pf = ls.overlay_buf.data() + (size_t) oidx * block_ram_bytes;
        __builtin_prefetch(pf, 0, 0);
        __builtin_prefetch(pf + 1024, 0, 0);
    } else if ((uint32_t) block_id < ls.mmap_blocks && ls.mmap_k_base && ls.mmap_v_base) {
        __builtin_prefetch(ls.mmap_k_base + (size_t) block_id * block_k_bytes, 0, 0);
        __builtin_prefetch(ls.mmap_v_base + (size_t) block_id * block_v_bytes, 0, 0);
    }
}

void llama_qsa_cold_kv::read_cell_range(uint32_t ikv, bool is_v, uint32_t cell_from, uint32_t cell_to, uint8_t * dst) {
    wait_async();
    GGML_ASSERT(ikv < n_layers && cell_from <= cell_to && cell_to <= kv_size);
    if (cell_from == cell_to) {
        return;
    }
    auto & ls = layers[ikv];
    const size_t row_bytes = is_v ? v_row_bytes : k_row_bytes;

    // Patch 0070: Direct-GPU identity-slab read path
    if (direct_gpu_mode) {
        const uint32_t slab_end = std::min<uint32_t>(cell_to, slab_size);
        if (cell_from < slab_end) {
            const size_t off = (size_t) cell_from * row_bytes;
            const size_t len = (size_t) (slab_end - cell_from) * row_bytes;
            if (!is_v) {
                if (ls.k_base) memcpy(dst, ls.k_base + off, len);
                else ggml_backend_tensor_get(ls.k_slab, dst, off, len);
            } else {
                if (ls.v_base) memcpy(dst, ls.v_base + off, len);
                else ggml_backend_tensor_get(ls.v_slab, dst, off, len);
            }
        }
        if (slab_end < cell_to) {
            memset(dst + (size_t) (slab_end - cell_from) * row_bytes, 0, (size_t) (cell_to - slab_end) * row_bytes);
        }
        return;
    }

    // Direct read path for write_state_mode (Patch 0065)
    if (write_state_mode) {
#if defined(__APPLE__) || defined(__linux__)
        const uint32_t disk_end = std::min<uint32_t>(cell_to, write_state_tokens);
        if (cell_from < disk_end) {
            const uint64_t base_off = is_v ? write_state_v_offs[ikv] : write_state_k_offs[ikv];
            const size_t   n_bytes  = (size_t) (disk_end - cell_from) * row_bytes;
            const bool ok = pread_all(write_state_fd, dst, n_bytes, (off_t) (base_off + (uint64_t) cell_from * (uint64_t) row_bytes));
            GGML_ASSERT(ok);
        }
        if (disk_end < cell_to) {
            memset(dst + (size_t) (disk_end - cell_from) * row_bytes, 0, (size_t) (cell_to - disk_end) * row_bytes);
        }
#endif
        // Overlay any newer cells resident in Tier B RAM LRU, overlay_buf, or GPU slab
        for (uint32_t c = cell_from; c < cell_to; ++c) {
            const int32_t b = (int32_t) (c / BLOCK_CELLS);
            const uint32_t r = c % BLOCK_CELLS;
            const int32_t s = ls.blocks[b].slot;
            const int32_t r_ram = (n_ram_blocks > 0) ? ls.ram_block_to_slot[b] : -1;
            uint8_t * out = dst + (size_t) (c - cell_from) * row_bytes;
            if (s >= 0) {
                const size_t off = ((size_t) s * BLOCK_CELLS + r) * row_bytes;
                if (!is_v) {
                    if (ls.k_base) memcpy(out, ls.k_base + off, row_bytes);
                    else ggml_backend_tensor_get(ls.k_slab, out, off, row_bytes);
                } else {
                    if (ls.v_base) memcpy(out, ls.v_base + off, row_bytes);
                    else ggml_backend_tensor_get(ls.v_slab, out, off, row_bytes);
                }
            } else if (r_ram >= 0) {
                const uint8_t * blk = ls.ram_lru_buf + (size_t) r_ram * block_ram_bytes;
                memcpy(out, blk + (is_v ? block_k_bytes : 0) + (size_t) r * row_bytes, row_bytes);
            } else if (c >= write_state_tokens) {
                const int32_t oidx = ls.overlay_idx[b];
                if (oidx >= 0) {
                    const uint8_t * blk = ls.overlay_buf.data() + (size_t) oidx * block_ram_bytes;
                    memcpy(out, blk + (is_v ? block_k_bytes : 0) + (size_t) r * row_bytes, row_bytes);
                }
            } else if (!ls.blocks[b].cold_valid) {
                memset(out, 0, row_bytes);
            }
        }
        return;
    }

    // Fast path for Tier C sharded F_NOCACHE NVMe: read contiguous slice per shard in parallel!
    const uint32_t b0 = cell_from / BLOCK_CELLS;
    const uint32_t b1 = (cell_to + BLOCK_CELLS - 1) / BLOCK_CELLS;
    std::vector<uint8_t *> shard_bufs;
    std::vector<uint32_t>  shard_lo;
    std::vector<uint32_t>  shard_cnt;
    if (!fds.empty() && b0 < b1) {
        shard_bufs.assign(n_shards, nullptr);
        shard_lo.assign(n_shards, UINT32_MAX);
        shard_cnt.assign(n_shards, 0);
        std::vector<uint32_t> shard_hi(n_shards, 0);
        std::vector<uint8_t>  shard_has_cold(n_shards, 0);
        for (uint32_t b = b0; b < b1; ++b) {
            uint32_t sh = 0, lb = 0;
            block_to_shard(b, sh, lb);
            if (lb < shard_lo[sh]) shard_lo[sh] = lb;
            if (lb > shard_hi[sh]) shard_hi[sh] = lb;
            const bool in_ram = (n_ram_blocks > 0 && ls.ram_block_to_slot[b] >= 0);
            if (ls.blocks[b].slot < 0 && !in_ram && ls.blocks[b].cold_valid) {
                shard_has_cold[sh] = 1;
            }
        }
        std::vector<uint32_t> active_shards;
        active_shards.reserve(n_shards);
        for (uint32_t sh = 0; sh < n_shards; ++sh) {
            if (!shard_has_cold[sh] || shard_lo[sh] == UINT32_MAX) continue;
            const uint32_t cnt = shard_hi[sh] - shard_lo[sh] + 1u;
            shard_cnt[sh] = cnt;
            const size_t bytes = (size_t) cnt * block_disk_stride;
            const int rc = posix_memalign((void **) &shard_bufs[sh], 4096, bytes);
            GGML_ASSERT(rc == 0 && shard_bufs[sh] != nullptr);
            active_shards.push_back(sh);
        }
        if (!active_shards.empty()) {
            run_io_parallel(active_shards.size(), [&](size_t /*tid*/, size_t idx, uint8_t * /*io_buf*/) {
                const uint32_t sh = active_shards[idx];
                const off_t disk_off = ((off_t) ikv * (off_t) blocks_per_shard + (off_t) shard_lo[sh]) * (off_t) block_disk_stride;
                const bool ok = pread_all(fds[sh], shard_bufs[sh], (size_t) shard_cnt[sh] * block_disk_stride, disk_off);
                GGML_ASSERT(ok);
            });
        }
    }

    for (uint32_t c = cell_from; c < cell_to; ++c) {
        const int32_t b = (int32_t) (c / BLOCK_CELLS);
        const uint32_t r = c % BLOCK_CELLS;
        const int32_t s = ls.blocks[b].slot;
        const int32_t r_ram = (n_ram_blocks > 0) ? ls.ram_block_to_slot[b] : -1;
        uint8_t * out = dst + (size_t) (c - cell_from) * row_bytes;
        if (s >= 0) {
            const size_t off = ((size_t) s * BLOCK_CELLS + r) * row_bytes;
            if (!is_v) {
                if (ls.k_base) memcpy(out, ls.k_base + off, row_bytes);
                else ggml_backend_tensor_get(ls.k_slab, out, off, row_bytes);
            } else {
                if (ls.v_base) memcpy(out, ls.v_base + off, row_bytes);
                else ggml_backend_tensor_get(ls.v_slab, out, off, row_bytes);
            }
        } else if (r_ram >= 0) {
            const uint8_t * blk = ls.ram_lru_buf + (size_t) r_ram * block_ram_bytes;
            const uint8_t * src = blk + (is_v ? block_k_bytes : 0) + (size_t) r * row_bytes;
            memcpy(out, src, row_bytes);
        } else if (ls.blocks[b].cold_valid) {
            if (!fds.empty()) {
                uint32_t sh = 0, lb = 0;
                block_to_shard((uint32_t) b, sh, lb);
                const uint32_t local_idx = lb - shard_lo[sh];
                const uint8_t * blk = shard_bufs[sh] + (size_t) local_idx * block_disk_stride;
                const uint8_t * src = blk + (is_v ? block_k_bytes : 0) + (size_t) r * row_bytes;
                memcpy(out, src, row_bytes);
            } else if (mmap_state_mode) {
                const int32_t oidx = ls.overlay_idx[b];
                if (oidx >= 0) {
                    const uint8_t * blk = ls.overlay_buf.data() + (size_t) oidx * block_ram_bytes;
                    memcpy(out, blk + (is_v ? block_k_bytes : 0) + (size_t) r * row_bytes, row_bytes);
                } else if ((uint32_t) b < ls.mmap_blocks && (is_v ? ls.mmap_v_base : ls.mmap_k_base)) {
                    const uint8_t * base = is_v ? ls.mmap_v_base : ls.mmap_k_base;
                    memcpy(out, base + (size_t) c * row_bytes, row_bytes);
                } else {
                    memset(out, 0, row_bytes);
                }
            } else {
                const uint8_t * blk = ls.ram_kv + (size_t) b * block_ram_bytes;
                memcpy(out, blk + (is_v ? block_k_bytes : 0) + (size_t) r * row_bytes, row_bytes);
            }
        } else {
            memset(out, 0, row_bytes);
        }
    }

    for (uint8_t * p : shard_bufs) {
        if (p) free(p);
    }
}

void llama_qsa_cold_kv::write_cell_range(uint32_t ikv, bool is_v, uint32_t cell_from, uint32_t cell_to, const uint8_t * src) {
    wait_async();
    GGML_ASSERT(ikv < n_layers && cell_from <= cell_to && cell_to <= kv_size);
    if (cell_from == cell_to) {
        return;
    }
    auto & ls = layers[ikv];
    const size_t row_bytes = is_v ? v_row_bytes : k_row_bytes;

    // Patch 0070: Direct-GPU identity-slab write path (stay zero-callback if within slab_size)
    if (direct_gpu_mode) {
        if (cell_to <= slab_size && !mmap_state_mode && !write_state_mode) {
            const size_t off = (size_t) cell_from * row_bytes;
            const size_t len = (size_t) (cell_to - cell_from) * row_bytes;
            if (!is_v) {
                if (ls.k_base) memcpy(ls.k_base + off, src, len);
                else ggml_backend_tensor_set(ls.k_slab, src, off, len);
            } else {
                if (ls.v_base) memcpy(ls.v_base + off, src, len);
                else ggml_backend_tensor_set(ls.v_slab, src, off, len);
            }
            return;
        }
        adopt_direct_gpu_slab();
    }

    if (write_state_mode) {
#if defined(__APPLE__) || defined(__linux__)
        const uint32_t disk_end = std::min<uint32_t>(cell_to, write_state_tokens);
        if (cell_from < disk_end) {
            const uint64_t base_off = is_v ? write_state_v_offs[ikv] : write_state_k_offs[ikv];
            const size_t   n_bytes  = (size_t) (disk_end - cell_from) * row_bytes;
            const bool ok = pwrite_all(write_state_fd, src, n_bytes, (off_t) (base_off + (uint64_t) cell_from * (uint64_t) row_bytes));
            GGML_ASSERT(ok);
        }
#endif
        const uint32_t b0 = cell_from / BLOCK_CELLS;
        const uint32_t b1 = (cell_to + BLOCK_CELLS - 1u) / BLOCK_CELLS;
        const size_t kv_off = is_v ? block_k_bytes : 0;
        for (uint32_t b = b0; b < b1; ++b) {
            if (b * BLOCK_CELLS >= write_state_tokens) {
                uint8_t * blk = ensure_overlay_block(ls, (int32_t) b) + kv_off;
                for (uint32_t r = 0; r < BLOCK_CELLS; ++r) {
                    const uint32_t c = b * BLOCK_CELLS + r;
                    if (c >= cell_from && c < cell_to) {
                        memcpy(blk + (size_t) r * row_bytes, src + (size_t) (c - cell_from) * row_bytes, row_bytes);
                    }
                }
            }
            ls.blocks[b].cold_valid = 1;
            const int32_t s = ls.blocks[b].slot;
            if (s >= 0) {
                ls.blocks[b].slot = -1;
                ls.slots[s].block = -1;
                ls.slots[s].flags = 0;
            }
        }
        return;
    }

    if (fds.empty()) {
        // Tier B Host RAM (interleaved K+V per block) or zero-copy mmap state overlay
        const uint32_t b0 = cell_from / BLOCK_CELLS;
        const uint32_t b1 = (cell_to + BLOCK_CELLS - 1) / BLOCK_CELLS;
        const size_t n_blk = (size_t) (b1 - b0);
        const size_t kv_off = is_v ? block_k_bytes : 0;
        const size_t blk_len = is_v ? block_v_bytes : block_k_bytes;
        const bool aligned_full = (cell_from % BLOCK_CELLS == 0) && (cell_to % BLOCK_CELLS == 0);
        if (mmap_state_mode) {
            for (uint32_t b = b0; b < b1; ++b) {
                uint8_t * blk = ensure_overlay_block(ls, (int32_t) b) + kv_off;
                for (uint32_t r = 0; r < BLOCK_CELLS; ++r) {
                    const uint32_t c = b * BLOCK_CELLS + r;
                    if (c >= cell_from && c < cell_to) {
                        memcpy(blk + (size_t) r * row_bytes,
                               src + (size_t) (c - cell_from) * row_bytes, row_bytes);
                    }
                }
            }
        } else if (aligned_full) {
            // Sequential single-thread block copy: llama-kv-cache feeds 4096-cell (2.2 MiB) chunks,
            // so avoiding 8-thread condvar wakeups & MADV_HUGEPAGE mmap_lock contention is 10x faster.
            for (size_t i = 0; i < n_blk; ++i) {
                const uint32_t b = b0 + (uint32_t) i;
                memcpy(ls.ram_kv + (size_t) b * block_ram_bytes + kv_off,
                       src + i * blk_len, blk_len);
            }
        } else {
            for (uint32_t b = b0; b < b1; ++b) {
                uint8_t * blk = ls.ram_kv + (size_t) b * block_ram_bytes + kv_off;
                for (uint32_t r = 0; r < BLOCK_CELLS; ++r) {
                    const uint32_t c = b * BLOCK_CELLS + r;
                    if (c >= cell_from && c < cell_to) {
                        memcpy(blk + (size_t) r * row_bytes,
                               src + (size_t) (c - cell_from) * row_bytes, row_bytes);
                    }
                }
            }
        }
        for (uint32_t b = b0; b < b1; ++b) {
            ls.blocks[b].cold_valid = 1;
            const int32_t s = ls.blocks[b].slot;
            if (s >= 0) {
                const size_t off = (size_t) s * blk_len;
                const uint8_t * blk_src = mmap_state_mode
                    ? (ls.overlay_buf.data() + (size_t) ls.overlay_idx[b] * block_ram_bytes + kv_off)
                    : (ls.ram_kv + (size_t) b * block_ram_bytes + kv_off);
                if (!is_v) {
                    if (ls.k_base) memcpy(ls.k_base + off, blk_src, blk_len);
                    else ggml_backend_tensor_set(ls.k_slab, blk_src, off, blk_len);
                } else {
                    if (ls.v_base) memcpy(ls.v_base + off, blk_src, blk_len);
                    else ggml_backend_tensor_set(ls.v_slab, blk_src, off, blk_len);
                }
            }
        }
        return;
    }

    // Tier C sharded F_NOCACHE NVMe (with optional Tier B bounded RAM fast-path / pre-warming; Patch 0025)
    const uint32_t b0 = cell_from / BLOCK_CELLS;
    const uint32_t b1 = (cell_to + BLOCK_CELLS - 1) / BLOCK_CELLS;

    // Fast path: if entire context fits in Tier B bounded Host RAM, write straight to Tier B (zero NVMe writes on state load!)
    if (n_ram_blocks > 0 && n_cold_blocks <= n_ram_blocks) {
        for (uint32_t b = b0; b < b1; ++b) {
            int32_t r_slot = ls.ram_block_to_slot[b];
            if (r_slot < 0) {
                r_slot = (int32_t) b; // direct 1:1 mapping when entire context fits in Tier B!
                const int32_t prev_b = ls.ram_slot_to_block[r_slot];
                if (prev_b >= 0 && prev_b != (int32_t) b) {
                    ls.ram_block_to_slot[prev_b] = -1;
                }
                ls.ram_slot_to_block[r_slot] = (int32_t) b;
                ls.ram_block_to_slot[b]      = r_slot;
                memset(ls.ram_lru_buf + (size_t) r_slot * block_ram_bytes, 0, block_ram_bytes);
            }
            uint8_t * blk = ls.ram_lru_buf + (size_t) r_slot * block_ram_bytes;
            for (uint32_t r = 0; r < BLOCK_CELLS; ++r) {
                const uint32_t c = b * BLOCK_CELLS + r;
                if (c >= cell_from && c < cell_to) {
                    memcpy(blk + (is_v ? block_k_bytes : 0) + (size_t) r * row_bytes,
                           src + (size_t) (c - cell_from) * row_bytes, row_bytes);
                }
            }
            ls.ram_dirty[r_slot] = 1;
            const int32_t s = ls.blocks[b].slot;
            if (s >= 0) {
                ls.blocks[b].slot = -1;
                ls.slots[s].block = -1;
                ls.slots[s].flags = 0;
            }
        }
        return;
    }

    std::vector<std::vector<std::pair<uint32_t, uint32_t>>> shard_blocks(n_shards);
    for (uint32_t b = b0; b < b1; ++b) {
        uint32_t sh = 0, lb = 0;
        block_to_shard(b, sh, lb);
        shard_blocks[sh].emplace_back(b, lb);
    }
    std::vector<uint32_t> active_shards;
    active_shards.reserve(n_shards);
    for (uint32_t sh = 0; sh < n_shards; ++sh) {
        if (!shard_blocks[sh].empty()) {
            active_shards.push_back(sh);
        }
    }

    run_io_parallel(active_shards.size(), [&](size_t /*tid*/, size_t idx, uint8_t * /*io_buf*/) {
        const uint32_t sh = active_shards[idx];
        const auto & sblks = shard_blocks[sh];
        const uint32_t local_lo = sblks.front().second;
        const uint32_t local_hi = sblks.back().second;
        const uint32_t cnt = local_hi - local_lo + 1u;
        const size_t bulk_bytes = (size_t) cnt * block_disk_stride;
        const off_t disk_off = ((off_t) ikv * (off_t) blocks_per_shard + (off_t) local_lo) * (off_t) block_disk_stride;

        uint8_t * bulk_buf = nullptr;
        const int rc = posix_memalign((void **) &bulk_buf, 4096, bulk_bytes);
        GGML_ASSERT(rc == 0 && bulk_buf != nullptr);

        bool any_valid = false;
        for (uint32_t k = 0; k < cnt; ++k) {
            const uint32_t gb = shard_to_block(sh, local_lo + k);
            if (gb < n_cold_blocks && ls.blocks[gb].cold_valid) {
                any_valid = true;
                break;
            }
        }
        if (any_valid) {
            const bool ok = pread_all(fds[sh], bulk_buf, bulk_bytes, disk_off);
            GGML_ASSERT(ok);
            for (uint32_t k = 0; k < cnt; ++k) {
                const uint32_t gb = shard_to_block(sh, local_lo + k);
                if (gb >= n_cold_blocks || !ls.blocks[gb].cold_valid) {
                    memset(bulk_buf + (size_t) k * block_disk_stride, 0, block_disk_stride);
                }
            }
        } else {
            memset(bulk_buf, 0, bulk_bytes);
        }

        for (const auto & pr : sblks) {
            const uint32_t b = pr.first;
            const uint32_t k = pr.second - local_lo;
            uint8_t * blk = bulk_buf + (size_t) k * block_disk_stride;
            for (uint32_t r = 0; r < BLOCK_CELLS; ++r) {
                const uint32_t c = b * BLOCK_CELLS + r;
                if (c >= cell_from && c < cell_to) {
                    memcpy(blk + (is_v ? block_k_bytes : 0) + (size_t) r * row_bytes,
                           src + (size_t) (c - cell_from) * row_bytes, row_bytes);
                }
            }
        }

        const bool ok = pwrite_all(fds[sh], bulk_buf, bulk_bytes, disk_off);
        GGML_ASSERT(ok);
        free(bulk_buf);
    });

    // Pre-warm Tier B bounded RAM on state load (head 2048 blocks = system/needle + most recent tail blocks)
    const uint32_t head_keep = (n_ram_blocks > 2048u) ? 2048u : (n_ram_blocks / 2u);
    const uint32_t tail_keep = (n_ram_blocks > head_keep) ? (n_ram_blocks - head_keep) : 0u;
    const uint32_t tail_start = (n_cold_blocks > tail_keep) ? (n_cold_blocks - tail_keep) : head_keep;

    for (uint32_t b = b0; b < b1; ++b) {
        ls.blocks[b].cold_valid = 1;
        const int32_t s = ls.blocks[b].slot;
        if (s >= 0) {
            ls.blocks[b].slot = -1;
            ls.slots[s].block = -1;
            ls.slots[s].flags = 0;
        }
        if (n_ram_blocks > 0) {
            const bool want_warm = (b < head_keep) || (b >= tail_start);
            int32_t r_slot = ls.ram_block_to_slot[b];
            if (want_warm) {
                if (r_slot < 0) {
                    r_slot = (b < head_keep) ? (int32_t) b : (int32_t) (head_keep + (b - tail_start));
                    if (r_slot >= 0 && (uint32_t) r_slot < n_ram_blocks) {
                        const int32_t prev_b = ls.ram_slot_to_block[r_slot];
                        if (prev_b >= 0 && prev_b != (int32_t) b) {
                            ls.ram_block_to_slot[prev_b] = -1;
                        }
                        ls.ram_slot_to_block[r_slot] = (int32_t) b;
                        ls.ram_block_to_slot[b]      = r_slot;
                        memset(ls.ram_lru_buf + (size_t) r_slot * block_ram_bytes, 0, block_ram_bytes);
                    } else {
                        r_slot = -1;
                    }
                }
                if (r_slot >= 0) {
                    uint8_t * blk = ls.ram_lru_buf + (size_t) r_slot * block_ram_bytes;
                    for (uint32_t r = 0; r < BLOCK_CELLS; ++r) {
                        const uint32_t c = b * BLOCK_CELLS + r;
                        if (c >= cell_from && c < cell_to) {
                            memcpy(blk + (is_v ? block_k_bytes : 0) + (size_t) r * row_bytes,
                                   src + (size_t) (c - cell_from) * row_bytes, row_bytes);
                        }
                    }
                    ls.ram_dirty[r_slot] = 0; // already persisted to Tier C NVMe above
                }
            } else if (r_slot >= 0) {
                ls.ram_block_to_slot[b]      = -1;
                ls.ram_slot_to_block[r_slot] = -1;
                ls.ram_dirty[r_slot]         = 0;
            }
        }
    }
}

void llama_qsa_cold_kv::run_parallel(
        size_t count,
        const std::function<void(size_t tid, size_t idx, uint8_t * io_buf)> & fn,
        bool force_parallel) {
    if (count == 0) {
        return;
    }
    if ((!force_parallel && count < 4) || count < 2) {
        // Inline for very small chunk counts (avoids condvar wakeup latency)
        uint8_t * io_buf = worker_io_bufs[0];
        for (size_t i = 0; i < count; ++i) {
            fn(0, i, io_buf);
        }
        return;
    }
    {
        std::lock_guard<std::mutex> lk(pool_mtx);
        pool_fn = &fn;
        pool_count = count;
        pool_next.store(0, std::memory_order_relaxed);
        pool_active_done.store(0, std::memory_order_relaxed);
        ++pool_epoch;
    }
    pool_cv.notify_all();
    {
        std::unique_lock<std::mutex> lk(pool_mtx);
        pool_done_cv.wait(lk, [&]() { return pool_active_done.load(std::memory_order_acquire) == N_WORKERS; });
    }
}

void llama_qsa_cold_kv::run_io_parallel(
        size_t count,
        const std::function<void(size_t tid, size_t idx, uint8_t * io_buf)> & fn) {
    if (count == 0) {
        return;
    }
    if (io_workers.empty()) {
        run_parallel(count, fn);
        return;
    }
    if (count == 1) {
        fn(0, 0, io_worker_bufs[0]);
        return;
    }
    {
        std::lock_guard<std::mutex> lk(io_pool_mtx);
        io_pool_fn = &fn;
        io_pool_count = count;
        io_pool_next.store(0, std::memory_order_relaxed);
        io_pool_active_done.store(0, std::memory_order_relaxed);
        ++io_pool_epoch;
    }
    io_pool_cv.notify_all();
    {
        std::unique_lock<std::mutex> lk(io_pool_mtx);
        io_pool_done_cv.wait(lk, [&]() { return io_pool_active_done.load(std::memory_order_acquire) == n_io_workers; });
    }
}

void llama_qsa_cold_kv::launch_io_fetch_async(
        uint32_t ikv,
        const std::vector<int32_t> & blocks,
        const std::vector<int32_t> & slots) {
    if (blocks.empty()) {
        return;
    }
    const size_t n = blocks.size();
    if (n <= 2) {
        // Inline tiny bursts (<= 2 misses) to avoid waking 64 I/O threads
        for (size_t i = 0; i < n; ++i) {
            io_fetch_one(ikv, blocks[i], slots[i], io_worker_bufs[0]);
        }
        return;
    }
    const int32_t * bptr = blocks.data();
    const int32_t * sptr = slots.data();
    io_async_fn = [this, ikv, bptr, sptr](size_t /*tid*/, size_t i, uint8_t * io_buf) {
        io_fetch_one(ikv, bptr[i], sptr[i], io_buf);
    };
    {
        std::lock_guard<std::mutex> lk(io_pool_mtx);
        io_pool_fn          = &io_async_fn;
        io_pool_count       = n;
        io_pool_next.store(0, std::memory_order_relaxed);
        io_pool_active_done.store(0, std::memory_order_relaxed);
        io_async_in_flight  = true;
        ++io_pool_epoch;
    }
    io_pool_cv.notify_all();
}

void llama_qsa_cold_kv::wait_io_async() {
    if (!io_async_in_flight) {
        return;
    }
    std::unique_lock<std::mutex> lk(io_pool_mtx);
    io_pool_done_cv.wait(lk, [&]() { return io_pool_active_done.load(std::memory_order_acquire) == n_io_workers; });
    io_async_in_flight = false;
}

void llama_qsa_cold_kv::launch_async_fetch(uint32_t target_ikv) {
    if (async_blocks.empty()) {
        return;
    }
    async_ikv = target_ikv;
    auto & nls = layers[target_ikv];
    if (is_disk_backed() && !io_workers.empty() && nls.k_base && nls.v_base) {
        async_in_flight  = true;
        async_on_io_pool = true;
        launch_io_fetch_async(target_ikv, async_blocks, async_slots);
        return;
    }
    async_fn = [this](size_t /*tid*/, size_t i, uint8_t * io_buf) {
        io_fetch_one(async_ikv, async_blocks[i], async_slots[i], io_buf);
    };
    {
        std::lock_guard<std::mutex> lk(pool_mtx);
        pool_fn          = &async_fn;
        pool_count       = async_blocks.size();
        pool_next.store(0, std::memory_order_relaxed);
        pool_active_done.store(0, std::memory_order_relaxed);
        async_in_flight  = true;
        async_on_io_pool = false;
        ++pool_epoch;
    }
    pool_cv.notify_all();
}

void llama_qsa_cold_kv::wait_async() {
    if (!async_in_flight) {
        return;
    }
    const auto tw0 = stats_enabled ? std::chrono::high_resolution_clock::now() : std::chrono::high_resolution_clock::time_point{};
    if (async_on_io_pool) {
        wait_io_async();
        async_in_flight  = false;
        async_on_io_pool = false;
    } else {
        std::unique_lock<std::mutex> lk(pool_mtx);
        pool_done_cv.wait(lk, [&]() { return pool_active_done.load(std::memory_order_acquire) == N_WORKERS; });
        async_in_flight = false;
    }
    if (stats_enabled) {
        const auto tw1 = std::chrono::high_resolution_clock::now();
        stat_prefetch_wait_us += std::chrono::duration<double, std::micro>(tw1 - tw0).count();
    }
}

void llama_qsa_cold_kv::io_flush_one(uint32_t ikv, int32_t block_id, int32_t slot, uint8_t * io_buf) {
    auto & ls = layers[ikv];
    const size_t k_off = (size_t) slot * block_k_bytes;
    const size_t v_off = (size_t) slot * block_v_bytes;

    if (write_state_mode) {
        if (ls.k_base && ls.v_base) {
            write_state_pwrite_block(ikv, block_id, ls.k_base + k_off, ls.v_base + v_off);
        } else {
            ggml_backend_tensor_get(ls.k_slab, io_buf,                 k_off, block_k_bytes);
            ggml_backend_tensor_get(ls.v_slab, io_buf + block_k_bytes, v_off, block_v_bytes);
            write_state_pwrite_block(ikv, block_id, io_buf, io_buf + block_k_bytes);
        }
    } else if (!fds.empty()) {
        if (ls.k_base && ls.v_base) {
            memcpy(io_buf,                 ls.k_base + k_off, block_k_bytes);
            memcpy(io_buf + block_k_bytes, ls.v_base + v_off, block_v_bytes);
        } else {
            ggml_backend_tensor_get(ls.k_slab, io_buf,                 k_off, block_k_bytes);
            ggml_backend_tensor_get(ls.v_slab, io_buf + block_k_bytes, v_off, block_v_bytes);
        }
        uint32_t sh = 0, local_b = 0;
        block_to_shard((uint32_t) block_id, sh, local_b);
        const off_t disk_off = ((off_t) ikv * (off_t) blocks_per_shard + (off_t) local_b) * (off_t) block_disk_stride;
        const ssize_t nw = pwrite(fds[sh], io_buf, block_disk_stride, disk_off);
        GGML_ASSERT(nw == (ssize_t) block_disk_stride);
    } else {
        uint8_t * dst_kv = mmap_state_mode
            ? ensure_overlay_block(ls, block_id)
            : (ls.ram_kv + (size_t) block_id * block_ram_bytes);
        uint8_t * dst_k  = dst_kv;
        uint8_t * dst_v  = dst_kv + block_k_bytes;
        if (ls.k_base && ls.v_base) {
            memcpy(dst_k, ls.k_base + k_off, block_k_bytes);
            memcpy(dst_v, ls.v_base + v_off, block_v_bytes);
        } else {
            ggml_backend_tensor_get(ls.k_slab, dst_k, k_off, block_k_bytes);
            ggml_backend_tensor_get(ls.v_slab, dst_v, v_off, block_v_bytes);
        }
    }
}

void llama_qsa_cold_kv::io_fetch_one(uint32_t ikv, int32_t block_id, int32_t slot, uint8_t * io_buf) {
    auto & ls = layers[ikv];
    const size_t k_off = (size_t) slot * block_k_bytes;
    const size_t v_off = (size_t) slot * block_v_bytes;

    if (write_state_mode) {
        if (ls.k_base && ls.v_base) {
            write_state_pread_block(ikv, block_id, ls.k_base + k_off, ls.v_base + v_off);
        } else {
            write_state_pread_block(ikv, block_id, io_buf, io_buf + block_k_bytes);
            ggml_backend_tensor_set(ls.k_slab, io_buf,                 k_off, block_k_bytes);
            ggml_backend_tensor_set(ls.v_slab, io_buf + block_k_bytes, v_off, block_v_bytes);
        }
    } else if (!fds.empty()) {
        uint32_t sh = 0, local_b = 0;
        block_to_shard((uint32_t) block_id, sh, local_b);
        const off_t disk_off = ((off_t) ikv * (off_t) blocks_per_shard + (off_t) local_b) * (off_t) block_disk_stride;
        const ssize_t nr = pread(fds[sh], io_buf, block_disk_stride, disk_off);
        GGML_ASSERT(nr == (ssize_t) block_disk_stride);
        if (ls.k_base && ls.v_base) {
            memcpy(ls.k_base + k_off, io_buf,                 block_k_bytes);
            memcpy(ls.v_base + v_off, io_buf + block_k_bytes, block_v_bytes);
        } else {
            ggml_backend_tensor_set(ls.k_slab, io_buf,                 k_off, block_k_bytes);
            ggml_backend_tensor_set(ls.v_slab, io_buf + block_k_bytes, v_off, block_v_bytes);
        }
    } else if (mmap_state_mode) {
        copy_block_from_cold(ls, block_id, io_buf);
        if (ls.k_base && ls.v_base) {
            memcpy(ls.k_base + k_off, io_buf,                 block_k_bytes);
            memcpy(ls.v_base + v_off, io_buf + block_k_bytes, block_v_bytes);
        } else {
            ggml_backend_tensor_set(ls.k_slab, io_buf,                 k_off, block_k_bytes);
            ggml_backend_tensor_set(ls.v_slab, io_buf + block_k_bytes, v_off, block_v_bytes);
        }
    } else {
        const uint8_t * src_kv = ls.ram_kv + (size_t) block_id * block_ram_bytes;
        const uint8_t * src_k  = src_kv;
        const uint8_t * src_v  = src_kv + block_k_bytes;
        if (ls.k_base && ls.v_base) {
            memcpy(ls.k_base + k_off, src_k, block_k_bytes);
            memcpy(ls.v_base + v_off, src_v, block_v_bytes);
        } else {
            ggml_backend_tensor_set(ls.k_slab, src_k, k_off, block_k_bytes);
            ggml_backend_tensor_set(ls.v_slab, src_v, v_off, block_v_bytes);
        }
    }
}

void llama_qsa_cold_kv::io_flush_ram_one(uint32_t ikv, int32_t block_id, int32_t ram_slot) {
    auto & ls = layers[ikv];
    const uint8_t * src = ls.ram_lru_buf + (size_t) ram_slot * block_ram_bytes;
    if (write_state_mode) {
        if ((uint32_t) block_id * BLOCK_CELLS >= write_state_tokens) {
            ensure_overlay_block(ls, block_id);
        }
        write_state_pwrite_block(ikv, block_id, src, src + block_k_bytes);
        return;
    }
    uint32_t sh = 0, local_b = 0;
    block_to_shard((uint32_t) block_id, sh, local_b);
    const off_t disk_off = ((off_t) ikv * (off_t) blocks_per_shard + (off_t) local_b) * (off_t) block_disk_stride;
    if (block_disk_stride == block_ram_bytes) {
        const ssize_t nw = pwrite(fds[sh], src, block_disk_stride, disk_off);
        GGML_ASSERT(nw == (ssize_t) block_disk_stride);
    } else {
        uint8_t * io_buf = worker_io_bufs[0];
        memcpy(io_buf, src, block_ram_bytes);
        if (block_disk_stride > block_ram_bytes) {
            memset(io_buf + block_ram_bytes, 0, block_disk_stride - block_ram_bytes);
        }
        const ssize_t nw = pwrite(fds[sh], io_buf, block_disk_stride, disk_off);
        GGML_ASSERT(nw == (ssize_t) block_disk_stride);
    }
}

void llama_qsa_cold_kv::copy_ram_to_slab(uint32_t ikv, int32_t ram_slot, int32_t gpu_slot) {
    auto & ls = layers[ikv];
    const uint8_t * src = ls.ram_lru_buf + (size_t) ram_slot * block_ram_bytes;
    const size_t k_off = (size_t) gpu_slot * block_k_bytes;
    const size_t v_off = (size_t) gpu_slot * block_v_bytes;
    if (ls.k_base && ls.v_base) {
        memcpy(ls.k_base + k_off, src,                 block_k_bytes);
        memcpy(ls.v_base + v_off, src + block_k_bytes, block_v_bytes);
    } else {
        ggml_backend_tensor_set(ls.k_slab, src,                 k_off, block_k_bytes);
        ggml_backend_tensor_set(ls.v_slab, src + block_k_bytes, v_off, block_v_bytes);
    }
}

void llama_qsa_cold_kv::copy_slab_to_ram(uint32_t ikv, int32_t gpu_slot, int32_t ram_slot) {
    auto & ls = layers[ikv];
    uint8_t * dst = ls.ram_lru_buf + (size_t) ram_slot * block_ram_bytes;
    const size_t k_off = (size_t) gpu_slot * block_k_bytes;
    const size_t v_off = (size_t) gpu_slot * block_v_bytes;
    if (ls.k_base && ls.v_base) {
        memcpy(dst,                 ls.k_base + k_off, block_k_bytes);
        memcpy(dst + block_k_bytes, ls.v_base + v_off, block_v_bytes);
    } else {
        ggml_backend_tensor_get(ls.k_slab, dst,                 k_off, block_k_bytes);
        ggml_backend_tensor_get(ls.v_slab, dst + block_k_bytes, v_off, block_v_bytes);
    }
}

void llama_qsa_cold_kv::launch_dma_set_n(size_t slot, const uint8_t * stage_ptr, size_t m) {
    {
        std::lock_guard<std::mutex> lk(dma_mtx);
        dma_job_slot  = slot;
        dma_job_stage = stage_ptr;
        dma_job_count = m;
        dma_busy      = true;
    }
    dma_cv.notify_one();
}

void llama_qsa_cold_kv::wait_dma_set_n() {
    std::unique_lock<std::mutex> lk(dma_mtx);
    dma_done_cv.wait(lk, [&]() { return !dma_busy; });
}

uint8_t * llama_qsa_cold_kv::ensure_dma_stage(ggml_tensor * slab_tensor, size_t need_bytes, size_t slot) {
    if (dma_pinned_ptr[slot] && dma_pinned_cap[slot] >= need_bytes) {
        return dma_pinned_ptr[slot];
    }
    if (slab_tensor && slab_tensor->buffer) {
        ggml_backend_buffer_type_t dev_buft = ggml_backend_buffer_get_type(slab_tensor->buffer);
        ggml_backend_dev_t dev = dev_buft ? ggml_backend_buft_get_device(dev_buft) : nullptr;
        ggml_backend_buffer_type_t host_buft = dev ? ggml_backend_dev_host_buffer_type(dev) : nullptr;
        if (host_buft) {
            size_t alloc_bytes = std::max<size_t>(16ULL * 1024ULL * 1024ULL, need_bytes);
            alloc_bytes = GGML_PAD(alloc_bytes, 4096ULL);
            ggml_backend_buffer_t new_buf = ggml_backend_buft_alloc_buffer(host_buft, alloc_bytes);
            if (new_buf) {
                if (dma_pinned_buf[slot]) {
                    ggml_backend_buffer_free(dma_pinned_buf[slot]);
                }
                dma_pinned_buf[slot] = new_buf;
                dma_pinned_ptr[slot] = (uint8_t *) ggml_backend_buffer_get_base(new_buf);
                dma_pinned_cap[slot] = alloc_bytes;
                return dma_pinned_ptr[slot];
            }
        }
    }
    if (dma_stage_buf[slot].size() < need_bytes) {
        dma_stage_buf[slot].resize(need_bytes);
    }
    return dma_stage_buf[slot].data();
}

void llama_qsa_cold_kv::io_flush_batch(uint32_t ikv, const std::vector<std::pair<int32_t, int32_t>> & jobs) {
    if (jobs.empty()) {
        return;
    }
    auto & ls = layers[ikv];
    if (!ls.k_base || !ls.v_base) {
        // Discrete GPU (CUDA/ROCm/Vulkan): pack into permanently pinned contiguous staging buffer
        // (zero cudaHostRegister/Unregister, zero CPU-span gaps!) -> ggml_cuda_batch_copy_kernel across all SMs!
        const size_t n = jobs.size();
        const size_t stride = fds.empty() ? block_ram_bytes : block_disk_stride;
        const size_t need_bytes = n * stride;
        uint8_t * stage = ensure_dma_stage(ls.k_slab, need_bytes);
        if (!fds.empty() && block_disk_stride > block_ram_bytes) {
            std::memset(stage, 0, need_bytes);
        }
        const size_t m = 2 * n;
        dma_get_tensors.resize(m);
        dma_offsets.resize(m);
        dma_sizes.resize(m);
        dma_data_offsets.resize(m);
        for (size_t i = 0; i < n; ++i) {
            const size_t base_off = i * stride;
            dma_get_tensors[2 * i]      = ls.k_slab;
            dma_offsets[2 * i]          = (size_t) jobs[i].second * block_k_bytes;
            dma_sizes[2 * i]            = block_k_bytes;
            dma_data_offsets[2 * i]     = base_off;

            dma_get_tensors[2 * i + 1]  = ls.v_slab;
            dma_offsets[2 * i + 1]      = (size_t) jobs[i].second * block_v_bytes;
            dma_sizes[2 * i + 1]        = block_v_bytes;
            dma_data_offsets[2 * i + 1] = base_off + block_k_bytes;
        }
        ggml_backend_tensor_get_n(dma_get_tensors.data(), stage, dma_offsets.data(), dma_sizes.data(), dma_data_offsets.data(), m);

        if (write_state_mode) {
            write_state_flush_coalesced(ikv, jobs, stage, stride);
        } else if (fds.empty()) {
            if (mmap_state_mode) {
                for (size_t i = 0; i < n; ++i) {
                    ensure_overlay_block(ls, jobs[i].first);
                }
                run_parallel(n, [&](size_t /*tid*/, size_t i, uint8_t * /*io_buf*/) {
                    const int32_t oidx = ls.overlay_idx[jobs[i].first];
                    memcpy(ls.overlay_buf.data() + (size_t) oidx * block_ram_bytes, stage + i * stride, block_ram_bytes);
                });
            } else {
                run_parallel(n, [&](size_t /*tid*/, size_t i, uint8_t * /*io_buf*/) {
                    const int32_t block_id = jobs[i].first;
                    memcpy(ls.ram_kv + (size_t) block_id * block_ram_bytes, stage + i * stride, block_ram_bytes);
                });
            }
        } else {
            run_io_parallel(n, [&](size_t /*tid*/, size_t i, uint8_t * /*io_buf*/) {
                const int32_t block_id = jobs[i].first;
                uint32_t sh = 0, local_b = 0;
                block_to_shard((uint32_t) block_id, sh, local_b);
                const off_t disk_off = ((off_t) ikv * (off_t) blocks_per_shard + (off_t) local_b) * (off_t) block_disk_stride;
                const ssize_t nw = pwrite(fds[sh], stage + i * block_disk_stride, block_disk_stride, disk_off);
                GGML_ASSERT(nw == (ssize_t) block_disk_stride);
            });
        }
        return;
    }
    if (write_state_mode) {
        write_state_flush_coalesced(ikv, jobs, nullptr, 0);
    } else if (!fds.empty()) {
        run_io_parallel(jobs.size(), [&](size_t /*tid*/, size_t i, uint8_t * io_buf) {
            io_flush_one(ikv, jobs[i].first, jobs[i].second, io_buf);
        });
    } else {
        run_parallel(jobs.size(), [&](size_t /*tid*/, size_t i, uint8_t * io_buf) {
            io_flush_one(ikv, jobs[i].first, jobs[i].second, io_buf);
        });
    }
}

void llama_qsa_cold_kv::io_fetch_batch(uint32_t ikv, const std::vector<int32_t> & blocks, const std::vector<int32_t> & slots) {
    if (blocks.empty()) {
        return;
    }
    auto & ls = layers[ikv];
    if (!ls.k_base || !ls.v_base) {
        // Discrete GPU (CUDA/ROCm/Vulkan): 8-thread parallel gather into permanently pinned contiguous staging buffer
        // (zero cudaHostRegister/Unregister, zero CPU-span gaps!) -> ggml_cuda_batch_copy_kernel across all SMs!
        const size_t n = blocks.size();
        const size_t stride = fds.empty() ? block_ram_bytes : block_disk_stride;
        const size_t need_bytes = n * stride;
        uint8_t * stage = ensure_dma_stage(ls.k_slab, need_bytes);
        if (write_state_mode) {
            run_io_parallel(n, [&](size_t /*tid*/, size_t i, uint8_t * /*io_buf*/) {
                uint8_t * dst = stage + i * stride;
                write_state_pread_block(ikv, blocks[i], dst, dst + block_k_bytes);
            });
        } else if (fds.empty()) {
            run_parallel(n, [&](size_t /*tid*/, size_t i, uint8_t * /*io_buf*/) {
                const int32_t block_id = blocks[i];
                copy_block_from_cold(ls, block_id, stage + i * stride);
            });
        } else {
            run_io_parallel(n, [&](size_t /*tid*/, size_t i, uint8_t * /*io_buf*/) {
                const int32_t block_id = blocks[i];
                uint32_t sh = 0, local_b = 0;
                block_to_shard((uint32_t) block_id, sh, local_b);
                const off_t disk_off = ((off_t) ikv * (off_t) blocks_per_shard + (off_t) local_b) * (off_t) block_disk_stride;
                const ssize_t nr = pread(fds[sh], stage + i * block_disk_stride, block_disk_stride, disk_off);
                GGML_ASSERT(nr == (ssize_t) block_disk_stride);
            });
        }
        const size_t m = 2 * n;
        dma_set_tensors.resize(m);
        dma_offsets.resize(m);
        dma_sizes.resize(m);
        dma_data_offsets.resize(m);
        for (size_t i = 0; i < n; ++i) {
            const size_t base_off = i * stride;
            dma_set_tensors[2 * i]      = ls.k_slab;
            dma_offsets[2 * i]          = (size_t) slots[i] * block_k_bytes;
            dma_sizes[2 * i]            = block_k_bytes;
            dma_data_offsets[2 * i]     = base_off;

            dma_set_tensors[2 * i + 1]  = ls.v_slab;
            dma_offsets[2 * i + 1]      = (size_t) slots[i] * block_v_bytes;
            dma_sizes[2 * i + 1]        = block_v_bytes;
            dma_data_offsets[2 * i + 1] = base_off + block_k_bytes;
        }
        ggml_backend_tensor_set_n(dma_set_tensors.data(), stage, dma_offsets.data(), dma_sizes.data(), dma_data_offsets.data(), m);
        return;
    }
    if (is_disk_backed()) {
        launch_io_fetch_async(ikv, blocks, slots);
        wait_io_async();
    } else {
        run_parallel(blocks.size(), [&](size_t /*tid*/, size_t i, uint8_t * io_buf) {
            io_fetch_one(ikv, blocks[i], slots[i], io_buf);
        });
    }
}

void llama_qsa_cold_kv::step(
        uint32_t             ikv,
        const ggml_tensor *  sel_rows,
        const ggml_tensor *  k_cur,
        const ggml_tensor *  v_cur,
        const ggml_tensor *  k_idxs,
        ggml_tensor *        dst_slab_rows,
        const ggml_tensor *  spec_top_k_next) {
    const auto t0 = stats_enabled ? std::chrono::high_resolution_clock::now() : std::chrono::high_resolution_clock::time_point{};

    // Ensure any mid-CB async completion callback has finished launching before draining NVMe I/O
    wait_midcb();
    // Drain any background GDN/QKV-overlapped prefetch targeting this layer before reading/mutating slabs
    wait_async();

    GGML_ASSERT(ikv < n_layers);
    auto & ls = layers[ikv];
    GGML_ASSERT(ls.k_slab != nullptr && ls.v_slab != nullptr);

    // Refresh direct host pointers if not yet resolved (buffers are allocated after constructor)
    if (!ls.k_base) {
        ls.k_base = try_host_accessible_ptr(ls.k_slab);
        ls.v_base = try_host_accessible_ptr(ls.v_slab);
    }
    // On discrete GPUs (CUDA/ROCm/Vulkan, !ls.k_base), disable unbatched per-block background prefetch by default
    // unless LLAMA_QSA_COLD_PREFETCH is explicitly set (eliminates hundreds of per-step cudaStreamSynchronize stalls).
    if (!prefetch_env_set && (!ls.k_base || !ls.v_base) && prefetch_max > 0) {
        prefetch_max = 0;
    }

    uint16_t cur_pin = ++ls.pin_gen;
    if (cur_pin == 0) {
        for (auto & sm : ls.slots) {
            sm.pin_gen = 0;
        }
        if (n_ram_blocks > 0) {
            std::fill(ls.ram_slot_pin_gen.begin(), ls.ram_slot_pin_gen.end(), 0);
        }
        ls.pin_gen = 1;
        cur_pin    = 1;
    }
    uint16_t cur_seen = ++ls.seen_gen;
    if (cur_seen == 0) {
        for (auto & bm : ls.blocks) {
            bm.seen_gen = 0;
        }
        ls.seen_gen = 1;
        cur_seen    = 1;
    }

    const int64_t n_tokens = k_cur->ne[2];
    GGML_ASSERT(k_cur->type == GGML_TYPE_F32 && v_cur->type == GGML_TYPE_F32);
    GGML_ASSERT(k_idxs->type == GGML_TYPE_I64 && k_idxs->ne[0] == n_tokens);
    GGML_ASSERT(sel_rows->type == GGML_TYPE_I32 && dst_slab_rows->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_nelements(sel_rows) == ggml_nelements(dst_slab_rows));

    const int64_t * idxs_ptr = (const int64_t *) k_idxs->data;
    const int32_t * sel_ptr  = (const int32_t *) sel_rows->data;
    int32_t       * dst_ptr  = (int32_t *) dst_slab_rows->data;
    const int64_t   n_sel    = ggml_nelements(sel_rows);

    ls.miss_blocks.clear();
    ls.miss_slots.clear();
    ls.flush_jobs.clear();
    ls.ram_hit_jobs.clear();

    // Pass 1: Identify & pin ALL blocks touched by new writes (k_idxs) and attention reads (sel_rows)
    // First pin all blocks that are ALREADY resident in the GPU slab so none can be evicted during this step!
    auto & write_missing = ls.write_missing;
    write_missing.clear();
    static_assert(BLOCK_CELLS == 4, "fast bit-shift assumes BLOCK_CELLS == 4");
    block_meta * __restrict__ bmeta = ls.blocks.data();
    slot_meta  * __restrict__ smeta = ls.slots.data();

    for (int64_t t = 0; t < n_tokens; ++t) {
        const int64_t cell = idxs_ptr[t];
        GGML_ASSERT(cell >= 0 && cell < (int64_t) kv_size);
        const int32_t b = (int32_t) (cell >> 2);
        auto & bm = bmeta[b];
        if (bm.seen_gen == cur_seen) {
            continue;
        }
        bm.seen_gen = cur_seen;
        const int32_t s = bm.slot;
        if (s >= 0) {
            auto & sm = smeta[s];
            sm.pin_gen = cur_pin;
            sm.flags  |= SLOT_REF;
        } else {
            write_missing.push_back(b);
        }
    }

    auto & read_missing = ls.read_missing;
    read_missing.clear();
    uint64_t step_hits = 0;
    int32_t prev_b = -1;

    // Stride-4 consecutive-block fast path + CLOCK single-line hit touch (Patch 0035):
    // top_k_rows emits kpool=4 consecutive cells [4b..4b+3] per block -> 4x fewer loop iterations & branches!
    for (int64_t i = 0; i < n_sel; ) {
        if (i + 32 < n_sel) {
            const int32_t pf_cell = sel_ptr[i + 32];
            if (pf_cell >= 0) {
                __builtin_prefetch(&bmeta[pf_cell >> 2], 1, 1);
            }
        }
        const int32_t cell = sel_ptr[i];
        if (cell < 0) {
            ++i;
            continue;
        }
        const bool is_quad = (i + 3 < n_sel) && ((cell & 3) == 0) && (sel_ptr[i + 3] == cell + 3);
        i += is_quad ? 4 : 1;
        const int32_t b = cell >> 2;
        if (b == prev_b) {
            continue;
        }
        prev_b = b;
        auto & bm = bmeta[b];
        if (bm.seen_gen == cur_seen) {
            continue;
        }
        bm.seen_gen = cur_seen;
        const int32_t s = bm.slot;
        if (s >= 0) {
            auto & sm = smeta[s];
            sm.pin_gen = cur_pin;
            const uint8_t fl = sm.flags;
            if (fl & SLOT_PREFETCHED) {
                sm.flags = (uint8_t) ((fl & ~SLOT_PREFETCHED) | SLOT_REF);
                ++stat_prefetch_hits;
            } else {
                sm.flags = (uint8_t) (fl | SLOT_REF);
            }
            ++step_hits;
        } else {
            read_missing.push_back(b);
        }
    }

    // Pin any Tier B RAM slots that will be read in this step so victim promotion cannot overwrite them
    if (n_ram_blocks > 0) {
        for (int32_t b : write_missing) {
            const int32_t r = ls.ram_block_to_slot[b];
            if (r >= 0) {
                ls.ram_slot_pin_gen[r] = cur_pin;
                ls.ram_lru_touch(r);
            }
        }
        for (int32_t b : read_missing) {
            const int32_t r = ls.ram_block_to_slot[b];
            if (r >= 0) {
                ls.ram_slot_pin_gen[r] = cur_pin;
                ls.ram_lru_touch(r);
            }
        }
    }

    uint64_t step_ram_hits = 0;

    // Helper to allocate a slab slot for block b (evicting an unpinned CLOCK victim if needed)
    auto alloc_slot = [&](int32_t b, bool need_cold_read, bool is_read_miss) {
        const int32_t s = ls.clock_pick_victim(cur_pin);
        if (s < 0) {
            LLAMA_LOG_ERROR("%s: GPU slab (%u cells / %u blocks) too small for unique blocks in this ubatch! Increase LLAMA_QSA_COLD_KV or reduce -ub.\n",
                    __func__, slab_size, n_slab_blocks);
            GGML_ABORT("llama_qsa_cold_kv: slab capacity exceeded in single ubatch");
        }
        auto & sm = smeta[s];
        const int32_t old_b = sm.block;
        const bool was_dirty = (sm.flags & SLOT_DIRTY) != 0u;
        if (old_b >= 0) {
            if (n_ram_blocks > 0) {
                // Promote/absorb evicted Tier A GPU slab block into Tier B bounded Host RAM LRU cache
                int32_t r = ls.ram_block_to_slot[old_b];
                if (r >= 0) {
                    if (was_dirty) {
                        copy_slab_to_ram(ikv, s, r);
                        ls.ram_dirty[r] = 1;
                    }
                    ls.ram_lru_touch(r);
                } else {
                    r = ls.ram_lru_pick_victim(cur_pin);
                    if (r >= 0) {
                        const int32_t old_ram_b = ls.ram_slot_to_block[r];
                        if (old_ram_b >= 0) {
                            if (ls.ram_dirty[r]) {
                                io_flush_ram_one(ikv, old_ram_b, r);
                                bmeta[old_ram_b].cold_valid = 1;
                                ls.ram_dirty[r] = 0;
                                ++stat_flushes;
                            }
                            ls.ram_block_to_slot[old_ram_b] = -1;
                        }
                        copy_slab_to_ram(ikv, s, r);
                        ls.ram_slot_to_block[r]     = old_b;
                        ls.ram_block_to_slot[old_b] = r;
                        ls.ram_dirty[r]             = was_dirty ? 1 : 0;
                        ls.ram_lru_touch(r);
                    } else if (was_dirty) {
                        ls.flush_jobs.emplace_back(old_b, s);
                        bmeta[old_b].cold_valid = 1;
                    }
                }
            } else if (was_dirty) {
                ls.flush_jobs.emplace_back(old_b, s);
                bmeta[old_b].cold_valid = 1;
            }
            bmeta[old_b].slot = -1;
        }
        sm.block      = b;
        bmeta[b].slot = s;
        sm.pin_gen    = cur_pin;
        sm.flags      = SLOT_REF;
        if (need_cold_read) {
            const int32_t r = (n_ram_blocks > 0) ? ls.ram_block_to_slot[b] : -1;
            if (r >= 0) {
                ls.ram_hit_jobs.emplace_back(r, s);
                if (ls.ram_dirty[r]) {
                    sm.flags |= SLOT_DIRTY;
                }
                if (is_read_miss) {
                    ++step_ram_hits;
                }
            } else if (bmeta[b].cold_valid) {
                ls.miss_blocks.push_back(b);
                ls.miss_slots.push_back(s);
            }
        }
    };

    // Track write_missing blocks that already have valid cold data (partial block append) vs brand-new blocks
    auto & write_new_blocks = ls.write_new_blocks;
    auto & write_new_slots  = ls.write_new_slots;
    write_new_blocks.clear();
    write_new_slots.clear();

    // Allocate slots for new write blocks (read-before-modify only if block was previously flushed cold)
    for (int32_t b : write_missing) {
        const bool had_cold = (bmeta[b].cold_valid != 0);
        alloc_slot(b, /*need_cold_read=*/true, /*is_read_miss=*/false);
        if (!is_disk_backed() && !had_cold) {
            write_new_blocks.push_back(b);
            write_new_slots.push_back(bmeta[b].slot);
        }
    }
    // True iff a new-token write block must read-before-modify from NVMe before Pass 3 overwrites its row
    const bool write_hits_miss = !ls.miss_blocks.empty();
    // Allocate slots for missed read blocks (fetched from Tier B RAM or Tier C NVMe)
    for (int32_t b : read_missing) {
        alloc_slot(b, /*need_cold_read=*/true, /*is_read_miss=*/true);
    }

    // Pass 2 + Pass 3: Execute Tier C flushes FIRST, then cold fetches + new (k_cur, v_cur) writes
    io_flush_batch(ikv, ls.flush_jobs);
    bool dma_in_flight = false;
    bool pass4_done    = false;

    // Reusable Pass 4 remapper (sel_rows global cell IDs -> GPU slab cell IDs [0 .. slab_size - 1])
    // Stride-4 consecutive-block fast path (Patch 0035): 1 bmeta lookup + 4 consecutive stores per kpool=4 block!
    auto remap_range = [&](int64_t i0, int64_t i1) {
        int32_t last_b = -1;
        int32_t last_s = -1;
        for (int64_t i = i0; i < i1; ) {
            if (i + 24 < i1) {
                const int32_t pf_cell = sel_ptr[i + 24];
                if (pf_cell >= 0) {
                    __builtin_prefetch(&bmeta[pf_cell >> 2], 0, 1);
                }
            }
            const int32_t cell = sel_ptr[i];
            if (cell < 0) {
                dst_ptr[i++] = -1;
                continue;
            }
            if (i + 3 < i1 && (cell & 3) == 0 &&
                sel_ptr[i + 1] == cell + 1 && sel_ptr[i + 2] == cell + 2 && sel_ptr[i + 3] == cell + 3) {
                const int32_t b = cell >> 2;
                if (b != last_b) {
                    last_b = b;
                    last_s = bmeta[b].slot;
                }
                const int32_t base = last_s << 2;
                dst_ptr[i + 0] = base + 0;
                dst_ptr[i + 1] = base + 1;
                dst_ptr[i + 2] = base + 2;
                dst_ptr[i + 3] = base + 3;
                i += 4;
                continue;
            }
            const int32_t b = cell >> 2;
            const int32_t r = cell & 3;
            if (b != last_b) {
                last_b = b;
                last_s = bmeta[b].slot;
            }
            dst_ptr[i++] = (last_s << 2) + r;
        }
    };
    auto run_pass4 = [&]() {
        if (n_sel >= 16384) {
            const size_t n_chunks = (size_t) N_WORKERS;
            const size_t chunk_sz = ((size_t) n_sel + n_chunks - 1) / n_chunks;
            run_parallel(n_chunks, [&](size_t /*tid*/, size_t c_idx, uint8_t * /*io_buf*/) {
                const int64_t i0 = (int64_t) (c_idx * chunk_sz);
                const int64_t i1 = std::min<int64_t>(n_sel, i0 + (int64_t) chunk_sz);
                remap_range(i0, i1);
            });
        } else {
            remap_range(0, n_sel);
        }
        pass4_done = true;
    };

    if (is_disk_backed() && ls.k_base && ls.v_base && !io_workers.empty()) {
        // Apple Silicon UMA Tier-C NVMe Zero-Stall Pipeline (Patch 0038 + Patch 0065):
        // 1) Launch coalesced 64-thread NVMe pread() runs ASYNCHRONOUSLY on dedicated io_workers FIRST!
        // 2) While all 64 NVMe threads wait on PCIe/APFS I/O, overlap 100% of CPU work on the separate
        //    8-thread workers pool: Tier B RAM hits + Pass 3 (when disjoint) + Pass 4 (sel_rows remap)!
        // 3) Join io_workers before returning to Metal FLASH_ATTN (100.000% exact & race-free!).
        if (!ls.miss_blocks.empty()) {
            launch_io_fetch_async(ikv, ls.miss_blocks, ls.miss_slots);
        }

        if (!ls.ram_hit_jobs.empty()) {
            const size_t n_ram = ls.ram_hit_jobs.size();
            const size_t n_chunks = (n_ram < 16) ? 1 : std::min<size_t>((size_t) N_WORKERS, (n_ram + 7) / 8);
            const size_t chunk_sz = (n_ram + n_chunks - 1) / n_chunks;
            auto ram_chunk = [&](size_t c_idx) {
                const size_t i0 = c_idx * chunk_sz;
                const size_t i1 = std::min(n_ram, i0 + chunk_sz);
                for (size_t i = i0; i < i1; ++i) {
                    if (i + 4 < i1) {
                        const uint8_t * pf = ls.ram_lru_buf + (size_t) ls.ram_hit_jobs[i + 4].first * block_ram_bytes;
                        __builtin_prefetch(pf, 0, 0);
                        __builtin_prefetch(pf + 2048, 0, 0);
                    }
                    copy_ram_to_slab(ikv, ls.ram_hit_jobs[i].first, ls.ram_hit_jobs[i].second);
                }
            };
            if (n_chunks == 1) {
                ram_chunk(0);
            } else {
                run_parallel(n_chunks, [&](size_t /*tid*/, size_t c_idx, uint8_t * /*io_buf*/) {
                    ram_chunk(c_idx);
                });
            }
        }

        auto run_pass3_uma = [&]() {
            auto write_one = [&](size_t t) {
                const int64_t cell = idxs_ptr[t];
                const int32_t b    = (int32_t) (cell >> 2);
                const int32_t r    = (int32_t) (cell & 3);
                const int32_t s    = bmeta[b].slot;
                GGML_ASSERT(s >= 0);

                const int64_t slab_cell = ((int64_t) s << 2) + r;
                const float * pk_f32 = (const float *) ((const uint8_t *) k_cur->data + t * k_cur->nb[2]);
                const float * pv_f32 = (const float *) ((const uint8_t *) v_cur->data + t * v_cur->nb[2]);

                convert_f32_row(type_k, pk_f32, ls.k_base + (size_t) slab_cell * k_row_bytes, n_embd_k_gqa);
                convert_f32_row(type_v, pv_f32, ls.v_base + (size_t) slab_cell * v_row_bytes, n_embd_v_gqa);
            };
            const size_t n_tok = (size_t) n_tokens;
            if (n_tok >= 32) {
                const size_t n_chunks = (size_t) N_WORKERS;
                const size_t chunk_sz = (n_tok + n_chunks - 1) / n_chunks;
                run_parallel(n_chunks, [&](size_t /*tid*/, size_t c_idx, uint8_t * /*io_buf*/) {
                    const size_t i0 = c_idx * chunk_sz;
                    const size_t i1 = std::min(n_tok, i0 + chunk_sz);
                    for (size_t t = i0; t < i1; ++t) {
                        write_one(t);
                    }
                });
            } else {
                for (size_t t = 0; t < n_tok; ++t) {
                    write_one(t);
                }
            }
            for (size_t t = 0; t < n_tok; ++t) {
                smeta[bmeta[idxs_ptr[t] >> 2].slot].flags |= SLOT_DIRTY;
            }
        };

        if (!write_hits_miss && n_tokens > 0) {
            run_pass3_uma();
        }
        run_pass4();
        wait_io_async();
        if (write_hits_miss && n_tokens > 0) {
            run_pass3_uma();
        }
    } else if (!is_disk_backed()) {
        // Host-RAM Write-Through Fast Path (Patch 0032):
        // 1) Quantize new (k_cur, v_cur) directly into ls.ram_kv in parallel (8 threads for prefill!)
        //    and mark ls.cold_valid[b] = 1, ls.slab_dirty[s] = 0 -> ZERO D2H eviction flushes FOREVER!
        // 2) Because ls.ram_kv is now 100% coherent with every new token, any block in ls.miss_blocks
        //    or write_new_blocks is uploaded as ONE clean whole block (4x fewer descriptors on prefill!),
        //    and any already-resident partial write is uploaded as a single row — all merged into ONE
        //    ggml_backend_tensor_set_n call on discrete GPUs (or direct memcpy on Metal Unified Memory)!
        const size_t n_tok = (size_t) n_tokens;
        if (n_tok > 0) {
            if (mmap_state_mode) {
                // Pre-allocate overlay blocks serially before parallel quant_one (lock-free, zero races)
                for (size_t t = 0; t < n_tok; ++t) {
                    const int32_t b = (int32_t) (idxs_ptr[t] >> 2);
                    ensure_overlay_block(ls, b);
                }
            }
            auto quant_one = [&](size_t t) {
                const int64_t cell = idxs_ptr[t];
                const int32_t b    = (int32_t) (cell / BLOCK_CELLS);
                const int32_t r    = (int32_t) (cell % BLOCK_CELLS);
                uint8_t * blk      = mmap_state_mode
                    ? (ls.overlay_buf.data() + (size_t) ls.overlay_idx[b] * block_ram_bytes)
                    : (ls.ram_kv + (size_t) b * block_ram_bytes);
                const float * pk_f32 = (const float *) ((const uint8_t *) k_cur->data + t * k_cur->nb[2]);
                const float * pv_f32 = (const float *) ((const uint8_t *) v_cur->data + t * v_cur->nb[2]);
                convert_f32_row(type_k, pk_f32, blk + (size_t) r * k_row_bytes,                 n_embd_k_gqa);
                convert_f32_row(type_v, pv_f32, blk + block_k_bytes + (size_t) r * v_row_bytes, n_embd_v_gqa);
            };
            if (n_tok >= 32) {
                const size_t n_chunks = (size_t) N_WORKERS;
                const size_t chunk_sz = (n_tok + n_chunks - 1) / n_chunks;
                run_parallel(n_chunks, [&](size_t /*tid*/, size_t c_idx, uint8_t * /*io_buf*/) {
                    const size_t i0 = c_idx * chunk_sz;
                    const size_t i1 = std::min(n_tok, i0 + chunk_sz);
                    for (size_t t = i0; t < i1; ++t) {
                        quant_one(t);
                    }
                });
            } else {
                for (size_t t = 0; t < n_tok; ++t) {
                    quant_one(t);
                }
            }
            for (size_t t = 0; t < n_tok; ++t) {
                const int32_t b = (int32_t) (idxs_ptr[t] >> 2);
                const int32_t s = bmeta[b].slot;
                GGML_ASSERT(s >= 0);
                bmeta[b].cold_valid = 1;
                smeta[s].flags &= (uint8_t) ~SLOT_DIRTY; // write-through complete: Host RAM is byte-identical to GPU slab!
            }
        }

        // Collect all whole-block uploads (cold misses + newly allocated write blocks) and direct resident row writes
        const size_t n_miss_blk = ls.miss_blocks.size();
        const size_t n_wnew_blk = write_new_blocks.size();
        const size_t n_blk_tot  = n_miss_blk + n_wnew_blk;

        // Mark blocks already queued for whole-block upload using a fresh seen_gen so we never double-copy rows
        uint16_t up_seen = ++ls.seen_gen;
        if (up_seen == 0) {
            for (auto & bm : ls.blocks) {
                bm.seen_gen = 0;
            }
            ls.seen_gen = 1;
            up_seen     = 1;
        }
        for (int32_t b : ls.miss_blocks) {
            bmeta[b].seen_gen = up_seen;
        }
        for (int32_t b : write_new_blocks) {
            bmeta[b].seen_gen = up_seen;
        }

        auto & direct_toks = ls.direct_toks;
        direct_toks.clear();
        if (n_tok > 0) {
            for (size_t t = 0; t < n_tok; ++t) {
                const int32_t b = (int32_t) (idxs_ptr[t] >> 2);
                if (bmeta[b].seen_gen != up_seen) {
                    direct_toks.push_back(t);
                }
            }
        }
        const size_t n_dir = direct_toks.size();

        if (ls.k_base && ls.v_base) {
            // Unified memory (Apple Silicon Metal): inline small decode bursts (<16 blocks, zero condvar wakeup)
            // and coarse-chunked + prefetched parallel memcpy for large bursts (>=16 blocks)
            if (n_blk_tot > 0) {
                const size_t n_chunks = (n_blk_tot < 16) ? 1 : std::min<size_t>((size_t) N_WORKERS, (n_blk_tot + 7) / 8);
                const size_t chunk_sz = (n_blk_tot + n_chunks - 1) / n_chunks;
                auto copy_chunk = [&](size_t c_idx) {
                    const size_t i0 = c_idx * chunk_sz;
                    const size_t i1 = std::min(n_blk_tot, i0 + chunk_sz);
                    for (size_t i = i0; i < i1; ++i) {
                        if (i + 4 < i1) {
                            const int32_t pb = (i + 4 < n_miss_blk) ? ls.miss_blocks[i + 4] : write_new_blocks[i + 4 - n_miss_blk];
                            prefetch_cold_block(ls, pb);
                        }
                        const int32_t b = (i < n_miss_blk) ? ls.miss_blocks[i] : write_new_blocks[i - n_miss_blk];
                        const int32_t s = (i < n_miss_blk) ? ls.miss_slots[i]  : write_new_slots[i - n_miss_blk];
                        if (mmap_state_mode) {
                            const int32_t oidx = ls.overlay_idx[b];
                            if (oidx >= 0) {
                                const uint8_t * src_kv = ls.overlay_buf.data() + (size_t) oidx * block_ram_bytes;
                                memcpy(ls.k_base + (size_t) s * block_k_bytes, src_kv,                 block_k_bytes);
                                memcpy(ls.v_base + (size_t) s * block_v_bytes, src_kv + block_k_bytes, block_v_bytes);
                            } else if ((uint32_t) b < ls.mmap_blocks && ls.mmap_k_base && ls.mmap_v_base) {
                                memcpy(ls.k_base + (size_t) s * block_k_bytes, ls.mmap_k_base + (size_t) b * block_k_bytes, block_k_bytes);
                                memcpy(ls.v_base + (size_t) s * block_v_bytes, ls.mmap_v_base + (size_t) b * block_v_bytes, block_v_bytes);
                            } else {
                                memset(ls.k_base + (size_t) s * block_k_bytes, 0, block_k_bytes);
                                memset(ls.v_base + (size_t) s * block_v_bytes, 0, block_v_bytes);
                            }
                        } else {
                            const uint8_t * src_kv = ls.ram_kv + (size_t) b * block_ram_bytes;
                            memcpy(ls.k_base + (size_t) s * block_k_bytes, src_kv,                 block_k_bytes);
                            memcpy(ls.v_base + (size_t) s * block_v_bytes, src_kv + block_k_bytes, block_v_bytes);
                        }
                    }
                };
                if (n_chunks == 1) {
                    copy_chunk(0);
                } else {
                    run_parallel(n_chunks, [&](size_t /*tid*/, size_t c_idx, uint8_t * /*io_buf*/) {
                        copy_chunk(c_idx);
                    });
                }
            }
            for (size_t t : direct_toks) {
                const int64_t cell = idxs_ptr[t];
                const int32_t b    = (int32_t) (cell >> 2);
                const int32_t r    = (int32_t) (cell & 3);
                const int32_t s    = bmeta[b].slot;
                const int64_t slab_cell = ((int64_t) s << 2) + r;
                const uint8_t * blk = mmap_state_mode
                    ? (ls.overlay_buf.data() + (size_t) ls.overlay_idx[b] * block_ram_bytes)
                    : (ls.ram_kv + (size_t) b * block_ram_bytes);
                memcpy(ls.k_base + (size_t) slab_cell * k_row_bytes, blk + (size_t) r * k_row_bytes,                 k_row_bytes);
                memcpy(ls.v_base + (size_t) slab_cell * v_row_bytes, blk + block_k_bytes + (size_t) r * v_row_bytes, v_row_bytes);
            }
        } else if (n_blk_tot > 0 || n_dir > 0) {
            // Discrete GPU (CUDA/ROCm/Vulkan, Patch 0034):
            // 1) Lowered parallel DDR4 gather threshold (16 blocks instead of 64) for decode miss bursts.
            // 2) Chunked ping-pong gather<->PCIe DMA pipeline for large miss layers (n_blk_tot >= 64).
            // 3) Final chunk launches asynchronously on dma_thread so Pass 4 (dst_ptr remap) overlaps 100% with PCIe DMA!
            const size_t row_pair = k_row_bytes + v_row_bytes;
            const size_t n_pipe   = (n_blk_tot >= 256) ? 4 : ((n_blk_tot >= 64) ? 2 : 1);
            const size_t pipe_sz  = (n_blk_tot > 0) ? ((n_blk_tot + n_pipe - 1) / n_pipe) : 0;

            for (size_t p = 0; p < n_pipe; ++p) {
                const size_t slot    = p & 1;
                const size_t b0      = p * pipe_sz;
                const size_t b1      = std::min(n_blk_tot, b0 + pipe_sz);
                const size_t nb      = (b1 > b0) ? (b1 - b0) : 0;
                const bool   is_last = (p + 1 == n_pipe);
                const size_t nd      = is_last ? n_dir : 0;
                if (nb == 0 && nd == 0) {
                    continue;
                }

                const size_t off_dir    = nb * block_ram_bytes;
                const size_t need_bytes = off_dir + nd * row_pair;
                uint8_t * stage = ensure_dma_stage(ls.k_slab, need_bytes, slot);

                if (nb > 0) {
                    // Patch 0038: in zero-copy mmap state mode, parallelize even tiny miss bursts (nb >= 2)
                    // across up to N_WORKERS=8 threads so cold NVMe page faults run at QD=8 instead of QD=1!
                    const size_t n_chunks = mmap_state_mode
                        ? ((nb < 2) ? 1 : std::min<size_t>((size_t) N_WORKERS, nb))
                        : ((nb < 16) ? 1 : std::min<size_t>((size_t) N_WORKERS, (nb + 7) / 8));
                    const size_t chunk_sz = (nb + n_chunks - 1) / n_chunks;
                    auto gather_chunk = [&](size_t c_idx) {
                        const size_t i0 = c_idx * chunk_sz;
                        const size_t i1 = std::min(nb, i0 + chunk_sz);
                        for (size_t li = i0; li < i1; ++li) {
                            const size_t gi = b0 + li;
                            if (li + 4 < i1) {
                                const size_t gj = b0 + li + 4;
                                const int32_t pb = (gj < n_miss_blk) ? ls.miss_blocks[gj] : write_new_blocks[gj - n_miss_blk];
                                prefetch_cold_block(ls, pb);
                            }
                            const int32_t b = (gi < n_miss_blk) ? ls.miss_blocks[gi] : write_new_blocks[gi - n_miss_blk];
                            copy_block_from_cold(ls, b, stage + li * block_ram_bytes);
                        }
                    };
                    if (n_chunks == 1) {
                        gather_chunk(0);
                    } else {
                        run_parallel(n_chunks, [&](size_t /*tid*/, size_t c_idx, uint8_t * /*io_buf*/) {
                            gather_chunk(c_idx);
                        }, mmap_state_mode);
                    }
                }

                const size_t m = 2 * (nb + nd);
                auto & s_tensors = dma_set_tensors_slot[slot];
                auto & s_offsets = dma_offsets_slot[slot];
                auto & s_sizes   = dma_sizes_slot[slot];
                auto & s_doffs   = dma_data_offsets_slot[slot];
                s_tensors.resize(m);
                s_offsets.resize(m);
                s_sizes.resize(m);
                s_doffs.resize(m);

                size_t di = 0;
                for (size_t li = 0; li < nb; ++li) {
                    const size_t  gi       = b0 + li;
                    const size_t  base_off = li * block_ram_bytes;
                    const int32_t gslot    = (gi < n_miss_blk) ? ls.miss_slots[gi] : write_new_slots[gi - n_miss_blk];
                    s_tensors[di] = ls.k_slab; s_offsets[di] = (size_t) gslot * block_k_bytes; s_sizes[di] = block_k_bytes; s_doffs[di] = base_off; ++di;
                    s_tensors[di] = ls.v_slab; s_offsets[di] = (size_t) gslot * block_v_bytes; s_sizes[di] = block_v_bytes; s_doffs[di] = base_off + block_k_bytes; ++di;
                }
                for (size_t j = 0; j < nd; ++j) {
                    const size_t  t    = direct_toks[j];
                    const int64_t cell = idxs_ptr[t];
                    const int32_t b    = (int32_t) (cell >> 2);
                    const int32_t r    = (int32_t) (cell & 3);
                    const int32_t s    = bmeta[b].slot;
                    const int64_t slab_cell = ((int64_t) s << 2) + r;
                    const uint8_t * blk     = mmap_state_mode
                        ? (ls.overlay_buf.data() + (size_t) ls.overlay_idx[b] * block_ram_bytes)
                        : (ls.ram_kv + (size_t) b * block_ram_bytes);
                    const size_t base_off   = off_dir + j * row_pair;

                    memcpy(stage + base_off,               blk + (size_t) r * k_row_bytes,                 k_row_bytes);
                    memcpy(stage + base_off + k_row_bytes, blk + block_k_bytes + (size_t) r * v_row_bytes, v_row_bytes);

                    s_tensors[di] = ls.k_slab; s_offsets[di] = (size_t) slab_cell * k_row_bytes; s_sizes[di] = k_row_bytes; s_doffs[di] = base_off; ++di;
                    s_tensors[di] = ls.v_slab; s_offsets[di] = (size_t) slab_cell * v_row_bytes; s_sizes[di] = v_row_bytes; s_doffs[di] = base_off + k_row_bytes; ++di;
                }

                if (dma_in_flight) {
                    wait_dma_set_n();
                }
                launch_dma_set_n(slot, stage, m);
                dma_in_flight = true;
            }
        }
    } else if ((!ls.k_base || !ls.v_base) && write_missing.empty() &&
        (!ls.ram_hit_jobs.empty() || !ls.miss_blocks.empty() || n_tokens > 0)) {
        // Discrete GPU fast path (Patch 0030): merge Tier-B RAM hits + cold read-misses + new (k_cur, v_cur)
        // writes into ONE contiguous pinned staging buffer & ONE ggml_backend_tensor_set_n call per layer!
        // Safe (zero destination overlap) because write_missing.empty() guarantees all k_idxs blocks were already resident.
        const size_t n_ram       = ls.ram_hit_jobs.size();
        const size_t n_miss      = ls.miss_blocks.size();
        const size_t n_tok       = (size_t) n_tokens;
        const size_t miss_stride = fds.empty() ? block_ram_bytes : block_disk_stride;
        const size_t row_pair    = k_row_bytes + v_row_bytes;

        const size_t off_miss    = n_ram  * block_ram_bytes;
        const size_t off_tok     = off_miss + n_miss * miss_stride;
        const size_t need_bytes  = off_tok  + n_tok  * row_pair;
        uint8_t * stage = ensure_dma_stage(ls.k_slab, need_bytes);

        if (n_ram > 0) {
            run_parallel(n_ram, [&](size_t /*tid*/, size_t i, uint8_t * /*io_buf*/) {
                const size_t ram_off = (size_t) ls.ram_hit_jobs[i].first * block_ram_bytes;
                memcpy(stage + i * block_ram_bytes, ls.ram_lru_buf + ram_off, block_ram_bytes);
            });
        }
        if (n_miss > 0) {
            uint8_t * miss_stage = stage + off_miss;
            if (write_state_mode) {
                run_io_parallel(n_miss, [&](size_t /*tid*/, size_t i, uint8_t * /*io_buf*/) {
                    uint8_t * dst = miss_stage + i * miss_stride;
                    write_state_pread_block(ikv, ls.miss_blocks[i], dst, dst + block_k_bytes);
                });
            } else if (fds.empty()) {
                // Chunked multi-thread gather with 4-block software DDR4 prefetch (overlaps random 64 GiB DRAM bank opens, Patch 0031)
                const size_t n_chunks = (n_miss < 64) ? 1 : (size_t) N_WORKERS;
                const size_t chunk_sz = (n_miss + n_chunks - 1) / n_chunks;
                auto gather_chunk = [&](size_t c_idx) {
                    const size_t i0 = c_idx * chunk_sz;
                    const size_t i1 = std::min(n_miss, i0 + chunk_sz);
                    for (size_t i = i0; i < i1; ++i) {
                        if (i + 4 < i1) {
                            prefetch_cold_block(ls, ls.miss_blocks[i + 4]);
                        }
                        const int32_t block_id = ls.miss_blocks[i];
                        copy_block_from_cold(ls, block_id, miss_stage + i * block_ram_bytes);
                    }
                };
                if (n_chunks == 1) {
                    gather_chunk(0);
                } else {
                    run_parallel(n_chunks, [&](size_t /*tid*/, size_t c_idx, uint8_t * /*io_buf*/) {
                        gather_chunk(c_idx);
                    });
                }
            } else {
                run_io_parallel(n_miss, [&](size_t /*tid*/, size_t i, uint8_t * /*io_buf*/) {
                    const int32_t block_id = ls.miss_blocks[i];
                    uint32_t sh = 0, local_b = 0;
                    block_to_shard((uint32_t) block_id, sh, local_b);
                    const off_t disk_off = ((off_t) ikv * (off_t) blocks_per_shard + (off_t) local_b) * (off_t) block_disk_stride;
                    const ssize_t nr = pread(fds[sh], miss_stage + i * block_disk_stride, block_disk_stride, disk_off);
                    GGML_ASSERT(nr == (ssize_t) block_disk_stride);
                });
            }
        }

        const size_t m = 2 * (n_ram + n_miss + n_tok);
        dma_set_tensors.resize(m);
        dma_offsets.resize(m);
        dma_sizes.resize(m);
        dma_data_offsets.resize(m);

        size_t di = 0;
        for (size_t i = 0; i < n_ram; ++i) {
            const size_t  base_off = i * block_ram_bytes;
            const int32_t gslot    = ls.ram_hit_jobs[i].second;
            dma_set_tensors[di] = ls.k_slab; dma_offsets[di] = (size_t) gslot * block_k_bytes; dma_sizes[di] = block_k_bytes; dma_data_offsets[di] = base_off; ++di;
            dma_set_tensors[di] = ls.v_slab; dma_offsets[di] = (size_t) gslot * block_v_bytes; dma_sizes[di] = block_v_bytes; dma_data_offsets[di] = base_off + block_k_bytes; ++di;
        }
        for (size_t i = 0; i < n_miss; ++i) {
            const size_t  base_off = off_miss + i * miss_stride;
            const int32_t gslot    = ls.miss_slots[i];
            dma_set_tensors[di] = ls.k_slab; dma_offsets[di] = (size_t) gslot * block_k_bytes; dma_sizes[di] = block_k_bytes; dma_data_offsets[di] = base_off; ++di;
            dma_set_tensors[di] = ls.v_slab; dma_offsets[di] = (size_t) gslot * block_v_bytes; dma_sizes[di] = block_v_bytes; dma_data_offsets[di] = base_off + block_k_bytes; ++di;
        }
        for (size_t t = 0; t < n_tok; ++t) {
            const int64_t cell = idxs_ptr[t];
            const int32_t b    = (int32_t) (cell >> 2);
            const int32_t r    = (int32_t) (cell & 3);
            const int32_t s    = bmeta[b].slot;
            GGML_ASSERT(s >= 0);

            const int64_t slab_cell = ((int64_t) s << 2) + r;
            const float * pk_f32 = (const float *) ((const uint8_t *) k_cur->data + t * k_cur->nb[2]);
            const float * pv_f32 = (const float *) ((const uint8_t *) v_cur->data + t * v_cur->nb[2]);
            const size_t base_off = off_tok + t * row_pair;

            convert_f32_row(type_k, pk_f32, stage + base_off,               n_embd_k_gqa);
            convert_f32_row(type_v, pv_f32, stage + base_off + k_row_bytes, n_embd_v_gqa);

            dma_set_tensors[di] = ls.k_slab; dma_offsets[di] = (size_t) slab_cell * k_row_bytes; dma_sizes[di] = k_row_bytes; dma_data_offsets[di] = base_off; ++di;
            dma_set_tensors[di] = ls.v_slab; dma_offsets[di] = (size_t) slab_cell * v_row_bytes; dma_sizes[di] = v_row_bytes; dma_data_offsets[di] = base_off + k_row_bytes; ++di;
            smeta[s].flags |= SLOT_DIRTY;
        }
        ggml_backend_tensor_set_n(dma_set_tensors.data(), stage, dma_offsets.data(), dma_sizes.data(), dma_data_offsets.data(), m);
    } else {
        if (!ls.ram_hit_jobs.empty()) {
            if (!ls.k_base || !ls.v_base) {
                const size_t n = ls.ram_hit_jobs.size();
                const size_t need_bytes = n * block_ram_bytes;
                uint8_t * stage = ensure_dma_stage(ls.k_slab, need_bytes);
                run_parallel(n, [&](size_t /*tid*/, size_t i, uint8_t * /*io_buf*/) {
                    const size_t ram_off = (size_t) ls.ram_hit_jobs[i].first * block_ram_bytes;
                    memcpy(stage + i * block_ram_bytes, ls.ram_lru_buf + ram_off, block_ram_bytes);
                });
                const size_t m = 2 * n;
                dma_set_tensors.resize(m);
                dma_offsets.resize(m);
                dma_sizes.resize(m);
                dma_data_offsets.resize(m);
                for (size_t i = 0; i < n; ++i) {
                    const size_t base_off = i * block_ram_bytes;
                    const int32_t gslot   = ls.ram_hit_jobs[i].second;
                    dma_set_tensors[2 * i]      = ls.k_slab;
                    dma_offsets[2 * i]          = (size_t) gslot * block_k_bytes;
                    dma_sizes[2 * i]            = block_k_bytes;
                    dma_data_offsets[2 * i]     = base_off;

                    dma_set_tensors[2 * i + 1]  = ls.v_slab;
                    dma_offsets[2 * i + 1]      = (size_t) gslot * block_v_bytes;
                    dma_sizes[2 * i + 1]        = block_v_bytes;
                    dma_data_offsets[2 * i + 1] = base_off + block_k_bytes;
                }
                ggml_backend_tensor_set_n(dma_set_tensors.data(), stage, dma_offsets.data(), dma_sizes.data(), dma_data_offsets.data(), m);
            } else {
                const size_t n_ram = ls.ram_hit_jobs.size();
                const size_t n_chunks = (n_ram < 16) ? 1 : std::min<size_t>((size_t) N_WORKERS, (n_ram + 7) / 8);
                const size_t chunk_sz = (n_ram + n_chunks - 1) / n_chunks;
                auto ram_chunk = [&](size_t c_idx) {
                    const size_t i0 = c_idx * chunk_sz;
                    const size_t i1 = std::min(n_ram, i0 + chunk_sz);
                    for (size_t i = i0; i < i1; ++i) {
                        if (i + 4 < i1) {
                            const uint8_t * pf = ls.ram_lru_buf + (size_t) ls.ram_hit_jobs[i + 4].first * block_ram_bytes;
                            __builtin_prefetch(pf, 0, 0);
                            __builtin_prefetch(pf + 2048, 0, 0);
                        }
                        copy_ram_to_slab(ikv, ls.ram_hit_jobs[i].first, ls.ram_hit_jobs[i].second);
                    }
                };
                if (n_chunks == 1) {
                    ram_chunk(0);
                } else {
                    run_parallel(n_chunks, [&](size_t /*tid*/, size_t c_idx, uint8_t * /*io_buf*/) {
                        ram_chunk(c_idx);
                    });
                }
            }
        }
        io_fetch_batch(ikv, ls.miss_blocks, ls.miss_slots);

        // Pass 3: Write new (k_cur, v_cur) tokens directly into their pinned GPU slab slots & mark dirty
        if (ls.k_base && ls.v_base) {
            auto write_one = [&](size_t t) {
                const int64_t cell = idxs_ptr[t];
                const int32_t b    = (int32_t) (cell >> 2);
                const int32_t r    = (int32_t) (cell & 3);
                const int32_t s    = bmeta[b].slot;
                GGML_ASSERT(s >= 0);

                const int64_t slab_cell = ((int64_t) s << 2) + r;
                const float * pk_f32 = (const float *) ((const uint8_t *) k_cur->data + t * k_cur->nb[2]);
                const float * pv_f32 = (const float *) ((const uint8_t *) v_cur->data + t * v_cur->nb[2]);

                convert_f32_row(type_k, pk_f32, ls.k_base + (size_t) slab_cell * k_row_bytes, n_embd_k_gqa);
                convert_f32_row(type_v, pv_f32, ls.v_base + (size_t) slab_cell * v_row_bytes, n_embd_v_gqa);
            };
            const size_t n_tok = (size_t) n_tokens;
            if (n_tok >= 32) {
                const size_t n_chunks = (size_t) N_WORKERS;
                const size_t chunk_sz = (n_tok + n_chunks - 1) / n_chunks;
                run_parallel(n_chunks, [&](size_t /*tid*/, size_t c_idx, uint8_t * /*io_buf*/) {
                    const size_t i0 = c_idx * chunk_sz;
                    const size_t i1 = std::min(n_tok, i0 + chunk_sz);
                    for (size_t t = i0; t < i1; ++t) {
                        write_one(t);
                    }
                });
            } else {
                for (size_t t = 0; t < n_tok; ++t) {
                    write_one(t);
                }
            }
            for (size_t t = 0; t < n_tok; ++t) {
                smeta[bmeta[idxs_ptr[t] >> 2].slot].flags |= SLOT_DIRTY;
            }
        } else if (n_tokens > 0) {
            const size_t row_pair = k_row_bytes + v_row_bytes;
            const size_t need_bytes = (size_t) n_tokens * row_pair;
            uint8_t * stage = ensure_dma_stage(ls.k_slab, need_bytes);
            const size_t m = 2 * (size_t) n_tokens;
            dma_set_tensors.resize(m);
            dma_offsets.resize(m);
            dma_sizes.resize(m);
            dma_data_offsets.resize(m);
            for (int64_t t = 0; t < n_tokens; ++t) {
                const int64_t cell = idxs_ptr[t];
                const int32_t b    = (int32_t) (cell >> 2);
                const int32_t r    = (int32_t) (cell & 3);
                const int32_t s    = bmeta[b].slot;
                GGML_ASSERT(s >= 0);

                const int64_t slab_cell = ((int64_t) s << 2) + r;
                const float * pk_f32 = (const float *) ((const uint8_t *) k_cur->data + (size_t) t * k_cur->nb[2]);
                const float * pv_f32 = (const float *) ((const uint8_t *) v_cur->data + (size_t) t * v_cur->nb[2]);
                const size_t base_off = (size_t) t * row_pair;

                convert_f32_row(type_k, pk_f32, stage + base_off,               n_embd_k_gqa);
                convert_f32_row(type_v, pv_f32, stage + base_off + k_row_bytes, n_embd_v_gqa);

                dma_set_tensors[2 * (size_t) t]      = ls.k_slab;
                dma_offsets[2 * (size_t) t]          = (size_t) slab_cell * k_row_bytes;
                dma_sizes[2 * (size_t) t]            = k_row_bytes;
                dma_data_offsets[2 * (size_t) t]     = base_off;

                dma_set_tensors[2 * (size_t) t + 1]  = ls.v_slab;
                dma_offsets[2 * (size_t) t + 1]      = (size_t) slab_cell * v_row_bytes;
                dma_sizes[2 * (size_t) t + 1]        = v_row_bytes;
                dma_data_offsets[2 * (size_t) t + 1] = base_off + k_row_bytes;

                smeta[s].flags |= SLOT_DIRTY;
            }
            ggml_backend_tensor_set_n(dma_set_tensors.data(), stage, dma_offsets.data(), dma_sizes.data(), dma_data_offsets.data(), m);
        }
    }

    if (!pass4_done) {
        run_pass4();
    }

    if (dma_in_flight) {
        wait_dma_set_n();
    }

    // Pass 5 (Patch 0024 / 0035 / 0039): Launch non-blocking background cold-KV prefetch for the NEXT QSA layer
    // overlapped behind Metal's FLASH_ATTN + 3 GDN layers (~5.5 ms GPU compute window!).
    // If cross-layer speculative pre-indexing supplied spec_top_k_next (computed with next layer's REAL
    // index_q_proj + K_idx!), prefetch ALL predicted cold misses; otherwise fall back to AR novelty prefetch.
    if (spec_top_k_next != nullptr && ikv + 1u < n_layers) {
        prefetch_from_topk(ikv + 1u, spec_top_k_next);
    } else if (prefetch_max > 0 && n_layers > 1 && n_slab_blocks >= 2048 && (prefetch_env_set || n_tokens == 1)) {
        const uint32_t next_ikv = (ikv + 1u) % n_layers;
        auto & nls = layers[next_ikv];
        if (!nls.k_base) {
            nls.k_base = try_host_accessible_ptr(nls.k_slab);
            nls.v_base = try_host_accessible_ptr(nls.v_slab);
        }
        if (nls.k_slab != nullptr && nls.v_slab != nullptr) {
            async_blocks.clear();
            async_slots.clear();

            uint16_t pf_pin = ++nls.pin_gen;
            if (pf_pin == 0) {
                for (auto & sm : nls.slots) {
                    sm.pin_gen = 0;
                }
                if (n_ram_blocks > 0) {
                    std::fill(nls.ram_slot_pin_gen.begin(), nls.ram_slot_pin_gen.end(), 0);
                }
                nls.pin_gen = 1;
                pf_pin      = 1;
            }
            uint32_t scan_s = nls.clock_hand;
            uint32_t scan_steps = 0;

            auto try_prefetch = [&](int32_t b) -> bool {
                if (async_blocks.size() >= prefetch_max) {
                    return false;
                }
                if (b < 0 || (uint32_t) b >= n_cold_blocks || !nls.blocks[b].cold_valid || nls.blocks[b].slot >= 0 ||
                    (n_ram_blocks > 0 && nls.ram_block_to_slot[b] >= 0)) {
                    return true;
                }
                // Advance CLOCK hand to find a clean, unpinned victim (max 512 steps)
                while (scan_steps < 512) {
                    ++scan_steps;
                    auto & csm = nls.slots[scan_s];
                    if (csm.pin_gen != pf_pin && (csm.flags & (SLOT_DIRTY | SLOT_REF)) == 0u) {
                        break;
                    }
                    scan_s = (scan_s + 1u < n_slab_blocks) ? (scan_s + 1u) : 0u;
                }
                if (scan_steps >= 512) {
                    return false;
                }
                const int32_t s = (int32_t) scan_s;
                scan_s = (scan_s + 1u < n_slab_blocks) ? (scan_s + 1u) : 0u;

                auto & nsm = nls.slots[s];
                const int32_t old_b = nsm.block;
                if (old_b >= 0) {
                    nls.blocks[old_b].slot = -1;
                }
                nsm.block          = b;
                nls.blocks[b].slot = s;
                nsm.flags          = SLOT_PREFETCHED; // leave SLOT_REF=0 so unused prefetches evict immediately
                nsm.pin_gen        = pf_pin;

                async_blocks.push_back(b);
                async_slots.push_back(s);
                return true;
            };

            // Novelty-only cross-layer prefetch: only blocks that just missed in current layer
            // (avoids flooding SSD queue or churning next layer's LRU tail with layer-specific hits)
            for (int32_t b : read_missing) {
                if (!try_prefetch(b)) break;
            }

            if (!async_blocks.empty()) {
                stat_prefetch_issued += async_blocks.size();
                launch_async_fetch(next_ikv);
            }
        }
    }

    if (stats_enabled) {
        const auto t1 = std::chrono::high_resolution_clock::now();
        stat_steps    += 1;
        stat_hits     += step_hits;
        stat_ram_hits += step_ram_hits;
        stat_misses   += (read_missing.size() - step_ram_hits);
        stat_flushes  += ls.flush_jobs.size();
        stat_us_total += std::chrono::duration<double, std::micro>(t1 - t0).count();
    }
}

void llama_qsa_cold_kv::prefetch_from_topk(uint32_t target_ikv, const ggml_tensor * spec_top_k) {
    if (!spec_top_k || !spec_top_k->data || target_ikv >= n_layers || !is_disk_backed() || n_slab_blocks < 2048) {
        return;
    }
    wait_async();

    auto & nls = layers[target_ikv];
    if (!nls.k_base) {
        nls.k_base = try_host_accessible_ptr(nls.k_slab);
        nls.v_base = try_host_accessible_ptr(nls.v_slab);
    }
    if (!nls.k_base || !nls.v_base) {
        return;
    }

    static const size_t spec_cap = []() -> size_t {
        const char * env = getenv("LLAMA_QSA_SPEC_MAX");
        if (env && env[0] != '\0') {
            const long v = std::strtol(env, nullptr, 10);
            if (v > 0) return (size_t) std::min<long>(v, 8192);
        }
        return 2048u;
    }();

    const int32_t * tk_ptr = (const int32_t *) spec_top_k->data;
    const int64_t   n_tk   = ggml_nelements(spec_top_k);
    if (n_tk <= 0) {
        return;
    }

    uint16_t pf_pin = ++nls.pin_gen;
    if (pf_pin == 0) {
        for (auto & sm : nls.slots) {
            sm.pin_gen = 0;
        }
        if (n_ram_blocks > 0) {
            std::fill(nls.ram_slot_pin_gen.begin(), nls.ram_slot_pin_gen.end(), 0);
        }
        nls.pin_gen = 1;
        pf_pin      = 1;
    }
    uint16_t pf_seen = ++nls.seen_gen;
    if (pf_seen == 0) {
        for (auto & bm : nls.blocks) {
            bm.seen_gen = 0;
        }
        nls.seen_gen = 1;
        pf_seen      = 1;
    }

    // Pass A: Pin all predicted blocks already resident in GPU slab FIRST so victim selection never evicts them!
    auto & want_blocks = nls.read_missing;
    want_blocks.clear();
    block_meta * __restrict__ bmeta = nls.blocks.data();
    slot_meta  * __restrict__ smeta = nls.slots.data();

    for (int64_t i = 0; i < n_tk; ++i) {
        const int32_t b = tk_ptr[i];
        if (b < 0 || (uint32_t) b >= n_cold_blocks) {
            continue;
        }
        auto & bm = bmeta[b];
        if (bm.seen_gen == pf_seen) {
            continue;
        }
        bm.seen_gen = pf_seen;
        const int32_t s = bm.slot;
        if (s >= 0) {
            auto & sm = smeta[s];
            sm.pin_gen = pf_pin;
            sm.flags  |= SLOT_REF;
            continue;
        }
        if (!bm.cold_valid) {
            continue;
        }
        if (n_ram_blocks > 0 && nls.ram_block_to_slot[b] >= 0) {
            continue; // already fast in Tier B Host RAM
        }
        want_blocks.push_back(b);
    }

    if (want_blocks.empty()) {
        return;
    }

    // Pass B: Allocate clean, unpinned CLOCK slots (ZERO flushes!) and launch async 64-thread NVMe fetch
    async_blocks.clear();
    async_slots.clear();
    const size_t max_pf = std::min<size_t>(spec_cap, (size_t) (n_slab_blocks / 2u));

    for (int32_t b : want_blocks) {
        if (async_blocks.size() >= max_pf) {
            break;
        }
        int32_t victim = -1;
        while (nls.free_cursor < n_slab_blocks) {
            const uint32_t s = nls.free_cursor++;
            if (smeta[s].block < 0 && smeta[s].pin_gen != pf_pin) {
                victim = (int32_t) s;
                break;
            }
        }
        if (victim < 0) {
            uint32_t hand = nls.clock_hand;
            for (uint32_t iter = 0; iter < 2u * n_slab_blocks; ++iter) {
                auto & csm = smeta[hand];
                if (csm.pin_gen != pf_pin && (csm.flags & SLOT_DIRTY) == 0u) {
                    if ((csm.flags & SLOT_REF) == 0u) {
                        victim = (int32_t) hand;
                        nls.clock_hand = (hand + 1u < n_slab_blocks) ? (hand + 1u) : 0u;
                        break;
                    }
                    csm.flags &= (uint8_t) ~SLOT_REF;
                }
                hand = (hand + 1u < n_slab_blocks) ? (hand + 1u) : 0u;
            }
        }
        if (victim < 0) {
            break;
        }
        auto & nsm = smeta[victim];
        const int32_t old_b = nsm.block;
        if (old_b >= 0) {
            if (n_ram_blocks > 0 && nls.ram_block_to_slot[old_b] < 0) {
                // Preserve clean evicted GPU-slab block in Tier B RAM LRU (only if victim RAM slot is clean!)
                const int32_t r = nls.ram_lru_pick_victim(pf_pin);
                if (r >= 0 && !nls.ram_dirty[r]) {
                    const int32_t old_ram_b = nls.ram_slot_to_block[r];
                    if (old_ram_b >= 0) {
                        nls.ram_block_to_slot[old_ram_b] = -1;
                    }
                    copy_slab_to_ram(target_ikv, victim, r);
                    nls.ram_slot_to_block[r]     = old_b;
                    nls.ram_block_to_slot[old_b] = r;
                    nls.ram_dirty[r]             = 0;
                    nls.ram_lru_touch(r);
                }
            }
            bmeta[old_b].slot = -1;
        }
        nsm.block      = b;
        bmeta[b].slot  = victim;
        nsm.flags      = SLOT_PREFETCHED; // SLOT_REF=0 so unused prefetches evict immediately
        nsm.pin_gen    = pf_pin;

        async_blocks.push_back(b);
        async_slots.push_back(victim);
    }

    if (!async_blocks.empty()) {
        stat_prefetch_issued += async_blocks.size();
        launch_async_fetch(target_ikv);
    }
}

void llama_qsa_cold_kv::prefetch_from_sel_rows(uint32_t target_ikv, const ggml_tensor * sel_rows) {
    if (!sel_rows || !sel_rows->data || target_ikv >= n_layers || !is_disk_backed() || n_slab_blocks < 2048) {
        return;
    }
    wait_async();

    auto & nls = layers[target_ikv];
    if (!nls.k_base) {
        nls.k_base = try_host_accessible_ptr(nls.k_slab);
        nls.v_base = try_host_accessible_ptr(nls.v_slab);
    }
    if (!nls.k_base || !nls.v_base) {
        return;
    }

    const int32_t * sel_ptr = (const int32_t *) sel_rows->data;
    const int64_t   n_sel   = ggml_nelements(sel_rows);
    if (n_sel <= 0) {
        return;
    }

    uint16_t pf_pin = ++nls.pin_gen;
    if (pf_pin == 0) {
        for (auto & sm : nls.slots) {
            sm.pin_gen = 0;
        }
        if (n_ram_blocks > 0) {
            std::fill(nls.ram_slot_pin_gen.begin(), nls.ram_slot_pin_gen.end(), 0);
        }
        nls.pin_gen = 1;
        pf_pin      = 1;
    }
    uint16_t pf_seen = ++nls.seen_gen;
    if (pf_seen == 0) {
        for (auto & bm : nls.blocks) {
            bm.seen_gen = 0;
        }
        nls.seen_gen = 1;
        pf_seen      = 1;
    }

    auto & want_blocks = nls.read_missing;
    want_blocks.clear();
    block_meta * __restrict__ bmeta = nls.blocks.data();
    slot_meta  * __restrict__ smeta = nls.slots.data();

    int32_t prev_b = -1;
    for (int64_t i = 0; i < n_sel; ) {
        const int32_t cell = sel_ptr[i];
        if (cell < 0) {
            ++i;
            continue;
        }
        const bool is_quad = (i + 3 < n_sel) && ((cell & 3) == 0) && (sel_ptr[i + 3] == cell + 3);
        i += is_quad ? 4 : 1;
        const int32_t b = cell >> 2;
        if (b == prev_b || b < 0 || (uint32_t) b >= n_cold_blocks) {
            continue;
        }
        prev_b = b;
        auto & bm = bmeta[b];
        if (bm.seen_gen == pf_seen) {
            continue;
        }
        bm.seen_gen = pf_seen;
        const int32_t s = bm.slot;
        if (s >= 0) {
            auto & sm = smeta[s];
            sm.pin_gen = pf_pin;
            sm.flags  |= SLOT_REF;
            continue;
        }
        if (!bm.cold_valid) {
            continue;
        }
        if (n_ram_blocks > 0 && nls.ram_block_to_slot[b] >= 0) {
            continue; // fast Tier B Host RAM hit handled in step()
        }
        want_blocks.push_back(b);
    }

    if (want_blocks.empty()) {
        return;
    }

    async_blocks.clear();
    async_slots.clear();
    const size_t max_pf = (size_t) (n_slab_blocks / 2u);

    for (int32_t b : want_blocks) {
        if (async_blocks.size() >= max_pf) {
            break;
        }
        int32_t victim = -1;
        while (nls.free_cursor < n_slab_blocks) {
            const uint32_t s = nls.free_cursor++;
            if (smeta[s].block < 0 && smeta[s].pin_gen != pf_pin) {
                victim = (int32_t) s;
                break;
            }
        }
        if (victim < 0) {
            uint32_t hand = nls.clock_hand;
            for (uint32_t iter = 0; iter < 2u * n_slab_blocks; ++iter) {
                auto & csm = smeta[hand];
                if (csm.pin_gen != pf_pin && (csm.flags & SLOT_DIRTY) == 0u) {
                    if ((csm.flags & SLOT_REF) == 0u) {
                        victim = (int32_t) hand;
                        nls.clock_hand = (hand + 1u < n_slab_blocks) ? (hand + 1u) : 0u;
                        break;
                    }
                    csm.flags &= (uint8_t) ~SLOT_REF;
                }
                hand = (hand + 1u < n_slab_blocks) ? (hand + 1u) : 0u;
            }
        }
        if (victim < 0) {
            break;
        }
        auto & nsm = smeta[victim];
        const int32_t old_b = nsm.block;
        if (old_b >= 0) {
            if (n_ram_blocks > 0 && nls.ram_block_to_slot[old_b] < 0) {
                // Preserve clean evicted GPU-slab block in Tier B RAM LRU (only if victim RAM slot is clean!)
                const int32_t r = nls.ram_lru_pick_victim(pf_pin);
                if (r >= 0 && !nls.ram_dirty[r]) {
                    const int32_t old_ram_b = nls.ram_slot_to_block[r];
                    if (old_ram_b >= 0) {
                        nls.ram_block_to_slot[old_ram_b] = -1;
                    }
                    copy_slab_to_ram(target_ikv, victim, r);
                    nls.ram_slot_to_block[r]     = old_b;
                    nls.ram_block_to_slot[old_b] = r;
                    nls.ram_dirty[r]             = 0;
                    nls.ram_lru_touch(r);
                }
            }
            bmeta[old_b].slot = -1;
        }
        nsm.block      = b;
        bmeta[b].slot  = victim;
        nsm.flags      = SLOT_PREFETCHED;
        nsm.pin_gen    = pf_pin;

        async_blocks.push_back(b);
        async_slots.push_back(victim);
    }

    if (!async_blocks.empty()) {
        stat_prefetch_issued += async_blocks.size();
        launch_async_fetch(target_ikv);
    }
}

void llama_qsa_cold_kv::custom_step_cb(ggml_tensor * dst, int ith, int /*nth*/, void * userdata) {
    if (ith != 0) {
        return;
    }
    const auto * ud = (const step_userdata *) userdata;
    ud->self->step(ud->ikv, dst->src[0], dst->src[1], dst->src[2], dst->src[3], dst, dst->src[4]);
}

void llama_qsa_cold_kv::custom_prefetch_cb(ggml_tensor * dst, int ith, int /*nth*/, void * userdata) {
    if (ith != 0) {
        return;
    }
    const auto * ud = (const step_userdata *) userdata;
    ud->self->prefetch_from_topk(ud->ikv, dst->src[0]);
    if (dst->data) {
        *((int32_t *) dst->data) = 0;
    }
}

void llama_qsa_cold_kv::custom_prefetch_rows_cb(ggml_tensor * dst, int ith, int /*nth*/, void * userdata) {
    if (ith != 0) {
        return;
    }
    const auto * ud = (const step_userdata *) userdata;
    ud->self->prefetch_from_sel_rows(ud->ikv, dst->src[0]);
    if (dst->data) {
        *((int32_t *) dst->data) = 0;
    }
}

ggml_tensor * llama_qsa_cold_kv::build_step_node(
        ggml_context * ctx,
        uint32_t       ikv,
        ggml_tensor *  sel_rows,
        ggml_tensor *  k_cur,
        ggml_tensor *  v_cur,
        ggml_tensor *  k_idxs,
        ggml_tensor *  spec_top_k_next) {
    GGML_ASSERT(ikv < n_layers);
    ggml_tensor * srcs[5] = { sel_rows, k_cur, v_cur, k_idxs, spec_top_k_next };
    const int n_args = spec_top_k_next != nullptr ? 5 : 4;
    return ggml_custom_4d(
            ctx,
            GGML_TYPE_I32,
            sel_rows->ne[0], sel_rows->ne[1], sel_rows->ne[2], sel_rows->ne[3],
            srcs, n_args,
            custom_step_cb,
            1,
            &userdatas[ikv]);
}

ggml_tensor * llama_qsa_cold_kv::build_prefetch_node(
        ggml_context * ctx,
        uint32_t       target_ikv,
        ggml_tensor *  spec_top_k) {
    GGML_ASSERT(target_ikv < n_layers);
    ggml_tensor * srcs[1] = { spec_top_k };
    return ggml_custom_4d(
            ctx,
            GGML_TYPE_I32,
            1, 1, 1, 1,
            srcs, 1,
            custom_prefetch_cb,
            1,
            &userdatas[target_ikv]);
}

ggml_tensor * llama_qsa_cold_kv::build_prefetch_rows_node(
        ggml_context * ctx,
        uint32_t       target_ikv,
        ggml_tensor *  sel_rows) {
    GGML_ASSERT(target_ikv < n_layers);
    ggml_tensor * srcs[1] = { sel_rows };
    return ggml_custom_4d(
            ctx,
            GGML_TYPE_I32,
            1, 1, 1, 1,
            srcs, 1,
            custom_prefetch_rows_cb,
            1,
            &userdatas[target_ikv]);
}

void llama_qsa_cold_kv::midcb_sel_rows_trampoline(const ggml_tensor * tensor, void * userdata) {
    const auto * ud = (const step_userdata *) userdata;
    std::lock_guard<std::mutex> lk(ud->self->midcb_exec_mtx);
    ud->self->prefetch_from_sel_rows(ud->ikv, tensor);
}

void llama_qsa_cold_kv::midcb_topk_trampoline(const ggml_tensor * tensor, void * userdata) {
    const auto * ud = (const step_userdata *) userdata;
    std::lock_guard<std::mutex> lk(ud->self->midcb_exec_mtx);
    ud->self->prefetch_from_topk(ud->ikv, tensor);
}

void llama_qsa_cold_kv::clear_midcb_hooks() {
    const auto & api = midcb_api::get();
    if (api.clr) {
        api.clr((void *) this);
    }
}

void llama_qsa_cold_kv::register_midcb_sel_rows(uint32_t target_ikv, const ggml_tensor * sel_rows) {
    if (!is_disk_backed() || target_ikv >= n_layers || !sel_rows) {
        return;
    }
    const auto & api = midcb_api::get();
    if (api.reg) {
        api.reg(sel_rows, midcb_sel_rows_trampoline, (void *) &userdatas[target_ikv], (void *) this);
    }
}

void llama_qsa_cold_kv::register_midcb_topk(uint32_t target_ikv, const ggml_tensor * spec_top_k) {
    if (!is_disk_backed() || target_ikv >= n_layers || !spec_top_k) {
        return;
    }
    const auto & api = midcb_api::get();
    if (api.reg) {
        api.reg(spec_top_k, midcb_topk_trampoline, (void *) &userdatas[target_ikv], (void *) this);
    }
}

void llama_qsa_cold_kv::wait_midcb() {
    const auto & api = midcb_api::get();
    if (api.wait) {
        api.wait();
    }
}

void llama_qsa_cold_kv::log_stats() const {
    if (!stats_enabled || stat_steps == 0) {
        return;
    }
    const uint64_t total_lookups = stat_hits + stat_ram_hits + stat_misses;
    const double gpu_pct = total_lookups > 0 ? 100.0 * (double) stat_hits / (double) total_lookups : 100.0;
    const double ram_pct = total_lookups > 0 ? 100.0 * (double) stat_ram_hits / (double) total_lookups : 0.0;
    const double pf_pct  = stat_prefetch_issued > 0 ? 100.0 * (double) stat_prefetch_hits / (double) stat_prefetch_issued : 0.0;
    fprintf(stderr, "[qsa-cold] %s (slab=%u, ram=%u blk/L, shards=%u, stride=%zuB, pf=%u, io=%zu): steps=%llu, gpu_hits=%llu (%.1f%%), ram_hits=%llu (%.1f%%), nvme=%llu, flushes=%llu, pf=%llu/%llu (%.1f%%, wait=%.2f ms/10L), avg=%.1f us/L (%.2f ms/10L)\n",
            write_state_mode ? "Write-Through .state (NVMe)" : (!fds.empty() ? "3-Tier GPU+RAM+NVMe" : (mmap_state_mode ? "Zero-Copy mmap State" : "Host RAM")),
            slab_size,
            n_ram_blocks,
            !fds.empty() ? n_shards : 0u,
            block_disk_stride,
            prefetch_max,
            n_io_workers,
            (unsigned long long) stat_steps,
            (unsigned long long) stat_hits,
            gpu_pct,
            (unsigned long long) stat_ram_hits,
            ram_pct,
            (unsigned long long) stat_misses,
            (unsigned long long) stat_flushes,
            (unsigned long long) stat_prefetch_hits,
            (unsigned long long) stat_prefetch_issued,
            pf_pct,
            (stat_prefetch_wait_us / (double) stat_steps) * 10.0 / 1000.0,
            stat_us_total / (double) stat_steps,
            (stat_us_total / (double) stat_steps) * 10.0 / 1000.0);
}
