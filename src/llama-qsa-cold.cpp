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
#include <unistd.h>
#endif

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

static void convert_f32_row(ggml_type dst_type, const float * src, void * dst, int64_t n) {
    if (dst_type == GGML_TYPE_F16) {
        ggml_fp32_to_fp16_row(src, (ggml_fp16_t *) dst, n);
    } else if (dst_type == GGML_TYPE_F32) {
        memcpy(dst, src, (size_t) n * sizeof(float));
    } else {
        ggml_quantize_chunk(dst_type, src, dst, 0, 1, n, nullptr);
    }
}

void llama_qsa_cold_kv::layer_state::lru_touch(int32_t s) {
    if (s == lru_head) {
        return;
    }
    const int32_t p = prev[s];
    const int32_t n = next[s];
    if (p >= 0) {
        next[p] = n;
    }
    if (n >= 0) {
        prev[n] = p;
    } else {
        lru_tail = p;
    }
    prev[s] = -1;
    next[s] = lru_head;
    if (lru_head >= 0) {
        prev[lru_head] = s;
    } else {
        lru_tail = s;
    }
    lru_head = s;
}

int32_t llama_qsa_cold_kv::layer_state::lru_pick_victim(uint64_t cur_pin_gen) const {
    int32_t s = lru_tail;
    while (s >= 0) {
        if (slot_pin_gen[s] != cur_pin_gen) {
            return s;
        }
        s = prev[s];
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
        const std::string & cold_dir) :
    n_layers(n_layers),
    kv_size(kv_size),
    slab_size(slab_size),
    n_cold_blocks((kv_size + BLOCK_CELLS - 1) / BLOCK_CELLS),
    n_slab_blocks(slab_size / BLOCK_CELLS),
    n_embd_k_gqa(n_embd_k_gqa),
    n_embd_v_gqa(n_embd_v_gqa),
    type_k(type_k),
    type_v(type_v) {
    GGML_ASSERT(slab_size >= BLOCK_CELLS && slab_size % BLOCK_CELLS == 0);

    k_row_bytes       = ggml_row_size(type_k, n_embd_k_gqa);
    v_row_bytes       = ggml_row_size(type_v, n_embd_v_gqa);
    block_k_bytes     = BLOCK_CELLS * k_row_bytes;
    block_v_bytes     = BLOCK_CELLS * v_row_bytes;
    block_disk_stride = GGML_PAD(block_k_bytes + block_v_bytes, 4096u);
    GGML_ASSERT(block_disk_stride <= IO_BUF_BYTES);

    const char * env_stats = getenv("LLAMA_QSA_COLD_STATS");
    stats_enabled = env_stats && atoi(env_stats) != 0;

    if (const char * env_pf = getenv("LLAMA_QSA_COLD_PREFETCH")) {
        const long v = std::strtol(env_pf, nullptr, 10);
        prefetch_max = v > 0 ? (uint32_t) std::min<long>(v, 512) : 0u;
    }
    async_blocks.reserve(512);
    async_slots.reserve(512);

    // Allocate 4 KiB-aligned per-worker DMA buffers and launch persistent worker pool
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
                {
                    std::lock_guard<std::mutex> lk(pool_mtx);
                    if (++pool_active_done == N_WORKERS) {
                        pool_done_cv.notify_one();
                    }
                }
            }
        });
    }

    layers.resize(n_layers);
    userdatas.resize(n_layers);

    if (!cold_dir.empty()) {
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
        LLAMA_LOG_INFO("%s: Tier C F_NOCACHE NVMe cold store initialized: %u layers, %u cold cells (%u blocks x %zu B = %.2f GiB across %u vnode shards), GPU slab = %u cells (%.2f MiB)\n",
                __func__, n_layers, kv_size, n_cold_blocks, block_disk_stride,
                total_gib, n_shards,
                slab_size,
                (double) n_layers * (double) slab_size * (double) (k_row_bytes + v_row_bytes) / (1024.0 * 1024.0));
#else
        throw std::runtime_error("llama_qsa_cold_kv: NVMe cold dir not supported on this OS");
#endif
    } else {
        const size_t per_layer_k = (size_t) n_cold_blocks * block_k_bytes;
        const size_t per_layer_v = (size_t) n_cold_blocks * block_v_bytes;
        for (uint32_t i = 0; i < n_layers; ++i) {
#if defined(__APPLE__) || defined(__linux__)
            void * pk = mmap(nullptr, per_layer_k, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
            void * pv = mmap(nullptr, per_layer_v, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
            if (pk == MAP_FAILED || pv == MAP_FAILED) {
                throw std::runtime_error("llama_qsa_cold_kv: mmap(MAP_ANON) failed");
            }
            layers[i].ram_k = (uint8_t *) pk;
            layers[i].ram_v = (uint8_t *) pv;
            layers[i].ram_k_bytes = per_layer_k;
            layers[i].ram_v_bytes = per_layer_v;
#else
            layers[i].ram_k = (uint8_t *) calloc(1, per_layer_k);
            layers[i].ram_v = (uint8_t *) calloc(1, per_layer_v);
            layers[i].ram_k_bytes = per_layer_k;
            layers[i].ram_v_bytes = per_layer_v;
#endif
        }
        LLAMA_LOG_INFO("%s: Tier B Pageable Host RAM cold store initialized: %u layers, %u cold cells (%.2f GiB virtual), GPU slab = %u cells (%.2f MiB)\n",
                __func__, n_layers, kv_size,
                (double) n_layers * (double) (per_layer_k + per_layer_v) / (1024.0 * 1024.0 * 1024.0),
                slab_size,
                (double) n_layers * (double) slab_size * (double) (k_row_bytes + v_row_bytes) / (1024.0 * 1024.0));
    }

    for (uint32_t i = 0; i < n_layers; ++i) {
        auto & ls = layers[i];
        ls.block_to_slot.assign(n_cold_blocks, -1);
        ls.slot_to_block.assign(n_slab_blocks, -1);
        ls.slab_dirty.assign(n_slab_blocks, 0);
        ls.slot_prefetched.assign(n_slab_blocks, 0);
        ls.cold_valid.assign(n_cold_blocks, 0);
        ls.slot_pin_gen.assign(n_slab_blocks, 0);
        ls.block_seen_gen.assign(n_cold_blocks, 0);
        ls.prev.resize(n_slab_blocks);
        ls.next.resize(n_slab_blocks);
        for (uint32_t s = 0; s < n_slab_blocks; ++s) {
            ls.prev[s] = (int32_t) s - 1;
            ls.next[s] = (s + 1 < n_slab_blocks) ? (int32_t) (s + 1) : -1;
        }
        ls.lru_head = 0;
        ls.lru_tail = (int32_t) n_slab_blocks - 1;
        ls.miss_blocks.reserve(1024);
        ls.miss_slots.reserve(1024);
        ls.hit_blocks.reserve(1024);
        ls.flush_jobs.reserve(1024);

        userdatas[i] = { this, i };
    }
}

llama_qsa_cold_kv::~llama_qsa_cold_kv() {
    wait_async();
    log_stats();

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

    for (int sfd : fds) {
        if (sfd >= 0) {
            close(sfd);
        }
    }
    fds.clear();
    for (auto & ls : layers) {
#if defined(__APPLE__) || defined(__linux__)
        if (ls.ram_k) {
            munmap(ls.ram_k, ls.ram_k_bytes);
            ls.ram_k = nullptr;
        }
        if (ls.ram_v) {
            munmap(ls.ram_v, ls.ram_v_bytes);
            ls.ram_v = nullptr;
        }
#else
        free(ls.ram_k);
        free(ls.ram_v);
#endif
    }
}

void llama_qsa_cold_kv::bind_layer_slab(uint32_t ikv, ggml_tensor * k_slab, ggml_tensor * v_slab) {
    GGML_ASSERT(ikv < n_layers);
    auto & ls = layers[ikv];
    ls.k_slab = k_slab;
    ls.v_slab = v_slab;
    // On Apple Silicon unified memory (Metal shared buffers), k_slab->data / v_slab->data are direct CPU-accessible pointers.
    ls.k_base = (k_slab && k_slab->buffer && ggml_backend_buffer_get_base(k_slab->buffer) != nullptr)
        ? (uint8_t *) k_slab->data : nullptr;
    ls.v_base = (v_slab && v_slab->buffer && ggml_backend_buffer_get_base(v_slab->buffer) != nullptr)
        ? (uint8_t *) v_slab->data : nullptr;
}

void llama_qsa_cold_kv::clear() {
    wait_async();
    for (auto & ls : layers) {
        std::fill(ls.block_to_slot.begin(), ls.block_to_slot.end(), -1);
        std::fill(ls.slot_to_block.begin(), ls.slot_to_block.end(), -1);
        std::fill(ls.slab_dirty.begin(), ls.slab_dirty.end(), 0);
        std::fill(ls.slot_prefetched.begin(), ls.slot_prefetched.end(), 0);
        std::fill(ls.cold_valid.begin(), ls.cold_valid.end(), 0);
        std::fill(ls.slot_pin_gen.begin(), ls.slot_pin_gen.end(), 0);
        for (uint32_t s = 0; s < n_slab_blocks; ++s) {
            ls.prev[s] = (int32_t) s - 1;
            ls.next[s] = (s + 1 < n_slab_blocks) ? (int32_t) (s + 1) : -1;
        }
        ls.lru_head = 0;
        ls.lru_tail = (int32_t) n_slab_blocks - 1;
        ls.pin_gen  = 1;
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

void llama_qsa_cold_kv::read_cell_range(uint32_t ikv, bool is_v, uint32_t cell_from, uint32_t cell_to, uint8_t * dst) {
    wait_async();
    GGML_ASSERT(ikv < n_layers && cell_from <= cell_to && cell_to <= kv_size);
    if (cell_from == cell_to) {
        return;
    }
    auto & ls = layers[ikv];
    const size_t row_bytes = is_v ? v_row_bytes : k_row_bytes;

    // Fast path for Tier C sharded F_NOCACHE NVMe: read contiguous slice per shard in parallel!
    const uint32_t b0 = cell_from / BLOCK_CELLS;
    const uint32_t b1 = (cell_to + BLOCK_CELLS - 1) / BLOCK_CELLS;
    std::vector<uint8_t *> shard_bufs;
    std::vector<uint32_t>  shard_lo;
    std::vector<uint32_t>  shard_cnt;
    if (!fds.empty() && b0 < b1) {
        shard_bufs.assign(n_shards, nullptr);
        shard_lo.assign(n_shards, 0);
        shard_cnt.assign(n_shards, 0);
        std::vector<uint32_t> active_shards;
        active_shards.reserve(n_shards);
        for (uint32_t sh = 0; sh < n_shards; ++sh) {
            // Find first and last block in [b0, b1) belonging to shard sh
            const uint32_t rem = b0 % n_shards;
            const uint32_t first_b = b0 + ((sh + n_shards - rem) % n_shards);
            if (first_b >= b1) continue;
            const uint32_t cnt = (b1 - 1u - first_b) / n_shards + 1u;
            bool any_cold = false;
            for (uint32_t k = 0; k < cnt; ++k) {
                const uint32_t b = first_b + k * n_shards;
                if (ls.block_to_slot[b] < 0 && ls.cold_valid[b]) {
                    any_cold = true;
                    break;
                }
            }
            if (!any_cold) continue;
            shard_lo[sh]  = first_b / n_shards;
            shard_cnt[sh] = cnt;
            const size_t bytes = (size_t) cnt * block_disk_stride;
            const int rc = posix_memalign((void **) &shard_bufs[sh], 4096, bytes);
            GGML_ASSERT(rc == 0 && shard_bufs[sh] != nullptr);
            active_shards.push_back(sh);
        }
        if (!active_shards.empty()) {
            run_parallel(active_shards.size(), [&](size_t /*tid*/, size_t idx, uint8_t * /*io_buf*/) {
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
        const int32_t s = ls.block_to_slot[b];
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
        } else if (ls.cold_valid[b]) {
            if (!fds.empty()) {
                const uint32_t sh = (uint32_t) b % n_shards;
                const uint32_t local_idx = ((uint32_t) b / n_shards) - shard_lo[sh];
                const uint8_t * blk = shard_bufs[sh] + (size_t) local_idx * block_disk_stride;
                const uint8_t * src = blk + (is_v ? block_k_bytes : 0) + (size_t) r * row_bytes;
                memcpy(out, src, row_bytes);
            } else {
                const uint8_t * base = is_v ? ls.ram_v : ls.ram_k;
                memcpy(out, base + (size_t) c * row_bytes, row_bytes);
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

    if (fds.empty()) {
        // Tier B Host RAM: direct contiguous write + keep resident slab coherent
        uint8_t * base = is_v ? ls.ram_v : ls.ram_k;
        memcpy(base + (size_t) cell_from * row_bytes, src, (size_t) (cell_to - cell_from) * row_bytes);
        const uint32_t b0 = cell_from / BLOCK_CELLS;
        const uint32_t b1 = (cell_to + BLOCK_CELLS - 1) / BLOCK_CELLS;
        for (uint32_t b = b0; b < b1; ++b) {
            ls.cold_valid[b] = 1;
            const int32_t s = ls.block_to_slot[b];
            if (s >= 0) {
                const size_t off = (size_t) s * (is_v ? block_v_bytes : block_k_bytes);
                const size_t len = is_v ? block_v_bytes : block_k_bytes;
                if (!is_v) {
                    if (ls.k_base) memcpy(ls.k_base + off, ls.ram_k + (size_t) b * block_k_bytes, len);
                    else ggml_backend_tensor_set(ls.k_slab, ls.ram_k + (size_t) b * block_k_bytes, off, len);
                } else {
                    if (ls.v_base) memcpy(ls.v_base + off, ls.ram_v + (size_t) b * block_v_bytes, len);
                    else ggml_backend_tensor_set(ls.v_slab, ls.ram_v + (size_t) b * block_v_bytes, off, len);
                }
            }
        }
        return;
    }

    // Tier C sharded F_NOCACHE NVMe: parallel contiguous 4K-aligned bulk pread/pwrite across all active shards!
    const uint32_t b0 = cell_from / BLOCK_CELLS;
    const uint32_t b1 = (cell_to + BLOCK_CELLS - 1) / BLOCK_CELLS;
    std::vector<uint32_t> active_shards;
    active_shards.reserve(n_shards);
    for (uint32_t sh = 0; sh < n_shards; ++sh) {
        const uint32_t rem = b0 % n_shards;
        const uint32_t first_b = b0 + ((sh + n_shards - rem) % n_shards);
        if (first_b < b1) {
            active_shards.push_back(sh);
        }
    }

    run_parallel(active_shards.size(), [&](size_t /*tid*/, size_t idx, uint8_t * /*io_buf*/) {
        const uint32_t sh = active_shards[idx];
        const uint32_t rem = b0 % n_shards;
        const uint32_t first_b = b0 + ((sh + n_shards - rem) % n_shards);
        const uint32_t cnt = (b1 - 1u - first_b) / n_shards + 1u;
        const uint32_t local_lo = first_b / n_shards;
        const size_t bulk_bytes = (size_t) cnt * block_disk_stride;
        const off_t disk_off = ((off_t) ikv * (off_t) blocks_per_shard + (off_t) local_lo) * (off_t) block_disk_stride;

        uint8_t * bulk_buf = nullptr;
        const int rc = posix_memalign((void **) &bulk_buf, 4096, bulk_bytes);
        GGML_ASSERT(rc == 0 && bulk_buf != nullptr);

        bool any_valid = false;
        for (uint32_t k = 0; k < cnt; ++k) {
            if (ls.cold_valid[first_b + k * n_shards]) {
                any_valid = true;
                break;
            }
        }
        if (any_valid) {
            const bool ok = pread_all(fds[sh], bulk_buf, bulk_bytes, disk_off);
            GGML_ASSERT(ok);
            for (uint32_t k = 0; k < cnt; ++k) {
                if (!ls.cold_valid[first_b + k * n_shards]) {
                    memset(bulk_buf + (size_t) k * block_disk_stride, 0, block_disk_stride);
                }
            }
        } else {
            memset(bulk_buf, 0, bulk_bytes);
        }

        for (uint32_t k = 0; k < cnt; ++k) {
            const uint32_t b = first_b + k * n_shards;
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

    for (uint32_t b = b0; b < b1; ++b) {
        ls.cold_valid[b] = 1;
        const int32_t s = ls.block_to_slot[b];
        if (s >= 0) {
            ls.block_to_slot[b] = -1;
            ls.slot_to_block[s] = -1;
            ls.slab_dirty[s] = 0;
        }
    }
}

void llama_qsa_cold_kv::run_parallel(
        size_t count,
        const std::function<void(size_t tid, size_t idx, uint8_t * io_buf)> & fn) {
    if (count == 0) {
        return;
    }
    if (count < 8) {
        // Inline for very small miss counts (avoids condvar wakeup latency at high LRU hit rates)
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
        pool_active_done = 0;
        ++pool_epoch;
    }
    pool_cv.notify_all();
    {
        std::unique_lock<std::mutex> lk(pool_mtx);
        pool_done_cv.wait(lk, [&]() { return pool_active_done == N_WORKERS; });
    }
}

void llama_qsa_cold_kv::launch_async_fetch(uint32_t target_ikv) {
    if (async_blocks.empty()) {
        return;
    }
    async_ikv = target_ikv;
    async_fn = [this](size_t /*tid*/, size_t i, uint8_t * io_buf) {
        io_fetch_one(async_ikv, async_blocks[i], async_slots[i], io_buf);
    };
    {
        std::lock_guard<std::mutex> lk(pool_mtx);
        pool_fn          = &async_fn;
        pool_count       = async_blocks.size();
        pool_next.store(0, std::memory_order_relaxed);
        pool_active_done = 0;
        async_in_flight  = true;
        ++pool_epoch;
    }
    pool_cv.notify_all();
}

void llama_qsa_cold_kv::wait_async() {
    if (!async_in_flight) {
        return;
    }
    const auto tw0 = stats_enabled ? std::chrono::high_resolution_clock::now() : std::chrono::high_resolution_clock::time_point{};
    {
        std::unique_lock<std::mutex> lk(pool_mtx);
        pool_done_cv.wait(lk, [&]() { return pool_active_done == N_WORKERS; });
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

    if (!fds.empty()) {
        if (ls.k_base && ls.v_base) {
            memcpy(io_buf,                 ls.k_base + k_off, block_k_bytes);
            memcpy(io_buf + block_k_bytes, ls.v_base + v_off, block_v_bytes);
        } else {
            ggml_backend_tensor_get(ls.k_slab, io_buf,                 k_off, block_k_bytes);
            ggml_backend_tensor_get(ls.v_slab, io_buf + block_k_bytes, v_off, block_v_bytes);
        }
        const uint32_t sh = (uint32_t) block_id % n_shards;
        const uint32_t local_b = (uint32_t) block_id / n_shards;
        const off_t disk_off = ((off_t) ikv * (off_t) blocks_per_shard + (off_t) local_b) * (off_t) block_disk_stride;
        const ssize_t nw = pwrite(fds[sh], io_buf, block_disk_stride, disk_off);
        GGML_ASSERT(nw == (ssize_t) block_disk_stride);
    } else {
        uint8_t * dst_k = ls.ram_k + (size_t) block_id * block_k_bytes;
        uint8_t * dst_v = ls.ram_v + (size_t) block_id * block_v_bytes;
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

    if (!fds.empty()) {
        const uint32_t sh = (uint32_t) block_id % n_shards;
        const uint32_t local_b = (uint32_t) block_id / n_shards;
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
    } else {
        const uint8_t * src_k = ls.ram_k + (size_t) block_id * block_k_bytes;
        const uint8_t * src_v = ls.ram_v + (size_t) block_id * block_v_bytes;
        if (ls.k_base && ls.v_base) {
            memcpy(ls.k_base + k_off, src_k, block_k_bytes);
            memcpy(ls.v_base + v_off, src_v, block_v_bytes);
        } else {
            ggml_backend_tensor_set(ls.k_slab, src_k, k_off, block_k_bytes);
            ggml_backend_tensor_set(ls.v_slab, src_v, v_off, block_v_bytes);
        }
    }
}

void llama_qsa_cold_kv::io_flush_batch(uint32_t ikv, const std::vector<std::pair<int32_t, int32_t>> & jobs) {
    if (jobs.empty()) {
        return;
    }
    run_parallel(jobs.size(), [&](size_t /*tid*/, size_t i, uint8_t * io_buf) {
        io_flush_one(ikv, jobs[i].first, jobs[i].second, io_buf);
    });
}

void llama_qsa_cold_kv::io_fetch_batch(uint32_t ikv, const std::vector<int32_t> & blocks, const std::vector<int32_t> & slots) {
    if (blocks.empty()) {
        return;
    }
    run_parallel(blocks.size(), [&](size_t /*tid*/, size_t i, uint8_t * io_buf) {
        io_fetch_one(ikv, blocks[i], slots[i], io_buf);
    });
}

void llama_qsa_cold_kv::step(
        uint32_t             ikv,
        const ggml_tensor *  sel_rows,
        const ggml_tensor *  k_cur,
        const ggml_tensor *  v_cur,
        const ggml_tensor *  k_idxs,
        ggml_tensor *        dst_slab_rows) {
    const auto t0 = stats_enabled ? std::chrono::high_resolution_clock::now() : std::chrono::high_resolution_clock::time_point{};

    // Drain any background GDN-overlapped prefetch targeting this layer before reading/mutating slabs
    wait_async();

    GGML_ASSERT(ikv < n_layers);
    auto & ls = layers[ikv];
    GGML_ASSERT(ls.k_slab != nullptr && ls.v_slab != nullptr);

    // Refresh direct host pointers if not yet resolved (buffers are allocated after constructor)
    if (!ls.k_base && ls.k_slab->buffer && ggml_backend_buffer_get_base(ls.k_slab->buffer) != nullptr) {
        ls.k_base = (uint8_t *) ls.k_slab->data;
        ls.v_base = (uint8_t *) ls.v_slab->data;
    }

    const uint64_t cur_pin = ++ls.pin_gen;
    if (cur_pin == 0) {
        std::fill(ls.slot_pin_gen.begin(), ls.slot_pin_gen.end(), 0);
        ls.pin_gen = 1;
    }
    const uint64_t cur_seen = ++ls.seen_gen;
    if (cur_seen == 0) {
        std::fill(ls.block_seen_gen.begin(), ls.block_seen_gen.end(), 0);
        ls.seen_gen = 1;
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
    ls.hit_blocks.clear();
    ls.flush_jobs.clear();

    // Pass 1: Identify & pin ALL blocks touched by new writes (k_idxs) and attention reads (sel_rows)
    // First pin all blocks that are ALREADY resident in the GPU slab so none can be evicted during this step!
    std::vector<int32_t> write_missing;
    write_missing.reserve(n_tokens);

    for (int64_t t = 0; t < n_tokens; ++t) {
        const int64_t cell = idxs_ptr[t];
        GGML_ASSERT(cell >= 0 && cell < (int64_t) kv_size);
        const int32_t b = (int32_t) (cell / BLOCK_CELLS);
        if (ls.block_seen_gen[b] == cur_seen) {
            continue;
        }
        ls.block_seen_gen[b] = cur_seen;
        const int32_t s = ls.block_to_slot[b];
        if (s >= 0) {
            ls.slot_pin_gen[s] = cur_pin;
            ls.lru_touch(s);
        } else {
            write_missing.push_back(b);
        }
    }

    std::vector<int32_t> read_missing;
    read_missing.reserve(512);
    uint64_t step_hits = 0;

    for (int64_t i = 0; i < n_sel; ++i) {
        const int32_t cell = sel_ptr[i];
        if (cell < 0) {
            continue;
        }
        GGML_ASSERT(cell < (int32_t) kv_size);
        const int32_t b = cell / (int32_t) BLOCK_CELLS;
        if (ls.block_seen_gen[b] == cur_seen) {
            continue;
        }
        ls.block_seen_gen[b] = cur_seen;
        const int32_t s = ls.block_to_slot[b];
        if (s >= 0) {
            ls.slot_pin_gen[s] = cur_pin;
            ls.lru_touch(s);
            if (ls.slot_prefetched[s]) {
                ls.slot_prefetched[s] = 0;
                ++stat_prefetch_hits;
            }
            ls.hit_blocks.push_back(b);
            ++step_hits;
        } else {
            read_missing.push_back(b);
        }
    }

    // Helper to allocate a slab slot for block b (evicting an unpinned LRU victim if needed)
    auto alloc_slot = [&](int32_t b, bool need_cold_read) {
        const int32_t s = ls.lru_pick_victim(cur_pin);
        if (s < 0) {
            LLAMA_LOG_ERROR("%s: GPU slab (%u cells / %u blocks) too small for unique blocks in this ubatch! Increase LLAMA_QSA_COLD_KV or reduce -ub.\n",
                    __func__, slab_size, n_slab_blocks);
            GGML_ABORT("llama_qsa_cold_kv: slab capacity exceeded in single ubatch");
        }
        const int32_t old_b = ls.slot_to_block[s];
        if (old_b >= 0) {
            if (ls.slab_dirty[s]) {
                ls.flush_jobs.emplace_back(old_b, s);
                ls.cold_valid[old_b] = 1;
                ls.slab_dirty[s] = 0;
            }
            ls.block_to_slot[old_b] = -1;
        }
        ls.slot_to_block[s]   = b;
        ls.block_to_slot[b]   = s;
        ls.slot_pin_gen[s]    = cur_pin;
        ls.slot_prefetched[s] = 0;
        ls.lru_touch(s);
        if (need_cold_read && ls.cold_valid[b]) {
            ls.miss_blocks.push_back(b);
            ls.miss_slots.push_back(s);
        }
    };

    // Allocate slots for new write blocks (read-before-modify only if block was previously flushed cold)
    for (int32_t b : write_missing) {
        alloc_slot(b, /*need_cold_read=*/true);
    }
    // Allocate slots for missed read blocks (always fetched from cold store)
    for (int32_t b : read_missing) {
        alloc_slot(b, /*need_cold_read=*/true);
    }

    // Pass 2: Execute batched cold flushes FIRST, then batched cold fetches (parallel across 6 P-cores)
    io_flush_batch(ikv, ls.flush_jobs);
    io_fetch_batch(ikv, ls.miss_blocks, ls.miss_slots);

    // Pass 3: Write new (k_cur, v_cur) tokens directly into their pinned GPU slab slots & mark dirty
    uint8_t row_tmp_k[4096];
    uint8_t row_tmp_v[4096];
    GGML_ASSERT(k_row_bytes <= sizeof(row_tmp_k) && v_row_bytes <= sizeof(row_tmp_v));

    for (int64_t t = 0; t < n_tokens; ++t) {
        const int64_t cell = idxs_ptr[t];
        const int32_t b    = (int32_t) (cell / BLOCK_CELLS);
        const int32_t r    = (int32_t) (cell % BLOCK_CELLS);
        const int32_t s    = ls.block_to_slot[b];
        GGML_ASSERT(s >= 0);

        const int64_t slab_cell = (int64_t) s * BLOCK_CELLS + r;
        const float * pk_f32 = (const float *) ((const uint8_t *) k_cur->data + (size_t) t * k_cur->nb[2]);
        const float * pv_f32 = (const float *) ((const uint8_t *) v_cur->data + (size_t) t * v_cur->nb[2]);

        if (ls.k_base && ls.v_base) {
            convert_f32_row(type_k, pk_f32, ls.k_base + (size_t) slab_cell * k_row_bytes, n_embd_k_gqa);
            convert_f32_row(type_v, pv_f32, ls.v_base + (size_t) slab_cell * v_row_bytes, n_embd_v_gqa);
        } else {
            convert_f32_row(type_k, pk_f32, row_tmp_k, n_embd_k_gqa);
            convert_f32_row(type_v, pv_f32, row_tmp_v, n_embd_v_gqa);
            ggml_backend_tensor_set(ls.k_slab, row_tmp_k, (size_t) slab_cell * k_row_bytes, k_row_bytes);
            ggml_backend_tensor_set(ls.v_slab, row_tmp_v, (size_t) slab_cell * v_row_bytes, v_row_bytes);
        }
        ls.slab_dirty[s] = 1;
    }

    // Pass 4: Remap sel_rows global cell IDs -> GPU slab cell IDs [0 .. slab_size - 1]
    for (int64_t i = 0; i < n_sel; ++i) {
        const int32_t cell = sel_ptr[i];
        if (cell < 0) {
            dst_ptr[i] = -1;
        } else {
            const int32_t b = cell / (int32_t) BLOCK_CELLS;
            const int32_t r = cell % (int32_t) BLOCK_CELLS;
            const int32_t s = ls.block_to_slot[b];
            GGML_ASSERT(s >= 0);
            dst_ptr[i] = s * (int32_t) BLOCK_CELLS + r;
        }
    }

    // Pass 5 (Patch 0024): Launch non-blocking background cold-KV prefetch for the NEXT QSA layer
    // overlapped behind Metal's FLASH_ATTN + 3 GDN layers (~6.5 ms GPU compute window!).
    // Uses only clean LRU-tail victims (zero flushes) and leaves them at LRU tail until actually hit.
    if (prefetch_max > 0 && n_layers > 1 && n_slab_blocks >= 2048) {
        const uint32_t next_ikv = (ikv + 1u) % n_layers;
        auto & nls = layers[next_ikv];
        if (!nls.k_base && nls.k_slab && nls.k_slab->buffer && ggml_backend_buffer_get_base(nls.k_slab->buffer) != nullptr) {
            nls.k_base = (uint8_t *) nls.k_slab->data;
            nls.v_base = (uint8_t *) nls.v_slab->data;
        }
        if (nls.k_slab != nullptr && nls.v_slab != nullptr) {
            async_blocks.clear();
            async_slots.clear();

            const uint64_t pf_pin = ++nls.pin_gen;
            if (pf_pin == 0) {
                std::fill(nls.slot_pin_gen.begin(), nls.slot_pin_gen.end(), 0);
                nls.pin_gen = 1;
            }
            int32_t scan_s = nls.lru_tail;
            uint32_t scan_steps = 0;

            auto try_prefetch = [&](int32_t b) -> bool {
                if (async_blocks.size() >= prefetch_max) {
                    return false;
                }
                if (b < 0 || (uint32_t) b >= n_cold_blocks || !nls.cold_valid[b] || nls.block_to_slot[b] >= 0) {
                    return true;
                }
                // Advance from LRU tail to find a clean, unpinned victim (max 512 steps)
                while (scan_s >= 0 && scan_steps < 512) {
                    ++scan_steps;
                    if (nls.slot_pin_gen[scan_s] != pf_pin && !nls.slab_dirty[scan_s]) {
                        break;
                    }
                    scan_s = nls.prev[scan_s];
                }
                if (scan_s < 0 || scan_steps >= 512) {
                    return false;
                }
                const int32_t s = scan_s;
                scan_s = nls.prev[scan_s];

                const int32_t old_b = nls.slot_to_block[s];
                if (old_b >= 0) {
                    nls.block_to_slot[old_b] = -1;
                }
                nls.slot_to_block[s]   = b;
                nls.block_to_slot[b]   = s;
                nls.slab_dirty[s]      = 0;
                nls.slot_prefetched[s] = 1;
                nls.slot_pin_gen[s]    = pf_pin;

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
        stat_steps   += 1;
        stat_hits    += step_hits;
        stat_misses  += read_missing.size();
        stat_flushes += ls.flush_jobs.size();
        stat_us_total += std::chrono::duration<double, std::micro>(t1 - t0).count();
    }
}

void llama_qsa_cold_kv::custom_step_cb(ggml_tensor * dst, int ith, int /*nth*/, void * userdata) {
    if (ith != 0) {
        return;
    }
    const auto * ud = (const step_userdata *) userdata;
    ud->self->step(ud->ikv, dst->src[0], dst->src[1], dst->src[2], dst->src[3], dst);
}

ggml_tensor * llama_qsa_cold_kv::build_step_node(
        ggml_context * ctx,
        uint32_t       ikv,
        ggml_tensor *  sel_rows,
        ggml_tensor *  k_cur,
        ggml_tensor *  v_cur,
        ggml_tensor *  k_idxs) {
    GGML_ASSERT(ikv < n_layers);
    ggml_tensor * srcs[4] = { sel_rows, k_cur, v_cur, k_idxs };
    return ggml_custom_4d(
            ctx,
            GGML_TYPE_I32,
            sel_rows->ne[0], sel_rows->ne[1], sel_rows->ne[2], sel_rows->ne[3],
            srcs, 4,
            custom_step_cb,
            1,
            &userdatas[ikv]);
}

void llama_qsa_cold_kv::log_stats() const {
    if (!stats_enabled || stat_steps == 0) {
        return;
    }
    const uint64_t total_lookups = stat_hits + stat_misses;
    const double hit_pct = total_lookups > 0 ? 100.0 * (double) stat_hits / (double) total_lookups : 100.0;
    const double pf_pct  = stat_prefetch_issued > 0 ? 100.0 * (double) stat_prefetch_hits / (double) stat_prefetch_issued : 0.0;
    fprintf(stderr, "[qsa-cold] %s (slab=%u cells, shards=%u, pf_max=%u): steps=%llu, hits=%llu, misses=%llu (%.2f%% hit), flushes=%llu, pf=%llu/%llu (%.1f%% useful, wait=%.2f ms/10L), avg=%.1f us/L (%.2f ms/10L)\n",
            !fds.empty() ? "F_NOCACHE NVMe" : "Host RAM",
            slab_size,
            !fds.empty() ? n_shards : 0u,
            prefetch_max,
            (unsigned long long) stat_steps,
            (unsigned long long) stat_hits,
            (unsigned long long) stat_misses,
            hit_pct,
            (unsigned long long) stat_flushes,
            (unsigned long long) stat_prefetch_hits,
            (unsigned long long) stat_prefetch_issued,
            pf_pct,
            (stat_prefetch_wait_us / (double) stat_steps) * 10.0 / 1000.0,
            stat_us_total / (double) stat_steps,
            (stat_us_total / (double) stat_steps) * 10.0 / 1000.0);
}
