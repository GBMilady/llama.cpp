#include "batch-copy.cuh"
#include "common-context.cuh"
#include "common-math.cuh"
#include "ggml-cpp.h"

#include <algorithm>
#include <climits>
#include <mutex>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
struct ggml_cuda_batch_copy_descriptor {
    const unsigned char * src;
    unsigned char * dst;
    size_t size;
};

static __global__ void ggml_cuda_batch_copy_kernel(const ggml_cuda_batch_copy_descriptor * copies, size_t count) {
    // Blocks along y cooperate on each descriptor.
    const size_t index = blockIdx.x;
    if (index >= count) {
        return;
    }
    const size_t first = (size_t) blockIdx.y * blockDim.x + threadIdx.x;
    const size_t stride = (size_t) gridDim.y * blockDim.x;
    const auto copy = copies[index];
    // Use 16-, 8-, 4-, or 2-byte copies when both pointers meet that alignment; threads copy separate chunks.
    const uintptr_t alignment = (uintptr_t) copy.src | (uintptr_t) copy.dst;
    size_t tail = 0;
    if (alignment % 16 == 0) {
        for (size_t i = first; i < copy.size / 16; i += stride) {
            ggml_cuda_memcpy_1<16>(copy.dst + 16*i, copy.src + 16*i);
        }
        tail = copy.size / 16 * 16;
    } else if (alignment % 8 == 0) {
        for (size_t i = first; i < copy.size / 8; i += stride) {
            ggml_cuda_memcpy_1<8>(copy.dst + 8*i, copy.src + 8*i);
        }
        tail = copy.size / 8 * 8;
    } else if (alignment % 4 == 0) {
        for (size_t i = first; i < copy.size / 4; i += stride) {
            ggml_cuda_memcpy_1<4>(copy.dst + 4*i, copy.src + 4*i);
        }
        tail = copy.size / 4 * 4;
    } else if (alignment % 2 == 0) {
        for (size_t i = first; i < copy.size / 2; i += stride) {
            ggml_cuda_memcpy_1<2>(copy.dst + 2*i, copy.src + 2*i);
        }
        tail = copy.size / 2 * 2;
    }
    // Copy trailing bytes, or the entire range when no wider alignment is available.
    for (size_t i = tail + first; i < copy.size; i += stride) {
        ggml_cuda_memcpy_1<1>(copy.dst + i, copy.src + i);
    }
}

struct ggml_cuda_batch_copy_mapping {
    void * host = nullptr;
    unsigned char * device = nullptr;
    bool owns_register = false;

    ggml_cuda_batch_copy_mapping(void * host_in, size_t size, bool need_device_ptr) {
        // Fast path: if caller already passed CUDA-pinned memory (e.g., ggml_backend_dev_host_buffer_type),
        // skip cudaHostRegister/Unregister AND skip cudaHostGetDevicePointer when HBM staging doesn't need UVA (Patch 0034)!
        cudaPointerAttributes attr{};
        if (cudaPointerGetAttributes(&attr, host_in) == cudaSuccess && attr.type == cudaMemoryTypeHost) {
            this->host = host_in;
            this->owns_register = false;
            if (need_device_ptr) {
                if (cudaHostGetDevicePointer((void **) &device, host_in, 0) != cudaSuccess) {
                    (void) cudaGetLastError();
                    device = nullptr;
                }
            }
            return;
        }
        (void) cudaGetLastError();

        const cudaError_t err = cudaHostRegister(host_in, size, cudaHostRegisterMapped | cudaHostRegisterPortable);
        if (err != cudaSuccess) {
            (void) cudaGetLastError();
            GGML_LOG_DEBUG("%s: failed to register %.2f MiB of pinned memory: %s\n", __func__,
                           size / 1024.0 / 1024.0, cudaGetErrorString(err));
            return;
        }
        this->host = host_in;
        this->owns_register = true;
        if (need_device_ptr) {
            if (cudaHostGetDevicePointer((void **) &device, host_in, 0) != cudaSuccess) {
                (void) cudaGetLastError();
                device = nullptr;
                return;
            }
        }
    }

    ggml_cuda_batch_copy_mapping(const ggml_cuda_batch_copy_mapping &) = delete;
    ggml_cuda_batch_copy_mapping & operator=(const ggml_cuda_batch_copy_mapping &) = delete;

    ~ggml_cuda_batch_copy_mapping() {
        if (host && owns_register) {
            // Release only the registration acquired by this object.
            CUDA_CHECK(cudaHostUnregister(host));
        }
    }
};

struct ggml_cuda_batch_copy_desc_cache {
    std::mutex mtx;
    struct entry {
        size_t cap_bytes = 0;
        ggml_backend_buffer_ptr dev_buf;
        ggml_backend_buffer_ptr host_buf;
        size_t stage_cap_bytes = 0;
        ggml_backend_buffer_ptr stage_dev_buf;
    };
    entry devices[GGML_CUDA_MAX_DEVICES];
};

static ggml_cuda_batch_copy_desc_cache & ggml_cuda_batch_desc_cache() {
    static ggml_cuda_batch_copy_desc_cache cache;
    return cache;
}
#endif

static bool ggml_cuda_copy_tensor_n(int device, cudaMemcpyKind direction,
        const ggml_tensor * const * tensors, const void * const * data, const size_t * offsets,
        const size_t * sizes, size_t n_tensors) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED(device);
    GGML_UNUSED(direction);
    GGML_UNUSED(tensors);
    GGML_UNUSED(data);
    GGML_UNUSED(offsets);
    GGML_UNUSED(sizes);
    GGML_UNUSED(n_tensors);
    return false;
#else
    const bool to_host = direction == cudaMemcpyDeviceToHost;
    // Provisional dispatch values based on experiments.
    constexpr size_t min_batch_reads = 8;
    constexpr size_t max_kernel_read_bytes = 128 * 1024;
    constexpr size_t max_stage_bytes = 32 * 1024 * 1024;
    // Collect destination ranges; repeated sources are allowed.
    thread_local std::vector<std::pair<uintptr_t, uintptr_t>> ranges;
    ranges.clear();
    if (ranges.capacity() < n_tensors) {
        ranges.reserve(n_tensors);
    }
    size_t payload_bytes = 0;
    uintptr_t begin = UINTPTR_MAX;
    uintptr_t end = 0;
    // Number of non-empty reads whose size is at most max_kernel_read_bytes.
    size_t n_reads_small = 0;
    for (size_t i = 0; i < n_tensors; ++i) {
        if (sizes[i] == 0) {
            continue;
        }
        const uintptr_t address = (uintptr_t) data[i];
        GGML_ASSERT(address <= UINTPTR_MAX - sizes[i]);
        GGML_ASSERT(payload_bytes <= SIZE_MAX - sizes[i]);
        payload_bytes += sizes[i];
        n_reads_small += sizes[i] <= max_kernel_read_bytes;
        begin = std::min(begin, address);
        end = std::max(end, address + sizes[i]);
        const uintptr_t destination = to_host ? address : (uintptr_t) tensors[i]->data + offsets[i];
        GGML_ASSERT(destination <= UINTPTR_MAX - sizes[i]);
        ranges.emplace_back(destination, destination + sizes[i]);
    }
    if (ranges.empty()) {
        return true;
    }
    // Total number of non-empty reads.
    const size_t n_reads = ranges.size();
    if (n_reads > SIZE_MAX / sizeof(ggml_cuda_batch_copy_descriptor) || n_reads > INT_MAX) {
        return false;
    }
    if (n_reads < 2 || (n_reads < min_batch_reads && n_reads_small == n_reads)) {
        return false;
    }
    std::sort(ranges.begin(), ranges.end());
    for (size_t i = 1; i < ranges.size(); ++i) {
        // Preserve the ordered copy path when destinations overlap.
        if (ranges[i].first < ranges[i - 1].second) {
            return false;
        }
    }
    // Limit gaps in the CPU span without underflow when sources overlap.
    if (end - begin > payload_bytes && end - begin - payload_bytes > payload_bytes) {
        return false;
    }
    // Prefer 2-stage Hardware DMA Copy Engine (cudaMemcpyAsync @ ~25 GB/s PCIe Gen4) + HBM2e scatter (~1.5 TB/s)
    // over SM zero-copy PCIe reads (~2.4 GB/s) whenever the contiguous pinned span fits in the cached HBM2e staging buffer!
    const size_t span_bytes = end - begin;
    static const bool use_hbm_stage_env = []() {
        const char * env = getenv("LLAMA_CUDA_BATCH_HBM_STAGE");
        return !env || env[0] == '\0' || atoi(env) != 0;
    }();
    const bool can_hbm_stage = use_hbm_stage_env &&
                               span_bytes > 0 && span_bytes <= max_stage_bytes &&
                               n_reads_small == n_reads && n_reads >= min_batch_reads &&
                               (!to_host || span_bytes == payload_bytes);
    // Register/verify the CPU span (skipping cudaHostGetDevicePointer when HBM staging doesn't need UVA).
    ggml_cuda_batch_copy_mapping mapping((void *) begin, span_bytes, /*need_device_ptr=*/!can_hbm_stage);
    if (!mapping.host) {
        return false;
    }

    // Reads selected for the kernel; zero means all reads use individual cudaMemcpyAsync.
    size_t n_reads_kernel = (can_hbm_stage || (mapping.device && n_reads_small >= 128)) ? n_reads_small : 0;
    // Reuse cached per-device descriptor + HBM staging buffers across calls (zero cudaMalloc/cudaHostAlloc churn!).
    constexpr size_t max_batch_descriptors = 128 * 1024;
    const size_t bytes = std::min(n_reads_kernel, max_batch_descriptors) * sizeof(ggml_cuda_batch_copy_descriptor);
    auto & desc_cache = ggml_cuda_batch_desc_cache();
    std::unique_lock<std::mutex> desc_lock(desc_cache.mtx, std::defer_lock);
    ggml_cuda_batch_copy_descriptor * copies = nullptr;
    ggml_cuda_batch_copy_descriptor * device_copies = nullptr;
    unsigned char * stage_dev = nullptr;
    if (n_reads_kernel && device >= 0 && device < GGML_CUDA_MAX_DEVICES) {
        desc_lock.lock();
        auto & ent = desc_cache.devices[device];
        if (ent.cap_bytes < bytes) {
            const size_t alloc_bytes = std::max<size_t>(bytes, 4096 * sizeof(ggml_cuda_batch_copy_descriptor));
            const auto host_type = ggml_backend_cuda_host_buffer_type();
            ggml_backend_buffer_ptr new_dev(ggml_backend_buft_alloc_buffer(ggml_backend_cuda_buffer_type(device), alloc_bytes));
            ggml_backend_buffer_ptr new_host(ggml_backend_buft_alloc_buffer(host_type, alloc_bytes));
            if (new_dev && new_host && ggml_backend_buffer_get_type(new_host.get()) == host_type) {
                ent.dev_buf   = std::move(new_dev);
                ent.host_buf  = std::move(new_host);
                ent.cap_bytes = alloc_bytes;
            }
        }
        if (can_hbm_stage && ent.stage_cap_bytes < span_bytes) {
            const size_t alloc_stage = std::max<size_t>(span_bytes, 4 * 1024 * 1024);
            ggml_backend_buffer_ptr new_stage(ggml_backend_buft_alloc_buffer(ggml_backend_cuda_buffer_type(device), alloc_stage));
            if (new_stage) {
                ent.stage_dev_buf   = std::move(new_stage);
                ent.stage_cap_bytes = alloc_stage;
            }
        }
        if (ent.cap_bytes >= bytes && ent.dev_buf && ent.host_buf) {
            copies        = static_cast<ggml_cuda_batch_copy_descriptor *>(ggml_backend_buffer_get_base(ent.host_buf.get()));
            device_copies = static_cast<ggml_cuda_batch_copy_descriptor *>(ggml_backend_buffer_get_base(ent.dev_buf.get()));
            if (can_hbm_stage && ent.stage_cap_bytes >= span_bytes && ent.stage_dev_buf) {
                stage_dev = static_cast<unsigned char *>(ggml_backend_buffer_get_base(ent.stage_dev_buf.get()));
            } else if (!mapping.device || n_reads_small < 128) {
                n_reads_kernel = 0;
            }
        } else {
            n_reads_kernel = 0;
        }
    } else {
        n_reads_kernel = 0;
    }
    if (n_reads_kernel) {
        if (stage_dev && !to_host) {
            // Stage 1 (H2D): Single hardware DMA Copy Engine transfer at full PCIe Gen4/5 speed (~24-26 GB/s)!
            CUDA_CHECK(cudaMemcpyAsync(stage_dev, (const void *) begin, span_bytes, cudaMemcpyHostToDevice, cudaStreamPerThread));
        }
        unsigned char * base_src_or_dst = stage_dev ? stage_dev : mapping.device;
        const int threads = 256;
        const size_t nsm = ggml_cuda_info().devices[device].nsm;
        size_t i = 0;
        for (size_t first = 0; first < n_reads_kernel; first += max_batch_descriptors) {
            const size_t n_batch = std::min(n_reads_kernel - first, max_batch_descriptors);
            size_t count = 0;
            for (; i < n_tensors && count < n_batch; ++i) {
                if (sizes[i] == 0 || sizes[i] > max_kernel_read_bytes) {
                    continue;
                }
                auto * staged = base_src_or_dst + ((uintptr_t) data[i] - begin);
                auto * tensor = (unsigned char *) tensors[i]->data + offsets[i];
                copies[count++] = {to_host ? tensor : staged, to_host ? staged : tensor, sizes[i]};
            }
            const size_t blocks_per_copy = std::min<size_t>(UINT16_MAX, std::max<size_t>(1, (nsm + n_batch - 1) / n_batch));
            const dim3 blocks((unsigned int) n_batch, (unsigned int) blocks_per_copy);
            // Stream ordering keeps each kernel ahead of the next descriptor overwrite.
            CUDA_CHECK(cudaMemcpyAsync(device_copies, copies, n_batch * sizeof(copies[0]), cudaMemcpyHostToDevice, cudaStreamPerThread));
            ggml_cuda_batch_copy_kernel<<<blocks, threads, 0, cudaStreamPerThread>>>(device_copies, n_batch);
            CUDA_CHECK(cudaGetLastError());
            if (first + n_batch < n_reads_kernel) {
                // Wait before refilling the pinned host descriptor buffer.
                CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
            }
        }
        if (stage_dev && to_host) {
            // Stage 2 (D2H): Single hardware DMA Copy Engine transfer back to pinned host buffer!
            CUDA_CHECK(cudaMemcpyAsync((void *) begin, stage_dev, span_bytes, cudaMemcpyDeviceToHost, cudaStreamPerThread));
        }
    }
    // Keep the CPU span pinned for DMA too; overlapping destinations already declined above.
    for (size_t i = 0; i < n_tensors; ++i) {
        if (sizes[i] && (!n_reads_kernel || sizes[i] > max_kernel_read_bytes)) {
            void * host = const_cast<void *>(data[i]);
            void * tensor = (char *) tensors[i]->data + offsets[i];
            CUDA_CHECK(cudaMemcpyAsync(to_host ? host : tensor, to_host ? tensor : host, sizes[i], direction, cudaStreamPerThread));
        }
    }
    // Wait for transfers before releasing the CPU mapping and descriptor buffers.
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
    return true;
#endif
}

bool ggml_cuda_get_tensor_n(int device,
        const ggml_tensor * const * tensors, void * const * data, const size_t * offsets,
        const size_t * sizes, size_t n_tensors) {
    return ggml_cuda_copy_tensor_n(device, cudaMemcpyDeviceToHost, tensors, data, offsets, sizes, n_tensors);
}

bool ggml_cuda_set_tensor_n(int device,
        ggml_tensor * const * tensors, const void * const * data, const size_t * offsets,
        const size_t * sizes, size_t n_tensors) {
    return ggml_cuda_copy_tensor_n(device, cudaMemcpyHostToDevice, tensors, data, offsets, sizes, n_tensors);
}
