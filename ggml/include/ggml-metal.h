// Note: this description is outdated
//
// An interface allowing to compute ggml_cgraph with Metal
//
// This is a fully functional interface that extends ggml with GPU support for Apple devices.
// A similar interface can be created for other GPU backends (e.g. Vulkan, CUDA, etc.)
//
// How it works?
//
// As long as your program can create and evaluate a ggml_cgraph on the CPU, you can use this
// interface to evaluate the same graph on the GPU. Instead of using ggml_graph_compute(), you
// use ggml_metal_graph_compute() (or ggml_vulkan_graph_compute(), etc.)
//
// You only need to make sure that all memory buffers that you used during the graph creation
// are mapped to the device memory with the ggml_metal_add_buffer() function. This mapping is
// used during the graph evaluation to determine the arguments of the compute kernels.
//
// Synchronization between device and host memory (for example for input and output tensors)
// is done with the ggml_metal_set_tensor() and ggml_metal_get_tensor() functions.
//

#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#include <stddef.h>
#include <stdbool.h>

struct ggml_tensor;
struct ggml_cgraph;

#ifdef __cplusplus
extern "C" {
#endif

//
// backend API
// user-code should use only these functions
//

// TODO: remove in the future
GGML_BACKEND_API ggml_backend_t ggml_backend_metal_init(void);

GGML_BACKEND_API bool ggml_backend_is_metal(ggml_backend_t backend);

GGML_BACKEND_API void ggml_backend_metal_set_abort_callback(ggml_backend_t backend, ggml_abort_callback abort_callback, void * user_data);

// helper to check if the device supports a specific family
// ideally, the user code should be doing these checks
// ref: https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf
GGML_BACKEND_API bool ggml_backend_metal_supports_family(ggml_backend_t backend, int family);

// capture all command buffers committed the next time `ggml_backend_graph_compute` is called
GGML_BACKEND_API void ggml_backend_metal_capture_next_compute(ggml_backend_t backend);

GGML_BACKEND_API ggml_backend_reg_t ggml_backend_metal_reg(void);

// Zero-split mid-command-buffer async completion hook (Patch 0040):
// When a registered tensor finishes inside ggml_metal_graph_compute, Metal commits CB_A with an
// async addCompletedHandler firing `cb(tensor, userdata)` while CB_B continues immediately on the
// same FIFO MTLCommandQueue (zero ggml_backend_sched split, zero CPU waitUntilCompleted GPU bubble).
typedef void (*ggml_metal_midcb_cb_t)(const struct ggml_tensor * tensor, void * userdata);
GGML_BACKEND_API void ggml_metal_midcb_register(const struct ggml_tensor * tensor, ggml_metal_midcb_cb_t cb, void * userdata, void * owner_tag);
GGML_BACKEND_API void ggml_metal_midcb_clear   (void * owner_tag);
GGML_BACKEND_API void ggml_metal_midcb_wait_all(void);

// Patch 0101: Uncached Metal 3 MTLIO cold file read directly into page-aligned shared GPU memory
// (uses MTLIOAccelDevice::newUncachedIOFileHandleWithURL:error: when available, zero page-cache bloat).
GGML_BACKEND_API bool ggml_backend_metal_read_file_uncached(
        ggml_backend_t backend,
        const char   * path,
        uint64_t       file_offset,
        size_t         n_bytes,
        void         * dst_ptr,
        size_t         dst_size);

// Patch 0102: Batched uncached Metal 3 MTLIO tensor loader directly into a Metal ggml_backend_buffer
// (coalesces contiguous file->buffer spans and pipelines concurrent MTLIOCommandBuffers; zero CPU staging/memcpy).
GGML_BACKEND_API bool ggml_backend_metal_load_tensors_uncached(
        ggml_backend_buffer_t        buf,
        const char                 * path,
        struct ggml_tensor * const * tensors,
        const uint64_t             * file_offsets,
        size_t                       n_tensors);

#ifdef __cplusplus
}
#endif
