#import "ggml-metal-context.h"
#import "ggml-metal.h"

#import "ggml-impl.h"
#import "ggml-backend-impl.h"

#import "ggml-metal-impl.h"
#import "ggml-metal-common.h"
#import "ggml-metal-ops.h"
#import "ggml-metal-fusion.h"

#import <Foundation/Foundation.h>

#import <Metal/Metal.h>

#include <pthread.h>
#include <stdatomic.h>
#include <time.h>

// Zero-split mid-CB async callback registry (Patch 0040):
// O(1) atomic load fast-path (0 ns overhead when unused); fires async host callbacks (e.g. 64-thread
// NVMe cold-KV prefetch) the microsecond a trigger tensor finishes on GPU while CB_B keeps running!
#define GGML_METAL_MIDCB_MAX 64
typedef struct {
    const struct ggml_tensor * tensor;
    ggml_metal_midcb_cb_t      cb;
    void *                     userdata;
    void *                     owner_tag;
} ggml_metal_midcb_entry_t;

static pthread_mutex_t          g_midcb_mtx       = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t           g_midcb_done_cv   = PTHREAD_COND_INITIALIZER;
static ggml_metal_midcb_entry_t g_midcb_entries[GGML_METAL_MIDCB_MAX];
static _Atomic int              g_midcb_count     = 0;
static _Atomic int              g_midcb_in_flight = 0;

void ggml_metal_midcb_register(const struct ggml_tensor * tensor, ggml_metal_midcb_cb_t cb, void * userdata, void * owner_tag) {
    if (!tensor || !cb) {
        return;
    }
    pthread_mutex_lock(&g_midcb_mtx);
    int n = atomic_load_explicit(&g_midcb_count, memory_order_relaxed);
    for (int i = 0; i < n; ++i) {
        if (g_midcb_entries[i].tensor == tensor) {
            g_midcb_entries[i].cb        = cb;
            g_midcb_entries[i].userdata  = userdata;
            g_midcb_entries[i].owner_tag = owner_tag;
            pthread_mutex_unlock(&g_midcb_mtx);
            return;
        }
    }
    if (n < GGML_METAL_MIDCB_MAX) {
        g_midcb_entries[n].tensor    = tensor;
        g_midcb_entries[n].cb        = cb;
        g_midcb_entries[n].userdata  = userdata;
        g_midcb_entries[n].owner_tag = owner_tag;
        atomic_store_explicit(&g_midcb_count, n + 1, memory_order_release);
    }
    pthread_mutex_unlock(&g_midcb_mtx);
}

void ggml_metal_midcb_clear(void * owner_tag) {
    pthread_mutex_lock(&g_midcb_mtx);
    int n = atomic_load_explicit(&g_midcb_count, memory_order_relaxed);
    int out = 0;
    for (int i = 0; i < n; ++i) {
        if (owner_tag != NULL && g_midcb_entries[i].owner_tag != owner_tag) {
            g_midcb_entries[out++] = g_midcb_entries[i];
        }
    }
    atomic_store_explicit(&g_midcb_count, out, memory_order_release);
    pthread_mutex_unlock(&g_midcb_mtx);
}

void ggml_metal_midcb_wait_all(void) {
    if (atomic_load_explicit(&g_midcb_in_flight, memory_order_acquire) == 0) {
        return;
    }
    pthread_mutex_lock(&g_midcb_mtx);
    while (atomic_load_explicit(&g_midcb_in_flight, memory_order_acquire) > 0) {
        pthread_cond_wait(&g_midcb_done_cv, &g_midcb_mtx);
    }
    pthread_mutex_unlock(&g_midcb_mtx);
}

static inline void ggml_metal_wait_cmd_buf(id<MTLCommandBuffer> cb, uint64_t spin_wait_ns) {
    if (spin_wait_ns > 0) {
        const uint64_t t0 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        while ([cb status] < MTLCommandBufferStatusCompleted) {
            if (clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - t0 >= spin_wait_ns) {
                break;
            }
#if defined(__aarch64__)
            __asm__ __volatile__("yield");
#endif
        }
        if ([cb status] >= MTLCommandBufferStatusCompleted) {
            return;
        }
    }
    [cb waitUntilCompleted];
}

#undef MIN
#undef MAX
#define MIN(a, b) ((a) < (b) ? (a) : (b))
#define MAX(a, b) ((a) > (b) ? (a) : (b))

// max number of MTLCommandBuffer used to submit a graph for processing
#define GGML_METAL_MAX_COMMAND_BUFFERS 8

struct ggml_metal_command_buffer {
    id<MTLCommandBuffer> obj;
};

struct ggml_metal {
    char name[128];

    ggml_metal_device_t  dev;
    ggml_metal_library_t lib;

    ggml_metal_event_t ev_cpy;  // for async copies
    ggml_metal_event_t ev_sync; // destination completion signal

    dispatch_queue_t d_queue;

    // additional, inference-time compiled pipelines
    ggml_metal_pipelines_t pipelines_ext;

    bool use_concurrency;
    bool use_graph_optimize;
    bool rsets_busy;

    uint64_t spin_wait_ns;

    int debug_graph;

    struct ggml_metal_fusion_info * finfo;

    // capture state
    int capture_compute;
    bool capture_started;

    id<MTLCaptureScope> capture_scope;

    // command buffer state
    int n_cb;           // number of extra threads used to submit the command buffers

    // first node of each extra command buffer, then the end of the graph
    int cb_start[GGML_METAL_MAX_COMMAND_BUFFERS + 1];

    struct ggml_cgraph * gf;

    // the callback given to the thread pool
    void (^encode_async)(size_t ith);

    // n_cb command buffers + 1 used by the main thread
    struct ggml_metal_command_buffer cmd_bufs[GGML_METAL_MAX_COMMAND_BUFFERS + 1];

    // extra command buffers for things like getting, setting and copying tensors
    NSMutableArray * cmd_bufs_ext;

    // buffers to release after async Metal operations complete
    // if Metal released them, it would do so on a Metal-internal thread without an autorelease pool, which could cause leaks
    NSMutableArray * buf_refs;

    // the last command buffer queued into the Metal queue with operations relevant to the current Metal backend
    id<MTLCommandBuffer> cmd_buf_last;

    // abort ggml_metal_graph_compute if callback returns true
    ggml_abort_callback abort_callback;
    void *              abort_callback_data;

    // error state - set when a command buffer fails during synchronize
    // once set, graph_compute will return GGML_STATUS_FAILED until the backend is recreated
    bool has_error;

    // UMA zero-blit deferred get_tensor_async queue (flushed on synchronize after GPU completes)
    struct {
        void       * dst;
        const void * src;
        size_t       size;
    } pending_gets[64];
    int n_pending_gets;
};

ggml_metal_t ggml_metal_init(ggml_metal_device_t dev) {
    GGML_LOG_INFO("%s: allocating\n", __func__);

    @autoreleasepool {
#if TARGET_OS_OSX && !GGML_METAL_NDEBUG
        // Show all the Metal device instances in the system
        NSArray * devices = MTLCopyAllDevices();
        for (id<MTLDevice> device in devices) {
            GGML_LOG_INFO("%s: found device: %s\n", __func__, [[device name] UTF8String]);
        }
        [devices release]; // since it was created by a *Copy* C method
#endif

        // init context
        ggml_metal_t res = calloc(1, sizeof(struct ggml_metal));

        id<MTLDevice> device = ggml_metal_device_get_obj(dev);

        GGML_LOG_INFO("%s: picking default device: %s\n", __func__, [[device name] UTF8String]);

        // TODO: would it be better to have one queue for the backend and one queue for the device?
        //       the graph encoders and async ops would use the backend queue while the sync ops would use the device queue?
        //res->queue = [device newCommandQueue]; [TAG_QUEUE_PER_BACKEND]
        id<MTLCommandQueue> queue = ggml_metal_device_get_queue(dev);
        if (queue == nil) {
            GGML_LOG_ERROR("%s: error: failed to create command queue\n", __func__);
            free(res);
            return NULL;
        }

        res->dev = dev;
        res->lib = ggml_metal_device_get_library(dev);
        if (res->lib == NULL) {
            GGML_LOG_WARN("%s: the device does not have a precompiled Metal library - this is unexpected\n", __func__);
            GGML_LOG_WARN("%s: will try to compile it on the fly\n", __func__);

            res->lib = ggml_metal_library_init(dev);
            if (res->lib == NULL) {
                GGML_LOG_ERROR("%s: error: failed to initialize the Metal library\n", __func__);

                free(res);

                return NULL;
            }
        }

        res->ev_cpy  = ggml_metal_device_event_init(dev);
        res->ev_sync = ggml_metal_device_event_init(dev);

        const struct ggml_metal_device_props * props_dev = ggml_metal_device_get_props(dev);

        snprintf(res->name, sizeof(res->name), "%s", props_dev->name);

        dispatch_queue_attr_t dq_attr = dispatch_queue_attr_make_with_qos_class(
                DISPATCH_QUEUE_CONCURRENT, QOS_CLASS_USER_INTERACTIVE, 0);
        res->d_queue = dispatch_queue_create("ggml-metal", dq_attr);

        res->use_concurrency = getenv("GGML_METAL_CONCURRENCY_DISABLE") == nil;

        {
            const char * val = getenv("GGML_METAL_GRAPH_DEBUG");
            res->debug_graph = val ? atoi(val) : 0;
        }

        res->use_graph_optimize = true;

        if (getenv("GGML_METAL_GRAPH_OPTIMIZE_DISABLE") != NULL) {
            res->use_graph_optimize = false;
        }

        {
            const char * val = getenv("GGML_METAL_SPIN_MS");
            const int spin_ms = val ? atoi(val) : 20;
            res->spin_wait_ns = spin_ms > 0 ? (uint64_t) spin_ms * 1000000ULL : 0ULL;
        }

        res->finfo = ggml_metal_device_get_fusion_info(dev);
        if (ggml_metal_fusion_info_stats(res->finfo)) {
            ggml_metal_fusion_info_labels_init(res->finfo);
            res->n_cb = 0;
        }

        GGML_LOG_INFO("%s: use fusion         = %s\n", __func__, ggml_metal_fusion_info_enabled(res->finfo) ? "true" : "false");
        GGML_LOG_INFO("%s: use concurrency    = %s\n", __func__, res->use_concurrency    ? "true" : "false");
        GGML_LOG_INFO("%s: use graph optimize = %s\n", __func__, res->use_graph_optimize ? "true" : "false");
        GGML_LOG_INFO("%s: spin wait          = %llu ms\n", __func__, (unsigned long long) (res->spin_wait_ns / 1000000ULL));

        res->capture_compute = 0;
        res->capture_started = false;
        res->capture_scope = nil;

        {
            const char * val = getenv("GGML_METAL_CAPTURE_COMPUTE");
            if (val) {
                res->capture_compute = atoi(val);
            }
        }

        res->has_error = false;

        res->gf = nil;
        res->encode_async = nil;
        for (int i = 0; i < GGML_METAL_MAX_COMMAND_BUFFERS; ++i) {
            res->cmd_bufs[i].obj = nil;
        }

        res->cmd_bufs_ext = [[NSMutableArray alloc] init];
        res->buf_refs     = [[NSMutableArray alloc] init];

        res->cmd_buf_last = nil;

        res->pipelines_ext = ggml_metal_pipelines_init();

        return res;
    }
}

void ggml_metal_free(ggml_metal_t ctx) {
    GGML_LOG_INFO("%s: deallocating\n", __func__);

    for (int i = 0; i < GGML_METAL_MAX_COMMAND_BUFFERS; ++i) {
        if (ctx->cmd_bufs[i].obj) {
            [ctx->cmd_bufs[i].obj release];
        }
    }

    for (int i = 0; i < (int) ctx->cmd_bufs_ext.count; ++i) {
        if (ctx->cmd_bufs_ext[i]) {
            [ctx->cmd_bufs_ext[i] release];
        }
    }

    [ctx->cmd_bufs_ext removeAllObjects];
    [ctx->cmd_bufs_ext release];

    @autoreleasepool {
        [ctx->buf_refs removeAllObjects];
        [ctx->buf_refs release];
    }

    if (ctx->pipelines_ext) {
        ggml_metal_pipelines_free(ctx->pipelines_ext);
        ctx->pipelines_ext = nil;
    }

    if (ggml_metal_fusion_info_debug(ctx->finfo) > 0) {
        GGML_LOG_DEBUG("%s: fusion stats:\n", __func__);

        const int n_fusions = ggml_metal_fusion_info_n_fusions(ctx->finfo);
        for (int i = 0; i < n_fusions; i++) {
            const uint64_t count = ggml_metal_fusion_info_count(ctx->finfo, i);
            if (count == 0) {
                continue;
            }

            // note: cannot use ggml_log here
            GGML_LOG_DEBUG("%s: - %s: %" PRIu64 "\n", __func__, ggml_metal_fusion_info_label(ctx->finfo, i), count);
        }
    }

    Block_release(ctx->encode_async);

    //[ctx->queue release]; // [TAG_QUEUE_PER_BACKEND]

    if (ctx->rsets_busy) {
        ctx->rsets_busy = false;
        ggml_metal_device_rsets_busy_dec(ctx->dev);
    }

    dispatch_release(ctx->d_queue);

    ggml_metal_device_event_free(ctx->dev, ctx->ev_cpy);
    ggml_metal_device_event_free(ctx->dev, ctx->ev_sync);

    free(ctx);
}

const char * ggml_metal_get_name(ggml_metal_t ctx) {
    return ctx->name;
}

void ggml_metal_synchronize(ggml_metal_t ctx) {
    // wait for any backend operations to finish
    if (ctx->cmd_buf_last) {
        ggml_metal_wait_cmd_buf(ctx->cmd_buf_last, ctx->spin_wait_ns);
        ctx->cmd_buf_last = nil;
    }

    // flush UMA zero-blit deferred get_tensor_async copies before releasing buf_refs
    for (int i = 0; i < ctx->n_pending_gets; ++i) {
        if (ctx->pending_gets[i].size > 0) {
            memcpy(ctx->pending_gets[i].dst, ctx->pending_gets[i].src, ctx->pending_gets[i].size);
        }
    }
    ctx->n_pending_gets = 0;

    // check status of all command buffers
    {
        const int n_cb = ctx->n_cb;

        for (int cb_idx = 0; cb_idx <= n_cb; ++cb_idx) {
            id<MTLCommandBuffer> cmd_buf = ctx->cmd_bufs[cb_idx].obj;
            if (!cmd_buf) {
                continue;
            }

            MTLCommandBufferStatus status = [cmd_buf status];
            if (status != MTLCommandBufferStatusCompleted) {
                GGML_LOG_ERROR("%s: error: command buffer %d failed with status %d\n", __func__, cb_idx, (int) status);
                if (status == MTLCommandBufferStatusError) {
                    GGML_LOG_ERROR("error: %s\n", [[cmd_buf error].localizedDescription UTF8String]);
                }
                ctx->has_error = true;
                return;
            }
        }
    }

    // release any completed extra command buffers
    if (ctx->cmd_bufs_ext.count > 0) {
        for (size_t i = 0; i < ctx->cmd_bufs_ext.count; ++i) {
            id<MTLCommandBuffer> cmd_buf = ctx->cmd_bufs_ext[i];

            MTLCommandBufferStatus status = [cmd_buf status];
            if (status != MTLCommandBufferStatusCompleted) {
                GGML_LOG_ERROR("%s: error: command buffer %d failed with status %d\n", __func__, (int) i, (int) status);
                if (status == MTLCommandBufferStatusError) {
                    GGML_LOG_ERROR("error: %s\n", [[cmd_buf error].localizedDescription UTF8String]);
                }

                // release this and all remaining command buffers before returning
                for (size_t j = i; j < ctx->cmd_bufs_ext.count; ++j) {
                    [ctx->cmd_bufs_ext[j] release];
                }
                [ctx->cmd_bufs_ext removeAllObjects];

                ctx->has_error = true;
                return;
            }

            [cmd_buf release];
        }

        [ctx->cmd_bufs_ext removeAllObjects];
    }

    @autoreleasepool {
        [ctx->buf_refs removeAllObjects];
    }

    if (ctx->rsets_busy) {
        ctx->rsets_busy = false;
        ggml_metal_device_rsets_busy_dec(ctx->dev);
    }
}

static struct ggml_metal_buffer_id ggml_metal_get_buffer_id(const struct ggml_tensor * t) {
    if (!t) {
        return (struct ggml_metal_buffer_id) { nil, 0 };
    }

    ggml_backend_buffer_t buffer = t->view_src ? t->view_src->buffer : t->buffer;

    return ggml_metal_buffer_get_id(buffer->context, t);
}

void ggml_metal_set_tensor_async(ggml_metal_t ctx, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    if (ctx->n_pending_gets > 0) {
        ggml_metal_synchronize(ctx);
    }

    struct ggml_metal_buffer_id bid_dst = ggml_metal_get_buffer_id(tensor);
    if (bid_dst.metal == nil) {
        GGML_ABORT("%s: failed to find buffer for tensor '%s'\n", __func__, tensor->name);
    }

    // Apple Silicon UMA fast path: if this context has no in-flight GPU work and the destination
    // is CPU-visible Shared memory, write directly via memcpy (0 MTLBuffer allocs, 0 blit CBs!).
    id<MTLBuffer> mtl_dst = (__bridge id<MTLBuffer>) bid_dst.metal;
    if ([mtl_dst storageMode] == MTLResourceStorageModeShared &&
        [mtl_dst contents] != NULL &&
        (ctx->cmd_buf_last == nil || [ctx->cmd_buf_last status] == MTLCommandBufferStatusCompleted)) {
        if (size > 0) {
            memcpy((uint8_t *)[mtl_dst contents] + bid_dst.offs + offset, data, size);
        }
        return;
    }

    @autoreleasepool {
        // wrap the source data into a Metal buffer
        id<MTLDevice> device = ggml_metal_device_get_obj(ctx->dev);
        id<MTLBuffer> buf_src = [device newBufferWithBytes:data
                                                    length:size
                                                   options:MTLResourceStorageModeShared];

        GGML_ASSERT(buf_src);

        bid_dst.offs += offset;

        // queue the copy operation into the queue of the Metal context
        // this will be queued at the end, after any currently ongoing GPU operations
        id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx->dev);
        id<MTLCommandBuffer> cmd_buf = [queue commandBuffer];
        id<MTLBlitCommandEncoder> encoder = [cmd_buf blitCommandEncoder];

        [encoder copyFromBuffer:buf_src
                   sourceOffset:0
                       toBuffer:bid_dst.metal
              destinationOffset:bid_dst.offs
                           size:size];

        [encoder endEncoding];
        [cmd_buf commit];

        [ctx->buf_refs addObject:buf_src];
        [buf_src release];

        // do not wait here for completion
        //[cmd_buf waitUntilCompleted];

        // instead, remember a reference to the command buffer and wait for it later if needed
        [ctx->cmd_bufs_ext addObject:cmd_buf];
        ctx->cmd_buf_last = cmd_buf;

        [cmd_buf retain];
    }
}

void ggml_metal_get_tensor_async(ggml_metal_t ctx, const struct ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    struct ggml_metal_buffer_id bid_src = ggml_metal_get_buffer_id(tensor);
    if (bid_src.metal == nil) {
        GGML_ABORT("%s: failed to find buffer for tensor '%s'\n", __func__, tensor->name);
    }

    // Apple Silicon UMA fast path: skip newBufferWithBytesNoCopy + trailing blit CB completely!
    // If GPU is already done, memcpy immediately; otherwise defer copy to ggml_metal_synchronize.
    id<MTLBuffer> mtl_src = (__bridge id<MTLBuffer>) bid_src.metal;
    if ([mtl_src storageMode] == MTLResourceStorageModeShared &&
        [mtl_src contents] != NULL &&
        ctx->n_pending_gets < 64) {
        const void * src_ptr = (const uint8_t *)[mtl_src contents] + bid_src.offs + offset;
        if (ctx->cmd_buf_last == nil || [ctx->cmd_buf_last status] == MTLCommandBufferStatusCompleted) {
            if (size > 0) {
                memcpy(data, src_ptr, size);
            }
            return;
        }
        [ctx->buf_refs addObject:mtl_src];
        ctx->pending_gets[ctx->n_pending_gets].dst  = data;
        ctx->pending_gets[ctx->n_pending_gets].src  = src_ptr;
        ctx->pending_gets[ctx->n_pending_gets].size = size;
        ctx->n_pending_gets++;
        return;
    }

    @autoreleasepool {
        id<MTLDevice> device = ggml_metal_device_get_obj(ctx->dev);
        id<MTLBuffer> buf_dst = [device newBufferWithBytesNoCopy:data
                                                          length:size
                                                         options:MTLResourceStorageModeShared
                                                     deallocator:nil];

        GGML_ASSERT(buf_dst);

        bid_src.offs += offset;

        // queue the copy operation into the queue of the Metal context
        // this will be queued at the end, after any currently ongoing GPU operations
        id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx->dev);
        id<MTLCommandBuffer> cmd_buf = [queue commandBuffer];
        id<MTLBlitCommandEncoder> encoder = [cmd_buf blitCommandEncoder];

        [encoder copyFromBuffer:bid_src.metal
                   sourceOffset:bid_src.offs
                       toBuffer:buf_dst
              destinationOffset:0
                           size:size];

        [encoder endEncoding];
        [cmd_buf commit];

        [ctx->buf_refs addObject:buf_dst];
        [buf_dst release];

        // do not wait here for completion
        //[cmd_buf waitUntilCompleted];

        // instead, remember a reference to the command buffer and wait for it later if needed
        [ctx->cmd_bufs_ext addObject:cmd_buf];
        ctx->cmd_buf_last = cmd_buf;

        [cmd_buf retain];
    }
}

bool ggml_metal_cpy_tensor_async(ggml_metal_t ctx_src, ggml_metal_t ctx_dst, const struct ggml_tensor * src, struct ggml_tensor * dst) {
    @autoreleasepool {
        struct ggml_metal_buffer_id bid_src = ggml_metal_get_buffer_id(src);
        struct ggml_metal_buffer_id bid_dst = ggml_metal_get_buffer_id(dst);

        if (bid_src.metal == nil || bid_dst.metal == nil) {
            return false;
        }

        id<MTLCommandQueue> dst_queue = ggml_metal_device_get_queue(ctx_dst->dev);
        id<MTLCommandBuffer> sync_cmd_buf = [dst_queue commandBuffer];

        ggml_metal_event_encode_signal(ctx_dst->ev_sync, sync_cmd_buf);

        [sync_cmd_buf commit];

        [ctx_dst->cmd_bufs_ext addObject:sync_cmd_buf];
        ctx_dst->cmd_buf_last = sync_cmd_buf;

        [sync_cmd_buf retain];

        // queue the copy operation into the Metal context
        // this will be queued at the end, after any currently ongoing GPU operations
        id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx_src->dev);
        id<MTLCommandBuffer> cmd_buf = [queue commandBuffer];
        ggml_metal_event_encode_wait(ctx_dst->ev_sync, cmd_buf);
        id<MTLBlitCommandEncoder> encoder = [cmd_buf blitCommandEncoder];

        [encoder copyFromBuffer:bid_src.metal
                   sourceOffset:bid_src.offs
                       toBuffer:bid_dst.metal
              destinationOffset:bid_dst.offs
                           size:ggml_nbytes(src)];

        [encoder endEncoding];

        ggml_metal_event_t ev_cpy = ggml_metal_get_ev_cpy(ctx_src);
        ggml_metal_event_encode_signal(ev_cpy, cmd_buf);

        [cmd_buf commit];

        // do not wait here for completion
        //[cmd_buf waitUntilCompleted];

        // instead, remember a reference to the command buffer and wait for it later if needed
        [ctx_src->cmd_bufs_ext addObject:cmd_buf];
        ctx_src->cmd_buf_last = cmd_buf;

        [cmd_buf retain];

        ggml_metal_event_wait(ctx_dst, ev_cpy);

        return true;
    }
}

enum ggml_status ggml_metal_graph_compute(ggml_metal_t ctx, struct ggml_cgraph * gf) {
    if (ctx->has_error) {
        GGML_LOG_ERROR("%s: backend is in error state from a previous command buffer failure - recreate the backend to recover\n", __func__);
        return GGML_STATUS_FAILED;
    }

    if (gf->n_nodes == 0) {
        return GGML_STATUS_SUCCESS;
    }

    if (ctx->n_pending_gets > 0) {
        ggml_metal_synchronize(ctx);
    }

    // Small/chunked graphs (DFlash2 INJECT=59, DRAFTER=271, and QSA 1M/2M per-layer chunks=~672 nodes)
    // encode in <0.25ms on 1 thread: skip GCD dispatch_apply and extra MTLCommandBuffer transitions!
    // Large full graphs (0K Target=6,889 nodes) commit CB0 early (4% of nodes) for overlapped encoding.
    const bool single_cb_fast = (ctx->n_cb == 0 || gf->n_nodes <= 800);
    const int n_cb_active = single_cb_fast ? 0 : ctx->n_cb;
    const int n_cb        = ctx->n_cb;
    const int n_main      = single_cb_fast ? gf->n_nodes : MAX(64, (int) (0.04 * gf->n_nodes));

    // keep the memory wired and guard against concurrent keep-alive IOGPU submissions
    ggml_metal_device_rsets_keep_alive(ctx->dev);
    if (!ctx->rsets_busy) {
        ctx->rsets_busy = true;
        ggml_metal_device_rsets_busy_inc(ctx->dev);
    }

    // submit the ggml compute graph to the GPU by creating command buffers and encoding the ops in them
    // the first n_main nodes are encoded and submitted for processing directly by the calling thread
    // while these nodes are processing, we start n_cb threads to enqueue the rest of the nodes
    // each thread creates it's own command buffer and enqueues the ops in parallel
    //
    // tests on M1 Pro and M2 Ultra using LLaMA models, show that optimal values for n_cb are 1 or 2

    @autoreleasepool {
        ctx->gf = gf;

        // the main thread encodes [0, cb_start[0]) and the extra command buffer i encodes [cb_start[i], cb_start[i + 1])
        // a fusion cannot span two command buffers, so each boundary moves to the end of the fusable group it falls
        // into and the encoders fuse the same nodes as with a single command buffer
        {
            if (n_cb_active == 0) {
                ctx->cb_start[0] = gf->n_nodes;
                for (int cb_idx = 0; cb_idx < n_cb; ++cb_idx) {
                    if (ctx->cmd_bufs[cb_idx].obj) {
                        [ctx->cmd_bufs[cb_idx].obj release];
                        ctx->cmd_bufs[cb_idx].obj = nil;
                    }
                }
            } else {
                const int n_rest   = gf->n_nodes - MIN(n_main, gf->n_nodes);
                const int n_per_cb = (n_rest + n_cb_active - 1) / n_cb_active;

                int i = 0;
                for (int cb_idx = 0; cb_idx < n_cb_active; ++cb_idx) {
                    const int target = MIN(n_main + cb_idx*n_per_cb, gf->n_nodes);
                    while (i < target) {
                        i += ggml_metal_fusion_max(gf, i);
                    }
                    ctx->cb_start[cb_idx] = MIN(i, gf->n_nodes);
                }
                ctx->cb_start[n_cb_active] = gf->n_nodes;
            }
        }

        if (ctx->capture_compute >= 0) {
            ctx->capture_compute--;
        }

        const bool use_capture = ctx->capture_compute == 0;
        if (use_capture) {
            // make sure all previous computations have finished before starting the capture
            if (ctx->cmd_buf_last) {
                [ctx->cmd_buf_last waitUntilCompleted];
                ctx->cmd_buf_last = nil;
            }

            if (!ctx->capture_started) {
                NSString * path = [NSString stringWithFormat:@"/tmp/perf-metal-%d.gputrace", getpid()];

                GGML_LOG_WARN("%s: capturing graph in %s\n", __func__, [path UTF8String]);

                // create capture scope
                id<MTLDevice> device = ggml_metal_device_get_obj(ctx->dev);
                ctx->capture_scope = [[MTLCaptureManager sharedCaptureManager] newCaptureScopeWithDevice:device];

                MTLCaptureDescriptor * descriptor = [MTLCaptureDescriptor new];
                descriptor.captureObject = ctx->capture_scope;
                descriptor.destination = MTLCaptureDestinationGPUTraceDocument;
                descriptor.outputURL = [NSURL fileURLWithPath:path];

                NSError * error = nil;
                const bool ok = [[MTLCaptureManager sharedCaptureManager] startCaptureWithDescriptor:descriptor error:&error];

                [descriptor release];

                if (!ok) {
                    GGML_LOG_ERROR("%s: error: unable to start capture '%s' (did you set METAL_CAPTURE_ENABLED=1 ?)\n", __func__, [[error localizedDescription] UTF8String]);
                    [ctx->capture_scope release];
                    ctx->capture_scope = nil;
                } else {
                    [ctx->capture_scope beginScope];
                    ctx->capture_started = true;
                }
            }
        }

        // short-hand
        id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx->dev);

        // Opt-in hardware per-op GPU profiler (GGML_METAL_PROFILE=1): zero overhead when unset
        static int metal_profile_env = -1;
        if (metal_profile_env < 0) {
            const char * ev = getenv("GGML_METAL_PROFILE");
            metal_profile_env = (ev && atoi(ev) > 0) ? atoi(ev) : 0;
        }
        if (metal_profile_env > 0 && gf->n_nodes >= 32) {
            static int prof_call = 0;
            prof_call++;
            typedef struct {
                char   key[128];
                int    count;
                double us;
            } prof_bucket_t;
            static prof_bucket_t buckets[2048];
            int n_buckets = 0;

            id<MTLCommandBuffer> batch_cbs[32];
            char batch_keys[32][128];
            int n_batch = 0;
            double total_gpu_us = 0.0;

            for (int i0 = 0; i0 < gf->n_nodes; ) {
                struct ggml_tensor * node = gf->nodes[i0];
                if (ggml_op_is_empty(node->op) || ggml_is_empty(node)) {
                    i0++;
                    continue;
                }
                id<MTLCommandBuffer> cb = [queue commandBufferWithUnretainedReferences];
                [cb retain];
                [cb enqueue];

                const int i1 = MIN(i0 + 16, gf->n_nodes);
                ggml_metal_op_t ctx_op = ggml_metal_op_init(ctx->dev, cb, gf, ctx->finfo, i0, i1, false, false, 0);
                const int res = ggml_metal_op_encode(ctx_op, 0);
                ggml_metal_op_free(ctx_op);
                [cb commit];

                const char * op_name = ggml_op_name(node->op);
                const char * s0_type = node->src[0] ? ggml_type_name(node->src[0]->type) : "-";
                const char * w_name  = node->src[0] ? node->src[0]->name : "";
                // Strip "blk.NN." prefix for clean cross-layer aggregation
                if (strncmp(w_name, "blk.", 4) == 0) {
                    const char * dot = strchr(w_name + 4, '.');
                    if (dot) w_name = dot + 1;
                }
                if (node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID) {
                    snprintf(batch_keys[n_batch], sizeof(batch_keys[n_batch]), "%-10s %-4s %-22.22s [%lld,%lld,%lld]x%lld",
                             op_name, s0_type, w_name,
                             (long long)node->src[0]->ne[0], (long long)node->src[0]->ne[1], (long long)node->src[0]->ne[2],
                             (long long)node->ne[1]);
                } else {
                    const char * n_name = node->name;
                    char base[32];
                    strncpy(base, n_name, 31); base[31] = 0;
                    char * dash = strrchr(base, '-');
                    if (dash && dash[1] >= '0' && dash[1] <= '9') *dash = 0;
                    if (strncmp(base, "node_", 5) == 0) strcpy(base, "node");
                    snprintf(batch_keys[n_batch], sizeof(batch_keys[n_batch]), "%-14s (f=%d) %-18.18s [%lld,%lld]",
                             op_name, res, base, (long long)node->ne[0], (long long)node->ne[1]);
                }
                batch_cbs[n_batch] = cb;
                n_batch++;

                // Advance past the exact number of non-empty nodes consumed by ggml_metal_op_encode
                int consumed = (res > 0 ? res : 1);
                while (i0 < gf->n_nodes && consumed > 0) {
                    if (!ggml_op_is_empty(gf->nodes[i0]->op) && !ggml_is_empty(gf->nodes[i0])) {
                        consumed--;
                    }
                    i0++;
                }

                if (n_batch == 32) {
                    [batch_cbs[n_batch - 1] waitUntilCompleted];
                    for (int b = 0; b < n_batch; ++b) {
                        double dt_us = ([batch_cbs[b] GPUEndTime] - [batch_cbs[b] GPUStartTime]) * 1e6;
                        if (dt_us > 0.0 && dt_us < 1e7) {
                            total_gpu_us += dt_us;
                            int found = -1;
                            for (int k = 0; k < n_buckets; ++k) {
                                if (strcmp(buckets[k].key, batch_keys[b]) == 0) { found = k; break; }
                            }
                            if (found < 0 && n_buckets < 2048) {
                                found = n_buckets++;
                                strncpy(buckets[found].key, batch_keys[b], 127);
                                buckets[found].key[127] = 0;
                                buckets[found].count = 0;
                                buckets[found].us = 0.0;
                            }
                            if (found >= 0) {
                                buckets[found].count++;
                                buckets[found].us += dt_us;
                            }
                        }
                        [batch_cbs[b] release];
                    }
                    n_batch = 0;
                }
            }
            if (n_batch > 0) {
                [batch_cbs[n_batch - 1] waitUntilCompleted];
                for (int b = 0; b < n_batch; ++b) {
                    double dt_us = ([batch_cbs[b] GPUEndTime] - [batch_cbs[b] GPUStartTime]) * 1e6;
                    if (dt_us > 0.0 && dt_us < 1e7) {
                        total_gpu_us += dt_us;
                        int found = -1;
                        for (int k = 0; k < n_buckets; ++k) {
                            if (strcmp(buckets[k].key, batch_keys[b]) == 0) { found = k; break; }
                        }
                        if (found < 0 && n_buckets < 2048) {
                            found = n_buckets++;
                            strncpy(buckets[found].key, batch_keys[b], 127);
                            buckets[found].key[127] = 0;
                            buckets[found].count = 0;
                            buckets[found].us = 0.0;
                        }
                        if (found >= 0) {
                            buckets[found].count++;
                            buckets[found].us += dt_us;
                        }
                    }
                    [batch_cbs[b] release];
                }
                n_batch = 0;
            }

            // Sort buckets descending by total us
            for (int a = 0; a < n_buckets; ++a) {
                for (int b = a + 1; b < n_buckets; ++b) {
                    if (buckets[b].us > buckets[a].us) {
                        prof_bucket_t tmp = buckets[a]; buckets[a] = buckets[b]; buckets[b] = tmp;
                    }
                }
            }
            fprintf(stderr, "\n=== GGML_METAL_PROFILE call=%d nodes=%d total_gpu=%.2f ms ===\n",
                    prof_call, gf->n_nodes, total_gpu_us / 1000.0);
            const int lim = MIN(n_buckets, 45);
            for (int k = 0; k < lim; ++k) {
                fprintf(stderr, "  %6.2f ms (%5.1f%%) x%-4d (%6.1f us)  %s\n",
                        buckets[k].us / 1000.0, 100.0 * buckets[k].us / (total_gpu_us > 0 ? total_gpu_us : 1.0),
                        buckets[k].count, buckets[k].us / buckets[k].count, buckets[k].key);
            }
            ctx->cmd_buf_last = nil;
            return GGML_STATUS_SUCCESS;
        }

        // Zero-split mid-CB async completion hook fast path (Patch 0040):
        // Splits the Metal chunk into back-to-back CBs on the same FIFO MTLCommandQueue right after any
        // registered trigger tensor (e.g. sel_rows / spec_top_k), committing CB_A with addCompletedHandler
        // and immediately encoding+committing CB_B (zero GPU idle bubble, zero ggml_backend_sched split!).
        if (atomic_load_explicit(&g_midcb_count, memory_order_acquire) > 0 &&
            ctx->abort_callback == NULL && !use_capture) {
            typedef struct {
                int                        split_idx;
                const struct ggml_tensor * tensor;
                ggml_metal_midcb_cb_t      cb;
                void *                     userdata;
            } midcb_trig_t;
            midcb_trig_t trigs[4];
            int n_trigs = 0;

            pthread_mutex_lock(&g_midcb_mtx);
            const int n_reg = atomic_load_explicit(&g_midcb_count, memory_order_relaxed);
            if (n_reg > 0) {
                for (int k = 0; k + 1 < gf->n_nodes && n_trigs < 4; ++k) {
                    const struct ggml_tensor * nd = gf->nodes[k];
                    for (int r = 0; r < n_reg; ++r) {
                        if (g_midcb_entries[r].tensor == nd) {
                            int sp = k + 1;
                            // If nd starts a consecutive top_k_rows (I32 + F16) pair, keep both nodes in CB_A
                            // so GGML_METAL_FUSION_TOP_K_ROWS_DUAL writes both in a single sort pass!
                            if (k + 2 < gf->n_nodes &&
                                nd->op == GGML_OP_CUSTOM && gf->nodes[k + 1]->op == GGML_OP_CUSTOM) {
                                const char * id0 = ggml_internal_op_id(nd);
                                const char * id1 = ggml_internal_op_id(gf->nodes[k + 1]);
                                if (id0 && id1 && strcmp(id0, "ggml_internal_top_k_rows") == 0 &&
                                    strcmp(id1, "ggml_internal_top_k_rows") == 0) {
                                    sp = k + 2;
                                }
                            }
                            trigs[n_trigs].split_idx = sp;
                            trigs[n_trigs].tensor    = nd;
                            trigs[n_trigs].cb        = g_midcb_entries[r].cb;
                            trigs[n_trigs].userdata  = g_midcb_entries[r].userdata;
                            n_trigs++;
                            break;
                        }
                    }
                }
            }
            pthread_mutex_unlock(&g_midcb_mtx);

            if (n_trigs > 0) {
                for (int s = 0; s <= n_trigs; ++s) {
                    const int i0 = (s == 0) ? 0 : trigs[s - 1].split_idx;
                    const int i1 = (s < n_trigs) ? trigs[s].split_idx : gf->n_nodes;
                    if (i0 >= i1) {
                        continue;
                    }
                    id<MTLCommandBuffer> cmd_buf = [queue commandBufferWithUnretainedReferences];
                    [cmd_buf retain];
                    [cmd_buf enqueue];

                    ggml_metal_op_t ctx_op = ggml_metal_op_init(ctx->dev, cmd_buf, gf, ctx->finfo, i0, i1,
                            ctx->use_concurrency, false, ctx->debug_graph);
                    for (int idx = 0; idx < ggml_metal_op_n_nodes(ctx_op); ++idx) {
                        const int res = ggml_metal_op_encode(ctx_op, idx);
                        if (res == 0) {
                            break;
                        }
                        idx += res - 1;
                    }
                    ggml_metal_op_free(ctx_op);

                    if (s < n_trigs) {
                        const struct ggml_tensor * t_cb  = trigs[s].tensor;
                        const ggml_metal_midcb_cb_t fn   = trigs[s].cb;
                        void * ud                        = trigs[s].userdata;
                        atomic_fetch_add_explicit(&g_midcb_in_flight, 1, memory_order_acq_rel);
                        [cmd_buf addCompletedHandler:^(id<MTLCommandBuffer> _Nonnull completed_cb) {
                            if ([completed_cb status] == MTLCommandBufferStatusCompleted) {
                                fn(t_cb, ud);
                            }
                            if (atomic_fetch_sub_explicit(&g_midcb_in_flight, 1, memory_order_acq_rel) == 1) {
                                pthread_mutex_lock(&g_midcb_mtx);
                                pthread_cond_broadcast(&g_midcb_done_cv);
                                pthread_mutex_unlock(&g_midcb_mtx);
                            }
                        }];
                    }

                    [cmd_buf commit];
                    [ctx->cmd_bufs_ext addObject:cmd_buf];
                    ctx->cmd_buf_last = cmd_buf;
                }
                return GGML_STATUS_SUCCESS;
            }
        }

        // with one command buffer thread (the default), encode the graph in chunks and commit each chunk as soon as it
        // is encoded, so the GPU runs a chunk while the next one is encoded. the path below lets the GPU wait while the
        // last 90% of the nodes are encoded. the abort callback and the capture keep the path below
        if (n_cb == 1 && ctx->abort_callback == NULL && !use_capture) {
            const int n_nodes_chunk = 256;

            for (int i0 = 0; i0 < gf->n_nodes; ) {
                // a fusion cannot span two command buffers, so a chunk ends at the end of a fusable group
                int i1 = i0;
                while (i1 < MIN(i0 + n_nodes_chunk, gf->n_nodes)) {
                    i1 += ggml_metal_fusion_max(gf, i1);
                }
                i1 = MIN(i1, gf->n_nodes);

                id<MTLCommandBuffer> cmd_buf = [queue commandBufferWithUnretainedReferences];
                [cmd_buf retain];
                [cmd_buf enqueue];

                ggml_metal_op_t ctx_op = ggml_metal_op_init(ctx->dev, cmd_buf, gf, ctx->finfo, i0, i1,
                        ctx->use_concurrency, false, ctx->debug_graph);

                for (int idx = 0; idx < ggml_metal_op_n_nodes(ctx_op); ++idx) {
                    const int res = ggml_metal_op_encode(ctx_op, idx);
                    if (res == 0) {
                        break;
                    }

                    idx += res - 1;
                }

                ggml_metal_op_free(ctx_op);

                [cmd_buf commit];

                // checked and released by ggml_metal_synchronize
                [ctx->cmd_bufs_ext addObject:cmd_buf];

                ctx->cmd_buf_last = cmd_buf;

                i0 = i1;
            }

            return GGML_STATUS_SUCCESS;
        }

        // the main thread commits the first few commands immediately
        // cmd_buf[n_cb]
        {
            id<MTLCommandBuffer> cmd_buf = [queue commandBufferWithUnretainedReferences];
            [cmd_buf retain];

            if (ctx->cmd_bufs[n_cb].obj) {
                [ctx->cmd_bufs[n_cb].obj release];
            }
            ctx->cmd_bufs[n_cb].obj = cmd_buf;

            [cmd_buf enqueue];

            ctx->encode_async(n_cb);
        }

        // remember the command buffer for the next iteration
        ctx->cmd_buf_last = ctx->cmd_bufs[n_cb].obj;

        // prepare the rest of the command buffers asynchronously (optional)
        // cmd_buf[0.. n_cb_active)
        if (n_cb_active > 0) {
            for (int cb_idx = 0; cb_idx < n_cb_active; ++cb_idx) {
                id<MTLCommandBuffer> cmd_buf = [queue commandBufferWithUnretainedReferences];
                [cmd_buf retain];

                if (ctx->cmd_bufs[cb_idx].obj) {
                    [ctx->cmd_bufs[cb_idx].obj release];
                }
                ctx->cmd_bufs[cb_idx].obj = cmd_buf;

                // always enqueue the first two command buffers
                // enqueue all of the command buffers if we don't need to abort
                if (cb_idx < 2 || ctx->abort_callback == NULL) {
                    [cmd_buf enqueue];

                    // update the pointer to the last queued command buffer
                    // this is needed to implement synchronize()
                    ctx->cmd_buf_last = cmd_buf;
                }
            }

            dispatch_apply(n_cb_active, ctx->d_queue, ctx->encode_async);
        }

        // for debugging: block until graph is computed
        //[ctx->cmd_buf_last waitUntilCompleted];

        // enter here only when capturing in order to wait for all computation to finish
        // otherwise, we leave the graph to compute asynchronously
        if (use_capture && ctx->capture_started) {
            enum ggml_status res = GGML_STATUS_SUCCESS;

            // wait for completion and check status of each command buffer
            // needed to detect if the device ran out-of-memory for example (#1881)
            {
                id<MTLCommandBuffer> cmd_buf = ctx->cmd_bufs[n_cb].obj;
                [cmd_buf waitUntilCompleted];

                MTLCommandBufferStatus status = [cmd_buf status];
                if (status != MTLCommandBufferStatusCompleted) {
                    GGML_LOG_INFO("%s: command buffer %d failed with status %lu\n", __func__, n_cb, status);
                    if (status == MTLCommandBufferStatusError) {
                        GGML_LOG_INFO("error: %s\n", [[cmd_buf error].localizedDescription UTF8String]);
                    }

                    res = GGML_STATUS_FAILED;
                }
            }

            for (int i = 0; i < n_cb && res == GGML_STATUS_SUCCESS; ++i) {
                id<MTLCommandBuffer> cmd_buf = ctx->cmd_bufs[i].obj;
                [cmd_buf waitUntilCompleted];

                MTLCommandBufferStatus status = [cmd_buf status];
                if (status != MTLCommandBufferStatusCompleted) {
                    GGML_LOG_INFO("%s: command buffer %d failed with status %lu\n", __func__, i, status);
                    if (status == MTLCommandBufferStatusError) {
                        GGML_LOG_INFO("error: %s\n", [[cmd_buf error].localizedDescription UTF8String]);
                    }
                    res = GGML_STATUS_FAILED;
                    break;
                }

                id<MTLCommandBuffer> next_buffer = (i + 1 < n_cb ? ctx->cmd_bufs[i + 1].obj : nil);
                if (!next_buffer) {
                    continue;
                }

                const bool next_queued = ([next_buffer status] != MTLCommandBufferStatusNotEnqueued);
                if (next_queued) {
                    continue;
                }

                if (ctx->abort_callback && ctx->abort_callback(ctx->abort_callback_data)) {
                    GGML_LOG_INFO("%s: command buffer %d aborted", __func__, i);
                    res = GGML_STATUS_ABORTED;
                    break;
                }

                [next_buffer commit];
            }

            [ctx->capture_scope endScope];
            [[MTLCaptureManager sharedCaptureManager] stopCapture];

            [ctx->capture_scope release];
            ctx->capture_scope = nil;

            ctx->capture_started = false;

            if (res != GGML_STATUS_SUCCESS) {
                return res;
            }
        }
    }

    return GGML_STATUS_SUCCESS;
}

void ggml_metal_graph_optimize(ggml_metal_t ctx, struct ggml_cgraph * gf) {
    //const int64_t t_start = ggml_time_us();

    if (ctx->use_graph_optimize) {
        ggml_graph_optimize(gf);
    }

    //printf("%s: graph optimize took %.3f ms\n", __func__, (ggml_time_us() - t_start) / 1000.0);
}

void ggml_metal_event_record(ggml_metal_t ctx, ggml_metal_event_t ev) {
    @autoreleasepool {
        id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx->dev);
        id<MTLCommandBuffer> cmd_buf = [queue commandBuffer];

        ggml_metal_event_encode_signal(ev, cmd_buf);

        [cmd_buf commit];

        [ctx->cmd_bufs_ext addObject:cmd_buf];
        ctx->cmd_buf_last = cmd_buf;

        [cmd_buf retain];
    }
}

void ggml_metal_event_wait(ggml_metal_t ctx, ggml_metal_event_t ev) {
    // All contexts on the same ggml_metal_device share one strictly-FIFO MTLCommandQueue:
    // device-side ordering is already guaranteed without allocating & committing an empty CB!
    if (ggml_metal_event_same_device(ev, ctx->dev)) {
        return;
    }
    @autoreleasepool {
        id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx->dev);
        id<MTLCommandBuffer> cmd_buf = [queue commandBuffer];

        ggml_metal_event_encode_wait(ev, cmd_buf);

        [cmd_buf commit];

        [ctx->cmd_bufs_ext addObject:cmd_buf];
        ctx->cmd_buf_last = cmd_buf;

        [cmd_buf retain];
    }
}

ggml_metal_event_t ggml_metal_get_ev_cpy(ggml_metal_t ctx) {
    return ctx->ev_cpy;
}

void ggml_metal_set_n_cb(ggml_metal_t ctx, int n_cb) {
    // when fusion stats are collected the graph must be encoded by a single thread so the
    // counters are race-free; override whatever the caller requested
    if (ggml_metal_fusion_info_stats(ctx->finfo)) {
        n_cb = 0;
    }

    if (ctx->n_cb != n_cb) {
        ctx->n_cb = MIN(n_cb, GGML_METAL_MAX_COMMAND_BUFFERS);

        if (ctx->n_cb > 2) {
            GGML_LOG_WARN("%s: n_cb = %d, using n_cb > 2 is not recommended and can degrade the performance in some cases\n", __func__, n_cb);
        }
    }

    if (ctx->encode_async) {
        Block_release(ctx->encode_async);
    }

    ctx->encode_async = Block_copy(^(size_t iter) {
        const int cb_idx = iter;
        const int n_cb_l = ctx->n_cb;

        int idx_start = 0;
        int idx_end   = ctx->cb_start[0];

        if (cb_idx < n_cb_l) {
            idx_start = ctx->cb_start[cb_idx];
            idx_end   = ctx->cb_start[cb_idx + 1];
        }

        id<MTLCommandBuffer> cmd_buf = ctx->cmd_bufs[cb_idx].obj;

        ggml_metal_op_t ctx_op = ggml_metal_op_init(
            ctx->dev,
            cmd_buf,
            ctx->gf,
            ctx->finfo,
            idx_start,
            idx_end,
            ctx->use_concurrency,
            ctx->capture_compute == 0,
            ctx->debug_graph);

        for (int idx = 0; idx < ggml_metal_op_n_nodes(ctx_op); ++idx) {
            const int res = ggml_metal_op_encode(ctx_op, idx);
            if (res == 0) {
                break;
            }

            idx += res - 1;
        }

        ggml_metal_op_free(ctx_op);

        if (cb_idx < 2 || ctx->abort_callback == NULL) {
            [cmd_buf commit];
        }
    });
}

void ggml_metal_set_abort_callback(ggml_metal_t ctx, ggml_abort_callback abort_callback, void * user_data) {
    ctx->abort_callback = abort_callback;
    ctx->abort_callback_data = user_data;
}

bool ggml_metal_supports_family(ggml_metal_t ctx, int family) {
    GGML_ASSERT(ctx->dev != nil);

    id<MTLDevice> device = ggml_metal_device_get_obj(ctx->dev);

    return [device supportsFamily:(MTLGPUFamilyApple1 + family - 1)];
}

void ggml_metal_capture_next_compute(ggml_metal_t ctx) {
    ctx->capture_compute = 1;
}
