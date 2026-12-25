#import "ggml-metal-context.h"
#import "ggml-metal.h"

#import "ggml-impl.h"
#import "ggml-ane.h"
#import "ggml-mps-graph.h"
#import "ggml-backend-impl.h"

#import "ggml-metal-impl.h"
#import "ggml-metal-common.h"
#import "ggml-metal-ops.h"
#import "ggml-metal-fusion.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <objc/message.h>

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

    // ANE async co-execution state (lazy-initialized only when GGML_ANE_SHEXP=1)
    id<MTLSharedEvent>       ane_event;
    MTLSharedEventHandle   * ane_event_handle;
    void                   * ane_io_ev;
    MTLSharedEventListener * ane_listener;
    dispatch_queue_t         ane_listen_q;
    uint64_t                 ane_event_seq;
    float                  * ane_staging;
    size_t                   ane_staging_bytes;
    _Atomic bool             ane_graph_failed;
    bool                     ane_hw_warmed;

    // Public stock-Metal MPSGraph H15 ANE shared-expert offload state (lazy-initialized only when GGML_METAL_MPSGRAPH_ANE=1)
    id<MTLCommandQueue>      mps_queue;
    dispatch_queue_t         mps_dispatch_q;

    // Per-context GGML_METAL_PROFILE=2 hardware counter state (zero global static races)
    void                   * prof2_csb;
    double                   prof2_gpu_hz;
    int                      prof2_init;
    int                      prof2_call;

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

        res->ane_event         = nil;
        res->ane_event_handle  = nil;
        res->ane_io_ev         = NULL;
        res->ane_listener      = nil;
        res->ane_listen_q      = nil;
        res->ane_event_seq     = 0;
        res->ane_staging       = NULL;
        res->ane_staging_bytes = 0;

        res->pipelines_ext = ggml_metal_pipelines_init();

        return res;
    }
}

void ggml_metal_free(ggml_metal_t ctx) {
    GGML_LOG_INFO("%s: deallocating\n", __func__);

    // Strict teardown order: wait for any in-flight GPU CBs and drain ANE listeners/HW requests
    // BEFORE releasing buf_refs, cmd_bufs, SharedEvents, or ctx memory!
    if (ctx->cmd_buf_last) {
        [ctx->cmd_buf_last waitUntilCompleted];
        ctx->cmd_buf_last = nil;
    }
    if (ctx->ane_listen_q) {
        dispatch_sync(ctx->ane_listen_q, ^{});
    }
    if (ctx->ane_event) {
        ggml_ane_async_barrier();
    }
    if (ctx->ane_listen_q) {
        dispatch_sync(ctx->ane_listen_q, ^{});
    }
    if (ctx->mps_dispatch_q) {
        dispatch_sync(ctx->mps_dispatch_q, ^{});
    }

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

    if (ctx->prof2_csb) {
        [(id) ctx->prof2_csb release];
        ctx->prof2_csb = NULL;
    }

    if (ctx->pipelines_ext) {
        ggml_metal_pipelines_free(ctx->pipelines_ext);
        ctx->pipelines_ext = nil;
    }

    if (ctx->ane_io_ev) {
        ggml_ane_shared_event_release(ctx->ane_io_ev);
        ctx->ane_io_ev = NULL;
    }
    if (ctx->ane_event_handle) {
        [ctx->ane_event_handle release];
        ctx->ane_event_handle = nil;
    }
    if (ctx->ane_event) {
        [ctx->ane_event release];
        ctx->ane_event = nil;
    }
    if (ctx->ane_listener) {
        [ctx->ane_listener release];
        ctx->ane_listener = nil;
    }
    if (ctx->ane_listen_q) {
        dispatch_release(ctx->ane_listen_q);
        ctx->ane_listen_q = nil;
    }
    if (ctx->ane_staging) {
        free(ctx->ane_staging);
        ctx->ane_staging = NULL;
        ctx->ane_staging_bytes = 0;
    }
    if (ctx->mps_dispatch_q) {
        dispatch_release(ctx->mps_dispatch_q);
        ctx->mps_dispatch_q = nil;
    }
    if (ctx->mps_queue) {
        [ctx->mps_queue release];
        ctx->mps_queue = nil;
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

typedef struct {
    id<MTLSharedEvent>   ev;
    uint64_t             done_val;
    dispatch_semaphore_t sem;
    float              * staging;
    float              * dst_out;
    size_t               n_bytes;
    ggml_metal_t         ctx;
    _Atomic int          refs;
    _Atomic bool         ok;
} ggml_metal_ane_done_t;

static _Atomic bool g_ane_shexp_latched_off = false;
static _Atomic bool g_ane_df2_latched_off   = false;

static void ggml_metal_ane_done_release(ggml_metal_ane_done_t * d) {
    if (__c11_atomic_fetch_sub(&d->refs, 1, __ATOMIC_ACQ_REL) == 1) {
        dispatch_release(d->sem);
        [d->ev release];
        free(d);
    }
}

static void ggml_metal_ane_signal_done(void * userdata, bool ok) {
    ggml_metal_ane_done_t * d = (ggml_metal_ane_done_t *) userdata;
    __c11_atomic_store(&d->ok, ok, __ATOMIC_RELEASE);
    dispatch_semaphore_signal(d->sem);
    ggml_metal_ane_done_release(d);
}

static bool ggml_metal_tensor_is_f32_2d_contig(const struct ggml_tensor * t) {
    return t != NULL && t->data != NULL && t->type == GGML_TYPE_F32 &&
           t->ne[2] == 1 && t->ne[3] == 1 &&
           t->nb[0] == sizeof(float) &&
           t->nb[1] == (size_t) t->ne[0] * sizeof(float);
}

// Finds (gate_idx, up_idx, mid_idx0, mid_idx1, cur_tensor) feeding a down-projection node.
static bool ggml_metal_match_swiglu_block(
        const struct ggml_cgraph * gf,
        int                        d_idx,
        const char               * gate_substr,
        const char               * up_substr,
        int                      * out_g_idx,
        int                      * out_u_idx,
        int                      * out_m0_idx,
        int                      * out_m1_idx,
        const struct ggml_tensor ** out_cur) {
    const struct ggml_tensor * nd = gf->nodes[d_idx];
    const struct ggml_tensor * act = nd->src[1];
    if (!act) return false;

    int m0 = -1, m1 = -1;
    const struct ggml_tensor * g_t = NULL;
    const struct ggml_tensor * u_t = NULL;

    for (int i = d_idx - 1; i >= 0 && i >= d_idx - 16; --i) {
        if (gf->nodes[i] == act) { m0 = i; break; }
    }
    if (m0 < 0) return false;

    if (act->op == GGML_OP_GLU && ggml_get_glu_op(act) == GGML_GLU_OP_SWIGLU &&
        act->src[0] != NULL && act->src[1] != NULL) {
        g_t = act->src[0];
        u_t = act->src[1];
    } else if (act->op == GGML_OP_MUL && act->src[0] != NULL && act->src[1] != NULL) {
        const struct ggml_tensor * a = act->src[0];
        const struct ggml_tensor * b = act->src[1];
        if (a->op == GGML_OP_UNARY && ggml_get_unary_op(a) == GGML_UNARY_OP_SILU) {
            g_t = a->src[0]; u_t = b;
            for (int i = m0 - 1; i >= 0 && i >= m0 - 16; --i) {
                if (gf->nodes[i] == a) { m1 = i; break; }
            }
        } else if (b->op == GGML_OP_UNARY && ggml_get_unary_op(b) == GGML_UNARY_OP_SILU) {
            g_t = b->src[0]; u_t = a;
            for (int i = m0 - 1; i >= 0 && i >= m0 - 16; --i) {
                if (gf->nodes[i] == b) { m1 = i; break; }
            }
        }
    }
    if (!g_t || !u_t) return false;
    if (g_t->op != GGML_OP_MUL_MAT || u_t->op != GGML_OP_MUL_MAT) return false;
    if (!g_t->src[0] || !u_t->src[0] || g_t->src[1] != u_t->src[1]) return false;
    if (!strstr(g_t->src[0]->name, gate_substr) || !strstr(u_t->src[0]->name, up_substr)) return false;

    int g_idx = -1, u_idx = -1;
    for (int i = m0 - 1; i >= 0 && i >= m0 - 32; --i) {
        if (gf->nodes[i] == g_t) g_idx = i;
        if (gf->nodes[i] == u_t) u_idx = i;
    }
    if (g_idx < 0 || u_idx < 0) return false;

    // Verify no node outside {m0, m1, d_idx} consumes g_t, u_t, act, or m1
    for (int i = MIN(g_idx, u_idx) + 1; i < gf->n_nodes; ++i) {
        if (i == g_idx || i == u_idx || i == m0 || i == m1 || i == d_idx) continue;
        const struct ggml_tensor * n = gf->nodes[i];
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (!n->src[s]) continue;
            if (n->src[s] == g_t || n->src[s] == u_t || n->src[s] == act ||
                (m1 >= 0 && n->src[s] == gf->nodes[m1])) {
                return false;
            }
        }
    }

    *out_g_idx  = g_idx;
    *out_u_idx  = u_idx;
    *out_m0_idx = m0;
    *out_m1_idx = m1;
    *out_cur    = g_t->src[1];
    return true;
}

static void ggml_metal_ane_hw_on_error(void * userdata) {
    ggml_metal_t ctx = (ggml_metal_t) userdata;
    g_ane_shexp_latched_off = true;
    if (ctx) {
        __c11_atomic_store(&ctx->ane_graph_failed, true, __ATOMIC_RELEASE);
    }
}

// Target #3: Async ANE shared-expert (ffn_shexp) co-execution overlapped behind Metal routed MoE experts.
static bool ggml_metal_try_ane_shexp(ggml_metal_t ctx, struct ggml_cgraph * gf, id<MTLCommandQueue> queue) {
    static int env_shexp = -1;
    static int env_hw_ev = -1;
    static enum ggml_ane_weight_mode shexp_mode = GGML_ANE_MODE_DENSE;
    if (env_shexp < 0) {
        const char * ev = getenv("GGML_ANE_SHEXP");
        env_shexp = (ev && atoi(ev) > 0) ? 1 : 0;
        // Opt-in HW SharedEvent bridge (default 0, matching docs; set GGML_ANE_SHEXP_HW_EVENT=1 to enable)
        const char * hv = getenv("GGML_ANE_SHEXP_HW_EVENT");
        env_hw_ev = (hv && atoi(hv) > 0) ? 1 : 0;
        const char * mv = getenv("GGML_ANE_SHEXP_MODE");
        if (mv && strcmp(mv, "p256") == 0) {
            shexp_mode = GGML_ANE_MODE_PALETTE256;
        }
    }
    if (env_shexp == 0 || g_ane_shexp_latched_off || gf->n_nodes < 64 || !ggml_ane_available()) {
        return false;
    }

    typedef struct {
        int cur_idx;
        int d_idx;
        int wait_idx;
        const struct ggml_tensor * w_gate;
        const struct ggml_tensor * w_up;
        const struct ggml_tensor * w_down;
        const struct ggml_tensor * cur;
        struct ggml_tensor       * out;
    } shexp_job_t;

    shexp_job_t jobs[128];
    int n_jobs = 0;
    uint8_t * skip = (uint8_t *) calloc((size_t) gf->n_nodes, 1);
    if (!skip) return false;

    for (int d_idx = 0; d_idx < gf->n_nodes && n_jobs < 128; ++d_idx) {
        struct ggml_tensor * nd = gf->nodes[d_idx];
        if (nd->op != GGML_OP_MUL_MAT || !nd->src[0] || !strstr(nd->src[0]->name, "ffn_down_shexp")) {
            continue;
        }
        if (!ggml_metal_tensor_is_f32_2d_contig(nd) || nd->ne[1] < 128) {
            continue;
        }
        int g_idx = -1, u_idx = -1, m0 = -1, m1 = -1;
        const struct ggml_tensor * cur = NULL;
        if (!ggml_metal_match_swiglu_block(gf, d_idx, "ffn_gate_shexp", "ffn_up_shexp",
                                           &g_idx, &u_idx, &m0, &m1, &cur)) {
            continue;
        }
        if (!ggml_metal_tensor_is_f32_2d_contig(cur)) {
            continue;
        }
        int cur_idx = -1;
        for (int i = MIN(g_idx, u_idx) - 1; i >= 0; --i) {
            if (gf->nodes[i] == cur) { cur_idx = i; break; }
        }
        int wait_idx = -1;
        for (int i = d_idx + 1; i < gf->n_nodes; ++i) {
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                if (gf->nodes[i]->src[s] == nd) { wait_idx = i; break; }
            }
            if (wait_idx >= 0) break;
        }
        if (cur_idx < 0 || wait_idx < 0 || cur_idx + 4 >= wait_idx) {
            continue;
        }

        skip[g_idx] = 1;
        skip[u_idx] = 1;
        skip[m0]    = 1;
        if (m1 >= 0) skip[m1] = 1;
        skip[d_idx] = 1;

        jobs[n_jobs].cur_idx  = cur_idx;
        jobs[n_jobs].d_idx    = d_idx;
        jobs[n_jobs].wait_idx = wait_idx;
        jobs[n_jobs].w_gate   = gf->nodes[g_idx]->src[0];
        jobs[n_jobs].w_up     = gf->nodes[u_idx]->src[0];
        jobs[n_jobs].w_down   = nd->src[0];
        jobs[n_jobs].cur      = cur;
        jobs[n_jobs].out      = nd;
        n_jobs++;
    }

    if (n_jobs == 0) {
        free(skip);
        return false;
    }

    // Pre-bundle all shared-expert layers into multi-procedure ANE models (40 layers -> 2 ANE slots total!)
    {
        const struct ggml_tensor * gs[128];
        const struct ggml_tensor * us[128];
        const struct ggml_tensor * ds[128];
        for (int k = 0; k < n_jobs; ++k) {
            gs[k] = jobs[k].w_gate;
            us[k] = jobs[k].w_up;
            ds[k] = jobs[k].w_down;
        }
        if (!ggml_ane_swiglu_ffn_prewarm_batch(gs, us, ds, (size_t) n_jobs, 512, shexp_mode)) {
            free(skip);
            return false;
        }
    }

    if (!ctx->ane_event) {
        id<MTLDevice> dev_obj = ggml_metal_device_get_obj(ctx->dev);
        id<MTLSharedEvent> ev_new = [dev_obj newSharedEvent];
        dispatch_queue_attr_t qa = dispatch_queue_attr_make_with_qos_class(
            DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INTERACTIVE, 0);
        dispatch_queue_t lq_new = ctx->ane_listen_q ? ctx->ane_listen_q : dispatch_queue_create("com.ggml.metal.ane.listen", qa);
        MTLSharedEventListener * ls_new = ctx->ane_listener ? ctx->ane_listener : (lq_new ? [[MTLSharedEventListener alloc] initWithDispatchQueue:lq_new] : nil);
        if (!ev_new || !lq_new || !ls_new) {
            if (ev_new) [ev_new release];
            if (ls_new && !ctx->ane_listener) [ls_new release];
            if (lq_new && !ctx->ane_listen_q) dispatch_release(lq_new);
            free(skip);
            return false;
        }
        ctx->ane_event    = ev_new;
        ctx->ane_listen_q = lq_new;
        ctx->ane_listener = ls_new;
        // Patch 0099: Bridge MTLSharedEvent Mach port -> IOSurfaceSharedEvent for zero-CPU-bounce HW handoff
        if ([ctx->ane_event respondsToSelector:@selector(newSharedEventHandle)]) {
            MTLSharedEventHandle * h = [ctx->ane_event newSharedEventHandle];
            if (h && [h respondsToSelector:@selector(eventPort)]) {
                uint32_t port = ((uint32_t(*)(id, SEL)) objc_msgSend)(h, @selector(eventPort));
                void * io_ev = ggml_ane_shared_event_from_mtl_port(port);
                if (io_ev) {
                    ctx->ane_event_handle = h;
                    ctx->ane_io_ev = io_ev;
                } else {
                    [h release];
                }
            } else if (h) {
                [h release];
            }
        }
    }

    // Map trigger (after cur_idx), copy-commit (after d_idx's prior GPU ops, right before wait_idx)
    int * trig_job = (int *) malloc((size_t) gf->n_nodes * sizeof(int));
    int * wait_job = (int *) malloc((size_t) gf->n_nodes * sizeof(int));
    if (!trig_job || !wait_job) {
        free(trig_job);
        free(wait_job);
        free(skip);
        return false;
    }
    for (int i = 0; i < gf->n_nodes; ++i) { trig_job[i] = -1; wait_job[i] = -1; }
    int max_wait_idx = -1;
    for (int k = 0; k < n_jobs; ++k) {
        // Reject duplicate/overlapping trigger or wait indices across ALL prior jobs for sequential staging safety
        if (trig_job[jobs[k].cur_idx] >= 0 || wait_job[jobs[k].wait_idx] >= 0 ||
            (max_wait_idx >= 0 && jobs[k].cur_idx < max_wait_idx)) {
            free(trig_job);
            free(wait_job);
            free(skip);
            return false;
        }
        trig_job[jobs[k].cur_idx]  = k;
        wait_job[jobs[k].wait_idx] = k;
        if (jobs[k].wait_idx > max_wait_idx) max_wait_idx = jobs[k].wait_idx;
    }

    // Reuse ONE persistent staging buffer across sequential layers (0 malloc/free/page-faults per layer!)
    size_t max_staging = 0;
    for (int k = 0; k < n_jobs; ++k) {
        size_t nb = (size_t) jobs[k].out->ne[0] * (size_t) jobs[k].out->ne[1] * sizeof(float);
        if (nb > max_staging) max_staging = nb;
    }
    if (ctx->ane_staging_bytes < max_staging) {
        // Strict drain order (listener -> ANE -> listener) before reallocating staging buffer
        if (ctx->ane_listen_q) {
            dispatch_sync(ctx->ane_listen_q, ^{});
        }
        ggml_ane_async_barrier();
        if (ctx->ane_listen_q) {
            dispatch_sync(ctx->ane_listen_q, ^{});
        }
        float * new_buf = (float *) malloc(max_staging);
        if (!new_buf) {
            free(trig_job);
            free(wait_job);
            free(skip);
            return false;
        }
        free(ctx->ane_staging);
        ctx->ane_staging = new_buf;
        ctx->ane_staging_bytes = max_staging;
    }

    uint64_t * sig_in   = (uint64_t *) malloc((size_t) n_jobs * sizeof(uint64_t));
    uint64_t * sig_copy = (uint64_t *) malloc((size_t) n_jobs * sizeof(uint64_t));
    uint64_t * sig_out  = (uint64_t *) malloc((size_t) n_jobs * sizeof(uint64_t));
    ggml_metal_ane_done_t ** job_states = (ggml_metal_ane_done_t **) calloc((size_t) n_jobs, sizeof(ggml_metal_ane_done_t *));
    if (!sig_in || !sig_copy || !sig_out || !job_states) {
        free(job_states);
        free(sig_in);
        free(sig_copy);
        free(sig_out);
        free(trig_job);
        free(wait_job);
        free(skip);
        return false;
    }
    // Patch 0099/0109: Opt-in zero-CPU-bounce Hardware SharedEvent GPU <-> ANE bridge (single-tile n_tokens <= 512)
    bool use_hw_ev = (env_hw_ev != 0 && ctx->ane_io_ev != NULL && n_jobs <= 128);
    struct ggml_ane_hw_io hw_ios[128];
    struct ggml_metal_pipeline_with_params pipe_ane_pack   = { 0 };
    struct ggml_metal_pipeline_with_params pipe_ane_unpack = { 0 };
    if (use_hw_ev) {
        for (int k = 0; k < n_jobs; ++k) {
            if (jobs[k].cur->ne[1] > 512 ||
                !ggml_ane_swiglu_ffn_get_hw_io(jobs[k].w_gate, jobs[k].w_up, jobs[k].w_down, 512, shexp_mode, &hw_ios[k])) {
                use_hw_ev = false;
                break;
            }
        }
        if (use_hw_ev) {
            pipe_ane_pack   = ggml_metal_library_get_pipeline_ane_io(ctx->lib, false);
            pipe_ane_unpack = ggml_metal_library_get_pipeline_ane_io(ctx->lib, true);
            if (!pipe_ane_pack.pipeline || !pipe_ane_unpack.pipeline) {
                use_hw_ev = false;
            }
        }
    }

    for (int k = 0; k < n_jobs; ++k) {
        sig_in[k]   = ++ctx->ane_event_seq;
        sig_copy[k] = ++ctx->ane_event_seq;
        sig_out[k]  = ++ctx->ane_event_seq;
        if (!use_hw_ev) {
            ggml_metal_ane_done_t * st = (ggml_metal_ane_done_t *) calloc(1, sizeof(ggml_metal_ane_done_t));
            if (!st) {
                for (int j = 0; j < k; ++j) {
                    dispatch_release(job_states[j]->sem);
                    [job_states[j]->ev release];
                    free(job_states[j]);
                }
                free(job_states);
                free(sig_in);
                free(sig_copy);
                free(sig_out);
                free(trig_job);
                free(wait_job);
                free(skip);
                return false;
            }
            st->ev       = [ctx->ane_event retain];
            st->done_val = sig_out[k];
            st->sem      = dispatch_semaphore_create(0);
            st->n_bytes  = (size_t) jobs[k].out->ne[0] * (size_t) jobs[k].out->ne[1] * sizeof(float);
            st->staging  = ctx->ane_staging;
            st->dst_out  = (float *) jobs[k].out->data;
            st->ctx      = ctx;
            __c11_atomic_init(&st->refs, 2); // 1 for ANE completion callback + 1 for copy listener
            __c11_atomic_init(&st->ok, false);
            job_states[k] = st;
        }
    }
    id<MTLDevice> dev_obj = ggml_metal_device_get_obj(ctx->dev);
    uint64_t prev_hw_sig_out = 0;
    bool hw_failed = false;

    id<MTLCommandBuffer> cmd_buf = [queue commandBufferWithUnretainedReferences];
    [cmd_buf retain];
    [cmd_buf enqueue];

    int i = 0;
    while (i < gf->n_nodes) {
        if (skip[i]) {
            i++;
            continue;
        }
        if (wait_job[i] >= 0) {
            const int k = wait_job[i];
            if (use_hw_ev) {
                const shexp_job_t job = jobs[k];
                [cmd_buf commit];
                [ctx->cmd_bufs_ext addObject:cmd_buf];
                ctx->cmd_buf_last = cmd_buf;

                cmd_buf = [queue commandBufferWithUnretainedReferences];
                [cmd_buf retain];
                [cmd_buf enqueue];
                [cmd_buf encodeWaitForEvent:ctx->ane_event value:sig_out[k]];

                // Zero-copy Metal unpack directly from H15 ANE output IOSurface -> job.out!
                id<MTLBuffer> mtl_out = [dev_obj newBufferWithBytesNoCopy:hw_ios[k].out_base
                                                                   length:hw_ios[k].out_bytes
                                                                  options:MTLResourceStorageModeShared
                                                              deallocator:nil];
                struct ggml_metal_buffer_id bid_dst = ggml_metal_get_buffer_id(job.out);
                if (mtl_out && bid_dst.metal) {
                    struct { int32_t K; int32_t n_tok; int32_t w_tile; int32_t row_stride_h; } kargs = {
                        (int32_t) job.out->ne[0], (int32_t) job.out->ne[1],
                        hw_ios[k].w_tile, hw_ios[k].row_stride_h
                    };
                    struct ggml_metal_buffer_id bid_ane = { mtl_out, 0 };
                    ggml_metal_encoder_t enc = ggml_metal_encoder_init(cmd_buf, false);
                    ggml_metal_encoder_set_pipeline(enc, pipe_ane_unpack);
                    ggml_metal_encoder_set_bytes(enc, &kargs, sizeof(kargs), 0);
                    ggml_metal_encoder_set_buffer(enc, bid_ane, 1);
                    ggml_metal_encoder_set_buffer(enc, bid_dst, 2);
                    ggml_metal_encoder_dispatch_threadgroups(enc,
                        (kargs.n_tok + 15) / 16, (kargs.K + 15) / 16, 1, 16, 16, 1);
                    ggml_metal_encoder_end_encoding(enc);
                    ggml_metal_encoder_free(enc);
                    [ctx->buf_refs addObject:mtl_out];
                    [mtl_out release];
                } else {
                    if (mtl_out) [mtl_out release];
                    g_ane_shexp_latched_off = true;
                    __c11_atomic_store(&ctx->ane_graph_failed, true, __ATOMIC_RELEASE);
                }
            } else {
                ggml_metal_ane_done_t * st = job_states[k];
                const uint64_t v_copy = sig_copy[k];
                [ctx->ane_event notifyListener:ctx->ane_listener atValue:v_copy block:^(id<MTLSharedEvent> _Nonnull e, uint64_t value) {
                    (void) e; (void) value;
                    long wait_rc = dispatch_semaphore_wait(st->sem, dispatch_time(DISPATCH_TIME_NOW, 5LL * NSEC_PER_SEC));
                    if (wait_rc == 0 && __c11_atomic_load(&st->ok, __ATOMIC_ACQUIRE)) {
                        memcpy(st->dst_out, st->staging, st->n_bytes);
                    } else {
                        GGML_LOG_WARN("[ggml-ane] shexp async %s; latching GGML_ANE_SHEXP off (non-sticky metal recovery)\n",
                                      wait_rc != 0 ? "timed out" : "failed");
                        g_ane_shexp_latched_off = true;
                        __c11_atomic_store(&st->ctx->ane_graph_failed, true, __ATOMIC_RELEASE);
                    }
                    st->ev.signaledValue = st->done_val;
                    ggml_metal_ane_done_release(st);
                }];
                [cmd_buf encodeSignalEvent:ctx->ane_event value:v_copy];
                [cmd_buf commit];
                [ctx->cmd_bufs_ext addObject:cmd_buf];
                ctx->cmd_buf_last = cmd_buf;

                cmd_buf = [queue commandBufferWithUnretainedReferences];
                [cmd_buf retain];
                [cmd_buf enqueue];
                [cmd_buf encodeWaitForEvent:ctx->ane_event value:sig_out[k]];
            }
        }
        int seg_end = i + 1;
        while (seg_end < gf->n_nodes && !skip[seg_end] && wait_job[seg_end] < 0 && trig_job[seg_end - 1] < 0) {
            seg_end++;
        }
        ggml_metal_op_t ctx_op = ggml_metal_op_init(ctx->dev, cmd_buf, gf, ctx->finfo, i, seg_end,
                ctx->use_concurrency, false, ctx->debug_graph);
        for (int idx = 0; idx < ggml_metal_op_n_nodes(ctx_op); ++idx) {
            const int res = ggml_metal_op_encode(ctx_op, idx);
            if (res == 0) break;
            idx += res - 1;
        }
        ggml_metal_op_free(ctx_op);

        if (trig_job[seg_end - 1] >= 0) {
            const int k = trig_job[seg_end - 1];
            const shexp_job_t job = jobs[k];
            const uint64_t v_in = sig_in[k];
            if (use_hw_ev) {
                // Serialize slot-0 HW requests so two FWToFWSignal submissions never collide on in_s[0]/out_s[0]
                if (prev_hw_sig_out > 0 && !hw_failed) {
                    if (!ggml_ane_shared_event_wait(ctx->ane_io_ev, prev_hw_sig_out, 5000)) {
                        // Unblock earlier GPU wait on prev_hw_sig_out so the command queue never hangs
                        ctx->ane_event.signaledValue = prev_hw_sig_out;
                        hw_failed = true;
                        g_ane_shexp_latched_off = true;
                        __c11_atomic_store(&ctx->ane_graph_failed, true, __ATOMIC_RELEASE);
                    }
                }
                // Zero-copy Metal pack directly from job.cur -> H15 ANE input IOSurface, then HW signal!
                id<MTLBuffer> mtl_in = !hw_failed ? [dev_obj newBufferWithBytesNoCopy:hw_ios[k].in_base
                                                                               length:hw_ios[k].in_bytes
                                                                              options:MTLResourceStorageModeShared
                                                                          deallocator:nil] : nil;
                struct ggml_metal_buffer_id bid_src = ggml_metal_get_buffer_id((struct ggml_tensor *) (uintptr_t) job.cur);
                bool sub_ok = false;
                if (!hw_failed && mtl_in && bid_src.metal) {
                    struct { int32_t K; int32_t n_tok; int32_t w_tile; int32_t row_stride_h; } kargs = {
                        (int32_t) job.cur->ne[0], (int32_t) job.cur->ne[1],
                        hw_ios[k].w_tile, hw_ios[k].row_stride_h
                    };
                    struct ggml_metal_buffer_id bid_ane = { mtl_in, 0 };
                    ggml_metal_encoder_t enc = ggml_metal_encoder_init(cmd_buf, false);
                    ggml_metal_encoder_set_pipeline(enc, pipe_ane_pack);
                    ggml_metal_encoder_set_bytes(enc, &kargs, sizeof(kargs), 0);
                    ggml_metal_encoder_set_buffer(enc, bid_src, 1);
                    ggml_metal_encoder_set_buffer(enc, bid_ane, 2);
                    ggml_metal_encoder_dispatch_threadgroups(enc,
                        (kargs.w_tile + 15) / 16, (kargs.K + 15) / 16, 1, 16, 16, 1);
                    ggml_metal_encoder_end_encoding(enc);
                    ggml_metal_encoder_free(enc);
                    [ctx->buf_refs addObject:mtl_in];
                    [mtl_in release];
                    [cmd_buf encodeSignalEvent:ctx->ane_event value:v_in];
                    [cmd_buf commit];
                    // First-cold-layer guard: let GPU finish paging weights before arming ANE's ~3s FWToFWSignal watchdog
                    if (!ctx->ane_hw_warmed) {
                        [cmd_buf waitUntilCompleted];
                        ctx->ane_hw_warmed = true;
                    }
                    sub_ok = ggml_ane_swiglu_ffn_submit_hw_event(
                        job.w_gate, job.w_up, job.w_down, 512, shexp_mode,
                        ctx->ane_io_ev, v_in, sig_out[k], ggml_metal_ane_hw_on_error, ctx);
                    if (sub_ok) {
                        prev_hw_sig_out = sig_out[k];
                    } else {
                        // Drain prior GPU CB & ANE work BEFORE advancing signaledValue so we never jump ahead
                        [cmd_buf waitUntilCompleted];
                        ggml_ane_async_barrier();
                        ctx->ane_event.signaledValue = sig_out[k];
                        hw_failed = true;
                        g_ane_shexp_latched_off = true;
                        __c11_atomic_store(&ctx->ane_graph_failed, true, __ATOMIC_RELEASE);
                    }
                } else {
                    if (mtl_in) [mtl_in release];
                    // Advance sig_out[k] strictly in GPU FIFO order (never CPU jump-ahead)
                    [cmd_buf encodeSignalEvent:ctx->ane_event value:sig_out[k]];
                    [cmd_buf commit];
                    hw_failed = true;
                    g_ane_shexp_latched_off = true;
                    __c11_atomic_store(&ctx->ane_graph_failed, true, __ATOMIC_RELEASE);
                }
                [ctx->cmd_bufs_ext addObject:cmd_buf];
                ctx->cmd_buf_last = cmd_buf;

                cmd_buf = [queue commandBufferWithUnretainedReferences];
                [cmd_buf retain];
                [cmd_buf enqueue];
            } else {
                ggml_metal_ane_done_t * st = job_states[k];
                [ctx->ane_event notifyListener:ctx->ane_listener atValue:v_in block:^(id<MTLSharedEvent> _Nonnull e, uint64_t value) {
                    (void) e; (void) value;
                    if (!ggml_ane_swiglu_ffn_submit_async(job.w_gate, job.w_up, job.w_down,
                            (const float *) job.cur->data, st->staging,
                            job.cur->ne[1], 512, shexp_mode, ggml_metal_ane_signal_done, st)) {
                        ggml_metal_ane_signal_done(st, false);
                    }
                }];
                [cmd_buf encodeSignalEvent:ctx->ane_event value:v_in];
                [cmd_buf commit];
                [ctx->cmd_bufs_ext addObject:cmd_buf];
                ctx->cmd_buf_last = cmd_buf;

                cmd_buf = [queue commandBufferWithUnretainedReferences];
                [cmd_buf retain];
                [cmd_buf enqueue];
            }
        }
        i = seg_end;
    }

    [cmd_buf commit];
    [ctx->cmd_bufs_ext addObject:cmd_buf];
    ctx->cmd_buf_last = cmd_buf;

    free(job_states);
    free(sig_in);
    free(sig_copy);
    free(sig_out);
    free(trig_job);
    free(wait_job);
    free(skip);
    return true;
}

// Patch 0110: Public stock-Metal MPSGraph H15 ANE shared-expert offload (opt-in GGML_METAL_MPSGRAPH_ANE=1).
// Zero private frameworks: MPSGraph auto-offloads FP16 SwiGLU >= ~6 GFLOP (M >= 512) directly onto H15 ANE,
// overlapping behind Metal G15S GPU routed MoE experts!
static _Atomic bool g_mps_graph_shexp_latched_off = false;

static bool ggml_metal_tensor_is_shared_cpu_visible(const struct ggml_tensor * t) {
    if (!t || !t->data) return false;
    struct ggml_metal_buffer_id bid = ggml_metal_get_buffer_id((struct ggml_tensor *) (uintptr_t) t);
    id<MTLBuffer> buf = (id<MTLBuffer>) bid.metal;
    if (!buf || buf.storageMode != MTLStorageModeShared) return false;
    const uint8_t * base = (const uint8_t *) [buf contents];
    if (!base) return false;
    return (const uint8_t *) t->data == base + bid.offs;
}

static bool ggml_metal_tensor_ranges_overlap(const struct ggml_tensor * a, const struct ggml_tensor * b) {
    if (!a || !b || !a->data || !b->data) return false;
    const uintptr_t a0 = (uintptr_t) a->data;
    const uintptr_t a1 = a0 + ggml_nbytes(a);
    const uintptr_t b0 = (uintptr_t) b->data;
    const uintptr_t b1 = b0 + ggml_nbytes(b);
    return a0 < b1 && b0 < a1;
}

// Returns: 0 = not matched (run normal Metal), 1 = handled OK, -1 = eval failed (latched off; fail this graph once).
static int ggml_metal_try_mps_graph_shexp(ggml_metal_t ctx, struct ggml_cgraph * gf, id<MTLCommandQueue> queue) {
    if (!ggml_mps_graph_ane_enabled() ||
        __c11_atomic_load(&g_mps_graph_shexp_latched_off, __ATOMIC_ACQUIRE) ||
        gf->n_nodes < 64) {
        return 0;
    }

    typedef struct {
        int cur_idx;
        int d_idx;
        int wait_idx;
        const struct ggml_tensor * w_gate;
        const struct ggml_tensor * w_up;
        const struct ggml_tensor * w_down;
        const struct ggml_tensor * cur;
        struct ggml_tensor       * out;
    } mps_shexp_job_t;

    mps_shexp_job_t jobs[128];
    int n_jobs = 0;
    uint8_t * skip = (uint8_t *) calloc((size_t) gf->n_nodes, 1);
    if (!skip) return 0;

    for (int d_idx = 0; d_idx < gf->n_nodes && n_jobs < 128; ++d_idx) {
        struct ggml_tensor * nd = gf->nodes[d_idx];
        if (nd->op != GGML_OP_MUL_MAT || !nd->src[0] || !strstr(nd->src[0]->name, "ffn_down_shexp")) {
            continue;
        }
        if (!ggml_metal_tensor_is_f32_2d_contig(nd) || !ggml_metal_tensor_is_shared_cpu_visible(nd)) {
            continue;
        }
        int g_idx = -1, u_idx = -1, m0 = -1, m1 = -1;
        const struct ggml_tensor * cur = NULL;
        if (!ggml_metal_match_swiglu_block(gf, d_idx, "ffn_gate_shexp", "ffn_up_shexp",
                                           &g_idx, &u_idx, &m0, &m1, &cur)) {
            continue;
        }
        if (!ggml_metal_tensor_is_f32_2d_contig(cur) || !ggml_metal_tensor_is_shared_cpu_visible(cur)) {
            continue;
        }
        const struct ggml_tensor * w_gate = gf->nodes[g_idx]->src[0];
        const struct ggml_tensor * w_up   = gf->nodes[u_idx]->src[0];
        const struct ggml_tensor * w_down = nd->src[0];
        if (!ggml_metal_tensor_is_shared_cpu_visible(w_gate) ||
            !ggml_metal_tensor_is_shared_cpu_visible(w_up)   ||
            !ggml_metal_tensor_is_shared_cpu_visible(w_down)) {
            continue;
        }
        if (!ggml_mps_graph_swiglu_eligible(w_gate, w_up, w_down, nd->ne[1])) {
            continue;
        }
        int cur_idx = -1;
        for (int i = MIN(g_idx, u_idx) - 1; i >= 0; --i) {
            if (gf->nodes[i] == cur) { cur_idx = i; break; }
        }
        int wait_idx = -1;
        for (int i = d_idx + 1; i < gf->n_nodes; ++i) {
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                if (gf->nodes[i]->src[s] == nd) { wait_idx = i; break; }
            }
            if (wait_idx >= 0) break;
        }
        if (cur_idx < 0 || wait_idx < 0 || cur_idx + 4 >= wait_idx) {
            continue;
        }
        // Guard against graph-allocator aliasing of cur or out while routed experts overlap on GPU
        bool alias_conflict = ggml_metal_tensor_ranges_overlap(cur, nd);
        for (int i = cur_idx + 1; !alias_conflict && i < wait_idx; ++i) {
            if (i == g_idx || i == u_idx || i == m0 || i == m1 || i == d_idx) continue;
            const struct ggml_tensor * n = gf->nodes[i];
            if (ggml_op_is_empty(n->op) || ggml_is_empty(n)) continue;
            if (ggml_metal_tensor_ranges_overlap(cur, n) || ggml_metal_tensor_ranges_overlap(nd, n)) {
                alias_conflict = true;
            }
        }
        if (alias_conflict) {
            continue;
        }

        skip[g_idx] = 1;
        skip[u_idx] = 1;
        skip[m0]    = 1;
        if (m1 >= 0) skip[m1] = 1;
        skip[d_idx] = 1;

        jobs[n_jobs].cur_idx  = cur_idx;
        jobs[n_jobs].d_idx    = d_idx;
        jobs[n_jobs].wait_idx = wait_idx;
        jobs[n_jobs].w_gate   = w_gate;
        jobs[n_jobs].w_up     = w_up;
        jobs[n_jobs].w_down   = w_down;
        jobs[n_jobs].cur      = cur;
        jobs[n_jobs].out      = nd;
        n_jobs++;
    }

    if (n_jobs == 0) {
        free(skip);
        return 0;
    }

    int * trig_job = (int *) malloc((size_t) gf->n_nodes * sizeof(int));
    int * wait_job = (int *) malloc((size_t) gf->n_nodes * sizeof(int));
    if (!trig_job || !wait_job) {
        free(trig_job);
        free(wait_job);
        free(skip);
        return 0;
    }
    for (int i = 0; i < gf->n_nodes; ++i) { trig_job[i] = -1; wait_job[i] = -1; }
    int max_wait_idx = -1;
    for (int k = 0; k < n_jobs; ++k) {
        if (trig_job[jobs[k].cur_idx] >= 0 || wait_job[jobs[k].wait_idx] >= 0 ||
            (max_wait_idx >= 0 && jobs[k].cur_idx < max_wait_idx)) {
            free(trig_job);
            free(wait_job);
            free(skip);
            return 0;
        }
        trig_job[jobs[k].cur_idx]  = k;
        wait_job[jobs[k].wait_idx] = k;
        if (jobs[k].wait_idx > max_wait_idx) max_wait_idx = jobs[k].wait_idx;
    }

    id<MTLDevice> dev_obj = ggml_metal_device_get_obj(ctx->dev);
    if (!ctx->mps_queue) {
        ctx->mps_queue = [dev_obj newCommandQueue];
    }
    if (!ctx->mps_dispatch_q) {
        dispatch_queue_attr_t qa = dispatch_queue_attr_make_with_qos_class(
            DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INTERACTIVE, 0);
        ctx->mps_dispatch_q = dispatch_queue_create("com.ggml.metal.mpsgraph.ane", qa);
    }
    if (!ctx->mps_queue || !ctx->mps_dispatch_q) {
        free(trig_job);
        free(wait_job);
        free(skip);
        return 0;
    }

    id<MTLCommandQueue> mps_queue = ctx->mps_queue;
    dispatch_queue_t    mps_q     = ctx->mps_dispatch_q;
    dispatch_group_t    job_grps[128] = { 0 };
    _Atomic int         job_ok[128];
    bool                job_waited[128] = { false };
    for (int k = 0; k < n_jobs; ++k) {
        job_grps[k] = dispatch_group_create();
        __c11_atomic_init(&job_ok[k], 0);
    }

    bool any_failed = false;
    id<MTLCommandBuffer> cmd_buf = [queue commandBufferWithUnretainedReferences];
    [cmd_buf retain];
    [cmd_buf enqueue];

    int i = 0;
    while (i < gf->n_nodes) {
        if (skip[i]) {
            i++;
            continue;
        }
        if (wait_job[i] >= 0) {
            const int k = wait_job[i];
            [cmd_buf commit];
            [ctx->cmd_bufs_ext addObject:cmd_buf];
            ctx->cmd_buf_last = cmd_buf;

            dispatch_group_wait(job_grps[k], DISPATCH_TIME_FOREVER);
            job_waited[k] = true;
            if (__c11_atomic_load(&job_ok[k], __ATOMIC_ACQUIRE) != 1) {
                any_failed = true;
            }

            cmd_buf = [queue commandBufferWithUnretainedReferences];
            [cmd_buf retain];
            [cmd_buf enqueue];
        }
        int seg_end = i + 1;
        while (seg_end < gf->n_nodes && !skip[seg_end] && wait_job[seg_end] < 0 && trig_job[seg_end - 1] < 0) {
            seg_end++;
        }
        ggml_metal_op_t ctx_op = ggml_metal_op_init(ctx->dev, cmd_buf, gf, ctx->finfo, i, seg_end,
                ctx->use_concurrency, false, ctx->debug_graph);
        for (int idx = 0; idx < ggml_metal_op_n_nodes(ctx_op); ++idx) {
            const int res = ggml_metal_op_encode(ctx_op, idx);
            if (res == 0) break;
            idx += res - 1;
        }
        ggml_metal_op_free(ctx_op);

        if (trig_job[seg_end - 1] >= 0) {
            const int k = trig_job[seg_end - 1];
            const mps_shexp_job_t job = jobs[k];
            dispatch_group_t grp = job_grps[k];
            _Atomic int * ok_ptr = &job_ok[k];
            dispatch_group_enter(grp);
            [cmd_buf addCompletedHandler:^(id<MTLCommandBuffer> cb) {
                const bool cb_ok = (cb.status == MTLCommandBufferStatusCompleted);
                dispatch_async(mps_q, ^{
                    bool ok = false;
                    if (cb_ok && !__c11_atomic_load(&g_mps_graph_shexp_latched_off, __ATOMIC_ACQUIRE)) {
                        ok = ggml_mps_graph_swiglu_f32(
                            (__bridge void *) dev_obj,
                            (__bridge void *) mps_queue,
                            job.w_gate, job.w_up, job.w_down,
                            (const float *) job.cur->data,
                            (float *) job.out->data,
                            job.cur->ne[1]);
                    }
                    __c11_atomic_store(ok_ptr, ok ? 1 : -1, __ATOMIC_RELEASE);
                    dispatch_group_leave(grp);
                });
            }];
            [cmd_buf commit];
            [ctx->cmd_bufs_ext addObject:cmd_buf];
            ctx->cmd_buf_last = cmd_buf;

            cmd_buf = [queue commandBufferWithUnretainedReferences];
            [cmd_buf retain];
            [cmd_buf enqueue];
        }
        i = seg_end;
    }

    [cmd_buf commit];
    [ctx->cmd_bufs_ext addObject:cmd_buf];
    ctx->cmd_buf_last = cmd_buf;

    for (int k = 0; k < n_jobs; ++k) {
        if (!job_waited[k]) {
            dispatch_group_wait(job_grps[k], DISPATCH_TIME_FOREVER);
            if (__c11_atomic_load(&job_ok[k], __ATOMIC_ACQUIRE) != 1) {
                any_failed = true;
            }
        }
        dispatch_release(job_grps[k]);
    }

    free(trig_job);
    free(wait_job);
    free(skip);

    if (any_failed) {
        GGML_LOG_WARN("[ggml-mps-graph] shexp ANE offload failed; latching GGML_METAL_MPSGRAPH_ANE off (non-sticky Metal recovery)\n");
        __c11_atomic_store(&g_mps_graph_shexp_latched_off, true, __ATOMIC_RELEASE);
        return -1;
    }
    return 1;
}

// Target #1: DFlash2 drafter heavy dense projection & fused SwiGLU ANE offload (opt-in GGML_ANE_DFLASH2=1).
// Returns: 0 = not handled (run on Metal), 1 = handled OK, -1 = ANE eval failed (latched off; fail this graph only).
static int ggml_metal_try_ane_dflash2(ggml_metal_t ctx, struct ggml_cgraph * gf, id<MTLCommandQueue> queue) {
    static int env_df2 = -1;
    static enum ggml_ane_weight_mode df2_mode = GGML_ANE_MODE_PALETTE256;
    if (env_df2 < 0) {
        const char * ev = getenv("GGML_ANE_DFLASH2");
        env_df2 = (ev && atoi(ev) > 0) ? 1 : 0;
        const char * pv = getenv("GGML_ANE_DFLASH2_PALETTE");
        if (pv && atoi(pv) == 16) {
            df2_mode = GGML_ANE_MODE_PALETTE16;
        }
    }
    if (env_df2 == 0 || g_ane_df2_latched_off || gf->n_nodes > 800 || !ggml_ane_available()) {
        return 0;
    }

    typedef struct {
        int  kind; // 1 = single MUL_MAT (fc), 2 = fused SwiGLU FFN
        int  exec_at;
        const struct ggml_tensor * w0;
        const struct ggml_tensor * w1;
        const struct ggml_tensor * w2;
        const struct ggml_tensor * x;
        struct ggml_tensor       * out;
    } df2_job_t;

    df2_job_t jobs[32];
    int n_jobs = 0;
    uint8_t * skip = (uint8_t *) calloc((size_t) gf->n_nodes, 1);
    int * exec_map = (int *) malloc((size_t) gf->n_nodes * sizeof(int));
    if (!skip || !exec_map) { free(skip); free(exec_map); return 0; }
    for (int i = 0; i < gf->n_nodes; ++i) exec_map[i] = -1;

    for (int idx = 0; idx < gf->n_nodes && n_jobs < 32; ++idx) {
        struct ggml_tensor * nd = gf->nodes[idx];
        if (nd->op != GGML_OP_MUL_MAT || !nd->src[0] || !nd->src[1]) continue;
        if (!ggml_metal_tensor_is_f32_2d_contig(nd) || !ggml_metal_tensor_is_f32_2d_contig(nd->src[1])) continue;
        if (nd->ne[1] < 1 || nd->ne[1] > 32) continue;

        if (strcmp(nd->src[0]->name, "fc.weight") == 0 && nd->src[0]->ne[0] >= 4096) {
            skip[idx] = 1;
            exec_map[idx] = n_jobs;
            jobs[n_jobs++] = (df2_job_t) { 1, idx, nd->src[0], NULL, NULL, nd->src[1], nd };
        } else if (strstr(nd->src[0]->name, "ffn_down.weight") != NULL &&
                   strstr(nd->src[0]->name, "shexp") == NULL &&
                   nd->src[0]->ne[0] >= 4096 && nd->src[0]->ne[1] >= 1024) {
            int g_idx = -1, u_idx = -1, m0 = -1, m1 = -1;
            const struct ggml_tensor * cur = NULL;
            if (ggml_metal_match_swiglu_block(gf, idx, "ffn_gate.weight", "ffn_up.weight",
                                              &g_idx, &u_idx, &m0, &m1, &cur) &&
                ggml_metal_tensor_is_f32_2d_contig(cur)) {
                skip[g_idx] = 1;
                skip[u_idx] = 1;
                skip[m0]    = 1;
                if (m1 >= 0) skip[m1] = 1;
                skip[idx]   = 1;
                exec_map[idx] = n_jobs;
                jobs[n_jobs++] = (df2_job_t) { 2, idx, gf->nodes[g_idx]->src[0], gf->nodes[u_idx]->src[0], nd->src[0], cur, nd };
            }
        }
    }

    if (n_jobs == 0) {
        free(skip);
        free(exec_map);
        return 0;
    }

    // Pre-bundle DFlash2 FFN layers into 2 multi-procedure ANE models (5 layers -> 2 ANE slots)
    {
        const struct ggml_tensor * gs[32];
        const struct ggml_tensor * us[32];
        const struct ggml_tensor * ds[32];
        int n_ffn = 0;
        for (int k = 0; k < n_jobs; ++k) {
            if (jobs[k].kind == 2) {
                gs[n_ffn] = jobs[k].w0;
                us[n_ffn] = jobs[k].w1;
                ds[n_ffn] = jobs[k].w2;
                n_ffn++;
            }
        }
        if (n_ffn > 0 && !ggml_ane_swiglu_ffn_prewarm_batch(gs, us, ds, (size_t) n_ffn, 32, GGML_ANE_MODE_DENSE)) {
            free(skip);
            free(exec_map);
            return 0;
        }
    }

    int i = 0;
    while (i < gf->n_nodes) {
        if (exec_map[i] >= 0) {
            const df2_job_t * j = &jobs[exec_map[i]];
            if (ctx->cmd_buf_last) {
                ggml_metal_wait_cmd_buf(ctx->cmd_buf_last, ctx->spin_wait_ns);
                ctx->cmd_buf_last = nil;
            }
            bool ane_ok = false;
            if (j->kind == 1) {
                ane_ok = ggml_ane_mul_mat_f32(j->w0, (const float *) j->x->data, (float *) j->out->data,
                                              j->x->ne[1], 16, df2_mode);
            } else {
                ane_ok = ggml_ane_swiglu_ffn_f32(j->w0, j->w1, j->w2,
                                                 (const float *) j->x->data, (float *) j->out->data,
                                                 j->x->ne[1], 32, GGML_ANE_MODE_DENSE);
            }
            if (!ane_ok) {
                GGML_LOG_WARN("[ggml-ane] DFlash2 ANE eval failed; latching GGML_ANE_DFLASH2 off (non-sticky)\n");
                g_ane_df2_latched_off = true;
                free(skip);
                free(exec_map);
                return -1;
            }
            i++;
            continue;
        }
        if (skip[i]) {
            i++;
            continue;
        }
        int seg_end = i + 1;
        while (seg_end < gf->n_nodes && !skip[seg_end] && exec_map[seg_end] < 0) {
            seg_end++;
        }
        id<MTLCommandBuffer> cmd_buf = [queue commandBufferWithUnretainedReferences];
        [cmd_buf retain];
        [cmd_buf enqueue];
        ggml_metal_op_t ctx_op = ggml_metal_op_init(ctx->dev, cmd_buf, gf, ctx->finfo, i, seg_end,
                ctx->use_concurrency, false, ctx->debug_graph);
        for (int idx = 0; idx < ggml_metal_op_n_nodes(ctx_op); ++idx) {
            const int res = ggml_metal_op_encode(ctx_op, idx);
            if (res == 0) break;
            idx += res - 1;
        }
        ggml_metal_op_free(ctx_op);
        [cmd_buf commit];
        [ctx->cmd_bufs_ext addObject:cmd_buf];
        ctx->cmd_buf_last = cmd_buf;
        i = seg_end;
    }

    free(skip);
    free(exec_map);
    return 1;
}

enum ggml_status ggml_metal_graph_compute(ggml_metal_t ctx, struct ggml_cgraph * gf) {
    if (ctx->has_error) {
        GGML_LOG_ERROR("%s: backend is in error state from a previous command buffer failure - recreate the backend to recover\n", __func__);
        return GGML_STATUS_FAILED;
    }
    if (__c11_atomic_exchange(&ctx->ane_graph_failed, false, __ATOMIC_ACQ_REL)) {
        GGML_LOG_WARN("%s: prior async ANE shexp graph failed; failing once and falling back to Metal\n", __func__);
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

        // Opt-in hardware per-op GPU profiler:
        //   GGML_METAL_PROFILE=1 : per-op MTLCommandBuffer GPUStartTime/GPUEndTime (legacy)
        //   GGML_METAL_PROFILE=2 : Patch 0107 single-CB MTLCounterSampleBuffer (1.000 ns HW stage-boundary timestamps,
        //                          zero CB-splitting distortion + exact inter-encoder hardware barrier gap!)
        // Zero overhead when unset.
        static int metal_profile_env = -1;
        static int metal_profile_min_nodes = 32;
        if (metal_profile_env < 0) {
            const char * ev = getenv("GGML_METAL_PROFILE");
            metal_profile_env = (ev && atoi(ev) > 0) ? atoi(ev) : 0;
            const char * mn = getenv("GGML_METAL_PROFILE_MIN_NODES");
            if (mn && atoi(mn) > 0) {
                metal_profile_min_nodes = atoi(mn);
            }
        }
        if (metal_profile_env == 0 && ctx->abort_callback == NULL && !use_capture) {
            if (ggml_metal_try_ane_shexp(ctx, gf, queue)) {
                if (__c11_atomic_exchange(&ctx->ane_graph_failed, false, __ATOMIC_ACQ_REL)) {
                    return GGML_STATUS_FAILED;
                }
                return GGML_STATUS_SUCCESS;
            }
            const int mps_rc = ggml_metal_try_mps_graph_shexp(ctx, gf, queue);
            if (mps_rc > 0) {
                return GGML_STATUS_SUCCESS;
            }
            if (mps_rc < 0) {
                return GGML_STATUS_FAILED;
            }
            const int df2_rc = ggml_metal_try_ane_dflash2(ctx, gf, queue);
            if (df2_rc > 0) {
                return GGML_STATUS_SUCCESS;
            }
            if (df2_rc < 0) {
                return GGML_STATUS_FAILED;
            }
        }
        if (metal_profile_env >= 2 && !use_capture && ctx->abort_callback == NULL && gf->n_nodes >= metal_profile_min_nodes) {
            if (@available(macOS 11.0, iOS 14.0, *)) {
                id<MTLDevice> mtl_dev = (id<MTLDevice>) ggml_metal_device_get_obj(ctx->dev);
                const int MAX_ENC_PER_CB = 2048;

                if (atomic_load_explicit(&g_midcb_count, memory_order_acquire) > 0 && ctx->prof2_call == 0) {
                    GGML_LOG_WARN("%s: GGML_METAL_PROFILE=2 bypasses %d registered mid-CB hook(s)\n",
                                  __func__, atomic_load_explicit(&g_midcb_count, memory_order_relaxed));
                }

                if (ctx->prof2_init == 0) {
                    ctx->prof2_init = -1;
                    if ([mtl_dev supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary]) {
                        id<MTLCounterSet> ts_set = nil;
                        for (id<MTLCounterSet> cs in mtl_dev.counterSets) {
                            if ([cs.name isEqualToString:MTLCommonCounterSetTimestamp]) {
                                ts_set = cs;
                                break;
                            }
                        }
                        if (ts_set != nil) {
                            MTLCounterSampleBufferDescriptor * desc = [[MTLCounterSampleBufferDescriptor alloc] init];
                            desc.counterSet  = ts_set;
                            desc.sampleCount = (NSUInteger) (MAX_ENC_PER_CB * 2);
                            desc.storageMode = MTLStorageModeShared;
                            NSError * err = nil;
                            id<MTLCounterSampleBuffer> csb = [mtl_dev newCounterSampleBufferWithDescriptor:desc error:&err];
                            [desc release];
                            if (csb != nil) {
                                ctx->prof2_csb = (void *) csb; // owned +1, released in ggml_metal_free
                                MTLTimestamp cpu0 = 0, gpu0 = 0, cpu1 = 0, gpu1 = 0;
                                [mtl_dev sampleTimestamps:&cpu0 gpuTimestamp:&gpu0];
                                usleep(20000);
                                [mtl_dev sampleTimestamps:&cpu1 gpuTimestamp:&gpu1];
                                if (cpu1 > cpu0 && gpu1 > gpu0) {
                                    ctx->prof2_gpu_hz = (double) (gpu1 - gpu0) / ((double) (cpu1 - cpu0) * 1e-9);
                                } else {
                                    ctx->prof2_gpu_hz = 1.0e9;
                                }
                                ctx->prof2_init = 1;
                            }
                        }
                    }
                }

                if (ctx->prof2_init == 1 && ctx->prof2_csb != NULL) {
                    id<MTLCounterSampleBuffer> prof2_csb = (id<MTLCounterSampleBuffer>) ctx->prof2_csb;
                    ctx->prof2_call++;

                    typedef struct {
                        char   key[128];
                        int    count;
                        double us;
                    } prof2_bucket_t;
                    prof2_bucket_t * buckets = (prof2_bucket_t *) calloc(2048, sizeof(prof2_bucket_t));
                    char (*enc_keys)[128]    = (char (*)[128]) calloc(2048, 128);
                    double * gap_ns_list     = (double *) calloc(2048, sizeof(double));
                    if (!buckets || !enc_keys || !gap_ns_list) {
                        free(buckets); free(enc_keys); free(gap_ns_list);
                        return GGML_STATUS_FAILED;
                    }
                    int n_buckets = 0;
                    int total_encs = 0;
                    int n_gaps = 0;
                    int total_gap_count = 0;
                    double total_gpu_us = 0.0;
                    double total_gap_us = 0.0;
                    double total_ovl_us = 0.0;
                    double total_span_us = 0.0;
                    bool cb_failed = false;

                    for (int i0 = 0; i0 < gf->n_nodes && !cb_failed; ) {
                        id<MTLCommandBuffer> cb = [queue commandBufferWithUnretainedReferences];
                        [cb retain];
                        [cb enqueue];

                        int n_enc = 0;
                        while (i0 < gf->n_nodes && n_enc < MAX_ENC_PER_CB) {
                            struct ggml_tensor * node = gf->nodes[i0];
                            if (ggml_op_is_empty(node->op) || ggml_is_empty(node)) {
                                i0++;
                                continue;
                            }

                            const int i1 = MIN(i0 + 16, gf->n_nodes);
                            ggml_metal_encoder_set_counter_sample_buffer(ctx->prof2_csb, n_enc * 2, n_enc * 2 + 1);
                            ggml_metal_op_t ctx_op = ggml_metal_op_init(ctx->dev, cb, gf, ctx->finfo, i0, i1, false, false, 0);
                            const int res = ggml_metal_op_encode(ctx_op, 0);
                            ggml_metal_op_free(ctx_op);
                            ggml_metal_encoder_set_counter_sample_buffer(NULL, 0, 0);

                            const char * op_name = ggml_op_name(node->op);
                            const char * s0_type = node->src[0] ? ggml_type_name(node->src[0]->type) : "-";
                            const char * w_name  = node->src[0] ? node->src[0]->name : "";
                            if (strncmp(w_name, "blk.", 4) == 0) {
                                const char * dot = strchr(w_name + 4, '.');
                                if (dot) w_name = dot + 1;
                            }
                            if (node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID) {
                                snprintf(enc_keys[n_enc], sizeof(enc_keys[n_enc]), "%-10s %-4s %-22.22s [%lld,%lld,%lld]x%lld",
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
                                snprintf(enc_keys[n_enc], sizeof(enc_keys[n_enc]), "%-14s (f=%d) %-18.18s [%lld,%lld]",
                                         op_name, res, base, (long long)node->ne[0], (long long)node->ne[1]);
                            }
                            n_enc++;

                            int consumed = (res > 0 ? res : 1);
                            while (i0 < gf->n_nodes && consumed > 0) {
                                if (!ggml_op_is_empty(gf->nodes[i0]->op) && !ggml_is_empty(gf->nodes[i0])) {
                                    consumed--;
                                }
                                i0++;
                            }
                        }

                        [cb commit];
                        [cb waitUntilCompleted];
                        if ([cb status] != MTLCommandBufferStatusCompleted) {
                            GGML_LOG_ERROR("%s: GGML_METAL_PROFILE=2 command buffer failed with status %lu\n",
                                           __func__, (unsigned long) [cb status]);
                            ctx->has_error = true;
                            cb_failed = true;
                        }
                        [cb release];

                        if (!cb_failed && n_enc > 0) {
                            NSData * resolved = [prof2_csb resolveCounterRange:NSMakeRange(0, (NSUInteger) (n_enc * 2))];
                            if (resolved && resolved.length >= (NSUInteger) (n_enc * 2 * sizeof(MTLCounterResultTimestamp))) {
                                const MTLCounterResultTimestamp * ts = (const MTLCounterResultTimestamp *) resolved.bytes;
                                const double tick_to_us = 1.0e6 / ctx->prof2_gpu_hz;
                                uint64_t first_ts = MTLCounterErrorValue;
                                uint64_t last_ts  = 0;
                                uint64_t prev_end = MTLCounterErrorValue;

                                for (int k = 0; k < n_enc; ++k) {
                                    const uint64_t t_s = ts[k * 2 + 0].timestamp;
                                    const uint64_t t_e = ts[k * 2 + 1].timestamp;
                                    if (t_s != MTLCounterErrorValue && t_e != MTLCounterErrorValue && t_e >= t_s) {
                                        if (first_ts == MTLCounterErrorValue || t_s < first_ts) first_ts = t_s;
                                        if (t_e > last_ts) last_ts = t_e;
                                        const double dt_us = (double) (t_e - t_s) * tick_to_us;
                                        total_gpu_us += dt_us;
                                        total_encs++;

                                        if (prev_end != MTLCounterErrorValue) {
                                            if (t_s >= prev_end) {
                                                const double g_us = (double) (t_s - prev_end) * tick_to_us;
                                                total_gap_us += g_us;
                                                total_gap_count++;
                                                if (n_gaps < 2048) {
                                                    gap_ns_list[n_gaps++] = g_us * 1000.0;
                                                }
                                            } else {
                                                const uint64_t ovl_end = t_e < prev_end ? t_e : prev_end;
                                                if (ovl_end > t_s) {
                                                    total_ovl_us += (double) (ovl_end - t_s) * tick_to_us;
                                                }
                                            }
                                        }
                                        if (prev_end == MTLCounterErrorValue || t_e > prev_end) {
                                            prev_end = t_e;
                                        }

                                        int found = -1;
                                        for (int b = 0; b < n_buckets; ++b) {
                                            if (strcmp(buckets[b].key, enc_keys[k]) == 0) { found = b; break; }
                                        }
                                        if (found < 0 && n_buckets < 2048) {
                                            found = n_buckets++;
                                            strncpy(buckets[found].key, enc_keys[k], 127);
                                            buckets[found].key[127] = 0;
                                            buckets[found].count = 0;
                                            buckets[found].us = 0.0;
                                        }
                                        if (found >= 0) {
                                            buckets[found].count++;
                                            buckets[found].us += dt_us;
                                        }
                                    }
                                }
                                if (first_ts != MTLCounterErrorValue && last_ts > first_ts) {
                                    total_span_us += (double) (last_ts - first_ts) * tick_to_us;
                                }
                            }
                        }
                    }

                    if (!cb_failed) {
                        for (int a = 0; a < n_buckets; ++a) {
                            for (int b = a + 1; b < n_buckets; ++b) {
                                if (buckets[b].us > buckets[a].us) {
                                    prof2_bucket_t tmp = buckets[a]; buckets[a] = buckets[b]; buckets[b] = tmp;
                                }
                            }
                        }
                        double p50_gap_ns = 0.0;
                        if (n_gaps > 0) {
                            for (int a = 0; a < n_gaps; ++a) {
                                for (int b = a + 1; b < n_gaps; ++b) {
                                    if (gap_ns_list[b] < gap_ns_list[a]) {
                                        double tmp = gap_ns_list[a]; gap_ns_list[a] = gap_ns_list[b]; gap_ns_list[b] = tmp;
                                    }
                                }
                            }
                            p50_gap_ns = gap_ns_list[n_gaps / 2];
                        }
                        const double avg_gap_ns = total_gap_count > 0 ? (total_gap_us * 1000.0) / total_gap_count : 0.0;
                        const double duty_pct   = total_span_us > 0.0 ? 100.0 * total_gpu_us / total_span_us : 0.0;

                        fprintf(stderr,
                                "\n=== GGML_METAL_PROFILE=2 (1ns HW CounterSampleBuffer @ %.3f MHz) call=%d nodes=%d encs=%d "
                                "active=%.2f ms span=%.2f ms (duty=%.1f%%) ovl=%.2f ms gap=%.2f ms (avg=%.0f ns, p50=%.0f ns) ===\n",
                                ctx->prof2_gpu_hz / 1.0e6, ctx->prof2_call, gf->n_nodes, total_encs,
                                total_gpu_us / 1000.0, total_span_us / 1000.0, duty_pct,
                                total_ovl_us / 1000.0, total_gap_us / 1000.0, avg_gap_ns, p50_gap_ns);
                        const int lim = MIN(n_buckets, 45);
                        for (int k = 0; k < lim; ++k) {
                            fprintf(stderr, "  %6.2f ms (%5.1f%%) x%-4d (%7.2f us)  %s\n",
                                    buckets[k].us / 1000.0, 100.0 * buckets[k].us / (total_gpu_us > 0 ? total_gpu_us : 1.0),
                                    buckets[k].count, buckets[k].us / buckets[k].count, buckets[k].key);
                        }
                    }
                    free(buckets);
                    free(enc_keys);
                    free(gap_ns_list);
                    [ctx->buf_refs removeAllObjects];
                    ctx->cmd_buf_last = nil;
                    return cb_failed ? GGML_STATUS_FAILED : GGML_STATUS_SUCCESS;
                }
            }
        }
        if (metal_profile_env > 0 && !use_capture && ctx->abort_callback == NULL && gf->n_nodes >= metal_profile_min_nodes) {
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
