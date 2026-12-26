#import "ggml-metal-device.h"
#import "ggml-metal-fusion.h"

#import "ggml-impl.h"
#import "ggml-backend-impl.h"
#import "ggml-metal-impl.h"
#import "ggml-metal-common.h"

#include <Foundation/Foundation.h>
#include <Metal/Metal.h>
#include <objc/message.h>
#include <objc/runtime.h>

#include <stdatomic.h>
#include <sys/sysctl.h>
#include <time.h>
#if TARGET_OS_OSX
#include <mach/mach.h>
#include <mach/mach_vm.h>
#endif

#ifndef TARGET_OS_VISION
#define TARGET_OS_VISION 0
#endif

// create residency sets only on macOS >= 15.0
#if !TARGET_CPU_X86_64 && TARGET_OS_OSX && __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000 || \
    TARGET_OS_IOS && __IPHONE_OS_VERSION_MAX_ALLOWED >= 180000 || \
    TARGET_OS_TV && __TV_OS_VERSION_MAX_ALLOWED >= 180000 || \
    TARGET_OS_VISION && __VISION_OS_VERSION_MAX_ALLOWED >= 200000
#define GGML_METAL_HAS_RESIDENCY_SETS 1
#endif

// overload of MTLGPUFamilyMetalX (not available in some environments)
static const NSInteger MTLGPUFamilyMetal3_GGML = 5001;
static const NSInteger MTLGPUFamilyMetal4_GGML = 5002;

// overload of MTLGPUFamilyAppleX (not available in some environments)
static const NSInteger MTLGPUFamilyApple10_GGML = 1010;

// MTLLanguageVersion4_0 is not present in older SDKs
static const NSUInteger MTLLanguageVersion4_0_GGML = 4 << 16;

#if !GGML_METAL_EMBED_LIBRARY
// Here to assist with NSBundle Path Hack
@interface GGMLMetalClass : NSObject
@end
@implementation GGMLMetalClass
@end
#endif

//
// MTLFunctionConstantValues wrapper
//

struct ggml_metal_cv {
    MTLFunctionConstantValues * obj;
};

ggml_metal_cv_t ggml_metal_cv_init(void) {
    ggml_metal_cv_t res = calloc(1, sizeof(struct ggml_metal_cv));

    res->obj = [[MTLFunctionConstantValues alloc] init];

    return res;
}

void ggml_metal_cv_free(ggml_metal_cv_t cv) {
    [cv->obj release];
    free(cv);
}

void ggml_metal_cv_set_int16(ggml_metal_cv_t cv, int16_t value, int32_t idx) {
    [cv->obj setConstantValue:&value type:MTLDataTypeShort atIndex:idx];
}

void ggml_metal_cv_set_int32(ggml_metal_cv_t cv, int32_t value, int32_t idx) {
    [cv->obj setConstantValue:&value type:MTLDataTypeInt atIndex:idx];
}

void ggml_metal_cv_set_bool(ggml_metal_cv_t cv, bool value, int32_t idx) {
    [cv->obj setConstantValue:&value type:MTLDataTypeBool atIndex:idx];
}

//
// MTLComputePipelineState wrapper
//

struct ggml_metal_pipeline {
    id<MTLComputePipelineState> obj;
};

ggml_metal_pipeline_t ggml_metal_pipeline_init(void) {
    ggml_metal_pipeline_t res = calloc(1, sizeof(struct ggml_metal_pipeline));

    *res = (struct ggml_metal_pipeline) {
        /*.obj  =*/ nil,
    };

    return res;
}

void ggml_metal_pipeline_free(ggml_metal_pipeline_t pipeline) {
    [pipeline->obj release];

    free(pipeline);
}

int ggml_metal_pipeline_max_theads_per_threadgroup(struct ggml_metal_pipeline_with_params pipeline) {
    return pipeline.pipeline->obj.maxTotalThreadsPerThreadgroup;
}

//
// MTLLibrary collection (one library per op-source, compiled separately)
//

// Single source of truth for the per-kind metal libraries. The order here
// defines the enum values and every per-kind table below, so adding a library
// is a one-line change here (plus adding its source to CMakeLists.txt).
//   X(suffix, name): name is both the kernels/<name>.metal basename and the
//   ggml_metallib_<name>_{start,end} embed-symbol stem.
#define GGML_METAL_LIBS \
    X(FA_AUX,          fa_aux)         \
    X(FA_F8_E4M3,      fa_f8_e4m3)     \
    X(FA_F16,          fa_f16)         \
    X(FA_F32,          fa_f32)         \
    X(FA_Q4_0,         fa_q4_0)        \
    X(FA_Q4_1,         fa_q4_1)        \
    X(FA_Q5_0,         fa_q5_0)        \
    X(FA_Q5_1,         fa_q5_1)        \
    X(FA_Q8_0,         fa_q8_0)        \
    X(FA_TENSOR,       fa_tensor)      \
    X(FA_VEC_F8_E4M3,  fa_vec_f8_e4m3) \
    X(FA_VEC_F16,      fa_vec_f16)     \
    X(FA_VEC_F32,      fa_vec_f32)     \
    X(FA_VEC_Q4_0,     fa_vec_q4_0)    \
    X(FA_VEC_Q4_1,     fa_vec_q4_1)    \
    X(FA_VEC_Q5_0,     fa_vec_q5_0)    \
    X(FA_VEC_Q5_1,     fa_vec_q5_1)    \
    X(FA_VEC_Q8_0,     fa_vec_q8_0)    \
    X(MUL_MV,          mul_mv)         \
    X(MUL_MV_MMA,      mul_mv_mma)     \
    X(MUL_MM,          mul_mm)         \
    X(MUL_MM_TENSOR,   mul_mm_tensor)  \
    X(QUANTIZE,        quantize)       \
    X(SOFTMAX,         softmax)        \
    X(NORM,            norm)           \
    X(UNARY,           unary)          \
    X(BINBCAST,        binbcast)       \
    X(REDUCE,          reduce)         \
    X(TRI,             tri)            \
    X(SSM,             ssm)            \
    X(WKV,             wkv)            \
    X(GATED_DELTA_NET, gated_delta_net)\
    X(SOLVE_TRI,       solve_tri)      \
    X(ROPE,            rope)           \
    X(CONV,            conv)           \
    X(UPSCALE,         upscale)        \
    X(ARGSORT,         argsort)        \
    X(POOL,            pool)           \
    X(MISC,            misc)

enum ggml_metal_lib_kind {
#define X(e, s) GGML_METAL_LIB_##e,
    GGML_METAL_LIBS
#undef X
    GGML_METAL_LIB_COUNT,
};

static const char * const k_lib_names[GGML_METAL_LIB_COUNT] = {
#define X(e, s) [GGML_METAL_LIB_##e] = #s,
    GGML_METAL_LIBS
#undef X
};

struct ggml_metal_library {
    // Per-kind compiled libraries. When single_library is true, the whole library
    // (e.g. a pre-compiled default.metallib or a from-source build) lives at
    // objs[0] and the remaining slots are nil.
    id<MTLLibrary> objs[GGML_METAL_LIB_COUNT];
    bool single_library; // true: combined library at objs[0]; false: per-kind libs in objs[*]

    // Routing table: kernel function name -> objs[] index, populated from each
    // compiled library's -[MTLLibrary functionNames]. The actual compiled
    // libraries are the single source of truth for which library owns a kernel,
    // so adding kernels later requires no manual routing maintenance.
    // nil in single_library mode (everything resolves to objs[0]).
    NSMutableDictionary<NSString *, NSNumber *> * fn_to_lib;

    // kernels from a second metallib, resolved ahead of the combined library
    NSSet<NSString *> * override_fns;

    ggml_metal_device_t dev;
    ggml_metal_pipelines_t pipelines; // cache of compiled pipelines

    id<MTLBinaryArchive> binarchive;
    NSString * binarchive_path;
    NSString * binarchive_sig;
    NSMutableSet<NSString *> * binarchive_bases;
    bool binarchive_dirty;
    dispatch_queue_t binarchive_q;
    dispatch_source_t binarchive_timer;

    NSLock * lock;
};

static uint64_t ggml_metal_fnv1a64(uint64_t h, const void * data, size_t len) {
    const uint8_t * p = (const uint8_t *) data;
    for (size_t i = 0; i < len; ++i) {
        h ^= (uint64_t) p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static void ggml_metal_library_flush_binarchive_locked(ggml_metal_library_t lib) {
    if (!lib || !lib->binarchive || !lib->binarchive_path || !lib->binarchive_dirty) {
        return;
    }
    @autoreleasepool {
        NSError * err = nil;
        NSString * dir = [lib->binarchive_path stringByDeletingLastPathComponent];
        if (dir.length > 0) {
            [[NSFileManager defaultManager] createDirectoryAtPath:dir
                                      withIntermediateDirectories:YES
                                                       attributes:nil
                                                            error:nil];
        }
        NSString * tmp_path = [NSString stringWithFormat:@"%@.tmp.%d", lib->binarchive_path, (int) getpid()];
        NSURL * tmp_url = [NSURL fileURLWithPath:tmp_path];
        if ([lib->binarchive serializeToURL:tmp_url error:&err]) {
            if (rename([tmp_path UTF8String], [lib->binarchive_path UTF8String]) == 0) {
                NSString * sig_path = [lib->binarchive_path stringByAppendingString:@".sig"];
                [lib->binarchive_sig writeToFile:sig_path atomically:YES encoding:NSUTF8StringEncoding error:nil];
                if (lib->binarchive_bases) {
                    NSString * bases_path = [lib->binarchive_path stringByAppendingString:@".bases"];
                    NSString * bases_str = [[lib->binarchive_bases allObjects] componentsJoinedByString:@"\n"];
                    [bases_str writeToFile:bases_path atomically:YES encoding:NSUTF8StringEncoding error:nil];
                }
                lib->binarchive_dirty = false;
                GGML_LOG_INFO("%s: persisted MTLBinaryArchive to %s\n", __func__, [lib->binarchive_path UTF8String]);
            } else {
                unlink([tmp_path UTF8String]);
            }
        } else {
            GGML_LOG_WARN("%s: failed to serialize MTLBinaryArchive: %s\n",
                    __func__, err ? [[err localizedDescription] UTF8String] : "unknown");
            unlink([tmp_path UTF8String]);
        }
    }
}

static void ggml_metal_library_init_binarchive(ggml_metal_library_t lib, id<MTLDevice> device, uint64_t src_hash) {
    const char * env_path = getenv("GGML_METAL_BINARCHIVE_PATH");
    if (!env_path || env_path[0] == '\0') {
        return;
    }
    @autoreleasepool {
        char osver[128] = {0};
        size_t osver_len = sizeof(osver) - 1;
        sysctlbyname("kern.osversion", osver, &osver_len, NULL, 0);

        const struct ggml_metal_device_props * props = ggml_metal_device_get_props(lib->dev);
        NSString * path = [[NSString stringWithUTF8String:env_path] stringByExpandingTildeInPath];
        NSString * sig  = [NSString stringWithFormat:@"%s|%s|bf16=%d|tensor=%d|h=%016llx|v2",
                [[device name] UTF8String], osver,
                props->has_bfloat ? 1 : 0, props->has_tensor ? 1 : 0,
                (unsigned long long) src_hash];

        lib->binarchive_path = [path retain];
        lib->binarchive_sig  = [sig retain];
        lib->binarchive_bases = [NSMutableSet new];
        lib->binarchive_dirty = false;
        lib->binarchive_q = dispatch_queue_create("ggml-metal-binarchive", DISPATCH_QUEUE_SERIAL);
        lib->binarchive_timer = nil;

        NSString * sig_path = [path stringByAppendingString:@".sig"];
        NSString * disk_sig = [NSString stringWithContentsOfFile:sig_path encoding:NSUTF8StringEncoding error:nil];
        const bool sig_ok = (disk_sig != nil && [disk_sig isEqualToString:sig] &&
                [[NSFileManager defaultManager] isReadableFileAtPath:path]);

        NSError * err = nil;
        MTLBinaryArchiveDescriptor * ad = [MTLBinaryArchiveDescriptor new];
        if (sig_ok) {
            ad.url = [NSURL fileURLWithPath:path];
            lib->binarchive = [device newBinaryArchiveWithDescriptor:ad error:&err];
            if (lib->binarchive) {
                NSString * bases_path = [path stringByAppendingString:@".bases"];
                NSString * bases_str = [NSString stringWithContentsOfFile:bases_path encoding:NSUTF8StringEncoding error:nil];
                if (bases_str.length > 0) {
                    for (NSString * b in [bases_str componentsSeparatedByString:@"\n"]) {
                        if (b.length > 0) {
                            [lib->binarchive_bases addObject:b];
                        }
                    }
                }
                GGML_LOG_INFO("%s: loaded persistent MTLBinaryArchive from %s\n", __func__, [path UTF8String]);
            } else {
                GGML_LOG_WARN("%s: stale/corrupt MTLBinaryArchive (%s), rebuilding\n",
                        __func__, err ? [[err localizedDescription] UTF8String] : "unknown");
            }
        }
        if (!lib->binarchive) {
            ad.url = nil;
            err = nil;
            lib->binarchive = [device newBinaryArchiveWithDescriptor:ad error:&err];
            if (!lib->binarchive) {
                GGML_LOG_WARN("%s: failed to create MTLBinaryArchive: %s\n",
                        __func__, err ? [[err localizedDescription] UTF8String] : "unknown");
            }
        }
        [ad release];
    }
}

// Build the fn_to_lib routing table by querying each compiled library's public
// function names. Call once after all per-kind libraries have been compiled.
static void ggml_metal_library_build_index(ggml_metal_library_t lib) {
    @autoreleasepool {
        NSMutableDictionary<NSString *, NSNumber *> * index = [[NSMutableDictionary alloc] init];
        for (int kind = 0; kind < GGML_METAL_LIB_COUNT; ++kind) {
            for (NSString * fname in [lib->objs[kind] functionNames]) {
                index[fname] = @(kind);
            }
        }
        lib->fn_to_lib = index;
    }
}

// note: defined below, after struct ggml_metal_device
static void ggml_metal_device_disable_tensor(ggml_metal_device_t dev);

// the tensor API headers are exposed to the shader compiler only at Metal language version 4.0
static void ggml_metal_compile_options_set_lang(MTLCompileOptions * options, bool has_tensor) {
    if (!has_tensor) {
        return;
    }

    options.languageVersion = (MTLLanguageVersion) MTLLanguageVersion4_0_GGML;
}

// Parse a `#include "name"` line. Returns the quoted name in *include_name on
// success. Whitespace-tolerant; ignores `#include <...>` (system headers).
static bool ggml_metal_library_parse_quoted_include(NSString * line, NSString ** include_name) {
    NSScanner * scanner = [NSScanner scannerWithString:line];
    scanner.charactersToBeSkipped = [NSCharacterSet whitespaceCharacterSet];

    if (![scanner scanString:@"#" intoString:NULL] ||
        ![scanner scanString:@"include" intoString:NULL] ||
        ![scanner scanString:@"\"" intoString:NULL]) {
        return false;
    }

    NSString * name = nil;
    if (![scanner scanUpToString:@"\"" intoString:&name]) {
        return false;
    }

    if (include_name) {
        *include_name = name;
    }
    return true;
}

// Recursively inline `#include "name"` directives. System includes (<...>),
// `#if/#else/#endif`, and other preprocessor lines are passed through to the
// Metal compiler unchanged. `#pragma once` is dropped since `seen` already
// guards against double-inclusion.
static bool ggml_metal_library_flatten_file(NSMutableString * dst, NSString * path,
                                            NSArray<NSString *> * search_paths,
                                            NSMutableSet<NSString *> * seen, NSError ** error) {
    NSString * key = [path stringByStandardizingPath];
    if ([seen containsObject:key]) {
        return true;
    }
    [seen addObject:key];

    NSString * src = [NSString stringWithContentsOfFile:path encoding:NSUTF8StringEncoding error:error];
    if (!src) {
        return false;
    }

    NSFileManager * fm = [NSFileManager defaultManager];
    for (NSString * line in [src componentsSeparatedByString:@"\n"]) {
        NSString * trimmed = [line stringByTrimmingCharactersInSet:[NSCharacterSet whitespaceCharacterSet]];
        if ([trimmed isEqualToString:@"#pragma once"]) {
            continue;
        }

        NSString * include_name = nil;
        if (ggml_metal_library_parse_quoted_include(line, &include_name)) {
            NSString * resolved = nil;
            for (NSString * dir in search_paths) {
                NSString * candidate = [dir stringByAppendingPathComponent:include_name];
                if ([fm isReadableFileAtPath:candidate]) {
                    resolved = candidate;
                    break;
                }
            }
            if (!resolved) {
                if (error) {
                    NSString * msg = [NSString stringWithFormat:@"could not resolve include \"%@\" from '%@'", include_name, path];
                    *error = [NSError errorWithDomain:@"ggml-metal-source-flatten" code:1
                                             userInfo:@{NSLocalizedDescriptionKey: msg}];
                }
                return false;
            }
            if (!ggml_metal_library_flatten_file(dst, resolved, search_paths, seen, error)) {
                return false;
            }
            continue;
        }

        [dst appendString:line];
        [dst appendString:@"\n"];
    }

    return true;
}

static NSString * ggml_metal_library_flatten_source(NSString * path_source, NSError ** error) {
    // Search paths cover both runtime layout (build/bin/kernels + build/bin)
    // and source-tree layout (ggml/src/ggml-metal/kernels + ggml/src/ggml-metal + ggml/src).
    NSString * path_kernels = [path_source stringByDeletingLastPathComponent];
    NSString * path_base    = [path_kernels stringByDeletingLastPathComponent];
    NSArray<NSString *> * search_paths = @[
        path_kernels,
        path_base,
        [path_base stringByDeletingLastPathComponent],
    ];

    NSMutableString * src = [[NSMutableString alloc] init];
    NSMutableSet<NSString *> * seen = [NSMutableSet set];

    if (!ggml_metal_library_flatten_file(src, path_source, search_paths, seen, error)) {
        [src release];
        return nil;
    }
    return src;
}

// Compile all per-kind libraries in parallel. `source_for_kind` returns the MSL
// source for a kind (the helper takes ownership and releases it), or nil with
// *err set on failure. On success the objs[] slots are populated and the routing
// index is built; on any failure every error is logged and false is returned
// (the caller is responsible for freeing `res`).
static bool ggml_metal_library_compile_all(
        ggml_metal_library_t res,
        id<MTLDevice> device,
        NSDictionary * prep,
        NSString * (^source_for_kind)(int kind, NSError ** err),
        const char * origin) {
    const int64_t t_start = ggml_time_us();

    int64_t  * t_per_lib   = calloc(GGML_METAL_LIB_COUNT, sizeof(int64_t));
    NSError ** err_per_lib = calloc(GGML_METAL_LIB_COUNT, sizeof(NSError *));
    __block atomic_bool any_failure = false;

    dispatch_group_t group = dispatch_group_create();
    dispatch_queue_t queue = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);

    for (int kind = 0; kind < GGML_METAL_LIB_COUNT; ++kind) {
        dispatch_group_async(group, queue, ^{

            const int64_t t0 = ggml_time_us();

            NSError * error = nil;

            NSString * src = source_for_kind(kind, &error);
            if (!src) {
                err_per_lib[kind] = [error retain];
                atomic_store(&any_failure, true);
                return;
            }

            id<MTLLibrary> lib = nil;

            @autoreleasepool {
                MTLCompileOptions * options = [MTLCompileOptions new];
                options.preprocessorMacros = prep;
                ggml_metal_compile_options_set_lang(options, ggml_metal_device_get_props(res->dev)->has_tensor);

                lib = [device newLibraryWithSource:src options:options error:&error];

                [options release];

                // retain the error before the autorelease pool drains it
                if (!lib) {
                    err_per_lib[kind] = [error retain];
                }
            }

            [src release];

            t_per_lib[kind] = ggml_time_us() - t0;

            if (!lib) {
                atomic_store(&any_failure, true);
                return;
            }

            res->objs[kind] = lib;
        });
    }
    dispatch_group_wait(group, DISPATCH_TIME_FOREVER);
    dispatch_release(group);

    const bool ok = !atomic_load(&any_failure);

    if (ok) {
        const int64_t t_total = ggml_time_us() - t_start;
        int64_t t_max = 0;
        for (int kind = 0; kind < GGML_METAL_LIB_COUNT; ++kind) {
            GGML_LOG_DEBUG("%s: compiled '%s' library in %.3f sec\n",
                           __func__, k_lib_names[kind], t_per_lib[kind] / 1e6);
            if (t_per_lib[kind] > t_max) t_max = t_per_lib[kind];
        }
        GGML_LOG_INFO("%s: loaded %d libraries from %s in %.3f sec (max single = %.3f sec)\n",
                      __func__, GGML_METAL_LIB_COUNT, origin, t_total / 1e6, t_max / 1e6);

        ggml_metal_library_build_index(res);
    } else {
        for (int kind = 0; kind < GGML_METAL_LIB_COUNT; ++kind) {
            if (err_per_lib[kind]) {
                GGML_LOG_ERROR("%s: failed to build '%s' library: %s\n", __func__,
                               k_lib_names[kind], [[err_per_lib[kind] description] UTF8String]);
                [err_per_lib[kind] release];
            }
        }
    }

    free(err_per_lib);
    free(t_per_lib);

    return ok;
}

// look for <name>.metallib as a bundle resource, then next to the running binary
static NSString * ggml_metal_find_metallib(NSBundle * bundle, NSString * name) {
    NSError * error = nil;

    NSString * path_lib = [bundle pathForResource:name ofType:@"metallib"];
    if (path_lib == nil) {
        // Try to find the resource in the directory where the current binary located.
        NSString * bin_cur = [[NSProcessInfo processInfo] arguments][0];
        NSString * bin_dir = [bin_cur stringByDeletingLastPathComponent];

        NSString * path_lib_default = [NSString pathWithComponents:@[bin_dir, [name stringByAppendingPathExtension:@"metallib"]]];
        if ([[NSFileManager defaultManager] isReadableFileAtPath:path_lib_default]) {
            GGML_LOG_INFO("%s: found '%s'\n", __func__, [path_lib_default UTF8String]);

            NSDictionary * atts = [[NSFileManager defaultManager] attributesOfItemAtPath:path_lib_default error:&error];
            if (atts && atts[NSFileType] == NSFileTypeSymbolicLink) {
                // Optionally, if this is a symlink, try to resolve it.
                path_lib_default = [[NSFileManager defaultManager] destinationOfSymbolicLinkAtPath:path_lib_default error:&error];
                if (path_lib_default && [path_lib_default length] > 0 && ![[path_lib_default substringToIndex:1] isEqualToString:@"/"]) {
                    // It is a relative path, adding the binary directory as directory prefix.
                    path_lib_default = [NSString pathWithComponents:@[bin_dir, path_lib_default]];
                }
                if (!path_lib_default || ![[NSFileManager defaultManager] isReadableFileAtPath:path_lib_default]) {
                    // Link to the resource could not be resolved.
                    path_lib_default = nil;
                } else {
                    GGML_LOG_INFO("%s: symlink resolved '%s'\n", __func__, [path_lib_default UTF8String]);
                }
            }
        } else {
            // The resource couldn't be found in the binary's directory.
            path_lib_default = nil;
        }

        path_lib = path_lib_default;
    }

    return path_lib;
}

ggml_metal_library_t ggml_metal_library_init(ggml_metal_device_t dev) {
    id<MTLDevice> device = ggml_metal_device_get_obj(dev);

    ggml_metal_library_t res = calloc(1, sizeof(struct ggml_metal_library));
    res->dev       = dev;
    res->pipelines = ggml_metal_pipelines_init();
    res->lock      = [NSLock new];

    // shared MTLCompileOptions preprocessor macros (matches the build-time defines)
    NSMutableDictionary * prep = [NSMutableDictionary dictionary];
    if (ggml_metal_device_get_props(dev)->has_bfloat) {
        [prep setObject:@"1" forKey:@"GGML_METAL_HAS_BF16"];
    }
    if (ggml_metal_device_get_props(dev)->has_tensor) {
        [prep setObject:@"1" forKey:@"GGML_METAL_HAS_TENSOR"];
    }
#if GGML_METAL_EMBED_LIBRARY
    [prep setObject:@"1" forKey:@"GGML_METAL_EMBED_LIBRARY"];
#endif

#if GGML_METAL_EMBED_LIBRARY
    GGML_LOG_INFO("%s: using embedded metal library\n", __func__);

    // start/end symbols emitted by CMake (see CMakeLists.txt), one pair per kind
#define X(e, s) extern const char ggml_metallib_##s##_start[]; extern const char ggml_metallib_##s##_end[];
    GGML_METAL_LIBS
#undef X

    static const char * const lib_start[GGML_METAL_LIB_COUNT] = {
#define X(e, s) [GGML_METAL_LIB_##e] = ggml_metallib_##s##_start,
    GGML_METAL_LIBS
#undef X
    };
    static const char * const lib_end[GGML_METAL_LIB_COUNT] = {
#define X(e, s) [GGML_METAL_LIB_##e] = ggml_metallib_##s##_end,
    GGML_METAL_LIBS
#undef X
    };

    const bool ok = ggml_metal_library_compile_all(res, device, prep,
        ^NSString * (int kind, NSError ** err) {
            (void) err;
            return [[NSString alloc] initWithBytes:lib_start[kind]
                                            length:(lib_end[kind] - lib_start[kind])
                                          encoding:NSUTF8StringEncoding];
        }, "embedded data");

    if (!ok) {
        ggml_metal_library_free(res);
        return NULL;
    }

    {
        uint64_t h = 14695981039346656037ULL;
        for (int kind = 0; kind < GGML_METAL_LIB_COUNT; ++kind) {
            h = ggml_metal_fnv1a64(h, lib_start[kind], (size_t) (lib_end[kind] - lib_start[kind]));
        }
        ggml_metal_library_init_binarchive(res, device, h);
    }

    return res;
#else
#ifdef SWIFT_PACKAGE
    NSBundle * bundle = SWIFTPM_MODULE_BUNDLE;
#else
    NSBundle * bundle = [NSBundle bundleForClass:[GGMLMetalClass class]];
#endif

    const int64_t t_start = ggml_time_us();

    NSError * error = nil;
    NSString * path_lib = ggml_metal_find_metallib(bundle, @"default");

    if (path_lib != nil) {
        // pre-compiled library found: a single combined default.metallib
        NSURL * libURL = [NSURL fileURLWithPath:path_lib];
        GGML_LOG_INFO("%s: loading '%s'\n", __func__, [path_lib UTF8String]);

        res->objs[0]        = [device newLibraryWithURL:libURL error:&error];
        res->single_library = true;
        if (!res->objs[0]) {
            GGML_LOG_ERROR("%s: error: %s\n", __func__, [[error description] UTF8String]);
            ggml_metal_library_free(res);
            return NULL;
        }

        // the tensor API kernels are built into a separate metallib
        if (ggml_metal_device_get_props(dev)->has_tensor) {
            NSString * path_mm = ggml_metal_find_metallib(bundle, @"ggml-tensor");

            id<MTLLibrary> lib_mm = nil;
            if (path_mm != nil) {
                lib_mm = [device newLibraryWithURL:[NSURL fileURLWithPath:path_mm] error:&error];
                if (!lib_mm && error) {
                    GGML_LOG_ERROR("%s: %s\n", __func__, [[error description] UTF8String]);
                }
            }

            if (lib_mm) {
                GGML_LOG_INFO("%s: loaded '%s'\n", __func__, [path_mm UTF8String]);

                res->objs[GGML_METAL_LIB_MUL_MM] = [lib_mm retain];
                res->override_fns                = [[NSSet setWithArray:[lib_mm functionNames]] retain];
            } else {
                GGML_LOG_INFO("%s: ggml-tensor.metallib not found - disabling the tensor API\n", __func__);

                ggml_metal_device_disable_tensor(dev);
            }
        }

        GGML_LOG_INFO("%s: loaded in %.3f sec\n", __func__, (ggml_time_us() - t_start) / 1e6);
        {
            uint64_t h = 14695981039346656037ULL;
            NSDictionary * attrs = [[NSFileManager defaultManager] attributesOfItemAtPath:path_lib error:nil];
            uint64_t fsz = (uint64_t) [attrs fileSize];
            uint64_t mtime = (uint64_t) [[attrs fileModificationDate] timeIntervalSince1970];
            h = ggml_metal_fnv1a64(h, &fsz, sizeof(fsz));
            h = ggml_metal_fnv1a64(h, &mtime, sizeof(mtime));
            ggml_metal_library_init_binarchive(res, device, h);
        }
        return res;
    }

    // no pre-compiled metallib: fall back to compiling each kernel source separately
    GGML_LOG_INFO("%s: default.metallib not found, loading kernel sources\n", __func__);

    NSString * path_resource = [[NSProcessInfo processInfo].environment objectForKey:@"GGML_METAL_PATH_RESOURCES"];
    if (path_resource) {
        GGML_LOG_INFO("%s: GGML_METAL_PATH_RESOURCES = %s\n", __func__, [path_resource UTF8String]);
    }

    // resolve each kind's source path up front (file lookup/logging stays on the calling thread)
    NSString ** path_per_kind = calloc(GGML_METAL_LIB_COUNT, sizeof(NSString *));
    for (int kind = 0; kind < GGML_METAL_LIB_COUNT; ++kind) {
        NSString * rel = [NSString stringWithFormat:@"kernels/%s.metal", k_lib_names[kind]];

        NSString * path_source = nil;
        if (path_resource) {
            path_source = [path_resource stringByAppendingPathComponent:rel];
        } else {
            NSString * stem = [NSString stringWithFormat:@"kernels/%s", k_lib_names[kind]];
            path_source = [bundle pathForResource:stem ofType:@"metal"];
        }

        if (path_source == nil || ![[NSFileManager defaultManager] isReadableFileAtPath:path_source]) {
            GGML_LOG_WARN("%s: could not locate %s in bundle, falling back to cwd\n", __func__, [rel UTF8String]);
            path_source = rel;
        }

        GGML_LOG_DEBUG("%s: loading '%s'\n", __func__, [path_source UTF8String]);

        path_per_kind[kind] = [path_source retain];
    }

    const bool ok = ggml_metal_library_compile_all(res, device, prep,
        ^NSString * (int kind, NSError ** err) {
            return ggml_metal_library_flatten_source(path_per_kind[kind], err);
        }, "source");

    uint64_t h_src = 14695981039346656037ULL;
    for (int kind = 0; kind < GGML_METAL_LIB_COUNT; ++kind) {
        NSDictionary * attrs = [[NSFileManager defaultManager] attributesOfItemAtPath:path_per_kind[kind] error:nil];
        uint64_t fsz = (uint64_t) [attrs fileSize];
        uint64_t mtime = (uint64_t) [[attrs fileModificationDate] timeIntervalSince1970];
        h_src = ggml_metal_fnv1a64(h_src, &fsz, sizeof(fsz));
        h_src = ggml_metal_fnv1a64(h_src, &mtime, sizeof(mtime));
        [path_per_kind[kind] release];
    }
    free(path_per_kind);

    if (!ok) {
        ggml_metal_library_free(res);
        return NULL;
    }

    ggml_metal_library_init_binarchive(res, device, h_src);

    return res;
#endif
}

ggml_metal_library_t ggml_metal_library_init_from_source(ggml_metal_device_t dev, const char * source, bool verbose) {
    if (source == NULL) {
        GGML_LOG_ERROR("%s: source is NULL\n", __func__);
        return NULL;
    }

    id<MTLDevice> device = ggml_metal_device_get_obj(dev);
    id<MTLLibrary> library = nil;
    NSError * error = nil;

    const int64_t t_start = ggml_time_us();

    NSString * src = [[NSString alloc] initWithBytes:source
                                              length:strlen(source)
                                            encoding:NSUTF8StringEncoding];
    if (!src) {
        GGML_LOG_ERROR("%s: failed to create NSString from source\n", __func__);
        return NULL;
    }

    @autoreleasepool {
        NSMutableDictionary * prep = [NSMutableDictionary dictionary];

        MTLCompileOptions * options = [MTLCompileOptions new];
        options.preprocessorMacros = prep;
        ggml_metal_compile_options_set_lang(options, ggml_metal_device_get_props(dev)->has_tensor);

        library = [device newLibraryWithSource:src options:options error:&error];
        if (error) {
            if (verbose) {
                GGML_LOG_ERROR("%s: error compiling source: %s\n", __func__, [[error description] UTF8String]);
            } else {
                GGML_LOG_ERROR("%s: error compiling source\n", __func__);
            }
            library = nil;
        }

        [options release];
    }

    [src release];

    if (!library) {
        if (verbose) {
            GGML_LOG_ERROR("%s: failed to create Metal library from source\n", __func__);
        }

        return NULL;
    }

    if (verbose) {
        GGML_LOG_INFO("%s: compiled in %.3f sec\n", __func__, (ggml_time_us() - t_start) / 1e6);
    }

    ggml_metal_library_t res = calloc(1, sizeof(struct ggml_metal_library));
    if (!res) {
        GGML_LOG_ERROR("%s: calloc failed\n", __func__);
        return NULL;
    }

    res->objs[0]        = library;
    res->single_library = true;
    res->dev            = dev;
    res->pipelines      = ggml_metal_pipelines_init();
    res->lock           = [NSLock new];

    return res;
}

void ggml_metal_library_free(ggml_metal_library_t lib) {
    if (!lib) {
        return;
    }

    if (lib->binarchive_q) {
        dispatch_sync(lib->binarchive_q, ^{
            if (lib->binarchive_timer) {
                dispatch_source_cancel(lib->binarchive_timer);
                dispatch_release(lib->binarchive_timer);
                lib->binarchive_timer = nil;
            }
        });
        dispatch_release(lib->binarchive_q);
        lib->binarchive_q = nil;
    }

    [lib->lock lock];
    ggml_metal_library_flush_binarchive_locked(lib);
    if (lib->binarchive) {
        [lib->binarchive release];
        lib->binarchive = nil;
    }
    if (lib->binarchive_path) {
        [lib->binarchive_path release];
        lib->binarchive_path = nil;
    }
    if (lib->binarchive_sig) {
        [lib->binarchive_sig release];
        lib->binarchive_sig = nil;
    }
    if (lib->binarchive_bases) {
        [lib->binarchive_bases release];
        lib->binarchive_bases = nil;
    }
    [lib->lock unlock];

    for (int kind = 0; kind < GGML_METAL_LIB_COUNT; ++kind) {
        if (lib->objs[kind]) {
            [lib->objs[kind] release];
        }
    }

    if (lib->fn_to_lib) {
        [lib->fn_to_lib release];
    }

    if (lib->override_fns) {
        [lib->override_fns release];
    }

    ggml_metal_pipelines_free(lib->pipelines);

    [lib->lock release];

    free(lib);
}

ggml_metal_device_t ggml_metal_library_get_device(ggml_metal_library_t lib) {
    return lib->dev;
}

struct ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline(ggml_metal_library_t lib, const char * name) {
    [lib->lock lock];

    struct ggml_metal_pipeline_with_params res = {
        /*.pipeline =*/ nil,
        /*.nsg      =*/ 0,
        /*.nr0      =*/ 0,
        /*.nr1      =*/ 0,
        /*.smem     =*/ 0,
        /*.c4       =*/ false,
        /*.cnt      =*/ false,
    };

    res.pipeline = ggml_metal_pipelines_get(lib->pipelines, name);

    [lib->lock unlock];

    return res;
}

// Patch 0112: Unprivileged Apple Silicon G15S queue QoS priority helper (MTLIOAccelCommandQueue::setGPUPriority:).
// Valid foreground values strictly {0=HIGH, 1=NORMAL (OS default), 2=LOW}; passing >=3 asserts validateGPUPriority.
static bool ggml_metal_set_queue_gpu_priority(id<MTLCommandQueue> q, NSUInteger prio) {
    if (q == nil || prio > 2) {
        return false;
    }
    SEL sel = NSSelectorFromString(@"setGPUPriority:");
    if ([q respondsToSelector:sel]) {
        return ((BOOL (*)(id, SEL, NSUInteger)) objc_msgSend)(q, sel, prio) ? true : false;
    }
    return false;
}

static int ggml_metal_get_env_gpu_priority(void) {
    static int cached = -2;
    if (cached == -2) {
        cached = -1; // unset = leave OS default (1 = NORMAL)
        const char * ev = getenv("GGML_METAL_GPU_PRIORITY");
        if (ev && ev[0] != '\0') {
            if (strcmp(ev, "high") == 0 || strcmp(ev, "HIGH") == 0) {
                cached = 0;
            } else if (strcmp(ev, "normal") == 0 || strcmp(ev, "NORMAL") == 0) {
                cached = 1;
            } else if (strcmp(ev, "low") == 0 || strcmp(ev, "LOW") == 0) {
                cached = 2;
            } else {
                char * end = NULL;
                long v = strtol(ev, &end, 10);
                if (end != ev && v >= 0 && v <= 2) {
                    cached = (int) v;
                }
            }
        }
    }
    return cached;
}

struct ggml_metal_pipeline_with_params ggml_metal_library_compile_pipeline(ggml_metal_library_t lib, const char * base, const char * name, ggml_metal_cv_t cv) {
    struct ggml_metal_pipeline_with_params res = {
        /*.pipeline =*/ nil,
        /*.nsg      =*/ 0,
        /*.nr0      =*/ 0,
        /*.nr1      =*/ 0,
        /*.smem     =*/ 0,
        /*.c4       =*/ false,
        /*.cnt      =*/ false,
    };

    [lib->lock lock];

    res.pipeline = ggml_metal_pipelines_get(lib->pipelines, name);
    if (res.pipeline) {
        [lib->lock unlock];

        return res;
    }

    @autoreleasepool {
        NSError * error = nil;

        NSString * base_func = [NSString stringWithUTF8String:base];

        GGML_LOG_DEBUG("%s: compiling pipeline: base = '%s', name = '%s'\n", __func__, base, name);

        // route to the library that actually defines this kernel; fn_to_lib is
        // built from -[MTLLibrary functionNames] so it's always in sync
        int lib_idx = 0;
        if (lib->override_fns && [lib->override_fns containsObject:base_func]) {
            lib_idx = GGML_METAL_LIB_MUL_MM;
        } else if (!lib->single_library) {
            NSNumber * idx = lib->fn_to_lib[base_func];
            if (!idx) {
                [lib->lock unlock];

                GGML_LOG_ERROR("%s: kernel not found in any metal library: base = '%s', name = '%s'\n", __func__, base, name);

                return res;
            }
            lib_idx = [idx intValue];
        }

        id<MTLLibrary> mtl_lib = lib->objs[lib_idx];

        id<MTLFunction> mtl_function;
        if (!cv) {
            mtl_function = [mtl_lib newFunctionWithName:base_func];
        } else {
            mtl_function = [mtl_lib newFunctionWithName:base_func constantValues:cv->obj error:&error];
        }
        if (!mtl_function) {
            [lib->lock unlock];

            GGML_LOG_ERROR("%s: failed to compile pipeline: base = '%s', name = '%s'\n", __func__, base, name);
            if (error) {
                GGML_LOG_ERROR("%s: %s\n", __func__, [[error description] UTF8String]);
            }

            return res;
        }

        id<MTLDevice> device = ggml_metal_device_get_obj(lib->dev);
        id<MTLComputePipelineState> obj = nil;
        if (lib->binarchive) {
            MTLComputePipelineDescriptor * desc = [MTLComputePipelineDescriptor new];
            desc.computeFunction = mtl_function;
            desc.binaryArchives = @[lib->binarchive];
            NSError * miss_err = nil;
            obj = [device newComputePipelineStateWithDescriptor:desc
                                                        options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                                     reflection:nil
                                                          error:&miss_err];
            if (obj) {
                if (lib->binarchive_bases) {
                    [lib->binarchive_bases addObject:base_func];
                }
            } else {
                desc.binaryArchives = nil;
                obj = [device newComputePipelineStateWithDescriptor:desc
                                                            options:MTLPipelineOptionNone
                                                         reflection:nil
                                                              error:&error];
                // macOS 14 gpuarchiver rejects serializing two FC specializations of the same base function name
                // ("symbol __<base>_agc.main is already defined"); guard by base_func so every unique kernel persists!
                if (obj && (!lib->binarchive_bases || ![lib->binarchive_bases containsObject:base_func])) {
                    NSError * add_err = nil;
                    if ([lib->binarchive addComputePipelineFunctionsWithDescriptor:desc error:&add_err]) {
                        if (lib->binarchive_bases) {
                            [lib->binarchive_bases addObject:base_func];
                        }
                        lib->binarchive_dirty = true;
                        if (lib->binarchive_q) {
                            dispatch_async(lib->binarchive_q, ^{
                                if (lib->binarchive_timer) {
                                    dispatch_source_set_timer(lib->binarchive_timer,
                                        dispatch_time(DISPATCH_TIME_NOW, (int64_t) (3 * NSEC_PER_SEC)),
                                        DISPATCH_TIME_FOREVER, (uint64_t) (250 * NSEC_PER_MSEC));
                                } else {
                                    dispatch_source_t t = dispatch_source_create(
                                        DISPATCH_SOURCE_TYPE_TIMER, 0, 0, lib->binarchive_q);
                                    dispatch_source_set_timer(t,
                                        dispatch_time(DISPATCH_TIME_NOW, (int64_t) (3 * NSEC_PER_SEC)),
                                        DISPATCH_TIME_FOREVER, (uint64_t) (250 * NSEC_PER_MSEC));
                                    dispatch_source_set_event_handler(t, ^{
                                        [lib->lock lock];
                                        ggml_metal_library_flush_binarchive_locked(lib);
                                        [lib->lock unlock];
                                    });
                                    lib->binarchive_timer = t;
                                    dispatch_resume(t);
                                }
                            });
                        }
                    }
                }
            }
            [desc release];
        } else {
            obj = [device newComputePipelineStateWithFunction:mtl_function error:&error];
        }

        [mtl_function release];

        if (!obj) {
            [lib->lock unlock];

            GGML_LOG_ERROR("%s: failed to create pipeline state: base = '%s', name = '%s'\n", __func__, base, name);
            if (error) {
                GGML_LOG_ERROR("%s: %s\n", __func__, [[error description] UTF8String]);
            }

            return res;
        }

        GGML_LOG_DEBUG("%s: loaded %-40s %16p | th_max = %4d | th_width = %4d\n", __func__, name,
                (void *) obj,
                (int)    obj.maxTotalThreadsPerThreadgroup,
                (int)    obj.threadExecutionWidth);

        if (obj.maxTotalThreadsPerThreadgroup == 0 || obj.threadExecutionWidth == 0) {
            [obj release];

            [lib->lock unlock];

            GGML_LOG_ERROR("%s: incompatible pipeline %s\n", __func__, name);

            return res;
        }

        res.pipeline = ggml_metal_pipeline_init();
        res.pipeline->obj = obj;

        ggml_metal_pipelines_add(lib->pipelines, name, res.pipeline);
    }

    [lib->lock unlock];

    return res;
}

//
// MTLComputeCommandEncoder wrapper
//

struct ggml_metal_encoder {
    id<MTLComputeCommandEncoder> obj;
    id<MTLCommandBuffer>         cmd_buf; // borrowed for encoder lifetime
};

static char g_ggml_metal_cb_retained_res_key = 0;

static _Thread_local void * g_encoder_csb       = NULL;
static _Thread_local int    g_encoder_csb_start = 0;
static _Thread_local int    g_encoder_csb_end   = 0;

void ggml_metal_encoder_set_counter_sample_buffer(void * csb, int start_idx, int end_idx) {
    g_encoder_csb       = csb;
    g_encoder_csb_start = start_idx;
    g_encoder_csb_end   = end_idx;
}

ggml_metal_encoder_t ggml_metal_encoder_init(ggml_metal_cmd_buf_t cmd_buf_raw, bool concurrent) {
    ggml_metal_encoder_t res = calloc(1, sizeof(struct ggml_metal_encoder));

    id<MTLCommandBuffer> cmd_buf = (id<MTLCommandBuffer>) cmd_buf_raw;
    res->cmd_buf = cmd_buf;

    if (g_encoder_csb != NULL) {
        void * csb_raw = g_encoder_csb;
        const int s_idx = g_encoder_csb_start;
        const int e_idx = g_encoder_csb_end;
        g_encoder_csb = NULL;
        if (@available(macOS 11.0, iOS 14.0, *)) {
            MTLComputePassDescriptor * cpd = [MTLComputePassDescriptor computePassDescriptor];
            cpd.dispatchType = concurrent ? MTLDispatchTypeConcurrent : MTLDispatchTypeSerial;
            cpd.sampleBufferAttachments[0].sampleBuffer = (id<MTLCounterSampleBuffer>) csb_raw;
            cpd.sampleBufferAttachments[0].startOfEncoderSampleIndex = (NSUInteger) s_idx;
            cpd.sampleBufferAttachments[0].endOfEncoderSampleIndex   = (NSUInteger) e_idx;
            res->obj = [cmd_buf computeCommandEncoderWithDescriptor:cpd];
        }
    }

    if (res->obj == nil) {
        if (concurrent) {
            res->obj = [cmd_buf computeCommandEncoderWithDispatchType: MTLDispatchTypeConcurrent];
        } else {
            res->obj = [cmd_buf computeCommandEncoder];
        }
    }

    [res->obj retain];

    return res;
}

void ggml_metal_encoder_free(ggml_metal_encoder_t encoder) {
    [encoder->obj release];
    free(encoder);
}

void ggml_metal_encoder_debug_group_push(ggml_metal_encoder_t encoder, const char * name) {
    @autoreleasepool {
        [encoder->obj pushDebugGroup:[NSString stringWithCString:name encoding:NSUTF8StringEncoding]];
    }
}

void ggml_metal_encoder_debug_group_pop (ggml_metal_encoder_t encoder) {
    [encoder->obj popDebugGroup];
}

void ggml_metal_encoder_set_pipeline(ggml_metal_encoder_t encoder, struct ggml_metal_pipeline_with_params pipeline) {
    if (!pipeline.pipeline) {
        GGML_ABORT("%s: nil Metal pipeline (missing kernel; see compile_pipeline log above)\n", __func__);
    }

    [encoder->obj setComputePipelineState:pipeline.pipeline->obj];
}

void ggml_metal_encoder_set_bytes(ggml_metal_encoder_t encoder, void * data, size_t size, int idx) {
    [encoder->obj setBytes:data length:size atIndex:idx];
}

void ggml_metal_encoder_set_buffer(ggml_metal_encoder_t encoder, struct ggml_metal_buffer_id buffer, int idx) {
    [encoder->obj setBuffer:buffer.metal offset:buffer.offs atIndex:idx];
}

void ggml_metal_encoder_set_texture(ggml_metal_encoder_t encoder, void * texture, int idx) {
    id<MTLTexture> tex = (__bridge id<MTLTexture>) texture;
    if (tex != nil) {
        [encoder->obj useResource:tex usage:MTLResourceUsageRead];
    }
    [encoder->obj setTexture:tex atIndex:idx];
}

void ggml_metal_encoder_set_texture_retained(ggml_metal_encoder_t encoder, void * texture, int idx) {
    id<MTLTexture> tex = (id<MTLTexture>) texture;
    if (tex != nil) {
        [encoder->obj useResource:tex usage:MTLResourceUsageRead];
        [encoder->obj setTexture:tex atIndex:idx];
        // Keep texture alive for the full lifetime of commandBufferWithUnretainedReferences
        // even if the device LRU evicts the entry before GPU execution completes.
        if (encoder->cmd_buf != nil) {
            NSMutableArray * arr = objc_getAssociatedObject(encoder->cmd_buf, &g_ggml_metal_cb_retained_res_key);
            if (arr == nil) {
                arr = [[NSMutableArray alloc] init];
                objc_setAssociatedObject(encoder->cmd_buf, &g_ggml_metal_cb_retained_res_key, arr, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
                [arr release];
            }
            [arr addObject:tex];
        }
        [tex release];
    } else {
        [encoder->obj setTexture:nil atIndex:idx];
    }
}

void ggml_metal_encoder_set_threadgroup_memory_size(ggml_metal_encoder_t encoder, size_t size, int idx) {
    // ref: https://developer.apple.com/documentation/metal/mtlcomputecommandencoder/setthreadgroupmemorylength(_:index:)
    GGML_ASSERT(size % 16 == 0);

    [encoder->obj setThreadgroupMemoryLength:size atIndex:idx];
}

void ggml_metal_encoder_dispatch_threadgroups(ggml_metal_encoder_t encoder, int tg0, int tg1, int tg2, int tptg0, int tptg1, int tptg2) {
    [encoder->obj dispatchThreadgroups:MTLSizeMake(tg0, tg1, tg2) threadsPerThreadgroup:MTLSizeMake(tptg0, tptg1, tptg2)];
}

void ggml_metal_encoder_memory_barrier(ggml_metal_encoder_t encoder) {
    [encoder->obj memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

void ggml_metal_encoder_end_encoding(ggml_metal_encoder_t encoder) {
    [encoder->obj endEncoding];
}

struct ggml_metal_bp_q8_0_cache {
    NSLock * lock;

    const void * key_metal;
    size_t       key_offs;
    uint32_t     V;
    uint32_t     K;

    id<MTLBuffer> hi4;
    id<MTLBuffer> d;
    id<MTLBuffer> rho;
    id<MTLBuffer> xnorm;
    id<MTLBuffer> xsum;
    id<MTLBuffer> hi_bounds;
    id<MTLBuffer> best_bits;
    id<MTLBuffer> thresh;
    id<MTLBuffer> n_surv;
    id<MTLBuffer> surv_ids;
};

static void ggml_metal_bp_q8_0_cache_release_buffers(struct ggml_metal_bp_q8_0_cache * c) {
    if (c->hi4)       { [c->hi4       release]; c->hi4       = nil; }
    if (c->d)         { [c->d         release]; c->d         = nil; }
    if (c->rho)       { [c->rho       release]; c->rho       = nil; }
    if (c->xnorm)     { [c->xnorm     release]; c->xnorm     = nil; }
    if (c->xsum)      { [c->xsum      release]; c->xsum      = nil; }
    if (c->hi_bounds) { [c->hi_bounds release]; c->hi_bounds = nil; }
    if (c->best_bits) { [c->best_bits release]; c->best_bits = nil; }
    if (c->thresh)    { [c->thresh    release]; c->thresh    = nil; }
    if (c->n_surv)    { [c->n_surv    release]; c->n_surv    = nil; }
    if (c->surv_ids)  { [c->surv_ids  release]; c->surv_ids  = nil; }
    c->key_metal = NULL;
    c->key_offs  = 0;
    c->V         = 0;
    c->K         = 0;
}

struct ggml_metal_li_fuse_cache {
    NSLock * lock;
    id<MTLBuffer> buf;
    size_t        size;
};

struct ggml_metal_cvsa_cache {
    NSLock * lock;
    id<MTLBuffer> buf; // 64-byte shared buffer: [0]=rows, [1]=low_rows, [2]=sum_cov_milli, [3]=min_cov_u32, [4]=max_cov_u32
    float warn_thresh;
    float temp;
};

#define GGML_METAL_LOSSLESS_TEX_MAX_ENTRIES 64

struct ggml_metal_lossless_tex_entry {
    const void   * key_metal;
    size_t         key_offs;
    uint32_t       K;
    uint32_t       N;
    enum ggml_type type;
    uint64_t       hash;
    uint64_t       last_use;
    size_t         bytes;
    id<MTLTexture> tex;
};

struct ggml_metal_lossless_tex_cache {
    NSLock * lock;
    id<MTLCommandQueue> blit_queue;
    struct ggml_metal_lossless_tex_entry entries[GGML_METAL_LOSSLESS_TEX_MAX_ENTRIES];
    int      count;
    size_t   cur_bytes;
    size_t   max_bytes;
    uint64_t clock;
};

struct ggml_metal_device {
    id<MTLDevice> mtl_device;

    // a single global queue shared by all Metal backends
    // technically not needed for devices with unified memory, but enables discrete GPUs support
    // ref: https://github.com/ggml-org/llama.cpp/pull/15906
    id<MTLCommandQueue> mtl_queue;

    ggml_metal_rsets_t rsets;

    ggml_metal_library_t library;

    struct ggml_metal_device_props props;

    // shared fusion debugging context
    struct ggml_metal_fusion_info * finfo;

    // cached sidecar + scratch buffers for exact 2-stage bit-plane Q8_0 LM head
    struct ggml_metal_bp_q8_0_cache * bp_cache;

    // lazy private scratch buffer for fused LIGHTNING_INDEXER + TOP_K
    struct ggml_metal_li_fuse_cache * li_fuse_cache;

    // lazy shared telemetry buffer for opt-in CVSA proxy coverage stats (Patch 0062)
    struct ggml_metal_cvsa_cache * cvsa_cache;

    // lazy hardware lossless-compressed texture cache for F16/BF16 weights (Patch 0100)
    struct ggml_metal_lossless_tex_cache * lossless_tex_cache;

    // virtual address for GPU memory allocations
    atomic_uintptr_t addr_virt;
};

//
// MTLResidenceSet wrapper
//

struct ggml_metal_rsets {
    NSLock * lock;

    NSMutableArray * data;
    NSMutableArray * bufs;

    // number of seconds since the last graph computation
    // keep the residency sets wired for that amount of time to avoid being collected by the OS
    int keep_alive_s;
    int keepalive_ms;
    int loops_per_s;
    int time_per_loop_ms;

    id<MTLCommandQueue>         ka_queue;
    id<MTLComputePipelineState> ka_pipeline;
    id<MTLBuffer>               ka_buf;

    // background heartbeat thread to keep the residency sets alive
    atomic_bool           d_stop;
    atomic_bool           resident;
    atomic_int            d_loop;
    atomic_int            in_flight;
    atomic_uint_least64_t last_active_ns;

    dispatch_group_t d_group;
};

static bool ggml_metal_vm_under_pressure(void) {
#if TARGET_OS_OSX
    int lvl = 0;
    size_t len = sizeof(lvl);
    return sysctlbyname("kern.memorystatus_vm_pressure_level", &lvl, &len, NULL, 0) == 0 && lvl > 1;
#else
    return false;
#endif
}

static uint64_t ggml_metal_uptime_ns(void) {
    return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
}

#if defined(GGML_METAL_HAS_RESIDENCY_SETS)
static void ggml_metal_dummy_work(ggml_metal_device_t dev) {
    if (dev->mtl_queue == nil) {
        return;
    }

    @autoreleasepool {
        // perform a minimal dummy operation on the GPU
        id<MTLBuffer> buf = [dev->mtl_device newBufferWithLength:1 options:MTLResourceStorageModePrivate];
        id<MTLCommandBuffer> cmd_buf = [dev->mtl_queue commandBuffer];

        {
            id<MTLBlitCommandEncoder> encoder = [cmd_buf blitCommandEncoder];

            [encoder fillBuffer:buf range:NSMakeRange(0, 1) value:0];

            [encoder endEncoding];
        }

        [cmd_buf commit];
        [buf release];
    }
}
#endif

ggml_metal_rsets_t ggml_metal_rsets_init(ggml_metal_device_t dev) {
    ggml_metal_rsets_t res = calloc(1, sizeof(struct ggml_metal_rsets));

    res->lock = [[NSLock alloc] init];
    res->data = [[NSMutableArray alloc] init];
    res->bufs = [[NSMutableArray alloc] init];

    // by default keep the memory wired for 3 minutes
    res->keep_alive_s = 3*60;

    const char * GGML_METAL_RESIDENCY_KEEP_ALIVE_S = getenv("GGML_METAL_RESIDENCY_KEEP_ALIVE_S");
    if (GGML_METAL_RESIDENCY_KEEP_ALIVE_S) {
        res->keep_alive_s = atoi(GGML_METAL_RESIDENCY_KEEP_ALIVE_S);
    }

    if (res->keep_alive_s <= 0) {
        res->keep_alive_s = 3*60;
    }

    // useResource GPU residency keep-alive (works on macOS 14 Sonoma & macOS 15+, prevents idle GPU page eviction)
    // Uses its own dedicated MTLCommandQueue (never shares dev->mtl_queue with N_CB=1 chunked graph_compute!)
    res->keepalive_ms = 500;
    const char * GGML_METAL_KEEPALIVE_MS = getenv("GGML_METAL_KEEPALIVE_MS");
    if (GGML_METAL_KEEPALIVE_MS) {
        res->keepalive_ms = atoi(GGML_METAL_KEEPALIVE_MS);
    }

    if (res->keepalive_ms > 0 && dev->mtl_device != nil) {
        @autoreleasepool {
            NSError * err = nil;
            id<MTLLibrary> lib = [dev->mtl_device newLibraryWithSource:@"#include <metal_stdlib>\nusing namespace metal;\nkernel void ggml_metal_keepalive(device uint * b [[buffer(0)]]) { b[0] += 1u; }\n"
                                                               options:nil
                                                                 error:&err];
            id<MTLFunction> fn = lib ? [lib newFunctionWithName:@"ggml_metal_keepalive"] : nil;
            if (fn) {
                res->ka_queue    = [dev->mtl_device newCommandQueue];
                // Patch 0112: Keep background residency keepalive on LOW GPU priority (2) so it never preempts active work
                ggml_metal_set_queue_gpu_priority(res->ka_queue, 2);
                res->ka_pipeline = [dev->mtl_device newComputePipelineStateWithFunction:fn error:&err];
                res->ka_buf      = [dev->mtl_device newBufferWithLength:256 options:MTLResourceStorageModeShared];
            }
            if (fn)  { [fn  release]; }
            if (lib) { [lib release]; }
        }
    }

    res->time_per_loop_ms = 5;
    res->loops_per_s = 1000/res->time_per_loop_ms;

    GGML_LOG_INFO("%s: creating a residency set collection (keep_alive = %d s, useResource_ka = %d ms)\n",
                  __func__, res->keep_alive_s, res->ka_pipeline ? res->keepalive_ms : 0);

    atomic_store_explicit(&res->d_stop, false, memory_order_relaxed);
    atomic_store_explicit(&res->resident, true, memory_order_relaxed);
    atomic_store_explicit(&res->d_loop, res->loops_per_s*res->keep_alive_s, memory_order_relaxed);
    atomic_store_explicit(&res->in_flight, 0, memory_order_relaxed);
    atomic_store_explicit(&res->last_active_ns, ggml_metal_uptime_ns(), memory_order_relaxed);

    res->d_group = dispatch_group_create();

    id<MTLCommandQueue> ka_queue = res->ka_queue;

    // start a background thread that periodically requests residency and issues lightweight useResource keep-alive
    // pauses automatically under macOS VM pressure and stops after keep_alive_s of inactivity
    dispatch_queue_t d_queue = dispatch_get_global_queue(QOS_CLASS_DEFAULT, 0);
    dispatch_group_async(res->d_group, d_queue, ^{
        uint64_t last_ka_ns = ggml_metal_uptime_ns();
        const uint64_t ka_interval_ns = res->keepalive_ms > 0 ? (uint64_t) res->keepalive_ms * 1000000ULL : 0ULL;
        const uint64_t ka_idle_min_ns = MAX(ka_interval_ns, 1000000000ULL);
        const uint64_t ka_window_ns   = (uint64_t) res->keep_alive_s * 1000000000ULL;

        while (!atomic_load_explicit(&res->d_stop, memory_order_relaxed)) {
            const bool vm_pressure = ggml_metal_vm_under_pressure();
#if defined(GGML_METAL_HAS_RESIDENCY_SETS)
            if (@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, *)) {
                const int cur_loop = atomic_load_explicit(&res->d_loop, memory_order_relaxed);
                if (cur_loop > 0 && !vm_pressure) {
                    [res->lock lock];

                    for (int i = 0; i < (int) res->data.count; ++i) {
                        [res->data[i] requestResidency];
                    }
                    atomic_store_explicit(&res->resident, true, memory_order_release);

                    atomic_fetch_sub_explicit(&res->d_loop, 1, memory_order_relaxed);

                    [res->lock unlock];
                } else if (atomic_load_explicit(&res->resident, memory_order_acquire) &&
                           atomic_load_explicit(&res->in_flight, memory_order_acquire) == 0) {
                    // Patch 0072: Actively call endResidency when idle > keep_alive_s OR macOS VM pressure
                    // fires (level >= WARN) so clean mmap weights yield immediately to heavy local GPU training!
                    bool ended = false;
                    [res->lock lock];
                    if (atomic_load_explicit(&res->in_flight, memory_order_acquire) == 0 &&
                        atomic_load_explicit(&res->resident, memory_order_relaxed)) {
                        for (int i = 0; i < (int) res->data.count; ++i) {
                            [res->data[i] endResidency];
                        }
                        atomic_store_explicit(&res->resident, false, memory_order_release);
                        atomic_store_explicit(&res->d_loop, 0, memory_order_relaxed);
                        ended = true;
                    }
                    [res->lock unlock];

                    // Flush residency release on dedicated ka_queue (Apple forum 839089 workaround)
                    if (ended && ka_queue != nil && res->ka_pipeline != nil && res->ka_buf != nil) {
                        @autoreleasepool {
                            id<MTLCommandBuffer> cb = [ka_queue commandBuffer];
                            id<MTLComputeCommandEncoder> en = [cb computeCommandEncoder];
                            [en setComputePipelineState:res->ka_pipeline];
                            [en setBuffer:res->ka_buf offset:0 atIndex:0];
                            [en dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
                            [en endEncoding];
                            [cb commit];
                            [cb waitUntilCompleted];
                        }
                        GGML_LOG_INFO("%s: released Metal residency sets (%s) — wired weights yielded to OS\n",
                                      __func__, vm_pressure ? "VM pressure" : "idle timeout");
                    }
                }
            }
#endif
            if (ka_interval_ns > 0 && res->ka_pipeline != nil && res->ka_buf != nil && ka_queue != nil) {
                const uint64_t now_ns  = ggml_metal_uptime_ns();
                const uint64_t last_ns = atomic_load_explicit(&res->last_active_ns, memory_order_relaxed);
                const uint64_t idle_ns = now_ns > last_ns ? (now_ns - last_ns) : 0ULL;

                if (atomic_load_explicit(&res->in_flight, memory_order_acquire) == 0 &&
                    idle_ns >= ka_idle_min_ns && idle_ns <= ka_window_ns &&
                    (now_ns - last_ka_ns) >= ka_interval_ns && !vm_pressure) {
                    @autoreleasepool {
                        NSArray * snapshot = nil;
                        [res->lock lock];
                        if (res->bufs.count > 0) {
                            snapshot = [res->bufs copy];
                        }
                        [res->lock unlock];

                        if (snapshot != nil) {
                            id<MTLCommandBuffer> cb = [ka_queue commandBuffer];
                            id<MTLComputeCommandEncoder> en = [cb computeCommandEncoder];
                            [en setComputePipelineState:res->ka_pipeline];
                            [en setBuffer:res->ka_buf offset:0 atIndex:0];
                            for (id<MTLBuffer> b in snapshot) {
                                [en useResource:b usage:MTLResourceUsageRead];
                            }
                            [en dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
                            [en endEncoding];
                            [cb commit];
                            [cb waitUntilCompleted];
                            [snapshot release];
                            last_ka_ns = ggml_metal_uptime_ns();
                        }
                    }
                }
            }

            // Patch 0078: On macOS <15 (Sonoma), MTLResidencySet is inactive and only the 500ms
            // useResource heartbeat runs; back off polling from 5ms (200/s) to 100ms (10/s).
            int sleep_ms = res->time_per_loop_ms;
            if (@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, *)) {
                // keep default responsive polling for residency sets
            } else {
                sleep_ms = MAX(sleep_ms, 100);
            }
            usleep(sleep_ms * 1000);
        }
    });

#if defined(GGML_METAL_HAS_RESIDENCY_SETS)
    if (@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, *)) {
        // workaround for residency set memory not being released if no GPU operation occurs
        // https://developer.apple.com/forums/thread/839089
        // https://github.com/ggml-org/llama.cpp/issues/25937
        ggml_metal_dummy_work(dev);
    }
#endif

    return res;
}

void ggml_metal_rsets_free(ggml_metal_rsets_t rsets) {
    if (rsets == NULL) {
        return;
    }

    // Patch 0078: Warn instead of SIGABRT if shutdown raced with a leaked residency entry
    if ([rsets->data count] != 0) {
        GGML_LOG_WARN("%s: %lu residency set(s) still registered at teardown — releasing cleanly\n",
                      __func__, (unsigned long) [rsets->data count]);
        [rsets->lock lock];
        [rsets->data removeAllObjects];
        [rsets->lock unlock];
    }

    atomic_store_explicit(&rsets->d_stop, true, memory_order_relaxed);

    dispatch_group_wait(rsets->d_group, DISPATCH_TIME_FOREVER);
    dispatch_release(rsets->d_group);

    if (rsets->ka_queue)    { [rsets->ka_queue    release]; }
    if (rsets->ka_pipeline) { [rsets->ka_pipeline release]; }
    if (rsets->ka_buf)      { [rsets->ka_buf      release]; }
    [rsets->bufs release];
    [rsets->data release];
    [rsets->lock release];

    free(rsets);
}

static const struct {
    const char *              name;
    const char *              token;
    enum ggml_metal_device_id id;
} k_metal_devices[] = {
#define DEV(name, id) { name, #id, id }
    DEV("M1",       GGML_METAL_DEVICE_M1),
    DEV("M1 Pro",   GGML_METAL_DEVICE_M1_PRO),
    DEV("M1 Max",   GGML_METAL_DEVICE_M1_MAX),
    DEV("M1 Ultra", GGML_METAL_DEVICE_M1_ULTRA),
    DEV("M2",       GGML_METAL_DEVICE_M2),
    DEV("M2 Pro",   GGML_METAL_DEVICE_M2_PRO),
    DEV("M2 Max",   GGML_METAL_DEVICE_M2_MAX),
    DEV("M2 Ultra", GGML_METAL_DEVICE_M2_ULTRA),
    DEV("M3",       GGML_METAL_DEVICE_M3),
    DEV("M3 Pro",   GGML_METAL_DEVICE_M3_PRO),
    DEV("M3 Max",   GGML_METAL_DEVICE_M3_MAX),
    DEV("M3 Ultra", GGML_METAL_DEVICE_M3_ULTRA),
    DEV("M4",       GGML_METAL_DEVICE_M4),
    DEV("M4 Pro",   GGML_METAL_DEVICE_M4_PRO),
    DEV("M4 Max",   GGML_METAL_DEVICE_M4_MAX),
    DEV("M5",       GGML_METAL_DEVICE_M5),
    DEV("M5 Pro",   GGML_METAL_DEVICE_M5_PRO),
    DEV("M5 Max",   GGML_METAL_DEVICE_M5_MAX),
    DEV("M5 Ultra", GGML_METAL_DEVICE_M5_ULTRA),
    DEV("A18 Pro",  GGML_METAL_DEVICE_A18_PRO),
#undef DEV
};

static enum ggml_metal_device_id ggml_metal_device_id_parse(const char * name) {
    if (!name) {
        return GGML_METAL_DEVICE_GENERIC;
    }

    static const char prefix[] = "Apple ";
    if (strncmp(name, prefix, sizeof(prefix) - 1) != 0) {
        return GGML_METAL_DEVICE_GENERIC;
    }
    const char * suffix = name + sizeof(prefix) - 1;

    for (size_t i = 0; i < sizeof(k_metal_devices)/sizeof(k_metal_devices[0]); ++i) {
        if (strcmp(suffix, k_metal_devices[i].name) == 0) {
            return k_metal_devices[i].id;
        }
    }
    return GGML_METAL_DEVICE_GENERIC;
}

const char * ggml_metal_device_id_token(enum ggml_metal_device_id id) {
    for (size_t i = 0; i < sizeof(k_metal_devices)/sizeof(k_metal_devices[0]); ++i) {
        if (k_metal_devices[i].id == id) {
            return k_metal_devices[i].token;
        }
    }
    return "GGML_METAL_DEVICE_GENERIC";
}

static bool ggml_metal_has_tensor(id<MTLDevice> device) {
    if (![device supportsFamily:MTLGPUFamilyMetal4_GGML]) {
        return false;
    }

    if (getenv("GGML_METAL_TENSOR_DISABLE") != NULL) {
        return false;
    }

    if (getenv("GGML_METAL_TENSOR_ENABLE") != NULL) {
        return true;
    }

    // enable the tensor API by default for M5+ and A19+
    // disable it for older chips because with the current implementation it is not useful
    // - M2 Ultra:   ~5% slower
    // - M4, M4 Max: no significant difference
    //
    // TODO: try to update the tensor API kernels to at least match the simdgroup performance
    if ([device supportsFamily:MTLGPUFamilyApple10_GGML]) {
        return true;
    }

    GGML_LOG_INFO("%s: tensor API disabled for pre-M5 and pre-A19 devices\n", __func__);
    return false;
}

ggml_metal_device_t ggml_metal_device_init(int device, int n_devices) {
    ggml_metal_device_t dev = calloc(1, sizeof(struct ggml_metal_device));

    assert(dev != NULL);

    @autoreleasepool {
        if (dev->mtl_device == nil) {
            dev->mtl_device = MTLCreateSystemDefaultDevice();
#if TARGET_OS_OSX
            // On macOS 14 (Sonoma), MTLCreateSystemDefaultDevice() can return nil in CLI/headless
            // processes that do not link CoreGraphics/MetalKit (after upstream #34287 removed MetalKit);
            // MTLCopyAllDevices() still enumerates the GPU cleanly.
            if (dev->mtl_device == nil) {
                NSArray<id<MTLDevice>> * devices = MTLCopyAllDevices();
                if ([devices count] > 0) {
                    dev->mtl_device = [devices[0] retain];
                }
                [devices release];
            }
#endif

            if (dev->mtl_device) {
                dev->mtl_queue = [dev->mtl_device newCommandQueue];
                if (dev->mtl_queue == nil) {
                    GGML_LOG_ERROR("%s: error: failed to create command queue\n", __func__);
                } else {
                    const int gpu_prio = ggml_metal_get_env_gpu_priority();
                    if (gpu_prio >= 0) {
                        const bool ok_p = ggml_metal_set_queue_gpu_priority(dev->mtl_queue, (NSUInteger) gpu_prio);
                        GGML_LOG_INFO("%s: GGML_METAL_GPU_PRIORITY=%d (%s) -> %s\n", __func__, gpu_prio,
                                      gpu_prio == 0 ? "HIGH" : (gpu_prio == 1 ? "NORMAL" : "LOW"),
                                      ok_p ? "applied" : "unsupported");
                    }
                }

                dev->addr_virt = 0x000000400ULL;

                dev->props.device = device;

                // the Metal backend uses the system default device as the single physical device;
                // additional (virtual) devices are emulated on top of it via GGML_METAL_DEVICES
                dev->props.device_phys = 0;
                dev->props.device_virt = device;

                dev->props.has_simdgroup_reduction  = [dev->mtl_device supportsFamily:MTLGPUFamilyApple7];
                dev->props.has_simdgroup_reduction |= [dev->mtl_device supportsFamily:MTLGPUFamilyMetal3_GGML];

                dev->props.has_simdgroup_mm = [dev->mtl_device supportsFamily:MTLGPUFamilyApple7];
                dev->props.has_unified_memory = dev->mtl_device.hasUnifiedMemory;

                dev->props.has_bfloat  = [dev->mtl_device supportsFamily:MTLGPUFamilyMetal3_GGML];
                dev->props.has_bfloat |= [dev->mtl_device supportsFamily:MTLGPUFamilyApple6];
                if (getenv("GGML_METAL_BF16_DISABLE") != NULL) {
                    dev->props.has_bfloat = false;
                }

                dev->props.has_tensor = ggml_metal_has_tensor(dev->mtl_device);

                // double-check that the tensor API compiles
                if (dev->props.has_tensor) {
                    const char * src_tensor_f16 = "\n"
                        "#include <metal_stdlib> \n"
                        "#include <metal_tensor> \n"
                        "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h> \n"
                        " \n"
                        "using namespace metal; \n"
                        "using namespace mpp::tensor_ops; \n"
                        " \n"
                        "kernel void dummy_kernel( \n"
                        "    tensor<device  half, dextents<int32_t, 2>> A [[buffer(0)]], \n"
                        "    tensor<device  half, dextents<int32_t, 2>> B [[buffer(1)]], \n"
                        "    device float * C [[buffer(2)]], \n"
                        "    uint2 tgid [[threadgroup_position_in_grid]]) \n"
                        "{ \n"
                        "    auto tA = A.slice(0, (int)tgid.y); \n"
                        "    auto tB = B.slice((int)tgid.x, 0); \n"
                        " \n"
                        "    matmul2d< \n"
                        "        matmul2d_descriptor(16, 16, dynamic_extent), \n"
                        "        execution_simdgroups<4>> mm; \n"
                        " \n"
                        "    auto cT = mm.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>(); \n"
                        " \n"
                        "    auto sA = tA.slice(0, 0); \n"
                        "    auto sB = tB.slice(0, 0); \n"
                        "    mm.run(sB, sA, cT); \n"
                        " \n"
                        "    auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(C, dextents<int32_t, 2>(16, 16)); \n"
                        " \n"
                        "    cT.store(tC); \n"
                        "}";

                    GGML_LOG_INFO("%s: testing tensor API for f16 support\n", __func__);
                    ggml_metal_library_t lib = ggml_metal_library_init_from_source(dev, src_tensor_f16, false);
                    if (lib == NULL) {
                        GGML_LOG_WARN("%s: - the tensor API is not supported in this environment - disabling\n", __func__);
                        dev->props.has_tensor = false;
                    } else {
                        struct ggml_metal_pipeline_with_params ppl = ggml_metal_library_compile_pipeline(lib, "dummy_kernel", "dummy_kernel", nil);
                        if (!ppl.pipeline) {
                            GGML_LOG_WARN("%s: - the tensor API is not supported in this environment - disabling\n", __func__);
                            dev->props.has_tensor = false;
                        }

                        ggml_metal_library_free(lib);
                    }
                }

                // try to compile a dummy kernel to determine if the tensor API is supported for bfloat
                if (dev->props.has_tensor && dev->props.has_bfloat) {
                    const char * src_tensor_bf16 = "\n"
                        "#include <metal_stdlib> \n"
                        "#include <metal_tensor> \n"
                        "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h> \n"
                        " \n"
                        "using namespace metal; \n"
                        "using namespace mpp::tensor_ops; \n"
                        " \n"
                        "kernel void dummy_kernel( \n"
                        "    tensor<device bfloat, dextents<int32_t, 2>> A [[buffer(0)]], \n"
                        "    tensor<device bfloat, dextents<int32_t, 2>> B [[buffer(1)]], \n"
                        "    device float * C [[buffer(2)]], \n"
                        "    uint2 tgid [[threadgroup_position_in_grid]]) \n"
                        "{ \n"
                        "    auto tA = A.slice(0, (int)tgid.y); \n"
                        "    auto tB = B.slice((int)tgid.x, 0); \n"
                        " \n"
                        "    matmul2d< \n"
                        "        matmul2d_descriptor(16, 16, dynamic_extent), \n"
                        "        execution_simdgroups<4>> mm; \n"
                        " \n"
                        "    auto cT = mm.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>(); \n"
                        " \n"
                        "    auto sA = tA.slice(0, 0); \n"
                        "    auto sB = tB.slice(0, 0); \n"
                        "    mm.run(sB, sA, cT); \n"
                        " \n"
                        "    auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(C, dextents<int32_t, 2>(16, 16)); \n"
                        " \n"
                        "    cT.store(tC); \n"
                        "}";

                    GGML_LOG_INFO("%s: testing tensor API for bfloat support\n", __func__);
                    ggml_metal_library_t lib = ggml_metal_library_init_from_source(dev, src_tensor_bf16, false);
                    if (lib == NULL) {
                        GGML_LOG_WARN("%s: - the tensor API does not support bfloat - disabling bfloat support\n", __func__);
                        dev->props.has_bfloat = false;
                    } else {
                        struct ggml_metal_pipeline_with_params ppl = ggml_metal_library_compile_pipeline(lib, "dummy_kernel", "dummy_kernel", nil);
                        if (!ppl.pipeline) {
                            GGML_LOG_WARN("%s: - the tensor API does not support bfloat - disabling bfloat support\n", __func__);
                            dev->props.has_bfloat = false;
                        }

                        ggml_metal_library_free(lib);
                    }
                }

                dev->props.use_residency_sets = true;
#if defined(GGML_METAL_HAS_RESIDENCY_SETS)
                dev->props.use_residency_sets = getenv("GGML_METAL_NO_RESIDENCY") == nil;
#endif

                dev->props.use_shared_buffers = dev->props.has_unified_memory;
#if TARGET_OS_OSX && TARGET_CPU_X86_64
                // In case of eGPU, shared memory may be preferable.
                dev->props.use_shared_buffers |= [dev->mtl_device location] == MTLDeviceLocationExternal;
#endif
                if (getenv("GGML_METAL_SHARED_BUFFERS_DISABLE") != NULL) {
                    dev->props.use_shared_buffers = false;
                }
                if (getenv("GGML_METAL_SHARED_BUFFERS_ENABLE") != NULL) {
                    dev->props.use_shared_buffers = true;
                }

                dev->props.device_id = ggml_metal_device_id_parse([[dev->mtl_device name] UTF8String]);

                dev->props.op_offload_min_batch_size  = getenv("GGML_OP_OFFLOAD_MIN_BATCH") ? atoi(getenv("GGML_OP_OFFLOAD_MIN_BATCH")) : 32;

                dev->props.max_buffer_size            = dev->mtl_device.maxBufferLength;
                dev->props.max_theadgroup_memory_size = dev->mtl_device.maxThreadgroupMemoryLength;
                if (@available(macOS 10.12, iOS 16.0, *)) {
                    dev->props.max_working_set_size   = dev->mtl_device.recommendedMaxWorkingSetSize;
                } else {
                    dev->props.max_working_set_size   = dev->mtl_device.maxBufferLength;
                }
#if TARGET_OS_OSX
                // Exp Patch C (M6): AppleAVD <50% RAM wired-memory cliff guard (GGML_METAL_AVD_GUARD=1 or
                // GGML_METAL_AVD_WIRED_MAX_MB=<MiB>). Prevents Metal wired allocations from crossing 50% of
                // physical RAM (18.0 GiB on 36 GB hosts) where AppleAVD::isSystemWiredLimitExceeded() blocks HW decode.
                {
                    size_t avd_cap = 0;
                    const char * avd_mb = getenv("GGML_METAL_AVD_WIRED_MAX_MB");
                    if (avd_mb && avd_mb[0] != '\0' && atol(avd_mb) > 0) {
                        avd_cap = (size_t) atol(avd_mb) * 1024ULL * 1024ULL;
                    } else {
                        const char * avd_en = getenv("GGML_METAL_AVD_GUARD");
                        if (avd_en && avd_en[0] != '\0' && atoi(avd_en) != 0) {
                            uint64_t phys_ram = 0;
                            size_t len = sizeof(phys_ram);
                            if (sysctlbyname("hw.memsize", &phys_ram, &len, NULL, 0) == 0 && phys_ram > 0) {
                                avd_cap = (size_t) (phys_ram / 2ULL);
                            }
                        }
                    }
                    if (avd_cap > 0 && avd_cap < dev->props.max_working_set_size) {
                        GGML_LOG_INFO("%s: AppleAVD wired-RAM guard active: capping working set %.2f -> %.2f MiB\n",
                                      __func__,
                                      dev->props.max_working_set_size / (1024.0 * 1024.0),
                                      avd_cap / (1024.0 * 1024.0));
                        dev->props.max_working_set_size = avd_cap;
                    }
                }
#endif

                {
                    const char * val = getenv("GGML_METAL_FUSION_DEBUG");
                    dev->finfo = ggml_metal_fusion_info_init(
                            getenv("GGML_METAL_FUSION_DISABLE") == nil,
                            val ? atoi(val) : 0);
                }

                snprintf(dev->props.name, sizeof(dev->props.name), "%s%d", "MTL", device);
                const char * gpu_name = [[dev->mtl_device name] UTF8String];
                if (n_devices > 1) {
                    snprintf(dev->props.desc, sizeof(dev->props.desc), "%s (dev p%d/v%d)",
                             gpu_name, dev->props.device_phys, dev->props.device_virt);
                } else {
                    snprintf(dev->props.desc, sizeof(dev->props.desc), "%s", gpu_name);
                }

                dev->bp_cache = calloc(1, sizeof(struct ggml_metal_bp_q8_0_cache));
                dev->bp_cache->lock = [[NSLock alloc] init];

                dev->li_fuse_cache = calloc(1, sizeof(struct ggml_metal_li_fuse_cache));
                dev->li_fuse_cache->lock = [[NSLock alloc] init];

                dev->cvsa_cache = calloc(1, sizeof(struct ggml_metal_cvsa_cache));
                dev->cvsa_cache->lock = [[NSLock alloc] init];
                dev->cvsa_cache->warn_thresh = 0.85f;
                dev->cvsa_cache->temp = 1.0f;

                dev->lossless_tex_cache = calloc(1, sizeof(struct ggml_metal_lossless_tex_cache));
                dev->lossless_tex_cache->lock = [[NSLock alloc] init];
                dev->lossless_tex_cache->blit_queue = [dev->mtl_device newCommandQueue];
                {
                    const int gpu_prio = ggml_metal_get_env_gpu_priority();
                    if (gpu_prio >= 0 && dev->lossless_tex_cache->blit_queue) {
                        ggml_metal_set_queue_gpu_priority(dev->lossless_tex_cache->blit_queue, (NSUInteger) gpu_prio);
                    }
                }
                {
                    const char * mb_env = getenv("GGML_METAL_LOSSLESS_TEX_MB");
                    long mb = (mb_env && mb_env[0] != '\0') ? atol(mb_env) : 1024L;
                    if (mb < 64L) mb = 64L;
                    dev->lossless_tex_cache->max_bytes = (size_t) mb * 1024ULL * 1024ULL;
                }

                dev->library = ggml_metal_library_init(dev);
                if (!dev->library) {
                    GGML_LOG_ERROR("%s: error: failed to create library\n", __func__);
                }

                if (dev->props.use_residency_sets) {
                    dev->rsets = ggml_metal_rsets_init(dev);
                } else {
                    dev->rsets = nil;
                }

                // print MTL GPU family:
                GGML_LOG_INFO("%s: GPU name:   %s (%s)\n", __func__, dev->props.name, dev->props.desc);

                // determine max supported GPU family
                // https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf
                // https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf
                {
                    for (int i = MTLGPUFamilyApple1 + 20; i >= MTLGPUFamilyApple1; --i) {
                        if ([dev->mtl_device supportsFamily:i]) {
                            dev->props.gpu_family = i - (int) MTLGPUFamilyApple1 + 1;
                            GGML_LOG_INFO("%s: GPU family: MTLGPUFamilyApple%d  (%d)\n", __func__, dev->props.gpu_family, i);
                            break;
                        }
                    }

#if TARGET_CPU_X86_64
                    for (int i = MTLGPUFamilyCommon1 + 5; i >= MTLGPUFamilyCommon1; --i) {
                        if ([dev->mtl_device supportsFamily:i]) {
                            GGML_LOG_INFO("%s: GPU family: MTLGPUFamilyCommon%d (%d)\n", __func__, i - (int) MTLGPUFamilyCommon1 + 1, i);
                            break;
                        }
                    }
#endif

                    for (int i = MTLGPUFamilyMetal3_GGML + 5; i >= MTLGPUFamilyMetal3_GGML; --i) {
                        if ([dev->mtl_device supportsFamily:i]) {
                            GGML_LOG_INFO("%s: GPU family: MTLGPUFamilyMetal%d  (%d)\n", __func__, i - (int) MTLGPUFamilyMetal3_GGML + 3, i);
                            break;
                        }
                    }
                }

                GGML_LOG_INFO("%s: simdgroup reduction   = %s\n", __func__, dev->props.has_simdgroup_reduction ? "true" : "false");
                GGML_LOG_INFO("%s: simdgroup matrix mul. = %s\n", __func__, dev->props.has_simdgroup_mm        ? "true" : "false");
                GGML_LOG_INFO("%s: has unified memory    = %s\n", __func__, dev->props.has_unified_memory      ? "true" : "false");
                GGML_LOG_INFO("%s: has bfloat            = %s\n", __func__, dev->props.has_bfloat              ? "true" : "false");
                GGML_LOG_INFO("%s: has tensor            = %s\n", __func__, dev->props.has_tensor              ? "true" : "false");
                GGML_LOG_INFO("%s: use residency sets    = %s\n", __func__, dev->props.use_residency_sets      ? "true" : "false");
                GGML_LOG_INFO("%s: use shared buffers    = %s\n", __func__, dev->props.use_shared_buffers      ? "true" : "false");

#if TARGET_OS_OSX || (TARGET_OS_IOS && __clang_major__ >= 15)
                if (@available(macOS 10.12, iOS 16.0, *)) {
                    GGML_LOG_INFO("%s: recommendedMaxWorkingSetSize  = %8.2f MB\n", __func__, dev->props.max_working_set_size / 1e6);
                }
#endif
            }
        }
    }

    return dev;
}

void ggml_metal_device_free(ggml_metal_device_t dev) {
    assert(dev != NULL);

    @autoreleasepool {
        if (dev->bp_cache) {
            [dev->bp_cache->lock lock];
            ggml_metal_bp_q8_0_cache_release_buffers(dev->bp_cache);
            [dev->bp_cache->lock unlock];
            [dev->bp_cache->lock release];
            free(dev->bp_cache);
            dev->bp_cache = NULL;
        }

        if (dev->li_fuse_cache) {
            [dev->li_fuse_cache->lock lock];
            if (dev->li_fuse_cache->buf) {
                [dev->li_fuse_cache->buf release];
                dev->li_fuse_cache->buf = nil;
                dev->li_fuse_cache->size = 0;
            }
            [dev->li_fuse_cache->lock unlock];
            [dev->li_fuse_cache->lock release];
            free(dev->li_fuse_cache);
            dev->li_fuse_cache = NULL;
        }

        if (dev->cvsa_cache) {
            [dev->cvsa_cache->lock lock];
            if (dev->cvsa_cache->buf) {
                const uint32_t * st = (const uint32_t *) [dev->cvsa_cache->buf contents];
                if (st) {
                    const uint64_t rows = ((uint64_t) st[6] << 32) | (uint64_t) st[0];
                    if (rows > 0ULL) {
                        const uint64_t low       = ((uint64_t) st[7] << 32) | (uint64_t) st[1];
                        const uint64_t sum_milli = ((uint64_t) st[5] << 32) | (uint64_t) st[2];
                        const double mean_cov = ((double) sum_milli * 1e-3) / (double) rows;
                        float min_c = 1.0f, max_c = 0.0f;
                        memcpy(&min_c, &st[3], sizeof(float));
                        memcpy(&max_c, &st[4], sizeof(float));
                        fprintf(stderr,
                            "[cvsa-metal] summary: rows=%llu mean_cov=%.6f min_cov=%.6f max_cov=%.6f low(<%.2f)=%llu (%.2f%%) temp=%.4g\n",
                            (unsigned long long) rows, mean_cov, (double) min_c, (double) max_c,
                            (double) dev->cvsa_cache->warn_thresh, (unsigned long long) low,
                            100.0 * (double) low / (double) rows, (double) dev->cvsa_cache->temp);
                    }
                }
                [dev->cvsa_cache->buf release];
                dev->cvsa_cache->buf = nil;
            }
            [dev->cvsa_cache->lock unlock];
            [dev->cvsa_cache->lock release];
            free(dev->cvsa_cache);
            dev->cvsa_cache = NULL;
        }

        if (dev->lossless_tex_cache) {
            [dev->lossless_tex_cache->lock lock];
            for (int i = 0; i < dev->lossless_tex_cache->count; ++i) {
                if (dev->lossless_tex_cache->entries[i].tex) {
                    [dev->lossless_tex_cache->entries[i].tex release];
                    dev->lossless_tex_cache->entries[i].tex = nil;
                }
            }
            dev->lossless_tex_cache->count = 0;
            dev->lossless_tex_cache->cur_bytes = 0;
            if (dev->lossless_tex_cache->blit_queue) {
                [dev->lossless_tex_cache->blit_queue release];
                dev->lossless_tex_cache->blit_queue = nil;
            }
            [dev->lossless_tex_cache->lock unlock];
            [dev->lossless_tex_cache->lock release];
            free(dev->lossless_tex_cache);
            dev->lossless_tex_cache = NULL;
        }

        ggml_metal_fusion_info_free(dev->finfo);

        ggml_metal_rsets_free(dev->rsets);

        ggml_metal_library_free(dev->library);
        dev->library = NULL;

        if (dev->mtl_queue) {
            [dev->mtl_queue release];
            dev->mtl_queue = nil;
        }

        if (dev->mtl_device) {
            [dev->mtl_device release];
            dev->mtl_device = nil;
        }
    }

    free(dev);
}

void * ggml_metal_device_get_obj(ggml_metal_device_t dev) {
    return dev->mtl_device;
}

void * ggml_metal_device_get_queue(ggml_metal_device_t dev) {
    return dev->mtl_queue;
}

ggml_metal_library_t ggml_metal_device_get_library(ggml_metal_device_t dev) {
    return dev->library;
}

static void ggml_metal_device_bp_q8_0_invalidate(ggml_metal_device_t dev, const void * metal_buf) {
    if (!dev || !dev->bp_cache || !metal_buf) {
        return;
    }
    struct ggml_metal_bp_q8_0_cache * c = dev->bp_cache;
    [c->lock lock];
    if (c->key_metal == metal_buf) {
        ggml_metal_bp_q8_0_cache_release_buffers(c);
    }
    [c->lock unlock];
}

static void ggml_metal_device_lossless_tex_invalidate(ggml_metal_device_t dev, const void * metal_buf) {
    if (!dev || !dev->lossless_tex_cache || !metal_buf) {
        return;
    }
    struct ggml_metal_lossless_tex_cache * c = dev->lossless_tex_cache;
    [c->lock lock];
    int w = 0;
    for (int i = 0; i < c->count; ++i) {
        if (c->entries[i].key_metal == metal_buf) {
            if (c->entries[i].tex) {
                [c->entries[i].tex release];
                c->entries[i].tex = nil;
            }
            c->cur_bytes -= c->entries[i].bytes;
        } else {
            if (w != i) c->entries[w] = c->entries[i];
            w++;
        }
    }
    c->count = w;
    [c->lock unlock];
}

void * ggml_metal_device_lossless_tex_acquire(
        ggml_metal_device_t dev,
        struct ggml_metal_buffer_id src0,
        uint32_t K,
        uint32_t N,
        enum ggml_type type,
        uint64_t content_hash) {
    if (!dev || !dev->lossless_tex_cache || !src0.metal || K == 0 || N == 0 || (K & 31u) != 0 || (N & 63u) != 0) {
        return NULL;
    }
    const uint32_t K8 = K >> 3;
    if (K8 > 16384u || N > 16384u) {
        return NULL;
    }
    const size_t bytes = (size_t) K * (size_t) N * 2ULL;
    struct ggml_metal_lossless_tex_cache * c = dev->lossless_tex_cache;
    if (bytes > c->max_bytes) {
        return NULL;
    }

    @autoreleasepool {
        [c->lock lock];
        for (int i = 0; i < c->count; ++i) {
            struct ggml_metal_lossless_tex_entry * e = &c->entries[i];
            if (e->key_metal == src0.metal && e->key_offs == src0.offs &&
                e->K == K && e->N == N && e->type == type && e->hash == content_hash && e->tex != nil) {
                e->last_use = ++c->clock;
                [e->tex retain]; // +1 caller ref so concurrent LRU eviction cannot UAF
                void * res = (void *) e->tex;
                [c->lock unlock];
                return res;
            }
        }

        // Evict LRU entries until room for new texture
        while ((c->count >= GGML_METAL_LOSSLESS_TEX_MAX_ENTRIES || c->cur_bytes + bytes > c->max_bytes) && c->count > 0) {
            int victim = 0;
            for (int i = 1; i < c->count; ++i) {
                if (c->entries[i].last_use < c->entries[victim].last_use) victim = i;
            }
            if (c->entries[victim].tex) {
                [c->entries[victim].tex release];
                c->entries[victim].tex = nil;
            }
            c->cur_bytes -= c->entries[victim].bytes;
            c->entries[victim] = c->entries[c->count - 1];
            c->count--;
        }

        MTLTextureDescriptor * td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Uint
                                                                                       width:K8
                                                                                      height:N
                                                                                   mipmapped:NO];
        td.storageMode = MTLStorageModePrivate;
        td.usage       = MTLTextureUsageShaderRead;
        if (@available(macOS 12.5, iOS 16.0, *)) {
            td.compressionType = MTLTextureCompressionTypeLossless;
        } else {
            [c->lock unlock];
            return NULL;
        }

        id<MTLTexture> tex = [dev->mtl_device newTextureWithDescriptor:td];
        if (!tex) {
            [c->lock unlock];
            return NULL;
        }

        // Populate strictly via MTLBlitCommandEncoder on dedicated blit_queue (NEVER ShaderWrite & never deadlock dev->mtl_queue!)
        if (!c->blit_queue) {
            [tex release];
            [c->lock unlock];
            return NULL;
        }
        id<MTLCommandBuffer> cb = [c->blit_queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit copyFromBuffer:src0.metal
                sourceOffset:src0.offs
           sourceBytesPerRow:(NSUInteger) K * 2u
         sourceBytesPerImage:(NSUInteger) bytes
                  sourceSize:MTLSizeMake(K8, N, 1)
                   toTexture:tex
            destinationSlice:0
            destinationLevel:0
           destinationOrigin:MTLOriginMake(0, 0, 0)];
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            [tex release];
            [c->lock unlock];
            return NULL;
        }

        struct ggml_metal_lossless_tex_entry * slot = &c->entries[c->count++];
        slot->key_metal = src0.metal;
        slot->key_offs  = src0.offs;
        slot->K         = K;
        slot->N         = N;
        slot->type      = type;
        slot->hash      = content_hash;
        slot->last_use  = ++c->clock;
        slot->bytes     = bytes;
        slot->tex       = tex; // cache owns +1
        c->cur_bytes   += bytes;

        [tex retain]; // +1 caller ref
        void * res = (void *) tex;
        [c->lock unlock];
        return res;
    }
}

void ggml_metal_device_lossless_tex_release(void * texture) {
    if (texture != NULL) {
        [(id<MTLTexture>) texture release];
    }
}

// Patch 0101: Uncached Metal 3 MTLIO cold file read directly into page-aligned shared GPU memory.
// Uses MTLIOAccelDevice::newUncachedIOFileHandleWithURL:error: via respondsToSelector: (zero OS page-cache
// bloat, zero CPU memcpy), falling back cleanly to standard newIOFileHandleWithURL:error: or false.
bool ggml_metal_device_read_file_uncached(
        ggml_metal_device_t dev,
        const char        * path,
        uint64_t            file_offset,
        size_t              n_bytes,
        void              * dst_ptr,
        size_t              dst_size) {
    if (!dev || !dev->mtl_device || !path || !dst_ptr || n_bytes == 0 || n_bytes > dst_size) {
        return false;
    }
    if (((uintptr_t) dst_ptr & 16383u) != 0 || (dst_size & 16383u) != 0) {
        return false;
    }
    if (@available(macOS 13.0, iOS 16.0, *)) {
        @autoreleasepool {
            NSURL * url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path]];
            if (!url) return false;
            NSError * err = nil;
            id<MTLIOFileHandle> fh = nil;
            SEL sel_uncached = NSSelectorFromString(@"newUncachedIOFileHandleWithURL:error:");
            if ([dev->mtl_device respondsToSelector:sel_uncached]) {
                fh = ((id<MTLIOFileHandle> (*)(id, SEL, NSURL *, NSError **)) objc_msgSend)(
                    dev->mtl_device, sel_uncached, url, &err);
            }
            if (!fh) {
                err = nil;
                fh = [dev->mtl_device newIOFileHandleWithURL:url error:&err];
            }
            if (!fh) return false;

            MTLIOCommandQueueDescriptor * qd = [[MTLIOCommandQueueDescriptor alloc] init];
            qd.type     = MTLIOCommandQueueTypeConcurrent;
            qd.priority = MTLIOPriorityHigh;
            id<MTLIOCommandQueue> ioq = [dev->mtl_device newIOCommandQueueWithDescriptor:qd error:&err];
            [qd release];
            if (!ioq) { [fh release]; return false; }

            id<MTLBuffer> buf = [dev->mtl_device newBufferWithBytesNoCopy:dst_ptr
                                                                   length:dst_size
                                                                  options:MTLResourceStorageModeShared
                                                              deallocator:nil];
            if (!buf) { [ioq release]; [fh release]; return false; }

            id<MTLIOCommandBuffer> iocb = [ioq commandBuffer];
            [iocb loadBuffer:buf offset:0 size:n_bytes sourceHandle:fh sourceHandleOffset:file_offset];
            [iocb commit];
            [iocb waitUntilCompleted];
            const bool ok = (iocb.status == MTLIOStatusComplete);

            [buf release];
            [ioq release];
            [fh  release];
            return ok;
        }
    }
    return false;
}

bool ggml_metal_device_bp_q8_0_acquire(
        ggml_metal_device_t dev,
        struct ggml_metal_buffer_id src0,
        uint32_t V,
        uint32_t K,
        struct ggml_metal_bp_q8_0_buffers * out) {
    if (!dev || !dev->bp_cache || !src0.metal || V == 0 || K == 0) {
        return false;
    }

    struct ggml_metal_bp_q8_0_cache * c = dev->bp_cache;
    [c->lock lock];

    bool needs_repack = false;
    if (c->key_metal != src0.metal || c->key_offs != src0.offs || c->V != V || c->K != K || c->hi4 == nil) {
        ggml_metal_bp_q8_0_cache_release_buffers(c);

        const size_t max_t  = 16;
        const size_t nblk   = K >> 5;
        const size_t ngrp   = K >> 8;
        const MTLResourceOptions opts = MTLResourceStorageModePrivate;

        const size_t sz_hi4       = (size_t) V * (K >> 1);
        const size_t sz_d         = (size_t) V * nblk * 2;
        const size_t sz_rho       = (size_t) V * ngrp * 2;
        const size_t sz_xnorm     = max_t * ngrp * sizeof(float);
        const size_t sz_xsum      = max_t * nblk * sizeof(float);
        const size_t sz_hi_bounds = max_t * (size_t) V * sizeof(uint16_t);
        const size_t sz_best_bits = max_t * sizeof(uint32_t);
        const size_t sz_thresh    = max_t * sizeof(float);
        const size_t sz_n_surv    = max_t * sizeof(uint32_t);
        const size_t sz_surv_ids  = (size_t) V * sizeof(uint32_t) * 2;

        c->hi4       = [dev->mtl_device newBufferWithLength:sz_hi4       options:opts];
        c->d         = [dev->mtl_device newBufferWithLength:sz_d         options:opts];
        c->rho       = [dev->mtl_device newBufferWithLength:sz_rho       options:opts];
        c->xnorm     = [dev->mtl_device newBufferWithLength:sz_xnorm     options:opts];
        c->xsum      = [dev->mtl_device newBufferWithLength:sz_xsum      options:opts];
        c->hi_bounds = [dev->mtl_device newBufferWithLength:sz_hi_bounds options:opts];
        c->best_bits = [dev->mtl_device newBufferWithLength:sz_best_bits options:opts];
        c->thresh    = [dev->mtl_device newBufferWithLength:sz_thresh    options:opts];
        c->n_surv    = [dev->mtl_device newBufferWithLength:sz_n_surv    options:opts];
        c->surv_ids  = [dev->mtl_device newBufferWithLength:sz_surv_ids  options:opts];

        if (!c->hi4 || !c->d || !c->rho || !c->xnorm || !c->xsum ||
            !c->hi_bounds || !c->best_bits || !c->thresh || !c->n_surv || !c->surv_ids) {
            GGML_LOG_WARN("%s: failed to allocate bit-plane Q8_0 sidecar (V=%u, K=%u), falling back to standard Q8_0\n", __func__, V, K);
            ggml_metal_bp_q8_0_cache_release_buffers(c);
            [c->lock unlock];
            return false;
        }

        c->key_metal = src0.metal;
        c->key_offs  = src0.offs;
        c->V         = V;
        c->K         = K;
        needs_repack = true;

        const double total_mib = (double)(sz_hi4 + sz_d + sz_rho + sz_hi_bounds + sz_surv_ids) / (1024.0 * 1024.0);
        GGML_LOG_INFO("%s: exact bit-plane V2 Q8_0 LM head active (V=%u, K=%u, sidecar+scratch=%.1f MiB)\n",
                      __func__, V, K, total_mib);
    }

    out->hi4          = (struct ggml_metal_buffer_id) { c->hi4,       0 };
    out->d            = (struct ggml_metal_buffer_id) { c->d,         0 };
    out->rho          = (struct ggml_metal_buffer_id) { c->rho,       0 };
    out->xnorm        = (struct ggml_metal_buffer_id) { c->xnorm,     0 };
    out->xsum         = (struct ggml_metal_buffer_id) { c->xsum,      0 };
    out->hi_bounds    = (struct ggml_metal_buffer_id) { c->hi_bounds, 0 };
    out->best_bits    = (struct ggml_metal_buffer_id) { c->best_bits, 0 };
    out->thresh       = (struct ggml_metal_buffer_id) { c->thresh,    0 };
    out->n_surv       = (struct ggml_metal_buffer_id) { c->n_surv,    0 };
    out->surv_ids     = (struct ggml_metal_buffer_id) { c->surv_ids,  0 };
    out->needs_repack = needs_repack;

    [c->lock unlock];
    return true;
}

bool ggml_metal_device_li_fuse_acquire(
        ggml_metal_device_t dev,
        uint32_t max_batch,
        uint32_t max_seed,
        uint32_t max_cand,
        struct ggml_metal_li_fuse_buffers * out) {
    if (!dev || !dev->li_fuse_cache || !out || max_batch == 0 || max_seed == 0 || max_cand == 0) {
        return false;
    }

    const size_t align = 256;
    const size_t sz_seed_scores = ((size_t) max_batch * (size_t) max_seed * sizeof(float)   + align - 1) & ~(align - 1);
    const size_t sz_g_thresh    = ((size_t) max_batch * sizeof(float)                       + align - 1) & ~(align - 1);
    const size_t sz_cand_cnt    = ((size_t) max_batch * sizeof(int32_t)                     + align - 1) & ~(align - 1);
    const size_t sz_gt_cnt      = ((size_t) max_batch * sizeof(int32_t)                     + align - 1) & ~(align - 1);
    const size_t sz_tie_cnt     = ((size_t) max_batch * sizeof(int32_t)                     + align - 1) & ~(align - 1);
    const size_t sz_cand_idx    = ((size_t) max_batch * (size_t) max_cand * sizeof(int32_t) + align - 1) & ~(align - 1);
    const size_t sz_cand_val    = ((size_t) max_batch * (size_t) max_cand * sizeof(float)   + align - 1) & ~(align - 1);
    const size_t total          = sz_seed_scores + sz_g_thresh + sz_cand_cnt + sz_gt_cnt + sz_tie_cnt + sz_cand_idx + sz_cand_val;

    struct ggml_metal_li_fuse_cache * c = dev->li_fuse_cache;
    [c->lock lock];

    if (c->buf == nil || c->size < total) {
        if (c->buf) {
            [c->buf release];
            c->buf  = nil;
            c->size = 0;
        }
        c->buf = [dev->mtl_device newBufferWithLength:total options:MTLResourceStorageModePrivate];
        if (!c->buf) {
            GGML_LOG_WARN("%s: failed to allocate %.1f MiB fused LI+TOP_K scratch\n", __func__, (double) total / (1024.0 * 1024.0));
            [c->lock unlock];
            return false;
        }
        c->size = total;
        GGML_LOG_INFO("%s: fused LIGHTNING_INDEXER+TOP_K scratch allocated (%.1f MiB, batch<=%u, seed<=%u, cand<=%u)\n",
                      __func__, (double) total / (1024.0 * 1024.0), max_batch, max_seed, max_cand);
    }

    size_t offs = 0;
    out->seed_scores = (struct ggml_metal_buffer_id) { c->buf, offs }; offs += sz_seed_scores;
    out->g_thresh    = (struct ggml_metal_buffer_id) { c->buf, offs }; offs += sz_g_thresh;
    out->cand_cnt    = (struct ggml_metal_buffer_id) { c->buf, offs }; offs += sz_cand_cnt;
    out->gt_cnt      = (struct ggml_metal_buffer_id) { c->buf, offs }; offs += sz_gt_cnt;
    out->tie_cnt     = (struct ggml_metal_buffer_id) { c->buf, offs }; offs += sz_tie_cnt;
    out->cand_idx    = (struct ggml_metal_buffer_id) { c->buf, offs }; offs += sz_cand_idx;
    out->cand_val    = (struct ggml_metal_buffer_id) { c->buf, offs };

    [c->lock unlock];
    return true;
}

bool ggml_metal_device_cvsa_acquire(
        ggml_metal_device_t dev,
        float warn_thresh,
        float temp,
        struct ggml_metal_buffer_id * out) {
    if (!dev || !dev->cvsa_cache || !out) {
        return false;
    }
    struct ggml_metal_cvsa_cache * c = dev->cvsa_cache;
    [c->lock lock];
    if (c->buf == nil) {
        c->buf = [dev->mtl_device newBufferWithLength:64 options:MTLResourceStorageModeShared];
        if (!c->buf) {
            [c->lock unlock];
            return false;
        }
        uint32_t * st = (uint32_t *) [c->buf contents];
        memset(st, 0, 64);
        st[3] = 0x3F800000u; // min_cov = 1.0f
        st[4] = 0u;          // max_cov = 0.0f
        c->warn_thresh = warn_thresh;
        c->temp        = temp;
    }
    *out = (struct ggml_metal_buffer_id) { c->buf, 0 };
    [c->lock unlock];
    return true;
}

void ggml_metal_device_rsets_add(ggml_metal_device_t dev, ggml_metal_rset_t rset) {
    if (rset == nil) {
        return;
    }

    GGML_ASSERT(dev->rsets);

    [dev->rsets->lock lock];

    [dev->rsets->data addObject:rset];

    [dev->rsets->lock unlock];
}

void ggml_metal_device_rsets_rm(ggml_metal_device_t dev, ggml_metal_rset_t rset) {
    if (rset == nil) {
        return;
    }

    GGML_ASSERT(dev->rsets);

    [dev->rsets->lock lock];

    [dev->rsets->data removeObject:rset];

    [dev->rsets->lock unlock];
}

void ggml_metal_device_rsets_keep_alive(ggml_metal_device_t dev) {
    if (dev->rsets == NULL) {
        return;
    }

#if defined(GGML_METAL_HAS_RESIDENCY_SETS)
    if (@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, *)) {
        if (!atomic_load_explicit(&dev->rsets->resident, memory_order_acquire)) {
            [dev->rsets->lock lock];
            if (!atomic_load_explicit(&dev->rsets->resident, memory_order_relaxed)) {
                for (int i = 0; i < (int) dev->rsets->data.count; ++i) {
                    [dev->rsets->data[i] requestResidency];
                }
                atomic_store_explicit(&dev->rsets->resident, true, memory_order_release);
            }
            [dev->rsets->lock unlock];
        }
    }
#endif

    atomic_store_explicit(&dev->rsets->d_loop, dev->rsets->loops_per_s*dev->rsets->keep_alive_s, memory_order_relaxed);
    atomic_store_explicit(&dev->rsets->last_active_ns, ggml_metal_uptime_ns(), memory_order_relaxed);
}

void ggml_metal_device_rsets_busy_inc(ggml_metal_device_t dev) {
    if (dev->rsets == NULL) {
        return;
    }

    atomic_fetch_add_explicit(&dev->rsets->in_flight, 1, memory_order_acq_rel);
#if defined(GGML_METAL_HAS_RESIDENCY_SETS)
    if (@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, *)) {
        if (!atomic_load_explicit(&dev->rsets->resident, memory_order_acquire)) {
            [dev->rsets->lock lock];
            if (!atomic_load_explicit(&dev->rsets->resident, memory_order_relaxed)) {
                for (int i = 0; i < (int) dev->rsets->data.count; ++i) {
                    [dev->rsets->data[i] requestResidency];
                }
                atomic_store_explicit(&dev->rsets->resident, true, memory_order_release);
            }
            [dev->rsets->lock unlock];
        }
    }
#endif
    atomic_store_explicit(&dev->rsets->d_loop, dev->rsets->loops_per_s*dev->rsets->keep_alive_s, memory_order_relaxed);
    atomic_store_explicit(&dev->rsets->last_active_ns, ggml_metal_uptime_ns(), memory_order_relaxed);
}

void ggml_metal_device_rsets_busy_dec(ggml_metal_device_t dev) {
    if (dev->rsets == NULL) {
        return;
    }

    atomic_store_explicit(&dev->rsets->last_active_ns, ggml_metal_uptime_ns(), memory_order_relaxed);
    atomic_fetch_sub_explicit(&dev->rsets->in_flight, 1, memory_order_acq_rel);
}

static void ggml_metal_device_rsets_buf_add(ggml_metal_device_t dev, id<MTLBuffer> mbuf) {
    if (dev->rsets == NULL || mbuf == nil) {
        return;
    }
    [dev->rsets->lock lock];
    [dev->rsets->bufs addObject:mbuf];
    [dev->rsets->lock unlock];
}

static void ggml_metal_device_rsets_buf_rm(ggml_metal_device_t dev, id<MTLBuffer> mbuf) {
    if (dev->rsets == NULL || mbuf == nil) {
        return;
    }
    [dev->rsets->lock lock];
    [dev->rsets->bufs removeObjectIdenticalTo:mbuf];
    [dev->rsets->lock unlock];
}

struct ggml_metal_event {
    void * obj; // id<MTLSharedEvent>
    ggml_metal_device_t dev;

    atomic_int value;
};

void ggml_metal_event_encode_signal(ggml_metal_event_t ev, ggml_metal_cmd_buf_t cmd_buf_raw) {
    id<MTLSharedEvent> event = (id<MTLSharedEvent>)ev->obj;

    id<MTLCommandBuffer> cmd_buf = (id<MTLCommandBuffer>) cmd_buf_raw;

    [cmd_buf encodeSignalEvent:event value:atomic_fetch_add_explicit(&ev->value, 1, memory_order_relaxed) + 1];
}

void ggml_metal_event_encode_wait(ggml_metal_event_t ev, ggml_metal_cmd_buf_t cmd_buf_raw) {
    id<MTLSharedEvent> event = (id<MTLSharedEvent>)ev->obj;

    id<MTLCommandBuffer> cmd_buf = (id<MTLCommandBuffer>) cmd_buf_raw;

    [cmd_buf encodeWaitForEvent:event value:atomic_load_explicit(&ev->value, memory_order_relaxed)];
}

bool ggml_metal_event_same_device(ggml_metal_event_t ev, ggml_metal_device_t dev) {
    return ev != NULL && ev->dev == dev;
}

ggml_metal_event_t ggml_metal_device_event_init(ggml_metal_device_t dev) {
    id<MTLSharedEvent> event = [dev->mtl_device newSharedEvent];

    ggml_metal_event_t ev = calloc(1, sizeof(struct ggml_metal_event));

    ev->obj = (__bridge void *)event;
    ev->dev = dev;
    ev->value = 0;

    return ev;
}

void ggml_metal_device_event_free(ggml_metal_device_t dev, ggml_metal_event_t ev) {
    @autoreleasepool {
        id<MTLSharedEvent> event = ev->obj;
        [event release];

        free(ev);

        GGML_UNUSED(dev);
    }
}

void ggml_metal_device_event_synchronize(ggml_metal_device_t dev, ggml_metal_event_t ev) {
    id<MTLSharedEvent> event = ev->obj;
    const uint64_t target = (uint64_t) atomic_load_explicit(&ev->value, memory_order_relaxed);
    if (event.signaledValue >= target) {
        return;
    }

    static uint64_t ev_spin_ns = (uint64_t) -1;
    if (ev_spin_ns == (uint64_t) -1) {
        const char * val = getenv("GGML_METAL_SPIN_MS");
        const int spin_ms = val ? atoi(val) : 20;
        ev_spin_ns = spin_ms > 0 ? (uint64_t) spin_ms * 1000000ULL : 0ULL;
    }
    if (ev_spin_ns > 0) {
        const uint64_t t0 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        while (event.signaledValue < target) {
            if (clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - t0 >= ev_spin_ns) {
                break;
            }
#if defined(__aarch64__)
            __asm__ __volatile__("yield");
#endif
        }
        if (event.signaledValue >= target) {
            return;
        }
    }

    const bool res = [event waitUntilSignaledValue:target timeoutMS:60000];
    if (!res) {
        GGML_ABORT("%s: failed to wait for event\n", __func__);
    }

    GGML_UNUSED(dev);
}

void ggml_metal_device_get_memory(ggml_metal_device_t dev, size_t * free, size_t * total) {
    if (@available(macOS 10.12, iOS 16.0, *)) {
        *total     = dev->props.max_working_set_size > 0
                         ? dev->props.max_working_set_size
                         : dev->mtl_device.recommendedMaxWorkingSetSize;
        size_t cur = dev->mtl_device.currentAllocatedSize;
#if TARGET_OS_OSX
        // When AppleAVD guard is active, account for system-wide wired pages (XNU/WindowServer/IOSurface)
        // in addition to Metal's own allocations so total system wired RAM stays below the 50% cliff.
        if (dev->props.max_working_set_size > 0 &&
            dev->props.max_working_set_size < dev->mtl_device.recommendedMaxWorkingSetSize) {
            vm_statistics64_data_t vm = { 0 };
            mach_msg_type_number_t cnt = HOST_VM_INFO64_COUNT;
            vm_size_t page_sz = 0;
            if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t) &vm, &cnt) == KERN_SUCCESS &&
                host_page_size(mach_host_self(), &page_sz) == KERN_SUCCESS) {
                const size_t sys_wired = (size_t) vm.wire_count * (size_t) page_sz;
                if (sys_wired > cur) {
                    cur = sys_wired;
                }
            }
        }
#endif
        // it's possible to allocate more than `recommendedMaxWorkingSetSize`
        *free      = *total > cur ? *total - cur : 0;
    } else {
        *free = 0;
        *total = 0;
    }
}

static bool ggml_metal_supports_mul_mat_src1_prec(const struct ggml_tensor * op, bool has_bfloat) {
    GGML_ASSERT(op->op == GGML_OP_MUL_MAT || op->op == GGML_OP_MUL_MAT_ID);

    const enum ggml_prec prec = ggml_prec_get_src(op, 1);

    if (prec == GGML_PREC_F32) {
        return true;
    }
    if (prec == GGML_PREC_BF16) {
        return has_bfloat && op->src[1]->type == GGML_TYPE_F32;
    }
    return true;
}

static bool ggml_metal_supports_mul_mat_op(
        bool has_simdgroup_reduction,
        const struct ggml_tensor * op,
        bool src0_f16_has_mv,
        bool mm_path) {
    if (!has_simdgroup_reduction ||
        op->src[0]->type == GGML_TYPE_PTQ1_0) {
        return false;
    }

    if (op->src[0]->type == GGML_TYPE_F8_E4M3) {
        return true;
    }

    // BF16 src1 kernels: mul_mv for F32 and BF16 src0, mul_mm for BF16 src0
    if (op->src[1]->type == GGML_TYPE_BF16) {
        return op->op == GGML_OP_MUL_MAT && (op->src[0]->type == GGML_TYPE_BF16 || (op->src[0]->type == GGML_TYPE_F32 && !mm_path));
    }

    if (op->src[1]->type != GGML_TYPE_F16) {
        return true;
    }

    if (op->src[0]->type == GGML_TYPE_BF16) {
        return false;
    }

    if (src0_f16_has_mv && op->src[0]->type == GGML_TYPE_F16) {
        return true;
    }

    return mm_path;
}

static bool ggml_metal_supports_cpy_type(enum ggml_type tsrc, enum ggml_type tdst) {
    if (tsrc == GGML_TYPE_F8_E4M3) {
        return tdst == GGML_TYPE_F8_E4M3 ||
            tdst == GGML_TYPE_F32 ||
            tdst == GGML_TYPE_F16 ||
            tdst == GGML_TYPE_BF16;
    }
    if (tdst == GGML_TYPE_F8_E4M3) {
        return tsrc == GGML_TYPE_F32 ||
            tsrc == GGML_TYPE_F16 ||
            tsrc == GGML_TYPE_BF16;
    }
    switch (tsrc) {
        case GGML_TYPE_F32:
            switch (tdst) {
                case GGML_TYPE_F32:
                case GGML_TYPE_F16:
                case GGML_TYPE_BF16:
                case GGML_TYPE_Q8_0:
                case GGML_TYPE_Q1_0:
                case GGML_TYPE_Q2_0:
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_IQ4_NL:
                case GGML_TYPE_TQ2_0:
                case GGML_TYPE_I32:
                    return true;
                default:
                    return false;
            }
        case GGML_TYPE_F16:
            switch (tdst) {
                case GGML_TYPE_F32:
                case GGML_TYPE_F16:
                case GGML_TYPE_BF16:
                    return true;
                default:
                    return false;
            }
        case GGML_TYPE_BF16:
            switch (tdst) {
                case GGML_TYPE_F32:
                case GGML_TYPE_F16:
                case GGML_TYPE_BF16:
                    return true;
                default:
                    return false;
            }
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_TQ2_0:
        case GGML_TYPE_NVFP4:
            switch (tdst) {
                case GGML_TYPE_F32:
                case GGML_TYPE_F16:
                    return true;
                default:
                    return false;
            }
        case GGML_TYPE_I32:
            return tdst == GGML_TYPE_F32 || tdst == GGML_TYPE_I32;
        default:
            return false;
    }
}

bool ggml_metal_device_supports_op(ggml_metal_device_t dev, const struct ggml_tensor * op) {
    const bool has_simdgroup_mm        = dev->props.has_simdgroup_mm;
    const bool has_simdgroup_reduction = dev->props.has_simdgroup_reduction;
    const bool has_bfloat              = dev->props.has_bfloat;

    if (!has_bfloat) {
        if (op->type == GGML_TYPE_BF16) {
            return false;
        }

        for (size_t i = 0, n = 3; i < n; ++i) {
            if (op->src[i] != NULL && op->src[i]->type == GGML_TYPE_BF16) {
                return false;
            }
        }
    }

    switch (op->op) {
        case GGML_OP_SCALE:
            return ggml_is_contiguous_rows(op->src[0]) && (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_BF16);
        case GGML_OP_FILL:
        case GGML_OP_CLAMP:
            return ggml_is_contiguous_rows(op->src[0]) && (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16);
        case GGML_OP_SQR:
        case GGML_OP_SQRT:
        case GGML_OP_SIN:
        case GGML_OP_COS:
        case GGML_OP_LOG:
            return ggml_is_contiguous_rows(op->src[0]) && (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_BF16);
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(op)) {
                case GGML_UNARY_OP_TANH:
                case GGML_UNARY_OP_RELU:
                case GGML_UNARY_OP_SIGMOID:
                case GGML_UNARY_OP_GELU:
                case GGML_UNARY_OP_GELU_ERF:
                case GGML_UNARY_OP_GELU_QUICK:
                case GGML_UNARY_OP_SILU:
                case GGML_UNARY_OP_ELU:
                case GGML_UNARY_OP_NEG:
                case GGML_UNARY_OP_ABS:
                case GGML_UNARY_OP_SGN:
                case GGML_UNARY_OP_STEP:
                case GGML_UNARY_OP_HARDSWISH:
                case GGML_UNARY_OP_HARDSIGMOID:
                case GGML_UNARY_OP_EXP:
                case GGML_UNARY_OP_SOFTPLUS:
                case GGML_UNARY_OP_EXPM1:
                case GGML_UNARY_OP_FLOOR:
                case GGML_UNARY_OP_CEIL:
                case GGML_UNARY_OP_ROUND:
                case GGML_UNARY_OP_TRUNC:
                    return ggml_is_contiguous_rows(op->src[0]) && (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_BF16);
                case GGML_UNARY_OP_XIELU:
                    return ggml_is_contiguous_rows(op->src[0]) && (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_BF16);
                default:
                    return false;
            }
        case GGML_OP_SILU_BACK:
            return (op->src[0]->type == GGML_TYPE_F32) &&
                (op->src[1]->type == GGML_TYPE_F32) &&
                (op->type == GGML_TYPE_F32) &&
                ggml_is_contiguous(op->src[0]) &&
                ggml_is_contiguous(op->src[1]) &&
                ggml_is_contiguous(op) &&
                ggml_are_same_shape(op->src[0], op->src[1]);
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(op)) {
                case GGML_GLU_OP_REGLU:
                case GGML_GLU_OP_GEGLU:
                case GGML_GLU_OP_SWIGLU:
                case GGML_GLU_OP_SWIGLU_OAI:
                case GGML_GLU_OP_GEGLU_ERF:
                case GGML_GLU_OP_GEGLU_QUICK:
                case GGML_GLU_OP_SWIGLU_CLAMP:
                    if (op->src[0]->type == GGML_TYPE_BF16 &&
                            (ggml_get_glu_op(op) == GGML_GLU_OP_SWIGLU_OAI || ggml_get_glu_op(op) == GGML_GLU_OP_SWIGLU_CLAMP)) {
                        return false;
                    }
                    return ggml_is_contiguous_1(op->src[0]) && (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_BF16);
               default:
                    return false;
            }
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_TRANSPOSE:
        case GGML_OP_PERMUTE:
            return true;
        case GGML_OP_CONCAT:
            {
                const enum ggml_type src0_type = op->src[0]->type;
                const enum ggml_type src1_type = op->src[1]->type;
                if (src0_type != src1_type || src0_type != op->type) {
                    return false;
                }
                switch (src0_type) {
                    case GGML_TYPE_F32:
                    case GGML_TYPE_F16:
                    case GGML_TYPE_I8:
                    case GGML_TYPE_I16:
                    case GGML_TYPE_I32:
                    case GGML_TYPE_I64:
                        return true;
                    case GGML_TYPE_BF16:
                        return has_bfloat;
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q8_0:
                        return true;
                    default:
                        return false;
                }
            }
        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
            if (!ggml_is_contiguous_rows(op->src[0]) || !ggml_is_contiguous_rows(op->src[1])) {
                return false;
            }
            if (op->src[0]->type == GGML_TYPE_F8_E4M3) {
                return op->type == GGML_TYPE_F8_E4M3 &&
                    (op->src[1]->type == GGML_TYPE_F32 ||
                     op->src[1]->type == GGML_TYPE_F16 ||
                     (op->src[1]->type == GGML_TYPE_BF16 && has_bfloat));
            }
            if (op->src[0]->type == GGML_TYPE_BF16 || op->src[1]->type == GGML_TYPE_BF16 || op->type == GGML_TYPE_BF16) {
                return op->src[0]->type == GGML_TYPE_BF16 && op->type == GGML_TYPE_BF16 &&
                    (op->src[1]->type == GGML_TYPE_BF16 || op->src[1]->type == GGML_TYPE_F32);
            }
            return op->src[0]->type == op->src[1]->type &&
                op->src[0]->type == op->type &&
                (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16);
        case GGML_OP_ADD_ID:
            return ggml_is_contiguous_rows(op->src[0]) &&
                ggml_is_contiguous_rows(op->src[1]) &&
                op->src[0]->type == GGML_TYPE_F32 &&
                op->src[1]->type == GGML_TYPE_F32 &&
                op->type == GGML_TYPE_F32 &&
                op->src[2]->type == GGML_TYPE_I32;
        case GGML_OP_ACC:
            return ggml_is_contiguous_rows(op->src[0]) && ggml_is_contiguous_rows(op->src[1]) && op->src[0]->type == GGML_TYPE_F32;
        case GGML_OP_REPEAT:
            return true;
        case GGML_OP_CONV_TRANSPOSE_1D:
            return ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]) &&
                (op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32) &&
                op->src[1]->type == GGML_TYPE_F32 &&
                op->type == GGML_TYPE_F32;
        case GGML_OP_CONV_TRANSPOSE_2D:
            return ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]) &&
                (op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32) &&
                op->src[1]->type == GGML_TYPE_F32 &&
                op->type == GGML_TYPE_F32;
        case GGML_OP_COL2IM_1D:
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_BF16) &&
                op->type == op->src[0]->type &&
                ggml_is_contiguous(op->src[0]) &&
                ggml_is_contiguous(op);
        case GGML_OP_CONV_3D:
            return ggml_is_contiguous(op->src[0]) &&
                   ggml_is_contiguous(op->src[1]) &&
                   (op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32) &&
                   op->src[1]->type == GGML_TYPE_F32;
        case GGML_OP_SUM:
            return has_simdgroup_reduction && op->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous(op->src[0]);
        case GGML_OP_TRI:
            return ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_SUM_ROWS:
        case GGML_OP_CUMSUM:
        case GGML_OP_MEAN:
        case GGML_OP_SOFT_MAX:
        case GGML_OP_L2_NORM:
            return has_simdgroup_reduction && op->src[0]->type == GGML_TYPE_F32 && (ggml_is_contiguous_rows(op->src[0]));
        case GGML_OP_GROUP_NORM:
            return has_simdgroup_reduction &&
                op->src[0]->type == GGML_TYPE_F32 &&
                op->type == GGML_TYPE_F32 &&
                ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_COUNT_EQUAL:
            return has_simdgroup_reduction &&
                op->src[0]->type == GGML_TYPE_I32 &&
                op->src[1]->type == GGML_TYPE_I32 &&
                op->type == GGML_TYPE_I64;
        case GGML_OP_ARGMAX:
            return has_simdgroup_reduction && op->src[0]->type == GGML_TYPE_F32;
        case GGML_OP_NORM:
            return has_simdgroup_reduction && op->src[0]->type == GGML_TYPE_F32 && (ggml_is_contiguous_rows(op->src[0]));
        case GGML_OP_RMS_NORM:
            return has_simdgroup_reduction && (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_BF16) &&
                   op->type == op->src[0]->type && (ggml_is_contiguous_rows(op->src[0]));
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK:
            return ggml_rope_get_truncate(op) &&
                (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_BF16) &&
                op->type == op->src[0]->type;
        case GGML_OP_IM2COL:
            return ggml_is_contiguous(op->src[1]) && op->src[1]->type == GGML_TYPE_F32 && (op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_BF16);
        case GGML_OP_CONV_2D:
            return ggml_is_contiguous(op->src[0]) &&
                   op->src[1]->type == GGML_TYPE_F32 &&
                   op->type == GGML_TYPE_F32 &&
                   (op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32);
        case GGML_OP_CONV_2D_DW:
            return op->src[1]->type == GGML_TYPE_F32 &&
                   op->type == GGML_TYPE_F32 &&
                   (op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_BF16 || op->src[0]->type == GGML_TYPE_F32);
        case GGML_OP_UPSCALE:
            return op->src[0]->type == GGML_TYPE_F32;
        case GGML_OP_POOL_1D:
            return ggml_is_contiguous(op->src[0]) && op->src[0]->type == GGML_TYPE_F32;
        case GGML_OP_POOL_2D:
            return op->src[0]->type == GGML_TYPE_F32;
        case GGML_OP_PAD:
        case GGML_OP_PAD_REFLECT_1D:
        case GGML_OP_TIMESTEP_EMBEDDING:
            return op->src[0]->type == GGML_TYPE_F32;
        case GGML_OP_LEAKY_RELU:
            return op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16;
        case GGML_OP_ARGSORT:
            return op->src[0]->type == GGML_TYPE_F32;
        case GGML_OP_TOP_K:
            return op->src[0]->type == GGML_TYPE_F32;
        case GGML_OP_ARANGE:
            return true;
        case GGML_OP_ROLL:
            return op->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous(op->src[0]);
        case GGML_OP_FLASH_ATTN_EXT:
            if (ggml_flash_attn_ext_has_bias(op)) {
                return false;
            }
            // K/V row lists (ggml_flash_attn_ext_rows): one list of cache rows per q slice
            if (op->src[5] != NULL) {
                const struct ggml_tensor * kv_rows = op->src[5];

                if (kv_rows->type != GGML_TYPE_I32 ||
                    !ggml_is_contiguous(kv_rows) ||
                    kv_rows->ne[2] != 1 || kv_rows->ne[3] != 1 ||
                    kv_rows->ne[1] != op->src[0]->ne[3] ||
                    !op->src[3] || op->src[1]->ne[3] != 1 || op->src[2]->ne[3] != 1) {
                    return false;
                }

                // the non-vec kernels attend over a contiguous copy of the referenced rows:
                // - F16/BF16/F8_E4M3 K/V is gathered directly in the K/V cache type
                // - quantized K/V is first dequantized with kernel_flash_attn_ext_kv_*_f16
                // - other types keep attending to the whole cache (dense mask)
                switch (op->src[1]->type) {
                    case GGML_TYPE_F16:
                    case GGML_TYPE_F8_E4M3:
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q8_0:
                        break;
                    case GGML_TYPE_BF16:
                        if (!has_bfloat) {
                            return false;
                        }
                        break;
                    default:
                        return false;
                }

                // the row gather copies 4 values at a time
                if (op->src[2]->ne[0] % 4 != 0) {
                    return false;
                }
            }
            // for new head sizes, add checks here
            if (op->src[0]->ne[0] != 32 &&
                op->src[0]->ne[0] != 40 &&
                op->src[0]->ne[0] != 48 &&
                op->src[0]->ne[0] != 64 &&
                op->src[0]->ne[0] != 72 &&
                op->src[0]->ne[0] != 80 &&
                op->src[0]->ne[0] != 96 &&
                op->src[0]->ne[0] != 112 &&
                op->src[0]->ne[0] != 128 &&
                op->src[0]->ne[0] != 192 &&
                op->src[0]->ne[0] != 256 &&
                op->src[0]->ne[0] != 320 &&
                op->src[0]->ne[0] != 512 &&
                op->src[0]->ne[0] != 576) {
                return false;
            }
            // the kernels exist for K == V and for these K > V pairs only
            if (op->src[1]->ne[0] != op->src[2]->ne[0] &&
                !(op->src[1]->ne[0] ==  96 && op->src[2]->ne[0] ==  64) &&
                !(op->src[1]->ne[0] == 128 && op->src[2]->ne[0] ==  96) &&
                !(op->src[1]->ne[0] == 192 && op->src[2]->ne[0] == 128) &&
                !(op->src[1]->ne[0] == 320 && op->src[2]->ne[0] == 256) &&
                !(op->src[1]->ne[0] == 576 && op->src[2]->ne[0] == 512)) {
                return false;
            }
            if (op->src[1]->type != op->src[2]->type) {
                return false;
            }
            switch (op->src[1]->type) {
                case GGML_TYPE_F32:
                case GGML_TYPE_F16:
                case GGML_TYPE_Q8_0:
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                    break;
                case GGML_TYPE_F8_E4M3:
                    if (op->src[1]->ne[0] % 32 != 0 || op->src[2]->ne[0] % 32 != 0) {
                        return false;
                    }
                    break;
                case GGML_TYPE_BF16:
                    if (!has_bfloat) {
                        return false;
                    }
                    break;
                default:
                    return false;
            }
            return has_simdgroup_mm; // TODO: over-restricted for vec-kernels
        case GGML_OP_LIGHTNING_INDEXER:
            if (op->src[0]->ne[0] != OP_LIGHTNING_INDEXER_DK) {
                return false;
            }
            if (!has_simdgroup_mm ||
                op->src[0]->type != GGML_TYPE_F32 ||
                op->src[2]->type != GGML_TYPE_F32 ||
                !(op->src[3]->type == GGML_TYPE_F16 || (op->src[3]->type == GGML_TYPE_I32 && op->src[3]->ne[0] == 2)) ||
                op->type         != GGML_TYPE_F32 ||
                !ggml_is_contiguous_rows(op->src[0]) ||
                !ggml_is_contiguous_rows(op->src[1]) ||
                !ggml_is_contiguous_rows(op->src[2]) ||
                !ggml_is_contiguous_rows(op->src[3])) {
                return false;
            }
            switch (op->src[1]->type) {
                case GGML_TYPE_F32:
                case GGML_TYPE_F16:
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                case GGML_TYPE_F8_E4M3:
                    return true;
                case GGML_TYPE_BF16:
                    return has_bfloat;
                default:
                    return false;
            }
        case GGML_OP_DSV4_HC_COMB:
            return has_simdgroup_reduction &&
                op->src[0]->type == GGML_TYPE_F32 &&
                op->src[1]->type == GGML_TYPE_F32 &&
                op->src[2]->type == GGML_TYPE_F32 &&
                op->type         == GGML_TYPE_F32 &&
                op->src[0]->ne[0] == 24 &&
                op->src[1]->ne[0] >= 3 &&
                op->src[2]->ne[0] == 24 &&
                ggml_is_contiguous_rows(op->src[0]) &&
                ggml_is_contiguous_rows(op->src[1]) &&
                ggml_is_contiguous_rows(op->src[2]);
        case GGML_OP_DSV4_HC_PRE:
            return has_simdgroup_reduction &&
                op->src[0]->type == GGML_TYPE_F32 &&
                op->src[1]->type == GGML_TYPE_F32 &&
                op->type         == GGML_TYPE_F32 &&
                ggml_is_contiguous_rows(op->src[0]) &&
                ggml_is_contiguous_rows(op->src[1]);
        case GGML_OP_DSV4_HC_POST:
            return has_simdgroup_reduction &&
                op->src[0]->type == GGML_TYPE_F32 &&
                op->src[1]->type == GGML_TYPE_F32 &&
                op->src[2]->type == GGML_TYPE_F32 &&
                (op->src[3] == NULL || op->src[3]->type == GGML_TYPE_F32) &&
                op->type         == GGML_TYPE_F32 &&
                op->src[1]->ne[1] == 4 &&
                op->src[2]->ne[0] == 4 &&
                (op->src[3] == NULL || (op->src[3]->ne[0] == 4 && op->src[3]->ne[1] == 4)) &&
                ggml_is_contiguous_rows(op->src[0]) &&
                ggml_is_contiguous_rows(op->src[1]) &&
                ggml_is_contiguous_rows(op->src[2]) &&
                (op->src[3] == NULL || ggml_is_contiguous_rows(op->src[3]));
        case GGML_OP_TOP_K_MASK:
            return (op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_F32) &&
                op->src[0]->type == op->type &&
                op->src[0]->nb[0] == ggml_type_size(op->src[0]->type) &&
                op->nb[0] == ggml_type_size(op->type) &&
                op->src[1]->type == GGML_TYPE_I32 &&
                (op->src[2] == NULL || op->src[2]->type == GGML_TYPE_F32) &&
                (op->src[3] == NULL || op->src[3]->type == GGML_TYPE_I32) &&
                (op->src[4] == NULL || op->src[4]->type == GGML_TYPE_I32);
        case GGML_OP_SSM_SCAN:
            return has_simdgroup_reduction;
        case GGML_OP_SSM_CONV:
            return has_simdgroup_reduction && op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32;
        case GGML_OP_RWKV_WKV6:
        case GGML_OP_RWKV_WKV7:
            return true;
        case GGML_OP_GATED_DELTA_NET:
            return has_simdgroup_reduction && op->src[0]->type == GGML_TYPE_F32 && op->src[2]->ne[0] % 32 == 0;
        case GGML_OP_SOLVE_TRI:
            return has_simdgroup_reduction && op->src[0]->type == GGML_TYPE_F32;
        case GGML_OP_MUL_MAT:
            if (op->type != GGML_TYPE_F32) { // the kernels write an F32 result
                return false;
            }
            if (!ggml_metal_supports_mul_mat_src1_prec(op, dev->props.has_bfloat)) {
                return false;
            }
            if (op->src[0]->type == GGML_TYPE_F8_E4M3 && op->src[0]->ne[0] % 32 != 0) {
                return false;
            }
            // the FWHT kernels read an F16 source directly; every other F16 src1 path
            // still goes through ggml_metal_supports_mul_mat_op
            if (op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F16 &&
                ggml_metal_op_mul_mat_use_fwht(op, dev->props.max_theadgroup_memory_size)) {
                return has_simdgroup_reduction;
            }
            return ggml_metal_supports_mul_mat_op(
                    has_simdgroup_reduction, op, true,
                    ggml_metal_op_mul_mat_use_mm(op, has_simdgroup_mm));
        case GGML_OP_MUL_MAT_ID:
            if (op->type != GGML_TYPE_F32) { // the kernels write an F32 result
                return false;
            }
            if (!ggml_metal_supports_mul_mat_src1_prec(op, dev->props.has_bfloat)) {
                return false;
            }
            if (op->src[0]->type == GGML_TYPE_F8_E4M3 && op->src[0]->ne[0] % 32 != 0) {
                return false;
            }
            return ggml_metal_supports_mul_mat_op(
                    has_simdgroup_reduction, op, false,
                    ggml_metal_op_mul_mat_id_use_mm(op, has_simdgroup_mm));
        case GGML_OP_CPY:
        case GGML_OP_DUP:
        case GGML_OP_CONT:
            return ggml_metal_supports_cpy_type(op->src[0]->type, op->type);
        case GGML_OP_SET:
            return ggml_metal_supports_cpy_type(op->src[0]->type, op->type) &&
                   ggml_metal_supports_cpy_type(op->src[1]->type, op->type);
        case GGML_OP_GET_ROWS:
            return op->src[0]->type != GGML_TYPE_TQ1_0 &&
                   op->src[0]->type != GGML_TYPE_PTQ1_0;
        case GGML_OP_SET_ROWS:
            {
                if (op->src[0]->type == GGML_TYPE_F16) {
                    return op->type == GGML_TYPE_F16 ||
                        op->type == GGML_TYPE_F8_E4M3;
                }

                if (op->src[0]->type == GGML_TYPE_BF16) {
                    switch (op->type) {
                        case GGML_TYPE_F32:
                        case GGML_TYPE_F16:
                        case GGML_TYPE_BF16:
                        case GGML_TYPE_F8_E4M3:
                        case GGML_TYPE_Q8_0:
                        case GGML_TYPE_Q4_0:
                        case GGML_TYPE_Q4_1:
                        case GGML_TYPE_Q5_0:
                        case GGML_TYPE_Q5_1:
                        case GGML_TYPE_IQ4_NL:
                            return true;
                        default:
                            return false;
                    }
                }

                if (op->src[0]->type != GGML_TYPE_F32) {
                    return false;
                }

                switch (op->type) {
                    case GGML_TYPE_F32:
                    case GGML_TYPE_F16:
                    case GGML_TYPE_BF16:
                    case GGML_TYPE_F8_E4M3:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_IQ4_NL:
                    case GGML_TYPE_TQ2_0:
                        return true;
                    default:
                        return false;
                };
            }
        case GGML_OP_DIAG:
            return op->src[0]->type == GGML_TYPE_F32;
        case GGML_OP_OPT_STEP_ADAMW:
        case GGML_OP_OPT_STEP_SGD:
            {
                for (int i = 0; i < GGML_MAX_SRC && op->src[i]; ++i) {
                    if (op->src[i]->type != GGML_TYPE_F32) {
                        return false;
                    }
                }
                return has_simdgroup_reduction;
            }
        case GGML_OP_CUSTOM:
            {
                const char * id = ggml_internal_op_id(op);
                if (id != NULL && strcmp(id, "ggml_internal_dflash2_conv") == 0) {
                    return op->type == GGML_TYPE_F32 &&
                        op->src[0] && op->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous(op->src[0]) &&
                        op->src[1] && op->src[1]->type == GGML_TYPE_F32 && ggml_is_contiguous(op->src[1]) &&
                        op->src[2] && op->src[2]->type == GGML_TYPE_F32 && ggml_is_contiguous(op->src[2]) &&
                        ggml_is_contiguous(op);
                }
                if (id != NULL && strcmp(id, "ggml_internal_top_k_rows") == 0) {
                    const int32_t n_group = ggml_get_op_params_i32(op, GGML_INTERNAL_OP_PARAMS + 1);
                    if (op->type != GGML_TYPE_I32 && op->type != GGML_TYPE_F16 && op->type != GGML_TYPE_F32) {
                        return false;
                    }
                    if (op->nb[0] != ggml_type_size(op->type)) {
                        return false;
                    }
                    if (!op->src[0] || op->src[0]->type != GGML_TYPE_I32) {
                        return false;
                    }
                    if (op->src[1] && op->src[1]->type != GGML_TYPE_F32) {
                        return false;
                    }
                    if (op->src[2] && op->src[2]->type != GGML_TYPE_I32) {
                        return false;
                    }
                    if (op->src[3] && op->src[3]->type != GGML_TYPE_I32) {
                        return false;
                    }
                    if (n_group < 1 || n_group > 32) {
                        return false;
                    }
                    if (n_group == 1) {
                        return (size_t) op->src[0]->ne[0] * sizeof(int32_t) <= dev->props.max_theadgroup_memory_size;
                    }
                    return has_simdgroup_reduction;
                }
                return false;
            }
        default:
            return false;
    }
}

const struct ggml_metal_device_props * ggml_metal_device_get_props(ggml_metal_device_t dev) {
    return &dev->props;
}

static void ggml_metal_device_disable_tensor(ggml_metal_device_t dev) {
    dev->props.has_tensor = false;
}

struct ggml_metal_fusion_info * ggml_metal_device_get_fusion_info(ggml_metal_device_t dev) {
    return dev->finfo;
}

//
// device buffers
//

// max memory buffers that can be mapped to the device
#define GGML_METAL_MAX_BUFFERS 64

struct ggml_metal_buffer_wrapper {
    void   * data;
    size_t   size;

    id<MTLBuffer> metal;
};

struct ggml_metal_buffer {
    void * all_data;
    size_t all_size;

    // if false, the Metal buffer data is allocated in private GPU memory and is not shared with the host
    bool is_shared;
    bool owned;

    // multiple buffers are used only to avoid the maximum buffer size limitation when using mmap
    int n_buffers;
    struct ggml_metal_buffer_wrapper buffers[GGML_METAL_MAX_BUFFERS];

    bool use_residency_sets;

    // optional MTLResidencySet
    // note: cannot use explicitly "id<MTLResidencySet>" here because it is not available on certain OSes
    id rset;

    // pointers to global device
    ggml_metal_device_t dev;
};

static void ggml_metal_log_allocated_size(id<MTLDevice> device, size_t size_aligned) {
#ifndef GGML_METAL_NDEBUG
#if TARGET_OS_OSX || (TARGET_OS_IOS && __clang_major__ >= 15)
    if (@available(macOS 10.12, iOS 16.0, *)) {
        GGML_LOG_DEBUG("%s: allocated buffer, size = %8.2f MiB, (%8.2f / %8.2f)\n",
                __func__,
                size_aligned / 1024.0 / 1024.0,
                device.currentAllocatedSize / 1024.0 / 1024.0,
                device.recommendedMaxWorkingSetSize / 1024.0 / 1024.0);

        if (device.currentAllocatedSize > device.recommendedMaxWorkingSetSize) {
            GGML_LOG_WARN("%s: warning: current allocated size is greater than the recommended max working set size\n", __func__);
        }
    } else {
        GGML_LOG_INFO("%s: allocated buffer, size = %8.2f MiB, (%8.2f)\n",
                __func__,
                size_aligned / 1024.0 / 1024.0,
                device.currentAllocatedSize / 1024.0 / 1024.0);
    }
#endif
#endif
    GGML_UNUSED(device);
    GGML_UNUSED(size_aligned);
}

// rset init
static bool ggml_metal_buffer_rset_init(ggml_metal_buffer_t buf) {
    buf->rset = nil;

    if (!buf->use_residency_sets) {
        return true;
    }

#if defined(GGML_METAL_HAS_RESIDENCY_SETS)
    if (@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, *)) {
        MTLResidencySetDescriptor * desc = [[MTLResidencySetDescriptor alloc] init];
        desc.label = @"ggml_metal";
        desc.initialCapacity = buf->n_buffers;

        NSError * error;
        buf->rset = [buf->dev->mtl_device newResidencySetWithDescriptor:desc error:&error];
        if (error) {
            GGML_LOG_ERROR("%s: error: %s\n", __func__, [[error description] UTF8String]);
            [desc release];
            return false;
        }

        [desc release];

        for (int i = 0; i < buf->n_buffers; i++) {
            [buf->rset addAllocation:buf->buffers[i].metal];
        }

        [buf->rset commit];
        [buf->rset requestResidency];

        return true;
    }
#endif

    return true;
}

// rset free
static void ggml_metal_buffer_rset_free(ggml_metal_buffer_t buf) {
#if defined(GGML_METAL_HAS_RESIDENCY_SETS)
    if (@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, *)) {
        if (buf->rset) {
            [buf->rset endResidency];
            [buf->rset removeAllAllocations];
            [buf->rset commit];
            [buf->rset release];
        }
    }
#else
    GGML_UNUSED(buf);
#endif
}

static void * ggml_metal_host_malloc(size_t n) {
    void * data = NULL;

    kern_return_t err = vm_allocate((vm_map_t) mach_task_self(), (void *) &data, n, VM_FLAGS_ANYWHERE);
    if (err != KERN_SUCCESS) {
        GGML_LOG_ERROR("%s: error: vm_allocate failed\n", __func__);
        return NULL;
    }

    return data;
}

ggml_metal_buffer_t ggml_metal_buffer_init(ggml_metal_device_t dev, size_t size, bool shared) {
    ggml_metal_buffer_t res = calloc(1, sizeof(struct ggml_metal_buffer));

    res->dev = dev;

    const size_t size_page = sysconf(_SC_PAGESIZE);

    size_t size_aligned = size;
    if ((size_aligned % size_page) != 0) {
        size_aligned += (size_page - (size_aligned % size_page));
    }

    const struct ggml_metal_device_props * props_dev = ggml_metal_device_get_props(dev);

    shared = shared && props_dev->use_shared_buffers;

    // allocate shared buffer if the device supports it and it is required by the buffer type
    if (shared) {
        // Patch 0096: 2 MiB-aligned anonymous VM + newBufferWithBytesNoCopy avoids IOGPU 16 KiB
        // store-buffer stalls on Apple Silicon UMA (2.18x bandwidth / 2.28x fewer cyc/B on M3 Pro),
        // while keeping vm_allocate's zero-fill and direct vm_deallocate return-to-OS semantics.
        static _Atomic int align_2mb = -1;
        int use_2mb = atomic_load_explicit(&align_2mb, memory_order_relaxed);
        if (use_2mb < 0) {
            const char * e = getenv("GGML_METAL_ALIGN_2MB");
            use_2mb = (e && atoi(e) == 0) ? 0 : 1;
            atomic_store_explicit(&align_2mb, use_2mb, memory_order_relaxed);
        }
#if TARGET_OS_OSX
        const size_t k2MB = 2ULL * 1024ULL * 1024ULL;
        if (use_2mb && size_aligned >= k2MB) {
            mach_vm_address_t addr = 0;
            kern_return_t kr = mach_vm_map(
                mach_task_self(), &addr, (mach_vm_size_t) size_aligned,
                (mach_vm_offset_t) (k2MB - 1), VM_FLAGS_ANYWHERE,
                MEMORY_OBJECT_NULL, 0, FALSE,
                VM_PROT_DEFAULT, VM_PROT_DEFAULT, VM_INHERIT_DEFAULT);
            if (kr == KERN_SUCCESS && addr != 0) {
                res->all_data = (void *) (uintptr_t) addr;
            }
        }
#else
        GGML_UNUSED(use_2mb);
#endif
        if (res->all_data == NULL) {
            res->all_data = ggml_metal_host_malloc(size_aligned);
        }
        res->is_shared = true;
    } else {
        // use virtual address
        res->all_data = (void *) atomic_fetch_add_explicit(&dev->addr_virt, size_aligned, memory_order_relaxed);
        res->is_shared = false;
    }
    res->all_size = size_aligned;

    res->owned = true;

    res->n_buffers = 1;

    if (res->all_data != NULL) {
        res->buffers[0].size  = size;
        res->buffers[0].metal = nil;

        if (size_aligned > 0) {
            if (props_dev->use_shared_buffers && shared) {
                res->buffers[0].metal = [res->dev->mtl_device newBufferWithBytesNoCopy:res->all_data
                                                                  length:size_aligned
                                                                 options:MTLResourceStorageModeShared
                                                             deallocator:nil];
            } else {
                res->buffers[0].metal = [res->dev->mtl_device newBufferWithLength:size_aligned options:MTLResourceStorageModePrivate];
            }
        }

        res->buffers[0].data = res->all_data;
    }

    if (size_aligned > 0 && (res->all_data == NULL || res->buffers[0].metal == nil)) {
        GGML_LOG_ERROR("%s: error: failed to allocate buffer, size = %8.2f MiB\n", __func__, size_aligned / 1024.0 / 1024.0);
        if (res->is_shared && res->owned && res->all_data != NULL) {
            vm_deallocate((vm_map_t)mach_task_self(), (vm_address_t)res->all_data, res->all_size);
        }
        free(res);
        return NULL;
    }

    res->use_residency_sets = props_dev->use_residency_sets;

    if (!ggml_metal_buffer_rset_init(res)) {
        GGML_LOG_ERROR("%s: error: failed to initialize residency set\n", __func__);
        for (int i = 0; i < res->n_buffers; ++i) {
            if (res->buffers[i].metal != nil) {
                [res->buffers[i].metal release];
            }
        }
        if (res->is_shared && res->owned && res->all_data != NULL) {
            vm_deallocate((vm_map_t)mach_task_self(), (vm_address_t)res->all_data, res->all_size);
        }
        free(res);
        return NULL;
    }

    ggml_metal_device_rsets_add(dev, res->rset);
    for (int i = 0; i < res->n_buffers; i++) {
        ggml_metal_device_rsets_buf_add(dev, res->buffers[i].metal);
    }

    //ggml_metal_log_allocated_size(device, size_aligned);

    return res;
}

ggml_metal_buffer_t ggml_metal_buffer_map(ggml_metal_device_t dev, void * ptr, size_t size, size_t max_tensor_size) {
    ggml_metal_buffer_t res = calloc(1, sizeof(struct ggml_metal_buffer));

    res->dev = dev;

    res->all_data = ptr;
    res->all_size = size;

    res->is_shared = true;
    res->owned = false;

    res->n_buffers = 0;

    const size_t size_page = sysconf(_SC_PAGESIZE);

    // page-align the data ptr
    {
        const uintptr_t offs = (uintptr_t) ptr % size_page;
        ptr  = (void *) ((char *) ptr - offs);
        size += offs;
    }

    size_t size_aligned = size;
    if ((size_aligned % size_page) != 0) {
        size_aligned += (size_page - (size_aligned % size_page));
    }

    const struct ggml_metal_device_props * props_dev = ggml_metal_device_get_props(dev);

    // the buffer fits into the max buffer size allowed by the device
    if (size_aligned <= props_dev->max_buffer_size) {
        res->buffers[res->n_buffers].data  = ptr;
        res->buffers[res->n_buffers].size  = size;
        res->buffers[res->n_buffers].metal = nil;

        if (size_aligned > 0) {
            res->buffers[res->n_buffers].metal = [res->dev->mtl_device newBufferWithBytesNoCopy:ptr length:size_aligned options:MTLResourceStorageModeShared deallocator:nil];

            if (res->buffers[res->n_buffers].metal == nil) {
                GGML_LOG_ERROR("%s: error: failed to allocate buffer, size = %8.2f MiB\n", __func__, size_aligned / 1024.0 / 1024.0);
                free(res);
                return NULL;
            }
        }

        ggml_metal_log_allocated_size(res->dev->mtl_device, size_aligned);

        ++res->n_buffers;
    } else {
        // this overlap between the views will guarantee that the tensor with the maximum size will fully fit into
        // one of the views
        const size_t size_ovlp = ((max_tensor_size + size_page - 1) / size_page + 1) * size_page; // round-up 2 pages just in case
        const size_t size_step = props_dev->max_buffer_size - size_ovlp;
        const size_t size_view = props_dev->max_buffer_size;

        for (size_t i = 0; i < size; i += size_step) {
            const size_t size_step_aligned = (i + size_view <= size) ? size_view : (size_aligned - i);

            res->buffers[res->n_buffers].data  = (void *) ((uint8_t *) ptr + i);
            res->buffers[res->n_buffers].size  = size_step_aligned;
            res->buffers[res->n_buffers].metal = nil;

            if (size_step_aligned > 0) {
                res->buffers[res->n_buffers].metal = [res->dev->mtl_device newBufferWithBytesNoCopy:(void *) ((uint8_t *) ptr + i) length:size_step_aligned options:MTLResourceStorageModeShared deallocator:nil];

                if (res->buffers[res->n_buffers].metal == nil) {
                    GGML_LOG_ERROR("%s: error: failed to allocate buffer, size = %8.2f MiB\n", __func__, size_step_aligned / 1024.0 / 1024.0);
                    free(res);
                    return NULL;
                }
            }

            ggml_metal_log_allocated_size(res->dev->mtl_device, size_step_aligned);

            if (i + size_step < size) {
                GGML_LOG_INFO("\n");
            }

            ++res->n_buffers;
        }
    }

    res->use_residency_sets = props_dev->use_residency_sets;

    if (!ggml_metal_buffer_rset_init(res)) {
        GGML_LOG_ERROR("%s: error: failed to initialize residency set\n", __func__);
        for (int i = 0; i < res->n_buffers; ++i) {
            if (res->buffers[i].metal != nil) {
                [res->buffers[i].metal release];
            }
        }
        if (res->is_shared && res->owned && res->all_data != NULL) {
            vm_deallocate((vm_map_t)mach_task_self(), (vm_address_t)res->all_data, res->all_size);
        }
        free(res);
        return NULL;
    }

    ggml_metal_device_rsets_add(dev, res->rset);
    for (int i = 0; i < res->n_buffers; i++) {
        ggml_metal_device_rsets_buf_add(dev, res->buffers[i].metal);
    }

    return res;
}

void ggml_metal_buffer_free(ggml_metal_buffer_t buf) {
    @autoreleasepool {
        ggml_metal_device_rsets_rm(buf->dev, buf->rset);

        for (int i = 0; i < buf->n_buffers; i++) {
            ggml_metal_device_rsets_buf_rm(buf->dev, buf->buffers[i].metal);
            ggml_metal_device_bp_q8_0_invalidate(buf->dev, buf->buffers[i].metal);
            ggml_metal_device_lossless_tex_invalidate(buf->dev, buf->buffers[i].metal);
            [buf->buffers[i].metal release];
        }

        ggml_metal_buffer_rset_free(buf);
    }

    if (buf->is_shared && buf->owned) {
        vm_deallocate((vm_map_t)mach_task_self(), (vm_address_t)buf->all_data, buf->all_size);
    }

    free(buf);
}

void * ggml_metal_buffer_get_base(ggml_metal_buffer_t buf) {
    return buf->all_data;
}

bool ggml_metal_buffer_is_shared(ggml_metal_buffer_t buf) {
    return buf->is_shared;
}

void ggml_metal_buffer_memset_tensor(ggml_metal_buffer_t buf, struct ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    if (buf->is_shared) {
        memset((char *) tensor->data + offset, value, size);
        return;
    }

    @autoreleasepool {
        // dst
        struct ggml_metal_buffer_id bid_dst = ggml_metal_buffer_get_id(buf, tensor);
        bid_dst.offs += offset;

        id<MTLCommandBuffer> cmd_buf = [buf->dev->mtl_queue commandBufferWithUnretainedReferences];

        {
            id<MTLBlitCommandEncoder> encoder = [cmd_buf blitCommandEncoder];

            [encoder fillBuffer:bid_dst.metal
                          range:NSMakeRange(bid_dst.offs, size)
                          value:value];

            [encoder endEncoding];
        }

        [cmd_buf commit];
        [cmd_buf waitUntilCompleted];
    }
}

void ggml_metal_buffer_set_tensor(ggml_metal_buffer_t buf, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    if (buf->is_shared) {
        memcpy((char *) tensor->data + offset, data, size);
        return;
    }

    @autoreleasepool {
        // src
        void * data_ptr = (void *)(uintptr_t) data; // "const cast" the src data
        id<MTLBuffer> buf_src = [buf->dev->mtl_device newBufferWithBytesNoCopy:data_ptr
                                                               length:size
                                                              options:MTLResourceStorageModeShared
                                                          deallocator:nil];

        GGML_ASSERT(buf_src);

        // dst
        struct ggml_metal_buffer_id bid_dst = ggml_metal_buffer_get_id(buf, tensor);
        bid_dst.offs += offset;

        // note: for experimentation purposes, here we use a semaphore to wait for the copy to complete
        //       this is alternative to waitUntilCompleted, which should be faster, but don't seem to make much difference
        dispatch_semaphore_t completion_semaphore = dispatch_semaphore_create(0);

        id<MTLCommandBuffer> cmd_buf = [buf->dev->mtl_queue commandBufferWithUnretainedReferences];

        {
            id<MTLBlitCommandEncoder> encoder = [cmd_buf blitCommandEncoder];

            [encoder copyFromBuffer:buf_src
                       sourceOffset:0
                           toBuffer:bid_dst.metal
                  destinationOffset:bid_dst.offs
                               size:size];

            [encoder endEncoding];
        }

        [cmd_buf addCompletedHandler:^(id<MTLCommandBuffer> cb) {
                             // TODO: can check for errors here
            GGML_UNUSED(cb);

            dispatch_semaphore_signal(completion_semaphore);
        }];

        [cmd_buf commit];

        dispatch_semaphore_wait(completion_semaphore, DISPATCH_TIME_FOREVER);
        dispatch_release(completion_semaphore);

        //[cmd_buf waitUntilCompleted];

        [buf_src release];
    }
}

void ggml_metal_buffer_get_tensor(ggml_metal_buffer_t buf, const struct ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    if (buf->is_shared) {
        memcpy(data, (const char *) tensor->data + offset, size);
        return;
    }

    @autoreleasepool {
        // src
        struct ggml_metal_buffer_id bid_src = ggml_metal_buffer_get_id(buf, tensor);
        bid_src.offs += offset;

        // dst
        id<MTLBuffer> buf_dst = [buf->dev->mtl_device newBufferWithBytesNoCopy:data
                                                               length:size
                                                              options:MTLResourceStorageModeShared
                                                          deallocator:nil];

        GGML_ASSERT(buf_dst);

        id<MTLCommandBuffer> cmd_buf = [buf->dev->mtl_queue commandBufferWithUnretainedReferences];

        {
            id<MTLBlitCommandEncoder> encoder = [cmd_buf blitCommandEncoder];

            [encoder copyFromBuffer:bid_src.metal
                       sourceOffset:bid_src.offs
                           toBuffer:buf_dst
                  destinationOffset:0
                               size:size];

            [encoder endEncoding];
        }

        [cmd_buf commit];
        [cmd_buf waitUntilCompleted];

        [buf_dst release];
    }
}

static bool ggml_metal_buffer_data_span(const void * const * data, const size_t * sizes, size_t n_tensors, uintptr_t * min_data, uintptr_t * max_data) {
    bool found = false;

    for (size_t i = 0; i < n_tensors; i++) {
        if (sizes[i] == 0) {
            continue;
        }

        const uintptr_t start = (uintptr_t) data[i];
        const uintptr_t end   = start + sizes[i];
        if (!found) {
            *min_data = start;
            *max_data = end;
            found = true;
        } else {
            if (start < *min_data) {
                *min_data = start;
            }
            if (end > *max_data) {
                *max_data = end;
            }
        }
    }

    return found;
}

void ggml_metal_buffer_set_tensor_n(ggml_metal_buffer_t buf, struct ggml_tensor * const * tensors, const void * const * data,
        const size_t * offsets, const size_t * sizes, size_t n_tensors) {
    if (buf->is_shared) {
        for (size_t i = 0; i < n_tensors; i++) {
            if (sizes[i] == 0) {
                continue;
            }
            memcpy((char *) tensors[i]->data + offsets[i], data[i], sizes[i]);
        }
        return;
    }

    uintptr_t min_data = 0, max_data = 0;
    if (!ggml_metal_buffer_data_span(data, sizes, n_tensors, &min_data, &max_data)) {
        return;
    }

    @autoreleasepool {
        void * data_ptr = (void *) min_data;
        id<MTLBuffer> buf_src = [buf->dev->mtl_device newBufferWithBytesNoCopy:data_ptr
                                                               length:max_data - min_data
                                                              options:MTLResourceStorageModeShared
                                                          deallocator:nil];

        GGML_ASSERT(buf_src);

        id<MTLCommandBuffer> cmd_buf = [buf->dev->mtl_queue commandBufferWithUnretainedReferences];

        {
            id<MTLBlitCommandEncoder> encoder = [cmd_buf blitCommandEncoder];

            for (size_t i = 0; i < n_tensors; i++) {
                if (sizes[i] == 0) {
                    continue;
                }

                ggml_backend_buffer_t tensor_buf_ggml = tensors[i]->view_src ? tensors[i]->view_src->buffer : tensors[i]->buffer;
                ggml_metal_buffer_t tensor_buf = (ggml_metal_buffer_t) tensor_buf_ggml->context;
                struct ggml_metal_buffer_id bid_dst = ggml_metal_buffer_get_id(tensor_buf, tensors[i]);
                bid_dst.offs += offsets[i];

                [encoder copyFromBuffer:buf_src
                           sourceOffset:(uintptr_t) data[i] - min_data
                               toBuffer:bid_dst.metal
                      destinationOffset:bid_dst.offs
                                   size:sizes[i]];
            }

            [encoder endEncoding];
        }

        [cmd_buf commit];
        [cmd_buf waitUntilCompleted];

        [buf_src release];
    }
}

void ggml_metal_buffer_get_tensor_n(ggml_metal_buffer_t buf, const struct ggml_tensor * const * tensors, void * const * data,
        const size_t * offsets, const size_t * sizes, size_t n_tensors) {
    if (buf->is_shared) {
        for (size_t i = 0; i < n_tensors; i++) {
            if (sizes[i] == 0) {
                continue;
            }
            memcpy(data[i], (const char *) tensors[i]->data + offsets[i], sizes[i]);
        }
        return;
    }

    uintptr_t min_data = 0, max_data = 0;
    if (!ggml_metal_buffer_data_span((const void * const *) data, sizes, n_tensors, &min_data, &max_data)) {
        return;
    }

    @autoreleasepool {
        id<MTLBuffer> buf_dst = [buf->dev->mtl_device newBufferWithBytesNoCopy:(void *) min_data
                                                               length:max_data - min_data
                                                              options:MTLResourceStorageModeShared
                                                          deallocator:nil];

        GGML_ASSERT(buf_dst);

        id<MTLCommandBuffer> cmd_buf = [buf->dev->mtl_queue commandBufferWithUnretainedReferences];

        {
            id<MTLBlitCommandEncoder> encoder = [cmd_buf blitCommandEncoder];

            for (size_t i = 0; i < n_tensors; i++) {
                if (sizes[i] == 0) {
                    continue;
                }

                ggml_backend_buffer_t tensor_buf_ggml = tensors[i]->view_src ? tensors[i]->view_src->buffer : tensors[i]->buffer;
                ggml_metal_buffer_t tensor_buf = (ggml_metal_buffer_t) tensor_buf_ggml->context;
                struct ggml_metal_buffer_id bid_src = ggml_metal_buffer_get_id(tensor_buf, tensors[i]);
                bid_src.offs += offsets[i];

                [encoder copyFromBuffer:bid_src.metal
                           sourceOffset:bid_src.offs
                               toBuffer:buf_dst
                      destinationOffset:(uintptr_t) data[i] - min_data
                                   size:sizes[i]];
            }

            [encoder endEncoding];
        }

        [cmd_buf commit];
        [cmd_buf waitUntilCompleted];

        [buf_dst release];
    }
}

bool ggml_metal_buffer_cpy_tensor(ggml_metal_buffer_t buf_dst, const struct ggml_tensor * src, struct ggml_tensor * dst) {
    ggml_metal_buffer_t buf_src = (ggml_metal_buffer_t)src->buffer->context;

    const size_t size = ggml_nbytes(src);

    // if both buffers are shared, we can use memcpy directly
    if (buf_dst->is_shared && buf_src->is_shared) {
        memcpy(dst->data, src->data, size);
        return true;
    }

    // for private buffers, we need to use Metal blit commands
    @autoreleasepool {
        struct ggml_metal_buffer_id bid_src = ggml_metal_buffer_get_id(buf_src, src);
        struct ggml_metal_buffer_id bid_dst = ggml_metal_buffer_get_id(buf_dst, dst);

        if (bid_src.metal == nil || bid_dst.metal == nil) {
            return false;
        }

        id<MTLCommandBuffer> cmd_buf = [buf_dst->dev->mtl_queue commandBufferWithUnretainedReferences];

        {
            id<MTLBlitCommandEncoder> encoder = [cmd_buf blitCommandEncoder];

            [encoder copyFromBuffer:bid_src.metal
                       sourceOffset:bid_src.offs
                           toBuffer:bid_dst.metal
                  destinationOffset:bid_dst.offs
                               size:size];

            [encoder endEncoding];
        }

        [cmd_buf commit];
        [cmd_buf waitUntilCompleted];
    }

    return true;
}

bool ggml_metal_buffer_cpy_tensor_n(ggml_metal_buffer_t buf_dst, const struct ggml_tensor * const * srcs, struct ggml_tensor * const * dsts, size_t n_tensors) {
    if (n_tensors == 0) {
        return true;
    }

    bool all_shared = true;
    for (size_t i = 0; i < n_tensors; ++i) {
        ggml_backend_buffer_t src_buf = srcs[i]->view_src ? srcs[i]->view_src->buffer : srcs[i]->buffer;
        ggml_metal_buffer_t buf_src = (ggml_metal_buffer_t) src_buf->context;
        if (!buf_dst->is_shared || !buf_src->is_shared) {
            all_shared = false;
            break;
        }
    }

    if (all_shared) {
        for (size_t i = 0; i < n_tensors; ++i) {
            memcpy(dsts[i]->data, srcs[i]->data, ggml_nbytes(srcs[i]));
        }
        return true;
    }

    // for private buffers, we need to use Metal blit commands
    @autoreleasepool {
        struct ggml_metal_buffer_id * bid_srcs = malloc(n_tensors * sizeof(struct ggml_metal_buffer_id));
        struct ggml_metal_buffer_id * bid_dsts = malloc(n_tensors * sizeof(struct ggml_metal_buffer_id));

        for (size_t i = 0; i < n_tensors; ++i) {
            ggml_backend_buffer_t src_buf = srcs[i]->view_src ? srcs[i]->view_src->buffer : srcs[i]->buffer;
            ggml_backend_buffer_t dst_buf = dsts[i]->view_src ? dsts[i]->view_src->buffer : dsts[i]->buffer;
            ggml_metal_buffer_t buf_src = (ggml_metal_buffer_t) src_buf->context;
            ggml_metal_buffer_t buf_dst_i = (ggml_metal_buffer_t) dst_buf->context;
            bid_srcs[i] = ggml_metal_buffer_get_id(buf_src, srcs[i]);
            bid_dsts[i] = ggml_metal_buffer_get_id(buf_dst_i, dsts[i]);

            if (bid_srcs[i].metal == nil || bid_dsts[i].metal == nil) {
                free(bid_srcs);
                free(bid_dsts);
                return false;
            }
        }

        id<MTLCommandBuffer> cmd_buf = [buf_dst->dev->mtl_queue commandBufferWithUnretainedReferences];

        {
            id<MTLBlitCommandEncoder> encoder = [cmd_buf blitCommandEncoder];

            for (size_t i = 0; i < n_tensors; ++i) {
                [encoder copyFromBuffer:bid_srcs[i].metal
                           sourceOffset:bid_srcs[i].offs
                               toBuffer:bid_dsts[i].metal
                      destinationOffset:bid_dsts[i].offs
                                   size:ggml_nbytes(srcs[i])];
            }

            [encoder endEncoding];
        }

        [cmd_buf commit];
        [cmd_buf waitUntilCompleted];

        free(bid_srcs);
        free(bid_dsts);
    }

    return true;
}

void ggml_metal_buffer_clear(ggml_metal_buffer_t buf, uint8_t value) {
    if (buf->is_shared) {
        memset(buf->all_data, value, buf->all_size);
        return;
    }

    @autoreleasepool {
        id<MTLCommandBuffer> cmd_buf = [buf->dev->mtl_queue commandBufferWithUnretainedReferences];

        {
            id<MTLBlitCommandEncoder> encoder = [cmd_buf blitCommandEncoder];

            [encoder fillBuffer:buf->buffers[0].metal
                          range:NSMakeRange(0, buf->buffers[0].size)
                          value:value];

            [encoder endEncoding];
        }

        [cmd_buf commit];
        [cmd_buf waitUntilCompleted];
    }
}

struct ggml_metal_buffer_id ggml_metal_buffer_get_id(ggml_metal_buffer_t buf, const struct ggml_tensor * t) {
    struct ggml_metal_buffer_id res = { nil, 0 };

    const int64_t tsize = ggml_nbytes(t);

    // find the view that contains the tensor fully
    for (int i = 0; i < buf->n_buffers; ++i) {
        const int64_t ioffs = (int64_t) t->data - (int64_t) buf->buffers[i].data;

        //GGML_LOG_INFO("ioffs = %10ld, tsize = %10ld, sum = %10ld, buf->buffers[%d].size = %10ld\n", ioffs, tsize, ioffs + tsize, i, buf->buffers[i].size);
        if (ioffs >= 0 && ioffs + tsize <= (int64_t) buf->buffers[i].size) {
            res.metal = buf->buffers[i].metal;
            res.offs  = (size_t) ioffs;

            //GGML_LOG_INFO("%s: tensor '%16s', offs = %8ld\n", __func__, t->name, *offs);

            return res;
        }
    }

    GGML_LOG_ERROR("%s: error: tensor '%s' buffer is nil\n", __func__, t->name);

    return res;
}

struct ggml_metal_io_span_rec {
    id<MTLBuffer> metal;
    uint64_t      file_offset;
    size_t        dst_offset;
    size_t        n_bytes;
};

static int ggml_metal_io_span_cmp(const void * a, const void * b) {
    const struct ggml_metal_io_span_rec * sa = (const struct ggml_metal_io_span_rec *) a;
    const struct ggml_metal_io_span_rec * sb = (const struct ggml_metal_io_span_rec *) b;
    if ((uintptr_t) sa->metal != (uintptr_t) sb->metal) {
        return ((uintptr_t) sa->metal < (uintptr_t) sb->metal) ? -1 : 1;
    }
    if (sa->file_offset != sb->file_offset) {
        return (sa->file_offset < sb->file_offset) ? -1 : 1;
    }
    return (sa->dst_offset < sb->dst_offset) ? -1 : (sa->dst_offset > sb->dst_offset ? 1 : 0);
}

// Patch 0102: Batched uncached Metal 3 MTLIO tensor loader directly into a ggml_metal_buffer.
// Coalesces adjacent contiguous file->MTLBuffer spans (<= 64 MiB/op) and pipelines up to 8 concurrent
// MTLIOCommandBuffers so AppleANS3 NVMe sustains 5-6+ GB/s with zero CPU staging/memcpy or page-cache bloat.
bool ggml_metal_buffer_load_tensors_uncached(
        ggml_metal_buffer_t          buf,
        const char                 * path,
        struct ggml_tensor * const * tensors,
        const uint64_t             * file_offsets,
        size_t                       n_tensors) {
    if (!buf || !buf->dev || !buf->dev->mtl_device || !path || !tensors || !file_offsets || n_tensors == 0) {
        return false;
    }
    if (@available(macOS 13.0, iOS 16.0, *)) {
        @autoreleasepool {
            const int64_t t0 = ggml_time_us();
            id<MTLDevice> mtl_dev = buf->dev->mtl_device;
            NSURL * url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path]];
            if (!url) return false;

            NSError * err = nil;
            id<MTLIOFileHandle> fh = nil;
            bool is_uncached = false;
            const char * unc_env = getenv("GGML_METAL_MTLIO_UNCACHED");
            const bool want_uncached = !(unc_env && unc_env[0] != '\0' && atoi(unc_env) == 0);
            SEL sel_uncached = NSSelectorFromString(@"newUncachedIOFileHandleWithURL:error:");
            if (want_uncached && [mtl_dev respondsToSelector:sel_uncached]) {
                fh = ((id<MTLIOFileHandle> (*)(id, SEL, NSURL *, NSError **)) objc_msgSend)(
                    mtl_dev, sel_uncached, url, &err);
                if (fh) is_uncached = true;
            }
            if (!fh) {
                err = nil;
                fh = [mtl_dev newIOFileHandleWithURL:url error:&err];
            }
            if (!fh) return false;

            MTLIOCommandQueueDescriptor * qd = [[MTLIOCommandQueueDescriptor alloc] init];
            qd.type     = MTLIOCommandQueueTypeConcurrent;
            qd.priority = MTLIOPriorityHigh;
            id<MTLIOCommandQueue> ioq = [mtl_dev newIOCommandQueueWithDescriptor:qd error:&err];
            [qd release];
            if (!ioq) { [fh release]; return false; }

            struct ggml_metal_io_span_rec * spans = (struct ggml_metal_io_span_rec *) malloc(n_tensors * sizeof(*spans));
            if (!spans) { [ioq release]; [fh release]; return false; }

            size_t n_valid = 0;
            size_t total_bytes = 0;
            for (size_t i = 0; i < n_tensors; ++i) {
                struct ggml_tensor * t = tensors[i];
                if (!t) continue;
                const size_t nb = ggml_nbytes(t);
                if (nb == 0) continue;
                struct ggml_metal_buffer_id bid = ggml_metal_buffer_get_id(buf, t);
                if (!bid.metal) {
                    free(spans);
                    [ioq release];
                    [fh  release];
                    return false;
                }
                spans[n_valid].metal       = bid.metal;
                spans[n_valid].file_offset = file_offsets[i];
                spans[n_valid].dst_offset  = bid.offs;
                spans[n_valid].n_bytes     = nb;
                n_valid++;
                total_bytes += nb;
            }

            if (n_valid == 0) {
                free(spans);
                [ioq release];
                [fh  release];
                return true;
            }

            qsort(spans, n_valid, sizeof(*spans), ggml_metal_io_span_cmp);

            // Coalesce contiguous file->buffer spans up to 64 MiB per op
            const size_t kMaxOpBytes = 64u * 1024u * 1024u;
            size_t n_merged = 0;
            for (size_t i = 0; i < n_valid; ++i) {
                if (n_merged > 0) {
                    struct ggml_metal_io_span_rec * prev = &spans[n_merged - 1];
                    if (prev->metal == spans[i].metal &&
                        prev->file_offset + prev->n_bytes == spans[i].file_offset &&
                        prev->dst_offset  + prev->n_bytes == spans[i].dst_offset &&
                        prev->n_bytes + spans[i].n_bytes <= kMaxOpBytes) {
                        prev->n_bytes += spans[i].n_bytes;
                        continue;
                    }
                }
                spans[n_merged++] = spans[i];
            }

            // Pipeline up to 8 concurrent MTLIOCommandBuffers (<= 128 MiB per CB)
            const size_t kMaxCbBytes = 128u * 1024u * 1024u;
            const size_t kMaxInFlight = 8;
            id<MTLIOCommandBuffer> ring[8] = { nil };
            size_t ring_head = 0;
            size_t ring_cnt  = 0;
            bool ok = true;

            size_t idx = 0;
            while (idx < n_merged && ok) {
                if (ring_cnt == kMaxInFlight) {
                    id<MTLIOCommandBuffer> old = ring[ring_head];
                    [old waitUntilCompleted];
                    if (old.status != MTLIOStatusComplete) ok = false;
                    [old release];
                    ring[ring_head] = nil;
                    ring_head = (ring_head + 1) % kMaxInFlight;
                    ring_cnt--;
                    if (!ok) break;
                }

                id<MTLIOCommandBuffer> iocb = [[ioq commandBuffer] retain];
                size_t cb_bytes = 0;
                while (idx < n_merged) {
                    const struct ggml_metal_io_span_rec * s = &spans[idx];
                    if (cb_bytes > 0 && cb_bytes + s->n_bytes > kMaxCbBytes) {
                        break;
                    }
                    // Split >64 MiB single tensors into 64 MiB chunks so NVMe queue stays saturated
                    size_t off = 0;
                    while (off < s->n_bytes) {
                        const size_t chunk = (s->n_bytes - off > kMaxOpBytes) ? kMaxOpBytes : (s->n_bytes - off);
                        [iocb loadBuffer:s->metal
                                  offset:s->dst_offset + off
                                    size:chunk
                            sourceHandle:fh
                      sourceHandleOffset:s->file_offset + off];
                        off += chunk;
                    }
                    cb_bytes += s->n_bytes;
                    idx++;
                }
                [iocb commit];
                ring[(ring_head + ring_cnt) % kMaxInFlight] = iocb;
                ring_cnt++;
            }

            while (ring_cnt > 0) {
                id<MTLIOCommandBuffer> old = ring[ring_head];
                [old waitUntilCompleted];
                if (old.status != MTLIOStatusComplete) ok = false;
                [old release];
                ring[ring_head] = nil;
                ring_head = (ring_head + 1) % kMaxInFlight;
                ring_cnt--;
            }

            const double dt_s = (double) (ggml_time_us() - t0) / 1e6;
            const double gib  = (double) total_bytes / (1024.0 * 1024.0 * 1024.0);
            if (ok && total_bytes >= 32u * 1024u * 1024u) {
                GGML_LOG_INFO("%s: MTLIO (%s) loaded %.2f GiB (%zu tensors -> %zu spans) in %.3f s (%.2f GiB/s)\n",
                              __func__, is_uncached ? "uncached" : "cached",
                              gib, n_valid, n_merged, dt_s, dt_s > 1e-6 ? (gib / dt_s) : 0.0);
            }

            free(spans);
            [ioq release];
            [fh  release];
            return ok;
        }
    }
    return false;
}
