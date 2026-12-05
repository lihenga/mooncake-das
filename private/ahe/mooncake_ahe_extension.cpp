/**
 * Private accelerator host-to-device extension.
 *
 * Owns the scatter kernel, the persistent per-device stream pool, the
 * synchronization workers and the mapped pinned allocator. The public tree
 * only knows the C ABI in ext/mooncake_private_ext_abi.h; when this library is
 * absent the client keeps its per-range DMA fallback.
 *
 * Everything HIP-related is serialized through one process-wide lock for the
 * same reason the public device used to: pinned-buffer deleters can run during
 * static teardown, after runtime state has already been torn down.
 */

#include "ext/mooncake_private_ext_abi.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <list>
#include <iterator>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include <dlfcn.h>
#include <sys/stat.h>
#include <unistd.h>

namespace {

// Streams created per device when the caller does not ask for a count.
constexpr uint32_t kDefaultStreamCount = 4;
// Below this many ranges a plain DMA submission is cheaper than a kernel.
constexpr size_t kKernelMinRanges = 32;
// Blocks are launched with one warp-friendly block per range.
constexpr unsigned int kKernelThreads = 256;

std::shared_mutex& HipRuntimeStateMutex() {
    // Intentionally leaked: worker threads and pinned deleters may still touch
    // it while static destructors run.
    static auto* mutex = new std::shared_mutex();
    return *mutex;
}

struct DeviceRange {
    uint64_t dst_addr;
    uint64_t src_addr;
    uint64_t size;
};

struct DescriptorBuffer {
    void* host = nullptr;
    void* device = nullptr;
    size_t capacity = 0;
};

struct StreamSlot {
    ~StreamSlot() {
        if (worker.joinable()) {
            {
                std::lock_guard<std::mutex> lock(mutex);
                stopping = true;
            }
            task_cv.notify_one();
            worker.join();
        }
        if (stream != nullptr) {
            std::unique_lock<std::shared_mutex> lock(HipRuntimeStateMutex());
            (void)hipSetDevice(ordinal);
            (void)hipStreamDestroy(stream);
            stream = nullptr;
        }
    }

    hipStream_t stream = nullptr;
    int ordinal = -1;
    std::mutex mutex;
    std::condition_variable task_cv;
    std::condition_variable done_cv;
    std::thread worker;
    bool has_task = false;
    bool stopping = false;
    bool result = false;
    uint64_t runtime_lock_wait_us = 0;
    uint64_t stream_sync_us = 0;
};

struct DeviceHandle {
    int ordinal = -1;
    std::vector<std::unique_ptr<StreamSlot>> slots;
    // Mapped descriptor arrays still referenced by a queued kernel.
    std::list<DescriptorBuffer> pending_descriptors;
    std::list<DescriptorBuffer> idle_descriptors;
    size_t descriptor_bytes = 0;
    size_t descriptor_allocations = 0;
    size_t descriptor_reuses = 0;
    size_t descriptor_dma_fallbacks = 0;
};

// Includes pending and idle allocations; exhaustion uses the existing DMA path.
constexpr size_t kMaxDescriptorPoolBytes = 64 * 1024 * 1024;
using Clock = std::chrono::steady_clock;

uint64_t ElapsedUs(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration_cast<std::chrono::microseconds>(end - start)
        .count();
}

bool TraceEnabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("MC_STORE_DFS_READ_TRACE");
        return value && (std::strcmp(value, "1") == 0 ||
                         std::strcmp(value, "true") == 0);
    }();
    return enabled;
}

// Caller holds the runtime lock. Nodes remain owned until handle destruction,
// avoiding hipHostFree's implicit device synchronization in submit/sync.
std::list<DescriptorBuffer>::iterator AcquireDescriptor(DeviceHandle& handle,
                                                        size_t bytes) {
    auto best = handle.idle_descriptors.end();
    auto largest = best;
    for (auto it = handle.idle_descriptors.begin();
         it != handle.idle_descriptors.end(); ++it) {
        if (it->device && (largest == handle.idle_descriptors.end() ||
                           it->capacity > largest->capacity)) {
            largest = it;
        }
        if (it->device && it->capacity >= bytes &&
            (best == handle.idle_descriptors.end() ||
             it->capacity < best->capacity)) {
            best = it;
        }
    }
    if (best != handle.idle_descriptors.end()) {
        ++handle.descriptor_reuses;
        return best;
    }
    if (bytes > kMaxDescriptorPoolBytes - handle.descriptor_bytes) {
        // A larger batch can span idle blocks instead of permanently falling
        // back to per-range DMA after smaller batches filled the pool.
        if (largest != handle.idle_descriptors.end()) {
            ++handle.descriptor_reuses;
            return largest;
        }
        ++handle.descriptor_dma_fallbacks;
        return best;
    }
    size_t capacity = 64 * 1024;
    while (capacity < bytes) capacity *= 2;
    if (capacity > kMaxDescriptorPoolBytes - handle.descriptor_bytes) {
        capacity = bytes;
    }
    // Allocate tracking first, so an exception cannot lose a pinned allocation.
    handle.idle_descriptors.emplace_back();
    auto descriptor = std::prev(handle.idle_descriptors.end());
    if (hipHostMalloc(&descriptor->host, capacity, hipHostMallocMapped) !=
        hipSuccess) {
        (void)hipGetLastError();
        handle.idle_descriptors.erase(descriptor);
        return handle.idle_descriptors.end();
    }
    descriptor->capacity = capacity;
    handle.descriptor_bytes += capacity;
    ++handle.descriptor_allocations;
    if (hipHostGetDevicePointer(&descriptor->device, descriptor->host, 0) !=
        hipSuccess) {
        (void)hipGetLastError();
        descriptor->device = nullptr;
        return handle.idle_descriptors.end();
    }
    return descriptor;
}

struct KernelModule {
    hipModule_t module = nullptr;
    hipFunction_t function = nullptr;
    hipFunction_t grouped = nullptr;
};

std::mutex& KernelMutex() {
    static auto* mutex = new std::mutex();
    return *mutex;
}

std::unordered_map<int, KernelModule>& KernelModules() {
    static auto* modules = new std::unordered_map<int, KernelModule>();
    return *modules;
}

// Per-device record of a failed kernel load. Caching it keeps a missing or
// incompatible kernel from being retried (and warning) on every batch; the
// caller simply stays on the per-range DMA path.
std::unordered_map<int, bool>& KernelLoadFailures() {
    static auto* failures = new std::unordered_map<int, bool>();
    return *failures;
}

std::string DirectoryOfSelf() {
    static int anchor = 0;
    Dl_info info{};
    if (dladdr(&anchor, &info) == 0 || info.dli_fname == nullptr) return {};
    const std::string path = info.dli_fname;
    const size_t slash = path.find_last_of('/');
    if (slash == std::string::npos) return ".";
    return path.substr(0, slash);
}

std::string KernelPath() {
    // Pre-change override: an explicit path wins when set. The old
    // implementation accepted either the kernel file or the directory that
    // holds it, so a directory is still expanded to the default file name.
    const char* override_path = std::getenv("MC_COPY_KERNEL_PATH");
    if (override_path != nullptr && override_path[0] != '\0') {
        struct stat info{};
        if (::stat(override_path, &info) == 0 && S_ISDIR(info.st_mode)) {
            return std::string(override_path) + "/mc_copy_kernel.co";
        }
        return override_path;
    }
    // Resolved relative to this shared object; deployment keeps the kernel in
    // the same directory as the provider.
    const std::string dir = DirectoryOfSelf();
    if (dir.empty()) return {};
    const std::string beside = dir + "/mc_copy_kernel.co";
    if (::access(beside.c_str(), R_OK) == 0) return beside;
    // Wheels keep the kernel one level up, inside the python package.
    const std::string packaged = dir + "/../mooncake/mc_copy_kernel.co";
    if (::access(packaged.c_str(), R_OK) == 0) return packaged;
    return {};
}

// Caller must hold the runtime lock and have selected `ordinal`.
bool LoadKernel(int ordinal, bool request_grouped, hipFunction_t* out,
                bool* used_grouped) {
    std::lock_guard<std::mutex> lock(KernelMutex());
    auto& modules = KernelModules();
    auto it = modules.find(ordinal);
    if (it != modules.end()) {
        *used_grouped = request_grouped && it->second.grouped;
        *out = *used_grouped ? it->second.grouped : it->second.function;
        return true;
    }
    auto& failures = KernelLoadFailures();
    if (failures.count(ordinal) != 0) return false;
    const std::string path = KernelPath();
    if (path.empty()) {
        failures[ordinal] = true;
        return false;
    }

    hipModule_t module = nullptr;
    if (hipModuleLoad(&module, path.c_str()) != hipSuccess) {
        (void)hipGetLastError();
        failures[ordinal] = true;
        return false;
    }
    hipFunction_t function = nullptr;
    if (hipModuleGetFunction(&function, module, "MCStoreH2DScatterKernel") !=
            hipSuccess ||
        function == nullptr) {
        (void)hipGetLastError();
        (void)hipModuleUnload(module);
        failures[ordinal] = true;
        return false;
    }
    hipFunction_t grouped = nullptr;
    hipDeviceProp_t properties{};
    const bool tuned_device =
        hipGetDeviceProperties(&properties, ordinal) == hipSuccess &&
        std::strncmp(properties.gcnArchName, "gfx936", 6) == 0;
    if (tuned_device &&
        hipModuleGetFunction(&grouped, module, "MCStoreH2DGroupedKernel") !=
            hipSuccess) {
        (void)hipGetLastError();
        grouped = nullptr;
    }
    try {
        modules.emplace(ordinal, KernelModule{module, function, grouped});
    } catch (...) {
        (void)hipModuleUnload(module);
        return false;
    }
    *used_grouped = request_grouped && grouped;
    *out = *used_grouped ? grouped : function;
    return true;
}

void StartWorker(int ordinal, StreamSlot* slot) {
    slot->worker = std::thread([ordinal, slot]() {
        {
            std::unique_lock<std::shared_mutex> lock(HipRuntimeStateMutex());
            (void)hipSetDevice(ordinal);
        }
        while (true) {
            std::unique_lock<std::mutex> lock(slot->mutex);
            slot->task_cv.wait(
                lock, [slot] { return slot->has_task || slot->stopping; });
            if (slot->stopping && !slot->has_task) break;
            lock.unlock();

            bool ok = false;
            const auto lock_start = Clock::now();
            auto sync_start = lock_start;
            auto sync_end = lock_start;
            {
                std::shared_lock<std::shared_mutex> runtime(
                    HipRuntimeStateMutex());
                sync_start = Clock::now();
                ok = hipStreamSynchronize(slot->stream) == hipSuccess;
                sync_end = Clock::now();
                if (!ok) (void)hipGetLastError();
            }

            lock.lock();
            slot->result = ok;
            slot->runtime_lock_wait_us = ElapsedUs(lock_start, sync_start);
            slot->stream_sync_us = ElapsedUs(sync_start, sync_end);
            slot->has_task = false;
            lock.unlock();
            slot->done_cv.notify_all();
        }
    });
}

int SyncHandle(DeviceHandle* handle) {
    if (handle == nullptr) return MOONCAKE_EXT_STATUS_INVALID_ARGUMENT;
    if (handle->slots.empty()) return MOONCAKE_EXT_STATUS_UNAVAILABLE;
    const auto start = Clock::now();

    for (auto& slot : handle->slots) {
        std::lock_guard<std::mutex> lock(slot->mutex);
        if (slot->stopping || slot->has_task) {
            return MOONCAKE_EXT_STATUS_UNAVAILABLE;
        }
    }
    // Capture ownership before the stream boundary. A concurrent submission
    // stays pending for the next sync, even if this sync also waits for it.
    std::list<DescriptorBuffer> descriptors;
    auto capture_acquired = start;
    {
        std::unique_lock<std::shared_mutex> runtime(HipRuntimeStateMutex());
        capture_acquired = Clock::now();
        descriptors.splice(descriptors.end(), handle->pending_descriptors);
    }
    const auto captured = Clock::now();
    for (auto& slot : handle->slots) {
        std::lock_guard<std::mutex> lock(slot->mutex);
        slot->has_task = true;
    }
    for (auto& slot : handle->slots) slot->task_cv.notify_one();

    bool ok = true;
    uint64_t max_worker_lock_wait_us = 0;
    uint64_t max_stream_sync_us = 0;
    for (auto& slot : handle->slots) {
        std::unique_lock<std::mutex> lock(slot->mutex);
        slot->done_cv.wait(lock, [&slot] { return !slot->has_task; });
        ok = ok && slot->result;
        max_worker_lock_wait_us =
            std::max(max_worker_lock_wait_us, slot->runtime_lock_wait_us);
        max_stream_sync_us = std::max(max_stream_sync_us, slot->stream_sync_us);
    }

    const auto workers_done = Clock::now();
    std::unique_lock<std::shared_mutex> runtime(HipRuntimeStateMutex());
    const auto recycle_acquired = Clock::now();
    if (!ok) {
        // A failed sync does not prove that the device stopped reading.
        handle->pending_descriptors.splice(handle->pending_descriptors.end(),
                                           descriptors);
    } else {
        handle->idle_descriptors.splice(handle->idle_descriptors.end(),
                                        descriptors);
    }
    const size_t pool_bytes = handle->descriptor_bytes;
    const size_t allocations = handle->descriptor_allocations;
    const size_t reuses = handle->descriptor_reuses;
    const size_t dma_fallbacks = handle->descriptor_dma_fallbacks;
    runtime.unlock();
    const auto end = Clock::now();
    if (TraceEnabled()) {
        std::fprintf(
            stderr,
            "ahe_sync: device=%d success=%d capture_us=%llu "
            "worker_join_us=%llu max_worker_lock_wait_us=%llu "
            "max_stream_sync_us=%llu recycle_lock_wait_us=%llu "
            "recycle_us=%llu total_us=%llu descriptor_pool_bytes=%zu "
            "descriptor_allocations=%zu descriptor_reuses=%zu "
            "descriptor_dma_fallbacks=%zu\n",
            handle->ordinal, static_cast<int>(ok),
            static_cast<unsigned long long>(ElapsedUs(start, capture_acquired)),
            static_cast<unsigned long long>(ElapsedUs(captured, workers_done)),
            static_cast<unsigned long long>(max_worker_lock_wait_us),
            static_cast<unsigned long long>(max_stream_sync_us),
            static_cast<unsigned long long>(
                ElapsedUs(workers_done, recycle_acquired)),
            static_cast<unsigned long long>(ElapsedUs(recycle_acquired, end)),
            static_cast<unsigned long long>(ElapsedUs(start, end)), pool_bytes,
            allocations, reuses, dma_fallbacks);
    }
    return ok ? MOONCAKE_EXT_STATUS_OK : MOONCAKE_EXT_STATUS_IO_ERROR;
}

int SyncEntry(void*, void* handle) {
    return SyncHandle(static_cast<DeviceHandle*>(handle));
}

void* CreateHandle(void*, int device_ordinal, uint32_t stream_count) {
    if (device_ordinal < 0) return nullptr;
    try {
        auto handle = std::make_unique<DeviceHandle>();
        handle->ordinal = device_ordinal;

        const uint32_t count =
            stream_count == 0 ? kDefaultStreamCount : stream_count;
        handle->slots.reserve(count);
        {
            std::unique_lock<std::shared_mutex> runtime(HipRuntimeStateMutex());
            int device_count = 0;
            if (hipGetDeviceCount(&device_count) != hipSuccess ||
                device_ordinal >= device_count) {
                (void)hipGetLastError();
                return nullptr;
            }
            if (hipSetDevice(device_ordinal) != hipSuccess) {
                (void)hipGetLastError();
                return nullptr;
            }
            for (uint32_t i = 0; i < count; ++i) {
                auto slot = std::make_unique<StreamSlot>();
                slot->ordinal = device_ordinal;
                if (hipStreamCreate(&slot->stream) != hipSuccess) {
                    (void)hipGetLastError();
                    return nullptr;
                }
                handle->slots.push_back(std::move(slot));
            }
        }
        for (auto& slot : handle->slots)
            StartWorker(device_ordinal, slot.get());
        return handle.release();
    } catch (...) {
        // Never let a C++ exception cross the C ABI boundary.
        return nullptr;
    }
}

int SubmitImpl(void*, void* opaque, const mooncake_ahe_copy_range* ranges,
               size_t range_count, uint32_t stream_key) {
    auto* handle = static_cast<DeviceHandle*>(opaque);
    if (handle == nullptr || handle->slots.empty()) {
        return MOONCAKE_EXT_STATUS_INVALID_ARGUMENT;
    }
    if (range_count == 0) return MOONCAKE_EXT_STATUS_OK;
    if (ranges == nullptr) return MOONCAKE_EXT_STATUS_INVALID_ARGUMENT;

    bool all_mapped = true;
    bool grouped_shape = range_count >= 128;
    for (size_t i = 0; i < range_count; ++i) {
        if (ranges[i].src == nullptr || ranges[i].dst == 0 ||
            ranges[i].size == 0) {
            return MOONCAKE_EXT_STATUS_INVALID_ARGUMENT;
        }
        if (ranges[i].src_device == nullptr) all_mapped = false;
        grouped_shape = grouped_shape && ranges[i].size >= 16 * 1024 &&
                        ranges[i].size <= 64 * 1024 &&
                        ranges[i].size == ranges[0].size &&
                        ((ranges[i].dst |
                          reinterpret_cast<uintptr_t>(ranges[i].src_device)) &
                         7) == 0;
    }

    StreamSlot& slot =
        *handle->slots[static_cast<size_t>(stream_key) % handle->slots.size()];

    std::unique_lock<std::shared_mutex> runtime(HipRuntimeStateMutex());
    if (hipSetDevice(handle->ordinal) != hipSuccess) {
        (void)hipGetLastError();
        return MOONCAKE_EXT_STATUS_IO_ERROR;
    }

    size_t submitted_ranges = 0;
    if (all_mapped && range_count >= kKernelMinRanges &&
        range_count <= UINT32_MAX &&
        range_count <=
            std::numeric_limits<size_t>::max() / sizeof(DeviceRange)) {
        hipFunction_t function = nullptr;
        bool grouped_kernel = false;
        if (LoadKernel(handle->ordinal, grouped_shape, &function,
                       &grouped_kernel)) {
            while (submitted_ranges < range_count) {
                const size_t remaining = range_count - submitted_ranges;
                auto descriptor =
                    AcquireDescriptor(*handle, remaining * sizeof(DeviceRange));
                if (descriptor == handle->idle_descriptors.end()) break;
                const size_t batch_count = std::min(
                    remaining, descriptor->capacity / sizeof(DeviceRange));
                auto* descriptors = static_cast<DeviceRange*>(descriptor->host);
                for (size_t i = 0; i < batch_count; ++i) {
                    const auto& range = ranges[submitted_ranges + i];
                    descriptors[i] = DeviceRange{
                        range.dst, reinterpret_cast<uint64_t>(range.src_device),
                        range.size};
                }
                uint64_t count = batch_count;
                void* device_descriptors = descriptor->device;
                void* args[] = {&device_descriptors, &count};
                size_t blocks = batch_count;
                if (grouped_kernel) {
                    constexpr size_t kGroupsPerBlock = kKernelThreads / 64;
                    constexpr size_t kTargetBlocks = 32;
                    constexpr size_t kWorkers = kGroupsPerBlock * kTargetBlocks;
                    blocks = std::min<size_t>(
                        1 + (batch_count - 1) / kGroupsPerBlock, kTargetBlocks);
                    const size_t tail = batch_count % kWorkers;
                    if (batch_count > kWorkers && tail &&
                        tail <= kTargetBlocks) {
                        const size_t rounds = batch_count / kWorkers;
                        blocks =
                            1 + (batch_count - 1) / (kGroupsPerBlock * rounds);
                    }
                }
                handle->pending_descriptors.splice(
                    handle->pending_descriptors.end(), handle->idle_descriptors,
                    descriptor);
                const hipError_t launch = hipModuleLaunchKernel(
                    function, static_cast<unsigned int>(blocks), 1, 1,
                    kKernelThreads, 1, 1, 0, slot.stream, args, nullptr);
                if (launch == hipSuccess) {
                    submitted_ranges += batch_count;
                    continue;
                }
                // Keep ownership until sync, including an uncertain launch.
                (void)hipGetLastError();
                break;
            }
        }
    }

    bool ok = true;
    for (size_t i = submitted_ranges; i < range_count; ++i) {
        if (hipMemcpyAsync(reinterpret_cast<void*>(ranges[i].dst),
                           ranges[i].src, ranges[i].size, hipMemcpyHostToDevice,
                           slot.stream) != hipSuccess) {
            (void)hipGetLastError();
            ok = false;
        }
    }
    return ok ? MOONCAKE_EXT_STATUS_OK : MOONCAKE_EXT_STATUS_IO_ERROR;
}

int SubmitEntry(void* user_data, void* opaque,
                const mooncake_ahe_copy_range* ranges, size_t range_count,
                uint32_t stream_key) {
    try {
        return SubmitImpl(user_data, opaque, ranges, range_count, stream_key);
    } catch (...) {
        return MOONCAKE_EXT_STATUS_IO_ERROR;
    }
}

void DestroyEntry(void*, void* opaque) {
    auto* handle = static_cast<DeviceHandle*>(opaque);
    if (handle == nullptr) return;
    if (SyncHandle(handle) != MOONCAKE_EXT_STATUS_OK) return;
    {
        std::unique_lock<std::shared_mutex> runtime(HipRuntimeStateMutex());
        (void)hipSetDevice(handle->ordinal);
        for (auto& descriptor : handle->idle_descriptors) {
            if (descriptor.host) (void)hipHostFree(descriptor.host);
        }
    }
    delete handle;
}

int AllocMapped(void*, int device_ordinal, uint64_t size, void** host_ptr,
                void** device_ptr) {
    if (host_ptr == nullptr || device_ptr == nullptr || size == 0 ||
        device_ordinal < 0) {
        return MOONCAKE_EXT_STATUS_INVALID_ARGUMENT;
    }
    *host_ptr = nullptr;
    *device_ptr = nullptr;

    std::unique_lock<std::shared_mutex> runtime(HipRuntimeStateMutex());
    if (hipSetDevice(device_ordinal) != hipSuccess) {
        (void)hipGetLastError();
        return MOONCAKE_EXT_STATUS_IO_ERROR;
    }
    void* host = nullptr;
    if (hipHostMalloc(&host, static_cast<size_t>(size), hipHostMallocMapped) !=
        hipSuccess) {
        (void)hipGetLastError();
        return MOONCAKE_EXT_STATUS_IO_ERROR;
    }
    void* device = nullptr;
    if (hipHostGetDevicePointer(&device, host, 0) != hipSuccess) {
        (void)hipGetLastError();
        (void)hipHostFree(host);
        return MOONCAKE_EXT_STATUS_IO_ERROR;
    }
    *host_ptr = host;
    *device_ptr = device;
    return MOONCAKE_EXT_STATUS_OK;
}

void FreeMapped(void*, void* host_ptr) {
    if (host_ptr == nullptr) return;
    std::unique_lock<std::shared_mutex> runtime(HipRuntimeStateMutex());
    (void)hipHostFree(host_ptr);
}

}  // namespace

extern "C" __attribute__((visibility("default"))) int
mooncake_ahe_extension_get(mooncake_ahe_ext* extension) {
    if (extension == nullptr ||
        extension->abi_version != MOONCAKE_AHE_ABI_VERSION ||
        extension->struct_size < sizeof(mooncake_ahe_ext)) {
        return MOONCAKE_EXT_STATUS_INVALID_ARGUMENT;
    }
    extension->user_data = nullptr;
    extension->create = &CreateHandle;
    extension->submit = &SubmitEntry;
    extension->sync = &SyncEntry;
    extension->destroy = &DestroyEntry;
    extension->alloc_mapped = &AllocMapped;
    extension->free_mapped = &FreeMapped;
    return MOONCAKE_EXT_STATUS_OK;
}
