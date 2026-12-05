// Exercise the provider on a real device while observing frees and injecting a
// failed stream completion. The kernel must read descriptors asynchronously.
#include <atomic>
#include <iostream>
#include <stdexcept>

#include "mooncake_ahe_extension.cpp"

namespace {
std::atomic<size_t> host_frees{0};
std::atomic<bool> fail_sync_once{false};

void Check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
}  // namespace

extern "C" hipError_t __real_hipHostFree(void* ptr);
extern "C" hipError_t __wrap_hipHostFree(void* ptr) {
    ++host_frees;
    return __real_hipHostFree(ptr);
}

extern "C" hipError_t __real_hipStreamSynchronize(hipStream_t stream);
extern "C" hipError_t __wrap_hipStreamSynchronize(hipStream_t stream) {
    if (fail_sync_once.exchange(false)) return hipErrorUnknown;
    return __real_hipStreamSynchronize(stream);
}

int main() {
    int device_count = 0;
    if (hipGetDeviceCount(&device_count) != hipSuccess || device_count == 0) {
        std::cerr << "SKIP: no HIP device\n";
        return 77;
    }
    try {
        constexpr size_t bytes = 4 * 1024 * 1024;
        void* host = nullptr;
        void* mapped = nullptr;
        void* device = nullptr;
        Check(AllocMapped(nullptr, 0, bytes, &host, &mapped) ==
                  MOONCAKE_EXT_STATUS_OK,
              "mapped input allocation failed");
        Check(hipMalloc(&device, 2 * bytes) == hipSuccess,
              "device allocation failed");
        auto* input = static_cast<unsigned char*>(host);
        for (size_t i = 0; i < bytes; ++i) input[i] = (i * 17 + i / 251) % 256;
        void* handle = CreateHandle(nullptr, 0, 4);
        Check(handle != nullptr, "handle creation failed");

        auto submit = [&](size_t count, size_t width, uint32_t stream,
                          size_t offset = 0) {
            std::vector<mooncake_ahe_copy_range> ranges;
            for (size_t i = 0; i < count; ++i) {
                ranges.push_back(
                    {input + i * width,
                     static_cast<unsigned char*>(mapped) + i * width,
                     reinterpret_cast<uint64_t>(device) + offset + i * width,
                     width});
            }
            Check(SubmitEntry(nullptr, handle, ranges.data(), ranges.size(),
                              stream) == MOONCAKE_EXT_STATUS_OK,
                  "submit failed");
        };
        auto verify = [&](size_t length, size_t offset = 0) {
            std::vector<unsigned char> result(length);
            Check(hipMemcpy(result.data(),
                            static_cast<unsigned char*>(device) + offset,
                            length, hipMemcpyDeviceToHost) == hipSuccess,
                  "verification read failed");
            Check(std::memcmp(result.data(), input, length) == 0,
                  "copy mismatch or descriptors reused before completion");
        };
        auto sync = [&] {
            Check(SyncEntry(nullptr, handle) == MOONCAKE_EXT_STATUS_OK,
                  "sync failed");
            Check(
                host_frees == 0,
                "sync freed pinned descriptors and can synchronize other work");
        };

        // Both sizes exceed the previous 64 KiB descriptor cache limit.
        for (size_t count : {4096u, 32768u, 4096u, 32768u}) {
            submit(count, 16, 0);
            sync();
            verify(count * 16);
        }
        std::cout << "PASS: large descriptors, growth and repeated reuse\n";

        // Two submissions to the same stream must keep separate descriptors.
        submit(4096, 16, 0);
        submit(8192, 16, 0, bytes);
        sync();
        verify(4096 * 16);
        verify(8192 * 16, bytes);
        submit(128, 16 * 1024, 1);
        sync();
        verify(128 * 16 * 1024);
        std::cout << "PASS: pending ownership and grouped copies\n";

        submit(8192, 16, 2);
        fail_sync_once = true;
        Check(SyncEntry(nullptr, handle) == MOONCAKE_EXT_STATUS_IO_ERROR,
              "failed completion was ignored");
        Check(host_frees == 0, "failed sync freed an in-flight descriptor");
        sync();
        verify(8192 * 16);
        std::cout << "PASS: failed completion retains ownership until retry\n";

        // Outstanding descriptors exceed the pool budget. Further submissions
        // must retain copy correctness through the existing DMA fallback.
        for (size_t i = 0; i < 70; ++i) submit(32768, 16, 3);
        sync();
        verify(32768 * 16);
        auto* state = static_cast<DeviceHandle*>(handle);
        Check(state->descriptor_bytes <= kMaxDescriptorPoolBytes,
              "descriptor pool exceeded its budget");
        Check(state->descriptor_dma_fallbacks > 0,
              "pool exhaustion did not exercise DMA fallback");
        const auto allocations = state->descriptor_allocations;
        for (int i = 0; i < 3; ++i) {
            submit(32768, 16, 3);
            sync();
        }
        Check(state->descriptor_allocations == allocations,
              "completed descriptors were not reused");
        std::cout
            << "PASS: bounded pool, DMA fallback and reuse after saturation\n";

        // The idle pool is full of blocks smaller than this next submission.
        // Splitting the descriptors must preserve scatter instead of issuing
        // 65,536 individual DMA copies whenever the batch size grows.
        const auto dma_fallbacks = state->descriptor_dma_fallbacks;
        const auto fragmented_start = Clock::now();
        submit(65536, 16, 0);
        sync();
        std::cout << "fragmented_batch_us="
                  << ElapsedUs(fragmented_start, Clock::now())
                  << " dma_fallbacks_delta="
                  << state->descriptor_dma_fallbacks - dma_fallbacks << '\n';
        verify(65536 * 16);
        Check(state->descriptor_dma_fallbacks == dma_fallbacks,
              "fragmented idle pool forced per-range DMA for a fitting batch");
        Check(state->descriptor_allocations == allocations,
              "fragmented idle blocks were not reused");
        std::cout
            << "PASS: larger batches scatter across fragmented idle blocks\n";

        DestroyEntry(nullptr, handle);
        Check(host_frees == allocations,
              "handle destruction did not free all descriptor allocations");
        FreeMapped(nullptr, host);
        Check(hipFree(device) == hipSuccess, "device cleanup failed");
        std::cout << "PASS: descriptor cleanup on handle destruction\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
