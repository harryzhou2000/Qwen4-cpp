// Probe Windows commit separately from available RAM for a read-only model slice.
// Uses the CUDA driver only. Run with CUDA_VISIBLE_DEVICES set to one device.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <psapi.h>
#include <cuda.h>
#include <cstdio>
#include <cstdlib>
#include <cwchar>

constexpr size_t MiB = 1u << 20;
constexpr size_t bytes = 1024 * MiB;

static void check(CUresult rc, const char* call) {
    if (rc == CUDA_SUCCESS) return;
    const char* why = nullptr;
    cuGetErrorString(rc, &why);
    std::fprintf(stderr, "%s failed (%d) %s\n", call, int(rc), why ? why : "");
    std::exit(1);
}

#define CU(call) check((call), #call)

struct Snapshot {
    double priv, committed, available, gpu;
};

static Snapshot measure() {
    CU(cuCtxSynchronize());
    Sleep(50);
    PERFORMANCE_INFORMATION info{sizeof(info)};
    PROCESS_MEMORY_COUNTERS_EX mem{};
    if (!GetPerformanceInfo(&info, sizeof(info)) ||
        !GetProcessMemoryInfo(GetCurrentProcess(),
                              reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&mem), sizeof(mem))) {
        std::exit(2);
    }
    size_t free = 0, total = 0;
    CU(cuMemGetInfo(&free, &total));
    if ((info.CommitLimit - info.CommitTotal) * info.PageSize < 4096 * MiB ||
        info.PhysicalAvailable * info.PageSize < 3072 * MiB || free < 2048 * MiB) {
        std::fprintf(stderr, "Insufficient headroom for this probe\n");
        std::exit(3);
    }
    return {double(mem.PrivateUsage) / MiB, double(info.CommitTotal * info.PageSize) / MiB,
            double(info.PhysicalAvailable * info.PageSize) / MiB, double(total - free) / MiB};
}

static void sample(const Snapshot& before, const char* method, const char* step) {
    const Snapshot after = measure();
    std::printf("%s,%s,%.2f,%.2f,%.2f,%.2f\n", method, step, after.priv - before.priv,
                after.committed - before.committed, before.available - after.available,
                after.gpu - before.gpu);
    std::fflush(stdout);
}

int wmain(int argc, wchar_t** argv) {
    if (argc != 3) return 2;
    const bool basic = std::wcscmp(argv[2], L"basic") == 0;
    const bool async_pool = std::wcscmp(argv[2], L"async") == 0;
    const bool physical_mem = std::wcscmp(argv[2], L"vmm") == 0;
    if (!basic && !async_pool && !physical_mem) return 2;
    CU(cuInit(0));
    int count = 0;
    CU(cuDeviceGetCount(&count));
    if (count != 1) return 2;
    CUdevice dev;
    CUcontext ctx;
    CU(cuDeviceGet(&dev, 0));
    CU(cuDevicePrimaryCtxRetain(&ctx, dev));
    CU(cuCtxSetCurrent(ctx));
    char device[128]{};
    CU(cuDeviceGetName(device, sizeof(device), dev));
    std::fprintf(stderr, "%s, slice %zu MiB\n", device, bytes / MiB);
    CUdeviceptr ptr;
    CU(cuMemAlloc(&ptr, MiB));
    CU(cuMemsetD8(ptr, 0, MiB));
    CU(cuMemFree(ptr));
    HANDLE file = CreateFileW(argv[1], GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                              FILE_ATTRIBUTE_NORMAL, nullptr);
    LARGE_INTEGER size{};
    if (file == INVALID_HANDLE_VALUE || !GetFileSizeEx(file, &size) || size.QuadPart < bytes)
        return 2;
    std::puts("method,stage,private_delta_mib,system_commit_delta_mib,ram_used_delta_mib,device_used_delta_mib");
    const Snapshot original = measure();
    HANDLE mapping = CreateFileMappingW(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!mapping) return 2;
    auto* src = static_cast<const unsigned char*>(MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, bytes));
    if (!src) return 2;
    sample(original, "mmap", "mapped");
    unsigned int sum = 0;
    for (size_t i = 0; i < bytes; i += 4096) sum += src[i];
    std::fprintf(stderr, "Read %zu pages, sum %u\n", bytes / 4096, sum);
    sample(original, "mmap", "read");
    auto upload = [&](const Snapshot& start, const char* method) {
        sample(start, method, "allocated");
        CU(cuMemcpyHtoD(ptr, src, bytes));
        sample(start, method, "uploaded");
    };

    CU(cuMemAlloc(&ptr, MiB));
    CU(cuMemcpyHtoD(ptr, src, MiB));
    CU(cuMemFree(ptr));
    Sleep(120);
    if (basic) {
        const Snapshot normal = measure();
        CU(cuMemAlloc(&ptr, bytes));
        upload(normal, "cuMemAlloc");
        CU(cuMemFree(ptr));
        sample(normal, "cuMemAlloc", "freed");
    }

    if (async_pool) {
        CUstream stream;
        CU(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING));
        CUmemoryPool pool;
        CU(cuDeviceGetDefaultMemPool(&pool, dev));
        const Snapshot async = measure();
        CU(cuMemAllocAsync(&ptr, bytes, stream));
        upload(async, "cuMemAllocAsync");
        CU(cuMemFreeAsync(ptr, stream));
        CU(cuStreamSynchronize(stream));
        CU(cuMemPoolTrimTo(pool, 0));
        sample(async, "cuMemAllocAsync", "freed");
        CU(cuStreamDestroy(stream));
    }

    if (physical_mem) {
        CUmemAllocationProp prop{};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = dev;
        CUmemAccessDesc access{};
        access.location = prop.location;
        access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        CUmemGenericAllocationHandle physical;
        const Snapshot start = measure();
        CU(cuMemAddressReserve(&ptr, bytes, 0, 0, 0));
        sample(start, "cuMemCreate", "reserved");
        CU(cuMemCreate(&physical, bytes, &prop, 0));
        sample(start, "cuMemCreate", "created");
        CU(cuMemMap(ptr, bytes, 0, physical, 0));
        CU(cuMemSetAccess(ptr, bytes, &access, 1));
        upload(start, "cuMemCreate");
        CU(cuMemUnmap(ptr, bytes));
        CU(cuMemRelease(physical));
        CU(cuMemAddressFree(ptr, bytes));
        sample(start, "cuMemCreate", "freed");
    }
    UnmapViewOfFile(src);
    CloseHandle(mapping);
    CloseHandle(file);
    CU(cuDevicePrimaryCtxRelease(dev));
    return 0;
}
