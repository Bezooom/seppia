#include "seppia/memory_plan.h"
#include "seppia/vram.h"

#include "core/cuda_check.h"
#include "core/memory.h"
#include "core/os.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace seppia {
namespace {

struct NvmlMemory {
    uint64_t total = 0;
    uint64_t free = 0;
    uint64_t used = 0;
};

struct NvmlApi {
    int (*init_v2)() = nullptr;
    int (*handle_by_pci)(const char*, void**) = nullptr;
    int (*memory_info)(void*, NvmlMemory*) = nullptr;
    bool ready = false;
};

const NvmlApi& nvml_api() noexcept {
    static const NvmlApi api = []() noexcept {
        NvmlApi out{};
        void* lib = os::load_nvml_library();
        if (lib == nullptr) return out;
        auto load = [&](auto& fn, const char* sym) noexcept {
            fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(
                os::library_symbol(lib, sym));
            return fn != nullptr;
        };
        if (!load(out.init_v2, "nvmlInit_v2") ||
            !load(out.handle_by_pci, "nvmlDeviceGetHandleByPciBusId_v2") ||
            !load(out.memory_info, "nvmlDeviceGetMemoryInfo")) {
            return out;
        }
        out.ready = (out.init_v2() == 0);
        return out;
    }();
    return api;
}

bool query_nvml_free_bytes(int device_id, std::size_t& out_free_bytes) noexcept {
    const NvmlApi& api = nvml_api();
    if (!api.ready) return false;
    int dev = device_id;
    if (dev < 0 && cudaGetDevice(&dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    char pci_bus_id[64]{};
    if (cudaDeviceGetPCIBusId(pci_bus_id, static_cast<int>(sizeof(pci_bus_id)), dev) !=
        cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    void* handle = nullptr;
    if (api.handle_by_pci(pci_bus_id, &handle) != 0 || handle == nullptr) return false;
    NvmlMemory mem{};
    if (api.memory_info(handle, &mem) != 0 || mem.total == 0) return false;
    out_free_bytes = static_cast<std::size_t>(mem.free);
    return true;
}

}  // namespace

namespace vram {

std::size_t usable_bytes(int device_id, std::size_t owned_bytes, std::size_t cap_bytes,
                         std::size_t fixed_bytes) {
    if (!cuda::has_driver()) throw std::runtime_error("vram::usable_bytes: no CUDA driver");
    int count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&count));
    int dev = device_id;
    if (dev < 0) CUDA_CHECK(cudaGetDevice(&dev));
    if (dev < 0 || dev >= count) {
        throw std::invalid_argument("vram::usable_bytes: device_id " + std::to_string(dev) +
                                    " out of range [0, " + std::to_string(count) + ")");
    }
    cuda::DeviceGuard guard(dev);
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    std::size_t nvml_free_bytes = 0;
    const bool has_nvml_free = query_nvml_free_bytes(dev, nvml_free_bytes);
    if (has_nvml_free) nvml_free_bytes = std::min(nvml_free_bytes, total_bytes);
    return usable_from_free(free_bytes, nvml_free_bytes, has_nvml_free, owned_bytes, cap_bytes,
                            fixed_bytes);
}

std::size_t usable_bytes_above_floor(int device_id, std::size_t floor_bytes) {
    if (!cuda::has_driver()) throw std::runtime_error("vram::usable_bytes_above_floor: no CUDA driver");
    int count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&count));
    int dev = device_id;
    if (dev < 0) CUDA_CHECK(cudaGetDevice(&dev));
    if (dev < 0 || dev >= count) {
        throw std::invalid_argument("vram::usable_bytes_above_floor: device_id " +
                                    std::to_string(dev) + " out of range [0, " +
                                    std::to_string(count) + ")");
    }
    cuda::DeviceGuard guard(dev);
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    std::size_t nvml_free_bytes = 0;
    const bool has_nvml_free = query_nvml_free_bytes(dev, nvml_free_bytes);
    if (has_nvml_free) nvml_free_bytes = std::min(nvml_free_bytes, total_bytes);
    return usable_above_floor(free_bytes, nvml_free_bytes, has_nvml_free, floor_bytes);
}

}  // namespace vram

namespace gpu {

DeviceSnapshot snapshot_device(int device_id, int primary_device_id, bool is_blas_prewarmed) {
    if (!cuda::has_driver()) {
        throw std::runtime_error("gpu::snapshot_device: NVIDIA CUDA driver not found");
    }
    int count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&count));
    if (count <= 0) throw std::runtime_error("gpu::snapshot_device: no CUDA devices available");
    if (device_id < 0 || device_id >= count) {
        throw std::invalid_argument("gpu::snapshot_device: device_id " +
                                    std::to_string(device_id) + " out of range [0, " +
                                    std::to_string(count) + ")");
    }

    cuda::DeviceGuard guard(device_id);
    DeviceSnapshot snap{};
    snap.device_id = device_id;
    snap.facts = gpu::read(device_id);
    CUDA_CHECK(cudaMemGetInfo(&snap.cuda_free_bytes, &snap.total_vram_bytes));
    std::size_t nvml_free = 0;
    if (query_nvml_free_bytes(device_id, nvml_free)) {
        snap.has_nvml_free = true;
        snap.nvml_free_bytes = std::min(nvml_free, snap.total_vram_bytes);
    }
    int integrated = 0;
    if (cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, device_id) == cudaSuccess) {
        snap.is_unified_memory = (integrated != 0);
    } else {
        (void)cudaGetLastError();
    }
    int tcc = 0;
    if (cudaDeviceGetAttribute(&tcc, cudaDevAttrTccDriver, device_id) == cudaSuccess) {
        snap.is_wddm = os::k_is_windows && (tcc == 0);
    } else {
        (void)cudaGetLastError();
        snap.is_wddm = os::k_is_windows;
    }
    if (device_id != primary_device_id && primary_device_id >= 0 && primary_device_id < count) {
        int can_access = 0;
        if (cudaDeviceCanAccessPeer(&can_access, primary_device_id, device_id) == cudaSuccess) {
            snap.supports_p2p_to_primary = (can_access != 0);
        } else {
            (void)cudaGetLastError();
        }
    }
    snap.is_blas_prewarmed = is_blas_prewarmed;
    return snap;
}

}  // namespace gpu
}  // namespace seppia
