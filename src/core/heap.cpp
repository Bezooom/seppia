#include "core/heap.h"

#include "core/cuda_check.h"
#include "core/math.h"
#include "core/memory.h"
#include "core/os.h"
#include "core/perf.h"

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <limits>
#include <new>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

namespace seppia::cuda {
namespace {

constexpr std::size_t k_fallback_granularity_bytes = 256;
constexpr std::size_t k_fallback_slab_bytes = std::size_t{16} << 20;
constexpr int k_max_cached_devices = 64;

struct DriverApi {
    CUresult(CUDAAPI* init)(unsigned int) = nullptr;
    CUresult(CUDAAPI* get_error_name)(CUresult, const char**) = nullptr;
    CUresult(CUDAAPI* device_get)(CUdevice*, int) = nullptr;
    CUresult(CUDAAPI* device_get_attribute)(int*, CUdevice_attribute, CUdevice) = nullptr;
    CUresult(CUDAAPI* mem_create)(CUmemGenericAllocationHandle*, std::size_t,
                                  const CUmemAllocationProp*, unsigned long long) = nullptr;
    CUresult(CUDAAPI* mem_map)(CUdeviceptr, std::size_t, std::size_t, CUmemGenericAllocationHandle,
                               unsigned long long) = nullptr;
    CUresult(CUDAAPI* mem_release)(CUmemGenericAllocationHandle) = nullptr;
    CUresult(CUDAAPI* mem_set_access)(CUdeviceptr, std::size_t, const CUmemAccessDesc*,
                                      std::size_t) = nullptr;
    CUresult(CUDAAPI* mem_unmap)(CUdeviceptr, std::size_t) = nullptr;
    CUresult(CUDAAPI* mem_address_free)(CUdeviceptr, std::size_t) = nullptr;
    CUresult(CUDAAPI* mem_get_granularity)(std::size_t*, const CUmemAllocationProp*,
                                           CUmemAllocationGranularity_flags) = nullptr;
    CUresult(CUDAAPI* mem_address_reserve)(CUdeviceptr*, std::size_t, std::size_t, CUdeviceptr,
                                           unsigned long long) = nullptr;
};

struct DriverLoad {
    DriverApi api{};
    const char* missing_sym = nullptr;
    bool lib_missing = false;
    bool loaded = false;
};

const DriverLoad& load_driver() noexcept {
    static const DriverLoad state = []() noexcept {
        DriverLoad out{};
        void* lib = os::open_cuda_driver_library();
        if (!lib) {
            out.lib_missing = true;
            return out;
        }
        auto load = [&](auto& fn, const char* sym) noexcept -> bool {
            fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(
                os::library_symbol(lib, sym));
            if (!fn) {
                out.missing_sym = sym;
                return false;
            }
            return true;
        };
        DriverApi& d = out.api;
        if (!load(d.init, "cuInit") ||
            !load(d.get_error_name, "cuGetErrorName") ||
            !load(d.device_get, "cuDeviceGet") ||
            !load(d.device_get_attribute, "cuDeviceGetAttribute") ||
            !load(d.mem_create, "cuMemCreate") ||
            !load(d.mem_map, "cuMemMap") ||
            !load(d.mem_release, "cuMemRelease") ||
            !load(d.mem_set_access, "cuMemSetAccess") ||
            !load(d.mem_unmap, "cuMemUnmap") ||
            !load(d.mem_address_free, "cuMemAddressFree") ||
            !load(d.mem_get_granularity, "cuMemGetAllocationGranularity") ||
            !load(d.mem_address_reserve, "cuMemAddressReserve")) {
            return out;
        }
        out.loaded = true;
        return out;
    }();
    return state;
}

const DriverApi& driver() {
    const DriverLoad& dl = load_driver();
    if (dl.loaded) return dl.api;
    if (dl.lib_missing) throw std::runtime_error("cuda::Heap: cannot load CUDA driver library");
    throw std::runtime_error(std::string("cuda::Heap: missing driver symbol ") +
                             (dl.missing_sym ? dl.missing_sym : "unknown"));
}

void check_driver(CUresult result, const char* what) {
    if (result == CUDA_SUCCESS) return;
    const char* name = "unknown";
    driver().get_error_name(result, &name);
    throw std::runtime_error(std::string("cuda::Heap: ") + what + " failed: " +
                             (name ? name : "unknown"));
}

CUmemAllocationProp make_prop(int device) noexcept {
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = device;
    return prop;
}

bool probe_vmm(int device) noexcept {
    const DriverLoad& dl = load_driver();
    if (!dl.loaded) return false;
    if (dl.api.init(0) != CUDA_SUCCESS) return false;
    CUdevice cu_dev = 0;
    if (dl.api.device_get(&cu_dev, device) != CUDA_SUCCESS) return false;
    int supported = 0;
    if (dl.api.device_get_attribute(
            &supported, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, cu_dev) !=
            CUDA_SUCCESS ||
        supported == 0) {
        return false;
    }
    const CUmemAllocationProp prop = make_prop(static_cast<int>(cu_dev));
    std::size_t gran = 0;
    if (dl.api.mem_get_granularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) !=
            CUDA_SUCCESS ||
        gran == 0) {
        return false;
    }
    return true;
}

std::size_t query_granularity(const DriverApi& cu, int device) {
    const CUmemAllocationProp prop = make_prop(device);
    std::size_t gran = 0;
    check_driver(cu.mem_get_granularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM),
                 "cuMemGetAllocationGranularity");
    if (gran == 0) throw std::runtime_error("cuda::Heap: zero VMM allocation granularity");
    return gran;
}

std::size_t fallback_padded_bytes(std::size_t bytes, std::size_t align_bytes) {
    const std::size_t pad = align_bytes > k_fallback_granularity_bytes ? align_bytes : 0;
    if (bytes > std::numeric_limits<std::size_t>::max() - pad) throw std::bad_alloc();
    return bytes + pad;
}

CUmemGenericAllocationHandle map_chunk(std::uintptr_t addr, std::size_t bytes, int device) {
    const DriverApi& cu = driver();
    const CUmemAllocationProp prop = make_prop(device);
    CUmemGenericAllocationHandle handle = 0;
    check_driver(cu.mem_create(&handle, bytes, &prop, 0), "cuMemCreate");
    CUresult r = cu.mem_map(CUdeviceptr(addr), bytes, 0, handle, 0);
    if (r != CUDA_SUCCESS) {
        (void)cu.mem_release(handle);
        check_driver(r, "cuMemMap");
    }
    CUmemAccessDesc access{};
    access.location = prop.location;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    r = cu.mem_set_access(CUdeviceptr(addr), bytes, &access, 1);
    if (r != CUDA_SUCCESS) {
        (void)cu.mem_unmap(CUdeviceptr(addr), bytes);
        (void)cu.mem_release(handle);
        check_driver(r, "cuMemSetAccess");
    }
    return handle;
}

}  // namespace

std::size_t choose_default_reserve_bytes(std::size_t total_vram_bytes,
                                         std::size_t min_bytes) noexcept {
    return std::max(total_vram_bytes, min_bytes);
}

std::size_t next_reserve_retry_bytes(std::size_t current_bytes, std::size_t floor_bytes,
                                     std::size_t granularity_bytes) noexcept {
    if (granularity_bytes == 0 || current_bytes <= floor_bytes) return 0;
    const std::size_t halved = math::align_up(current_bytes / 2, granularity_bytes);
    const std::size_t next = (halved < current_bytes) ? std::max(floor_bytes, halved) : floor_bytes;
    return next < current_bytes ? next : 0;
}

bool vmm_supported(int device) noexcept {
    if (device == -1) {
        if (cudaGetDevice(&device) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
    }
    if (device < 0) return false;
    if (device >= k_max_cached_devices) return probe_vmm(device);
    static std::array<std::atomic<int8_t>, k_max_cached_devices> cache{};
    const int8_t cached = cache[static_cast<std::size_t>(device)].load(std::memory_order_acquire);
    if (cached != 0) return cached == 2;
    const bool ok = probe_vmm(device);
    cache[static_cast<std::size_t>(device)].store(ok ? int8_t{2} : int8_t{1},
                                                  std::memory_order_release);
    return ok;
}

VmmChunk::~VmmChunk() noexcept { reset(); }

VmmChunk& VmmChunk::operator=(VmmChunk&& other) noexcept {
    if (this != &other) {
        reset();
        handle = std::exchange(other.handle, 0);
        bytes = std::exchange(other.bytes, 0);
        device = std::exchange(other.device, 0);
    }
    return *this;
}

void VmmChunk::reset() noexcept {
    if (handle != 0) {
        NothrowDeviceGuard guard(device);
        const DriverLoad& dl = load_driver();
        if (dl.loaded) {
            (void)dl.api.mem_release(static_cast<CUmemGenericAllocationHandle>(handle));
        }
        handle = 0;
    }
    bytes = 0;
    device = 0;
}

Heap Heap::make_fallback() noexcept { return Heap(true); }

Heap::~Heap() noexcept { release(); }

Heap::Heap(Heap&& other) noexcept
    : base_(std::exchange(other.base_, 0)),
      reserved_bytes_(std::exchange(other.reserved_bytes_, 0)),
      mapped_bytes_(std::exchange(other.mapped_bytes_, 0)),
      used_bytes_(std::exchange(other.used_bytes_, 0)),
      granularity_bytes_(std::exchange(other.granularity_bytes_, 0)),
      device_(std::exchange(other.device_, 0)),
      is_fallback_(std::exchange(other.is_fallback_, false)),
      force_fallback_(std::exchange(other.force_fallback_, false)),
      fallback_noted_(std::exchange(other.fallback_noted_, false)),
      handles_(std::move(other.handles_)),
      chunk_bytes_(std::move(other.chunk_bytes_)),
      slabs_(std::move(other.slabs_)),
      parked_host_(std::exchange(other.parked_host_, nullptr)),
      parked_bytes_(std::exchange(other.parked_bytes_, 0)),
      parked_chunk_bytes_(std::move(other.parked_chunk_bytes_)),
      is_parked_(std::exchange(other.is_parked_, false)) {}

Heap& Heap::operator=(Heap&& other) noexcept {
    if (this != &other) {
        release();
        base_ = std::exchange(other.base_, 0);
        reserved_bytes_ = std::exchange(other.reserved_bytes_, 0);
        mapped_bytes_ = std::exchange(other.mapped_bytes_, 0);
        used_bytes_ = std::exchange(other.used_bytes_, 0);
        granularity_bytes_ = std::exchange(other.granularity_bytes_, 0);
        device_ = std::exchange(other.device_, 0);
        is_fallback_ = std::exchange(other.is_fallback_, false);
        force_fallback_ = std::exchange(other.force_fallback_, false);
        fallback_noted_ = std::exchange(other.fallback_noted_, false);
        handles_ = std::move(other.handles_);
        chunk_bytes_ = std::move(other.chunk_bytes_);
        slabs_ = std::move(other.slabs_);
        parked_host_ = std::exchange(other.parked_host_, nullptr);
        parked_bytes_ = std::exchange(other.parked_bytes_, 0);
        parked_chunk_bytes_ = std::move(other.parked_chunk_bytes_);
        is_parked_ = std::exchange(other.is_parked_, false);
    }
    return *this;
}

void Heap::enter_fallback() {
    is_fallback_ = true;
    granularity_bytes_ = k_fallback_granularity_bytes;
    if (!fallback_noted_) {
        fallback_noted_ = true;
        perf::state().note("vmm_fallback", "cuda: VMM unavailable; using cudaMalloc fallback");
    }
}

void Heap::reserve(std::size_t bytes) {
    if (bytes == 0) throw std::invalid_argument("cuda::Heap::reserve: bytes must be nonzero");
    if (base_ != 0) {
        if (bytes <= reserved_bytes_) return;
        throw std::logic_error("cuda::Heap::reserve: already reserved with smaller VA range");
    }
    if (!slabs_.empty()) {
        throw std::logic_error("cuda::Heap::reserve: already allocated in fallback slab mode");
    }
    CUDA_CHECK(cudaGetDevice(&device_));
    if (force_fallback_ || !vmm_supported(device_)) {
        void* ptr = nullptr;
        CUDA_CHECK(cudaMalloc(&ptr, bytes));
        base_ = reinterpret_cast<std::uintptr_t>(ptr);
        reserved_bytes_ = bytes;
        mapped_bytes_ = 0;
        enter_fallback();
        return;
    }
    const DriverApi& cu = driver();
    const std::size_t gran = query_granularity(cu, device_);
    const std::size_t max_alignable = std::numeric_limits<std::size_t>::max() - (gran - 1);
    if (bytes > max_alignable) throw std::bad_alloc();
    const std::size_t aligned = math::align_up(bytes, gran);
    CUdeviceptr ptr = 0;
    check_driver(cu.mem_address_reserve(&ptr, aligned, gran, 0, 0), "cuMemAddressReserve");
    granularity_bytes_ = gran;
    reserved_bytes_ = aligned;
    base_ = static_cast<std::uintptr_t>(ptr);
}

void Heap::ensure_reserved(std::size_t min_bytes) {
    if (base_ != 0 || (is_fallback_ && fallback_noted_)) return;
    CUDA_CHECK(cudaGetDevice(&device_));
    if (force_fallback_ || is_fallback_ || !vmm_supported(device_)) {
        enter_fallback();
        return;
    }
    const DriverApi& cu = driver();
    const std::size_t gran = query_granularity(cu, device_);
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    const std::size_t max_alignable = std::numeric_limits<std::size_t>::max() - (gran - 1);
    if (min_bytes > max_alignable) throw std::bad_alloc();
    const std::size_t floor_bytes = math::align_up(std::max(min_bytes, gran), gran);
    const std::size_t desired =
        std::min(choose_default_reserve_bytes(total_bytes, min_bytes), max_alignable);
    std::size_t target = math::align_up(std::max(desired, floor_bytes), gran);
    CUdeviceptr ptr = 0;
    for (;;) {
        const CUresult r = cu.mem_address_reserve(&ptr, target, gran, 0, 0);
        if (r == CUDA_SUCCESS) {
            granularity_bytes_ = gran;
            reserved_bytes_ = target;
            base_ = static_cast<std::uintptr_t>(ptr);
            return;
        }
        const std::size_t next = (r == CUDA_ERROR_OUT_OF_MEMORY)
                                     ? next_reserve_retry_bytes(target, floor_bytes, gran)
                                     : 0;
        if (next == 0) check_driver(r, "cuMemAddressReserve");
        target = next;
    }
}

void Heap::grow(std::size_t target_bytes, std::size_t chunk_bytes) {
    if (target_bytes == 0) return;
    ensure_reserved(target_bytes);
    if (is_fallback_) {
        if (!slabs_.empty()) {
            throw std::logic_error("cuda::Heap::grow: unsupported after fallback slab alloc");
        }
        if (base_ == 0) reserve(target_bytes);
        if (target_bytes > reserved_bytes_) throw std::bad_alloc();
        if (target_bytes > mapped_bytes_) mapped_bytes_ = target_bytes;
        return;
    }
    if (target_bytes > reserved_bytes_) throw std::bad_alloc();
    const std::size_t aligned_target = math::align_up(target_bytes, granularity_bytes_);
    if (aligned_target <= mapped_bytes_) return;
    const std::size_t remain = aligned_target - mapped_bytes_;
    const std::size_t step =
        chunk_bytes > 0 ? math::align_up(std::min(chunk_bytes, remain), granularity_bytes_)
                        : granularity_bytes_;
    const std::size_t prev_chunks = handles_.size();
    const std::size_t extra_chunks = math::ceil_div(remain, step);
    handles_.reserve(prev_chunks + extra_chunks);
    chunk_bytes_.reserve(prev_chunks + extra_chunks);
    try {
        while (mapped_bytes_ < aligned_target) {
            const std::size_t delta = std::min(step, aligned_target - mapped_bytes_);
            const CUmemGenericAllocationHandle h = map_chunk(base_ + mapped_bytes_, delta, device_);
            handles_.push_back(static_cast<unsigned long long>(h));
            chunk_bytes_.push_back(delta);
            mapped_bytes_ += delta;
        }
    } catch (...) {
        unmap_from(prev_chunks, true);
        throw;
    }
}

void Heap::shrink(std::size_t target_bytes) {
    if (is_fallback_ || handles_.empty()) return;
    const std::size_t keep_bytes = std::max(target_bytes, used_bytes_);
    std::size_t keep_chunks = 0;
    std::size_t covered = 0;
    while (keep_chunks < chunk_bytes_.size() && covered < keep_bytes) {
        covered += chunk_bytes_[keep_chunks++];
    }
    unmap_from(keep_chunks, false);
}

void Heap::unmap_from(std::size_t keep_chunks, bool is_nothrow) {
    if (keep_chunks >= handles_.size()) return;
    NothrowDeviceGuard guard(device_);
    const DriverLoad& dl = load_driver();
    const cudaError_t sync_err = cudaDeviceSynchronize();  // perf-lint-ok: cold VMM teardown before cuMemUnmap
    if (!is_nothrow) CUDA_CHECK(sync_err);

    std::size_t offset = 0;
    for (std::size_t i = 0; i < keep_chunks; ++i) offset += chunk_bytes_[i];
    if (dl.loaded) {
        std::size_t cursor = offset;
        for (std::size_t i = keep_chunks; i < handles_.size(); ++i) {
            (void)dl.api.mem_unmap(CUdeviceptr(base_ + cursor), chunk_bytes_[i]);
            (void)dl.api.mem_release(static_cast<CUmemGenericAllocationHandle>(handles_[i]));
            cursor += chunk_bytes_[i];
        }
    }
    handles_.resize(keep_chunks);
    chunk_bytes_.resize(keep_chunks);
    mapped_bytes_ = offset;
}

std::vector<VmmChunk> Heap::detach_tail_chunks(std::size_t min_keep_bytes,
                                               std::size_t max_detach_bytes) {
    if (is_fallback_ || base_ == 0 || handles_.empty() || max_detach_bytes == 0) return {};
    const std::size_t keep_floor = std::max(used_bytes_, min_keep_bytes);
    std::size_t keep_chunks = handles_.size();
    std::size_t detach_bytes = 0;
    std::size_t rem_mapped = mapped_bytes_;
    while (keep_chunks > 0) {
        const std::size_t cb = chunk_bytes_[keep_chunks - 1];
        if (rem_mapped < cb || rem_mapped - cb < keep_floor) break;
        if (cb > max_detach_bytes - detach_bytes) break;
        rem_mapped -= cb;
        detach_bytes += cb;
        --keep_chunks;
    }
    if (keep_chunks >= handles_.size()) return {};

    DeviceGuard guard(device_);
    const DriverApi& cu = driver();
    std::vector<VmmChunk> detached;
    detached.reserve(handles_.size() - keep_chunks);
    while (handles_.size() > keep_chunks) {
        const std::size_t cb = chunk_bytes_.back();
        const std::size_t chunk_off = mapped_bytes_ - cb;
        check_driver(cu.mem_unmap(CUdeviceptr(base_ + chunk_off), cb), "cuMemUnmap");
        detached.emplace_back(handles_.back(), cb, device_);
        handles_.pop_back();
        chunk_bytes_.pop_back();
        mapped_bytes_ = chunk_off;
    }
    std::reverse(detached.begin(), detached.end());
    return detached;
}

void Heap::attach_tail_chunks(std::vector<VmmChunk> chunks) {
    if (chunks.empty()) return;
    if (is_fallback_) {
        throw std::logic_error("cuda::Heap::attach_tail_chunks: unsupported on fallback heap");
    }
    if (base_ == 0 || granularity_bytes_ == 0) {
        throw std::logic_error("cuda::Heap::attach_tail_chunks: heap VA is not reserved");
    }
    std::size_t total_add = 0;
    for (const VmmChunk& c : chunks) {
        if (c.handle == 0) {
            throw std::invalid_argument("cuda::Heap::attach_tail_chunks: empty VmmChunk handle");
        }
        if (c.device != device_) {
            throw std::invalid_argument("cuda::Heap::attach_tail_chunks: chunk device mismatch");
        }
        if (c.bytes == 0 || (c.bytes % granularity_bytes_) != 0) {
            throw std::invalid_argument(
                "cuda::Heap::attach_tail_chunks: chunk bytes not aligned to granularity");
        }
        if (c.bytes > std::numeric_limits<std::size_t>::max() - total_add) {
            throw std::bad_alloc();
        }
        total_add += c.bytes;
    }
    if (total_add > reserved_bytes_ - mapped_bytes_) {
        throw std::bad_alloc();
    }

    handles_.reserve(handles_.size() + chunks.size());
    chunk_bytes_.reserve(chunk_bytes_.size() + chunks.size());

    DeviceGuard guard(device_);
    const DriverApi& cu = driver();
    const CUmemAllocationProp prop = make_prop(device_);
    CUmemAccessDesc access{};
    access.location = prop.location;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;

    std::size_t mapped_count = 0;
    std::size_t cursor = mapped_bytes_;
    try {
        for (const VmmChunk& c : chunks) {
            check_driver(cu.mem_map(CUdeviceptr(base_ + cursor), c.bytes, 0,
                                    static_cast<CUmemGenericAllocationHandle>(c.handle), 0),
                         "cuMemMap");
            ++mapped_count;
            const CUresult r = cu.mem_set_access(CUdeviceptr(base_ + cursor), c.bytes, &access, 1);
            if (r != CUDA_SUCCESS) {
                check_driver(r, "cuMemSetAccess");
            }
            cursor += c.bytes;
        }
    } catch (...) {
        std::size_t undo_cursor = mapped_bytes_;
        for (std::size_t i = 0; i < mapped_count; ++i) {
            (void)cu.mem_unmap(CUdeviceptr(base_ + undo_cursor), chunks[i].bytes);
            undo_cursor += chunks[i].bytes;
        }
        throw;
    }

    for (VmmChunk& c : chunks) {
        handles_.push_back(std::exchange(c.handle, 0));
        chunk_bytes_.push_back(std::exchange(c.bytes, 0));
        c.device = 0;
    }
    mapped_bytes_ = cursor;
}

void Heap::trim() { shrink(used_bytes_); }

void Heap::release() noexcept {
    NothrowDeviceGuard guard(device_);
    if (parked_host_ != nullptr) {
        os::free_host(parked_host_, parked_bytes_);
        parked_host_ = nullptr;
    }
    parked_bytes_ = 0;
    parked_chunk_bytes_.clear();
    is_parked_ = false;
    if (is_fallback_) {
        if (base_ != 0) (void)cudaFree(reinterpret_cast<void*>(base_));
        for (const Slab& slab : slabs_) {
            if (slab.base != 0) (void)cudaFree(reinterpret_cast<void*>(slab.base));
        }
        slabs_.clear();
        is_fallback_ = force_fallback_;
        fallback_noted_ = false;
    } else if (base_ != 0) {
        unmap_from(0, true);
        const DriverLoad& dl = load_driver();
        if (dl.loaded) (void)dl.api.mem_address_free(CUdeviceptr(base_), reserved_bytes_);
    } else {
        return;
    }
    base_ = 0;
    reserved_bytes_ = 0;
    mapped_bytes_ = 0;
    used_bytes_ = 0;
    granularity_bytes_ = 0;
}

void* Heap::fallback_slab_alloc(std::size_t bytes, std::size_t align_bytes) {
    for (auto it = slabs_.rbegin(); it != slabs_.rend(); ++it) {
        Slab& cur = *it;
        const std::uintptr_t cur_end = cur.base + cur.used_bytes;
        const std::uintptr_t aligned_addr = math::align_up(cur_end, align_bytes);
        const std::size_t offset = aligned_addr - cur.base;
        if (aligned_addr >= cur_end && bytes <= cur.size_bytes &&
            offset <= cur.size_bytes - bytes) {
            const std::size_t prev_used = cur.used_bytes;
            cur.used_bytes = offset + bytes;
            used_bytes_ += cur.used_bytes - prev_used;
            return reinterpret_cast<void*>(aligned_addr);
        }
    }
    const std::size_t min_slab_bytes = fallback_padded_bytes(bytes, align_bytes);
    std::size_t slab_bytes = std::max(min_slab_bytes, k_fallback_slab_bytes);
    void* ptr = nullptr;
    cudaError_t err = cudaMalloc(&ptr, slab_bytes);
    if (err == cudaErrorMemoryAllocation && slab_bytes > min_slab_bytes) {
        (void)cudaGetLastError();
        slab_bytes = min_slab_bytes;
        err = cudaMalloc(&ptr, slab_bytes);
    }
    CUDA_CHECK(err);
    const auto base_addr = reinterpret_cast<std::uintptr_t>(ptr);
    const std::uintptr_t aligned_addr = math::align_up(base_addr, align_bytes);
    const std::size_t slab_used = (aligned_addr - base_addr) + bytes;
    try {
        slabs_.push_back(Slab{base_addr, slab_bytes, slab_used});
    } catch (...) {
        (void)cudaFree(ptr);
        throw;
    }
    mapped_bytes_ += slab_bytes;
    used_bytes_ += slab_used;
    return reinterpret_cast<void*>(aligned_addr);
}

void* Heap::bump_alloc(std::size_t bytes, std::size_t align_bytes, bool commit, const char* op) {
    if (bytes == 0) {
        throw std::invalid_argument(std::string("cuda::Heap::") + op + ": bytes must be nonzero");
    }
    if (!math::is_pow2(align_bytes)) {
        throw std::invalid_argument(std::string("cuda::Heap::") + op +
                                    ": align_bytes must be a power of two");
    }
    const std::size_t aligned_used =
        used_bytes_ == 0 ? 0 : math::align_up(used_bytes_, align_bytes);
    if (aligned_used < used_bytes_ ||
        bytes > std::numeric_limits<std::size_t>::max() - aligned_used) {
        throw std::bad_alloc();
    }
    ensure_reserved(aligned_used + bytes);
    if (is_fallback_) {
        if (base_ == 0 && commit) return fallback_slab_alloc(bytes, align_bytes);
        if (base_ == 0) reserve(fallback_padded_bytes(bytes, align_bytes));
    }
    const std::uintptr_t cur = base_ + used_bytes_;
    const std::uintptr_t aligned = math::align_up(cur, align_bytes);
    if (aligned < cur) throw std::bad_alloc();
    const std::size_t offset = aligned - base_;
    if (bytes > reserved_bytes_ || offset > reserved_bytes_ - bytes) throw std::bad_alloc();
    const std::size_t end = offset + bytes;
    if (commit && end > mapped_bytes_) grow(end, end - mapped_bytes_);
    used_bytes_ = end;
    return reinterpret_cast<void*>(base_ + offset);
}

void* Heap::alloc(std::size_t bytes, std::size_t align_bytes) {
    return bump_alloc(bytes, align_bytes, true, "alloc");
}

void* Heap::reserve_slice(std::size_t bytes, std::size_t align_bytes) {
    return bump_alloc(bytes, align_bytes, false, "reserve_slice");
}

bool Heap::can_park_to_host() const noexcept {
    return os::supports_vmm_ram_parking() && !is_fallback_ && base_ != 0;
}

bool Heap::park_to_host(Stream stream, std::size_t ram_floor_bytes) {
    if (is_parked_) return true;
    if (!can_park_to_host()) return false;
    if (mapped_bytes_ == 0) {
        parked_chunk_bytes_.clear();
        parked_bytes_ = 0;
        is_parked_ = true;
        return true;
    }
    if (!os::has_ram_headroom(mapped_bytes_, ram_floor_bytes)) return false;

    void* host = nullptr;
    try {
        host = os::alloc_host(mapped_bytes_);
    } catch (...) {
        return false;
    }
    if (host == nullptr) return false;

    const cudaError_t copy_err =
        cudaMemcpyAsync(host, reinterpret_cast<const void*>(base_), mapped_bytes_,
                        cudaMemcpyDeviceToHost, stream);
    if (copy_err != cudaSuccess) {
        (void)cudaGetLastError();
        os::free_host(host, mapped_bytes_);
        return false;
    }
    try {
        cuda::sync_setup(stream);
    } catch (...) {
        (void)cudaGetLastError();
        os::free_host(host, mapped_bytes_);
        return false;
    }

    const DriverLoad& dl = load_driver();
    if (!dl.loaded) {
        os::free_host(host, mapped_bytes_);
        return false;
    }
    std::size_t cursor = 0;
    for (std::size_t i = 0; i < handles_.size(); ++i) {
        (void)dl.api.mem_unmap(CUdeviceptr(base_ + cursor), chunk_bytes_[i]);
        (void)dl.api.mem_release(static_cast<CUmemGenericAllocationHandle>(handles_[i]));
        cursor += chunk_bytes_[i];
    }
    parked_host_ = host;
    parked_bytes_ = mapped_bytes_;
    parked_chunk_bytes_ = std::move(chunk_bytes_);
    handles_.clear();
    chunk_bytes_.clear();
    mapped_bytes_ = 0;
    is_parked_ = true;
    return true;
}

bool Heap::restore_from_host(Stream stream) {
    if (!is_parked_) return true;
    if (parked_bytes_ == 0) {
        is_parked_ = false;
        return true;
    }
    if (parked_host_ == nullptr || base_ == 0 || is_fallback_) return false;
    const DriverLoad& dl = load_driver();
    if (!dl.loaded) return false;

    std::vector<unsigned long long> new_handles;
    new_handles.reserve(parked_chunk_bytes_.size());
    std::size_t cursor = 0;
    auto rollback = [&]() noexcept {
        std::size_t off = 0;
        for (std::size_t i = 0; i < new_handles.size(); ++i) {
            (void)dl.api.mem_unmap(CUdeviceptr(base_ + off), parked_chunk_bytes_[i]);
            (void)dl.api.mem_release(static_cast<CUmemGenericAllocationHandle>(new_handles[i]));
            off += parked_chunk_bytes_[i];
        }
    };

    try {
        for (const std::size_t delta : parked_chunk_bytes_) {
            const CUmemGenericAllocationHandle h = map_chunk(base_ + cursor, delta, device_);
            new_handles.push_back(static_cast<unsigned long long>(h));
            cursor += delta;
        }
    } catch (...) {
        rollback();
        return false;
    }

    const cudaError_t copy_err =
        cudaMemcpyAsync(reinterpret_cast<void*>(base_), parked_host_, parked_bytes_,
                        cudaMemcpyHostToDevice, stream);
    if (copy_err != cudaSuccess) {
        (void)cudaGetLastError();
        rollback();
        return false;
    }
    try {
        cuda::sync_setup(stream);
    } catch (...) {
        (void)cudaGetLastError();
        rollback();
        return false;
    }

    handles_ = std::move(new_handles);
    chunk_bytes_ = std::move(parked_chunk_bytes_);
    mapped_bytes_ = parked_bytes_;
    os::free_host(parked_host_, parked_bytes_);
    parked_host_ = nullptr;
    parked_bytes_ = 0;
    is_parked_ = false;
    return true;
}

}  // namespace seppia::cuda
