#pragma once

#include "seppia/types.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace seppia::cuda {

std::size_t choose_default_reserve_bytes(std::size_t total_vram_bytes,
                                         std::size_t min_bytes = 0) noexcept;
std::size_t next_reserve_retry_bytes(std::size_t current_bytes, std::size_t floor_bytes,
                                     std::size_t granularity_bytes) noexcept;
bool vmm_supported(int device = -1) noexcept;

class Heap {
  public:
    Heap() noexcept = default;
    ~Heap() noexcept;

    static Heap make_fallback() noexcept;

    Heap(const Heap&) = delete;
    Heap& operator=(const Heap&) = delete;
    Heap(Heap&& other) noexcept;
    Heap& operator=(Heap&& other) noexcept;

    void reserve(std::size_t bytes);
    void grow(std::size_t target_bytes, std::size_t chunk_bytes = 0);
    void shrink(std::size_t target_bytes);
    void trim();
    void release() noexcept;

    void* alloc(std::size_t bytes, std::size_t align_bytes = 256);
    void* reserve_slice(std::size_t bytes, std::size_t align_bytes = 256);

    void* base() const noexcept { return reinterpret_cast<void*>(base_); }
    std::size_t reserved_bytes() const noexcept { return reserved_bytes_; }
    std::size_t mapped_bytes() const noexcept { return mapped_bytes_; }
    std::size_t used_bytes() const noexcept { return used_bytes_; }
    std::size_t granularity_bytes() const noexcept { return granularity_bytes_; }
    bool is_fallback() const noexcept { return is_fallback_; }

    bool can_park_to_host() const noexcept;
    bool park_to_host(Stream stream, std::size_t ram_floor_bytes);
    bool restore_from_host(Stream stream);
    std::size_t parked_bytes() const noexcept { return parked_bytes_; }
    bool is_parked() const noexcept { return is_parked_; }

  private:
    struct Slab {
        std::uintptr_t base = 0;
        std::size_t size_bytes = 0;
        std::size_t used_bytes = 0;
    };

    explicit Heap(bool force_fallback) noexcept
        : is_fallback_(force_fallback), force_fallback_(force_fallback) {}

    void enter_fallback();
    void ensure_reserved(std::size_t min_bytes);
    void* fallback_slab_alloc(std::size_t bytes, std::size_t align_bytes);
    void* bump_alloc(std::size_t bytes, std::size_t align_bytes, bool commit, const char* op);
    void unmap_from(std::size_t keep_chunks, bool is_nothrow);

    std::uintptr_t base_ = 0;
    std::size_t reserved_bytes_ = 0;
    std::size_t mapped_bytes_ = 0;
    std::size_t used_bytes_ = 0;
    std::size_t granularity_bytes_ = 0;
    int device_ = 0;
    bool is_fallback_ = false;
    bool force_fallback_ = false;
    bool fallback_noted_ = false;
    std::vector<unsigned long long> handles_;
    std::vector<std::size_t> chunk_bytes_;
    std::vector<Slab> slabs_;
    void* parked_host_ = nullptr;
    std::size_t parked_bytes_ = 0;
    std::vector<std::size_t> parked_chunk_bytes_;
    bool is_parked_ = false;
};

}  // namespace seppia::cuda
