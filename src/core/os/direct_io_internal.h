#pragma once

#include "core/os.h"

#include <cstddef>
#include <span>
#include <string>

namespace seppia::os::detail {

inline constexpr std::size_t k_direct_align_min_bytes = 4096;
inline constexpr std::size_t k_direct_batch_max_ops = 64;

using DirectFallbackFn = void (*)(const void* ctx, const DirectReadOp& op);

void advise_willneed_ptr(const std::byte* ptr, std::size_t bytes) noexcept;

#ifdef _WIN32
std::size_t read_overlapped(void* handle, const std::string& label, const char* tag,
                            std::size_t offset_bytes, void* dst, std::size_t req_bytes,
                            std::size_t expected_bytes, std::size_t align,
                            bool* invalid_param_out);
void read_direct_batch_async(void* handle, std::size_t file_size, std::size_t align,
                             std::span<const DirectReadOp> ops, DirectFallbackFn fallback,
                             const void* ctx);
#else
void read_direct_batch_async(int fd, std::size_t file_size, std::size_t align,
                             std::span<const DirectReadOp> ops, DirectFallbackFn fallback,
                             const void* ctx);
#endif

}  // namespace seppia::os::detail
