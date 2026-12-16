#pragma once

#include "seppia/types.h"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace seppia::cuda {

inline void check(cudaError_t error, const char* expr, const char* file, int line) {
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string(file) + ":" + std::to_string(line) + ": " + expr +
                                 ": " + cudaGetErrorName(error) + ": " +
                                 cudaGetErrorString(error));
    }
}

inline void sync_download(Stream stream) {
    check(cudaStreamSynchronize(stream), "cudaStreamSynchronize", __FILE__, __LINE__);
}

inline void sync_setup(Stream stream) {
    check(cudaStreamSynchronize(stream), "cudaStreamSynchronize", __FILE__, __LINE__);
}

inline void drain_teardown(Stream stream) noexcept {
    if (stream != nullptr) (void)cudaStreamSynchronize(stream);
}

class DeviceGuard {
  public:
    explicit DeviceGuard(int target_device) {
        check(cudaGetDevice(&prev_device_), "cudaGetDevice", __FILE__, __LINE__);
        if (target_device != prev_device_) {
            check(cudaSetDevice(target_device), "cudaSetDevice", __FILE__, __LINE__);
            switched_ = true;
        }
    }
    ~DeviceGuard() noexcept {
        if (switched_) (void)cudaSetDevice(prev_device_);
    }
    DeviceGuard(const DeviceGuard&) = delete;
    DeviceGuard& operator=(const DeviceGuard&) = delete;

  private:
    int prev_device_ = -1;
    bool switched_ = false;
};

}  // namespace seppia::cuda

#define CUDA_CHECK(expr) ::seppia::cuda::check((expr), #expr, __FILE__, __LINE__)
