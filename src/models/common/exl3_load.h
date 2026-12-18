#pragma once

#include "core/checkpoint.h"
#include "core/memory.h"
#include "core/uploader.h"
#include "models/common/exl3_helpers.h"
#include "seppia/types.h"
#include "seppia/weights.h"

#include <cstddef>
#include <functional>
#include <string_view>

namespace seppia::model {

struct Exl3HostPlane {
    void* host_ptr = nullptr;
    void* dev_ptr = nullptr;
};

using Exl3GpuAllocFn = std::function<void*(std::size_t bytes)>;
using Exl3HostAllocFn = std::function<Exl3HostPlane(std::size_t bytes, std::string_view tag)>;

struct Exl3ExpertSlabRequest {
    std::string_view prefix;
    std::string_view gate_name;
    std::string_view up_name;
    std::string_view down_name;
    int num_experts = 0;
    int inter = 0;
    int hidden = 0;
    bool on_host = false;
    Exl3HostAllocFn alloc_host;
};

void verify_exl3_mcg_scalar(const checkpoint::TensorInfo& mcg_ti, cuda::Uploader& uploader,
                            std::string_view stem);

weights::Dense exl3_load_dense(const checkpoint::Bundle& bundle, cuda::Uploader& uploader,
                               const Exl3GpuAllocFn& alloc_gpu, Stream stream,
                               std::string_view stem, int rows, int cols,
                               cuda::DeviceBuffer* stage = nullptr,
                               std::size_t* gpu_bytes_out = nullptr);

weights::Expert exl3_load_expert_slab(const checkpoint::Bundle& bundle, cuda::Uploader& uploader,
                                      const Exl3GpuAllocFn& alloc_gpu, Stream stream,
                                      const Exl3ExpertSlabRequest& req,
                                      cuda::DeviceBuffer* stage = nullptr,
                                      std::size_t* gpu_bytes_out = nullptr);

}  // namespace seppia::model
