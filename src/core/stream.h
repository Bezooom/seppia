#pragma once

#include "core/cuda_check.h"
#include "seppia/types.h"

#include <cuda_runtime.h>

#include <stdexcept>
#include <utility>

namespace seppia::cuda {

class OwnedStream {
  public:
    OwnedStream() noexcept = default;
    ~OwnedStream() noexcept { reset(); }

    OwnedStream(const OwnedStream&) = delete;
    OwnedStream& operator=(const OwnedStream&) = delete;

    OwnedStream(OwnedStream&& other) noexcept : stream_(std::exchange(other.stream_, nullptr)) {}
    OwnedStream& operator=(OwnedStream&& other) noexcept {
        if (this != &other) {
            reset();
            stream_ = std::exchange(other.stream_, nullptr);
        }
        return *this;
    }

    static OwnedStream create(bool high_priority = false) {
        OwnedStream out;
        if (high_priority) {
            int least = 0;
            int greatest = 0;
            CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&least, &greatest));
            CUDA_CHECK(cudaStreamCreateWithPriority(&out.stream_, cudaStreamNonBlocking, greatest));
        } else {
            CUDA_CHECK(cudaStreamCreateWithFlags(&out.stream_, cudaStreamNonBlocking));
        }
        return out;
    }

    Stream get() const noexcept { return stream_; }
    explicit operator bool() const noexcept { return stream_ != nullptr; }

    void reset() noexcept {
        if (stream_ != nullptr) {
            (void)cudaStreamDestroy(stream_);
            stream_ = nullptr;
        }
    }

  private:
    Stream stream_ = nullptr;
};

class Event {
  public:
    Event() noexcept = default;
    ~Event() noexcept { reset(); }

    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;

    Event(Event&& other) noexcept : event_(std::exchange(other.event_, nullptr)) {}
    Event& operator=(Event&& other) noexcept {
        if (this != &other) {
            reset();
            event_ = std::exchange(other.event_, nullptr);
        }
        return *this;
    }

    static Event create(unsigned int flags = cudaEventDisableTiming) {
        Event out;
        CUDA_CHECK(cudaEventCreateWithFlags(&out.event_, flags));
        return out;
    }

    void record(Stream stream) {
        if (event_ == nullptr) throw std::logic_error("cuda::Event::record: empty event");
        CUDA_CHECK(cudaEventRecord(event_, stream));
    }

    void record_external(Stream stream) {
        if (event_ == nullptr) throw std::logic_error("cuda::Event::record_external: empty event");
        cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
        CUDA_CHECK(cudaStreamIsCapturing(stream, &status));
        const unsigned int flags = (status == cudaStreamCaptureStatusActive)
                                       ? cudaEventRecordExternal
                                       : cudaEventRecordDefault;
        CUDA_CHECK(cudaEventRecordWithFlags(event_, stream, flags));
    }

    bool is_ready() const {
        if (event_ == nullptr) throw std::logic_error("cuda::Event::is_ready: empty event");
        const cudaError_t err = cudaEventQuery(event_);
        if (err == cudaSuccess) return true;
        if (err == cudaErrorNotReady) {
            (void)cudaGetLastError();
            return false;
        }
        CUDA_CHECK(err);
        return false;
    }

    void wait(Stream stream) const {
        if (event_ == nullptr) throw std::logic_error("cuda::Event::wait: empty event");
        CUDA_CHECK(cudaStreamWaitEvent(stream, event_, 0));
    }

    void sync() const {
        if (event_ == nullptr) throw std::logic_error("cuda::Event::sync: empty event");
        CUDA_CHECK(cudaEventSynchronize(event_));
    }

    void sync_noexcept() const noexcept {
        if (event_ != nullptr) (void)cudaEventSynchronize(event_);
    }

    cudaEvent_t get() const noexcept { return event_; }
    explicit operator bool() const noexcept { return event_ != nullptr; }

    void reset() noexcept {
        if (event_ != nullptr) {
            (void)cudaEventDestroy(event_);
            event_ = nullptr;
        }
    }

  private:
    cudaEvent_t event_ = nullptr;
};

inline void sync_download(const Event& ev) { ev.sync(); }
inline void sync_stage(const Event& ev) { ev.sync(); }
inline void sync_setup(const Event& ev) { ev.sync(); }
inline void sync_diagnostic(const Event& ev) { ev.sync(); }
inline void drain_teardown(const Event& ev) noexcept { ev.sync_noexcept(); }

}  // namespace seppia::cuda
