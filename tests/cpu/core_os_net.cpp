#include "core/os.h"
#include "test_support.h"

#include <atomic>
#include <barrier>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace seppia;

void test_invalid_socket_safety() {
    os::close_socket(os::k_invalid_socket);
    os::set_tcp_options(os::k_invalid_socket);
    std::byte buf[8]{};
    bool would_block = false;
    SEPPIA_TEST_EQ(os::recv_nonblock(os::k_invalid_socket, buf, would_block), int64_t{-1});
    SEPPIA_TEST_EQ(os::send_nonblock(os::k_invalid_socket, buf, would_block), int64_t{-1});

    os::NetReactor reactor;
    SEPPIA_TEST_CHECK(!reactor.add(os::k_invalid_socket, 1, os::NetEventMask::readable));
    SEPPIA_TEST_CHECK(!reactor.modify(os::k_invalid_socket, 1, os::NetEventMask::readable));
    reactor.remove(os::k_invalid_socket);
}

void test_listen_and_tcp_options() {
    int port = 0;
    const os::SocketHandle lfd = os::listen_tcp("127.0.0.1", 0, 128, port);
    SEPPIA_TEST_CHECK(lfd != os::k_invalid_socket);
    SEPPIA_TEST_CHECK(port > 0);
    os::set_tcp_options(lfd);

    int dup_port = 0;
    const os::SocketHandle dup = os::listen_tcp("127.0.0.1", port, 128, dup_port);
    SEPPIA_TEST_EQ(dup, os::k_invalid_socket);

    os::NetReactor reactor;
    SEPPIA_TEST_CHECK(reactor.add(lfd, 42, os::NetEventMask::readable));
    os::NetEvent evs[4]{};
    const int n = reactor.wait(evs, 10);
    SEPPIA_TEST_EQ(n, 0);
    reactor.remove(lfd);
    os::close_socket(lfd);
}

void test_reactor_wake_coalescing_16_threads() {
    os::NetReactor reactor;
    constexpr int k_wakers = 16;
    std::barrier gate(k_wakers + 1);
    std::atomic<bool> waiter_exited{false};

    std::thread waiter([&] {
        os::NetEvent evs[8]{};
        gate.arrive_and_wait();
        const int n = reactor.wait(evs, 5000);
        SEPPIA_TEST_CHECK(n >= 0);
        waiter_exited.store(true, std::memory_order_release);
    });

    std::vector<std::thread> wakers;
    wakers.reserve(k_wakers);
    for (int i = 0; i < k_wakers; ++i) {
        wakers.emplace_back([&] {
            gate.arrive_and_wait();
            for (int r = 0; r < 8; ++r) reactor.wake();
        });
    }
    for (auto& th : wakers) th.join();
    waiter.join();
    SEPPIA_TEST_CHECK(waiter_exited.load(std::memory_order_acquire));

    os::NetEvent evs[4]{};
    const int drained = reactor.wait(evs, 10);
    SEPPIA_TEST_EQ(drained, 0);

    reactor.wake();
    const auto t0 = std::chrono::steady_clock::now();
    const int after_prewake = reactor.wait(evs, 5000);
    const auto dt_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0)
            .count();
    SEPPIA_TEST_EQ(after_prewake, 0);
    SEPPIA_TEST_CHECK(dt_ms < 1000);
}

void test_signal_waiter_trigger_and_sigterm() {
    {
        os::SignalWaiter sw;
        SEPPIA_TEST_CHECK(!sw.is_signaled());
        SEPPIA_TEST_CHECK(!sw.wait(10));
        std::thread trig([&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
            sw.trigger();
        });
        SEPPIA_TEST_CHECK(sw.wait(5000));
        SEPPIA_TEST_CHECK(sw.is_signaled());
        trig.join();
    }
    {
        os::SignalWaiter sw;
        SEPPIA_TEST_CHECK(!sw.is_signaled());
        std::thread raiser([] {
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
            std::raise(SIGTERM);
        });
        SEPPIA_TEST_CHECK(sw.wait(5000));
        SEPPIA_TEST_CHECK(sw.is_signaled());
        raiser.join();
    }
    SEPPIA_TEST_CHECK(os::recommended_reactor_shards() >= 1);
    SEPPIA_TEST_CHECK(os::recommended_reactor_shards() <= 4);
}

}  // namespace

int main() {
    return seppia::test::run("core_os_net", [] {
        test_invalid_socket_safety();
        test_listen_and_tcp_options();
        test_reactor_wake_coalescing_16_threads();
        test_signal_waiter_trigger_and_sigterm();
    });
}
