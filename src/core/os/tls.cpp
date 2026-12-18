#include "core/os.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef SECURITY_WIN32
#define SECURITY_WIN32
#endif
#include <winsock2.h>
#include <windows.h>
#include <schannel.h>
#include <sspi.h>
#endif

namespace seppia::os {
namespace {

using Clock = std::chrono::steady_clock;

constexpr std::size_t k_tls_io_chunk_bytes = 16384;
#ifdef _WIN32
constexpr std::size_t k_max_enc_buffer_bytes = 2u * 1024u * 1024u;
#endif

int remaining_ms(Clock::time_point deadline) noexcept {
    const auto now = Clock::now();
    if (now >= deadline) return 0;
    const auto diff = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
    if (diff > std::numeric_limits<int>::max()) return std::numeric_limits<int>::max();
    return static_cast<int>(diff);
}

void send_socket_all(SocketHandle fd, std::span<const std::byte> data, Clock::time_point deadline) {
    std::size_t sent = 0;
    while (sent < data.size()) {
        bool would_block = false;
        const int64_t n = send_nonblock(fd, data.subspan(sent), would_block);
        if (n > 0) {
            sent += static_cast<std::size_t>(n);
            continue;
        }
        if (n == 0) throw std::runtime_error("tls: peer closed during write");
        if (!would_block) throw std::runtime_error("tls: socket write failed");
        const int rem = remaining_ms(deadline);
        if (rem <= 0 || !wait_socket(fd, false, true, rem)) {
            throw std::runtime_error("tls: write timed out");
        }
    }
}

int64_t recv_socket_some(SocketHandle fd, std::span<std::byte> dst, Clock::time_point deadline) {
    for (;;) {
        bool would_block = false;
        const int64_t n = recv_nonblock(fd, dst, would_block);
        if (n >= 0) return n;
        if (!would_block) throw std::runtime_error("tls: socket read failed");
        const int rem = remaining_ms(deadline);
        if (rem <= 0 || !wait_socket(fd, true, false, rem)) {
            throw std::runtime_error("tls: read timed out");
        }
    }
}

#ifndef _WIN32

constexpr int k_ssl_verify_peer = 0x01;
constexpr int k_ssl_ctrl_set_tlsext_hostname = 55;
constexpr long k_tlsext_nametype_host_name = 0;
constexpr int k_ssl_ctrl_set_min_proto_version = 123;
constexpr long k_tls1_2_version = 0x0303;
constexpr unsigned int k_x509_check_no_partial_wildcards = 0x4u;
constexpr int k_ssl_error_want_read = 2;
constexpr int k_ssl_error_want_write = 3;
constexpr int k_ssl_error_zero_return = 6;
constexpr long k_x509_v_ok = 0;

struct OpenSslApi {
    using MethodFn = const void* (*)();
    using CtxNewFn = void* (*)(const void*);
    using CtxFreeFn = void (*)(void*);
    using CtxVerifyPathsFn = int (*)(void*);
    using CtxSetVerifyFn = void (*)(void*, int, void*);
    using CtxCtrlFn = long (*)(void*, int, long, void*);
    using SslNewFn = void* (*)(void*);
    using SslFreeFn = void (*)(void*);
    using SslSetBioFn = void (*)(void*, void*, void*);
    using SslCtrlFn = long (*)(void*, int, long, void*);
    using SslSetHostFn = int (*)(void*, const char*);
    using SslSetHostFlagsFn = void (*)(void*, unsigned int);
    using SslGetParamFn = void* (*)(void*);
    using SslConnectFn = int (*)(void*);
    using SslReadFn = int (*)(void*, void*, int);
    using SslWriteFn = int (*)(void*, const void*, int);
    using SslShutdownFn = int (*)(void*);
    using SslGetErrorFn = int (*)(const void*, int);
    using SslGetVerifyFn = long (*)(const void*);
    using BioMethodFn = const void* (*)();
    using BioNewFn = void* (*)(const void*);
    using BioFreeFn = int (*)(void*);
    using BioReadFn = int (*)(void*, void*, int);
    using BioWriteFn = int (*)(void*, const void*, int);
    using BioPendingFn = std::size_t (*)(void*);
    using ParamSetIpFn = int (*)(void*, const char*);

    MethodFn tls_client_method = nullptr;
    CtxNewFn ctx_new = nullptr;
    CtxFreeFn ctx_free = nullptr;
    CtxVerifyPathsFn ctx_default_verify = nullptr;
    CtxSetVerifyFn ctx_set_verify = nullptr;
    CtxCtrlFn ctx_ctrl = nullptr;
    SslNewFn ssl_new = nullptr;
    SslFreeFn ssl_free = nullptr;
    SslSetBioFn ssl_set_bio = nullptr;
    SslCtrlFn ssl_ctrl = nullptr;
    SslSetHostFn ssl_set1_host = nullptr;
    SslSetHostFlagsFn ssl_set_hostflags = nullptr;
    SslGetParamFn ssl_get0_param = nullptr;
    SslConnectFn ssl_connect = nullptr;
    SslReadFn ssl_read = nullptr;
    SslWriteFn ssl_write = nullptr;
    SslShutdownFn ssl_shutdown = nullptr;
    SslGetErrorFn ssl_get_error = nullptr;
    SslGetVerifyFn ssl_get_verify_result = nullptr;
    BioMethodFn bio_s_mem = nullptr;
    BioNewFn bio_new = nullptr;
    BioFreeFn bio_free = nullptr;
    BioReadFn bio_read = nullptr;
    BioWriteFn bio_write = nullptr;
    BioPendingFn bio_ctrl_pending = nullptr;
    ParamSetIpFn param_set1_ip_asc = nullptr;
};

template <class Fn>
bool bind_sym(void* primary, void* fallback, const char* name, Fn& fn) noexcept {
    void* sym = primary ? library_symbol(primary, name) : nullptr;
    if (!sym && fallback) sym = library_symbol(fallback, name);
    fn = reinterpret_cast<Fn>(sym);
    return fn != nullptr;
}

struct OpenSslRuntime {
    OpenSslApi api{};
    void* ctx = nullptr;

    OpenSslRuntime() {
        void* ssl_lib = open_library(
            {"libssl.so.3", "libssl.so.1.1", "libssl.so", "libssl.3.dylib", "libssl.dylib"});
        void* crypto_lib = open_library(
            {"libcrypto.so.3", "libcrypto.so.1.1", "libcrypto.so", "libcrypto.3.dylib", "libcrypto.dylib"});
        if (!ssl_lib) return;

        const bool ok =
            bind_sym(ssl_lib, nullptr, "TLS_client_method", api.tls_client_method) &&
            bind_sym(ssl_lib, nullptr, "SSL_CTX_new", api.ctx_new) &&
            bind_sym(ssl_lib, nullptr, "SSL_CTX_free", api.ctx_free) &&
            bind_sym(ssl_lib, nullptr, "SSL_CTX_set_default_verify_paths", api.ctx_default_verify) &&
            bind_sym(ssl_lib, nullptr, "SSL_CTX_set_verify", api.ctx_set_verify) &&
            bind_sym(ssl_lib, nullptr, "SSL_CTX_ctrl", api.ctx_ctrl) &&
            bind_sym(ssl_lib, nullptr, "SSL_new", api.ssl_new) &&
            bind_sym(ssl_lib, nullptr, "SSL_free", api.ssl_free) &&
            bind_sym(ssl_lib, nullptr, "SSL_set_bio", api.ssl_set_bio) &&
            bind_sym(ssl_lib, nullptr, "SSL_ctrl", api.ssl_ctrl) &&
            bind_sym(ssl_lib, nullptr, "SSL_set1_host", api.ssl_set1_host) &&
            bind_sym(ssl_lib, nullptr, "SSL_set_hostflags", api.ssl_set_hostflags) &&
            bind_sym(ssl_lib, nullptr, "SSL_get0_param", api.ssl_get0_param) &&
            bind_sym(ssl_lib, nullptr, "SSL_connect", api.ssl_connect) &&
            bind_sym(ssl_lib, nullptr, "SSL_read", api.ssl_read) &&
            bind_sym(ssl_lib, nullptr, "SSL_write", api.ssl_write) &&
            bind_sym(ssl_lib, nullptr, "SSL_shutdown", api.ssl_shutdown) &&
            bind_sym(ssl_lib, nullptr, "SSL_get_error", api.ssl_get_error) &&
            bind_sym(ssl_lib, nullptr, "SSL_get_verify_result", api.ssl_get_verify_result) &&
            bind_sym(crypto_lib, ssl_lib, "BIO_s_mem", api.bio_s_mem) &&
            bind_sym(crypto_lib, ssl_lib, "BIO_new", api.bio_new) &&
            bind_sym(crypto_lib, ssl_lib, "BIO_free", api.bio_free) &&
            bind_sym(crypto_lib, ssl_lib, "BIO_read", api.bio_read) &&
            bind_sym(crypto_lib, ssl_lib, "BIO_write", api.bio_write) &&
            bind_sym(crypto_lib, ssl_lib, "BIO_ctrl_pending", api.bio_ctrl_pending) &&
            bind_sym(crypto_lib, ssl_lib, "X509_VERIFY_PARAM_set1_ip_asc", api.param_set1_ip_asc);
        if (!ok) return;

        void* c = api.ctx_new(api.tls_client_method());
        if (!c) return;
        if (api.ctx_default_verify(c) != 1 ||
            api.ctx_ctrl(c, k_ssl_ctrl_set_min_proto_version, k_tls1_2_version, nullptr) != 1) {
            api.ctx_free(c);
            return;
        }
        api.ctx_set_verify(c, k_ssl_verify_peer, nullptr);
        ctx = c;
    }

    ~OpenSslRuntime() noexcept {
        if (ctx && api.ctx_free) api.ctx_free(ctx);
    }

    OpenSslRuntime(const OpenSslRuntime&) = delete;
    OpenSslRuntime& operator=(const OpenSslRuntime&) = delete;
};

const OpenSslRuntime& openssl_runtime() {
    static const OpenSslRuntime rt;
    if (!rt.ctx) throw std::runtime_error("tls: system OpenSSL library unavailable");
    return rt;
}

#endif

}  // namespace

#ifndef _WIN32

struct TlsStream::Impl {
    const OpenSslApi* api = nullptr;
    void* ssl = nullptr;
    void* rbio = nullptr;
    void* wbio = nullptr;
    SocketHandle fd = k_invalid_socket;

    ~Impl() noexcept { close(); }

    void close() noexcept {
        if (ssl && api) {
            (void)api->ssl_shutdown(ssl);
            api->ssl_free(ssl);
        }
        ssl = nullptr;
        rbio = nullptr;
        wbio = nullptr;
        fd = k_invalid_socket;
    }

    void flush_wbio(Clock::time_point deadline) {
        std::byte buf[k_tls_io_chunk_bytes];
        while (api->bio_ctrl_pending(wbio) > 0) {
            const int n = api->bio_read(wbio, buf, static_cast<int>(sizeof(buf)));
            if (n <= 0) break;
            send_socket_all(fd, std::span<const std::byte>(buf, static_cast<std::size_t>(n)), deadline);
        }
    }

    bool pump_rbio(Clock::time_point deadline) {
        std::byte buf[k_tls_io_chunk_bytes];
        const int64_t n = recv_socket_some(fd, buf, deadline);
        if (n == 0) return false;
        int written = 0;
        while (written < n) {
            const int rc = api->bio_write(rbio, buf + written, static_cast<int>(n - written));
            if (rc <= 0) throw std::runtime_error("tls: BIO_write failed");
            written += rc;
        }
        return true;
    }

    void handshake(std::string_view server_name, bool is_ip_host, Clock::time_point deadline) {
        const std::string host(server_name);
        if (is_ip_host) {
            void* param = api->ssl_get0_param(ssl);
            if (!param || api->param_set1_ip_asc(param, host.c_str()) != 1) {
                throw std::runtime_error("tls: failed to set IP verify target");
            }
        } else {
            if (api->ssl_ctrl(ssl, k_ssl_ctrl_set_tlsext_hostname, k_tlsext_nametype_host_name,
                              const_cast<char*>(host.c_str())) != 1) {
                throw std::runtime_error("tls: failed to set SNI hostname");
            }
            api->ssl_set_hostflags(ssl, k_x509_check_no_partial_wildcards);
            if (api->ssl_set1_host(ssl, host.c_str()) != 1) {
                throw std::runtime_error("tls: failed to set hostname verification");
            }
        }

        for (;;) {
            const int rc = api->ssl_connect(ssl);
            flush_wbio(deadline);
            if (rc == 1) {
                if (api->ssl_get_verify_result(ssl) != k_x509_v_ok) {
                    throw std::runtime_error("tls: certificate verification failed");
                }
                return;
            }
            const int err = api->ssl_get_error(ssl, rc);
            if (err == k_ssl_error_want_read) {
                if (!pump_rbio(deadline)) throw std::runtime_error("tls: EOF during handshake");
            } else if (err == k_ssl_error_want_write) {
                flush_wbio(deadline);
            } else {
                throw std::runtime_error("tls: handshake failed");
            }
        }
    }

    void write_all(std::span<const std::byte> data, int timeout_ms) {
        const auto deadline = Clock::now() + std::chrono::milliseconds(std::max(0, timeout_ms));
        std::size_t off = 0;
        while (off < data.size()) {
            const int chunk = static_cast<int>(
                std::min<std::size_t>(data.size() - off, k_tls_io_chunk_bytes));
            const int rc = api->ssl_write(ssl, data.data() + off, chunk);
            flush_wbio(deadline);
            if (rc > 0) {
                off += static_cast<std::size_t>(rc);
                continue;
            }
            const int err = api->ssl_get_error(ssl, rc);
            if (err == k_ssl_error_want_read) {
                if (!pump_rbio(deadline)) throw std::runtime_error("tls: EOF during write");
            } else if (err == k_ssl_error_want_write) {
                flush_wbio(deadline);
            } else {
                throw std::runtime_error("tls: write failed");
            }
        }
    }

    int64_t read_some(std::span<std::byte> dst, int timeout_ms) {
        if (dst.empty()) return 0;
        const auto deadline = Clock::now() + std::chrono::milliseconds(std::max(0, timeout_ms));
        const int want = static_cast<int>(
            std::min<std::size_t>(dst.size(), static_cast<std::size_t>(std::numeric_limits<int>::max())));
        for (;;) {
            const int rc = api->ssl_read(ssl, dst.data(), want);
            if (api->bio_ctrl_pending(wbio) > 0) flush_wbio(deadline);
            if (rc > 0) return static_cast<int64_t>(rc);
            const int err = api->ssl_get_error(ssl, rc);
            if (err == k_ssl_error_zero_return) return 0;
            if (err == k_ssl_error_want_read) {
                if (!pump_rbio(deadline)) return 0;
            } else if (err == k_ssl_error_want_write) {
                flush_wbio(deadline);
            } else {
                throw std::runtime_error("tls: read failed");
            }
        }
    }
};

TlsStream TlsStream::connect(SocketHandle fd, std::string_view server_name, bool is_ip_host,
                             int timeout_ms) {
    if (fd == k_invalid_socket || server_name.empty()) {
        throw std::runtime_error("tls: invalid connection parameters");
    }
    const OpenSslRuntime& rt = openssl_runtime();
    auto impl = std::make_unique<Impl>();
    impl->api = &rt.api;
    impl->fd = fd;
    impl->ssl = rt.api.ssl_new(rt.ctx);
    if (!impl->ssl) throw std::runtime_error("tls: SSL_new failed");

    void* rbio = rt.api.bio_new(rt.api.bio_s_mem());
    void* wbio = rt.api.bio_new(rt.api.bio_s_mem());
    if (!rbio || !wbio) {
        if (rbio) rt.api.bio_free(rbio);
        if (wbio) rt.api.bio_free(wbio);
        throw std::runtime_error("tls: BIO_new failed");
    }
    rt.api.ssl_set_bio(impl->ssl, rbio, wbio);
    impl->rbio = rbio;
    impl->wbio = wbio;

    const auto deadline = Clock::now() + std::chrono::milliseconds(std::max(0, timeout_ms));
    impl->handshake(server_name, is_ip_host, deadline);

    TlsStream stream;
    stream.impl_ = std::move(impl);
    return stream;
}

#else

struct TlsStream::Impl {
    CredHandle cred{};
    CtxtHandle ctx{};
    SecPkgContext_StreamSizes sizes{};
    bool has_cred = false;
    bool has_ctx = false;
    SocketHandle fd = k_invalid_socket;
    std::vector<std::byte> enc_buf;
    std::vector<std::byte> dec_buf;
    std::size_t dec_off = 0;

    ~Impl() noexcept { close(); }

    void close() noexcept {
        if (has_ctx) {
            DWORD shut = SCHANNEL_SHUTDOWN;
            SecBuffer sb{sizeof(shut), SECBUFFER_TOKEN, &shut};
            SecBufferDesc sbd{SECBUFFER_VERSION, 1, &sb};
            (void)::ApplyControlToken(&ctx, &sbd);
            (void)::DeleteSecurityContext(&ctx);
            has_ctx = false;
        }
        if (has_cred) {
            (void)::FreeCredentialsHandle(&cred);
            has_cred = false;
        }
        fd = k_invalid_socket;
        enc_buf.clear();
        dec_buf.clear();
        dec_off = 0;
    }

    bool recv_into_enc(Clock::time_point deadline) {
        if (enc_buf.size() >= k_max_enc_buffer_bytes) {
            throw std::runtime_error("tls: encrypted buffer limit exceeded");
        }
        std::byte tmp[k_tls_io_chunk_bytes];
        const int64_t n = recv_socket_some(fd, tmp, deadline);
        if (n == 0) return false;
        enc_buf.insert(enc_buf.end(), tmp, tmp + n);
        return true;
    }

    void send_and_free_token(SecBuffer& token, Clock::time_point deadline) {
        if (token.cbBuffer == 0 || token.pvBuffer == nullptr) return;
        const auto* ptr = static_cast<const std::byte*>(token.pvBuffer);
        const std::size_t len = static_cast<std::size_t>(token.cbBuffer);
        try {
            send_socket_all(fd, std::span<const std::byte>(ptr, len), deadline);
        } catch (...) {
            ::FreeContextBuffer(token.pvBuffer);
            throw;
        }
        ::FreeContextBuffer(token.pvBuffer);
    }

    void handshake(std::string_view server_name, Clock::time_point deadline) {
        SCHANNEL_CRED sc{};
        sc.dwVersion = SCHANNEL_CRED_VERSION;
#ifdef SP_PROT_TLS1_3_CLIENT
        sc.grbitEnabledProtocols = SP_PROT_TLS1_2_CLIENT | SP_PROT_TLS1_3_CLIENT;
#else
        sc.grbitEnabledProtocols = SP_PROT_TLS1_2_CLIENT;
#endif
        sc.dwFlags =
            SCH_CRED_NO_DEFAULT_CREDS | SCH_CRED_AUTO_CRED_VALIDATION | SCH_USE_STRONG_CRYPTO;
        TimeStamp expiry{};
        SECURITY_STATUS st = ::AcquireCredentialsHandleA(
            nullptr, const_cast<LPSTR>(UNISP_NAME_A), SECPKG_CRED_OUTBOUND, nullptr, &sc, nullptr,
            nullptr, &cred, &expiry);
        if (st != SEC_E_OK) throw std::runtime_error("tls: AcquireCredentialsHandle failed");
        has_cred = true;

        std::string target(server_name);
        const ULONG req_flags = ISC_REQ_SEQUENCE_DETECT | ISC_REQ_REPLAY_DETECT |
                                ISC_REQ_CONFIDENTIALITY | ISC_REQ_ALLOCATE_MEMORY | ISC_REQ_STREAM;
        ULONG out_flags = 0;

        SecBuffer out_buf{0, SECBUFFER_TOKEN, nullptr};
        SecBufferDesc out_desc{SECBUFFER_VERSION, 1, &out_buf};
        st = ::InitializeSecurityContextA(&cred, nullptr, target.data(), req_flags, 0, 0, nullptr,
                                          0, &ctx, &out_desc, &out_flags, &expiry);
        if (st != SEC_I_CONTINUE_NEEDED && st != SEC_E_OK) {
            throw std::runtime_error("tls: initial handshake failed");
        }
        has_ctx = true;
        send_and_free_token(out_buf, deadline);

        while (st == SEC_I_CONTINUE_NEEDED || st == SEC_E_INCOMPLETE_MESSAGE) {
            if (enc_buf.empty() || st == SEC_E_INCOMPLETE_MESSAGE) {
                if (!recv_into_enc(deadline)) {
                    throw std::runtime_error("tls: EOF during handshake");
                }
            }
            SecBuffer in_bufs[2] = {
                {static_cast<ULONG>(enc_buf.size()), SECBUFFER_TOKEN, enc_buf.data()},
                {0, SECBUFFER_EMPTY, nullptr},
            };
            SecBufferDesc in_desc{SECBUFFER_VERSION, 2, in_bufs};
            SecBuffer step_out{0, SECBUFFER_TOKEN, nullptr};
            SecBufferDesc step_out_desc{SECBUFFER_VERSION, 1, &step_out};

            st = ::InitializeSecurityContextA(&cred, &ctx, target.data(), req_flags, 0, 0, &in_desc,
                                              0, nullptr, &step_out_desc, &out_flags, &expiry);
            if (st == SEC_E_INCOMPLETE_MESSAGE) continue;
            send_and_free_token(step_out, deadline);
            if (st != SEC_E_OK && st != SEC_I_CONTINUE_NEEDED) {
                throw std::runtime_error("tls: handshake failed");
            }
            if (in_bufs[1].BufferType == SECBUFFER_EXTRA && in_bufs[1].cbBuffer > 0) {
                const std::size_t keep = static_cast<std::size_t>(in_bufs[1].cbBuffer);
                std::memmove(enc_buf.data(), enc_buf.data() + (enc_buf.size() - keep), keep);
                enc_buf.resize(keep);
            } else {
                enc_buf.clear();
            }
        }

        if (::QueryContextAttributesA(&ctx, SECPKG_ATTR_STREAM_SIZES, &sizes) != SEC_E_OK) {
            throw std::runtime_error("tls: QueryContextAttributes failed");
        }
    }

    void write_all(std::span<const std::byte> data, int timeout_ms) {
        const auto deadline = Clock::now() + std::chrono::milliseconds(std::max(0, timeout_ms));
        const std::size_t max_msg = std::max<std::size_t>(1, sizes.cbMaximumMessage);
        std::vector<std::byte> frame;
        std::size_t off = 0;
        while (off < data.size()) {
            const std::size_t chunk = std::min(max_msg, data.size() - off);
            frame.resize(static_cast<std::size_t>(sizes.cbHeader) + chunk +
                         static_cast<std::size_t>(sizes.cbTrailer));
            std::memcpy(frame.data() + sizes.cbHeader, data.data() + off, chunk);
            SecBuffer bufs[4] = {
                {sizes.cbHeader, SECBUFFER_STREAM_HEADER, frame.data()},
                {static_cast<ULONG>(chunk), SECBUFFER_DATA, frame.data() + sizes.cbHeader},
                {sizes.cbTrailer, SECBUFFER_STREAM_TRAILER, frame.data() + sizes.cbHeader + chunk},
                {0, SECBUFFER_EMPTY, nullptr},
            };
            SecBufferDesc desc{SECBUFFER_VERSION, 4, bufs};
            if (::EncryptMessage(&ctx, 0, &desc, 0) != SEC_E_OK) {
                throw std::runtime_error("tls: EncryptMessage failed");
            }
            const std::size_t total = static_cast<std::size_t>(bufs[0].cbBuffer) +
                                      static_cast<std::size_t>(bufs[1].cbBuffer) +
                                      static_cast<std::size_t>(bufs[2].cbBuffer);
            send_socket_all(fd, std::span<const std::byte>(frame.data(), total), deadline);
            off += chunk;
        }
    }

    int64_t read_some(std::span<std::byte> dst, int timeout_ms) {
        if (dst.empty()) return 0;
        const auto deadline = Clock::now() + std::chrono::milliseconds(std::max(0, timeout_ms));
        for (;;) {
            if (dec_off < dec_buf.size()) {
                const std::size_t avail = dec_buf.size() - dec_off;
                const std::size_t take = std::min(avail, dst.size());
                std::memcpy(dst.data(), dec_buf.data() + dec_off, take);
                dec_off += take;
                if (dec_off == dec_buf.size()) {
                    dec_buf.clear();
                    dec_off = 0;
                }
                return static_cast<int64_t>(take);
            }
            if (enc_buf.empty()) {
                if (!recv_into_enc(deadline)) return 0;
            }
            SecBuffer bufs[4] = {
                {static_cast<ULONG>(enc_buf.size()), SECBUFFER_DATA, enc_buf.data()},
                {0, SECBUFFER_EMPTY, nullptr},
                {0, SECBUFFER_EMPTY, nullptr},
                {0, SECBUFFER_EMPTY, nullptr},
            };
            SecBufferDesc desc{SECBUFFER_VERSION, 4, bufs};
            const SECURITY_STATUS st = ::DecryptMessage(&ctx, &desc, 0, nullptr);
            if (st == SEC_E_INCOMPLETE_MESSAGE) {
                if (!recv_into_enc(deadline)) return 0;
                continue;
            }
            if (st == SEC_I_CONTEXT_EXPIRED) return 0;
            if (st != SEC_E_OK) throw std::runtime_error("tls: DecryptMessage failed");

            std::size_t extra_len = 0;
            const std::byte* extra_ptr = nullptr;
            for (const SecBuffer& b : bufs) {
                if (b.BufferType == SECBUFFER_DATA && b.cbBuffer > 0 && b.pvBuffer != nullptr) {
                    const auto* p = static_cast<const std::byte*>(b.pvBuffer);
                    dec_buf.insert(dec_buf.end(), p, p + b.cbBuffer);
                } else if (b.BufferType == SECBUFFER_EXTRA && b.cbBuffer > 0 && b.pvBuffer != nullptr) {
                    extra_ptr = static_cast<const std::byte*>(b.pvBuffer);
                    extra_len = static_cast<std::size_t>(b.cbBuffer);
                }
            }
            if (extra_len > 0 && extra_ptr != nullptr) {
                std::memmove(enc_buf.data(), extra_ptr, extra_len);
                enc_buf.resize(extra_len);
            } else {
                enc_buf.clear();
            }
        }
    }
};

TlsStream TlsStream::connect(SocketHandle fd, std::string_view server_name, bool, int timeout_ms) {
    if (fd == k_invalid_socket || server_name.empty()) {
        throw std::runtime_error("tls: invalid connection parameters");
    }
    auto impl = std::make_unique<Impl>();
    impl->fd = fd;
    const auto deadline = Clock::now() + std::chrono::milliseconds(std::max(0, timeout_ms));
    impl->handshake(server_name, deadline);
    TlsStream stream;
    stream.impl_ = std::move(impl);
    return stream;
}

#endif

TlsStream::TlsStream() noexcept = default;
TlsStream::~TlsStream() noexcept = default;
TlsStream::TlsStream(TlsStream&& other) noexcept = default;
TlsStream& TlsStream::operator=(TlsStream&& other) noexcept = default;

void TlsStream::write_all(std::span<const std::byte> data, int timeout_ms) {
    if (!impl_) throw std::runtime_error("tls: stream is closed");
    impl_->write_all(data, timeout_ms);
}

int64_t TlsStream::read_some(std::span<std::byte> dst, int timeout_ms) {
    if (!impl_) throw std::runtime_error("tls: stream is closed");
    return impl_->read_some(dst, timeout_ms);
}

void TlsStream::close() noexcept {
    if (impl_) impl_->close();
}

}  // namespace seppia::os
