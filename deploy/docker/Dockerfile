# Multi-stage CUDA build -> minimal non-root runtime image for seppia serve.
FROM nvidia/cuda:12.8.1-devel-ubuntu24.04 AS builder

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake ninja-build git ca-certificates pkg-config \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY . .

RUN cmake --preset sm89 -G Ninja -DCMAKE_BUILD_TYPE=Release \
    && cmake --build build/sm89 --target seppia -j "$(nproc)"

FROM nvidia/cuda:12.8.1-runtime-ubuntu24.04 AS runtime

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl libstdc++6 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd -g 10001 seppia \
    && useradd -u 10001 -g 10001 -m -s /usr/sbin/nologin seppia

COPY --from=builder /src/build/sm89/seppia /usr/local/bin/seppia

USER 10001:10001
WORKDIR /home/seppia

EXPOSE 8003 9090

HEALTHCHECK --interval=15s --timeout=3s --start-period=60s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8003/health >/dev/null || exit 1

ENTRYPOINT ["/usr/local/bin/seppia", "serve"]
CMD ["--host", "0.0.0.0", "--port", "8003", "--admin-host", "127.0.0.1", "--admin-port", "9090", "--log-format", "json"]
