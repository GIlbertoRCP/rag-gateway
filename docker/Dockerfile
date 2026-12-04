# syntax=docker/dockerfile:1

FROM rust:1-bookworm AS builder

RUN apt-get update && apt-get install -y --no-install-recommends \
    protobuf-compiler \
    pkg-config \
    libssl-dev \
    && rm -rf /var/lib/apt/lists/* \
    && rustup component add clippy

WORKDIR /src
COPY Cargo.toml ./
COPY proto ./proto
COPY migrations ./migrations
COPY crates ./crates

ARG ENABLE_ONNX=false

RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/src/target \
    if [ "$ENABLE_ONNX" = "true" ]; then \
      cargo build --release --workspace --features rag-gateway/onnx; \
    else \
      cargo build --release --workspace; \
    fi && \
    mkdir -p /out && \
    cp /src/target/release/rag-gateway /out/ && \
    cp /src/target/release/rag-worker /out/ && \
    cp /src/target/release/ragctl /out/ && \
    cp /src/target/release/rag-eval /out/

FROM builder AS verify
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/src/target \
    cargo clippy --workspace --all-targets -- -D warnings && \
    cargo test --workspace

FROM debian:bookworm-slim AS runtime

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    libgomp1 \
    libssl3 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY --from=builder /out/rag-gateway /usr/local/bin/rag-gateway
COPY --from=builder /out/rag-worker /usr/local/bin/rag-worker
COPY --from=builder /out/ragctl /usr/local/bin/ragctl
COPY --from=builder /out/rag-eval /usr/local/bin/rag-eval
COPY eval ./eval

EXPOSE 50051

CMD ["rag-gateway"]
