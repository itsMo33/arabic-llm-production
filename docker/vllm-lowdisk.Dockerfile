# Runtime for a vLLM environment that is mounted from the host (see docker-compose.lowdisk.yml).
FROM debian:bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev libnuma1 ca-certificates \
    && rm -rf /var/lib/apt/lists/*
