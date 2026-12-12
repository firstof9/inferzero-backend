# syntax=docker/dockerfile:1

FROM ubuntu:24.04 AS builder

ENV DEBIAN_FRONTEND=noninteractive

ARG INFERZERO_REPO=https://github.com/rizagp/inferzero.git
ARG INFERZERO_REF=main

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    git \
    g++ \
    python3 \
    python3-venv \
    python3-pip \
    && rm -rf /var/lib/apt/lists/*

# Install Intel Level Zero + OpenCL GPU runtime from the kobuk-team PPA
RUN set -eu; \
    fp=$(curl -fsSL https://api.launchpad.net/1.0/~kobuk-team/+archive/ubuntu/intel-graphics \
         | grep -o '"signing_key_fingerprint": *"[0-9A-F]*"' | grep -o '[0-9A-F]\{40\}'); \
    [ -n "$fp" ]; \
    mkdir -p /etc/apt/keyrings; \
    curl -fsSL "https://keyserver.ubuntu.com/pks/lookup?op=get&search=0x$fp" -o /etc/apt/keyrings/kobuk-team.asc; \
    . /etc/os-release; \
    printf 'Types: deb\nURIs: https://ppa.launchpadcontent.net/kobuk-team/intel-graphics/ubuntu\nSuites: %s\nComponents: main\nSigned-By: /etc/apt/keyrings/kobuk-team.asc\n' \
      "$VERSION_CODENAME" > /etc/apt/sources.list.d/kobuk-team.sources; \
    apt-get update && apt-get install -y --no-install-recommends \
      intel-opencl-icd \
      libze-intel-gpu1 \
      libze1 \
      ocl-icd-libopencl1 \
      libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Build inferzero serverz binary (Level Zero & OpenCL are dlopen'd at runtime)
WORKDIR /src
RUN git init inferzero \
    && cd inferzero \
    && git remote add origin "${INFERZERO_REPO}" \
    && git fetch --depth 1 origin "${INFERZERO_REF}" \
    && git checkout FETCH_HEAD \
    && ./build.sh serverz

# Assemble the LocalAI backend bundle
WORKDIR /bundle
COPY backend.proto backend.py requirements.txt protogen.sh run.sh ./
RUN chmod +x protogen.sh run.sh \
    && mkdir -p bin lib zero \
    && cp /src/inferzero/bin/serverz bin/serverz \
    && cp -a /src/inferzero/zero/kernels zero/kernels \
    && for pat in \
        "/usr/lib/x86_64-linux-gnu/libOpenCL.so*" \
        "/usr/lib/x86_64-linux-gnu/libze_loader.so*" \
        "/usr/lib/x86_64-linux-gnu/libze_tracing_layer.so*" \
        "/usr/lib/x86_64-linux-gnu/libze_validation_layer.so*" \
        "/usr/lib/x86_64-linux-gnu/libze_intel_gpu.so*" \
        "/usr/lib/x86_64-linux-gnu/libigc*.so*" \
        "/usr/lib/x86_64-linux-gnu/libigdfcl*.so*" \
        "/usr/lib/x86_64-linux-gnu/libiga64.so*" \
        "/usr/lib/x86_64-linux-gnu/libigdgmm.so*" \
        "/usr/lib/x86_64-linux-gnu/libopencl-clang*.so*" \
        "/usr/lib/x86_64-linux-gnu/libLLVM*.so*" \
        "/usr/lib/x86_64-linux-gnu/libgomp.so*" \
        "/usr/lib/x86_64-linux-gnu/intel-opencl/libigdrcl.so*"; do \
        cp -avf $pat lib/ 2>/dev/null || true; \
    done \
    && for f in lib/*.so*; do \
        [ -f "$f" ] || continue; \
        ldd "$f" 2>/dev/null | awk '/=> \// {print $3}' | while read -r dep; do \
            base="$(basename "$dep")"; \
            case "$base" in \
                libc.so*|libm.so*|libdl.so*|libpthread.so*|librt.so*|ld-linux*|libstdc++.so*|libgcc_s.so*) continue ;; \
            esac; \
            [ -e "lib/$base" ] || cp -avfL "$dep" "lib/$base" 2>/dev/null || true; \
        done; \
    done \
    && python3 -m venv .venv \
    && .venv/bin/pip install --no-cache-dir -r requirements.txt \
    && .venv/bin/python3 -m grpc_tools.protoc -I. --python_out=. --grpc_python_out=. backend.proto

# LocalAI OCI backend artifact bundle
FROM scratch
ARG INFERZERO_REF=main
LABEL org.inferzero.commit="${INFERZERO_REF}"
COPY --from=builder /bundle /
