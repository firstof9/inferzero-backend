# AGENTS.md — LocalAI inferzero Backend

## Repository & Branch Layout

- **`main`**: Option 1 — Python gRPC wrapper (`backend.py`) that manages `inferzero`'s `serverz` HTTP server (`--no-webui`) on localhost.
- **`cpp-native`**: Option 2 — Native C++20 gRPC server (`grpc_server.cpp` -> `bin/inferzero-grpc`) directly embedding `inferzero`'s header-only `zero/engine.h`, `src/tokenizer.h`, and `tools/sampler.h`.
- Upstream engine: `https://github.com/rizagp/inferzero` (Apache-2.0, C++20, Level Zero + OpenCL).
- GitHub owner / GHCR namespace: `firstof9` (`ghcr.io/firstof9/inferzero-backend`).

## LocalAI OCI Backend Bundle Rules

LocalAI backend images are **`FROM scratch`** filesystem bundles (not full OS containers).

1. **Always bundle `zero/kernels/`:** `inferzero` compiles its OpenCL `.cl` kernels at runtime. Missing `zero/kernels/gemm.cl` causes load failure.
2. **Always bundle Intel GPU runtime + IGC 2.x OpenCL compiler libraries into `/lib`:**
   - Level Zero: `libze_loader.so*`, `libze_intel_gpu.so*`
   - OpenCL + IGC 2.x: `libOpenCL.so*`, `libigdrcl.so*`, `libigc*.so*`, `libigdfcl*.so*`, `libiga64.so*`, `libigdgmm.so*`, `libopencl-clang*.so*`, `libLLVM*.so*`
   - OpenMP: `libgomp.so*`
   - Missing IGC 2.x compiler libs causes OpenCL error `-3` (`CL_COMPILER_NOT_AVAILABLE`) during kernel compilation.
3. **Transitive `ldd` sweep:** Sweep non-glibc shared library dependencies for both `bin/inferzero-grpc` (gRPC/protobuf/abseil) and `lib/*.so*` into `/lib`. **Never** bundle core host C/C++ runtime libs (`libc.so*`, `libm.so*`, `libdl.so*`, `libpthread.so*`, `librt.so*`, `ld-linux*`, `libstdc++.so*`, `libgcc_s.so*`).
4. **OpenCL ICD discovery in `run.sh`:** `run.sh` must set `LD_LIBRARY_PATH="$CURDIR/lib:..."` and generate a temporary `OCL_ICD_VENDORS` directory with `intel.icd` pointing to `$CURDIR/lib/libigdrcl.so`.
5. **Docker layer caching:** Keep `backend.proto` + `protoc` + `backend.pb.o` / `backend.grpc.pb.o` in their own cached layer before `COPY grpc_server.cpp ./`.

## LocalAI gRPC & Library Conventions

- **`backend.proto`:** Synced from `mudler/LocalAI` `master` (`backend/backend.proto`).
  - Note: `DetokenizeResponse` uses `content` (`set_content`), not `text`.
  - For reasoning/thinking models (`<think>...</think>`), always populate `Reply.chat_deltas` (`ChatDelta.content` and `ChatDelta.reasoning_content`) in addition to `Reply.message`.
- **Native `ModelOptions` auto-mapping:** Prefer mapping native LocalAI model YAML fields (`ModelFile`/`Model`/`ModelPath`, `ContextSize`/`AutoContextTarget`/`MaxModelLen`, `NBatch`/`BatchManaged`, `DraftModel`, `LowVRAM`, `FlashAttention`, `EnvVars`, `Options`) automatically rather than requiring manual env vars.
- **LocalAI Backend Library (`gallery/backends/index.yaml`):** Uses `schemaVersion: 1`, `kind: backend`, `channel: latest`, `mutable: true`, `artifact: oci://...`, `os: linux`, `arch: amd64`. Legacy gallery format lives in `backends/inferzero.yaml`.

## CI / Workflows

- `.github/workflows/build.yml` ignores `**/*.md`, `**/*.yml`, and `**/*.yaml` on `push`.
- Always check upstream `rizagp/inferzero` `zero/engine.h` (`EngineOptions`) when updating `grpc_server.cpp` to ensure compatibility with the latest upstream `main`.
