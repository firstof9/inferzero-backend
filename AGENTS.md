# AGENTS.md — LocalAI inferzero Backend (`main`)

## Repository & Branch Layout

- **`main`**: Option 1 — Python gRPC wrapper (`backend.py`) that spawns and manages `inferzero`'s `serverz` HTTP server (`--no-webui`) on a local ephemeral port and proxies LocalAI gRPC calls to `/v1/*`.
- **`cpp-native`**: Option 2 — Native C++20 gRPC server (`grpc_server.cpp` -> `bin/inferzero-grpc`) directly embedding `inferzero`'s header-only engine.
- Upstream engine: `https://github.com/rizagp/inferzero` (Apache-2.0, C++20, Level Zero + OpenCL).
- GitHub owner / GHCR namespace: `firstof9` (`ghcr.io/firstof9/inferzero-backend`).

## LocalAI OCI Backend Bundle Rules

LocalAI backend images are **`FROM scratch`** filesystem bundles (not full OS containers).

1. **Always bundle `zero/kernels/`:** `serverz` compiles its OpenCL `.cl` kernels at runtime. Missing `zero/kernels/gemm.cl` causes load failure. `backend.py` also passes `--kernels <bundle>/zero/kernels` automatically.
2. **Always bundle Intel GPU runtime + IGC 2.x OpenCL compiler libraries into `/lib`:**
   - Level Zero: `libze_loader.so*`, `libze_intel_gpu.so*`
   - OpenCL + IGC 2.x: `libOpenCL.so*`, `libigdrcl.so*`, `libigc*.so*`, `libigdfcl*.so*`, `libiga64.so*`, `libigdgmm.so*`, `libopencl-clang*.so*`, `libLLVM*.so*`
   - OpenMP: `libgomp.so*`
   - Missing IGC 2.x compiler libs causes OpenCL error `-3` (`CL_COMPILER_NOT_AVAILABLE`) during kernel compilation.
3. **Transitive `ldd` sweep:** Sweep non-glibc shared library dependencies for `lib/*.so*` into `/lib`. **Never** bundle core host C/C++ runtime libs (`libc.so*`, `libm.so*`, `libdl.so*`, `libpthread.so*`, `librt.so*`, `ld-linux*`, `libstdc++.so*`, `libgcc_s.so*`).
4. **OpenCL ICD discovery in `run.sh`:** `run.sh` must set `LD_LIBRARY_PATH="$CURDIR/lib:..."` and generate a temporary `OCL_ICD_VENDORS` directory with `intel.icd` pointing to `$CURDIR/lib/libigdrcl.so`.

## LocalAI gRPC & Library Conventions

- **`backend.proto`:** Synced from `mudler/LocalAI` `master` (`backend/backend.proto`). Regenerate Python stubs with `./protogen.sh`.
- **Reasoning/thinking models:** Always forward both `content` and `reasoning_content` from `serverz`'s SSE stream into `Reply.chat_deltas` (`ChatDelta(content=..., reasoning_content=...)`) in addition to `Reply.message`.
- **`serverz` defaults:** Always pass `--no-webui` so `serverz` runs in API-only mode (`/v1/*`, `/health`, `/props`).
- **Native `ModelOptions` auto-mapping:** Prefer mapping native LocalAI model YAML fields (`ModelFile`/`Model`/`ModelPath`, `ContextSize`/`AutoContextTarget`, `NBatch`/`BatchManaged`, `TensorParallelSize`, `TensorSplit`, `MMProj`, `DraftModel`, `EnvVars`, `Options`) automatically in `backend.py`.
- **LocalAI Backend Library (`gallery/backends/index.yaml`):** Uses `schemaVersion: 1`, `kind: backend`, `channel: latest`, `mutable: true`, `artifact: oci://...`, `os: linux`, `arch: amd64`. Legacy gallery format lives in `backends/inferzero.yaml`.

## CI / Workflows

- `.github/workflows/build.yml` checks `rizagp/inferzero` `main` every 6 hours (`0 */6 * * *`) and rebuilds/pushes only when the upstream commit SHA differs from the `org.inferzero.commit` label on `ghcr.io/firstof9/inferzero-backend:main`.
- Push triggers ignore `**/*.md`, `**/*.yml`, and `**/*.yaml`.
