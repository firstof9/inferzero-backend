# LocalAI inferzero Backend

A LocalAI gRPC backend that wraps [inferzero](https://github.com/rizagp/inferzero)'s `serverz` engine for fast GGUF inference on Intel integrated GPUs (Meteor Lake / Lunar Lake / Panther Lake) and discrete Intel Arc GPUs via Level Zero & OpenCL.

## How It Works

This backend implements LocalAI's `backend.proto` gRPC contract in Python (`backend.py`) and manages an `inferzero` `serverz` subprocess (`--no-webui`):
- `LoadModel`: launches `serverz` on a local ephemeral port with the requested GGUF model, auto-maps LocalAI `ModelOptions` (including `llama.cpp` flag translation), and waits for readiness.
- `Predict` / `PredictStream`: proxies chat (`/v1/chat/completions`) and completion (`/v1/completions`) requests to `serverz`, with SSE streaming, reasoning/thinking (`ChatDelta.reasoning_content`), tool calling (`Tools`/`ToolChoice` -> `ToolCallDelta`), vision (`Images` -> `image_url`), logprobs, and `cached_tokens` reporting.
- `AudioTranscription`: proxies audio files to `serverz`'s `/v1/audio/transcriptions` endpoint.
- `Free`: gracefully terminates the `serverz` subprocess.

## Installing in LocalAI

Ensure your LocalAI container has access to the Intel GPU device (`--device /dev/dri`).

### Option 1: Install Directly from GHCR (Simplest)

**Via REST API:**
```bash
curl -X POST http://localhost:8080/api/backends/install-external \
  -H "Content-Type: application/json" \
  -d '{
    "uri": "ghcr.io/firstof9/inferzero-backend:main",
    "name": "inferzero"
  }'
```

**Via CLI:**
```bash
local-ai backends install "ghcr.io/firstof9/inferzero-backend:main" inferzero
```

### Option 2: Add as a LocalAI Backend Gallery

In LocalAI's **Administration -> Models and runtime -> Backends -> Backend libraries** (or via `LOCALAI_BACKEND_GALLERIES`), add the Gallery index URL:
```text
https://raw.githubusercontent.com/firstof9/inferzero-backend/main/backends/inferzero.yaml
```

```bash
export LOCALAI_BACKEND_GALLERIES='[
  {"name":"localai","url":"github:mudler/LocalAI/backend/index.yaml@master"},
  {"name":"firstof9","url":"https://raw.githubusercontent.com/firstof9/inferzero-backend/main/backends/inferzero.yaml"}
]'
```

Then install `inferzero` from the LocalAI Web UI (**Backends** -> search `inferzero`) or via the API. *(A `schemaVersion: 1` library index is also maintained at `gallery/backends/index.yaml`.)*

### Using the Backend in a Model Config

Reference `backend: inferzero` in your LocalAI model YAML. You can also pass per-model `inferzero` flags via `options:` (or `context_size`, `batch`, `mmproj`, `draft_model`, `tensor_split`, `env`):
```yaml
name: qwen3.5-4b
backend: inferzero
parameters:
  model: Qwen3.5-4B-UD-Q4_K_XL.gguf
options:
  - "--mtp"
  - "--fit speed"
  - "--slots 2"
```

## Local Development / Testing

1. Build `serverz` from `inferzero` (requires `g++` 13+ on x86-64 Linux):
   ```bash
   git clone --depth 1 https://github.com/rizagp/inferzero.git
   (cd inferzero && ./build.sh serverz)
   mkdir -p bin && cp inferzero/bin/serverz bin/serverz
   ```

2. Set up the Python environment and generate gRPC stubs:
   ```bash
   python3 -m venv .venv
   .venv/bin/pip install -r requirements.txt
   ./protogen.sh
   ```

3. Run with LocalAI as an external gRPC backend:
   ```bash
   local-ai --external-grpc-backends "inferzero:/home/firstof9/github/inferzero-backend/run.sh"
   ```

4. Reference `backend: inferzero` in your LocalAI model YAML:
   ```yaml
   name: qwen3.5-4b
   backend: inferzero
   parameters:
     model: Qwen3.5-4B-UD-Q4_K_XL.gguf
   ```

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `INFERZERO_BIN` | `./bin/serverz` | Path to the `serverz` binary |
| `INFERZERO_CTX` | `auto` | Default `--ctx` value when `ContextSize` is not set |
| `INFERZERO_EXTRA_ARGS` | *(empty)* | Extra CLI flags passed to `serverz` (e.g. `--mtp --slots 2 --no-webui`) |
| `INFERZERO_STARTUP_TIMEOUT` | `300` | Seconds to wait for `serverz` to finish loading a model |
| `GRPC_WORKERS` | `10` | Thread pool size for the gRPC server |
| `LOG_LEVEL` | `INFO` | Python logging level |

## Example Configurations (LocalAI Model YAML)

### Intel Core Ultra 7 255H (Arc 140T iGPU + AI Boost NPU)

Arrow Lake-H's integrated Arc 140T GPU shares system RAM and pairs with the built-in Intel AI Boost NPU.

```yaml
# Balanced speed & context, speculative decoding, plus NPU prompt assist
options:
  - "--mtp"
  - "--fit auto"
  - "--npu on"
```

* `--mtp`: Enables speculative decoding (MTP / DFlash2) for significantly faster token generation.
* `--fit auto`: Balances resident decoded weights and context size on shared memory (use `--fit context` if you want the largest possible context window).
* `--npu on`: Offloads part of prompt processing to the Intel AI Boost NPU alongside the iGPU (helps supported dense models like Qwen3.8 27B and Gemma 4 12B; automatically ignored on unsupported models).

### Intel Core Ultra 7 255H + Discrete Intel Arc GPU (e.g. Arc B580 / Pro B60 / A770)

When a discrete Arc GPU is installed, `inferzero` targets the discrete card's dedicated VRAM (and automatically uses free system RAM to cache SSD-streamed MoE experts).

```yaml
# Prioritize VRAM speed, speculative decoding, 2 concurrent slots, keep NPU off
options:
  - "--mtp"
  - "--fit speed"
  - "--npu off"
  - "--slots 2"
```

* `--fit speed`: Keeps decoded weights resident in VRAM whenever they fit (avoiding PCIe spills). If you are loading a dense model that barely fits or exceeds VRAM, switch to `--fit weights` to spill part of the weights to host RAM over PCIe.
* `--npu off`: Keeps prompt processing on the faster discrete GPU rather than offloading to the laptop/desktop NPU.
* `--slots 2`: Enables batched generation across 2 concurrent requests.
* *(Multi-GPU)* If you have multiple discrete Arc cards, add `--gpus 2` (tensor split, default) or `--gpus 2 --split layer` (layer split for models larger than one card's VRAM).

### Intel Core Ultra 7 255H + Discrete Intel Arc GPU + Intel AI Boost NPU

You can run LLM inference on the discrete Arc GPU while also putting the built-in Intel AI Boost NPU to work (either assisting with prompt chunks or offloading Whisper speech-to-text encoding).

```yaml
# LLM on discrete Arc GPU + NPU prompt assist (and optional NPU Whisper encoder)
options:
  - "--mtp"
  - "--fit speed"
  - "--npu on"
  - "--slots 2"
```

* `--npu on`: Offloads part of prompt chunks to the Intel AI Boost NPU alongside the discrete GPU on supported models (use `--npu force` to enable it on all models).
* `--whisper auto --whisper-device npu`: *(Optional)* Add this if you also use speech-to-text — it runs Whisper's encoder on the NPU while keeping the discrete Arc GPU focused on LLM inference.
* **Docker passthrough:** Pass both `--device /dev/dri` (GPU) and `--device /dev/accel` (NPU) to the LocalAI container, and ensure the Intel Linux NPU driver (`libze_intel_npu`) is available.

### Intel Arc Pro B50 (16 GB, Battlemage)

Based on [rizagp/inferzero#124](https://github.com/rizagp/inferzero/issues/124) (Arc Pro B50 16 GB benchmarks & tuning):

```yaml
# Maximize GPU expert cache (~10 GiB on 35B-A3B MoE) + speculative decoding
options:
  - "--fit speed"
  - "--mtp"
  - "--slots 1"
  # - "--no-mmproj"  # uncomment if text-only to give ~1+ GiB VRAM back to experts
```

* `--slots 1`: Keeps maximum VRAM for the GPU expert cache within the B50's ~14.6 GiB usable budget (add `--no-mmproj` if text-only to reclaim ~1+ GiB for additional expert slots; if using `--slots 2`, cap `context_size` to `65536`–`131072`).
* **Leave `ARC_REPLAY` off (default):** Benchmarks in [#124](https://github.com/rizagp/inferzero/issues/124) showed command-list replay was ~5% slower on the B50 (`28.3` vs `30.0` tok/s), so upstream disabled it by default. Do not set `ARC_REPLAY=1` or `ARC_GEMM_SHARED=1`.
* **Optional prompt-prefill switches (UD-IQ2_XXS / all experts resident):** Setting `ARC_MOE_SEG=1`, `ARC_HC_UPMIX=16`, and `ARC_MOE_WY=4` together improved prompt speed by **+7.0% at 4K** and **+9.7% at 16K** in fast mode (**+2.9% at 4K** in default mode) with identical logits (`ARC_MOE_SEG=1` uses 48–143 MiB extra VRAM). Upstream is evaluating these as B-series defaults.
* **Vision & speech encoder notes:** For Gemma 4 vision encoders (which default to non-XMX f16), upstream is testing `ARC_VIT_XMX=1` and `ARC_VIT_ATTN_XMX=1` to speed up ~1,100-token image encodes. Qwen3-ASR 1.7B Q8_0 baseline on B50: ~342–359 ms encode, ~314 ms prompt, ~2.26 s decode (50.5 s audio, 3.65 GiB VRAM).
* **Automatic B50 optimizations:** `inferzero` automatically enables 16-lane XMX prompt GEMMs with 2D block loads, XMX flash attention (`attn_fx`), copy-engine expert transfers, and unbuffered RAM-tier MoE streaming (`ARC_XBUF=1`).

## CLI Flags

### Backend Wrapper (`backend.py` / `run.sh`)

| Flag | Default | Description |
|---|---|---|
| `--addr` | `localhost:50051` | gRPC listen address (`host:port` or `unix:///path`) |

### `llama.cpp` Flag Translation

When switching an existing LocalAI `llama-cpp` model YAML to `backend: inferzero`, `backend.py` automatically translates common `llama.cpp` flags to `serverz` equivalents and safely ignores unsupported `llama.cpp`-only flags (logging a warning instead of failing):

| `llama.cpp` / LocalAI Flag | `serverz` Equivalent |
|---|---|
| `--ctx-size N` | `--ctx N` |
| `--batch-size N` / `-b N` | `--chunk N` |
| `--parallel N` / `-np N` | `--slots N` |
| `--model-draft FILE` / `-md FILE` | `--mtp-model FILE` |
| `--draft-max N` | `--mtp-drafts N` |
| `--reasoning-budget N` | `--think-budget N` |
| `--split-mode layer\|row` / `-sm` | `--split layer\|tensor` |
| `--flash-attn off\|false\|0` / `flash_attention: off` | `ARC_ATTN_FX=0` |
| `low_vram: true` | `--budget 0` |

Unsupported `llama.cpp`-only flags (`--n-gpu-layers`/`-ngl`, `--threads`/`-t`, `--cache-type-k`/`-v`, `--jinja`, `--mlock`, `--no-mmap`, `--cont-batching`, `--swa-full`, etc.) are ignored with a warning.

### `serverz` Flags (pass via `INFERZERO_EXTRA_ARGS`)

> Note: `-m`, `--host`, `--port`, `--alias`, `--no-webui`, `-c`/`--ctx`, `--mmproj`, and `--mtp-model` (when `draft_model` is set in LocalAI) are managed automatically by `backend.py` from LocalAI's `LoadModel` request.

#### Core & Context
| Flag | Description |
|---|---|
| `-m, --model FILE` | Model GGUF path (or `none` for speech-to-text only); auto-detects adjacent `mmproj-*` and `mtp-*` files |
| `--host H`, `--port P` | Listen address (default `127.0.0.1:8090`) |
| `--alias NAME` | Model ID exposed in the API (default: file name) |
| `-c, --ctx N\|auto` | Context size in tokens (default `40960`; `auto` picks the largest that fits GPU memory) |
| `--chunk N` | Prompt tokens per step (default `4096`, auto-tuned per model/GPU) |
| `--slots N` | Concurrent conversation slots (`1..8`, default `1`) with batched token generation |
| `--list-models` | List discoverable models as JSON with their auto context (`--speech-reserve BYTES` optional) |
| `--kernels DIR` | Custom kernel directory (default `zero/kernels`) |
| `--webui DIR` | Custom web UI directory (default `webui`) |

#### Speculative Decoding
| Flag | Description |
|---|---|
| `--mtp` | Enable speculative decoding with the model's MTP block or Gemma assistant drafter |
| `--mtp-model FILE` | Separate MTP head / drafter GGUF (implies `--mtp`) |
| `--mtp-drafts N` | Draft tokens per step (Qwen `2..7`, auto-tuned per model/GPU; Gemma 4 is always `3`) |
| `--copy-draft` | With `--mtp`, draft repeated spans from earlier in the conversation |
| `--dflash DIR` | Speculative decoding with a DFlash2 block drafter (`7` drafts/step) |
| `--no-dflash` | Disable DFlash2 drafter (use MTP block only) |
| `--dspark FILE` | Inkling 2 DSpark drafter GGUF (`3` drafts/step) |
| `--draft auto\|mtp\|dflash` | Choose drafter mode when both MTP and DFlash2 are available (default `auto`) |

#### Multi-GPU & NPU
| Flag | Description |
|---|---|
| `--gpus N` | Split model across `N` GPUs (default `1`; Qwen3.5/3.6/3.8, 35B-A3B, Flash Next, DeepSeek-V4.1) |
| `--split tensor\|layer` | Multi-GPU split strategy: `tensor` (default) or `layer` |
| `--tensor-split a,b,..` | Per-GPU layer proportions when using `--split layer` |
| `--npu on\|off\|force` | Offload part of prompt chunks to Intel AI Boost NPU (default `off`, or `ARC_NPU=1`) |

#### Vision & Reasoning
| Flag | Description |
|---|---|
| `--mmproj FILE` | Image projector GGUF (auto-detected next to model by default) |
| `--no-mmproj` | Disable image projector |
| `--image-min-tokens N` | Minimum tokens per image (Qwen default `256`, Gemma 4 12B default `1120`) |
| `--image-max-tokens N` | Maximum tokens per image (Qwen default `2048`, Gemma 4 12B default `1120`) |
| `--think-budget N` | Default reasoning token budget (requests can override) |
| `--preserve-thinking` | Keep reasoning from earlier turns in chat history (Qwen3.6) |

#### Memory, Precision & MoE Streaming
| Flag | Description |
|---|---|
| `--budget GB` | Keep decoded weights resident when model + decoded copy fit in `GB` (default `9`) |
| `--fit auto\|speed\|context\|weights` | Memory trade-off priority for `--ctx auto` (default `auto`) |
| `--expert-cache-gb N` | MoE GPU expert cache size in GiB (default: automatic) |
| `--expert-cache-pct P` | MoE GPU expert cache as a percentage of all experts |
| `--driver-reserve-gb N` | GPU memory reserved for the driver in GiB (default `0.5`; `ARC_DRIVER_RESERVE_GB`) |
| `--expert-ram-gb N` | RAM cache size in GiB for SSD-streamed MoE experts |
| `--pack FILE.gguf` | Pre-pack a MoE model's non-expert + expert files under `~/.inferzero/zero/models` |
| `--no-stream` | Keep all MoE experts on GPU (disable SSD streaming) |
| `--fast` | Qwen3.8 Flash Next fast mode (~1.7x prompt speed, single int8 pass; default is `--precise`) |
| `--attn-f32` | Use f32 attention (testing) |
| `--act256` | One activation scale per 256 values in prompt GEMMs instead of 32 |

#### Caching & Model Switching
| Flag | Description |
|---|---|
| `--session-cache-gb N` | Disk space in GiB for saved conversation states (default `0` = off) |
| `--session-dir DIR` | Directory for saved sessions (default `~/.inferzero/zero/sessions`) |
| `--prefix-cache-gb N` | Disk space in GiB for saved system prompt prefixes (default `8`, `0` = unlimited) |
| `--no-prefix-cache` | Disable on-disk system prompt prefix cache |
| `--no-swap` | Prevent API requests from dynamically swapping the loaded model |

#### Speech-to-Text
| Flag | Description |
|---|---|
| `--whisper auto\|DIR\|off` | Enable Whisper for `/v1/audio/transcriptions` and `/translations` (default `off`) |
| `--whisper-device gpu\|npu` | Run Whisper encoder on `gpu` (default) or `npu` |
| `--whisper-max-minutes N` | Maximum audio upload length in minutes (default `180`) |
| `--asr auto\|FILE\|off` | Enable Qwen3-ASR speech-to-text model |
| `--asr-slots N` | Parallel Qwen3-ASR decode slots (`1..4`, default `1`) |

#### Logging & Security
| Flag | Description |
|---|---|
| `--log-verbosity N, -lv N` | Log level: `0` errors, `1` warnings, `2` info (default), `3` debug (`ARC_LOG_LEVEL`) |
| `--log-timestamps on\|off` | Prefix log lines with timestamps (default `on`) |
| `--log-colors auto\|on\|off` | ANSI color output in logs |
| `--log-dir D` | Log directory (default `~/.inferzero/logs`; `ARC_LOG_DIR`) |
| `--log-file F` | Also write logs to file `F` |
| `--log-disable` | Disable logging completely |
| `--no-webui` | API-only mode (`/v1/*`, `/health`, `/props`; disables web UI & tools; `INFERZERO_NO_WEBUI=1`) |
| `--no-web-tools` | Disable `/v1/tools/web_search` and `/v1/tools/web_fetch` |
| `--no-terminal` | Disable `/v1/tools/run_command` |
| `--trust-local-proxy` | Trust `X-Forwarded-For` / `Forwarded` headers from `127.0.0.1` / `::1` |

## Runtime Requirements

- x86-64 Linux host with an Intel GPU (`--device /dev/dri` passed through in Docker)
- **OCI image (`ghcr.io/firstof9/inferzero-backend:main`):** Self-contained — Intel Level Zero (`libze_loader.so.1`, `libze_intel_gpu.so.1`) and OpenCL (`libOpenCL.so.1`, `libigdrcl.so`, IGC) runtime libraries are already bundled in `/lib` and configured automatically by `run.sh`.
- **Local development (outside the OCI image):** Requires Intel Level Zero (`libze_loader.so.1`) and OpenCL (`libOpenCL.so.1`) compute runtime installed on the host.
