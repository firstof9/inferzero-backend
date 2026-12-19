# LocalAI inferzero Backend (`cpp-native`)

A native C++20 LocalAI gRPC backend that embeds [inferzero](https://github.com/rizagp/inferzero)'s `Engine`, `Vocab`, and `Sampler` directly for fast GGUF inference on Intel integrated GPUs (Meteor Lake / Lunar Lake / Arrow Lake / Panther Lake) and discrete Intel Arc GPUs via Level Zero & OpenCL.

## How It Works

Unlike the `main` branch (which wraps `serverz` in Python over localhost HTTP), `cpp-native` compiles a single native C++20 gRPC binary (`bin/inferzero-grpc`) directly against `inferzero`'s headers:
- **Zero Python / HTTP overhead:** Direct token-by-token streaming via gRPC `ServerWriter<Reply>` with instant request cancellation.
- **Native chat templates & Tool Calling:** Uses `inferzero`'s `src/chat.h` (`render` / `render_qwen4` / `parse_tool_calls`) for Qwen3.5/3.6/3.8/4 and `ToolCallDelta` streaming.
- **Multimodal Vision & Audio:** Supports Qwen3-VL `mmproj` (`Images`), and Whisper `AudioTranscription` (`--whisper DIR` or loading a faster-whisper folder).
- **Multi-GPU & Speculative Decoding:** Supports tensor-parallel (`TpEngine`, `--gpus N`) and layer-split (`PpEngine`, `--gpus N --split layer --tensor-split a,b`), plus `--mtp`, `--mtp-drafts`, `--mtp-model`, `--dflash`, `--dspark`, and `--copy-draft`.
- **Prefix KV-cache reuse, Logprobs & Timing:** Reuses the KV cache across multi-turn conversations (`cached_tokens`), supports `LogitBias` & `Logprobs`/`TopLogprobs`, splits `<think>...</think>` into `ChatDelta.reasoning_content`, and reports prompt/generation timings.
- **Supported gRPC RPCs:** `Health`, `Status`, `LoadModel`, `Free`, `Predict`, `PredictStream`, `AudioTranscription`, `TokenizeString`, and `Detokenize`.

## Installing in LocalAI

Ensure your LocalAI container has access to the Intel GPU device (`--device /dev/dri`).

### Via CLI
```bash
local-ai backends install "ghcr.io/firstof9/inferzero-backend:cpp-native" inferzero-cpp
```

### Via REST API
```bash
curl -X POST http://localhost:8080/api/backends/install-external \
  -H "Content-Type: application/json" \
  -d '{
    "uri": "ghcr.io/firstof9/inferzero-backend:cpp-native",
    "name": "inferzero-cpp"
  }'
```

### Using the Backend in a Model Config

Reference `backend: inferzero-cpp` in your LocalAI model YAML:
```yaml
name: qwen3.5-4b
backend: inferzero-cpp
parameters:
  model: Qwen3.5-4B-UD-Q4_K_XL.gguf
template:
  use_tokenizer_template: true
options:
  - "--mtp"
```

To use a separate MTP / drafter GGUF (`--mtp-model`), set `draft_model:` in your model YAML (this automatically enables `--mtp` and resolves relative paths against your models directory or the model's folder):
```yaml
name: qwen3.8-flash-next
backend: inferzero-cpp
parameters:
  model: Qwen3.8-Flash-Next.gguf
draft_model: mtp-Qwen3.8-Flash-Next-Q4_0.gguf
template:
  use_tokenizer_template: true
```

## Supported `ModelOptions` & Flags

| LocalAI Field / Env Var | Description |
|---|---|
| `parameters.model` / `ModelFile` | Path to the GGUF model file |
| `context_size` / `max_model_len` (`INFERZERO_CTX`) | Context window in tokens (default `32768` when auto-managed/unset) |
| `batch` (`NBatch`) | Prompt chunk size (`eo.chunk`, auto when unset/managed) |
| `draft_model` (`DraftModel`) | Separate MTP/drafter GGUF (`--mtp-model`, implies `--mtp`) |
| `low_vram` (`LowVRAM`) | Disables resident decoded W8 weight copies (`--budget 0`) to save VRAM |
| `flash_attention` (`FlashAttention`) | Set to `off`/`false`/`0` to disable XMX flash attention (`ARC_ATTN_FX=0`) |
| `env` (`EnvVars`) | Per-model environment variables (e.g. `ARC_NO_XMX=1`, `INFERZERO_EXTRA_ARGS`) |
| `options` / `INFERZERO_EXTRA_ARGS` | Extra flags passed to `EngineOptions` (see below) |

### Supported `options` / `INFERZERO_EXTRA_ARGS` Flags

| Flag | Description |
|---|---|
| `--mtp` | Enable speculative decoding with the model's MTP block or Gemma drafter |
| `--mtp-drafts N` | Draft tokens per step |
| `--mtp-model FILE` | Separate MTP head / drafter GGUF (implies `--mtp`) |
| `--dflash DIR` | Enable DFlash2 block drafter (implies `--mtp`) |
| `--no-dflash` | Disable DFlash2 drafter |
| `--dspark FILE` | Enable Inkling 2 DSpark drafter |
| `--copy-draft` | Enable copy drafting from repeated context spans |
| `--fast` | Qwen3.8 Flash Next fast mode (`fn_precise = 0`) |
| `--attn-f32` | Use f32 attention scores instead of int8 |
| `--kernels DIR` | Override bundled `zero/kernels` directory |

## Runtime Requirements

- x86-64 Linux host with an Intel GPU (`--device /dev/dri` passed through in Docker)
- **OCI image (`ghcr.io/firstof9/inferzero-backend:cpp-native`):** Self-contained — bundles `bin/inferzero-grpc`, `zero/kernels/`, gRPC/protobuf shared libraries, and Intel Level Zero (`libze_loader.so.1`, `libze_intel_gpu.so.1`) + OpenCL (`libOpenCL.so.1`, `libigdrcl.so`, IGC 2.x) runtime libraries in `/lib`.
