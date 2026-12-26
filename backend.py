#!/usr/bin/env python3
"""LocalAI gRPC backend wrapper around inferzero's serverz HTTP server."""

from __future__ import annotations

import argparse
import base64
import json
import logging
import mimetypes
import os
import shlex
import signal
import socket
import subprocess
import sys
import threading
import time
from concurrent import futures
from pathlib import Path
from typing import Any, Iterator

import grpc
import httpx

import backend_pb2
import backend_pb2_grpc

logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("inferzero-backend")


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _resolve_model_file(name: str, model_dir: str) -> str:
    """Resolve a model-relative path (model, mmproj, draft) against LocalAI's models directory.

    LocalAI only accepts paths relative to its models directory in a model YAML and passes them
    through unchanged, while serverz resolves relative paths against its own working directory.
    """
    if not name or Path(name).is_absolute() or not model_dir:
        return name
    candidate = Path(model_dir) / name
    return str(candidate) if candidate.exists() else name


def _is_bundled(serverz_bin: str) -> bool:
    """True when serverz_bin is the serverz shipped inside this backend bundle."""
    try:
        bundle = Path(__file__).resolve().parent
        return Path(serverz_bin).resolve().is_relative_to(bundle)
    except (OSError, ValueError):
        return False


def _find_serverz() -> str:
    env_bin = os.environ.get("INFERZERO_BIN")
    if env_bin and Path(env_bin).is_file():
        return env_bin
    here = Path(__file__).resolve().parent
    for candidate in (
        here / "bin" / "serverz",
        here / "serverz",
        Path("/usr/local/bin/serverz"),
    ):
        if candidate.is_file():
            return str(candidate)
    return "serverz"


class InferZeroBackend(backend_pb2_grpc.BackendServicer):
    """Thin LocalAI gRPC backend that manages an inferzero `serverz` subprocess."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[bytes] | None = None
        self._base_url: str | None = None
        self._model_alias: str = "inferzero"
        self._client = httpx.Client(timeout=httpx.Timeout(connect=10.0, read=600.0, write=60.0, pool=10.0))

    # ------------------------------------------------------------------
    # Subprocess lifecycle
    # ------------------------------------------------------------------

    def _stop_server_locked(self) -> None:
        if self._proc is None:
            return
        proc = self._proc
        self._proc = None
        self._base_url = None
        if proc.poll() is None:
            logger.info("Stopping serverz (pid=%s)", proc.pid)
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                logger.warning("serverz did not exit in time; killing pid=%s", proc.pid)
                proc.kill()
                proc.wait(timeout=5)

    def shutdown(self) -> None:
        with self._lock:
            self._stop_server_locked()
        self._client.close()

    def _wait_for_ready(self, base_url: str, proc: subprocess.Popen[bytes], timeout_s: float = 300.0) -> None:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(f"serverz exited prematurely with code {proc.returncode}")
            for path in ("/health", "/v1/models"):
                try:
                    resp = self._client.get(f"{base_url}{path}", timeout=2.0)
                    if resp.status_code == 200:
                        return
                except httpx.HTTPError:
                    pass
            time.sleep(0.5)
        raise TimeoutError(f"Timed out waiting for serverz at {base_url} after {timeout_s}s")

    # ------------------------------------------------------------------
    # gRPC RPCs
    # ------------------------------------------------------------------

    def Health(self, request: backend_pb2.HealthMessage, context: grpc.ServicerContext) -> backend_pb2.Reply:
        return backend_pb2.Reply(message=b"OK")

    def Status(self, request: backend_pb2.HealthMessage, context: grpc.ServicerContext) -> backend_pb2.StatusResponse:
        if self._proc is None or self._base_url is None:
            return backend_pb2.StatusResponse(state=backend_pb2.StatusResponse.UNINITIALIZED)
        if self._proc.poll() is not None:
            return backend_pb2.StatusResponse(state=backend_pb2.StatusResponse.ERROR)
        return backend_pb2.StatusResponse(state=backend_pb2.StatusResponse.READY)

    def Free(self, request: backend_pb2.HealthMessage, context: grpc.ServicerContext) -> backend_pb2.Result:
        with self._lock:
            self._stop_server_locked()
        return backend_pb2.Result(message="Model unloaded", success=True)

    # llama.cpp -> serverz flag translation table
    _LLAMA_TO_SERVERZ_VALUE: dict[str, str] = {
        "--ctx-size": "--ctx",
        "--batch-size": "--chunk",
        "-b": "--chunk",
        "--parallel": "--slots",
        "-np": "--slots",
        "--model-draft": "--mtp-model",
        "-md": "--mtp-model",
        "--draft-max": "--mtp-drafts",
        "--reasoning-budget": "--think-budget",
    }

    # llama.cpp-only flags to drop safely with a warning (value-taking vs boolean)
    _LLAMA_IGNORE_WITH_VALUE: set[str] = {
        "--n-gpu-layers", "-ngl", "--threads", "-t", "--threads-batch", "-tb",
        "--ubatch-size", "-ub", "--cache-type-k", "-ctk", "--cache-type-v", "-ctv",
        "--rope-scaling", "--rope-freq-base", "--rope-freq-scale",
        "--main-gpu", "-mg", "--chat-template", "--chat-template-file",
        "--flash-attn", "-fa", "--reasoning-format", "--slot-save-path",
    }
    _LLAMA_IGNORE_BOOL: set[str] = {
        "--jinja", "--mlock", "--no-mmap", "--mmap", "--cont-batching", "-cb",
        "--no-cont-batching", "--metrics", "--swa-full", "--no-kv-offload", "-nkvo",
        "--kv-unified", "--no-warmup", "--embeddings", "--embedding", "--reranking",
    }

    @classmethod
    def _translate_options(cls, raw_tokens: list[str], env: dict[str, str]) -> list[str]:
        """Translate common llama.cpp CLI flags to serverz equivalents and drop unsupported ones."""
        out: list[str] = []
        i = 0
        while i < len(raw_tokens):
            tok = raw_tokens[i]
            # Normalize --flag=value into (--flag, value)
            if tok.startswith("-") and "=" in tok:
                k, v = tok.split("=", 1)
                raw_tokens = raw_tokens[:i] + [k, v] + raw_tokens[i + 1 :]
                tok = k

            if tok in cls._LLAMA_TO_SERVERZ_VALUE:
                mapped = cls._LLAMA_TO_SERVERZ_VALUE[tok]
                if i + 1 < len(raw_tokens):
                    out.extend([mapped, raw_tokens[i + 1]])
                    logger.info("Translated llama.cpp flag %s -> %s %s", tok, mapped, raw_tokens[i + 1])
                    i += 2
                    continue
                i += 1
                continue

            if tok in ("--split-mode", "-sm") and i + 1 < len(raw_tokens):
                mode = raw_tokens[i + 1].lower()
                mapped_mode = "layer" if mode == "layer" else "tensor"
                out.extend(["--split", mapped_mode])
                logger.info("Translated llama.cpp flag %s %s -> --split %s", tok, mode, mapped_mode)
                i += 2
                continue

            if tok in cls._LLAMA_IGNORE_WITH_VALUE:
                if tok in ("--flash-attn", "-fa") and i + 1 < len(raw_tokens):
                    val = raw_tokens[i + 1].lower()
                    if val in ("off", "false", "0", "disabled"):
                        env["ARC_ATTN_FX"] = "0"
                        logger.info("Translated %s %s -> ARC_ATTN_FX=0", tok, val)
                else:
                    logger.warning("Ignoring unsupported llama.cpp flag: %s", tok)
                i += 2 if (i + 1 < len(raw_tokens) and not raw_tokens[i + 1].startswith("-")) else 1
                continue

            if tok in cls._LLAMA_IGNORE_BOOL:
                logger.warning("Ignoring unsupported llama.cpp flag: %s", tok)
                i += 1
                continue

            out.append(tok)
            i += 1
        return out

    def LoadModel(self, request: backend_pb2.ModelOptions, context: grpc.ServicerContext) -> backend_pb2.Result:
        model_dir = getattr(request, "ModelPath", "")
        model_path = _resolve_model_file(request.ModelFile or request.Model, model_dir)
        if not model_path:
            return backend_pb2.Result(message="No model path provided in ModelOptions", success=False)

        serverz_bin = _find_serverz()
        port = _find_free_port()
        base_url = f"http://127.0.0.1:{port}"
        alias = Path(model_path).stem or "inferzero"

        # Merge per-model EnvVars onto the current environment
        env = os.environ.copy()
        if getattr(request, "EnvVars", None):
            env.update(request.EnvVars)

        cmd: list[str] = [
            serverz_bin,
            "-m",
            model_path,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--alias",
            alias,
            "--no-webui",
        ]

        # Only force explicit ContextSize when LocalAI didn't auto-guess it
        if request.ContextSize and request.ContextSize > 0 and not getattr(request, "AutoContextTarget", 0):
            cmd.extend(["--ctx", str(request.ContextSize)])
        elif getattr(request, "MaxModelLen", 0) > 0:
            cmd.extend(["--ctx", str(request.MaxModelLen)])
        else:
            cmd.extend(["--ctx", env.get("INFERZERO_CTX", "auto")])

        if request.NBatch and request.NBatch > 0 and not getattr(request, "BatchManaged", False):
            cmd.extend(["--chunk", str(request.NBatch)])

        if getattr(request, "LowVRAM", False):
            cmd.extend(["--budget", "0"])

        if getattr(request, "FlashAttention", ""):
            if request.FlashAttention.lower() in ("0", "false", "off", "disabled"):
                env["ARC_ATTN_FX"] = "0"

        if getattr(request, "TensorParallelSize", 0) > 1:
            cmd.extend(["--gpus", str(request.TensorParallelSize)])

        if getattr(request, "TensorSplit", ""):
            cmd.extend(["--tensor-split", request.TensorSplit])

        # Per-model LocalAI `options:` (supports "--mtp", "--fit speed", "fit:speed", and llama.cpp aliases)
        raw_opt_tokens: list[str] = []
        for opt in getattr(request, "Options", []) or []:
            opt = opt.strip()
            if not opt:
                continue
            if opt.startswith("-"):
                raw_opt_tokens.extend(shlex.split(opt))
            elif ":" in opt:
                k, v = opt.split(":", 1)
                flag = f"--{k.strip().lstrip('-')}"
                val = v.strip()
                if val.lower() in ("true", "1", ""):
                    raw_opt_tokens.append(flag)
                elif val.lower() not in ("false", "0"):
                    raw_opt_tokens.extend([flag, val])
            else:
                raw_opt_tokens.append(f"--{opt}")
        cmd.extend(self._translate_options(raw_opt_tokens, env))

        # Optional env-driven flags (e.g. INFERZERO_EXTRA_ARGS="--mtp --slots 2")
        extra_args = env.get("INFERZERO_EXTRA_ARGS", "").strip()
        if extra_args:
            cmd.extend(shlex.split(extra_args))

        if getattr(request, "MMProj", "") and "--mmproj" not in cmd:
            cmd.extend(["--mmproj", _resolve_model_file(request.MMProj, model_dir)])

        if getattr(request, "DraftModel", "") and "--mtp-model" not in cmd:
            cmd.extend(["--mtp-model", _resolve_model_file(request.DraftModel, model_dir)])

        # Point the bundled serverz at the bundled OpenCL kernels. A custom INFERZERO_BIN
        # uses its own kernels: forcing the bundled ones would mix kernel sources from a
        # different inferzero build into that binary.
        if "--kernels" not in cmd and _is_bundled(serverz_bin):
            bundled_kernels = Path(__file__).resolve().parent / "zero" / "kernels"
            if bundled_kernels.is_dir():
                cmd.extend(["--kernels", str(bundled_kernels)])

        logger.info("Starting serverz: %s", " ".join(cmd))

        with self._lock:
            self._stop_server_locked()
            try:
                proc = subprocess.Popen(cmd, env=env, stdout=sys.stdout, stderr=sys.stderr)
            except OSError as exc:
                return backend_pb2.Result(message=f"Failed to start serverz: {exc}", success=False)

            try:
                startup_timeout = float(env.get("INFERZERO_STARTUP_TIMEOUT", "300"))
                self._wait_for_ready(base_url, proc, timeout_s=startup_timeout)
            except Exception as exc:
                self._proc = proc
                self._stop_server_locked()
                return backend_pb2.Result(message=f"serverz failed to become ready: {exc}", success=False)

            self._proc = proc
            self._base_url = base_url
            self._model_alias = alias

        logger.info("serverz ready at %s (model=%s)", base_url, alias)
        return backend_pb2.Result(message="Model loaded successfully", success=True)

    # ------------------------------------------------------------------
    # Prediction helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _format_image_url(img: str) -> str:
        img = img.strip()
        if img.startswith(("data:", "http://", "https://")):
            return img
        if len(img) <= 4096 and "\n" not in img:
            try:
                p = Path(img)
                if p.is_file():
                    mime, _ = mimetypes.guess_type(str(p))
                    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
                    return f"data:{mime or 'image/png'};base64,{b64}"
            except OSError:
                pass
        # Assume raw base64 image data
        mime = "image/png"
        if img.startswith("/9j/"):
            mime = "image/jpeg"
        elif img.startswith("R0lGOD"):
            mime = "image/gif"
        elif img.startswith("UklGR"):
            mime = "image/webp"
        return f"data:{mime};base64,{img}"

    @staticmethod
    def _format_input_audio(audio: str) -> dict[str, str]:
        audio = audio.strip()
        if audio.startswith("data:") and ";base64," in audio:
            header, b64 = audio.split(";base64,", 1)
            fmt = header.split("/")[-1] if "/" in header else "wav"
            return {"data": b64, "format": fmt}
        if len(audio) <= 4096 and "\n" not in audio:
            try:
                p = Path(audio)
                if p.is_file():
                    fmt = p.suffix.lstrip(".").lower() or "wav"
                    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
                    return {"data": b64, "format": fmt}
            except OSError:
                pass
        return {"data": audio, "format": "wav"}

    def _build_payload(self, request: backend_pb2.PredictOptions, stream: bool) -> tuple[str, dict[str, Any]]:
        use_chat = len(request.Messages) > 0
        payload: dict[str, Any] = {
            "model": self._model_alias,
            "stream": stream,
        }

        if use_chat:
            messages = []
            for msg in request.Messages:
                entry: dict[str, Any] = {"role": msg.role, "content": msg.content}
                if msg.name:
                    entry["name"] = msg.name
                if msg.tool_call_id:
                    entry["tool_call_id"] = msg.tool_call_id
                if getattr(msg, "reasoning_content", ""):
                    entry["reasoning_content"] = msg.reasoning_content
                if msg.tool_calls:
                    try:
                        entry["tool_calls"] = json.loads(msg.tool_calls)
                    except json.JSONDecodeError:
                        pass
                messages.append(entry)

            # Attach multimodal images & audios to the last user message
            images = list(getattr(request, "Images", []) or [])
            audios = list(getattr(request, "Audios", []) or [])
            if images or audios:
                target_idx = next(
                    (i for i in range(len(messages) - 1, -1, -1) if messages[i].get("role") == "user"),
                    len(messages) - 1,
                )
                if target_idx >= 0:
                    existing = messages[target_idx].get("content") or ""
                    parts: list[dict[str, Any]] = []
                    if existing:
                        parts.append({"type": "text", "text": existing})
                    for img in images:
                        parts.append({"type": "image_url", "image_url": {"url": self._format_image_url(img)}})
                    for aud in audios:
                        parts.append({"type": "input_audio", "input_audio": self._format_input_audio(aud)})
                    messages[target_idx]["content"] = parts

            payload["messages"] = messages
            if getattr(request, "Tools", ""):
                try:
                    payload["tools"] = json.loads(request.Tools)
                except json.JSONDecodeError:
                    logger.warning("Ignoring invalid JSON in PredictOptions.Tools")
            if getattr(request, "ToolChoice", ""):
                try:
                    payload["tool_choice"] = json.loads(request.ToolChoice)
                except json.JSONDecodeError:
                    payload["tool_choice"] = request.ToolChoice
            if getattr(request, "Grammar", ""):
                g = request.Grammar.strip()
                if g.lower() == "json" or g == "{}":
                    payload["response_format"] = {"type": "json_object"}
                elif g.startswith("{"):
                    try:
                        schema = json.loads(g)
                        if isinstance(schema, dict):
                            payload["response_format"] = {
                                "type": "json_schema",
                                "json_schema": {"name": "response", "schema": schema},
                            }
                    except json.JSONDecodeError:
                        logger.warning("Ignoring non-JSON GBNF Grammar (serverz supports JSON Schema only)")
            endpoint = "/v1/chat/completions"
        else:
            payload["prompt"] = request.Prompt
            endpoint = "/v1/completions"

        if request.Tokens and request.Tokens > 0:
            payload["max_tokens"] = request.Tokens
        if request.Temperature > 0:
            payload["temperature"] = request.Temperature
        if request.TopP > 0:
            payload["top_p"] = request.TopP
        if request.TopK > 0:
            payload["top_k"] = request.TopK
        if getattr(request, "MinP", 0.0) > 0:
            payload["min_p"] = request.MinP
        if request.Penalty > 0:
            payload["repeat_penalty"] = request.Penalty
        if request.Repeat > 0:
            payload["repeat_last_n"] = request.Repeat
        if request.PresencePenalty != 0:
            payload["presence_penalty"] = request.PresencePenalty
        if request.FrequencyPenalty != 0:
            payload["frequency_penalty"] = request.FrequencyPenalty
        if getattr(request, "LogitBias", ""):
            try:
                payload["logit_bias"] = json.loads(request.LogitBias)
            except json.JSONDecodeError:
                logger.warning("Ignoring invalid JSON in PredictOptions.LogitBias")
        top_lp = getattr(request, "TopLogprobs", 0) or getattr(request, "Logprobs", 0)
        if top_lp > 0:
            payload["logprobs"] = True
            payload["top_logprobs"] = top_lp
        if request.Seed and request.Seed >= 0:
            payload["seed"] = request.Seed
        if request.StopPrompts:
            payload["stop"] = list(request.StopPrompts)

        return endpoint, payload

    @staticmethod
    def _parse_tool_call_deltas(raw_calls: list[dict[str, Any]] | None) -> list[backend_pb2.ToolCallDelta]:
        out: list[backend_pb2.ToolCallDelta] = []
        if not raw_calls:
            return out
        for i, tc in enumerate(raw_calls):
            fn = tc.get("function") or {}
            args = fn.get("arguments")
            if isinstance(args, (dict, list)):
                args = json.dumps(args)
            out.append(
                backend_pb2.ToolCallDelta(
                    index=int(tc.get("index", i)),
                    id=str(tc.get("id") or ""),
                    name=str(fn.get("name") or ""),
                    arguments=str(args or ""),
                )
            )
        return out

    def _make_request_client(self) -> httpx.Client:
        return httpx.Client(timeout=httpx.Timeout(connect=10.0, read=600.0, write=60.0, pool=10.0))

    def Predict(self, request: backend_pb2.PredictOptions, context: grpc.ServicerContext) -> backend_pb2.Reply:
        base_url = self._base_url
        if not base_url:
            context.abort(grpc.StatusCode.FAILED_PRECONDITION, "No model is loaded")

        endpoint, payload = self._build_payload(request, stream=False)
        logger.info(
            "Predict -> %s (messages=%d, prompt_len=%d, tools=%d, max_tokens=%s)",
            endpoint,
            len(request.Messages),
            len(request.Prompt),
            len(payload.get("tools") or []),
            payload.get("max_tokens"),
        )
        cancelled = threading.Event()
        req_client = self._make_request_client()

        def _on_cancel() -> None:
            if not context.is_active():
                cancelled.set()
                logger.info("Predict cancelled by client; closing serverz connection")
                req_client.close()

        context.add_callback(_on_cancel)
        try:
            resp = req_client.post(f"{base_url}{endpoint}", json=payload)
            if resp.status_code >= 400:
                logger.error("serverz %s returned %d: %s", endpoint, resp.status_code, resp.text)
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:
            if cancelled.is_set() or not context.is_active():
                logger.info("Predict aborted cleanly on client disconnect")
                return backend_pb2.Reply()
            logger.exception("Predict failed")
            context.abort(grpc.StatusCode.INTERNAL, f"inferzero request failed: {exc}")
        finally:
            req_client.close()

        text = ""
        reasoning = ""
        tool_calls: list[backend_pb2.ToolCallDelta] = []
        logprobs_bytes = b""
        choices = data.get("choices") or []
        if choices:
            first = choices[0]
            if "message" in first and first["message"]:
                text = first["message"].get("content") or ""
                reasoning = first["message"].get("reasoning_content") or ""
                tool_calls = self._parse_tool_call_deltas(first["message"].get("tool_calls"))
            else:
                text = first.get("text") or ""
            if first.get("logprobs"):
                logprobs_bytes = json.dumps(first["logprobs"]).encode("utf-8")

        usage = data.get("usage") or {}
        timings = data.get("timings") or {}
        cached_tokens = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
        chat_deltas = []
        if text or reasoning or tool_calls:
            chat_deltas.append(
                backend_pb2.ChatDelta(content=text, reasoning_content=reasoning, tool_calls=tool_calls)
            )
        return backend_pb2.Reply(
            message=text.encode("utf-8"),
            tokens=int(usage.get("completion_tokens") or 0),
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            timing_prompt_processing=float(timings.get("prompt_ms") or 0.0) / 1000.0,
            timing_token_generation=float(timings.get("predicted_ms") or 0.0) / 1000.0,
            cached_tokens=cached_tokens,
            logprobs=logprobs_bytes,
            chat_deltas=chat_deltas,
        )

    def PredictStream(
        self,
        request: backend_pb2.PredictOptions,
        context: grpc.ServicerContext,
    ) -> Iterator[backend_pb2.Reply]:
        base_url = self._base_url
        if not base_url:
            context.abort(grpc.StatusCode.FAILED_PRECONDITION, "No model is loaded")

        endpoint, payload = self._build_payload(request, stream=True)
        logger.info(
            "PredictStream -> %s (messages=%d, prompt_len=%d, tools=%d, max_tokens=%s)",
            endpoint,
            len(request.Messages),
            len(request.Prompt),
            len(payload.get("tools") or []),
            payload.get("max_tokens"),
        )
        cancelled = threading.Event()
        req_client = self._make_request_client()

        def _on_cancel() -> None:
            if not context.is_active():
                cancelled.set()
                logger.info("PredictStream cancelled by client; closing serverz connection")
                req_client.close()

        context.add_callback(_on_cancel)
        try:
            chunks_yielded = 0
            content_chars = 0
            reasoning_chars = 0
            tool_call_chunks = 0
            report_progress = bool(request.ReportTokenProgress)
            progress_tokens = 0
            with req_client.stream("POST", f"{base_url}{endpoint}", json=payload) as resp:
                if resp.status_code >= 400:
                    body = resp.read().decode("utf-8", errors="replace")
                    logger.error("serverz %s returned %d: %s", endpoint, resp.status_code, body)
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if cancelled.is_set() or not context.is_active():
                        logger.info("PredictStream interrupted by client")
                        break
                    if not line or not line.startswith("data:"):
                        continue
                    raw = line[5:].strip()
                    if raw == "[DONE]":
                        break
                    try:
                        chunk = json.loads(raw)
                    except json.JSONDecodeError:
                        continue

                    choices = chunk.get("choices") or []
                    text = ""
                    reasoning = ""
                    tool_calls: list[backend_pb2.ToolCallDelta] = []
                    logprobs_bytes = b""
                    if choices:
                        first = choices[0]
                        delta = first.get("delta") or {}
                        text = delta.get("content") or first.get("text") or ""
                        reasoning = delta.get("reasoning_content") or ""
                        tool_calls = self._parse_tool_call_deltas(delta.get("tool_calls"))
                        if first.get("logprobs"):
                            logprobs_bytes = json.dumps(first["logprobs"]).encode("utf-8")

                    usage = chunk.get("usage") or {}
                    timings = chunk.get("timings") or {}
                    cached_tokens = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
                    if text or reasoning or tool_calls or logprobs_bytes or usage or timings:
                        chunks_yielded += 1
                        if chunks_yielded == 1:
                            logger.info(
                                "PredictStream first chunk (content=%r, reasoning=%r, tool_calls=%d)",
                                text[:40],
                                reasoning[:40],
                                len(tool_calls),
                            )
                        content_chars += len(text)
                        reasoning_chars += len(reasoning)
                        tool_call_chunks += len(tool_calls)
                        completion_tokens = int(usage.get("completion_tokens") or 0)
                        if report_progress and (text or reasoning or tool_calls):
                            progress_tokens += 1
                        chat_deltas = []
                        if text or reasoning or tool_calls:
                            chat_deltas.append(
                                backend_pb2.ChatDelta(
                                    content=text,
                                    reasoning_content=reasoning,
                                    tool_calls=tool_calls,
                                )
                            )
                        yield backend_pb2.Reply(
                            message=text.encode("utf-8"),
                            tokens=completion_tokens,
                            prompt_tokens=int(usage.get("prompt_tokens") or 0),
                            timing_prompt_processing=float(timings.get("prompt_ms") or 0.0) / 1000.0,
                            timing_token_generation=float(timings.get("predicted_ms") or 0.0) / 1000.0,
                            cached_tokens=cached_tokens,
                            logprobs=logprobs_bytes,
                            chat_deltas=chat_deltas,
                            progress_tokens=progress_tokens if (report_progress and not completion_tokens) else 0,
                        )
            logger.info(
                "PredictStream finished (chunks=%d, content_chars=%d, reasoning_chars=%d, tool_call_chunks=%d, cancelled=%s)",
                chunks_yielded,
                content_chars,
                reasoning_chars,
                tool_call_chunks,
                cancelled.is_set(),
            )
        except Exception as exc:
            if cancelled.is_set() or not context.is_active():
                logger.info("PredictStream aborted cleanly on client disconnect")
                return
            logger.exception("PredictStream failed")
            context.abort(grpc.StatusCode.INTERNAL, f"inferzero stream failed: {exc}")
        finally:
            req_client.close()

    def AudioTranscription(
        self,
        request: backend_pb2.TranscriptRequest,
        context: grpc.ServicerContext,
    ) -> backend_pb2.TranscriptResult:
        base_url = self._base_url
        if not base_url:
            context.abort(grpc.StatusCode.FAILED_PRECONDITION, "No model is loaded")

        audio_path = Path(request.dst)
        if not audio_path.is_file():
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, f"Audio file not found: {audio_path}")

        form_data: dict[str, Any] = {"model": self._model_alias}
        if request.language:
            form_data["language"] = request.language
        if request.prompt:
            form_data["prompt"] = request.prompt

        try:
            with audio_path.open("rb") as fh:
                resp = self._client.post(
                    f"{base_url}/v1/audio/transcriptions",
                    data=form_data,
                    files={"file": (audio_path.name, fh, "application/octet-stream")},
                )
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:
            logger.exception("AudioTranscription failed")
            context.abort(grpc.StatusCode.INTERNAL, f"inferzero transcription failed: {exc}")

        return backend_pb2.TranscriptResult(
            text=data.get("text") or "",
            language=data.get("language") or request.language or "",
        )


def serve(address: str) -> None:
    server = grpc.server(
        futures.ThreadPoolExecutor(max_workers=int(os.environ.get("GRPC_WORKERS", "10"))),
        options=[
            ("grpc.max_send_message_length", 50 * 1024 * 1024),
            ("grpc.max_receive_message_length", 50 * 1024 * 1024),
        ],
    )
    servicer = InferZeroBackend()
    backend_pb2_grpc.add_BackendServicer_to_server(servicer, server)
    server.add_insecure_port(address)
    server.start()
    logger.info("inferzero LocalAI gRPC backend listening on %s", address)

    def _handle_signal(signum: int, _frame: Any) -> None:
        logger.info("Received signal %s; shutting down", signum)
        servicer.shutdown()
        server.stop(grace=5)

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)
    server.wait_for_termination()


def main() -> None:
    parser = argparse.ArgumentParser(description="LocalAI gRPC backend for inferzero")
    parser.add_argument("--addr", default="localhost:50051", help="gRPC listen address (host:port or unix:///path)")
    args = parser.parse_args()
    serve(args.addr)


if __name__ == "__main__":
    main()
