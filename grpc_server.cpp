// Native C++20 LocalAI gRPC backend directly embedding inferzero's Engine.
#include "src/full_speed.h"
#include "zero/engine.h"
#include "src/tokenizer.h"
#include "src/chat.h"
#include "src/image.h"
#include "src/audio.h"
#include "src/whisper.h"
#include "zero/vision_qwen3vl.h"
#include "zero/whisper_engine.h"
#include "zero/mgpu/engine_tp.h"
#include "zero/mgpu/engine_pp.h"
#include "tools/sampler.h"

#include "backend.pb.h"
#include "backend.grpc.pb.h"

#include <grpcpp/grpcpp.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace fs = std::filesystem;

static std::unique_ptr<grpc::Server> g_server;

static void handle_signal(int) {
  if (g_server) {
    g_server->Shutdown();
  }
}

static fs::path executable_dir(const char* argv0) {
  std::error_code ec;
  fs::path p = fs::read_symlink("/proc/self/exe", ec);
  if (!ec && !p.empty()) return p.parent_path();
  if (argv0 && *argv0) return fs::absolute(argv0, ec).parent_path();
  return fs::current_path(ec);
}

static std::string build_prompt_from_request(const backend::PredictOptions& req,
                                             bool is_qwen4,
                                             Json& out_tools) {
  out_tools = Json::array();
  if (!req.tools().empty()) {
    Json parsed;
    if (Json::try_parse(req.tools(), parsed) && parsed.is_array()) {
      out_tools = std::move(parsed);
    }
  }
  if (req.messages_size() == 0) {
    return req.prompt();
  }

  Json messages = Json::array();
  for (const auto& m : req.messages()) {
    Json entry = Json::object();
    entry.set("role", m.role());
    entry.set("content", m.content());
    if (!m.name().empty()) entry.set("name", m.name());
    if (!m.tool_call_id().empty()) entry.set("tool_call_id", m.tool_call_id());
    if (!m.reasoning_content().empty()) entry.set("reasoning_content", m.reasoning_content());
    if (!m.tool_calls().empty()) {
      Json tc;
      if (Json::try_parse(m.tool_calls(), tc)) entry.set("tool_calls", std::move(tc));
    }
    messages.push(std::move(entry));
  }

  ChatOptions opt;
  opt.add_generation_prompt = true;
  opt.enable_thinking = true;
  if (is_qwen4) {
    return chat::render_qwen4(messages, out_tools, opt);
  }
  return chat::render(messages, out_tools, opt, false);
}

static std::string build_token_logprobs_json(const std::vector<float>& logits, int chosen_id,
                                             const Vocab& vocab, int top_k) {
  if (logits.empty() || top_k <= 0) return {};
  const size_t V = logits.size();
  float max_l = logits[0];
  for (size_t i = 1; i < V; ++i) {
    if (logits[i] > max_l) max_l = logits[i];
  }
  double sum_exp = 0.0;
  for (size_t i = 0; i < V; ++i) {
    sum_exp += std::exp(static_cast<double>(logits[i] - max_l));
  }
  const double log_z = static_cast<double>(max_l) + std::log(sum_exp);
  const double chosen_lp = (chosen_id >= 0 && static_cast<size_t>(chosen_id) < V)
                               ? (static_cast<double>(logits[chosen_id]) - log_z)
                               : 0.0;

  const size_t k = std::min(static_cast<size_t>(top_k), V);
  std::vector<std::pair<float, int>> top;
  top.reserve(V);
  for (size_t i = 0; i < V; ++i) top.emplace_back(logits[i], static_cast<int>(i));
  std::partial_sort(top.begin(), top.begin() + k, top.end(),
                    [](const auto& a, const auto& b) { return a.first > b.first; });

  Json top_arr = Json::array();
  for (size_t i = 0; i < k; ++i) {
    Json t = Json::object();
    t.set("token", vocab.piece(top[i].second));
    t.set("logprob", static_cast<double>(top[i].first) - log_z);
    top_arr.push(std::move(t));
  }
  Json item = Json::object();
  item.set("token", vocab.piece(chosen_id));
  item.set("logprob", chosen_lp);
  item.set("top_logprobs", std::move(top_arr));
  Json content = Json::array();
  content.push(std::move(item));
  Json root = Json::object();
  root.set("content", std::move(content));
  return root.dump();
}

class InferZeroService final : public backend::Backend::Service {
 public:
  explicit InferZeroService(fs::path exe_dir) : exe_dir_(std::move(exe_dir)) {}

  grpc::Status Health(grpc::ServerContext*, const backend::HealthMessage*,
                      backend::Reply* reply) override {
    reply->set_message("OK");
    return grpc::Status::OK;
  }

  grpc::Status Status(grpc::ServerContext*, const backend::HealthMessage*,
                      backend::StatusResponse* resp) override {
    std::lock_guard<std::mutex> lock(mu_);
    resp->set_state((engine_loaded() || whisper_transcriber_)
                        ? backend::StatusResponse::READY
                        : backend::StatusResponse::UNINITIALIZED);
    return grpc::Status::OK;
  }

  grpc::Status Free(grpc::ServerContext*, const backend::HealthMessage*,
                    backend::Result* result) override {
    std::lock_guard<std::mutex> lock(mu_);
    vision_.reset();
    whisper_transcriber_.reset();
    whisper_engine_.reset();
    whisper_model_.reset();
    tp_engine_.reset();
    pp_engine_.reset();
    engine_.reset();
    vocab_.reset();
    stop_ids_.clear();
    cached_ids_.clear();
    result->set_success(true);
    result->set_message("Model unloaded");
    return grpc::Status::OK;
  }

  grpc::Status LoadModel(grpc::ServerContext*, const backend::ModelOptions* req,
                         backend::Result* result) override {
    std::lock_guard<std::mutex> lock(mu_);

    std::string model_path = !req->modelfile().empty() ? req->modelfile() : req->model();
    if (!model_path.empty() && !fs::path(model_path).is_absolute() && !req->modelpath().empty()) {
      fs::path candidate = fs::path(req->modelpath()) / model_path;
      if (fs::exists(candidate)) model_path = candidate.string();
    }
    if (model_path.empty()) {
      result->set_success(false);
      result->set_message("No model path provided in ModelOptions");
      return grpc::Status::OK;
    }

    // Apply per-model EnvVars
    for (const auto& kv : req->envvars()) {
      setenv(kv.first.c_str(), kv.second.c_str(), 1);
    }

    EngineOptions eo;
    if (req->contextsize() > 0 && req->autocontexttarget() == 0) {
      eo.ctx = req->contextsize();
    } else if (req->maxmodellen() > 0) {
      eo.ctx = req->maxmodellen();
    } else if (const char* env_ctx = std::getenv("INFERZERO_CTX")) {
      try {
        int parsed = std::stoi(env_ctx);
        if (parsed > 0) eo.ctx = parsed;
      } catch (...) {
        eo.ctx = 32768;
      }
    } else {
      eo.ctx = 32768;
    }

    if (req->nbatch() > 0 && !req->batchmanaged()) {
      eo.chunk = req->nbatch();
    }

    if (req->lowvram()) {
      eo.w8_budget_gb = 0.0;
      eo.w8_budget_set = true;
    }

    if (!req->flashattention().empty()) {
      const std::string& fa = req->flashattention();
      if (fa == "0" || fa == "false" || fa == "off" || fa == "disabled") {
        setenv("ARC_ATTN_FX", "0", 1);
      }
    }

    if (!req->draftmodel().empty()) {
      std::string draft_path = req->draftmodel();
      if (!fs::path(draft_path).is_absolute()) {
        if (!req->modelpath().empty() && fs::exists(fs::path(req->modelpath()) / draft_path)) {
          draft_path = (fs::path(req->modelpath()) / draft_path).string();
        } else if (fs::exists(fs::path(model_path).parent_path() / draft_path)) {
          draft_path = (fs::path(model_path).parent_path() / draft_path).string();
        }
      }
      eo.mtp = true;
      eo.mtp_model = draft_path;
    }

    // Locate bundled OpenCL kernels relative to binary
    fs::path bundled_kernels = exe_dir_.parent_path() / "zero" / "kernels";
    if (fs::is_directory(bundled_kernels)) {
      eo.kernel_dir = bundled_kernels.string();
    }

    // Parse per-model options (e.g. "--mtp", "--mtp-drafts 4", "--dflash /path", "--fast")
    std::vector<std::string> opt_tokens;
    for (const auto& opt : req->options()) {
      std::istringstream iss(opt);
      std::string tok;
      while (iss >> tok) opt_tokens.push_back(tok);
    }
    if (const char* extra = std::getenv("INFERZERO_EXTRA_ARGS")) {
      std::istringstream iss(extra);
      std::string tok;
      while (iss >> tok) opt_tokens.push_back(tok);
    }
    std::string mmproj_path = req->mmproj();
    std::string whisper_dir;
    bool no_mmproj = false;
    int n_gpus = req->tensorparallelsize() > 1 ? req->tensorparallelsize() : 1;
    std::string split_mode = "tensor";
    std::string tensor_split_str = req->tensorsplit();

    for (size_t i = 0; i < opt_tokens.size(); ++i) {
      const std::string& a = opt_tokens[i];
      auto next_val = [&]() -> std::string {
        return (i + 1 < opt_tokens.size()) ? opt_tokens[++i] : "";
      };
      if (a == "--mtp" || a == "mtp") eo.mtp = true;
      else if (a == "--ctx-size" || a == "--ctx" || a == "-c") { int v = std::atoi(next_val().c_str()); if (v > 0) eo.ctx = v; }
      else if (a == "--batch-size" || a == "-b" || a == "--chunk") { int v = std::atoi(next_val().c_str()); if (v > 0) eo.chunk = v; }
      else if (a == "--slots" || a == "--parallel" || a == "-np") { int v = std::atoi(next_val().c_str()); if (v >= 1 && v <= 8) eo.slots = v; }
      else if (a == "--gpus") { int v = std::atoi(next_val().c_str()); if (v >= 1) n_gpus = v; }
      else if (a == "--split" || a == "--split-mode" || a == "-sm") {
        std::string m = next_val();
        split_mode = (m == "layer") ? "layer" : "tensor";
      }
      else if (a == "--tensor-split") { tensor_split_str = next_val(); }
      else if (a == "--mtp-drafts" || a == "--draft-max") { int v = std::atoi(next_val().c_str()); if (v > 0) eo.mtp_drafts = v; }
      else if (a == "--mtp-model" || a == "--model-draft" || a == "-md") { eo.mtp_model = next_val(); eo.mtp = true; }
      else if (a == "--mmproj") { mmproj_path = next_val(); }
      else if (a == "--no-mmproj") { no_mmproj = true; mmproj_path.clear(); }
      else if (a == "--whisper") { whisper_dir = next_val(); }
      else if (a == "--flash-attn" || a == "-fa") {
        std::string v = next_val();
        if (v == "off" || v == "false" || v == "0" || v == "disabled") setenv("ARC_ATTN_FX", "0", 1);
      }
      else if (a == "--dflash") { eo.dflash = next_val(); eo.mtp = true; }
      else if (a == "--no-dflash") eo.dflash.clear();
      else if (a == "--dspark") eo.dspark = next_val();
      else if (a == "--copy-draft") eo.copy_draft = true;
      else if (a == "--fast" || a == "fast") eo.fn_precise = 0;
      else if (a == "--attn-f32") eo.attn_int8 = false;
      else if (a == "--no-stream") eo.stream_experts = false;
      else if (a == "--budget") { eo.w8_budget_gb = std::atof(next_val().c_str()); eo.w8_budget_set = true; }
      else if (a == "--expert-cache-gb") eo.expert_cache_gb = std::atof(next_val().c_str());
      else if (a == "--expert-cache-pct") eo.expert_cache_pct = std::atof(next_val().c_str());
      else if (a == "--expert-ram-gb") eo.expert_ram_gb = std::atof(next_val().c_str());
      else if (a == "--npu") {
        std::string v = next_val();
        if (v == "off" || v == "0") eo.npu = 0;
        else if (v == "on" || v == "1") eo.npu = 1;
        else if (v == "force" || v == "2") eo.npu = 2;
      }
      else if (a == "--kernels") { std::string k = next_val(); if (!k.empty()) eo.kernel_dir = k; }
    }

    std::vector<double> pp_shares;
    if (!tensor_split_str.empty()) {
      std::stringstream ss(tensor_split_str);
      std::string item;
      while (std::getline(ss, item, ',')) {
        if (!item.empty()) pp_shares.push_back(std::atof(item.c_str()));
      }
    }

    if (!no_mmproj && !mmproj_path.empty() && !fs::path(mmproj_path).is_absolute()) {
      if (!req->modelpath().empty() && fs::exists(fs::path(req->modelpath()) / mmproj_path)) {
        mmproj_path = (fs::path(req->modelpath()) / mmproj_path).string();
      } else if (fs::exists(fs::path(model_path).parent_path() / mmproj_path)) {
        mmproj_path = (fs::path(model_path).parent_path() / mmproj_path).string();
      }
    }

    std::fprintf(stderr, "[inferzero-grpc] Loading model: %s (ctx=%d, chunk=%d, gpus=%d, split=%s, slots=%d, mtp=%d)\n",
                 model_path.c_str(), eo.ctx, eo.chunk, n_gpus, split_mode.c_str(), eo.slots, eo.mtp ? 1 : 0);

    try {
      vision_.reset();
      whisper_transcriber_.reset();
      whisper_engine_.reset();
      whisper_model_.reset();
      tp_engine_.reset();
      pp_engine_.reset();
      engine_.reset();
      vocab_.reset();
      stop_ids_.clear();
      cached_ids_.clear();

      // If model_path itself is a faster-whisper directory, load Whisper only
      if (fs::is_directory(model_path) && fs::exists(fs::path(model_path) / "model.bin")) {
        whisper_dir = model_path;
      } else {
        GgufFile g(model_path);
        is_qwen4_ = (g.get_str("general.architecture") == "qwen4" ||
                     g.get_str("general.architecture") == "qwen4moe");
        vocab_ = std::make_unique<Vocab>(g);
        if (vocab_->eos >= 0) stop_ids_.insert(vocab_->eos);
        for (const char* tok : {"<|im_end|>", "<|endoftext|>", "<end_of_turn>"}) {
          int id = vocab_->token(tok);
          if (id >= 0) stop_ids_.insert(id);
        }

        if (n_gpus > 1 && split_mode == "layer") {
          eo.mtp = false;
          pp_engine_ = std::make_unique<PpEngine>(model_path, eo, n_gpus, pp_shares);
          loaded_ctx_ = eo.ctx;
        } else if (n_gpus > 1) {
          eo.mtp = false;
          tp_engine_ = std::make_unique<TpEngine>(model_path, eo, n_gpus);
          loaded_ctx_ = eo.ctx;
        } else {
          engine_ = std::make_unique<Engine>(model_path, eo);
          loaded_ctx_ = engine_->ctx;
          is_qwen4_ = engine_->hp.qwen4;
          if (engine_->has_mtp) {
            engine_->warm_up_once(vocab_->bos >= 0 ? vocab_->bos : 0, false);
          }

          if (!no_mmproj && !mmproj_path.empty() && fs::exists(mmproj_path)) {
            try {
              vision_ = std::make_unique<VisionQwen3VL>(mmproj_path, *engine_);
              std::fprintf(stderr, "[inferzero-grpc] Loaded Qwen3-VL vision projector: %s\n",
                           mmproj_path.c_str());
            } catch (const std::exception& ve) {
              std::fprintf(stderr, "[inferzero-grpc] Warning: could not load mmproj %s: %s\n",
                           mmproj_path.c_str(), ve.what());
            }
          }
        }
      }

      if (!whisper_dir.empty() && whisper_dir != "off" && fs::is_directory(whisper_dir)) {
        whisper_model_ = std::make_unique<whisper::Model>(whisper_dir);
        whisper_engine_ = std::make_unique<WhisperEngine>(*whisper_model_, eo.kernel_dir, 5, false);
        whisper_transcriber_ = std::make_unique<whisper::Transcriber>(*whisper_model_, *whisper_engine_);
        std::fprintf(stderr, "[inferzero-grpc] Loaded Whisper model from %s\n", whisper_dir.c_str());
      }
    } catch (const std::exception& e) {
      vision_.reset();
      whisper_transcriber_.reset();
      whisper_engine_.reset();
      whisper_model_.reset();
      tp_engine_.reset();
      pp_engine_.reset();
      engine_.reset();
      vocab_.reset();
      result->set_success(false);
      result->set_message(std::string("Failed to load model: ") + e.what());
      return grpc::Status::OK;
    }

    result->set_success(true);
    result->set_message("Model loaded successfully");
    return grpc::Status::OK;
  }

  grpc::Status Predict(grpc::ServerContext* ctx, const backend::PredictOptions* req,
                       backend::Reply* reply) override {
    std::string full_content;
    std::string full_reasoning;
    std::vector<chat::ToolCall> tool_calls;
    int prompt_tokens = 0;
    int gen_tokens = 0;
    int cached_tokens = 0;
    double prompt_s = 0.0;
    double gen_s = 0.0;

    auto status = run_generation(
        ctx, *req,
        [&](const std::string& content, const std::string& reasoning, const std::string&) {
          full_content += content;
          full_reasoning += reasoning;
          return true;
        },
        prompt_tokens, gen_tokens, cached_tokens, prompt_s, gen_s, tool_calls);

    if (!status.ok()) return status;

    reply->set_message(full_content);
    reply->set_tokens(gen_tokens);
    reply->set_prompt_tokens(prompt_tokens);
    reply->set_cached_tokens(cached_tokens);
    reply->set_timing_prompt_processing(prompt_s);
    reply->set_timing_token_generation(gen_s);
    if (!full_content.empty() || !full_reasoning.empty() || !tool_calls.empty()) {
      auto* delta = reply->add_chat_deltas();
      delta->set_content(full_content);
      delta->set_reasoning_content(full_reasoning);
      for (size_t i = 0; i < tool_calls.size(); ++i) {
        auto* tc = delta->add_tool_calls();
        tc->set_index(static_cast<int32_t>(i));
        tc->set_id("call_" + std::to_string(i));
        tc->set_name(tool_calls[i].name);
        tc->set_arguments(tool_calls[i].arguments.dump());
      }
    }
    return grpc::Status::OK;
  }

  grpc::Status PredictStream(grpc::ServerContext* ctx, const backend::PredictOptions* req,
                             grpc::ServerWriter<backend::Reply>* writer) override {
    std::vector<chat::ToolCall> tool_calls;
    int prompt_tokens = 0;
    int gen_tokens = 0;
    int cached_tokens = 0;
    double prompt_s = 0.0;
    double gen_s = 0.0;

    const bool report_progress = req->reporttokenprogress();
    int progress_tokens = 0;

    auto status = run_generation(
        ctx, *req,
        [&](const std::string& content, const std::string& reasoning, const std::string& lp_json) {
          if (report_progress) ++progress_tokens;
          if (content.empty() && reasoning.empty() && lp_json.empty()) {
            if (!report_progress) return true;
            backend::Reply progress_chunk;
            progress_chunk.set_progress_tokens(progress_tokens);
            progress_chunk.set_progress_only(true);
            return writer->Write(progress_chunk);
          }
          backend::Reply chunk;
          chunk.set_message(content);
          if (report_progress) chunk.set_progress_tokens(progress_tokens);
          if (!lp_json.empty()) chunk.set_logprobs(lp_json);
          if (!content.empty() || !reasoning.empty()) {
            auto* delta = chunk.add_chat_deltas();
            delta->set_content(content);
            delta->set_reasoning_content(reasoning);
          }
          return writer->Write(chunk);
        },
        prompt_tokens, gen_tokens, cached_tokens, prompt_s, gen_s, tool_calls);

    if (!status.ok()) return status;

    // Emit parsed tool calls + final usage & timing summary chunk
    backend::Reply final_chunk;
    final_chunk.set_tokens(gen_tokens);
    final_chunk.set_prompt_tokens(prompt_tokens);
    final_chunk.set_cached_tokens(cached_tokens);
    final_chunk.set_timing_prompt_processing(prompt_s);
    final_chunk.set_timing_token_generation(gen_s);
    if (!tool_calls.empty()) {
      auto* delta = final_chunk.add_chat_deltas();
      for (size_t i = 0; i < tool_calls.size(); ++i) {
        auto* tc = delta->add_tool_calls();
        tc->set_index(static_cast<int32_t>(i));
        tc->set_id("call_" + std::to_string(i));
        tc->set_name(tool_calls[i].name);
        tc->set_arguments(tool_calls[i].arguments.dump());
      }
    }
    writer->Write(final_chunk);
    return grpc::Status::OK;
  }

  grpc::Status AudioTranscription(grpc::ServerContext*, const backend::TranscriptRequest* req,
                                  backend::TranscriptResult* resp) override {
    std::lock_guard<std::mutex> lock(mu_);
    if (!whisper_transcriber_) {
      return grpc::Status(grpc::StatusCode::FAILED_PRECONDITION,
                          "No Whisper model is loaded (pass --whisper DIR or load a faster-whisper folder)");
    }
    try {
      auto pcm = audio::decode_16k_file(req->dst());
      whisper::Options wopt;
      if (!req->language().empty()) wopt.language = req->language();
      if (!req->prompt().empty()) wopt.initial_prompt = req->prompt();
      if (req->translate()) wopt.task = "translate";
      auto res = whisper_transcriber_->run(pcm, wopt);
      resp->set_text(res.text());
      resp->set_language(!res.segments.empty() ? res.segments[0].lang : wopt.language);
      resp->set_duration(static_cast<float>(res.duration > 0 ? res.duration : (static_cast<double>(pcm.size()) / 16000.0)));
      for (size_t i = 0; i < res.segments.size(); ++i) {
        auto* seg = resp->add_segments();
        seg->set_id(static_cast<int32_t>(i));
        seg->set_start(static_cast<int64_t>(res.segments[i].start * 1e9));
        seg->set_end(static_cast<int64_t>(res.segments[i].end * 1e9));
        seg->set_text(res.segments[i].text);
      }
    } catch (const std::exception& e) {
      return grpc::Status(grpc::StatusCode::INTERNAL,
                          std::string("Whisper transcription error: ") + e.what());
    }
    return grpc::Status::OK;
  }

  grpc::Status TokenizeString(grpc::ServerContext*, const backend::PredictOptions* req,
                              backend::TokenizationResponse* resp) override {
    std::lock_guard<std::mutex> lock(mu_);
    if (!vocab_) {
      return grpc::Status(grpc::StatusCode::FAILED_PRECONDITION, "No model is loaded");
    }
    auto ids = vocab_->encode(req->prompt());
    resp->set_length(static_cast<int32_t>(ids.size()));
    for (int id : ids) resp->add_tokens(id);
    return grpc::Status::OK;
  }

  grpc::Status Detokenize(grpc::ServerContext*, const backend::DetokenizeRequest* req,
                          backend::DetokenizeResponse* resp) override {
    std::lock_guard<std::mutex> lock(mu_);
    if (!vocab_) {
      return grpc::Status(grpc::StatusCode::FAILED_PRECONDITION, "No model is loaded");
    }
    std::vector<int> ids(req->tokens().begin(), req->tokens().end());
    resp->set_content(vocab_->decode(ids));
    return grpc::Status::OK;
  }

 private:
  bool engine_loaded() const { return engine_ || tp_engine_ || pp_engine_; }

  void engine_reset() {
    if (engine_) engine_->reset();
    else if (tp_engine_) tp_engine_->reset();
    else if (pp_engine_) pp_engine_->reset();
  }

  const std::vector<float>& engine_forward(const int* toks, int n) {
    if (engine_) return engine_->forward(toks, n);
    if (tp_engine_) return tp_engine_->forward(toks, n);
    return pp_engine_->forward(toks, n);
  }

  template <typename EmitFn>
  grpc::Status run_generation(grpc::ServerContext* ctx, const backend::PredictOptions& req,
                              EmitFn&& emit, int& out_prompt_tokens, int& out_gen_tokens,
                              int& out_cached_tokens, double& out_prompt_s, double& out_gen_s,
                              std::vector<chat::ToolCall>& out_tool_calls) {
    std::lock_guard<std::mutex> lock(mu_);
    if (!engine_loaded() || !vocab_) {
      return grpc::Status(grpc::StatusCode::FAILED_PRECONDITION, "No model is loaded");
    }

    Json tools_json;
    const std::string prompt = build_prompt_from_request(req, is_qwen4_, tools_json);
    std::vector<int> prompt_ids = vocab_->encode(prompt);
    if (vocab_->bos >= 0 && (prompt_ids.empty() || prompt_ids[0] != vocab_->bos)) {
      prompt_ids.insert(prompt_ids.begin(), vocab_->bos);
    }
    if (prompt_ids.empty()) {
      return grpc::Status(grpc::StatusCode::INVALID_ARGUMENT, "Empty prompt");
    }

    out_prompt_tokens = static_cast<int>(prompt_ids.size());
    out_gen_tokens = 0;
    out_cached_tokens = 0;
    out_prompt_s = 0.0;
    out_gen_s = 0.0;
    out_tool_calls.clear();

    SamplingParams sp;
    if (req.temperature() > 0.0f) sp.temperature = req.temperature();
    if (req.topp() > 0.0f) sp.top_p = req.topp();
    if (req.topk() > 0) sp.top_k = req.topk();
    if (req.minp() > 0.0f) sp.min_p = req.minp();
    if (req.penalty() > 0.0f) sp.repeat_penalty = req.penalty();
    if (req.repeat() > 0) sp.repeat_last_n = req.repeat();
    if (req.presencepenalty() != 0.0f) sp.presence_penalty = req.presencepenalty();
    if (req.frequencypenalty() != 0.0f) sp.frequency_penalty = req.frequencypenalty();
    if (req.seed() >= 0) {
      sp.has_seed = true;
      sp.seed = static_cast<uint64_t>(req.seed());
    }
    Sampler sampler(sp);

    // Optional LogitBias JSON map { "<token_id>": <bias> }
    std::unordered_map<int, float> logit_bias;
    if (!req.logitbias().empty()) {
      Json lb;
      if (Json::try_parse(req.logitbias(), lb) && lb.is_object()) {
        for (const auto& kv : lb.entries()) {
          try {
            int tid = std::stoi(kv.first);
            if (kv.second.is_number()) logit_bias[tid] = static_cast<float>(kv.second.as_number());
          } catch (...) {
          }
        }
      }
    }
    const int top_lp = req.toplogprobs() > 0 ? req.toplogprobs() : req.logprobs();

    auto sample_with_bias = [&](const std::vector<float>& raw, const std::vector<int>& rec,
                                std::string& lp_out) -> int {
      const std::vector<float>* src = &raw;
      std::vector<float> biased;
      if (!logit_bias.empty()) {
        biased = raw;
        for (const auto& kv : logit_bias) {
          if (kv.first >= 0 && static_cast<size_t>(kv.first) < biased.size()) {
            biased[kv.first] += kv.second;
          }
        }
        src = &biased;
      }
      int tok = sampler.sample(*src, rec);
      if (top_lp > 0) {
        lp_out = build_token_logprobs_json(*src, tok, *vocab_, top_lp);
      } else {
        lp_out.clear();
      }
      return tok;
    };

    const int max_tokens =
        req.tokens() > 0 ? req.tokens() : std::max(1, loaded_ctx_ - out_prompt_tokens);
    std::vector<std::string> stop_prompts(req.stopprompts().begin(), req.stopprompts().end());

    try {
      const auto t_prefill_start = std::chrono::steady_clock::now();

      // Encode any attached images via Qwen3-VL vision projector
      std::vector<std::vector<float>> img_embs;
      std::vector<const float*> media_rows;
      std::vector<int> media_rpos;
      bool has_images = false;
      if (vision_ && req.images_size() > 0) {
        const int vs = vocab_->token("<|vision_start|>");
        const int ve = vocab_->token("<|vision_end|>");
        const int pad = vocab_->token("<|image_pad|>");
        if (vs >= 0 && ve >= 0 && pad >= 0) {
          std::vector<int> img_prefix;
          int t_pos = 0;
          for (const auto& img_str : req.images()) {
            std::vector<uint8_t> bytes;
            std::error_code img_ec;
            if (img_str.rfind("data:", 0) == 0) {
              bytes = img::from_data_url(img_str);
            } else if (img_str.size() <= 4096 && fs::exists(img_str, img_ec) && !img_ec) {
              std::ifstream ifs(img_str, std::ios::binary);
              bytes.assign(std::istreambuf_iterator<char>(ifs), std::istreambuf_iterator<char>());
            } else {
              bytes = img::base64_decode(img_str);
            }
            ImageRGB rgb = img::decode(bytes);
            int n_tok = 0, gw = 0, gh = 0;
            img_embs.push_back(vision_->encode(rgb, n_tok, gw, gh));
            img_prefix.push_back(vs);
            media_rows.push_back(nullptr);
            media_rpos.insert(media_rpos.end(), {t_pos, t_pos, t_pos});
            ++t_pos;
            const float* base = img_embs.back().data();
            const int dim = vision_->n_out;
            for (int r = 0; r < gh; ++r) {
              for (int c = 0; c < gw; ++c) {
                int idx = r * gw + c;
                img_prefix.push_back(pad);
                media_rows.push_back(base + static_cast<size_t>(idx) * dim);
                media_rpos.insert(media_rpos.end(), {t_pos, t_pos + r, t_pos + c});
              }
            }
            t_pos += std::max(gw, gh);
            img_prefix.push_back(ve);
            media_rows.push_back(nullptr);
            media_rpos.insert(media_rpos.end(), {t_pos, t_pos, t_pos});
            ++t_pos;
          }
          // Prepend vision tokens after BOS (if any) and append text rpos
          size_t insert_at = (vocab_->bos >= 0 && !prompt_ids.empty() && prompt_ids[0] == vocab_->bos) ? 1 : 0;
          prompt_ids.insert(prompt_ids.begin() + insert_at, img_prefix.begin(), img_prefix.end());
          // Align media_rows and media_rpos to full prompt_ids
          std::vector<const float*> full_rows(prompt_ids.size(), nullptr);
          std::vector<int> full_rpos(prompt_ids.size() * 3, 0);
          for (size_t i = 0; i < insert_at; ++i) {
            full_rpos[3 * i] = full_rpos[3 * i + 1] = full_rpos[3 * i + 2] = static_cast<int>(i);
          }
          for (size_t i = 0; i < img_prefix.size(); ++i) {
            full_rows[insert_at + i] = media_rows[i];
            full_rpos[3 * (insert_at + i)] = media_rpos[3 * i] + static_cast<int>(insert_at);
            full_rpos[3 * (insert_at + i) + 1] = media_rpos[3 * i + 1] + static_cast<int>(insert_at);
            full_rpos[3 * (insert_at + i) + 2] = media_rpos[3 * i + 2] + static_cast<int>(insert_at);
          }
          int text_pos = t_pos + static_cast<int>(insert_at);
          for (size_t i = insert_at + img_prefix.size(); i < prompt_ids.size(); ++i, ++text_pos) {
            full_rpos[3 * i] = full_rpos[3 * i + 1] = full_rpos[3 * i + 2] = text_pos;
          }
          media_rows = std::move(full_rows);
          media_rpos = std::move(full_rpos);
          out_prompt_tokens = static_cast<int>(prompt_ids.size());
          has_images = true;
        }
      }

      // Exact-prefix KV cache reuse across multi-turn conversations (single-GPU text-only)
      const bool can_reuse =
          engine_ &&
          !has_images &&
          !cached_ids_.empty() &&
          engine_->pos == static_cast<int>(cached_ids_.size()) &&
          prompt_ids.size() > cached_ids_.size() &&
          std::equal(cached_ids_.begin(), cached_ids_.end(), prompt_ids.begin());

      const std::vector<float>* logits = nullptr;
      if (can_reuse) {
        out_cached_tokens = static_cast<int>(cached_ids_.size());
        const int suffix_len = static_cast<int>(prompt_ids.size() - cached_ids_.size());
        std::fprintf(stderr, "[inferzero-grpc] KV cache hit: %d cached, %d new prompt tokens\n",
                     out_cached_tokens, suffix_len);
        logits = &engine_forward(prompt_ids.data() + out_cached_tokens, suffix_len);
      } else {
        engine_reset();
        cached_ids_.clear();
        if (has_images && engine_) {
          engine_->set_media(prompt_ids.data(), prompt_ids.size(), &media_rows, &media_rpos);
        }
        logits = &engine_forward(prompt_ids.data(), static_cast<int>(prompt_ids.size()));
      }
      const auto t_gen_start = std::chrono::steady_clock::now();
      out_prompt_s = std::chrono::duration<double>(t_gen_start - t_prefill_start).count();

      std::vector<int> recent = prompt_ids;
      std::string acc_text;
      std::string acc_content;
      bool in_think = false;

      auto emit_token = [&](int tok, const std::string& lp_json) -> bool {
        if (stop_ids_.count(tok)) return false;
        recent.push_back(tok);
        out_gen_tokens++;

        std::string piece = vocab_->piece(tok);
        acc_text += piece;

        for (const auto& s : stop_prompts) {
          if (!s.empty() && acc_text.size() >= s.size() &&
              acc_text.compare(acc_text.size() - s.size(), s.size(), s) == 0) {
            return false;
          }
        }

        if (piece == "<think>") {
          in_think = true;
          return true;
        }
        if (piece == "</think>") {
          in_think = false;
          return true;
        }
        if (!in_think) acc_content += piece;
        if (!piece.empty() || !lp_json.empty()) {
          return in_think ? emit(std::string(), piece, lp_json) : emit(piece, std::string(), lp_json);
        }
        return true;
      };

      std::string lp_json;
      if (engine_ && engine_->has_mtp) {
        const size_t V = static_cast<size_t>(engine_->hp.n_vocab);
        int tok = sample_with_bias(*logits, recent, lp_json);
        while (out_gen_tokens < max_tokens) {
          if (ctx && ctx->IsCancelled()) break;
          if (!emit_token(tok, lp_json)) break;
          if (out_gen_tokens >= max_tokens) break;

          const std::vector<int> drafts = engine_->mtp_draft(tok, engine_->opt.mtp_drafts, &recent);
          const auto& lv = engine_->verify(tok, drafts);

          int acc = 0;
          std::vector<float> row0(lv.begin(), lv.begin() + V);
          int next = sample_with_bias(row0, recent, lp_json);
          bool stop = false;
          while (acc < static_cast<int>(drafts.size()) && next == drafts[acc]) {
            if (!emit_token(next, lp_json)) { stop = true; break; }
            ++acc;
            if (out_gen_tokens >= max_tokens) { stop = true; break; }
            std::vector<float> row(lv.begin() + acc * V, lv.begin() + (acc + 1) * V);
            next = sample_with_bias(row, recent, lp_json);
          }
          engine_->verify_done(acc);
          if (stop) break;
          tok = next;
        }
      } else {
        for (int step = 0; step < max_tokens; ++step) {
          if (ctx && ctx->IsCancelled()) break;
          int next_tok = sample_with_bias(*logits, recent, lp_json);
          if (!emit_token(next_tok, lp_json)) break;
          if (step + 1 < max_tokens) {
            logits = &engine_forward(&next_tok, 1);
          }
        }
      }

      if (tools_json.size() > 0 && !acc_content.empty()) {
        out_tool_calls = chat::parse_tool_calls(acc_content, tools_json);
      }

      out_gen_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_gen_start).count();

      if (engine_ && engine_->pos == static_cast<int>(recent.size())) {
        cached_ids_ = recent;
      } else {
        cached_ids_.clear();
      }
    } catch (const std::exception& e) {
      cached_ids_.clear();
      return grpc::Status(grpc::StatusCode::INTERNAL,
                          std::string("inferzero generation error: ") + e.what());
    }

    return grpc::Status::OK;
  }

  fs::path exe_dir_;
  std::mutex mu_;
  std::unique_ptr<Vocab> vocab_;
  std::unique_ptr<Engine> engine_;
  std::unique_ptr<TpEngine> tp_engine_;
  std::unique_ptr<PpEngine> pp_engine_;
  std::unique_ptr<VisionQwen3VL> vision_;
  std::unique_ptr<whisper::Model> whisper_model_;
  std::unique_ptr<WhisperEngine> whisper_engine_;
  std::unique_ptr<whisper::Transcriber> whisper_transcriber_;
  int loaded_ctx_ = 32768;
  bool is_qwen4_ = false;
  std::set<int> stop_ids_;
  std::vector<int> cached_ids_;
};

int main(int argc, char** argv) {
  std::string addr = "localhost:50051";
  for (int i = 1; i + 1 < argc; ++i) {
    if (std::string(argv[i]) == "--addr") {
      addr = argv[i + 1];
      ++i;
    }
  }

  std::signal(SIGINT, handle_signal);
  std::signal(SIGTERM, handle_signal);

  InferZeroService service(executable_dir(argc > 0 ? argv[0] : nullptr));

  grpc::ServerBuilder builder;
  builder.SetMaxReceiveMessageSize(50 * 1024 * 1024);
  builder.SetMaxSendMessageSize(50 * 1024 * 1024);
  builder.AddListeningPort(addr, grpc::InsecureServerCredentials());
  builder.RegisterService(&service);

  g_server = builder.BuildAndStart();
  if (!g_server) {
    std::fprintf(stderr, "[inferzero-grpc] Failed to bind gRPC server on %s\n", addr.c_str());
    return 1;
  }

  std::fprintf(stderr, "[inferzero-grpc] Listening on %s\n", addr.c_str());
  g_server->Wait();
  return 0;
}
