#include "ikv_state.hpp"
#include "ggml-backend.h"
#include "llama.h"

#include <unistd.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

std::string read_file_str(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot open file: " + path);
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

std::string resolve_repo_root() {
    char buf[4096];
    ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n > 0) {
        buf[n] = '\0';
        namespace fs = std::filesystem;
        fs::path exe_dir = fs::path(buf).parent_path();
        if (exe_dir.filename() == "ikv") {
            return exe_dir.parent_path().string();
        }
        return exe_dir.string();
    }
    return "..";
}

struct Engine {
    llama_model * model = nullptr;
    llama_context * ctx = nullptr;
    const llama_vocab * vocab = nullptr;
    int32_t n_vocab = 0;
    int32_t n_batch = 2048;

    Engine(const std::string & model_path, const std::string & backend_dir_override, uint32_t n_ctx = 16384) {
        llama_log_set([](ggml_log_level level, const char * text, void *) {
            if (level >= GGML_LOG_LEVEL_WARN) {
                std::fprintf(stderr, "%s", text);
            }
        }, nullptr);

        bool has_kfd = (access("/dev/kfd", R_OK | W_OK) == 0);
        std::string repo_root = resolve_repo_root();
        std::string backend_dir = backend_dir_override;
        if (backend_dir.empty()) {
            const char * env_b = std::getenv("IKV_BACKEND_DIR");
            if (env_b && *env_b) {
                backend_dir = env_b;
            } else {
                backend_dir = repo_root + (has_kfd ? "/llama.cpp-rocm" : "/llama.cpp");
            }
        }
        ggml_backend_load_all_from_path(backend_dir.c_str());
        llama_backend_init();

        ggml_backend_dev_t dev = ggml_backend_dev_by_name(has_kfd ? "ROCm0" : "Vulkan0");
        static ggml_backend_dev_t devs[2];
        devs[0] = dev;
        devs[1] = nullptr;

        static llama_model_tensor_buft_override ovr[2];
        ovr[0].pattern = "blk\\.[0-7]\\.ffn_.*_exps\\.";
        ovr[0].buft = ggml_backend_cpu_buffer_type();
        ovr[1].pattern = nullptr;
        ovr[1].buft = nullptr;

        auto mparams = llama_model_default_params();
        if (dev) mparams.devices = devs;
        mparams.n_gpu_layers = 99;
        mparams.tensor_buft_overrides = ovr;

        model = llama_model_load_from_file(model_path.c_str(), mparams);
        if (!model) throw std::runtime_error("Failed to load model: " + model_path);

        vocab = llama_model_get_vocab(model);
        n_vocab = llama_vocab_n_tokens(vocab);

        auto cparams = llama_context_default_params();
        cparams.n_ctx = n_ctx;
        cparams.n_batch = n_batch;
        cparams.n_ubatch = 512;
        cparams.n_seq_max = 1;
        cparams.n_threads = 8;
        cparams.n_threads_batch = 8;
        cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cparams.type_k = GGML_TYPE_Q8_0;
        cparams.type_v = GGML_TYPE_Q8_0;
        cparams.swa_full = false;

        ctx = llama_init_from_model(model, cparams);
        if (!ctx) throw std::runtime_error("Failed to create llama_context");
    }

    ~Engine() {
        if (ctx) llama_free(ctx);
        if (model) llama_model_free(model);
        llama_backend_free();
    }

    std::vector<llama_token> tokenize(const std::string & text, bool add_special) const {
        int32_t cap = static_cast<int32_t>(text.size()) + 16;
        std::vector<llama_token> toks(cap);
        int32_t n = llama_tokenize(vocab, text.data(), static_cast<int32_t>(text.size()), toks.data(), cap, add_special, true);
        if (n < 0) {
            toks.resize(-n);
            n = llama_tokenize(vocab, text.data(), static_cast<int32_t>(text.size()), toks.data(), -n, add_special, true);
        }
        if (n < 0) throw std::runtime_error("llama_tokenize failed");
        toks.resize(n);
        return toks;
    }

    std::string token_to_str(llama_token tok) const {
        char buf[256];
        int32_t n = llama_token_to_piece(vocab, tok, buf, sizeof(buf), 0, true);
        if (n < 0) return "";
        return std::string(buf, n);
    }

    void clear() {
        llama_memory_clear(llama_get_memory(ctx), true);
    }

    void decode_tokens(std::vector<llama_token> & toks) {
        size_t off = 0;
        while (off < toks.size()) {
            int32_t chunk = static_cast<int32_t>(std::min<size_t>(n_batch, toks.size() - off));
            llama_batch batch = llama_batch_get_one(toks.data() + off, chunk);
            if (llama_decode(ctx, batch) != 0) {
                throw std::runtime_error("llama_decode failed");
            }
            off += chunk;
        }
    }

    std::vector<uint8_t> get_seq_blob() {
        size_t sz = llama_state_seq_get_size(ctx, 0);
        std::vector<uint8_t> buf(sz);
        size_t got = llama_state_seq_get_data(ctx, buf.data(), buf.size(), 0);
        if (got == 0) throw std::runtime_error("llama_state_seq_get_data returned 0");
        buf.resize(got);
        return buf;
    }

    void set_seq_blob(const std::vector<uint8_t> & buf) {
        clear();
        size_t loaded = llama_state_seq_set_data(ctx, buf.data(), buf.size(), 0);
        if (loaded == 0) throw std::runtime_error("llama_state_seq_set_data failed");
    }

    std::vector<float> last_logits() {
        const float * p = llama_get_logits_ith(ctx, -1);
        if (!p) throw std::runtime_error("llama_get_logits_ith returned null");
        return std::vector<float>(p, p + n_vocab);
    }

    std::string generate_greedy(int max_tokens, llama_token first_tok = -1) {
        std::string out;
        llama_token cur = first_tok;
        for (int i = 0; i < max_tokens; ++i) {
            if (cur < 0) {
                const float * logits = llama_get_logits_ith(ctx, -1);
                cur = static_cast<llama_token>(std::max_element(logits, logits + n_vocab) - logits);
            }
            if (llama_vocab_is_eog(vocab, cur)) break;
            out += token_to_str(cur);
            llama_batch b = llama_batch_get_one(&cur, 1);
            if (llama_decode(ctx, b) != 0) break;
            cur = -1;
        }
        return out;
    }
};

struct KlResult {
    double kl = 0.0;
    int top1_ref = -1;
    int top1_test = -1;
    bool top1_match = false;
};

KlResult compute_kl(const std::vector<float> & logits_p, const std::vector<float> & logits_q) {
    auto log_softmax = [](const std::vector<float> & x) {
        float m = *std::max_element(x.begin(), x.end());
        double sum = 0.0;
        for (float v : x) sum += std::exp(static_cast<double>(v - m));
        double lse = m + std::log(sum);
        std::vector<double> out(x.size());
        for (size_t i = 0; i < x.size(); ++i) out[i] = static_cast<double>(x[i]) - lse;
        return out;
    };
    auto lp = log_softmax(logits_p);
    auto lq = log_softmax(logits_q);
    double kl = 0.0;
    for (size_t i = 0; i < lp.size(); ++i) {
        double p = std::exp(lp[i]);
        if (p > 1e-12) kl += p * (lp[i] - lq[i]);
    }
    int t1 = static_cast<int>(std::max_element(logits_p.begin(), logits_p.end()) - logits_p.begin());
    int t2 = static_cast<int>(std::max_element(logits_q.begin(), logits_q.end()) - logits_q.begin());
    return {kl, t1, t2, t1 == t2};
}

std::vector<llama_token> make_bos_sink_prefix(const Engine & eng, int len = 8) {
    llama_token bos = llama_vocab_bos(eng.vocab);
    if (bos < 0) bos = 0;
    auto pad = eng.tokenize("\n", false);
    llama_token fill = pad.empty() ? bos : pad[0];
    std::vector<llama_token> p(len, fill);
    p[0] = bos;
    return p;
}

ikv::Cartridge compile_file(Engine & eng, const std::string & src_path, double * out_ms = nullptr) {
    std::string text = read_file_str(src_path);
    ikv::Cartridge c;
    c.src_size = text.size();
    c.src_fnv1a = ikv::fnv1a_64(text);

    // Tokenize line-by-line or record line_to_tok offsets cleanly
    std::vector<llama_token> all_toks;
    size_t pos = 0;
    while (pos < text.size()) {
        size_t nl = text.find('\n', pos);
        size_t end = (nl == std::string::npos) ? text.size() : (nl + 1);
        c.line_to_tok.push_back(static_cast<uint32_t>(all_toks.size()));
        auto line_toks = eng.tokenize(text.substr(pos, end - pos), false);
        all_toks.insert(all_toks.end(), line_toks.begin(), line_toks.end());
        pos = end;
    }
    c.line_to_tok.push_back(static_cast<uint32_t>(all_toks.size()));
    c.tokens = all_toks;

    auto sink = make_bos_sink_prefix(eng, 8);
    std::vector<llama_token> prefill_toks = sink;
    prefill_toks.insert(prefill_toks.end(), all_toks.begin(), all_toks.end());

    eng.clear();
    auto t0 = Clock::now();
    eng.decode_tokens(prefill_toks);
    auto blob = eng.get_seq_blob();
    auto raw_state = ikv::parse_state(blob);
    c.state = ikv::strip_prefix(raw_state, static_cast<int32_t>(sink.size()));
    if (out_ms) *out_ms = ms_since(t0);
    return c;
}

int cmd_probe(Engine & eng) {
    auto toks = eng.tokenize("def hello(x):\n    return x * 2 + 1\n", true);
    eng.clear();
    eng.decode_tokens(toks);
    auto blob = eng.get_seq_blob();
    auto st = ikv::parse_state(blob);
    std::printf("Probe prefilled %zu tokens -> state blob %zu bytes\n", toks.size(), blob.size());
    std::printf("  base: n_layer=%u, cells=%u, k[0].row_bytes=%llu\n",
                st.base.n_layer, st.base.cell_count,
                st.base.k_layers.empty() ? 0ULL : (unsigned long long)st.base.k_layers[0].row_bytes);
    std::printf("  swa : n_layer=%u, cells=%u\n", st.swa.n_layer, st.swa.cell_count);
    std::printf("  recr: cells=%u, pos=%d, data_bytes=%zu\n",
                st.recr.cell_count,
                st.recr.meta.empty() ? -1 : st.recr.meta[0].pos,
                st.recr.data.size());

    auto reserialized = ikv::serialize_state(st);
    if (reserialized != blob) {
        throw std::runtime_error("Reserialized blob does not match original byte-for-byte!");
    }
    std::printf("  byte-for-byte reserialization: EXACT MATCH\n");

    auto probe_tok = eng.tokenize("\nprint(hello(", false);
    eng.decode_tokens(probe_tok);
    auto logits_ref = eng.last_logits();

    eng.set_seq_blob(reserialized);
    eng.decode_tokens(probe_tok);
    auto logits_re = eng.last_logits();

    auto kl = compute_kl(logits_ref, logits_re);
    std::printf("  round-trip KL = %.8f, top1_match = %s (%d vs %d)\n",
                kl.kl, kl.top1_match ? "YES" : "NO", kl.top1_ref, kl.top1_test);
    return kl.top1_match && kl.kl < 1e-5 ? 0 : 1;
}

int cmd_compile(Engine & eng, const std::string & src_path, const std::string & out_path) {
    double ms = 0;
    auto c = compile_file(eng, src_path, &ms);
    ikv::save_cartridge(out_path, c);
    std::ifstream f(out_path, std::ios::binary | std::ios::ate);
    size_t sz = f ? static_cast<size_t>(f.tellg()) : 0;
    std::printf("Compiled %s -> %s (%zu tokens, %zu lines, %.1f ms, %.2f MiB, %.2f KiB/tok)\n",
                src_path.c_str(), out_path.c_str(), c.tokens.size(),
                c.line_to_tok.empty() ? 0 : c.line_to_tok.size() - 1,
                ms, sz / (1024.0 * 1024.0),
                c.tokens.empty() ? 0.0 : (sz / 1024.0) / c.tokens.size());
    return 0;
}

int cmd_bench(Engine & eng, const std::vector<std::string> & files, const std::string & question,
              int slice_start_line, int slice_end_line) {
    std::vector<ikv::Cartridge> carts;
    for (const auto & fp : files) {
        double cms = 0;
        std::printf("Compiling %s...\n", fp.c_str());
        carts.push_back(compile_file(eng, fp, &cms));
        std::printf("  %zu tokens in %.1f ms (%.1f tok/s)\n",
                    carts.back().tokens.size(), cms, carts.back().tokens.size() * 1000.0 / cms);
    }

    // Build prefix & question tokens
    std::string prefix_str = "<|message_system|>You are a helpful coding assistant. Answer concisely based on the provided files.<|end_message|><|message_user|>";
    auto prefix_toks = eng.tokenize(prefix_str, true);
    std::string q_str = "\n\nQuestion: " + question + "<|end_message|><|message_model|><|content_thinking|><|end_message|><|message_model|>";
    auto q_toks = eng.tokenize(q_str, false);

    // 1. Baseline: raw prefill
    std::vector<llama_token> raw_toks = prefix_toks;
    if (slice_start_line > 0 && carts.size() == 1) {
        const auto & c = carts[0];
        uint32_t s = c.line_to_tok.at(std::min<size_t>(slice_start_line - 1, c.line_to_tok.size() - 1));
        uint32_t e = (slice_end_line > 0)
            ? c.line_to_tok.at(std::min<size_t>(slice_end_line, c.line_to_tok.size() - 1))
            : static_cast<uint32_t>(c.tokens.size());
        raw_toks.insert(raw_toks.end(), c.tokens.begin() + s, c.tokens.begin() + e);
    } else {
        for (const auto & c : carts) {
            raw_toks.insert(raw_toks.end(), c.tokens.begin(), c.tokens.end());
        }
    }
    raw_toks.insert(raw_toks.end(), q_toks.begin(), q_toks.end());

    eng.clear();
    auto t0 = Clock::now();
    eng.decode_tokens(raw_toks);
    double raw_ms = ms_since(t0);
    auto logits_raw = eng.last_logits();
    std::string raw_ans = eng.generate_greedy(48);

    // 2. Stitched .ikv
    auto ts0 = Clock::now();
    eng.clear();
    eng.decode_tokens(prefix_toks);
    auto state = ikv::parse_state(eng.get_seq_blob());

    std::vector<llama_token> tail_prefill;
    if (slice_start_line > 0 && carts.size() == 1) {
        const auto & c = carts[0];
        uint32_t s = c.line_to_tok.at(std::min<size_t>(slice_start_line - 1, c.line_to_tok.size() - 1));
        uint32_t e = (slice_end_line > 0)
            ? c.line_to_tok.at(std::min<size_t>(slice_end_line, c.line_to_tok.size() - 1))
            : static_cast<uint32_t>(c.tokens.size());
        if (slice_end_line <= 0 || e >= c.tokens.size()) {
            // EOF tail: 0 prefill for file!
            auto sliced = ikv::slice_eof(c.state, s);
            state = ikv::stitch(state, sliced);
        } else if (e - s > 1152) {
            // Hybrid mid-file slice: stitch [s .. e-1024), prefill trailing 1024 tokens
            uint32_t mid = e - 1024;
            auto base_part = ikv::slice_base_range(c.state, s, mid);
            int32_t p_len = static_cast<int32_t>(state.base.cell_count);
            state.base = ikv::concat_kv(state.base, base_part, p_len, 0);
            tail_prefill.insert(tail_prefill.end(), c.tokens.begin() + mid, c.tokens.begin() + e);
        } else {
            tail_prefill.insert(tail_prefill.end(), c.tokens.begin() + s, c.tokens.begin() + e);
        }
    } else {
        for (const auto & c : carts) {
            state = ikv::stitch(state, c.state);
        }
    }
    auto stitched_blob = ikv::serialize_state(state);
    eng.set_seq_blob(stitched_blob);
    std::vector<llama_token> rem = std::move(tail_prefill);
    rem.insert(rem.end(), q_toks.begin(), q_toks.end());
    eng.decode_tokens(rem);
    double stitch_ms = ms_since(ts0);
    auto logits_st = eng.last_logits();
    std::string st_ans = eng.generate_greedy(48);

    auto kl = compute_kl(logits_raw, logits_st);

    std::printf("\n================ BENCHMARK RESULTS ================\n");
    std::printf("Total prompt tokens : %zu (files=%zu, prefix=%zu, question=%zu)\n",
                raw_toks.size(), raw_toks.size() - prefix_toks.size() - q_toks.size(),
                prefix_toks.size(), q_toks.size());
    std::printf("Raw prefill TTFT    : %.1f ms\n", raw_ms);
    std::printf(".ikv stitch TTFT    : %.1f ms (%.2fx speedup!)\n", stitch_ms, raw_ms / stitch_ms);
    std::printf("Next-token KL       : %.6f (top-1 match: %s)\n", kl.kl, kl.top1_match ? "YES" : "NO");
    std::printf("\n[Raw answer]     : %s\n", raw_ans.c_str());
    std::printf("[Stitched answer]: %s\n", st_ans.c_str());
    return 0;
}

int cmd_query(Engine & eng, const std::vector<std::string> & ikv_paths, const std::string & prompt, int max_tokens) {
    auto t0 = Clock::now();
    std::string prefix_str = "<|message_system|>You are a helpful coding assistant.<|end_message|><|message_user|>";
    auto prefix_toks = eng.tokenize(prefix_str, true);
    eng.clear();
    eng.decode_tokens(prefix_toks);
    auto state = ikv::parse_state(eng.get_seq_blob());
    for (const auto & p : ikv_paths) {
        auto c = ikv::load_cartridge(p);
        state = ikv::stitch(state, c.state);
    }
    eng.set_seq_blob(ikv::serialize_state(state));
    auto q_toks = eng.tokenize("\n\n" + prompt + "<|end_message|><|message_model|>", false);
    eng.decode_tokens(q_toks);
    double ttft = ms_since(t0);
    std::string ans = eng.generate_greedy(max_tokens);
    std::printf("[TTFT %.1f ms | %u ctx tokens]\n%s\n", ttft, state.base.cell_count + (uint32_t)q_toks.size(), ans.c_str());
    return 0;
}

} // namespace

int main(int argc, char ** argv) {
    try {
        std::string repo_root = resolve_repo_root();
        std::string model_path;
        if (const char * env_m = std::getenv("IKV_MODEL"); env_m && *env_m) {
            model_path = env_m;
        } else {
            model_path = repo_root + "/models/Inkling-2-Mini-UD-Q3_K_XL.gguf";
        }
        std::string backend_dir;
        uint32_t n_ctx = 16384;
        if (const char * env_c = std::getenv("IKV_CTX"); env_c && *env_c) {
            n_ctx = static_cast<uint32_t>(std::stoul(env_c));
        }

        std::vector<std::string> args;
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--model" && i + 1 < argc) {
                model_path = argv[++i];
            } else if (a == "--backend-dir" && i + 1 < argc) {
                backend_dir = argv[++i];
            } else if (a == "--ctx" && i + 1 < argc) {
                n_ctx = static_cast<uint32_t>(std::stoul(argv[++i]));
            } else {
                args.push_back(std::move(a));
            }
        }

        if (args.empty()) {
            std::cerr << "Usage: ikv [--model PATH] [--backend-dir PATH] [--ctx N] <probe|compile|bench|query> ...\n";
            return 1;
        }
        const std::string & cmd = args[0];
        Engine eng(model_path, backend_dir, n_ctx);

        if (cmd == "probe") {
            return cmd_probe(eng);
        } else if (cmd == "compile" && args.size() >= 3) {
            return cmd_compile(eng, args[1], args[2]);
        } else if (cmd == "bench") {
            std::vector<std::string> files;
            std::string question = "Summarize what this code does in 2 sentences.";
            int sline = 0, eline = 0;
            for (size_t i = 1; i < args.size(); ++i) {
                const std::string & a = args[i];
                if (a == "--question" && i + 1 < args.size()) question = args[++i];
                else if (a == "--slice" && i + 1 < args.size()) {
                    const std::string & s = args[++i];
                    auto colon = s.find(':');
                    sline = std::stoi(s.substr(0, colon));
                    if (colon != std::string::npos && colon + 1 < s.size()) {
                        eline = std::stoi(s.substr(colon + 1));
                    }
                } else {
                    files.push_back(a);
                }
            }
            if (files.empty()) throw std::runtime_error("bench requires at least one file");
            return cmd_bench(eng, files, question, sline, eline);
        } else if (cmd == "query") {
            std::vector<std::string> ikvs;
            std::string prompt;
            int max_tok = 256;
            for (size_t i = 1; i < args.size(); ++i) {
                const std::string & a = args[i];
                if (a == "--prompt" && i + 1 < args.size()) prompt = args[++i];
                else if (a == "--max-tokens" && i + 1 < args.size()) max_tok = std::stoi(args[++i]);
                else ikvs.push_back(a);
            }
            if (ikvs.empty() || prompt.empty()) throw std::runtime_error("query requires .ikv files and --prompt");
            return cmd_query(eng, ikvs, prompt, max_tok);
        } else {
            std::cerr << "Unknown command or missing args: " << cmd << "\n";
            return 1;
        }
    } catch (const std::exception & e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
