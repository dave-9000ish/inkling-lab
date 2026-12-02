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

double read_vram_used_mb() {
    std::ifstream f("/sys/class/drm/card1/device/mem_info_vram_used");
    if (!f) return -1.0;
    uint64_t bytes = 0;
    if (!(f >> bytes)) return -1.0;
    return static_cast<double>(bytes) / (1024.0 * 1024.0);
}

bool ends_with_ikv(const std::string & p) {
    return p.size() >= 4 && p.compare(p.size() - 4, 4, ".ikv") == 0;
}

ggml_type parse_kv_type(const std::string & s) {
    if (s == "q8_0") return GGML_TYPE_Q8_0;
    if (s == "q4_0") return GGML_TYPE_Q4_0;
    if (s == "f16")  return GGML_TYPE_F16;
    throw std::runtime_error("Unsupported --kv-type (expected q8_0, q4_0, or f16): " + s);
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
    std::vector<std::string> moe_patterns_;
    std::vector<llama_model_tensor_buft_override> moe_overrides_;

    Engine(const std::string & model_path, const std::string & backend_dir_override,
           uint32_t n_ctx = 16384, int ncmoe = 8, ggml_type kv_type = GGML_TYPE_Q8_0) {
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

        auto mparams = llama_model_default_params();
        if (dev) mparams.devices = devs;
        mparams.n_gpu_layers = 99;
        if (ncmoe > 0) {
            moe_patterns_.reserve(ncmoe);
            moe_overrides_.reserve(ncmoe + 1);
            for (int i = 0; i < ncmoe; ++i) {
                moe_patterns_.push_back("blk\\." + std::to_string(i) + "\\.ffn_.*_exps\\.");
                moe_overrides_.push_back({moe_patterns_.back().c_str(), ggml_backend_cpu_buffer_type()});
            }
            moe_overrides_.push_back({nullptr, nullptr});
            mparams.tensor_buft_overrides = moe_overrides_.data();
        } else {
            mparams.tensor_buft_overrides = nullptr;
        }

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
        cparams.type_k = kv_type;
        cparams.type_v = kv_type;
        cparams.swa_full = false;

        ctx = llama_init_from_model(model, cparams);
        if (!ctx) throw std::runtime_error("Failed to create llama_context");
        double vram_mb = read_vram_used_mb();
        if (vram_mb >= 0) {
            std::fprintf(stderr, "[init] n_ctx=%u ncmoe=%d vram=%.1f MiB\n", n_ctx, ncmoe, vram_mb);
        }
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
        size_t next_log = 16384;
        auto t0 = Clock::now();
        while (off < toks.size()) {
            int32_t chunk = static_cast<int32_t>(std::min<size_t>(n_batch, toks.size() - off));
            llama_batch batch = llama_batch_get_one(toks.data() + off, chunk);
            if (llama_decode(ctx, batch) != 0) {
                throw std::runtime_error("llama_decode failed");
            }
            off += chunk;
            if (toks.size() > 8192 && (off >= next_log || off == toks.size())) {
                double el_s = ms_since(t0) / 1000.0;
                std::fprintf(stderr, "  [prefill] %zu / %zu tok (%.1f s, %.1f tok/s)\n",
                             off, toks.size(), el_s, el_s > 0.0 ? off / el_s : 0.0);
                next_log += 16384;
            }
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

ikv::Cartridge compile_file(Engine & eng, const std::string & src_path, double * out_ms = nullptr, size_t chunk_tokens = 0) {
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
    auto t0 = Clock::now();
    if (chunk_tokens == 0 || all_toks.size() <= chunk_tokens) {
        std::vector<llama_token> prefill_toks = sink;
        prefill_toks.insert(prefill_toks.end(), all_toks.begin(), all_toks.end());
        eng.clear();
        eng.decode_tokens(prefill_toks);
        auto raw_state = ikv::parse_state(eng.get_seq_blob());
        c.state = ikv::strip_prefix(raw_state, static_cast<int32_t>(sink.size()));
    } else {
        size_t total = all_toks.size();
        size_t n_chunks = (total + chunk_tokens - 1) / chunk_tokens;
        for (size_t ci = 0; ci < n_chunks; ++ci) {
            size_t beg = ci * chunk_tokens;
            size_t end_i = std::min(total, beg + chunk_tokens);
            std::vector<llama_token> prefill_toks = sink;
            prefill_toks.insert(prefill_toks.end(), all_toks.begin() + beg, all_toks.begin() + end_i);
            eng.clear();
            eng.decode_tokens(prefill_toks);
            auto raw_state = ikv::parse_state(eng.get_seq_blob());
            auto chunk_state = ikv::strip_prefix(raw_state, static_cast<int32_t>(sink.size()));
            if (ci == 0) {
                c.state = std::move(chunk_state);
            } else {
                c.state = ikv::stitch(c.state, chunk_state);
            }
            double el_s = ms_since(t0) / 1000.0;
            std::fprintf(stderr, "  [chunk %zu/%zu] %zu / %zu tok (%.1f s, avg %.1f tok/s)\n",
                         ci + 1, n_chunks, end_i, total, el_s, el_s > 0.0 ? end_i / el_s : 0.0);
        }
    }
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

int cmd_compile(Engine & eng, const std::string & src_path, const std::string & out_path, size_t chunk_tokens) {
    double ms = 0;
    auto c = compile_file(eng, src_path, &ms, chunk_tokens);
    ikv::save_cartridge(out_path, c);
    std::ifstream f(out_path, std::ios::binary | std::ios::ate);
    size_t sz = f ? static_cast<size_t>(f.tellg()) : 0;
    double vram_mb = read_vram_used_mb();
    double tok_s = ms > 0.0 ? c.tokens.size() * 1000.0 / ms : 0.0;
    std::printf("Compiled %s -> %s (%zu tokens, %zu lines, %.1f ms [%.1f tok/s], %.2f MiB, %.2f KiB/tok, vram=%.1f MiB)\n",
                src_path.c_str(), out_path.c_str(), c.tokens.size(),
                c.line_to_tok.empty() ? 0 : c.line_to_tok.size() - 1,
                ms, tok_s, sz / (1024.0 * 1024.0),
                c.tokens.empty() ? 0.0 : (sz / 1024.0) / c.tokens.size(),
                vram_mb);
    return 0;
}

int cmd_bench(Engine & eng, const std::vector<std::string> & files, const std::string & question,
              int slice_start_line, int slice_end_line,
              const std::string & save_cartridge_path, bool skip_raw, size_t chunk_tokens) {
    std::vector<ikv::Cartridge> carts;
    for (const auto & fp : files) {
        if (ends_with_ikv(fp)) {
            auto tl = Clock::now();
            std::printf("Loading %s...\n", fp.c_str());
            carts.push_back(ikv::load_cartridge(fp));
            std::printf("  loaded %zu tokens in %.1f ms\n", carts.back().tokens.size(), ms_since(tl));
        } else {
            double cms = 0;
            std::printf("Compiling %s...\n", fp.c_str());
            carts.push_back(compile_file(eng, fp, &cms, chunk_tokens));
            std::printf("  %zu tokens in %.1f ms (%.1f tok/s)\n",
                        carts.back().tokens.size(), cms, carts.back().tokens.size() * 1000.0 / cms);
        }
    }
    if (!save_cartridge_path.empty() && carts.size() == 1) {
        ikv::save_cartridge(save_cartridge_path, carts[0]);
        std::printf("Saved cartridge -> %s\n", save_cartridge_path.c_str());
    }

    // Build prefix & question tokens
    std::string prefix_str = "<|message_system|>You are a helpful, accurate assistant. Answer concisely based on the provided text.<|end_message|><|message_user|>";
    auto prefix_toks = eng.tokenize(prefix_str, true);
    std::string q_str = "\n\nQuestion: " + question + "<|end_message|><|message_model|><|content_thinking|><|end_message|><|message_model|>";
    auto q_toks = eng.tokenize(q_str, false);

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

    // 1. Baseline: raw prefill (optional)
    double raw_ms = 0.0;
    std::vector<float> logits_raw;
    std::string raw_ans;
    if (!skip_raw) {
        eng.clear();
        auto t0 = Clock::now();
        eng.decode_tokens(raw_toks);
        raw_ms = ms_since(t0);
        logits_raw = eng.last_logits();
        raw_ans = eng.generate_greedy(48);
    }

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
    state = ikv::HybridIswaState{}; // free intermediate RAM before GPU upload
    eng.set_seq_blob(stitched_blob);
    stitched_blob.clear();
    stitched_blob.shrink_to_fit();

    std::vector<llama_token> rem = std::move(tail_prefill);
    rem.insert(rem.end(), q_toks.begin(), q_toks.end());
    eng.decode_tokens(rem);
    double stitch_ms = ms_since(ts0);
    auto logits_st = eng.last_logits();
    std::string st_ans = eng.generate_greedy(48);
    double vram_mb = read_vram_used_mb();

    std::printf("\n================ BENCHMARK RESULTS ================\n");
    std::printf("Total prompt tokens : %zu (files=%zu, prefix=%zu, question=%zu)\n",
                raw_toks.size(), raw_toks.size() - prefix_toks.size() - q_toks.size(),
                prefix_toks.size(), q_toks.size());
    if (!skip_raw) {
        auto kl = compute_kl(logits_raw, logits_st);
        std::printf("Raw prefill TTFT    : %.1f ms\n", raw_ms);
        std::printf(".ikv stitch TTFT    : %.1f ms (%.2fx speedup!)\n", stitch_ms, raw_ms / stitch_ms);
        std::printf("Next-token KL       : %.6f (top-1 match: %s)\n", kl.kl, kl.top1_match ? "YES" : "NO");
        std::printf("VRAM used           : %.1f MiB\n", vram_mb);
        std::printf("\n[Raw answer]     : %s\n", raw_ans.c_str());
        std::printf("[Stitched answer]: %s\n", st_ans.c_str());
    } else {
        std::printf(".ikv stitch TTFT    : %.1f ms (raw skipped)\n", stitch_ms);
        std::printf("VRAM used           : %.1f MiB\n", vram_mb);
        std::printf("\n[Stitched answer]: %s\n", st_ans.c_str());
    }
    return 0;
}

int cmd_query(Engine & eng, const std::vector<std::string> & ikv_paths, const std::string & prompt,
              int max_tokens, bool no_think, const std::string & sys_prompt) {
    auto t0 = Clock::now();
    std::string prefix_str = "<|message_system|>" + sys_prompt + "<|end_message|><|message_user|>";
    auto prefix_toks = eng.tokenize(prefix_str, true);
    eng.clear();
    eng.decode_tokens(prefix_toks);
    auto state = ikv::parse_state(eng.get_seq_blob());

    double load_ms = 0.0;
    double stitch_ms = 0.0;
    for (const auto & p : ikv_paths) {
        auto tl = Clock::now();
        ikv::Cartridge c = ikv::load_cartridge(p);
        load_ms += ms_since(tl);
        auto ts = Clock::now();
        state = ikv::stitch(state, c.state);
        stitch_ms += ms_since(ts);
    }

    auto ts2 = Clock::now();
    std::vector<uint8_t> blob = ikv::serialize_state(state);
    uint32_t base_cells = state.base.cell_count;
    state = ikv::HybridIswaState{}; // release before GPU upload
    stitch_ms += ms_since(ts2);

    auto tu = Clock::now();
    eng.set_seq_blob(blob);
    blob.clear();
    blob.shrink_to_fit();
    double upload_ms = ms_since(tu);

    std::string q_str = "\n\n" + prompt + "<|end_message|><|message_model|>";
    if (no_think) {
        q_str += "<|content_thinking|><|end_message|><|message_model|>";
    }
    auto q_toks = eng.tokenize(q_str, false);
    auto tq = Clock::now();
    eng.decode_tokens(q_toks);
    double q_decode_ms = ms_since(tq);
    double ttft = ms_since(t0);

    auto tg = Clock::now();
    std::string ans = eng.generate_greedy(max_tokens);
    double gen_ms = ms_since(tg);
    double vram_mb = read_vram_used_mb();

    std::printf("[load=%.1f ms | stitch=%.1f ms | upload=%.1f ms | q_decode=%.1f ms | TTFT=%.1f ms | gen=%.1f ms | ctx=%u tok | vram=%.1f MiB]\n%s\n",
                load_ms, stitch_ms, upload_ms, q_decode_ms, ttft, gen_ms,
                base_cells + static_cast<uint32_t>(q_toks.size()), vram_mb, ans.c_str());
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
        int ncmoe = 8;
        ggml_type kv_type = GGML_TYPE_Q8_0;
        size_t chunk_tokens = 0;

        std::vector<std::string> args;
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--model" && i + 1 < argc) {
                model_path = argv[++i];
            } else if (a == "--backend-dir" && i + 1 < argc) {
                backend_dir = argv[++i];
            } else if (a == "--ctx" && i + 1 < argc) {
                n_ctx = static_cast<uint32_t>(std::stoul(argv[++i]));
            } else if (a == "--ncmoe" && i + 1 < argc) {
                ncmoe = std::stoi(argv[++i]);
            } else if (a == "--kv-type" && i + 1 < argc) {
                kv_type = parse_kv_type(argv[++i]);
            } else if (a == "--chunk-tokens" && i + 1 < argc) {
                chunk_tokens = std::stoull(argv[++i]);
            } else {
                args.push_back(std::move(a));
            }
        }

        if (args.empty()) {
            std::cerr << "Usage: ikv [--model PATH] [--backend-dir PATH] [--ctx N] [--ncmoe N] [--kv-type q8_0|q4_0|f16] [--chunk-tokens N] <probe|compile|bench|query> ...\n";
            return 1;
        }
        const std::string & cmd = args[0];
        Engine eng(model_path, backend_dir, n_ctx, ncmoe, kv_type);

        if (cmd == "probe") {
            return cmd_probe(eng);
        } else if (cmd == "compile" && args.size() >= 3) {
            return cmd_compile(eng, args[1], args[2], chunk_tokens);
        } else if (cmd == "bench") {
            std::vector<std::string> files;
            std::string question = "Summarize what this text is about in 2 sentences.";
            std::string save_cartridge_path;
            bool skip_raw = false;
            int sline = 0, eline = 0;
            for (size_t i = 1; i < args.size(); ++i) {
                const std::string & a = args[i];
                if (a == "--question" && i + 1 < args.size()) question = args[++i];
                else if (a == "--save-cartridge" && i + 1 < args.size()) save_cartridge_path = args[++i];
                else if (a == "--skip-raw") skip_raw = true;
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
            return cmd_bench(eng, files, question, sline, eline, save_cartridge_path, skip_raw, chunk_tokens);
        } else if (cmd == "query") {
            std::vector<std::string> ikvs;
            std::string prompt;
            std::string sys_prompt = "You are a helpful, accurate assistant.";
            int max_tok = 256;
            bool no_think = false;
            for (size_t i = 1; i < args.size(); ++i) {
                const std::string & a = args[i];
                if (a == "--prompt" && i + 1 < args.size()) prompt = args[++i];
                else if (a == "--max-tokens" && i + 1 < args.size()) max_tok = std::stoi(args[++i]);
                else if (a == "--no-think") no_think = true;
                else if (a == "--system" && i + 1 < args.size()) sys_prompt = args[++i];
                else ikvs.push_back(a);
            }
            if (ikvs.empty() || prompt.empty()) throw std::runtime_error("query requires .ikv files and --prompt");
            return cmd_query(eng, ikvs, prompt, max_tok, no_think, sys_prompt);
        } else {
            std::cerr << "Unknown command or missing args: " << cmd << "\n";
            return 1;
        }
    } catch (const std::exception & e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
