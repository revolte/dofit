// Dofit engine: a small chat program around llama.cpp for the Dofit Android app.
//
// The app starts it as a child process and talks to it over stdin/stdout, one command or
// event per line. Text is UTF-8 with backslash, newline and carriage return escaped
// as \\, \n and \r so every message stays on one line.
//
// Commands (stdin):
//   SYS <text>    set the system prompt (clears the conversation)
//   USER <text>   add a user message and generate the reply
//   STOP          stop the reply being generated
//   RESET         clear the conversation
//   QUIT          exit
//
// Events (stdout):
//   READY <n_ctx> <threads> <load_ms> <n_ctx_train> <desc>
//   TOK <text>    a piece of the reply (always whole UTF-8 characters)
//   DONE <gen_tokens> <gen_tok_s> <prompt_tokens> <prompt_tok_s> <ctx_used> <stopped 0|1>
//   INFO <text>
//   ERR <text>

#include "llama.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <clocale>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <unistd.h>

static std::mutex g_out_mutex;

static std::string escape(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        if (c == '\\') {
            out += "\\\\";
        } else if (c == '\n') {
            out += "\\n";
        } else if (c == '\r') {
            out += "\\r";
        } else {
            out += c;
        }
    }
    return out;
}

static std::string unescape(const std::string & s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '\\' && i + 1 < s.size()) {
            char n = s[++i];
            out += n == 'n' ? '\n' : n == 'r' ? '\r' : n;
        } else {
            out += s[i];
        }
    }
    return out;
}

static void emit(const std::string & kind, const std::string & payload = "") {
    std::lock_guard<std::mutex> lock(g_out_mutex);
    std::string line = payload.empty() ? kind : kind + " " + payload;
    line += '\n';
    fwrite(line.data(), 1, line.size(), stdout);
    fflush(stdout);
}

// Length of the longest prefix of s made of whole UTF-8 characters.
static size_t utf8_complete_prefix(const std::string & s) {
    size_t n = s.size();
    // look back at most 3 bytes for the start of an unfinished character
    for (size_t back = 1; back <= 3 && back <= n; ++back) {
        unsigned char c = (unsigned char) s[n - back];
        if ((c & 0xC0) == 0x80) {
            continue;  // continuation byte, keep looking for the lead byte
        }
        size_t need = (c & 0x80) == 0 ? 1 : (c & 0xE0) == 0xC0 ? 2 : (c & 0xF0) == 0xE0 ? 3 : (c & 0xF8) == 0xF0 ? 4 : 1;
        return back < need ? n - back : n;
    }
    return n;
}

struct command_queue {
    std::mutex m;
    std::condition_variable cv;
    std::deque<std::string> q;
    bool closed = false;

    void push(std::string s) {
        std::lock_guard<std::mutex> lock(m);
        q.push_back(std::move(s));
        cv.notify_one();
    }
    bool pop(std::string & out) {
        std::unique_lock<std::mutex> lock(m);
        cv.wait(lock, [&] { return !q.empty() || closed; });
        if (q.empty()) {
            return false;
        }
        out = std::move(q.front());
        q.pop_front();
        return true;
    }
    void close() {
        std::lock_guard<std::mutex> lock(m);
        closed = true;
        cv.notify_all();
    }
};

static std::atomic<bool> g_stop{false};

static bool abort_cb(void *) {
    return g_stop.load();
}

static double now_s() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");

    std::string model_path;
    int n_ctx = 4096;
    int n_threads = 4;
    float temp = 0.7f;
    float min_p = 0.05f;

    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : ""; };
        if (a == "-m") {
            model_path = next();
        } else if (a == "-c") {
            n_ctx = std::atoi(next().c_str());
        } else if (a == "-t") {
            n_threads = std::atoi(next().c_str());
        } else if (a == "--temp") {
            temp = (float) std::atof(next().c_str());
        } else if (a == "--min-p") {
            min_p = (float) std::atof(next().c_str());
        } else if (a == "--version") {
            printf("dofit-engine (llama.cpp)\n");
            return 0;
        }
    }
    if (model_path.empty()) {
        emit("ERR", "usage: dofit_engine -m model.gguf [-c ctx] [-t threads] [--temp t] [--min-p p]");
        return 1;
    }
    if (n_threads < 1) {
        n_threads = 1;
    }

    llama_log_set([](enum ggml_log_level level, const char * text, void *) {
        if (level >= GGML_LOG_LEVEL_ERROR) {
            fprintf(stderr, "%s", text);
        }
    }, nullptr);

    llama_backend_init();

    const double t_load = now_s();
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!model) {
        emit("ERR", "could not load the model file");
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);

    const int n_ctx_train = llama_model_n_ctx_train(model);
    if (n_ctx_train > 0 && n_ctx > n_ctx_train) {
        n_ctx = n_ctx_train;
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = n_ctx;
    cparams.n_batch = n_ctx;
    cparams.n_threads = n_threads;
    cparams.n_threads_batch = n_threads;
    cparams.abort_callback = abort_cb;
    cparams.abort_callback_data = nullptr;
    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        emit("ERR", "not enough memory for the conversation (context)");
        llama_model_free(model);
        return 1;
    }
    n_ctx = llama_n_ctx(ctx);

    // One thread pool for the whole chat. Without it (and without OpenMP, which this build
    // leaves out) ggml starts and stops all its threads for every step of every token: with
    // 6 threads that halved the speed on a Galaxy S24 Ultra (20 tok/s instead of 40+).
    // Idle threads spin only briefly (poll 1 instead of 50) before sleeping, so between tokens
    // they leave the cores to the thread that samples and to the rest of the phone.
    ggml_threadpool_params tpp = ggml_threadpool_params_default(n_threads);
    tpp.poll = 1;
    ggml_threadpool * threadpool = ggml_threadpool_new(&tpp);
    if (threadpool) {
        llama_attach_threadpool(ctx, threadpool, threadpool);
    }

    llama_sampler * smpl = llama_sampler_chain_init(llama_sampler_chain_default_params());
    if (temp <= 0.0f) {
        llama_sampler_chain_add(smpl, llama_sampler_init_greedy());
    } else {
        llama_sampler_chain_add(smpl, llama_sampler_init_min_p(min_p, 1));
        llama_sampler_chain_add(smpl, llama_sampler_init_temp(temp));
        llama_sampler_chain_add(smpl, llama_sampler_init_dist(LLAMA_DEFAULT_SEED));
    }

    llama_batch_ext * batch = llama_batch_ext_init(ctx);

    char desc[256] = {0};
    llama_model_desc(model, desc, sizeof(desc));
    emit("READY", std::to_string(n_ctx) + " " + std::to_string(n_threads) + " " +
                      std::to_string((long) ((now_s() - t_load) * 1000)) + " " +
                      std::to_string(n_ctx_train) + " " + escape(desc));

    const char * tmpl = llama_model_chat_template(model, nullptr);

    struct msg {
        std::string role, content;
    };
    std::vector<msg> messages;
    std::string system_prompt;
    int prev_len = 0;  // length of the formatted conversation already in the KV cache

    auto format = [&](bool add_ass, std::string & out) -> bool {
        std::vector<llama_chat_message> cm;
        if (!system_prompt.empty()) {
            cm.push_back({"system", system_prompt.c_str()});
        }
        for (auto & m : messages) {
            cm.push_back({m.role.c_str(), m.content.c_str()});
        }
        std::vector<char> buf(4096);
        int n = llama_chat_apply_template(tmpl, cm.data(), cm.size(), add_ass, buf.data(), buf.size());
        if (n > (int) buf.size()) {
            buf.resize(n);
            n = llama_chat_apply_template(tmpl, cm.data(), cm.size(), add_ass, buf.data(), buf.size());
        }
        if (n < 0 && tmpl && std::strstr(tmpl, "<|turn>") && std::strstr(tmpl, "<turn|>")) {
            // Gemma 4's format, which llama_chat_apply_template does not know (llama.cpp v1.2.0):
            // <|turn>role\n text <turn|>\n per message, the assistant is "model"; thinking stays off.
            // The start token comes from tokenizing the first piece with special tokens.
            out.clear();
            if (!system_prompt.empty()) {
                out += "<|turn>system\n" + system_prompt + "<turn|>\n";
            }
            for (auto & m : messages) {
                out += "<|turn>" + std::string(m.role == "assistant" ? "model" : m.role) + "\n" + m.content + "<turn|>\n";
            }
            if (add_ass) {
                out += "<|turn>model\n";
            }
            return true;
        }
        if (n < 0) {
            return false;
        }
        out.assign(buf.data(), n);
        return true;
    };

    auto clear_memory = [&]() {
        llama_memory_clear(llama_get_memory(ctx), true);
        prev_len = 0;
    };

    // Evaluate tokens in chunks of n_batch starting at the current end of the memory.
    auto decode = [&](const llama_token * toks, int n) -> int {
        const int n_batch = (int) llama_n_batch(ctx);
        for (int i = 0; i < n; i += n_batch) {
            const int m = std::min(n_batch, n - i);
            const int pos0 = llama_memory_seq_pos_max(llama_get_memory(ctx), 0) + 1;
            llama_batch_ext_clear(batch);
            for (int j = 0; j < m; ++j) {
                const int32_t idx = llama_batch_ext_add_token(batch, 0, toks[i + j]);
                const llama_pos pos = pos0 + j;
                llama_batch_ext_set_pos(batch, idx, &pos);
            }
            llama_batch_ext_set_output_logits(batch, m - 1, i + m == n);
            const int ret = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
            if (ret != 0) {
                return ret;
            }
        }
        return 0;
    };

    auto reply = [&](const std::string & user) {
        messages.push_back({"user", user});
        std::string formatted;
        if (!format(true, formatted)) {
            messages.pop_back();
            emit("ERR", "this model's chat format is not supported");
            return;
        }

        std::string prompt = formatted.substr(std::min((size_t) prev_len, formatted.size()));
        bool is_first = llama_memory_seq_pos_max(llama_get_memory(ctx), 0) == -1;
        auto tokenize = [&](const std::string & text, bool first) {
            int n = -llama_tokenize(vocab, text.c_str(), text.size(), nullptr, 0, first, true);
            std::vector<llama_token> t(std::max(n, 0));
            if (n > 0 && llama_tokenize(vocab, text.c_str(), text.size(), t.data(), t.size(), first, true) < 0) {
                t.clear();
            }
            return t;
        };
        std::vector<llama_token> ptoks = tokenize(prompt, is_first);

        int used = llama_memory_seq_pos_max(llama_get_memory(ctx), 0) + 1;
        if (used + (int) ptoks.size() + 16 > n_ctx) {
            // the conversation no longer fits: start over with only the newest message
            emit("INFO", "The conversation got longer than the model's memory, so it continues from your last message.");
            messages.erase(messages.begin(), messages.end() - 1);
            clear_memory();
            if (!format(true, formatted)) {
                emit("ERR", "this model's chat format is not supported");
                return;
            }
            prompt = formatted;
            ptoks = tokenize(prompt, true);
            if ((int) ptoks.size() + 16 > n_ctx) {
                messages.clear();
                emit("ERR", "That message is too long for this model's memory.");
                return;
            }
        }

        g_stop = false;
        const double t0 = now_s();
        int ret = decode(ptoks.data(), (int) ptoks.size());
        const double t1 = now_s();
        if (ret != 0) {
            if (g_stop) {
                // stopped while reading the prompt: drop the unanswered message
                messages.pop_back();
                clear_memory();
                emit("DONE", "0 0 " + std::to_string(ptoks.size()) + " 0 0 1");
                return;
            }
            messages.pop_back();
            clear_memory();
            emit("ERR", "the model failed to read the message (code " + std::to_string(ret) + ")");
            return;
        }

        std::string response, pending;
        int n_gen = 0;
        bool stopped = false;
        double t_first = 0;
        while (true) {
            if (g_stop) {
                stopped = true;
                break;
            }
            llama_token tok = llama_sampler_sample(smpl, ctx, -1);
            if (llama_vocab_is_eog(vocab, tok)) {
                break;
            }
            char buf[256];
            int n = llama_token_to_piece(vocab, tok, buf, sizeof(buf), 0, false);
            if (n > 0) {
                pending.append(buf, n);
                size_t k = utf8_complete_prefix(pending);
                if (k > 0) {
                    emit("TOK", escape(pending.substr(0, k)));
                    response += pending.substr(0, k);
                    pending.erase(0, k);
                }
            }
            n_gen++;
            if (n_gen == 1) {
                t_first = now_s();
            }
            used = llama_memory_seq_pos_max(llama_get_memory(ctx), 0) + 1;
            if (used + 1 >= n_ctx) {
                emit("INFO", "The reply reached the model's memory limit.");
                break;
            }
            if (decode(&tok, 1) != 0) {
                stopped = g_stop.load();
                if (!stopped) {
                    emit("ERR", "the model stopped with an error");
                }
                break;
            }
        }
        if (!pending.empty()) {
            emit("TOK", escape(pending));
            response += pending;
        }
        const double t2 = now_s();

        messages.push_back({"assistant", response});
        std::string after;
        if (format(false, after)) {
            prev_len = (int) after.size();
        }
        // after an early stop the cache holds a partial reply that the template would close
        // differently, so read the whole conversation again next time
        if (stopped) {
            clear_memory();
        }

        const double prompt_s = t1 - t0;
        // generation speed from the first sampled token on, so the prompt time is not counted
        const double gen_s = n_gen > 1 ? t2 - t_first : 0;
        const double gen_tps = gen_s > 0 ? (n_gen - 1) / gen_s : 0;
        const double prompt_tps = prompt_s > 0 ? ptoks.size() / prompt_s : 0;
        char line[256];
        snprintf(line, sizeof(line), "%d %.2f %d %.2f %d %d", n_gen, gen_tps, (int) ptoks.size(), prompt_tps,
                 llama_memory_seq_pos_max(llama_get_memory(ctx), 0) + 1, stopped ? 1 : 0);
        emit("DONE", line);
    };

    command_queue queue;
    std::thread reader([&] {
        std::string line;
        while (std::getline(std::cin, line)) {
            if (!line.empty() && line.back() == '\r') {
                line.pop_back();
            }
            if (line == "STOP") {
                g_stop = true;
                continue;
            }
            queue.push(line);
            if (line == "QUIT") {
                break;
            }
        }
        g_stop = true;
        queue.close();
    });

    std::string cmd;
    while (queue.pop(cmd)) {
        std::string kind = cmd.substr(0, cmd.find(' '));
        std::string arg = cmd.size() > kind.size() + 1 ? unescape(cmd.substr(kind.size() + 1)) : "";
        if (kind == "QUIT") {
            break;
        } else if (kind == "RESET") {
            messages.clear();
            clear_memory();
            emit("INFO", "reset");
        } else if (kind == "SYS") {
            system_prompt = arg;
            messages.clear();
            clear_memory();
        } else if (kind == "USER") {
            reply(arg);
        } else if (!kind.empty()) {
            emit("ERR", "unknown command " + escape(kind));
        }
    }

    // stdin closed or QUIT: exit without waiting on the reader thread
    llama_batch_ext_free(batch);
    llama_sampler_free(smpl);
    llama_free(ctx);
    if (threadpool) {
        ggml_threadpool_free(threadpool);
    }
    llama_model_free(model);
    fflush(stdout);
    _exit(0);
}
