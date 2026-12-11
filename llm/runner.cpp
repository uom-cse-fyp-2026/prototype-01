#include "inspector.hpp"
#include "multi.hpp"
#include "weight_variants.hpp"
#include "llama.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <sched.h>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/resource.h>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
using nm_llm::Mode;

double us(Clock::time_point start) {
    return std::chrono::duration<double, std::micro>(Clock::now() - start).count();
}

std::vector<std::string> split(const std::string & line, char delimiter) {
    std::vector<std::string> result;
    std::istringstream stream(line);
    for (std::string value; std::getline(stream, value, delimiter);) result.push_back(value);
    return result;
}

std::string unhex(const std::string & text) {
    if (text.size() % 2) throw std::runtime_error("Invalid UTF-8 prompt encoding");
    std::string result;
    for (std::size_t at = 0; at < text.size(); at += 2) {
        result.push_back(static_cast<char>(std::stoi(text.substr(at, 2), nullptr, 16)));
    }
    return result;
}

std::string hex(const std::string & text) {
    constexpr char digits[] = "0123456789abcdef";
    std::string result;
    for (const unsigned char value : text) {
        result.push_back(digits[value >> 4U]);
        result.push_back(digits[value & 15U]);
    }
    return result;
}

struct Request {
    std::string id;
    std::string task;
    std::string condition;
    int prefix;
    int count;
    std::string text;
};

Mode parse_mode(const std::string & name) {
    const std::unordered_map<std::string, Mode> values{
        {"stock", Mode::stock}, {"a8", Mode::a8}, {"fp32", Mode::fp32},
        {"activation", Mode::activation}, {"adaptive", Mode::adaptive},
        {"probe", Mode::probe}, {"parallel-probe", Mode::parallel_probe},
        {"scored", Mode::scored}, {"multi-forced", Mode::multi_forced},
        {"multi-probe", Mode::multi_probe}, {"multi-scored", Mode::multi_scored}};
    return values.at(name);
}

std::vector<nm_llm::LayerPolicy> read_policy(const std::string & path, const std::vector<int> & layers) {
    if (path.empty()) return {};
    std::ifstream input(path);
    if (!input) throw std::runtime_error("Cannot open numeric policy");
    std::vector<nm_llm::LayerPolicy> result;
    for (std::string line; std::getline(input, line);) {
        std::istringstream row(line);
        nm_llm::LayerPolicy policy{};
        if (!(row >> policy.layer >> policy.projection >> policy.peak_limit >> policy.residual_limit >>
                  policy.normal_ratio >> policy.contended_ratio >> policy.enabled) ||
            std::find(layers.begin(), layers.end(), policy.layer) == layers.end() ||
            (policy.projection != 0 && policy.projection != 1) ||
            !std::isfinite(policy.peak_limit) || policy.peak_limit < 0 ||
            !std::isfinite(policy.residual_limit) || policy.residual_limit < 0 ||
            !std::isfinite(policy.normal_ratio) || policy.normal_ratio < 0 ||
            !std::isfinite(policy.contended_ratio) || policy.contended_ratio < 0 ||
            std::any_of(result.begin(), result.end(), [&](const auto & old) {
                return old.layer == policy.layer && old.projection == policy.projection;
            })) {
            throw std::runtime_error("Malformed or incompatible numeric policy");
        }
        result.push_back(policy);
    }
    if (result.size() != layers.size() * 2) throw std::runtime_error("Incomplete numeric policy");
    return result;
}

std::vector<nm_llm::ScoredPolicy> read_scored(const std::string & path, const std::vector<int> & layers) {
    if (path.empty()) return {};
    std::ifstream input(path);
    if (!input) throw std::runtime_error("Cannot open scored policy");
    std::vector<nm_llm::ScoredPolicy> result;
    for (std::string line; std::getline(input, line);) {
        std::istringstream row(line);
        nm_llm::ScoredPolicy item{};
        if (!(row >> item.layer >> item.projection >> item.slope >> item.intercept >> item.k >>
                  item.fast_normal >> item.slow_normal >> item.fast_contended >> item.slow_contended) ||
            std::find(layers.begin(), layers.end(), item.layer) == layers.end() ||
            (item.projection != 0 && item.projection != 1) || item.k < 0 ||
            !std::isfinite(item.slope) || !std::isfinite(item.intercept) ||
            !std::isfinite(item.fast_normal) || !std::isfinite(item.slow_normal) ||
            !std::isfinite(item.fast_contended) || !std::isfinite(item.slow_contended)) {
            throw std::runtime_error("Malformed or incompatible scored policy");
        }
        result.push_back(item);
    }
    if (result.size() != layers.size() * 2) throw std::runtime_error("Incomplete scored policy");
    return result;
}

std::vector<int> pin_cpus(int threads) {
    if (threads < 1 || threads > 64) throw std::runtime_error("Expected 1–64 threads");
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    if (sched_getaffinity(0, sizeof(allowed), &allowed)) throw std::runtime_error("Cannot read CPU affinity");
    std::vector<int> cpus;
    for (int i = 0; i < CPU_SETSIZE && static_cast<int>(cpus.size()) < threads; ++i) {
        if (CPU_ISSET(i, &allowed)) cpus.push_back(i);
    }
    if (static_cast<int>(cpus.size()) != threads) throw std::runtime_error("Insufficient available CPUs");
    cpu_set_t mask;
    CPU_ZERO(&mask);
    for (const int cpu : cpus) CPU_SET(cpu, &mask);
    if (sched_setaffinity(0, sizeof(mask), &mask)) throw std::runtime_error("Cannot set CPU affinity");
    return cpus;
}

class Competitors {
public:
    explicit Competitors(const std::vector<int> & cpus) : cpus_(cpus) {}
    ~Competitors() { stop(); }
    void start() {
        active_.store(true);
        for (std::size_t i = 0; i < std::max<std::size_t>(1, cpus_.size() / 2); ++i) {
            workers_.emplace_back([this, cpu = cpus_[i]] {
                cpu_set_t mask;
                CPU_ZERO(&mask);
                CPU_SET(cpu, &mask);
                if (sched_setaffinity(0, sizeof(mask), &mask)) {
                    failed_.store(true);
                    return;
                }
                volatile uint64_t work = 1;
                while (active_.load(std::memory_order_relaxed)) work = work * 1664525U + 1013904223U;
            });
        }
    }
    void stop() {
        active_.store(false);
        for (auto & thread : workers_) thread.join();
        workers_.clear();
    }
    void check() const {
        if (failed_.load()) throw std::runtime_error("Controlled contention worker affinity failed");
    }
private:
    const std::vector<int> & cpus_;
    std::atomic<bool> active_{false};
    std::atomic<bool> failed_{false};
    std::vector<std::thread> workers_;
};

std::vector<llama_token> tokenize(const llama_vocab * vocab, const std::string & text) {
    std::vector<llama_token> tokens(text.size() + 16);
    auto n = llama_tokenize(vocab, text.data(), text.size(), tokens.data(), tokens.size(), true, false);
    if (n < 0) {
        tokens.resize(-n);
        n = llama_tokenize(vocab, text.data(), text.size(), tokens.data(), tokens.size(), true, false);
    }
    if (n <= 0) throw std::runtime_error("Prompt tokenization failed");
    tokens.resize(n);
    if (tokens.size() == 1) {
        const auto bos = llama_vocab_bos(vocab);
        if (bos < 0) throw std::runtime_error("At least two prefill tokens are required");
        tokens.insert(tokens.begin(), bos);
    }
    return tokens;
}

void forward(llama_context * ctx, llama_batch_ext * batch, const llama_token * tokens, int count, int first) {
    llama_batch_ext_clear(batch);
    for (int i = 0; i < count; ++i) {
        const auto index = llama_batch_ext_add_token(batch, 0, tokens[i]);
        const llama_pos position = first + i;
        if (index < 0 || !llama_batch_ext_set_pos(batch, index, &position)) {
            throw std::runtime_error("Could not prepare a llama.cpp decode batch");
        }
    }
    if (!llama_batch_ext_set_output_logits(batch, count - 1, true) ||
        llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)) {
        throw std::runtime_error("llama.cpp decode failed");
    }
}

double negative_log_likelihood(const float * logits, int size, llama_token expected) {
    const auto maximum = *std::max_element(logits, logits + size);
    double sum = 0;
    for (int i = 0; i < size; ++i) sum += std::exp(double(logits[i]) - maximum);
    const double result = std::log(sum) + double(maximum) - logits[expected];
    if (!std::isfinite(result)) throw std::runtime_error("Nonfinite language-model loss");
    return result;
}

void execute(const Request & request, std::vector<llama_token> tokens, llama_context * ctx,
             const llama_vocab * vocab, const std::vector<int> & cpus, int layers,
             bool detailed, bool quiet_ops, bool four_phases) {
    auto prefix = request.prefix > 0 ? std::min<int>(request.prefix, tokens.size()) : int(tokens.size());
    const bool teacher = request.task == "trace" || request.task == "score";
    if (request.task == "trace") prefix = std::min({128, prefix, int(tokens.size()) - request.count - 1});
    if (prefix < 2 || prefix + request.count > int(llama_n_ctx(ctx)) ||
        (teacher && prefix + request.count >= int(tokens.size()))) throw std::runtime_error("Invalid prefix, context, or continuation length");
    Competitors load(cpus);
    llama_memory_clear(llama_get_memory(ctx), true);
    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(
        llama_batch_ext_init(ctx), llama_batch_ext_free);
    if (!batch) throw std::runtime_error("Could not allocate decode batch");
    nm_llm::reset_case();
    std::printf("case\t%s\t%s\t%d\n", request.id.c_str(), request.condition.c_str(), prefix);
    if (request.condition == "contended") {
        load.start();
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
        load.check();
    }
    const auto prefill_start = Clock::now();
    nm_llm::begin_token(-1);
    for (int done = 0; done < prefix;) {
        int chunk = std::min(512, prefix - done);
        if (prefix - done - chunk == 1) --chunk;
        forward(ctx, batch.get(), tokens.data() + done, chunk, done);
        done += chunk;
    }
    const double prefill_us = us(prefill_start);
    nm_llm::require_coverage(0);
    std::string generated;
    std::vector<double> decode;
    double nll = 0;
    double trace_us = 0;
    int scored = 0;
    const int vocab_size = llama_vocab_n_tokens(vocab);
    double ttft_us = prefill_us;
    uint64_t token_hash = 14695981039346656037ULL;
    if (teacher) {
        for (int i = 0; i <= prefix + request.count; ++i) {
            token_hash ^= static_cast<uint32_t>(tokens[i]);
            token_hash *= 1099511628211ULL;
        }
    }
    for (int at = 0; at < request.count; ++at) {
        int phase = 0;
        bool contended = request.condition == "contended";
        if (request.condition == "transition" && four_phases) {
            if (request.count < 4) throw std::runtime_error("Transition requires four decode phases");
            phase = 4 * at / request.count;
            const int last = at ? 4 * (at - 1) / request.count : 0;
            contended = phase % 2 != 0;
            if (phase != last) {
                if (contended) load.start();
                else load.stop();
            }
        } else if (request.condition == "transition") {
            const int begin = request.count / 4;
            const int end = request.count * 3 / 4;
            if (at == begin) load.start();
            if (at == end) load.stop();
            phase = at < begin ? 0 : at < end ? 1 : 2;
            contended = phase == 1;
        }
        const auto start_step = Clock::now();
        llama_token token;
        if (teacher) {
            token = tokens[prefix + at];
        } else {
            const auto * logits = llama_get_logits_ith(ctx, -1);
            token = std::max_element(logits, logits + vocab_size) - logits;
            if (at == 0) ttft_us += us(start_step);
        }
        if (request.task == "generate" && llama_vocab_is_eog(vocab, token)) break;
        if (request.task == "generate") {
            std::array<char, 1024> text{};
            const auto n = llama_token_to_piece(vocab, token, text.data(), text.size(), 0, false);
            if (n < 0) throw std::runtime_error("Token piece exceeds supported byte length");
            generated.append(text.data(), n);
        }
        nm_llm::begin_token(at);
        forward(ctx, batch.get(), &token, 1, prefix + at);
        nm_llm::end_token();
        decode.push_back(us(start_step));
        nm_llm::require_coverage(layers);
        if (teacher) {
            nll += negative_log_likelihood(llama_get_logits_ith(ctx, -1), vocab_size, tokens[prefix + at + 1]);
            ++scored;
        }
        const auto trace_start = Clock::now();
        if (detailed)
            std::printf("step\t%d\t%d\t%d\t%.9f\t%.9g\n", at, phase, contended,
                        std::chrono::duration<double>(start_step.time_since_epoch()).count(), decode.back());
        if (!quiet_ops && request.task != "generate") nm_llm::report();
        trace_us += us(trace_start);
    }
    const double end_to_end_us = std::max(0.0, us(prefill_start) - trace_us);
    load.check();
    load.stop();
    const auto total = std::accumulate(decode.begin(), decode.end(), 0.0);
    std::sort(decode.begin(), decode.end());
    const auto percentile = [&](double q) {
        return decode.empty() ? 0.0 : decode[static_cast<std::size_t>(std::ceil(q * decode.size())) - 1];
    };
    rusage resources{};
    if (getrusage(RUSAGE_SELF, &resources)) throw std::runtime_error("Cannot read process peak memory");
    if (detailed)
        std::printf("case-detail\t%.9g\t%llu\n", end_to_end_us, static_cast<unsigned long long>(token_hash));
    std::printf("result\t%s\t%.9g\t%.9g\t%zu\t%.9g\t%.9g\t%.9g\t%ld\t%.9g\t%d\t%.12g\t%s\n",
                request.id.c_str(), prefill_us, ttft_us, decode.size(), total, percentile(.5), percentile(.95),
                resources.ru_maxrss * 1024L, nm_llm::monitor_us(), scored, nll, hex(generated).c_str());
    std::fflush(stdout);
}

void process(const std::string & path, llama_context * ctx, const llama_vocab * vocab,
             const std::vector<int> & cpus, int layers, bool detailed, bool quiet_ops, bool four_phases) {
    std::ifstream requests(path);
    if (!requests) throw std::runtime_error("Cannot open request file");
    for (std::string line; std::getline(requests, line);) {
        const auto fields = split(line, '\t');
        if (fields.size() != 6) throw std::runtime_error("Invalid request row");
        Request request{fields[0], fields[1], fields[2], std::stoi(fields[3]), std::stoi(fields[4]), unhex(fields[5])};
        auto tokens = tokenize(vocab, request.text);
        if (request.task == "corpus" || request.task.compare(0, 7, "corpus-") == 0) {
            const int windows = request.task == "corpus" ? 64 : std::stoi(request.task.substr(7));
            if (request.prefix < 2 || request.count < 1 || windows < 1)
                throw std::runtime_error("Invalid corpus window specification");
            const auto stride = request.prefix + request.count + 1;
            if (tokens.size() / stride < static_cast<std::size_t>(windows))
                throw std::runtime_error("Corpus has insufficient disjoint evaluation windows");
            request.task = "score";
            const auto corpus_id = request.id;
            for (int win = 0; win < windows; ++win) {
                request.id = corpus_id + "-" + std::to_string(win);
                const auto first = tokens.begin() + win * stride;
                execute(request, {first, first + stride}, ctx, vocab, cpus, layers, detailed, quiet_ops, four_phases);
            }
        } else {
            execute(request, std::move(tokens), ctx, vocab, cpus, layers, detailed, quiet_ops, four_phases);
        }
    }
}

}  // namespace

int main(int argc, char ** argv) {
    try {
        if (argc == 2 && std::string(argv[1]) == "--self-test") {
            nm_llm::configure(Mode::stock, {}, 1, {});
            nm_llm::verify_kernels();
            nm_llm::multi::verify();
            return 0;
        }
        if (argc == 2 && std::string(argv[1]) == "--list-precisions") {
            nm_llm::multi::list_precisions();
            return 0;
        }
        if (argc == 2 && std::string(argv[1]) == "--weight-layouts") {
            nm_llm::multi::list_weight_layouts();
            return 0;
        }
        std::unordered_map<std::string, std::string> options;
        for (int i = 1; i < argc; i += 2) {
            if (i + 1 == argc || !options.emplace(argv[i], argv[i + 1]).second)
                throw std::runtime_error("Expected unique native argument/value pairs");
        }
        std::vector<int> layers;
        for (const auto & value : split(options.at("--layers"), ',')) layers.push_back(std::stoi(value));
        if (options.count("--multi-replay")) {
            std::vector<int> candidates;
            for (const auto & value : split(options.at("--candidates"), ',')) candidates.push_back(std::stoi(value));
            nm_llm::multi::Options settings{};
            settings.policy = options.at("--multi-policy");
            settings.policy_key = options.at("--multi-policy-key");
            settings.error_budget = std::stod(options.at("--combined-error-budget"));
            nm_llm::multi::replay(settings, layers, options.at("--multi-replay"), candidates,
                                  options["--replay-decisions"] == "1");
            return 0;
        }
        if (options.count("--pack-variants")) {
            nm_llm::configure(Mode::stock, {}, 1, {});
            nm_llm::multi::pack_variants(options.at("--pack-variants"), options.at("--variant-dir"),
                options.at("--variant-id"), layers, std::stoi(options.at("--width")),
                std::stoi(options.at("--ffn-width")));
            return 0;
        }
        const int threads = std::stoi(options.at("--threads"));
        const auto depth = std::stoi(options.at("--depth"));
        const bool all_layers = options["--all-layers"] == "1";
        if (all_layers) {
            if (depth < 1 || depth > nm_llm::multi::max_layers)
                throw std::runtime_error("Invalid all-layer decoder depth");
            std::vector<int> expected(depth);
            std::iota(expected.begin(), expected.end(), 0);
            if (layers != expected)
                throw std::runtime_error("All-layer mode requires every layer from 0 to " + std::to_string(depth - 1));
        }
        const auto mode = parse_mode(options.at("--mode"));
        auto cpus = pin_cpus(threads);
        const auto policy = read_policy(options["--policy"], layers);
        if ((mode == Mode::adaptive || mode == Mode::activation) && policy.empty())
            throw std::runtime_error("Adaptive mode requires a complete frozen policy");
        const auto scored = read_scored(options["--scored-policy"], layers);
        if (mode == Mode::scored && scored.empty())
            throw std::runtime_error("Scored mode requires a scored policy");
        nm_llm::configure(mode, layers, threads, policy, options.at("--stress"), scored);
        struct MonitorGuard { ~MonitorGuard() { nm_llm::stop_monitor(); } } guard;
        if (mode == Mode::multi_forced || mode == Mode::multi_probe || mode == Mode::multi_scored) {
            namespace multi = nm_llm::multi;
            const auto kind = mode == Mode::multi_scored ? multi::Mode::scored :
                (mode == Mode::multi_probe ? multi::Mode::probe : multi::Mode::forced);
            if (options.count("--risk-k")) throw std::runtime_error("k must be loaded from the calibrated policy");
            std::size_t budget = std::numeric_limits<std::size_t>::max();
            if (options.count("--variant-memory-mib")) {
                const auto cap = std::stoll(options.at("--variant-memory-mib"));
                constexpr std::size_t mib = 1024 * 1024;
                if (cap < 0 || static_cast<uint64_t>(cap) > budget / mib)
                    throw std::runtime_error("Invalid resident variant memory budget");
                budget = cap * mib;
            }
            multi::configure({kind, options["--precision"], options["--variant-dir"], options["--variant-id"],
                options["--multi-policy"], options["--multi-policy-key"], options.at("--stress"),
                std::stoi(options.at("--width")), std::stoi(options.at("--ffn-width")), budget,
                options.count("--combined-error-budget") ? std::stod(options.at("--combined-error-budget")) : .10,
                options["--observe-error"] == "1", options["--paired-audit"] == "1", all_layers}, layers);
        }
        llama_backend_init();
        auto params = llama_model_default_params();
        params.n_gpu_layers = 0;
        // Use ordinary CPU blocks for the custom operations. Both Q4_K variants read exactly these bytes.
        params.use_extra_bufts = mode == Mode::stock;
        std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
            llama_model_load_from_file(options.at("--model").c_str(), params), llama_model_free);
        if (!model) throw std::runtime_error("Could not load selected GGUF model");
        char architecture[64]{};
        llama_model_meta_val_str(model.get(), "general.architecture", architecture, sizeof(architecture));
        if (options.at("--arch") != architecture ||
            llama_model_n_embd(model.get()) != std::stoi(options.at("--width")) ||
            llama_model_n_layer(model.get()) != depth) {
            throw std::runtime_error("GGUF architecture, width, or layer count does not match catalog");
        }
        auto context_settings = llama_context_default_params();
        context_settings.n_ctx = std::stoi(options.at("--context"));
        context_settings.n_batch = 512;
        context_settings.n_ubatch = 512;
        context_settings.n_threads = threads;
        context_settings.n_threads_batch = threads;
        context_settings.type_k = GGML_TYPE_F16;
        context_settings.type_v = GGML_TYPE_F16;
        std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
            llama_init_from_model(model.get(), context_settings), llama_free);
        if (!ctx) throw std::runtime_error("Could not allocate the selected model context");
        process(options.at("--requests"), ctx.get(), llama_model_get_vocab(model.get()), cpus, layers.size(),
                options["--detailed-trace"] == "1", options["--quiet-projections"] == "1",
                options["--transition-phases"] == "4");
        return 0;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
