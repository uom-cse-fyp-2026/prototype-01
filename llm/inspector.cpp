#include "inspector.hpp"

#include "ggml.h"
#include "ggml-cpu.h"
#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <immintrin.h>
#include <memory>
#include <stdexcept>
#include <thread>
#include <sys/syscall.h>
#include <unistd.h>

namespace nm_llm {
namespace {
using Clock = std::chrono::steady_clock;
constexpr int max_workers = 64;
constexpr int max_width = 4096;
constexpr int max_layers = 64;
constexpr int64_t mib = 1024 * 1024;

struct MemRef {
    const float * allocated;
    const float * aligned;
    int64_t offset;
    int64_t size;
    int64_t stride;
};

extern "C" float _mlir_ciface_nm_p01_dot(const MemRef *, const MemRef *, int64_t);
extern "C" int32_t nm_p01_guard(double, double, double, double);
extern "C" int32_t nm_p01_score(double, double, double, int64_t);

struct alignas(64) PrepareStats {
    double sum = 0;
    double residual = 0;
    double peak = 0;
    double us = 0;
};

struct alignas(64) KernelStats {
    double a8_us = 0;
    double fp32_us = 0;
    double ref = 0;
    double error = 0;
};

struct Layer {
    int id = 0;
    int width = 0;
    LayerPolicy policy[2]{};
    ScoredPolicy scoring[2]{};
    bool has_scoring[2]{};
    struct EligibilityEntry {
        bool valid = false;
        int hardware = 0;
        bool forced = false;
        bool first = false;
        bool second = false;
        bool value = false;
    } eligibility_cache;
    bool selected[2]{};
    bool invoked[2]{};
    bool prepared = false;
    int prepare_workers = 0;
    int execution_workers[2]{};
    int hardware = 0;
    double decide_us = 0;
    std::array<float, max_width> shadow{};
    std::array<block_q8_K, max_width / QK_K> packed{};
    std::array<PrepareStats, max_workers> prepare{};
    std::array<KernelStats, max_workers> kernel[2]{};
};

std::array<std::unique_ptr<Layer>, max_layers> layers;
std::array<std::atomic<pid_t>, max_workers> tids{};
std::atomic<int> pressure{-1}; // -1 unknown, 0 normal, 1 contended, 2 low memory
std::atomic<int64_t> last_update{-1};
std::atomic<bool> stop{false};
std::thread monitor;
Mode mode = Mode::stock;
std::string stress_case = "clean";
int token_index = 0;
double monitor_window_us = 0;
std::atomic<int64_t> monitor_total_us{0};

int64_t clock_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now().time_since_epoch()).count();
}

double elapsed(Clock::time_point start) {
    return std::chrono::duration<double, std::micro>(Clock::now() - start).count();
}

int64_t available_memory() {
    std::ifstream file("/proc/meminfo");
    std::string key;
    int64_t value;
    while (file >> key >> value) {
        if (key == "MemAvailable:") {
            return value * 1024;
        }
        std::string rest;
        std::getline(file, rest);
    }
    return -1;
}

void watch_hardware() {
    struct Sample { pid_t tid = 0; uint64_t run = 0; uint64_t wait = 0; };
    std::array<Sample, max_workers> previous{};
    int candidate = -1;
    int repeats = 0;
    while (!stop.load()) {
        const auto sample_start = Clock::now();
        uint64_t run_ns = 0, wait_ns = 0;
        std::size_t count = 0;
        for (std::size_t i = 0; i < tids.size(); ++i) {
            const auto tid = tids[i].load(std::memory_order_relaxed);
            if (!tid) continue;
            std::ifstream sample("/proc/self/task/" + std::to_string(tid) + "/schedstat");
            uint64_t run, wait;
            if (!(sample >> run >> wait)) continue;
            auto & old = previous[i];
            if (old.tid == tid && run >= old.run && wait >= old.wait) {
                run_ns += run - old.run;
                wait_ns += wait - old.wait;
                ++count;
            }
            old = {tid, run, wait};
        }
        const auto memory = available_memory();
        const int old_state = pressure.load();
        int next = -1;
        if (memory >= 0 && memory < 128 * mib) {
            next = 2;
        } else if (count && memory >= 0 && run_ns + wait_ns > 0) {
            const double fraction = double(wait_ns) / double(run_ns + wait_ns);
            next = fraction >= (old_state == 1 ? .05 : .15) ? 1 : 0;
        }
        if (next == candidate) ++repeats;
        else { candidate = next; repeats = 1; }
        if (next < 0 || next == 2 || repeats >= 2) pressure.store(next);
        last_update.store(clock_ms());
        monitor_total_us.fetch_add(static_cast<int64_t>(elapsed(sample_start)));
        std::this_thread::sleep_for(std::chrono::milliseconds(250));
    }
}

int hardware_state() {
    if (mode == Mode::activation) return 0;
    return clock_ms() - last_update.load() > 1000 ? -1 : pressure.load();
}

bool probing() {
    return mode == Mode::probe || mode == Mode::parallel_probe;
}

[[noreturn]] void invalid(const char * message) {
    std::fprintf(stderr, "Prototype 01 invalid FFN tensor: %s\n", message);
    std::abort();
}

float dot32(const float * x, const float * w, int width) {
    const MemRef input{x, x, 0, width, 1};
    const MemRef weight{w, w, 0, width, 1};
    return _mlir_ciface_nm_p01_dot(&input, &weight, width);
}

__attribute__((target("avx2")))
PrepareStats measure(const float * source, const block_q8_K & block) {
    auto squares = _mm256_setzero_pd();
    auto errors = _mm256_setzero_pd();
    auto peaks = _mm_setzero_ps();
    const auto absolute_mask = _mm_castsi128_ps(_mm_set1_epi32(0x7fffffff));
    const auto scale = _mm256_set1_pd(block.d);
    for (int i = 0; i < QK_K; i += 4) {
        const auto values = _mm_loadu_ps(source + i);
        const auto real = _mm256_cvtps_pd(values);
        int32_t packed;
        __builtin_memcpy(&packed, &block.qs[i], sizeof(packed));
        const auto ints = _mm_cvtepi8_epi32(_mm_cvtsi32_si128(packed));
        const auto residual = _mm256_sub_pd(real, _mm256_mul_pd(scale, _mm256_cvtepi32_pd(ints)));
        squares = _mm256_add_pd(squares, _mm256_mul_pd(real, real));
        errors = _mm256_add_pd(errors, _mm256_mul_pd(residual, residual));
        peaks = _mm_max_ps(peaks, _mm_and_ps(values, absolute_mask));
    }
    alignas(32) double norms[4], differences[4];
    alignas(16) float maxima[4];
    _mm256_store_pd(norms, squares);
    _mm256_store_pd(differences, errors);
    _mm_store_ps(maxima, peaks);
    return {norms[0]+norms[1]+norms[2]+norms[3],
            differences[0]+differences[1]+differences[2]+differences[3],
            *std::max_element(maxima, maxima+4), 0};
}

PrepareStats combine(const Layer & state) {
    PrepareStats combined;
    for (int i = 0; i < state.prepare_workers; ++i) {
        const auto & part = state.prepare[i];
        combined.sum += part.sum;
        combined.residual += part.residual;
        combined.peak = std::max(combined.peak, part.peak);
        combined.us = std::max(combined.us, part.us);
    }
    return combined;
}

double peak_to_rms(const Layer & layer, const PrepareStats & stats) {
    return stats.peak / std::max(std::sqrt(stats.sum / layer.width), 1e-12);
}

double relative_residual(const PrepareStats & stats) {
    return std::sqrt(stats.residual) / std::max(std::sqrt(stats.sum), 1e-12);
}

enum class Inspector { unified, eager, selective, optimized, cached };
Inspector inspector_kind = Inspector::unified;
bool force_ineligible = false;
bool decision_rules = false;
std::atomic<uint64_t> inspector_calls{0}, descriptor_skips{0}, cache_hits{0}, cache_misses{0};

const char * inspector_name() {
    switch (inspector_kind) {
        case Inspector::unified: return "unified";
        case Inspector::eager: return "eager";
        case Inspector::selective: return "selective";
        case Inspector::optimized: return "optimized";
        case Inspector::cached: return "cached";
    }
    return "invalid";
}

// Stage 1, eligibility: can the 8-bit path be used here at all?
bool is_eligible(const Layer & state, int p, int hardware) {
    return !force_ineligible && (hardware == 0 || hardware == 1) && state.has_scoring[p];
}

// Old rule-based eligibility (prototype 01): policy enabled, machine state known, 8-bit measured cheaper.
bool rules_eligible(const Layer & state, int p, int hardware) {
    const auto & policy = state.policy[p];
    const double ratio = hardware == 0 ? policy.normal_ratio : policy.contended_ratio;
    return !force_ineligible && policy.enabled && (hardware == 0 || hardware == 1) && ratio > 0.0 && ratio <= .95;
}

// Stage 3, risk: predicted error of 8-bit from the input rounding loss.
double predict_error(const Layer & state, int p, const PrepareStats & result) {
    const auto & item = state.scoring[p];
    return std::min(std::max(item.slope * relative_residual(result) + item.intercept, 0.0), 1.0);
}

// Stage 4, cost: does 8-bit win on the score speed * (1 - error)^k?
bool eight_bit_wins(const Layer & state, int p, int hardware, double error) {
    const auto & item = state.scoring[p];
    const bool busy = hardware == 1;
    return nm_p01_score(busy ? item.fast_contended : item.fast_normal,
                        busy ? item.slow_contended : item.slow_normal, error, item.k) != 0;
}

// One eligibility answer is remembered per layer (as in the cached design of prototype-00).
bool cached_eligible(Layer & state, int hardware) {
    auto & entry = state.eligibility_cache;
    const bool first = state.has_scoring[0], second = state.has_scoring[1];
    if (entry.valid && entry.hardware == hardware && entry.forced == force_ineligible &&
        entry.first == first && entry.second == second) {
        ++cache_hits;
        return entry.value;
    }
    ++cache_misses;
    entry.valid = true;
    entry.hardware = hardware;
    entry.forced = force_ineligible;
    entry.first = first;
    entry.second = second;
    entry.value = is_eligible(state, 0, hardware) || is_eligible(state, 1, hardware);
    return entry.value;
}

// Hierarchical designs: a root calls child stages (through the base class) in order.
struct Context {
    Layer & state;
    int hardware;
    PrepareStats & result;
    std::function<void()> extract;
    bool eligible[2] = {false, false};
    double error[2] = {0.0, 0.0};
    bool wins[2] = {false, false};
};
struct Stage {
    virtual ~Stage() = default;
    virtual void run(Context & context) const = 0;
};
struct EligibilityStage final : Stage {
    void run(Context & c) const override {
        for (int p = 0; p < 2; ++p) c.eligible[p] = is_eligible(c.state, p, c.hardware);
    }
};
struct DescriptorStage final : Stage {
    void run(Context & c) const override { c.extract(); }
};
struct RiskStage final : Stage {
    void run(Context & c) const override {
        for (int p = 0; p < 2; ++p) c.error[p] = predict_error(c.state, p, c.result);
    }
};
struct CostStage final : Stage {
    void run(Context & c) const override {
        for (int p = 0; p < 2; ++p) c.wins[p] = eight_bit_wins(c.state, p, c.hardware, c.error[p]);
    }
};

void run_hierarchical(Context & c, bool selective, bool cached) {
    static const EligibilityStage eligibility{};
    static const DescriptorStage descriptor{};
    static const RiskStage risk{};
    static const CostStage cost{};
    const Stage * const first = &eligibility;
    const Stage * const rest[3] = {&descriptor, &risk, &cost};
    if (selective) {
        if (cached) {
            const bool ok = cached_eligible(c.state, c.hardware);
            for (int p = 0; p < 2; ++p) c.eligible[p] = ok && c.state.has_scoring[p];
        } else {
            first->run(c);
        }
        if (!c.eligible[0] && !c.eligible[1]) {   // early rejection: no descriptor, no risk, no cost
            ++descriptor_skips;
            return;
        }
        for (const Stage * stage : rest) stage->run(c);
        return;
    }
    first->run(c);                                // eager: every stage, every time
    for (const Stage * stage : rest) stage->run(c);
}

template <typename Extract>
void run_inspector(Layer & state, int hardware, PrepareStats & result, const Extract & extract,
                   bool chosen[2]) {
    ++inspector_calls;
    if (inspector_kind == Inspector::unified) {   // one block, every stage runs every time
        extract();
        for (int p = 0; p < 2; ++p) {
            const bool eligible = is_eligible(state, p, hardware);
            const double error = predict_error(state, p, result);
            const bool wins = eight_bit_wins(state, p, hardware, error);
            chosen[p] = eligible && wins;
        }
        return;
    }
    if (inspector_kind == Inspector::optimized) { // one block, stops early
        const bool eligible[2] = {
            decision_rules ? rules_eligible(state, 0, hardware) : is_eligible(state, 0, hardware),
            decision_rules ? rules_eligible(state, 1, hardware) : is_eligible(state, 1, hardware)};
        if (!eligible[0] && !eligible[1]) {
            ++descriptor_skips;
            return;
        }
        extract();
        for (int p = 0; p < 2; ++p) {
            if (decision_rules) {   // old rules: two hand-set limits
                const auto & policy = state.policy[p];
                chosen[p] = eligible[p] && nm_p01_guard(peak_to_rms(state, result), relative_residual(result),
                                                        policy.peak_limit, policy.residual_limit) != 0;
            } else {                // new score
                chosen[p] = eligible[p] && eight_bit_wins(state, p, hardware, predict_error(state, p, result));
            }
        }
        return;
    }
    Context context{state, hardware, result, std::function<void()>(extract)};
    run_hierarchical(context, inspector_kind != Inspector::eager, inspector_kind == Inspector::cached);
    for (int p = 0; p < 2; ++p) chosen[p] = context.eligible[p] && context.wins[p];
}

void prepare_activation(ggml_tensor * dst, int worker, int workers, void * userdata) {
    auto & state = *static_cast<Layer *>(userdata);
    // ggml calls this function on every thread (worker = 0..workers-1). A single-worker inspector must
    // measure the whole input once: worker 0 does all the work and the other threads return at once.
    if (mode != Mode::parallel_probe) {
        if (worker != 0) return;
        workers = 1;
    }
    const auto start = Clock::now();
    const auto * input = static_cast<const float *>(dst->src[0]->data);
    auto pack = ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float;
    const int hardware = hardware_state();
    const auto affordable = [hardware](const LayerPolicy & policy) {
        const double ratio = hardware == 0 ? policy.normal_ratio : policy.contended_ratio;
        return policy.enabled && (hardware == 0 || hardware == 1) && ratio > 0.0 && ratio <= .95;
    };
    const bool inspect = probing() || mode == Mode::scored ||
        ((mode == Mode::activation || mode == Mode::adaptive) &&
        (affordable(state.policy[0]) || affordable(state.policy[1])));
    PrepareStats result;
    std::array<float, QK_K> stressed{};
    // Stress modifies only shadow activations; probe mode forwards the clean computation.
    bool chosen[2] = {false, false};
    const auto extract = [&]() {
    for (int offset = worker * QK_K; offset < state.width; offset += workers * QK_K) {
        const float * values = input + offset;
        if (stress_case != "clean") {
            for (int i = 0; i < QK_K; ++i) {
                const int at = offset + i;
                float value = values[i];
                if (stress_case == "spike" && ((at * 31 + token_index * 17) % 197 == 0)) {
                    value = std::copysign(std::max(std::abs(value), 40.0f), value);
                }
                if (stress_case == "mixed") value *= (at % 8 < 2 ? 6.0f : .5f);
                stressed[i] = value;
                state.shadow[at] = value;
            }
            values = stressed.data();
        }
        for (int i = 0; i < QK_K; ++i) {
            if (!std::isfinite(values[i])) invalid("nonfinite activation");
        }
        if (mode != Mode::a8 && !inspect) continue;
        auto & block = state.packed[offset / QK_K];
        pack(values, &block, QK_K);
        if (mode == Mode::a8) continue;
        const auto part = measure(values, block);
        result.sum += part.sum;
        result.residual += part.residual;
        result.peak = std::max(result.peak, part.peak);
    }
    };
    if (mode == Mode::scored) {
        run_inspector(state, hardware, result, extract, chosen);
    } else {
        extract();
    }
    result.us = elapsed(start);
    state.prepare[worker] = result;
    if (worker != 0) return;
    state.prepared = true;
    state.prepare_workers = workers;
    state.hardware = hardware;
    const auto start_decision = Clock::now();
    for (int p = 0; p < 2; ++p) {
        const auto & policy = state.policy[p];
        if (mode == Mode::scored) {
            state.selected[p] = chosen[p];
            continue;
        }
        state.selected[p] = mode == Mode::a8 ||
            ((mode == Mode::activation || mode == Mode::adaptive) && affordable(policy) &&
             nm_p01_guard(peak_to_rms(state, result), relative_residual(result),
                          policy.peak_limit, policy.residual_limit));
    }
    state.decide_us = elapsed(start_decision);
    *static_cast<int32_t *>(dst->data) = 1;
}

template<int projection>
void project(ggml_tensor * dst, int worker, int workers, void * userdata) {
    auto & state = *static_cast<Layer *>(userdata);
    if (mode == Mode::adaptive || mode == Mode::scored || probing()) {
        thread_local const auto tid = static_cast<pid_t>(syscall(SYS_gettid));
        if (tids[worker].load(std::memory_order_relaxed) != tid)
            tids[worker].store(tid, std::memory_order_relaxed);
    }
    if (worker == 0) {
        state.invoked[projection] = true;
        state.execution_workers[projection] = workers;
    }
    const auto start = Clock::now();
    const auto * weights = dst->src[0];
    const auto * source = static_cast<const float *>(dst->src[1]->data);
    const auto * x = stress_case == "clean" ? source : state.shadow.data();
    auto * out = static_cast<float *>(dst->data);
    const auto * packed = static_cast<const char *>(weights->data);
    const auto unpack = ggml_get_type_traits(GGML_TYPE_Q4_K)->to_float;
    const auto dot8 = ggml_get_type_traits_cpu(GGML_TYPE_Q4_K)->vec_dot;
    thread_local std::array<float, max_width> scratch;
    const auto count = weights->ne[1];
    const auto first = (count * worker) / workers;
    const auto last = (count * (worker + 1)) / workers;
    KernelStats stats;
    if (state.selected[projection] || probing()) {
        for (auto row = first; row < last; ++row) {
            dot8(state.width, out + row, 0, packed + row * weights->nb[1], 0, state.packed.data(), 0, 1);
        }
        stats.a8_us = elapsed(start);
    }
    if (!state.selected[projection] || probing()) {
        const auto float_start = Clock::now();
        for (auto row = first; row < last; ++row) {
            unpack(packed + row * weights->nb[1], scratch.data(), state.width);
            const float reference = dot32(x, scratch.data(), state.width);
            if (probing()) {
                const double error = double(reference) - out[row];
                stats.error += error * error;
                stats.ref += double(reference) * reference;
            }
            out[row] = source == x ? reference : dot32(source, scratch.data(), state.width);
        }
        stats.fp32_us = elapsed(float_start);
    }
    for (auto row = first; row < last; ++row) if (!std::isfinite(out[row])) invalid("nonfinite output");
    state.kernel[projection][worker] = stats;
}

bool compatible(ggml_tensor * weight, ggml_tensor * input) {
    return weight && weight->type == GGML_TYPE_Q4_K && ggml_is_contiguous(weight) &&
           weight->ne[0] == input->ne[0] && weight->ne[1] > 0 && weight->ne[2] == 1 &&
           weight->ne[3] == 1;
}

}  // namespace

void configure(Mode selected, const std::vector<int> & enabled, int threads,
               const std::vector<LayerPolicy> & policies, const std::string & stress,
               const std::vector<ScoredPolicy> & scored) {
    if (threads < 1 || threads > max_workers ||
        !__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma") ||
        !__builtin_cpu_supports("f16c") || !__builtin_cpu_supports("bmi2")) {
        throw std::runtime_error("Prototype 01 requires 1–64 threads and AVX2, FMA, F16C, BMI2");
    }
    mode = selected;
    stress_case = stress;
    if (const char * kind = std::getenv("NM_INSPECTOR")) {
        const std::string text(kind);
        if (text == "unified") inspector_kind = Inspector::unified;
        else if (text == "eager") inspector_kind = Inspector::eager;
        else if (text == "selective") inspector_kind = Inspector::selective;
        else if (text == "optimized") inspector_kind = Inspector::optimized;
        else if (text == "cached") inspector_kind = Inspector::cached;
        else throw std::runtime_error("NM_INSPECTOR must be unified, eager, selective, optimized or cached");
    }
    force_ineligible = std::getenv("NM_FORCE_INELIGIBLE") != nullptr;
    if (const char * decision = std::getenv("NM_DECISION")) {
        const std::string text(decision);
        if (text == "rules") decision_rules = true;
        else if (text != "score") throw std::runtime_error("NM_DECISION must be rules or score");
        if (decision_rules && inspector_kind != Inspector::optimized)
            throw std::runtime_error("NM_DECISION=rules needs NM_INSPECTOR=optimized");
    }
    for (const auto id : enabled) {
        if (id < 0 || id >= max_layers) throw std::runtime_error("invalid projection layer");
        layers[id] = std::make_unique<Layer>();
        layers[id]->id = id;
    }
    for (const auto & policy : policies) {
        layers.at(policy.layer)->policy[policy.projection] = policy;
    }
    for (const auto & item : scored) {
        auto & layer = layers.at(item.layer);
        if (!layer || (item.projection != 0 && item.projection != 1)) {
            throw std::runtime_error("invalid scored policy");
        }
        layer->scoring[item.projection] = item;
        layer->has_scoring[item.projection] = true;
    }
    if (mode == Mode::adaptive || mode == Mode::scored || probing()) {
        monitor = std::thread(watch_hardware);
    }
}

void append_ffn(ggml_context * ctx, ggml_tensor * input, ggml_tensor * up, ggml_tensor * gate,
                int layer, ggml_tensor * & up_output, ggml_tensor * & gate_output) {
    if (mode == Mode::stock || layer < 0 || layer >= max_layers || !layers[layer] ||
        input->ne[1] != 1 || input->ne[2] != 1 || input->ne[3] != 1) return;
    if (input->type != GGML_TYPE_F32 || !ggml_is_contiguous(input) ||
        input->ne[0] > max_width || input->ne[0] % QK_K ||
        !compatible(up, input) || !compatible(gate, input)) {
        invalid("expected contiguous Q4_K weights and one contiguous F32 input row");
    }
    auto * state = layers[layer].get();
    state->width = input->ne[0];
    ggml_tensor * input_args[] = {input};
    auto * prepared = ggml_custom_4d(ctx, GGML_TYPE_I32, 1, 1, 1, 1, input_args, 1,
        prepare_activation, mode == Mode::parallel_probe ? GGML_N_TASKS_MAX : 1, state);
    ggml_tensor * up_args[] = {up, input, prepared};
    ggml_tensor * gate_args[] = {gate, input, prepared};
    up_output = ggml_custom_4d(ctx, GGML_TYPE_F32, up->ne[1], 1, 1, 1, up_args, 3,
        project<0>, GGML_N_TASKS_MAX, state);
    gate_output = ggml_custom_4d(ctx, GGML_TYPE_F32, gate->ne[1], 1, 1, 1, gate_args, 3,
        project<1>, GGML_N_TASKS_MAX, state);
}

void begin_token(int token) {
    token_index = token;
    for (auto & layer : layers) if (layer) layer->prepared = false;
}

void end_token() {
    monitor_window_us += monitor_total_us.exchange(0);
}

bool ready(int count) {
    if (mode == Mode::stock) return true;
    int found = 0;
    for (const auto & state : layers) {
        if (state && state->prepared && state->invoked[0] && state->invoked[1]) ++found;
    }
    return found == count;
}

void report() {
    for (const auto & state : layers) {
        if (!state || !state->prepared) continue;
        const auto combined = combine(*state);
        for (int p = 0; p < 2; ++p) {
            double reference = 0, error = 0, a8 = 0, fp32 = 0;
            for (int i = 0; i < state->execution_workers[p]; ++i) {
                const auto & part = state->kernel[p][i];
                reference += part.ref;
                error += part.error;
                a8 = std::max(a8, part.a8_us);
                fp32 = std::max(fp32, part.fp32_us);
            }
            std::printf("op\t%d\t%d\t%d\t%d\t%d\t%.9g\t%.9g\t%.9g\t%.9g\t%.9g\t%.9g\t%.9g\n",
                token_index, state->id, p, state->selected[p], state->hardware,
                peak_to_rms(*state, combined), relative_residual(combined),
                std::sqrt(error) / std::max(std::sqrt(reference), 1e-12),
                combined.us * .5, state->decide_us * .5, a8, fp32);
        }
    }
}

void reset_case() {
    monitor_window_us = 0;
    monitor_total_us.store(0);
}

double monitor_us() {
    return monitor_window_us;
}

void stop_monitor() {
    stop.store(true);
    if (monitor.joinable()) monitor.join();
    if (mode == Mode::scored) {
        std::fprintf(stderr, "inspector_stats\t%s\t%llu\t%llu\t%llu\t%llu\n", inspector_name(),
                     static_cast<unsigned long long>(inspector_calls.load()),
                     static_cast<unsigned long long>(descriptor_skips.load()),
                     static_cast<unsigned long long>(cache_hits.load()),
                     static_cast<unsigned long long>(cache_misses.load()));
    }
}

void verify_kernels() {
    std::array<float, QK_K> first{}, second{};
    for (int i = 0; i < QK_K; ++i) {
        first[i] = i % 11 - 5;
        second[i] = i % 7 - 3;
    }
    float expected = 0;
    for (int i = 0; i < QK_K; ++i) expected += first[i] * second[i];
    if (dot32(first.data(), second.data(), QK_K) != expected ||
        !nm_p01_guard(1, .01, 2, .03) || nm_p01_guard(3, .01, 2, .03) ||
        nm_p01_guard(1, .04, 2, .03) || nm_p01_guard(NAN, .01, 2, .03) ||
        !nm_p01_score(1.5, 1.0, 0.0, 20) || nm_p01_score(1.5, 1.0, 0.1, 20) ||
        nm_p01_score(1.5, 1.0, NAN, 20)) {
        throw std::runtime_error("Generated MLIR kernel or risk predicate disagrees with reference");
    }
    // Exercise a real ggml graph with shared preparation and different sibling decisions.
    configure(Mode::activation, {0}, 1, {{0, 0, 100, 1, .5, 0, true},
                                         {0, 1, 100, 1, .5, 0, false}});
    const ggml_init_params params{2 * mib, nullptr, false};
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(ggml_init(params), ggml_free);
    auto * x = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, QK_K, 1);
    auto * weights = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_Q4_K, QK_K, 2);
    std::copy(first.begin(), first.end(), static_cast<float *>(x->data));
    auto * packed = static_cast<char *>(weights->data);
    const auto * w4 = ggml_get_type_traits(GGML_TYPE_Q4_K);
    w4->from_float_ref(second.data(), packed, QK_K);
    w4->from_float_ref(first.data(), packed + weights->nb[1], QK_K);
    ggml_tensor * up = nullptr;
    ggml_tensor * gate = nullptr;
    begin_token(0);
    append_ffn(ctx.get(), x, weights, weights, 0, up, gate);
    if (!up || !gate || up->src[2] != gate->src[2]) {
        throw std::runtime_error("FFN inputs do not share a ggml preparation node");
    }
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, up);
    ggml_build_forward_expand(graph, gate);
    if (ggml_graph_compute_with_ctx(ctx.get(), graph, 1) != GGML_STATUS_SUCCESS || !ready(1) ||
        !layers[0]->selected[0] || layers[0]->selected[1]) {
        throw std::runtime_error("ggml did not execute both approved FFN decisions");
    }
    block_q8_K activation{};
    ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float(first.data(), &activation, QK_K);
    for (int row = 0; row < 2; ++row) {
        const auto * weight = packed + row * weights->nb[1];
        float integer_dot{};
        ggml_get_type_traits_cpu(GGML_TYPE_Q4_K)->vec_dot(QK_K, &integer_dot, 0, weight, 0, &activation, 0, 1);
        std::array<float, QK_K> unpacked{};
        w4->to_float(weight, unpacked.data(), QK_K);
        double float_dot = 0;
        for (int i = 0; i < QK_K; ++i) float_dot += double(first[i]) * unpacked[i];
        if (static_cast<float *>(up->data)[row] != integer_dot ||
            std::abs(static_cast<float *>(gate->data)[row] - float_dot) > 1e-5 * std::max(1.0, std::abs(float_dot))) {
            throw std::runtime_error("Adaptive ggml projection disagrees with its direct numerical reference");
        }
    }
}

}  // namespace nm_llm
