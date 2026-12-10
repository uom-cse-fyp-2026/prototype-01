#include "multi.hpp"

#include "inspector.hpp"
#include "weight_variants.hpp"

#include "ggml-cpu.h"
#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <sstream>
#include <stdexcept>

namespace nm_llm::multi {
namespace {

using Clock = std::chrono::steady_clock;
constexpr int max_workers = 64;
enum class Activation { fp32, bf16, a8, a4, a6 };
enum class Layout { raw, bf16, q8k, q8_0, a4k, a4_0, a6k, count };
constexpr auto layout_count = static_cast<std::size_t>(Layout::count);

struct Precision {
    const char * name;
    Weight weight;
    Activation activation;
};

constexpr std::array<Precision, 21> precisions{{
    {"wfp32-afp32", Weight::fp32, Activation::fp32}, {"wfp32-abf16", Weight::fp32, Activation::bf16},
    {"wfp32-a8", Weight::fp32, Activation::a8}, {"wfp32-a4", Weight::fp32, Activation::a4},
    {"w8-afp32", Weight::w8, Activation::fp32}, {"w8-abf16", Weight::w8, Activation::bf16},
    {"w8-a8", Weight::w8, Activation::a8}, {"w8-a4", Weight::w8, Activation::a4},
    {"w4-afp32", Weight::w4, Activation::fp32}, {"w4-abf16", Weight::w4, Activation::bf16},
    {"w4-a8", Weight::w4, Activation::a8}, {"w4-a4", Weight::w4, Activation::a4},
    {"w3-afp32", Weight::w3, Activation::fp32}, {"w3-abf16", Weight::w3, Activation::bf16},
    {"w3-a8", Weight::w3, Activation::a8}, {"w3-a4", Weight::w3, Activation::a4},
    {"w6-afp32", Weight::w6, Activation::fp32}, {"w6-abf16", Weight::w6, Activation::bf16},
    {"w6-a8", Weight::w6, Activation::a8}, {"w2-a8", Weight::w2, Activation::a8},
    {"w4-a6", Weight::w4, Activation::a6},
}};
constexpr int reference_id = 0;
constexpr double norm_floor = 1e-12;

std::size_t index(Layout layout) { return static_cast<std::size_t>(layout); }

int precision_id(const std::string & name) {
    for (std::size_t i = 0; i < precisions.size(); ++i)
        if (name == precisions[i].name) return static_cast<int>(i);
    throw std::runtime_error("Unknown precision configuration " + name);
}

Layout activation_layout(const Precision & precision) {
    if (precision.activation == Activation::fp32) return Layout::raw;
    if (precision.activation == Activation::bf16) return Layout::bf16;
    const auto type = weight_format(precision.weight).type;
    // FP32 reference paths use K-sized activation blocks. Integer paths follow actual CPU traits.
    const auto dot_type = type == GGML_TYPE_F32 ? GGML_TYPE_Q8_K : ggml_get_type_traits_cpu(type)->vec_dot_type;
    if (dot_type == GGML_TYPE_Q8_0) {
        if (precision.activation == Activation::a8) return Layout::q8_0;
        if (precision.activation == Activation::a4) return Layout::a4_0;
    }
    if (dot_type == GGML_TYPE_Q8_K) {
        if (precision.activation == Activation::a8) return Layout::q8k;
        if (precision.activation == Activation::a4) return Layout::a4k;
        if (precision.activation == Activation::a6) return Layout::a6k;
    }
    throw std::runtime_error("Incompatible GGML activation type for " + std::string(precision.name));
}

const char * layout_name(Layout layout) {
    constexpr std::array<const char *, layout_count> names{{
        "F32", "BF16 rounded, expanded to F32", "Q8_K", "Q8_0",
        "4-bit values in Q8_K lanes", "4-bit values in Q8_0 lanes", "6-bit values in Q8_K lanes",
    }};
    return names.at(index(layout));
}

double elapsed(Clock::time_point start) {
    return std::chrono::duration<double, std::micro>(Clock::now() - start).count();
}

bool integer_kernel(const Precision & precision) {
    return precision.weight != Weight::fp32 && precision.activation >= Activation::a8;
}

float scale(const float * input, int length, int low, int high) {
    float min = 0, max = 0;
    for (int i = 0; i < length; ++i) {
        min = std::min(min, input[i]);
        max = std::max(max, input[i]);
    }
    return std::max(min / low, max / high);
}

int lane(float value, float step, int low, int high) {
    if (step == 0) return 0;
    return static_cast<int>(std::round(std::clamp(value / step, float(low), float(high))));
}

void pack_k(const float * input, block_q8_K * output, int width, int bits) {
    const int low = -(1 << (bits - 1));
    const int high = -low - 1;
    for (int offset = 0; offset < width; offset += QK_K, ++output) {
        const auto * x = input + offset;
        output->d = scale(x, QK_K, low, high);
        for (int i = 0; i < QK_K; i += 16) {
            int sum = 0;
            for (int j = i; j < i + 16; ++j) {
                const auto q = lane(x[j], output->d, low, high);
                output->qs[j] = q;
                sum += q;
            }
            output->bsums[i / 16] = sum;
        }
    }
}

void pack_q8_0_lanes(const float * input, block_q8_0 * output, int width) {
    for (int offset = 0; offset < width; offset += QK8_0, ++output) {
        const auto * x = input + offset;
        output->d = ggml_fp32_to_fp16(scale(x, QK8_0, -8, 7));
        const float step = ggml_fp16_to_fp32(output->d);
        if (!std::isfinite(step)) throw std::runtime_error("A4 Q8_0 scale exceeds FP16 range");
        for (int i = 0; i < QK8_0; ++i) output->qs[i] = lane(x[i], step, -8, 7);
    }
}

struct Activations {
    std::array<float, max_width> shadow{};
    std::array<ggml_bf16_t, max_width> bf16{};
    std::array<block_q8_K, max_width / QK_K> q8k{}, a4k{}, a6k{};
    std::array<block_q8_0, max_width / QK8_0> q8_0{}, a4_0{};
    std::array<std::array<float, max_width>, layout_count> expanded{};

    void prepare(Layout layout, const float * x, int width, bool expand) {
        switch (layout) {
            case Layout::raw: return;
            case Layout::bf16:
                ggml_fp32_to_bf16_row(x, bf16.data(), width);
                ggml_bf16_to_fp32_row(bf16.data(), expanded.at(index(layout)).data(), width);
                return;
            case Layout::q8k: ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float(x, q8k.data(), width); break;
            case Layout::q8_0: ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float(x, q8_0.data(), width); break;
            case Layout::a4k: pack_k(x, a4k.data(), width, 4); break;
            case Layout::a4_0: pack_q8_0_lanes(x, a4_0.data(), width); break;
            case Layout::a6k: pack_k(x, a6k.data(), width, 6); break;
            case Layout::count: std::abort();
        }
        if (!expand) return;
        unpack(layout, expanded.at(index(layout)).data(), width);
    }

    void unpack(Layout layout, float * destination, int width) const {
        if (layout == Layout::q8_0 || layout == Layout::a4_0) {
            ggml_get_type_traits(GGML_TYPE_Q8_0)->to_float(packed(layout), destination, width);
        } else {
            const auto * blocks = static_cast<const block_q8_K *>(packed(layout));
            for (int i = 0; i < width; ++i)
                destination[i] = blocks[i / QK_K].d * blocks[i / QK_K].qs[i % QK_K];
        }
    }

    const void * packed(Layout layout) const {
        switch (layout) {
            case Layout::q8k: return q8k.data();
            case Layout::q8_0: return q8_0.data();
            case Layout::a4k: return a4k.data();
            case Layout::a4_0: return a4_0.data();
            case Layout::a6k: return a6k.data();
            default: std::abort();
        }
    }

    const float * floating(Layout layout, const float * raw) const {
        return layout == Layout::raw ? raw : expanded.at(index(layout)).data();
    }
};

struct Policy {
    int samples = 0;
    double low = 0, high = 0;
    double weight_slope = 0, weight_intercept = 0;
    double activation_slope = 0, activation_intercept = 0;
    double joint_slope = 0, joint_intercept = 0, margin = 0;
    double cost_us = 0;

    double joint_upper(double feature) const {
        return std::max(0.0, joint_slope * feature + joint_intercept) + margin;
    }
};
constexpr int min_samples = 16;
using Policies = std::array<std::array<Policy, 2>, precisions.size()>;

struct Decision {
    int id = reference_id;
    double predicted = 0;
    bool fallback = true;
    const char * reason = "no_eligible_candidate";
    unsigned calibrated = 0, eligible = 0;
    unsigned unloaded = 0, no_policy = 0, out_of_range = 0, error_budget = 0;
};
static_assert(precisions.size() <= 32);

Decision select(const Policies & policies, const std::array<bool, precisions.size()> & available,
                int hardware, double feature, double budget, int k, double inspection_us = 0,
                int previous = -1, double transition_us = 0) {
    Decision best;
    if (hardware < 0 || hardware > 1) {
        best.reason = hardware == 2 ? "low_memory" : "hardware_unavailable";
        return best;
    }
    double best_score = -1;
    for (std::size_t i = 0; i < policies.size(); ++i) {
        const unsigned bit = 1U << i;
        const auto & policy = policies[i][hardware];
        if (policy.samples >= min_samples) best.calibrated |= bit;
        if (!available[i]) { best.unloaded |= bit; continue; }
        if (policy.samples < min_samples) { best.no_policy |= bit; continue; }
        if (feature < policy.low || feature > policy.high) { best.out_of_range |= bit; continue; }
        const auto error = policy.joint_upper(feature);
        if (error > budget) { best.error_budget |= bit; continue; }
        best.eligible |= bit;
        // Reciprocal microseconds is proportional to speed against any common time reference.
        const double cost = policy.cost_us + inspection_us +
            (previous >= 0 && int(i) != previous ? transition_us : 0);
        const auto score = std::pow(1 - error, k) / cost;
        if (score > best_score) {
            best.id = static_cast<int>(i);
            best.predicted = error;
            best.fallback = false;
            best.reason = "none";
            best_score = score;
        }
    }
    return best;
}

struct alignas(64) Stats {
    double dispatch_us = 0, kernel_us = 0;
    double reference = 0, weight_error = 0, activation_error = 0, joint_error = 0;
};

struct Layer {
    int id = 0, hardware = -1;
    bool prepared = false, deployment_checked = false;
    int projected[2]{};
    bool transition[2]{};
    int previous[2]{-1, -1};
    int previous_choice[2]{-1, -1};
    int workers[2]{};
    double feature = 0, feature_us = 0, inspect_us = 0, prepare_us[2]{};
    double steady_dispatch[2]{}, switched_dispatch[2]{};
    Decision choice[2]{};
    Policies policy[2]{};
    std::array<const Matrix *, weight_count> weight[2]{};
    Activations x;
    std::array<Stats, max_workers> stats[2];
};

struct Runtime {
    Options options;
    int forced = reference_id, token = 0;
    unsigned loaded_mask = 0;
    WeightRegistry weights;
    std::array<std::unique_ptr<Layer>, max_layers> layers;
    std::array<bool, precisions.size()> available{};
    std::array<Layout, precisions.size()> layout{};
};

std::unique_ptr<Runtime> runtime;

[[noreturn]] void invalid(const char * message) {
    std::fprintf(stderr, "Multi-precision FFN: %s\n", message);
    std::abort();
}

void read_policy(Runtime & next) {
    if (next.options.policy.empty()) return;
    std::ifstream input(next.options.policy);
    if (!input) {
        std::fprintf(stderr, "Multi-precision calibration unavailable; using FP32 fallback\n");
        return;
    }
    std::string header;
    if (!std::getline(input, header) || next.options.policy_key.empty() ||
        header != "nm-multi-v1 " + next.options.policy_key) {
        std::fprintf(stderr, "Incompatible multi-precision calibration identity; using FP32 fallback\n");
        return;
    }
    for (std::string line; std::getline(input, line);) {
        std::istringstream row(line);
        int layer, projection, hardware;
        std::string precision, trailing;
        Policy p;
        if (!(row >> layer >> projection >> precision >> hardware >> p.samples >> p.low >> p.high >>
              p.weight_slope >> p.weight_intercept >> p.activation_slope >> p.activation_intercept >>
              p.joint_slope >> p.joint_intercept >> p.margin >> p.cost_us) || row >> trailing ||
            layer < 0 || layer >= max_layers || !next.layers[layer] || projection < 0 || projection > 1 ||
            hardware < 0 || hardware > 1 || p.samples < min_samples || p.low < 0 || p.low > p.high ||
            p.margin < 0 || p.cost_us <= 0) {
            throw std::runtime_error("Malformed multi-precision calibration row");
        }
        const double values[] = {p.low, p.high, p.weight_slope, p.weight_intercept, p.activation_slope,
                                 p.activation_intercept, p.joint_slope, p.joint_intercept, p.margin, p.cost_us};
        if (!std::all_of(std::begin(values), std::end(values), [](double v) { return std::isfinite(v); }))
            throw std::runtime_error("Nonfinite multi-precision calibration");
        auto & entry = next.layers[layer]->policy[projection][precision_id(precision)][hardware];
        if (entry.samples) throw std::runtime_error("Duplicate multi-precision calibration row");
        entry = p;
    }
}

void prepare(ggml_tensor * dst, int, int, void * userdata) {
    auto & layer = *static_cast<Layer *>(userdata);
    const auto & state = *runtime;
    const int width = state.options.width;
    const bool probe = state.options.mode == Mode::probe;
    const bool scored = state.options.mode == Mode::scored;
    const auto * raw = static_cast<const float *>(dst->src[0]->data);
    if (!layer.deployment_checked) {
        for (int p = 0; p < 2; ++p) {
            const auto weights = deployment_matrix(*dst->src[p + 1], width, state.options.rows);
            if (!weights.data || reinterpret_cast<std::uintptr_t>(weights.data) % GGML_MEM_ALIGN ||
                !ggml_validate_row_data(weights.type, weights.data, weights.stride * weights.rows))
                invalid("misaligned or invalid Q4_K deployment data");
        }
        layer.deployment_checked = true;
    }
    const float * x = raw;
    const auto start = Clock::now();
    if (probe && state.options.stress != "clean") {
        for (int i = 0; i < width; ++i) {
            float value = raw[i];
            if (state.options.stress == "spike" && (i * 31 + state.token * 17) % 197 == 0)
                value = std::copysign(std::max(std::abs(value), 40.0f), value);
            if (state.options.stress == "mixed") value *= i % 8 < 2 ? 6.0f : .5f;
            layer.x.shadow[i] = value;
        }
        x = layer.x.shadow.data();
    }
    double sum = 0, peak = 0;
    for (int i = 0; i < width; ++i) {
        if (!std::isfinite(x[i])) invalid("nonfinite activation");
        if (scored || probe) {
            sum += double(x[i]) * x[i];
            peak = std::max(peak, std::abs(double(x[i])));
        }
    }
    layer.feature = peak / std::max(std::sqrt(sum / width), norm_floor);
    layer.feature_us = scored || probe ? elapsed(start) : 0;
    layer.hardware = scored ? nm_llm::sampled_hardware() : -1;
    const double inspection_cost = (layer.inspect_us > 0 ? layer.inspect_us : elapsed(start)) * .5;
    std::array<int, layout_count> uses{};
    std::array<bool, layout_count> expand{};
    for (int p = 0; p < 2; ++p) {
        if (scored && layer.previous[p] >= 0) {
            double observed = 0;
            for (int i = 0; i < layer.workers[p]; ++i)
                observed = std::max(observed, layer.stats[p][i].dispatch_us);
            auto & time = layer.transition[p] ? layer.switched_dispatch[p] : layer.steady_dispatch[p];
            time = time > 0 ? .875 * time + .125 * observed : observed;
        }
        const double transition_cost = layer.steady_dispatch[p] > 0 ?
            std::max(0.0, layer.switched_dispatch[p] - layer.steady_dispatch[p]) : 0;
        layer.choice[p] = scored ? select(layer.policy[p], state.available, layer.hardware,
                                          layer.feature, state.options.error_budget, state.options.k,
                                          inspection_cost, layer.previous[p], transition_cost)
                                 : Decision{state.forced, 0, false, "none"};
        const int id = layer.choice[p].id;
        const auto layout = state.layout[id];
        ++uses[index(layout)];
        expand[index(layout)] |= !integer_kernel(precisions[id]);
        layer.transition[p] = layer.previous[p] >= 0 && layer.previous[p] != id;
        layer.previous_choice[p] = layer.previous[p];
        layer.previous[p] = id;
    }
    layer.inspect_us = elapsed(start);
    std::array<double, layout_count> prep{};
    for (std::size_t i = 1; i < uses.size(); ++i) {
        if (!uses[i]) continue;
        const auto begin = Clock::now();
        layer.x.prepare(static_cast<Layout>(i), x, width, expand[i]);
        prep[i] = elapsed(begin) / uses[i];
    }
    for (int p = 0; p < 2; ++p) layer.prepare_us[p] = prep[index(state.layout[layer.choice[p].id])];
    layer.prepared = true;
    *static_cast<int32_t *>(dst->data) = 1;
}

float floating_dot(const Matrix & weights, ggml_to_float_t unpack, int64_t row, const float * x, float * scratch) {
    const auto * data = weights.row(row);
    if (unpack) {
        unpack(data, scratch, weights.width);
        return nm_llm::dot_fp32(x, scratch, weights.width);
    }
    return nm_llm::dot_fp32(x, static_cast<const float *>(data), weights.width);
}

template<int projection>
void project(ggml_tensor * dst, int worker, int workers, void * userdata) {
    auto & layer = *static_cast<Layer *>(userdata);
    const auto & state = *runtime;
    if (state.options.mode == Mode::scored) nm_llm::register_worker(worker);
    if (worker == 0) {
        ++layer.projected[projection];
        layer.workers[projection] = workers;
    }
    const auto dispatch = Clock::now();
    const auto deployment = deployment_matrix(*dst->src[0], state.options.width, state.options.rows);
    const auto id = layer.choice[projection].id;
    const auto & precision = precisions[id];
    const auto layout = state.layout[id];
    const auto & weights = precision.weight == Weight::w4 ? deployment :
        *layer.weight[projection][static_cast<std::size_t>(precision.weight)];
    if (!weights.data) invalid("missing selected weight matrix");
    const auto * clean = static_cast<const float *>(dst->src[1]->data);
    const bool probe = state.options.mode == Mode::probe;
    const auto * raw = probe && state.options.stress != "clean" ? layer.x.shadow.data() : clean;
    const auto * floating = layer.x.floating(layout, raw);
    auto * output = static_cast<float *>(dst->data);
    const auto first = weights.rows * worker / workers;
    const auto last = weights.rows * (worker + 1) / workers;
    thread_local std::array<float, max_width> scratch;
    Stats stats;
    const bool integer = integer_kernel(precision);
    const auto dot = integer ? ggml_get_type_traits_cpu(weights.type)->vec_dot : nullptr;
    const auto unpack = ggml_get_type_traits(weights.type)->to_float;
    const auto * packed = integer ? layer.x.packed(layout) : nullptr;
    stats.dispatch_us = elapsed(dispatch);
    const auto start = Clock::now();
    if (integer) {
        for (auto row = first; row < last; ++row)
            dot(weights.width, output + row, 0, weights.row(row), 0, packed, 0, 1);
    } else {
        for (auto row = first; row < last; ++row)
            output[row] = floating_dot(weights, unpack, row, floating, scratch.data());
    }
    for (auto row = first; row < last; ++row)
        if (!std::isfinite(output[row])) invalid("nonfinite projection output");
    stats.kernel_us = elapsed(start);
    layer.stats[projection][worker] = stats;
}

template<int projection>
void evaluate(ggml_tensor * dst, int worker, int workers, void * userdata) {
    auto & layer = *static_cast<Layer *>(userdata);
    const auto & state = *runtime;
    const auto deployment = deployment_matrix(*dst->src[0], state.options.width, state.options.rows);
    const auto id = layer.choice[projection].id;
    const auto & precision = precisions[id];
    const auto layout = state.layout[id];
    const auto & weights = precision.weight == Weight::w4 ? deployment :
        *layer.weight[projection][static_cast<std::size_t>(precision.weight)];
    const auto & fp32 = *layer.weight[projection][static_cast<std::size_t>(Weight::fp32)];
    const auto * clean = static_cast<const float *>(dst->src[1]->data);
    const bool probe = state.options.mode == Mode::probe;
    const auto * raw = probe && state.options.stress != "clean" ? layer.x.shadow.data() : clean;
    const auto * floating = layer.x.floating(layout, raw);
    const auto * joint_output = static_cast<const float *>(dst->src[3]->data);
    auto * output = static_cast<float *>(dst->data);
    const auto first = weights.rows * worker / workers;
    const auto last = weights.rows * (worker + 1) / workers;
    auto & stats = layer.stats[projection][worker];
    if (integer_kernel(precision)) {
        thread_local std::array<float, max_width> decoded;
        layer.x.unpack(layout, decoded.data(), weights.width);
        floating = decoded.data();
    }
    thread_local std::array<float, max_width> scratch;
    const auto unpack = ggml_get_type_traits(weights.type)->to_float;
    const auto unpack_deployment = ggml_get_type_traits(GGML_TYPE_Q4_K)->to_float;
    const bool reference_trajectory = probe || state.options.paired_audit;
    const bool forward_deployment = reference_trajectory &&
        (precision.weight != Weight::w4 || layout != Layout::raw || raw != clean);
    for (auto row = first; row < last; ++row) {
        const double ref = precision.weight == Weight::fp32 && layout == Layout::raw ? joint_output[row] :
            floating_dot(fp32, nullptr, row, raw, scratch.data());
        const double weight = precision.weight == Weight::fp32 ? ref :
            (layout == Layout::raw ? joint_output[row] : floating_dot(weights, unpack, row, raw, scratch.data()));
        const double activation = layout == Layout::raw ? ref : precision.weight == Weight::fp32 ?
            joint_output[row] : floating_dot(fp32, nullptr, row, floating, scratch.data());
        const double joint = double(joint_output[row]) - ref;
        stats.reference += ref * ref;
        stats.weight_error += (weight - ref) * (weight - ref);
        stats.activation_error += (activation - ref) * (activation - ref);
        stats.joint_error += joint * joint;
        if (!forward_deployment) {
            output[row] = joint_output[row];
        } else if (precision.weight == Weight::w4 && raw == clean) {
            output[row] = static_cast<float>(weight);
        } else {
            output[row] = floating_dot(deployment, unpack_deployment, row, clean, scratch.data());
        }
    }
}

}  // namespace

void configure(const Options & options, const std::vector<int> & layers) {
    if (layers.empty() || options.width <= 0 || options.width > max_width || options.width % QK_K ||
        options.rows <= 0 || !std::isfinite(options.error_budget) || options.error_budget < 0 ||
        options.error_budget > 1 || options.k < 0 || options.k > 1024 ||
        (options.paired_audit && (options.mode != Mode::scored || !options.observe_error)) ||
        (options.stress != "clean" &&
         (options.mode != Mode::probe || (options.stress != "spike" && options.stress != "mixed")))) {
        throw std::runtime_error("Invalid multi-precision dimensions, quality budget, k or stress");
    }
    auto next = std::make_unique<Runtime>();
    next->options = options;
    const bool scored = options.mode == Mode::scored;
    if (!scored) next->forced = precision_id(options.precision);
    const auto forced_weight = precisions[next->forced].weight;
    const bool needs_reference = scored || options.mode == Mode::probe || options.observe_error;
    if (options.variant_id.empty() && (needs_reference || forced_weight != Weight::w4))
        throw std::runtime_error("A weight variant identity is required");
    for (const auto layer : layers) {
        if (layer < 0 || layer >= max_layers || next->layers[layer]) throw std::runtime_error("Invalid multi-precision layers");
        next->layers[layer] = std::make_unique<Layer>();
        next->layers[layer]->id = layer;
    }
    if (scored) read_policy(*next);
    std::array<bool, weight_count> loaded{};
    loaded[static_cast<std::size_t>(Weight::w4)] = true;
    for (std::size_t i = 0; i < weight_count; ++i) {
        const auto weight = static_cast<Weight>(i);
        if (weight == Weight::w4) continue;
        const bool required = (scored && options.all_layers) || (weight == Weight::fp32 && needs_reference) ||
                              (!scored && weight == forced_weight);
        bool calibrated = false;
        if (scored && !required) {
            for (const auto layer : layers) for (const auto & policies : next->layers[layer]->policy) {
                for (std::size_t candidate = 0; candidate < precisions.size(); ++candidate) {
                    if (precisions[candidate].weight != weight) continue;
                    for (const auto & policy : policies[candidate]) {
                        if (policy.samples >= min_samples && options.error_budget >=
                            std::min(policy.joint_upper(policy.low), policy.joint_upper(policy.high)))
                            calibrated = true;
                    }
                }
            }
        }
        if (!required && !calibrated) continue;
        try {
            loaded[i] = next->weights.load(options.variant_dir, options.variant_id, weight, layers,
                                           options.width, options.rows, options.budget);
        } catch (const std::runtime_error & error) {
            if (required) throw;
            std::fprintf(stderr, "Skipping incompatible %s variant: %s\n", weight_format(weight).name, error.what());
            continue;
        }
        if (required && !loaded[i])
            throw std::runtime_error("Required " + std::string(weight_format(weight).name) +
                                     " variant is missing or exceeds the resident variant memory budget");
        if (!loaded[i])
            std::fprintf(stderr, "Skipping %s variant: missing or over memory budget\n", weight_format(weight).name);
    }
    for (std::size_t i = 0; i < precisions.size(); ++i) {
        const auto & precision = precisions[i];
        next->layout[i] = activation_layout(precision);
        next->available[i] = loaded[static_cast<std::size_t>(precision.weight)];
        if (next->available[i]) next->loaded_mask |= 1U << i;
        const auto type = weight_format(precision.weight).type;
        if ((type != GGML_TYPE_F32 && !ggml_get_type_traits(type)->to_float) ||
            (integer_kernel(precision) && !ggml_get_type_traits_cpu(type)->vec_dot)) {
            throw std::runtime_error("Missing pinned GGML kernel for " + std::string(precision.name));
        }
    }
    for (auto & layer : next->layers) if (layer) {
        for (int p = 0; p < 2; ++p) {
            for (std::size_t i = 0; i < weight_count; ++i) {
                if (loaded[i]) layer->weight[p][i] = &next->weights.get(layer->id, p, static_cast<Weight>(i));
            }
        }
    }
    runtime = std::move(next);
}

void list_precisions() {
    for (const auto & p : precisions)
        std::printf("%s\t%s\t%s\t%s\n", p.name, ggml_type_name(weight_format(p.weight).type),
                    layout_name(activation_layout(p)), integer_kernel(p) ? "GGML integer dot" : "MLIR FP32 dot");
}

void begin_token(int token) {
    runtime->token = token;
    for (auto & layer : runtime->layers) if (layer) {
        layer->prepared = false;
        layer->projected[0] = layer->projected[1] = false;
        if (token < 0) layer->previous[0] = layer->previous[1] = -1;
    }
}

bool ready(int count) {
    int complete = 0;
    for (const auto & layer : runtime->layers) if (layer) {
        if (count == 0) {
            if (layer->prepared || layer->projected[0] || layer->projected[1]) return false;
        } else {
            if (!layer->prepared || layer->projected[0] != 1 || layer->projected[1] != 1) return false;
            ++complete;
        }
    }
    return complete == count;
}

void require_coverage(int count) {
    if (ready(count)) return;
    std::string details;
    int executed = 0;
    for (const auto & layer : runtime->layers) if (layer) {
        executed += layer->projected[0] + layer->projected[1];
        const int expected = count > 0 ? 1 : 0;
        if (layer->projected[0] != expected || layer->projected[1] != expected ||
            layer->prepared != (count > 0))
            details += " layer " + std::to_string(layer->id) + " (up=" +
                std::to_string(layer->projected[0]) + ", gate=" + std::to_string(layer->projected[1]) + ")";
    }
    throw std::runtime_error("FFN token " + std::to_string(runtime->token) + " expected " +
        std::to_string(count * 2) + " projections, executed " + std::to_string(executed) + details);
}

void report() {
    const bool observed = runtime->options.mode == Mode::probe || runtime->options.observe_error;
    for (const auto & layer : runtime->layers) if (layer && layer->prepared) {
        for (int p = 0; p < 2; ++p) {
            Stats sum;
            for (int i = 0; i < layer->workers[p]; ++i) {
                const auto & part = layer->stats[p][i];
                sum.kernel_us = std::max(sum.kernel_us, part.kernel_us);
                sum.dispatch_us = std::max(sum.dispatch_us, part.dispatch_us);
                sum.reference += part.reference;
                sum.weight_error += part.weight_error;
                sum.activation_error += part.activation_error;
                sum.joint_error += part.joint_error;
            }
            const double norm = std::max(std::sqrt(sum.reference), norm_floor);
            const auto error = [&](double value) { return observed ? std::sqrt(value) / norm : -1; };
            const auto & choice = layer->choice[p];
            const auto previous = layer->previous_choice[p];
            std::printf("mp\t%d\t%d\t%d\t%s\t%d\t%.9g\t%.9g\t%.9g\t%.9g\t%.9g\t%.9g\t%.9g\t%.9g\t%d\t%zu\t%d\t%.9g"
                        "\t%s\t%.9g\t%s\t%u\t%u\t%u\t%u\t%u\t%u\t%u\n",
                        runtime->token, layer->id, p, precisions[choice.id].name, layer->hardware, layer->feature,
                        error(sum.weight_error), error(sum.activation_error), error(sum.joint_error),
                        layer->prepare_us[p], layer->inspect_us * .5, sum.dispatch_us, sum.kernel_us,
                        layer->transition[p], runtime->weights.bytes(), choice.fallback, choice.predicted,
                        previous < 0 ? "-" : precisions[previous].name, layer->feature_us * .5, choice.reason,
                        runtime->loaded_mask, choice.calibrated, choice.eligible, choice.unloaded,
                        choice.no_policy, choice.out_of_range, choice.error_budget);
        }
    }
}

void append_ffn(ggml_context * ctx, ggml_tensor * input, ggml_tensor * up, ggml_tensor * gate,
                int layer, ggml_tensor * & up_output, ggml_tensor * & gate_output) {
    if (layer < 0 || layer >= max_layers || !runtime->layers[layer] ||
        input->ne[1] != 1 || input->ne[2] != 1 || input->ne[3] != 1) return;
    const auto & options = runtime->options;
    if (!up || !gate || input->type != GGML_TYPE_F32 || input->ne[0] != options.width || !ggml_is_contiguous(input))
        invalid("expected one contiguous F32 input and both Q4_K projections");
    try {
        if (options.all_layers && (projection_tensor_name(layer, 0) != ggml_get_name(up) ||
                                   projection_tensor_name(layer, 1) != ggml_get_name(gate)))
            throw std::runtime_error("unexpected gate/up tensor identity in layer " + std::to_string(layer));
        deployment_matrix(*up, options.width, options.rows);
        deployment_matrix(*gate, options.width, options.rows);
    } catch (const std::runtime_error & error) {
        invalid(error.what());
    }
    auto * state = runtime->layers[layer].get();
    ggml_tensor * input_args[] = {input, up, gate};
    auto * prepared = ggml_custom_4d(ctx, GGML_TYPE_I32, 1, 1, 1, 1, input_args, 3, prepare, 1, state);
    ggml_tensor * up_args[] = {up, input, prepared};
    ggml_tensor * gate_args[] = {gate, input, prepared};
    up_output = ggml_custom_4d(ctx, GGML_TYPE_F32, up->ne[1], 1, 1, 1, up_args, 3, project<0>, GGML_N_TASKS_MAX, state);
    gate_output = ggml_custom_4d(ctx, GGML_TYPE_F32, gate->ne[1], 1, 1, 1, gate_args, 3, project<1>, GGML_N_TASKS_MAX, state);
    if (options.mode == Mode::probe || options.observe_error) {
        ggml_tensor * up_eval[] = {up, input, prepared, up_output};
        ggml_tensor * gate_eval[] = {gate, input, prepared, gate_output};
        up_output = ggml_custom_4d(ctx, GGML_TYPE_F32, up->ne[1], 1, 1, 1, up_eval, 4, evaluate<0>, GGML_N_TASKS_MAX, state);
        gate_output = ggml_custom_4d(ctx, GGML_TYPE_F32, gate->ne[1], 1, 1, 1, gate_eval, 4, evaluate<1>, GGML_N_TASKS_MAX, state);
    }
}

void verify() {
    // Additional exhaustive kernel and graph checks are run by tests/test_llm_native.py.
    std::array<float, QK_K> x{};
    x[0] = -8; x[1] = 7; x[2] = 2.5f; x[3] = -2.5f;
    block_q8_K block{};
    block_q8_0 small{};
    pack_k(x.data(), &block, QK_K, 4);
    pack_q8_0_lanes(x.data(), &small, QK8_0);
    if (block.d != 1 || block.qs[0] != -8 || block.qs[1] != 7 || block.bsums[0] != -1 ||
        ggml_fp16_to_fp32(small.d) != 1 || small.qs[2] != 3 || small.qs[3] != -3)
        throw std::runtime_error("Incorrect A4 scale, lane or block sum");
    x[0] = -32; x[1] = 31;
    pack_k(x.data(), &block, QK_K, 6);
    if (block.d != 1 || block.qs[0] != -32 || block.qs[1] != 31 || block.bsums[0] != -1)
        throw std::runtime_error("Incorrect A6 scale, lane or block sum");
    x[0] = 1 + 1.0f / 256; x[1] = 1 + 3.0f / 256; x[2] = -x[1];
    Activations bank;
    bank.prepare(Layout::bf16, x.data(), QK_K, true);
    const auto * rounded = bank.floating(Layout::bf16, x.data());
    if (rounded[0] != 1 || rounded[1] != 1 + 1.0f / 64 || rounded[2] != -rounded[1])
        throw std::runtime_error("Incorrect BF16 rounding");

    std::array<float, QK_K> original{}, dequantized{}, scratch{};
    alignas(64) std::array<unsigned char, QK_K * sizeof(float)> storage{};
    for (int i = 0; i < QK_K; ++i) {
        original[i] = std::sin(i * .31f) + .001f * i;
        x[i] = std::cos(i * .19f) * (1 + i % 8);
    }
    for (const auto & p : precisions) {
        const auto type = weight_format(p.weight).type;
        const auto & traits = *ggml_get_type_traits(type);
        const auto layout = activation_layout(p);
        const auto stride = ggml_row_size(type, QK_K);
        Matrix weight{type, QK_K, 1, stride, original.data()};
        const float * w = original.data();
        if (type != GGML_TYPE_F32) {
            traits.from_float_ref(original.data(), storage.data(), QK_K);
            traits.to_float(storage.data(), dequantized.data(), QK_K);
            weight.data = storage.data();
            w = dequantized.data();
        }
        bank.prepare(layout, x.data(), QK_K, true);
        const auto * input = bank.floating(layout, x.data());
        double expected = 0;
        for (int i = 0; i < QK_K; ++i) expected += double(w[i]) * input[i];
        float actual = 0;
        if (integer_kernel(p)) {
            const auto dot = ggml_get_type_traits_cpu(type)->vec_dot;
            dot(QK_K, &actual, 0, weight.data, 0, bank.packed(layout), 0, 1);
        } else {
            actual = floating_dot(weight, traits.to_float, 0, input, scratch.data());
        }
        if (!std::isfinite(actual) || std::abs(actual - expected) > 3e-4 * std::max(1.0, std::abs(expected)))
            throw std::runtime_error("Kernel disagrees with scalar reference for " + std::string(p.name));
    }

    Policies policies{};
    std::array<bool, precisions.size()> available{};
    available[0] = available[1] = available[2] = true;
    for (int p = 0; p < 3; ++p) {
        policies[p][0].samples = min_samples;
        policies[p][0].high = 5;
        policies[p][0].joint_intercept = p * .02;
        policies[p][0].cost_us = 5 - p;
    }
    if (select(policies, available, 0, 2, .05, 0).id != 2 ||
        select(policies, available, 0, 2, .03, 0).id != 1 ||
        !select(policies, available, -1, 2, .05, 0).fallback ||
        !select(policies, available, 1, 2, .05, 0).fallback ||
        !select(policies, available, 0, 6, .05, 0).fallback)
        throw std::runtime_error("Incorrect multi-precision budget, score or fallback");
    available[2] = false;
    if (select(policies, available, 0, 2, .05, 0).id != 1 ||
        select(policies, available, 0, 2, .05, 20).id != 0)
        throw std::runtime_error("Incorrect multi-precision availability or risk score");
}

}  // namespace nm_llm::multi
