#pragma once

#include <cstdint>
#include <string>
#include <vector>

struct ggml_context;
struct ggml_tensor;

namespace nm_llm {

enum class Mode { stock, a8, fp32, activation, adaptive, probe, parallel_probe, scored,
                  multi_forced, multi_probe, multi_scored };
struct LayerPolicy {
    int layer;
    int projection;
    double peak_limit;
    double residual_limit;
    double normal_ratio;
    double contended_ratio;
    bool enabled;
};

// Score-based inspector: no pass/fail limits. 8-bit runs when
//   fast * (1 - predicted_error)^k  >  slow
// where predicted_error = slope * rounding_residual + intercept.
struct ScoredPolicy {
    int layer;
    int projection;
    double slope;
    double intercept;
    int64_t k;
    double fast_normal;      // speed of the 8-bit path vs FP32 (idle machine)
    double slow_normal;      // speed of the FP32 path (inspection cost included)
    double fast_contended;
    double slow_contended;
};

// The standalone runner owns one llama context. Configure before graph creation.
void configure(Mode mode, const std::vector<int> & layers, int threads,
               const std::vector<LayerPolicy> & policy, const std::string & stress = "clean",
               const std::vector<ScoredPolicy> & scored = {});
void begin_token(int token);
void end_token();
void report();
void reset_case();
double monitor_us();
void stop_monitor();
bool ready(int layers);
void require_coverage(int layers);
void verify_kernels();
float dot_fp32(const float * input, const float * weights, int width);
int sampled_hardware();
void register_worker(int worker);

void append_ffn(ggml_context * ctx, ggml_tensor * input, ggml_tensor * up, ggml_tensor * gate,
                int layer, ggml_tensor * & up_output, ggml_tensor * & gate_output);

}  // namespace nm_llm
