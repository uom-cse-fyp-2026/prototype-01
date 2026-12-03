#pragma once

#include <string>
#include <vector>

struct ggml_context;
struct ggml_tensor;

namespace nm_llm {

enum class Mode { stock, a8, fp32, activation, adaptive, probe, parallel_probe };
struct LayerPolicy {
    int layer;
    int projection;
    double peak_limit;
    double residual_limit;
    double normal_ratio;
    double contended_ratio;
    bool enabled;
};

// The standalone runner owns one llama context. Configure before graph creation.
void configure(Mode mode, const std::vector<int> & layers, int threads,
               const std::vector<LayerPolicy> & policy, const std::string & stress = "clean");
void begin_token(int token);
void end_token();
void report();
void reset_case();
double monitor_us();
void stop_monitor();
bool ready(int layers);
void verify_kernels();

void append_ffn(ggml_context * ctx, ggml_tensor * input, ggml_tensor * up, ggml_tensor * gate,
                int layer, ggml_tensor * & up_output, ggml_tensor * & gate_output);

}  // namespace nm_llm
