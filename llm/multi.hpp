#pragma once

#include <cstddef>
#include <string>
#include <vector>

struct ggml_context;
struct ggml_tensor;

namespace nm_llm::multi {

enum class Mode { forced, probe, scored };

struct Options {
    Mode mode;
    std::string precision;
    std::string variant_dir;
    std::string variant_id;
    std::string policy;
    std::string policy_key;
    std::string stress;
    int width;
    int rows;
    std::size_t budget;
    double error_budget;
    bool observe_error;
    bool paired_audit;
    bool all_layers;
};

void configure(const Options & options, const std::vector<int> & layers);
void list_precisions();
void replay(const Options & options, const std::vector<int> & layers, const std::string & observations,
            const std::vector<int> & candidates, bool decisions);
void begin_token(int token);
bool ready(int count);
void require_coverage(int count);
void report();
void verify();
void append_ffn(ggml_context * ctx, ggml_tensor * input, ggml_tensor * up, ggml_tensor * gate,
                int layer, ggml_tensor * & up_output, ggml_tensor * & gate_output);

}  // namespace nm_llm::multi
