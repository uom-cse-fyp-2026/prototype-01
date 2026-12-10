#!/usr/bin/env python3
"""Add the 'scored' inspector mode to prototype-01. Run from the repo root:
   python3 tools/apply_scored_patch.py
Edits are checked first; if any expected text is missing nothing is changed."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EDITS = {}

EDITS["llm/inspector.hpp"] = [
(r'''#include <string>
#include <vector>''',
r'''#include <cstdint>
#include <string>
#include <vector>'''),

(r'''enum class Mode { stock, a8, fp32, activation, adaptive, probe, parallel_probe };''',
r'''enum class Mode { stock, a8, fp32, activation, adaptive, probe, parallel_probe, scored };'''),

(r'''// The standalone runner owns one llama context. Configure before graph creation.''',
r'''// Score-based inspector: no pass/fail limits. 8-bit runs when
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

// The standalone runner owns one llama context. Configure before graph creation.'''),

(r'''               const std::vector<LayerPolicy> & policy, const std::string & stress = "clean");''',
r'''               const std::vector<LayerPolicy> & policy, const std::string & stress = "clean",
               const std::vector<ScoredPolicy> & scored = {});'''),
]

EDITS["llm/inspector.cpp"] = [
(r'''extern "C" int32_t nm_p01_guard(double, double, double, double);''',
r'''extern "C" int32_t nm_p01_guard(double, double, double, double);
extern "C" int32_t nm_p01_score(double, double, double, int64_t);'''),

(r'''    LayerPolicy policy[2]{};
    bool selected[2]{};''',
r'''    LayerPolicy policy[2]{};
    ScoredPolicy scoring[2]{};
    bool has_scoring[2]{};
    bool selected[2]{};'''),

(r'''    const bool inspect = probing() || ((mode == Mode::activation || mode == Mode::adaptive) &&
        (affordable(state.policy[0]) || affordable(state.policy[1])));''',
r'''    const bool inspect = probing() || mode == Mode::scored ||
        ((mode == Mode::activation || mode == Mode::adaptive) &&
        (affordable(state.policy[0]) || affordable(state.policy[1])));'''),

(r'''        const auto & policy = state.policy[p];
        state.selected[p] = mode == Mode::a8 ||''',
r'''        const auto & policy = state.policy[p];
        if (mode == Mode::scored) {
            const auto & item = state.scoring[p];
            const double raw = item.slope * relative_residual(result) + item.intercept;
            const double error = std::min(std::max(raw, 0.0), 1.0);
            const bool busy = hardware == 1;
            state.selected[p] = (hardware == 0 || hardware == 1) && state.has_scoring[p] &&
                nm_p01_score(busy ? item.fast_contended : item.fast_normal,
                             busy ? item.slow_contended : item.slow_normal,
                             error, item.k) != 0;
            continue;
        }
        state.selected[p] = mode == Mode::a8 ||'''),

(r'''    if (mode == Mode::adaptive || probing()) {
        thread_local const auto tid''',
r'''    if (mode == Mode::adaptive || mode == Mode::scored || probing()) {
        thread_local const auto tid'''),

(r'''               const std::vector<LayerPolicy> & policies, const std::string & stress) {''',
r'''               const std::vector<LayerPolicy> & policies, const std::string & stress,
               const std::vector<ScoredPolicy> & scored) {'''),

(r'''        layers.at(policy.layer)->policy[policy.projection] = policy;
    }''',
r'''        layers.at(policy.layer)->policy[policy.projection] = policy;
    }
    for (const auto & item : scored) {
        auto & layer = layers.at(item.layer);
        if (!layer || (item.projection != 0 && item.projection != 1)) {
            throw std::runtime_error("invalid scored policy");
        }
        layer->scoring[item.projection] = item;
        layer->has_scoring[item.projection] = true;
    }'''),

(r'''    if (mode == Mode::adaptive || probing()) {
        monitor = std::thread(watch_hardware);''',
r'''    if (mode == Mode::adaptive || mode == Mode::scored || probing()) {
        monitor = std::thread(watch_hardware);'''),

(r'''        nm_p01_guard(1, .04, 2, .03) || nm_p01_guard(NAN, .01, 2, .03)) {''',
r'''        nm_p01_guard(1, .04, 2, .03) || nm_p01_guard(NAN, .01, 2, .03) ||
        !nm_p01_score(1.5, 1.0, 0.0, 20) || nm_p01_score(1.5, 1.0, 0.1, 20) ||
        nm_p01_score(1.5, 1.0, NAN, 20)) {'''),
]

EDITS["llm/kernels.mlir"] = [
(r'''  func.func @nm_p01_dot(''',
r'''  // Score of the 8-bit path: fast * (1 - error)^k, compared with the FP32 path's score.
  func.func @nm_p01_score(%fast: f64, %slow: f64, %error: f64, %k: index) -> i32 {
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    %unit = arith.constant 1.0 : f64
    %keep = arith.subf %unit, %error : f64
    %accuracy = scf.for %i = %zero to %k step %one iter_args(%acc = %unit) -> f64 {
      %next = arith.mulf %acc, %keep : f64
      scf.yield %next : f64
    }
    %score = arith.mulf %fast, %accuracy : f64
    %better = arith.cmpf ogt, %score, %slow : f64
    %result = arith.extui %better : i1 to i32
    return %result : i32
  }

  func.func @nm_p01_dot('''),
]

EDITS["llm/runner.cpp"] = [
(r'''        {"probe", Mode::probe}, {"parallel-probe", Mode::parallel_probe}};''',
r'''        {"probe", Mode::probe}, {"parallel-probe", Mode::parallel_probe},
        {"scored", Mode::scored}};'''),

(r'''std::vector<int> pin_cpus(int threads) {''',
r'''std::vector<nm_llm::ScoredPolicy> read_scored(const std::string & path, const std::vector<int> & layers) {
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

std::vector<int> pin_cpus(int threads) {'''),

(r'''        nm_llm::configure(mode, layers, threads, policy, options.at("--stress"));''',
r'''        const auto scored = read_scored(options["--scored-policy"], layers);
        if (mode == Mode::scored && scored.empty())
            throw std::runtime_error("Scored mode requires a scored policy");
        nm_llm::configure(mode, layers, threads, policy, options.at("--stress"), scored);'''),
]

EDITS["tools/nm_cli.py"] = [
(r'''"llm-reference": ("llm_reference.py",)}''',
r'''"llm-reference": ("llm_reference.py",),
         "llm-scored": ("scored.py",)}'''),
]

def main():
    if (ROOT / "llm/multi.cpp").is_file():
        sys.exit("The scored inspector is already integrated. The historical patch does not apply to this branch.")
    done, problems = {}, []
    for name, edits in EDITS.items():
        path = ROOT / name
        if not path.is_file():
            problems.append(f"{name}: file not found")
            continue
        text = path.read_text(encoding="utf-8")
        for old, new in edits:
            if new in text:
                continue                       # already applied
            if text.count(old) != 1:
                problems.append(f"{name}: expected text found {text.count(old)} times: {old.splitlines()[0][:70]}")
                continue
            text = text.replace(old, new, 1)
        done[path] = text
    if problems:
        print("NOTHING CHANGED. Problems:\n  " + "\n  ".join(problems))
        sys.exit(1)
    for path, text in done.items():
        path.write_text(text, encoding="utf-8")
        print("patched", path.relative_to(ROOT))
    print("Done. Next: just build --model qwen3-4b")

if __name__ == "__main__":
    main()
