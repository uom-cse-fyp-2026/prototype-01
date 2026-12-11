#!/usr/bin/env python3
"""Add the five inspector structures (unified, eager, selective, optimized, cached)
to the score-based inspector. Run from the repo root:
    python3 tools/apply_inspector_patch.py
Nothing is changed unless every expected piece of text is found."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EDITS = {}

DEFS = r'''enum class Inspector { unified, eager, selective, optimized, cached };
Inspector inspector_kind = Inspector::unified;
bool force_ineligible = false;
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
        const bool eligible[2] = {is_eligible(state, 0, hardware), is_eligible(state, 1, hardware)};
        if (!eligible[0] && !eligible[1]) {
            ++descriptor_skips;
            return;
        }
        extract();
        for (int p = 0; p < 2; ++p) {
            chosen[p] = eligible[p] && eight_bit_wins(state, p, hardware, predict_error(state, p, result));
        }
        return;
    }
    Context context{state, hardware, result, std::function<void()>(extract)};
    run_hierarchical(context, inspector_kind != Inspector::eager, inspector_kind == Inspector::cached);
    for (int p = 0; p < 2; ++p) chosen[p] = context.eligible[p] && context.wins[p];
}

'''

EDITS["llm/inspector.cpp"] = [
(r'''#include <fstream>''', r'''#include <fstream>
#include <functional>'''),

(r'''    bool has_scoring[2]{};''', r'''    bool has_scoring[2]{};
    struct EligibilityEntry {
        bool valid = false;
        int hardware = 0;
        bool forced = false;
        bool first = false;
        bool second = false;
        bool value = false;
    } eligibility_cache;'''),

(r'''void prepare_activation(ggml_tensor * dst, int worker, int workers, void * userdata) {''',
 DEFS + r'''void prepare_activation(ggml_tensor * dst, int worker, int workers, void * userdata) {'''),

(r'''    for (int offset = worker * QK_K; offset < state.width; offset += workers * QK_K) {''',
 r'''    bool chosen[2] = {false, false};
    const auto extract = [&]() {
    for (int offset = worker * QK_K; offset < state.width; offset += workers * QK_K) {'''),

(r'''        result.peak = std::max(result.peak, part.peak);
    }
    result.us = elapsed(start);''',
 r'''        result.peak = std::max(result.peak, part.peak);
    }
    };
    if (mode == Mode::scored) {
        run_inspector(state, hardware, result, extract, chosen);
    } else {
        extract();
    }
    result.us = elapsed(start);'''),

(r'''        if (mode == Mode::scored) {
            const auto & item = state.scoring[p];
            const double raw = item.slope * relative_residual(result) + item.intercept;
            const double error = std::min(std::max(raw, 0.0), 1.0);
            const bool busy = hardware == 1;
            state.selected[p] = (hardware == 0 || hardware == 1) && state.has_scoring[p] &&
                nm_p01_score(busy ? item.fast_contended : item.fast_normal,
                             busy ? item.slow_contended : item.slow_normal,
                             error, item.k) != 0;
            continue;
        }''',
 r'''        if (mode == Mode::scored) {
            state.selected[p] = chosen[p];
            continue;
        }'''),

(r'''    stress_case = stress;''',
 r'''    stress_case = stress;
    if (const char * kind = std::getenv("NM_INSPECTOR")) {
        const std::string text(kind);
        if (text == "unified") inspector_kind = Inspector::unified;
        else if (text == "eager") inspector_kind = Inspector::eager;
        else if (text == "selective") inspector_kind = Inspector::selective;
        else if (text == "optimized") inspector_kind = Inspector::optimized;
        else if (text == "cached") inspector_kind = Inspector::cached;
        else throw std::runtime_error("NM_INSPECTOR must be unified, eager, selective, optimized or cached");
    }
    force_ineligible = std::getenv("NM_FORCE_INELIGIBLE") != nullptr;'''),

(r'''    if (monitor.joinable()) monitor.join();''',
 r'''    if (monitor.joinable()) monitor.join();
    if (mode == Mode::scored) {
        std::fprintf(stderr, "inspector_stats\t%s\t%llu\t%llu\t%llu\t%llu\n", inspector_name(),
                     static_cast<unsigned long long>(inspector_calls.load()),
                     static_cast<unsigned long long>(descriptor_skips.load()),
                     static_cast<unsigned long long>(cache_hits.load()),
                     static_cast<unsigned long long>(cache_misses.load()));
    }'''),
]

EDITS["tools/scored.py"] = [
(r'''def run_native(args, mode, requests, stress="clean", old=None, scored=None, keep=None):''',
 r'''def run_native(args, mode, requests, stress="clean", old=None, scored=None, keep=None, env=None):'''),
(r'''            result = subprocess.run(list(map(str, command)), stdout=stream, stderr=subprocess.PIPE, text=True)
        if result.returncode:''',
 r'''            result = subprocess.run(list(map(str, command)), stdout=stream, stderr=subprocess.PIPE, text=True,
                                    env={**os.environ, **(env or {})})
        run_native.stderr = result.stderr
        if result.returncode:'''),
]

EDITS["tools/nm_cli.py"] = [
(r'''"llm-scored": ("scored.py",)}''',
 r'''"llm-scored": ("scored.py",),
         "llm-inspectors": ("inspectors.py",)}'''),
]

def main():
    done, problems = {}, []
    for name, edits in EDITS.items():
        path = ROOT / name
        if not path.is_file():
            problems.append(f"{name}: file not found")
            continue
        text = path.read_text(encoding="utf-8")
        for old, new in edits:
            if new in text:
                continue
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
    print("Done. Next: add tools/inspectors.py, then just build --model qwen3-0.6b")

if __name__ == "__main__":
    main()
