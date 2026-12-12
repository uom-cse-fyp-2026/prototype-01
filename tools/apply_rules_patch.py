#!/usr/bin/env python3
"""Let the optimized inspector use either decision: the old rules or the score.
Run from the repo root:  python3 tools/apply_rules_patch.py
Nothing is changed unless every expected piece of text is found."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "llm/inspector.cpp"

EDITS = [
(r'''bool force_ineligible = false;''',
 r'''bool force_ineligible = false;
bool decision_rules = false;'''),

(r'''// Stage 3, risk: predicted error of 8-bit from the input rounding loss.''',
 r'''// Old rule-based eligibility (prototype 01): policy enabled, machine state known, 8-bit measured cheaper.
bool rules_eligible(const Layer & state, int p, int hardware) {
    const auto & policy = state.policy[p];
    const double ratio = hardware == 0 ? policy.normal_ratio : policy.contended_ratio;
    return !force_ineligible && policy.enabled && (hardware == 0 || hardware == 1) && ratio > 0.0 && ratio <= .95;
}

// Stage 3, risk: predicted error of 8-bit from the input rounding loss.'''),

(r'''        const bool eligible[2] = {is_eligible(state, 0, hardware), is_eligible(state, 1, hardware)};
        if (!eligible[0] && !eligible[1]) {
            ++descriptor_skips;
            return;
        }
        extract();
        for (int p = 0; p < 2; ++p) {
            chosen[p] = eligible[p] && eight_bit_wins(state, p, hardware, predict_error(state, p, result));
        }
        return;''',
 r'''        const bool eligible[2] = {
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
        return;'''),

(r'''    force_ineligible = std::getenv("NM_FORCE_INELIGIBLE") != nullptr;''',
 r'''    force_ineligible = std::getenv("NM_FORCE_INELIGIBLE") != nullptr;
    if (const char * decision = std::getenv("NM_DECISION")) {
        const std::string text(decision);
        if (text == "rules") decision_rules = true;
        else if (text != "score") throw std::runtime_error("NM_DECISION must be rules or score");
        if (decision_rules && inspector_kind != Inspector::optimized)
            throw std::runtime_error("NM_DECISION=rules needs NM_INSPECTOR=optimized");
    }'''),
]

CLI = ROOT / "tools/nm_cli.py"
CLI_OLD = r'''"llm-inspectors": ("inspectors.py",)}'''
CLI_NEW = r'''"llm-inspectors": ("inspectors.py",),
         "llm-final": ("final.py",)}'''

def main():
    cli = CLI.read_text(encoding="utf-8")
    if CLI_NEW not in cli:
        if cli.count(CLI_OLD) != 1:
            print("NOTHING CHANGED. tools/nm_cli.py: llm-inspectors entry not found")
            sys.exit(1)
        CLI.write_text(cli.replace(CLI_OLD, CLI_NEW, 1), encoding="utf-8")
        print("patched tools/nm_cli.py")
    text = PATH.read_text(encoding="utf-8")
    problems = []
    for old, new in EDITS:
        if new in text:
            continue
        if text.count(old) != 1:
            problems.append(f"expected text found {text.count(old)} times: {old.splitlines()[0][:70]}")
            continue
        text = text.replace(old, new, 1)
    if problems:
        print("NOTHING CHANGED. Problems:\n  " + "\n  ".join(problems))
        sys.exit(1)
    PATH.write_text(text, encoding="utf-8")
    print("patched llm/inspector.cpp. Next: add tools/final.py, then just build --model qwen3-0.6b")

if __name__ == "__main__":
    main()
