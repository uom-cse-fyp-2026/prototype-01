#!/usr/bin/env python3
"""Make the inspector measure the whole input once (worker 0 only).
Run from the repo root:  python3 tools/apply_worker_fix.py
Nothing is changed unless the expected text is found."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "llm/inspector.cpp"
OLD = r'''void prepare_activation(ggml_tensor * dst, int worker, int workers, void * userdata) {
    auto & state = *static_cast<Layer *>(userdata);
'''
NEW = r'''void prepare_activation(ggml_tensor * dst, int worker, int workers, void * userdata) {
    auto & state = *static_cast<Layer *>(userdata);
    // ggml calls this function on every thread (worker = 0..workers-1). A single-worker inspector must
    // measure the whole input once: worker 0 does all the work and the other threads return at once.
    if (mode != Mode::parallel_probe) {
        if (worker != 0) return;
        workers = 1;
    }
'''

def main():
    text = PATH.read_text(encoding="utf-8")
    if NEW in text:
        print("already applied")
        return
    if text.count(OLD) != 1:
        print(f"NOTHING CHANGED: expected text found {text.count(OLD)} times")
        sys.exit(1)
    PATH.write_text(text.replace(OLD, NEW, 1), encoding="utf-8")
    print("patched llm/inspector.cpp. Next: just build --model qwen3-0.6b")

if __name__ == "__main__":
    main()
