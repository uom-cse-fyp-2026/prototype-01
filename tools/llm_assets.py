#!/usr/bin/env python3
"""Build the model-independent native runner and prepare its pinned assets."""

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import inspect
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
CATALOG = json.loads((ROOT / "configs/llm-models.json").read_text(encoding="utf-8"))
MODELS = {
    alias: {**model, "all_layers": model["projections"] == "all",
            "projections": list(range(model["layers"])) if model["projections"] == "all" else model["projections"]}
    for alias, model in CATALOG["models"].items()
}
DEPS = ROOT / ".deps"
BUILD = ROOT / os.environ.get("NM_LLM_BUILD_DIR", "build/llm")
BINARY = BUILD / "bin/nm-llm"
WEIGHT_VARIANTS = ("wfp32", "w8", "w6", "w3", "w2")


def projection_names(model):
    for layer in model["projections"]:
        for projection in ("up", "gate"):
            yield f"model.layers.{layer}.mlp.{projection}_proj.weight", f"blk.{layer}.ffn_{projection}.weight"


def validate_safetensors(path, model):
    remaining = {name for name, _ in projection_names(model)}
    for name in weight_files(path):
        file = path / name
        with file.open("rb") as stream:
            length = int.from_bytes(stream.read(8), "little")
            payload_size = file.stat().st_size - 8 - length
            if not 0 < length <= 100_000_000 or payload_size <= 0:
                raise ValueError(f"Invalid Safetensors header length in {name}")
            headers = json.loads(stream.read(length))
        spans = []
        for tensor, info in headers.items():
            if tensor == "__metadata__":
                continue
            first, last = info["data_offsets"]
            if not 0 <= first <= last <= payload_size:
                raise ValueError(f"Invalid Safetensors offset for {tensor} in {name}")
            spans.append((first, last))
            if tensor in remaining:
                shape = [model["intermediate"], model["hidden"]]
                if info["shape"] != shape or info["dtype"] != "BF16" or last - first != 2 * shape[0] * shape[1]:
                    raise ValueError(f"Incompatible checkpoint projection {tensor}")
                remaining.remove(tensor)
        end = 0
        for first, last in sorted(spans):
            if first != end:
                raise ValueError(f"Noncontiguous tensor data in {name}")
            end = last
        if end != payload_size:
            raise ValueError(f"Incomplete Safetensors payload in {name}")
    if remaining:
        raise ValueError(f"Missing checkpoint projections: {', '.join(sorted(remaining))}")


def log(message):
    print(message, file=sys.stderr, flush=True)


def run(args, **kwargs):
    argv = list(map(str, args))
    log("+ " + " ".join(argv))
    return subprocess.run(argv, check=True, **kwargs)


def sha_file(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


@contextmanager
def locked(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as fp:
        temp = Path(fp.name)
        json.dump(value, fp, indent=2, allow_nan=False)
        fp.write("\n")
    try:
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def install_hook(source):
    path = source / "src/llama-graph.cpp"
    text = path.read_text(encoding="utf-8")
    ffn = text.index("ggml_tensor * llm_graph_context::build_ffn(")
    before, after = text[:ffn], text[ffn:]
    up = "    ggml_tensor * tmp = up ? build_lora_mm(up, cur) : cur;"
    gate = "                    cur = build_lora_mm(gate, cur);"
    if after.count(up) != 1 or after.count(gate) != 1:
        raise RuntimeError("Pinned llama.cpp FFN hook contract changed")
    after = after.replace(up, """    ggml_tensor * tmp = nullptr;
    ggml_tensor * nm_gate = nullptr;
    if (n_tokens == 1 && type_gate == LLM_FFN_PAR && type_op == LLM_FFN_SILU &&
            !up_b && !gate_b && !act_scales && (!loras || loras->empty())) {
        nm_llm::append_ffn(ctx0, cur, up, gate, il, tmp, nm_gate);
    }
    if (!tmp) {
        tmp = up ? build_lora_mm(up, cur) : cur;
    }""", 1).replace(gate, "                    cur = nm_gate ? nm_gate : build_lora_mm(gate, cur);", 1)
    path.write_text('#include "inspector.hpp"\n' + before + after, encoding="utf-8")


def source_tree():
    revision = CATALOG["llama_cpp"]
    patch = hashlib.sha256(inspect.getsource(install_hook).encode()).hexdigest()[:16]
    target = DEPS / f"llama-patched-{revision}-{patch}"
    archive = DEPS / "llama-upstream.tar.gz"
    with locked(DEPS / "llama-source.lock"):
        if (target / ".nm-ready").is_file():
            return target
        if not archive.is_file() or sha_file(archive) != CATALOG["llama_archive_sha256"]:
            with tempfile.TemporaryDirectory(dir=DEPS) as directory:
                pending = Path(directory) / "llama.tar.gz"
                url = f"https://codeload.github.com/ggml-org/llama.cpp/tar.gz/{revision}"
                log(f"Downloading llama.cpp {revision}")
                with urllib.request.urlopen(url, timeout=60) as response, pending.open("wb") as output:
                    shutil.copyfileobj(response, output)
                if sha_file(pending) != CATALOG["llama_archive_sha256"]:
                    raise RuntimeError("llama.cpp archive digest mismatch")
                pending.replace(archive)
        with tempfile.TemporaryDirectory(dir=DEPS) as directory:
            with tarfile.open(archive, "r:gz") as bundle:
                bundle.extractall(directory, filter="data")
            clean = Path(directory) / f"llama.cpp-{revision}"
            install_hook(clean)
            (clean / ".nm-ready").touch()
            clean.rename(target)
    return target


def model_python(convert=False):
    flavor = "convert" if convert else "fetch"
    requirements_key = CATALOG["llama_cpp"][:12] if convert else "hub036"
    environment = DEPS / "llm-envs" / f"{flavor}-{requirements_key}-py{sys.version_info.major}.{sys.version_info.minor}"
    python = environment / "bin/python"
    with locked(environment / "install.lock"):
        if not (environment / ".nm-ready").is_file() or not python.is_file():
            run([sys.executable, "-m", "venv", environment])
            command = [python, "-m", "pip", "install", "--disable-pip-version-check"]
            command.append("huggingface-hub==0.36.0")
            if convert:
                source = source_tree()
                torch = "torch==2.11.0" if sys.version_info < (3, 15) else "torch==2.15.0"
                run([python, "-m", "pip", "install", "--disable-pip-version-check",
                     "--index-url", "https://download.pytorch.org/whl/cpu", torch], stdout=sys.stderr)
                command.extend(["-r", source / "requirements/requirements-convert_hf_to_gguf.txt",
                                "safetensors==0.7.0", "pyyaml==6.0.3", "tqdm==4.67.3"])
            run(command, stdout=sys.stderr)
            (environment / ".nm-ready").touch()
    return python


def fetch_model(alias):
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    model = MODELS[alias]
    options = dict(repo_id=model["repo"], revision=model["revision"], cache_dir=DEPS / "huggingface/hub",
                   token=False)
    with locked(DEPS / "llm-assets" / alias / "fetch.lock"):
        try:
            path = Path(snapshot_download(**options, local_files_only=True))
            validate_snapshot(path, alias)
            return path
        except (LocalEntryNotFoundError, FileNotFoundError):
            log(f"Downloading {alias} at {model['revision']}")
        workers = int(os.environ.get("NM_MODEL_DOWNLOAD_WORKERS", "5"))
        if workers < 1:
            raise ValueError("NM_MODEL_DOWNLOAD_WORKERS must be positive")
        metadata = ["*.json", "tokenizer.model*", "merges.txt", "vocab.txt", "LICENSE*"]
        path = Path(snapshot_download(**options, allow_patterns=metadata, max_workers=workers))
        path = Path(snapshot_download(**options, allow_patterns=[*metadata, *weight_files(path)], max_workers=workers))
        validate_snapshot(path, alias)
        return path


def weight_files(path):
    index = path / "model.safetensors.index.json"
    return (sorted(set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values()))
            if index.is_file() else ["model.safetensors"])


def validate_snapshot(path, alias):
    model = MODELS[alias]
    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    if (model["architecture"] not in config["architectures"] or
            (config["hidden_size"], config["intermediate_size"], config["num_hidden_layers"]) !=
            (model["hidden"], model["intermediate"], model["layers"])):
        raise ValueError(f"{alias} model configuration does not match the catalog")
    for name in (*model["tokenizer"], *weight_files(path)):
        file = path / name
        if not file.is_file() or file.stat().st_size == 0:
            raise FileNotFoundError(f"Missing {alias} asset: {name}")
    if "checkpoint" in model:
        differences = [key for key, expected in model["checkpoint"].items() if config.get(key) != expected]
        if differences:
            raise ValueError(f"{alias} checkpoint disagrees with catalog: {', '.join(differences)}")
        validate_safetensors(path, model)


def request_snapshot(alias):
    python = model_python()
    return Path(subprocess.check_output([python, __file__, "_fetch", alias], text=True).strip())


def build(args):
    if args.jobs < 1:
        raise ValueError("--jobs must be positive")
    models = list(dict.fromkeys(args.model))
    downloader = (subprocess.Popen([model_python(), __file__, "_prefetch", *models])
                  if models else None)
    try:
        with locked(DEPS / "llm-build.lock"):
            source = source_tree()
            equivalents = [*args.cmake_option]
            if args.llvm_bin:
                equivalents.append(f"-DNM_LLVM_BIN={args.llvm_bin}")
            run(["cmake", "-S", ROOT / "llm", "-B", BUILD, "-G", "Ninja",
                 "-DCMAKE_BUILD_TYPE=Release", f"-DNM_LLAMA_SOURCE={source}", *equivalents])
            run(["cmake", "--build", BUILD, "--parallel", args.jobs,
                 "--target", "nm-llm", "llama-quantize"])
    finally:
        if downloader is not None:
            returncode = downloader.wait()
            if returncode:
                log("Checkpoint prefetch failed. Completed downloads and native objects are retained.")
    if downloader is not None and returncode:
        raise RuntimeError("Native build completed but one or more model downloads failed")


def prepare(alias):
    if not BINARY.is_file():
        raise FileNotFoundError(f"Missing native binary {BINARY}. Run just build first.")
    model = MODELS[alias]
    recipe = {"revision": model["revision"], "llama_cpp": CATALOG["llama_cpp"],
              "bf16": True, "quantization": "Q4_K_M", "projection_type": "q4_k",
              "projection_layers": model["projections"]}
    key = hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()[:16]
    directory = DEPS / "llm-assets" / alias / key
    reference, deployment = directory / "reference-bf16.gguf", directory / "deployment-q4.gguf"
    manifest_path = directory / "assets.json"
    with locked(directory / "prepare.lock"):
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            def unchanged(path):
                entry = manifest["assets"][path.name]
                return (valid_gguf(path) and path.stat().st_size == entry["bytes"] and
                        path.stat().st_mtime_ns == entry.get("mtime_ns"))
            if manifest["recipe"] == recipe and all(map(unchanged, (reference, deployment))):
                return reference, deployment, manifest
            # Only reuse an altered artifact if its bytes still match the recorded copy.
            for asset in (reference, deployment):
                if not unchanged(asset) and asset.exists():
                    if sha_file(asset) != manifest["assets"][asset.name]["sha256"]:
                        asset.unlink()
                        if asset == reference:
                            deployment.unlink(missing_ok=True)
        snapshot = request_snapshot(alias)
        source = source_tree()
        with tempfile.TemporaryDirectory(dir=directory) as staging:
            pending = Path(staging) / "model.gguf"
            if not valid_gguf(reference):
                run([model_python(convert=True), source / "convert_hf_to_gguf.py", snapshot,
                     "--outfile", pending, "--outtype", "bf16"], stdout=sys.stderr)
                publish_gguf(pending, reference)
            if not valid_gguf(deployment):
                selected = "|".join(map(str, model["projections"]))
                tensor_type = rf"^blk\.({selected})\.ffn_(up|gate)\.weight$=q4_k"
                run([BUILD / "bin/llama-quantize", "--tensor-type", tensor_type,
                     reference, pending, "Q4_K_M"], stdout=sys.stderr)
                publish_gguf(pending, deployment)
        manifest = {"model": alias, "recipe": recipe, "assets": {
            path.name: {"bytes": path.stat().st_size, "mtime_ns": path.stat().st_mtime_ns,
                        "sha256": sha_file(path)}
            for path in (reference, deployment)}}
        atomic_json(manifest_path, manifest)
        return reference, deployment, manifest


def valid_gguf(path):
    if not path.is_file() or path.stat().st_size < 32:
        return False
    with path.open("rb") as data:
        return data.read(4) == b"GGUF"


def publish_gguf(pending, destination):
    if not valid_gguf(pending):
        raise ValueError(f"Invalid converted asset {pending}")
    pending.replace(destination)


def export_projection_reference(alias, snapshot, destination, llama_source):
    """Export original checkpoint matrices as F32, before any GGUF model conversion."""
    from safetensors import safe_open
    import torch

    sys.path.insert(0, str(llama_source / "gguf-py"))
    from gguf import GGUFWriter

    config = MODELS[alias]
    index = snapshot / "model.safetensors.index.json"
    files = json.loads(index.read_text(encoding="utf-8"))["weight_map"] if index.is_file() else None
    selected = {}
    for name, gguf_name in projection_names(config):
        shard = files[name] if files is not None else "model.safetensors"
        selected.setdefault(shard, []).append((name, gguf_name))
    writer = GGUFWriter(destination, "nm-projections", use_temp_file=True)
    try:
        for shard, tensors in sorted(selected.items()):
            with safe_open(snapshot / shard, framework="pt", device="cpu") as source:
                for name, gguf_name in tensors:
                    weight = source.get_tensor(name)
                    if (tuple(weight.shape) != (config["intermediate"], config["hidden"]) or
                            weight.dtype not in (torch.float32, torch.float16, torch.bfloat16)):
                        raise ValueError(f"Unsupported original checkpoint tensor {name}")
                    writer.add_tensor(gguf_name, weight.float().contiguous().numpy())
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
    finally:
        writer.close()


def variant_recipe(alias, deployment_manifest):
    config = MODELS[alias]
    return {"schema": 1, "model": alias, "revision": config["revision"], "llama_cpp": CATALOG["llama_cpp"],
            "deployment_sha256": deployment_manifest["assets"]["deployment-q4.gguf"]["sha256"],
            "layers": config["projections"], "hidden": config["hidden"], "ffn": config["intermediate"]}


def prepare_variants(alias, deployment_manifest, *, measure_preparation=False):
    config = MODELS[alias]
    recipe = variant_recipe(alias, deployment_manifest)
    key = hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()
    directory = DEPS / "llm-assets" / alias / f"variants-{key[:20]}"
    manifest_path = directory / "variants.json"
    names = [f"{weight}.gguf" for weight in WEIGHT_VARIANTS]
    with locked(directory / "variants.lock"):
        cached = None
        if manifest_path.is_file():
            stored = json.loads(manifest_path.read_text(encoding="utf-8"))
            if (stored["recipe"] == recipe and set(stored["assets"]) == set(names) and
                    all(valid_gguf(directory / name) and
                        (directory / name).stat().st_size == stored["assets"][name]["bytes"] and
                        (directory / name).stat().st_mtime_ns == stored["assets"][name]["mtime_ns"]
                        for name in names)):
                cached = stored
        time_available = Path("/usr/bin/time").is_file()
        if cached and (not measure_preparation or not time_available or
                       all(cached.get("offline_preparation_peak_rss_bytes", {}).get(stage) is not None
                           for stage in ("export", "pack"))):
            return directory, cached
        snapshot = request_snapshot(alias)
        source = source_tree()
        with tempfile.TemporaryDirectory(dir=directory) as temporary:
            staging = Path(temporary)
            selected = staging / "original-f32.gguf"
            stages = {
                "export": [model_python(convert=True), __file__, "_export-projections", alias, snapshot, selected, source],
                "pack": [BINARY, "--pack-variants", selected, "--variant-dir", staging,
                         "--variant-id", key, "--layers", ",".join(map(str, config["projections"])),
                         "--width", config["hidden"], "--ffn-width", config["intermediate"]],
            }
            rss = {}
            for stage, command in stages.items():
                peak = staging / f"{stage}.rss"
                if time_available:
                    run(["/usr/bin/time", "-f", "%M", "-o", peak, *command])
                    rss[stage] = int(peak.read_text(encoding="ascii").strip()) * 1024
                else:
                    run(command)
                    rss[stage] = None
            if not cached:
                for name in names:
                    publish_gguf(staging / name, directory / name)
        if cached:
            cached["offline_preparation_peak_rss_bytes"] = rss
            atomic_json(manifest_path, cached)
            return directory, cached
        manifest = {"id": key, "recipe": recipe, "offline_preparation_peak_rss_bytes": rss, "assets": {
            name: {"bytes": (directory / name).stat().st_size, "mtime_ns": (directory / name).stat().st_mtime_ns,
                   "sha256": sha_file(directory / name)}
            for name in names}}
        atomic_json(manifest_path, manifest)
        return directory, manifest


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)
    native = commands.add_parser("build")
    native.add_argument("--model", action="append", choices=MODELS, default=[])
    native.add_argument("--jobs", type=int, default=int(os.environ.get("JOBS", "2")))
    native.add_argument("--llvm-bin", default=os.environ.get("NM_LLVM_BIN"))
    native.add_argument("--cmake-option", action="append", default=[], help=argparse.SUPPRESS)
    for name in ("_fetch", "_prefetch", "fetch"):
        sub = commands.add_parser(name)
        sub.add_argument("model", choices=MODELS, nargs="+" if name == "_prefetch" else None)
    export = commands.add_parser("_export-projections")
    export.add_argument("model", choices=MODELS)
    for name in ("snapshot", "destination", "llama_source"):
        export.add_argument(name, type=Path)
    return p


if __name__ == "__main__":
    args = parser().parse_args()
    try:
        if args.command == "build":
            build(args)
        elif args.command == "_fetch":
            print(fetch_model(args.model))
        elif args.command == "_export-projections":
            export_projection_reference(args.model, args.snapshot, args.destination, args.llama_source)
        elif args.command == "_prefetch":
            failed = []
            for alias in args.model:
                try:
                    fetch_model(alias)
                except Exception as error:
                    log(f"{alias}: {error}")
                    failed.append(alias)
            if failed:
                sys.exit(1)
        else:
            print(request_snapshot(args.model))
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        log(str(error))
        sys.exit(1)
