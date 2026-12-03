NM_PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NM_TOOLCHAIN="$NM_PROJECT_ROOT/.deps/toolchain"
NM_MICROMAMBA="$NM_PROJECT_ROOT/.deps/bootstrap/bin/micromamba"

if [[ -x "$NM_MICROMAMBA" && -x "$NM_TOOLCHAIN/bin/python" ]]; then
  export MAMBA_ROOT_PREFIX="$NM_PROJECT_ROOT/.deps/mamba-root"
  eval "$("$NM_MICROMAMBA" shell hook --shell bash)"
  micromamba activate "$NM_TOOLCHAIN"
  export NM_LLVM_BIN="${NM_LLVM_BIN:-$NM_TOOLCHAIN/bin}"
fi

export NM_PYTHON="${NM_PYTHON:-$(command -v python3)}"
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$NM_PROJECT_ROOT/.deps/pip-cache}"
