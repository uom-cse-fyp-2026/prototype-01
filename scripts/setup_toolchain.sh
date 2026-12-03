#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ $# -ne 0 || "$(uname -s)" != Linux || "$(uname -m)" != x86_64 ]]; then
  echo "Run just setup on x86-64 Linux." >&2
  exit 2
fi

bootstrap="$root/.deps/bootstrap"
mamba="$bootstrap/bin/micromamba"
toolchain="$root/.deps/toolchain"
export MAMBA_ROOT_PREFIX="$root/.deps/mamba-root"
mkdir -p "$bootstrap"
exec 9>"$bootstrap/setup.lock"
flock -x 9
if [[ ! -x "$mamba" ]]; then
  curl --proto '=https' --fail --location --retry 3 \
    'https://micro.mamba.pm/api/micromamba/linux-64/2.0.5' \
    -o "$bootstrap/micromamba.tar.bz2"
  tar -xjf "$bootstrap/micromamba.tar.bz2" -C "$bootstrap" bin/micromamba
fi

spec="$root/configs/host-environment.yml"
spec_hash="$(sha256sum "$spec" | cut -d' ' -f1)"
stamp="$bootstrap/toolchain-spec.sha256"
lockfile="$bootstrap/toolchain-explicit.txt"
if [[ ! -x "$toolchain/bin/mlir-opt" || ! -x "$toolchain/bin/python" ||
      ! -f "$stamp" || "$(cat "$stamp")" != "$spec_hash" ]]; then
  action=create
  [[ ! -f "$toolchain/conda-meta/history" ]] || action=install
  "$mamba" --no-rc "$action" --yes --prefix "$toolchain" \
    --override-channels --channel conda-forge --strict-channel-priority --file "$spec"
fi
for tool in python cmake ninja mlir-opt mlir-translate llc-22; do
  "$toolchain/bin/$tool" --version
done
"$mamba" --no-rc env export --prefix "$toolchain" --explicit > "$lockfile.tmp"
mv "$lockfile.tmp" "$lockfile"
printf '%s\n' "$spec_hash" > "$stamp"
echo "Prototype 01 toolchain is ready for just build."
