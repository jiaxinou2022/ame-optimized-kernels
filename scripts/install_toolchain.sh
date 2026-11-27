#!/usr/bin/env bash
# Latest official release checked on 2026-11-22; pin assets for reproducibility.
set -euo pipefail
ame_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ame_root=$(cd -- "$ame_dir/.." && pwd)
ame_root=${AME_DEPS_ROOT:-"$ame_root/deps"}
ame_downloads="$ame_root/toolchains/downloads"
mkdir -p "$ame_downloads"
ame_url=https://github.com/buddy-compiler/buddy-mlir/releases/download/release/v0.1.7

install_archive() {
  local name=$1 file=$2 digest=$3
  local destination="$ame_root/toolchains/$name"
  local archive="$ame_downloads/$file"
  if [[ -f "$destination/.ame-release-sha256" ]] && \
      [[ $(cat "$destination/.ame-release-sha256") == "$digest" ]]; then
    echo "Already installed: $destination"
    return
  fi
  if [[ -e "$destination" ]]; then
    echo "Existing unverified directory: $destination; choose a separate installation directory."
    return 1
  fi
  if [[ ! -f "$archive" ]] || ! printf '%s  %s\n' "$digest" "$archive" | sha256sum -c -; then
    curl -fL --retry 3 --connect-timeout 20 "$ame_url/$file" -o "$archive"
  fi
  printf '%s  %s\n' "$digest" "$archive" | sha256sum -c -
  local staging
  staging=$(mktemp -d "$ame_root/toolchains/.install-ame.XXXXXX")
  tar -xzf "$archive" -C "$staging"
  printf '%s\n' "$digest" > "$staging/.ame-release-sha256"
  mv "$staging" "$destination"
}

install_archive buddy-0.1.7 \
  buddy-0.1.7-cp312-abi3-manylinux_2_28_x86_64.tar.gz \
  6a32d69c298bc63d1ce6bc616eee9245f1ff77a65f70048bddb26f11e0b71d6b
install_archive llvm-24.0.0git-v0.1.7 \
  llvm-24.0.0git-cp312-abi3-manylinux_2_28_x86_64.tar.gz \
  5c1d355ff1e438fcf78de4b27371a94ad8e05df40f71245f101b397c666e29f0
source "$ame_dir/env.sh"
buddy-opt --version
clang --version
