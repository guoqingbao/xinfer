#!/usr/bin/env bash
# Runs inside the selected NVIDIA devel image on a fresh GitHub runner.
set -euo pipefail

export DEBIAN_FRONTEND=noninteractive
sm="${CUDA_COMPUTE_CAP:?}"
arch=x64
features=cuda,nccl
case "$sm" in
  70|75) ;;
  80|89|90|100|120|121) features+=,flashinfer,cutlass ;;
  *) echo "Unsupported CUDA target sm$sm" >&2; exit 1 ;;
esac
if [[ "$sm" == 121 ]]; then arch=arm64; fi
tarball="xinfer-${VERSION:?}-linux-$arch-sm$sm.tar.gz"

apt-get update
# Focal's Git 2.25 cannot perform cudaforge's sparse dependency clones.
if grep -q '^VERSION_ID="20.04"' /etc/os-release; then
  apt-get install -y --no-install-recommends software-properties-common ca-certificates gnupg
  add-apt-repository -y ppa:git-core/ppa
  apt-get update
fi
apt-get install -y --no-install-recommends --allow-change-held-packages \
  libnccl-dev libnccl2 ca-certificates curl git clang libclang-dev \
  python3-dev python3-venv patchelf dpkg-dev perl make
rm -rf /var/lib/apt/lists/*

curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
source "$HOME/.cargo/env"
mkdir -p dist

case "$1" in
  cuda-binary)
    cargo install cargo-deb --locked
    cargo build --release --bin xinfer --features "$features"
    bash .github/scripts/bundle-binary-libs.sh target/release/xinfer target/release/lib
    cargo deb --no-build --output "dist/xinfer-linux-$arch-sm$sm.deb"
    tar -czf "dist/$tarball" -C target/release xinfer lib
    ;;
  cuda-wheel)
    # Use the packaged executable for this exact SM. build.sh changes the
    # copied CLI's RPATH and strips FlashInfer from the Python extension.
    tar -xzf "prebuilt/$tarball" -C prebuilt xinfer
    python3 -m venv /tmp/wheel-env
    source /tmp/wheel-env/bin/activate
    python -m pip install --no-cache-dir --upgrade pip
    python -m pip install --no-cache-dir maturin patchelf cffi
    XINFER_PREBUILT_BIN=prebuilt/xinfer ./build.sh --release --features "$features,python"
    mkdir -p dist/wheels
    for wheel in target/wheels/*.whl; do
      base="${wheel##*/}"
      cp "$wheel" "dist/wheels/${base/-cp/-$sm-cp}"
    done
    ;;
  *) echo "Unknown CUDA build job: $1" >&2; exit 1 ;;
esac
