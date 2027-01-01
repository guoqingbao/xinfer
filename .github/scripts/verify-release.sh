#!/usr/bin/env bash
# Run from the merged artifact directory before publishing any release asset.
set -euo pipefail
: "${VERSION:?}"
shopt -s nullglob

require_package() {
  local target=$1
  shift
  if [[ $# != 1 || ! -s "${1:-}" ]]; then
    echo "Expected one nonempty $target package for $VERSION, found: $*" >&2
    exit 1
  fi
}

for sm in 70 75 80 89 90 100 120 121; do
  arch=x64
  deb_arch=amd64
  platform=x86_64
  if [[ "$sm" == 121 ]]; then
    arch=arm64
    deb_arch=arm64
    platform=aarch64
  fi
  target="linux-$arch-sm$sm"
  require_package "$target tar" "xinfer-$VERSION-$target.tar.gz"
  require_package "$target deb" "xinfer-$target.deb"
  # Debian filenames don't carry a version. Check the actual control fields.
  deb_version=$(dpkg-deb -f "xinfer-$target.deb" Version)
  if [[ "${deb_version%%-*}" != "$VERSION" || $(dpkg-deb -f "xinfer-$target.deb" Architecture) != "$deb_arch" ]]; then
    echo "Expected xinfer-$target.deb for $VERSION ($deb_arch)" >&2
    exit 1
  fi
  wheel=(wheels/"xinfer-$VERSION-$sm"-cp*linux*_"$platform".whl)
  require_package "$target wheel" "${wheel[@]}"
  unzip -Z1 "${wheel[0]}" xinfer/xinfer >/dev/null
done
require_package "Metal tar" "xinfer-$VERSION-darwin-arm64-metal.tar.gz"
dmg=(*.dmg)
require_package "Metal disk image" "${dmg[@]}"
case "${dmg[0]}" in
  "xinfer-desktop-$VERSION-darwin-arm64-metal.dmg"|"xinfer-desktop-$VERSION-darwin-arm64-metal-adhoc.dmg") ;;
  *) echo "Unexpected Metal disk image: ${dmg[0]}" >&2; exit 1 ;;
esac
require_package "Metal wheel" wheels/"xinfer-$VERSION"-cp*macosx*_arm64.whl

for wheel in wheels/*.whl; do
  unzip -Z1 "$wheel" xinfer/server.py >/dev/null
done

require_package "Windows CUDA runtime" xinfer-cuda-*-windows-x64.zip
runtime=(xinfer-cuda-*-windows-x64.zip)
unzip -tq "$runtime"
for file in CUDA-LICENSE.txt cudart64_13.dll cublas64_13.dll cublasLt64_13.dll \
            curand64_10.dll nvJitLink_130_0.dll nvrtc64_130_0.dll nvrtc-builtins64_130.dll; do
  unzip -Z1 "$runtime" "$file" >/dev/null
done
for sm in 75 86 89 120; do
  zip="xinfer-$VERSION-windows-x64-sm$sm.zip"
  require_package "Windows SM $sm" "$zip"
  unzip -tq "$zip"
  for file in xinfer.exe LICENSE.txt cuda-runtime.json; do
    unzip -Z1 "$zip" "$file" >/dev/null
  done
  if unzip -Z1 "$zip" '*.dll' >/dev/null 2>&1; then
    echo "Unexpected CUDA DLL in $zip" >&2
    exit 1
  fi
  unzip -p "$zip" cuda-runtime.json | jq -e --arg name "$runtime" '.archive == $name' >/dev/null
  cmp <(unzip -p "$zip" cuda-runtime.json) <(unzip -p "xinfer-$VERSION-windows-x64-sm75.zip" cuda-runtime.json)
  unzip -p "$zip" build.txt | grep -Fq "SM $sm,"
done

packages=(*.tar.gz *.deb *.dmg *.zip wheels/*.whl)
if (( ${#packages[@]} != 32 )); then
  echo "Unexpected release files: ${packages[*]}" >&2
  exit 1
fi
