#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
src=desktop/macos
target="${CARGO_TARGET_DIR:-target}"
name=xInfer
output="$target/desktop"
flags=()
if [[ ${1:-} == --smoke ]]; then
  name=xInferSmoke
  output="$output/tests.noindex"
  flags=(-D SMOKE "$src/Smoke.swift")
fi
app="$output/$name.app"
mkdir -p "$app/Contents/MacOS" "$app/Contents/Resources"
engine="${XINFER_PREBUILT_BIN:-}"
if [[ -z "$engine" ]]; then
  cargo build --release --features metal --bin xinfer
  engine="$target/release/xinfer"
elif [[ ! -x "$engine" || ! -s "$engine" ]]; then
  echo "Missing or non-executable prebuilt xInfer CLI: $engine" >&2
  exit 1
fi
# Package exactly the chat assets used by the linked crate.
chat=$(cargo metadata --offline --format-version 1 --features metal --filter-platform "$(rustc -vV | sed -n 's/^host: //p')" |
  python3 -c 'import json,sys,os; print(os.path.dirname(next(p["manifest_path"] for p in json.load(sys.stdin)["packages"] if p["name"]=="rustchatui")))')
resources="$app/Contents/Resources"
rsync -a --delete "$chat/dist/" "$resources/Chat/"
cp "$chat/LICENSE.txt" "$resources/rustchatui-license.txt"
cp LICENSE.txt "$resources/"
cp "$engine" "$app/Contents/MacOS/xinfer-engine"
cp "$src/Info.plist" "$app/Contents/"
/usr/libexec/PlistBuddy -c "Set :CFBundleIdentifier com.xinfer.$name" "$app/Contents/Info.plist"
if [[ "$name" == xInferSmoke ]]; then
  /usr/libexec/PlistBuddy -c 'Set :CFBundleName xInfer Tests' "$app/Contents/Info.plist"
  /usr/libexec/PlistBuddy -c 'Add :CFBundleDisplayName string xInfer Tests' "$app/Contents/Info.plist"
fi
/usr/libexec/PlistBuddy -c "Set :CFBundleShortVersionString $(sed -n 's/^version = "\([^"]*\)"/\1/p' Cargo.toml | head -1)" "$app/Contents/Info.plist"
swift "$src/Icon.swift" "$target/desktop/AppIcon.iconset" "$resources/MenuIcon.png"
iconutil -c icns "$target/desktop/AppIcon.iconset" -o "$resources/AppIcon.icns"
swiftc -O -target "$(uname -m)-apple-macosx14.0" "$src"/{App,Engine,Settings,Status,Web}.swift ${flags[@]+"${flags[@]}"} -o "$app/Contents/MacOS/xInfer"
codesign --force --sign - "$app/Contents/MacOS/xinfer-engine"
codesign --force --sign - "$app"
codesign --verify --deep --strict "$app"
echo "$app"
