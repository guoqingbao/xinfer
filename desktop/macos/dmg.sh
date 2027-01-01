#!/bin/bash
# Package an already-built app. Keep signing credentials out of the build step.
set -euo pipefail
cd "$(dirname "$0")/../.."
app="${CARGO_TARGET_DIR:-target}/desktop/xInfer.app"
out="${1:-dist}"
version=$(plutil -extract CFBundleShortVersionString raw "$app/Contents/Info.plist")
if [[ "$version" != "${VERSION:-$version}" ]]; then
  echo "App version $version does not match release $VERSION" >&2
  exit 1
fi

umask 077
tmp=$(mktemp -d)
stage="$tmp/image"
mount="$tmp/mount"
image="$tmp/xInfer.dmg"
keychain="$tmp/signing.keychain-db"
mounted=false
detach_image() {
  # macOS may briefly hold the just-verified executable open.
  for delay in 1 2 3; do
    if hdiutil detach -quiet "$mount"; then return 0; fi
    sleep "$delay"
  done
  hdiutil detach "$mount"
}
cleanup() {
  if $mounted; then detach_image || return 1; fi
  if [[ -f "$keychain" ]]; then security delete-keychain "$keychain"; fi
  rm -rf "$tmp"
}
trap cleanup EXIT
mkdir "$mount" "$stage"
chmod 755 "$stage"
ditto "$app" "$stage/xInfer.app"
ln -s /Applications "$stage/Applications"

# A partially configured signing job must never silently downgrade a release.
credentials=(MACOS_CERTIFICATE_P12_BASE64 MACOS_CERTIFICATE_PASSWORD APPLE_ID APPLE_TEAM_ID APPLE_APP_SPECIFIC_PASSWORD)
count=0
for name in "${credentials[@]}"; do
  if [[ -n "${!name:-}" ]]; then count=$((count + 1)); fi
done
suffix=""
if [[ $count == 0 ]]; then
  suffix="-adhoc"
  echo "::warning::No Apple credentials. Building an ad hoc, unnotarized DMG for testing."
elif [[ $count != ${#credentials[@]} ]]; then
  echo "Incomplete Apple signing credentials. See desktop/README.md." >&2
  exit 1
else
  password=$(openssl rand -hex 32)
  printf '%s' "$MACOS_CERTIFICATE_P12_BASE64" | base64 -D > "$tmp/certificate.p12"
  security create-keychain -p "$password" "$keychain"
  security set-keychain-settings -lut 3600 "$keychain"
  security unlock-keychain -p "$password" "$keychain"
  security import "$tmp/certificate.p12" -k "$keychain" -P "$MACOS_CERTIFICATE_PASSWORD" -T /usr/bin/codesign
  security set-key-partition-list -S apple-tool:,apple: -s -k "$password" "$keychain" >/dev/null
  identity=$(security find-identity -v -p codesigning "$keychain" |
    awk -v team="($APPLE_TEAM_ID)" '/Developer ID Application:/ && index($0, team) {print $2}')
  if [[ ! "$identity" =~ ^[[:xdigit:]]{40}$ ]]; then
    echo "Expected one Developer ID Application identity for this team." >&2
    exit 1
  fi
  sign=(codesign --force --timestamp --keychain "$keychain" --sign "$identity")
  "${sign[@]}" --options runtime "$stage/xInfer.app/Contents/MacOS/xinfer-engine"
  "${sign[@]}" --options runtime "$stage/xInfer.app"
fi

hdiutil create -quiet -volname "xInfer Desktop" -srcfolder "$stage" -fs HFS+ -format UDZO "$image"
if [[ -z "$suffix" ]]; then
  "${sign[@]}" --identifier com.xinfer.xInfer.dmg "$image"
  xcrun notarytool submit "$image" --apple-id "$APPLE_ID" --team-id "$APPLE_TEAM_ID" \
    --password "$APPLE_APP_SPECIFIC_PASSWORD" --wait --timeout 30m --output-format json > "$tmp/notary.json"
  jq -e '.status == "Accepted"' "$tmp/notary.json" >/dev/null || {
    jq '{id, status, message}' "$tmp/notary.json" >&2
    exit 1
  }
  xcrun stapler staple "$image"
  xcrun stapler validate "$image"
  codesign --verify --strict "$image"
fi

# Verify the exact contents users will drag into Applications.
hdiutil verify -quiet "$image"
hdiutil attach -quiet -readonly -nobrowse -mountpoint "$mount" "$image"
mounted=true
bundle="$mount/xInfer.app/Contents"
test "$(readlink "$mount/Applications")" = /Applications
test -s "$bundle/Resources/Chat/index.html"
test -s "$bundle/Resources/AppIcon.icns"
test -s "$bundle/Resources/MenuIcon.png"
codesign --verify --deep --strict "$mount/xInfer.app"
for binary in xInfer xinfer-engine; do
  test -x "$bundle/MacOS/$binary"
  lipo "$bundle/MacOS/$binary" -verify_arch arm64
done
"$bundle/MacOS/xinfer-engine" --version | grep -Fx "xinfer $version"
detach_image
mounted=false

mkdir -p "$out"
dest="$out/xinfer-desktop-$version-darwin-arm64-metal$suffix.dmg"
chmod 644 "$image"
mv -f "$image" "$dest"
echo "Verified $dest"
