# xInfer Desktop for macOS

The macOS prototype uses AppKit, SwiftUI and WKWebView. The app bundles the Metal CLI, the Agent workspace and the Chat assets from the Cargo-resolved version of rustchatui. Models stay on disk outside the bundle. It requires an Apple silicon Mac and targets macOS 14 or later.

## Run locally

Build from the repository root with Xcode and the usual xInfer Metal prerequisites installed. Packaging uses the system Python 3, rsync, iconutil and codesign.

```sh
desktop/macos/build.sh
open target/desktop/xInfer.app
```

The bundle is ad hoc signed for local development. Distribution outside the development machine requires Developer ID signing and notarization.

1. Use the title bar to choose **English** (default) or **简体中文**. The app remembers this choice and applies it to the launcher, menus, Agent and Chat. Select a model from the Hugging Face or ModelScope cache. **Browse** also opens a local GGUF file or a model folder containing `config.json`. The memory estimates apply to scanned models. The picker uses the largest valid disk cache if a scanned model needs offload.
2. Choose a trusted workspace for the executor and press **Start xInfer**. A loading screen shows elapsed time and the number of layers loaded when the engine reports them. The app opens Agent automatically. Use the title bar to switch between Agent and Chat. Agent settings retain the existing model switch, offload and restart controls.
3. The red close button and ⌘W hide the window. The local server and any active tasks keep running. Opening xInfer again brings the existing window forward. You can also use **Show xInfer** from the menu bar icon or click the Dock icon.
4. **Stop** returns to the model picker. **Quit** in the title bar or menu bar, or ⌘Q, stops the engine and exits.

Click the URL in the title bar to copy the OpenAI-compatible API base URL. The title bar shows the running model, inference phase, active requests, decode speed and global KV use. During generation, speed is the sum of the active requests’ decode rates. When idle, **Last** shows the most recent measured rate. Hover over KV for the occupied and total token slots. The menu bar icon also shows a snapshot when you open it.

The app stores its profile and default workspace separately under `~/Library/Application Support/xInfer Desktop/`. The local executor runs with your account's permissions. Chat stores browser data per origin. Changing the port can affect which chat history is visible.

## KV cache

The precision menu defaults to **Q8_0** for compatible GGUF models and **Native** (BF16) for other formats. Depending on the model’s Metal attention kernels, the menu also offers FP8, Turbo8, Turbo4 and Turbo3. Changing precision updates the recommended range, maximum size and estimated memory immediately. A custom size stays selected if it fits the new range. Larger sizes drop to the new maximum.

**Auto** uses xInfer’s built-in allocator after the weights load. The launcher previews the shared pool using the same allocator with estimated resident weights. Actual capacity depends on memory available after loading and can exceed one request’s context limit.

Switching from **Auto** to **Custom** starts the slider at the allocator’s estimated shared pool size for the selected precision, rounded down to a 4,096-token step. A single request can use up to the smaller of the pool size and the model’s context window. When the pool is larger, the launcher shows the per-request limit separately. Extra blocks can hold cached prefixes for reuse. The slider shows the estimated memory for the selected KV blocks. Model weights and working memory are additional.

The recommended range depends on the selected model, its context limit, GPU-resident weights, available memory and runtime buffers. Disk offload uses the selected weight cache size. The app keeps **Auto** available when it cannot estimate a full 4K step or the model uses a separate cache planner. The engine checks memory again after loading. If memory availability has changed, rescan or choose **Auto**.

Green marks the recommended range. A tick marks its upper limit when a larger cache is available. The orange-to-red section allows up to 30% more tokens, rounded down to a whole 4K step. Neutrino2 disables prefix reuse, so its pool is limited to the active context. Selecting this section shows a warning because higher memory pressure can slow inference.

The launcher remembers the precision and Auto or Custom size from each model’s last successful launch. When you return to the picker it checks the saved size against the current pool range. If a lower limit applies, the displayed size is reduced. It becomes the saved size only after a successful launch. An unavailable precision falls back to the model’s recommended precision and automatic sizing. Agent restarts keep the current choices. Switching models from inside Agent uses the engine defaults for the new model.

## Server access

The app saves the model, workspace, LAN setting, API port preference and API key mode once the running engine confirms the model through its authenticated status endpoint. It also remembers the last successfully launched model chosen with **Browse**. Editing settings, cancelling startup or failing to load leaves saved preferences unchanged. The interface language is saved immediately. Automatic ports and random keys are assigned at startup. Only fixed keys are stored in Keychain.

**LAN access** is off on first launch. One switch controls all three services. Enter an API port from 1 to 65535 or leave it blank for **Auto**, which starts at 18540. **API preview** updates as you change the port or LAN setting. The app checks availability again at startup and shows the running address in the title bar.

The app keeps your fixed API port and reports a conflict if that port is unavailable. Chat and Agent prefer the next two ports and move independently if either is busy. For example, if you choose 8010 and another app uses 8012, Chat can stay on 8011 and Agent can use 8013. Open the menu bar icon to see the actual ports and copy the links.

- **This Mac only** binds all three services to loopback. Local API calls need no key.
- **LAN access** binds all three services to all IPv4 interfaces. Use this only on a trusted network. HTTP carries credentials and content without encryption. The menu bar icon offers separate copy actions for the API URL, API key, Chat URL and private Agent link.
- **Random per start** generates a new API key each time you press **Start xInfer**. **Fixed** generates one and reuses it from macOS Keychain. In-app restarts and model switches retain the current key. Click the key icon in the title bar to copy it. Remote clients send `Authorization: Bearer <key>`. In a remote Chat browser, paste the key in Settings. The app never puts it in the public Chat configuration.
- **Copy private Agent link** includes a separate operator token. Share it only with people you trust to run commands on your Mac. The API key cannot grant Agent access.

## Release DMG

The workflow uses a native [GitHub-hosted macOS runner](https://github.com/actions/runner-images) with Xcode. It checks Swift, the SDK and packaging tools, compiles a test shader and requests the [Metal toolchain](https://developer.apple.com/documentation/xcode/downloading-and-installing-additional-xcode-components) if the compiler is unavailable.

The Metal job in `.github/workflows/release.yml` publishes three macOS assets for Apple silicon. It builds the standalone CLI archive first, copies the same executable into the app via `XINFER_PREBUILT_BIN`, and packages the DMG. The Python wheel remains a separate download. Signing only changes the copy inside the app. A new release tag must match the Cargo version. The manual workflow also accepts a matching tag. The final job checks for exactly one DMG, includes it in `SHA256SUMS` and attaches it to the GitHub release.

To reproduce the packaging step locally after building the app, run `desktop/macos/dmg.sh target/desktop`. Open the disk image and drag **xInfer** to **Applications**. The packaging script mounts the image read-only and checks the app signature, architecture, assets, application shortcut and engine version.

For distribution, configure these GitHub Actions secrets in the release repository. Only the disk-image step receives them.

| Secret | Value |
| --- | --- |
| `MACOS_CERTIFICATE_P12_BASE64` | Base64 of the exported Developer ID Application certificate and private key in a password-protected .p12 |
| `MACOS_CERTIFICATE_PASSWORD` | Password for that .p12 |
| `APPLE_ID` | Apple ID used for notarization |
| `APPLE_TEAM_ID` | Team ID matching the certificate |
| `APPLE_APP_SPECIFIC_PASSWORD` | App-specific password for notarization |

With all five secrets, the script imports the certificate into a temporary keychain, signs the embedded engine and app with hardened runtime and timestamping, signs the disk image, submits it to Apple and staples the accepted ticket. The result is `xinfer-desktop-<version>-darwin-arm64-metal.dmg`. See [Apple’s distribution guide](https://developer.apple.com/documentation/xcode/packaging-mac-software-for-distribution) and [GitHub’s certificate setup](https://docs.github.com/en/actions/how-tos/deploy/deploy-to-third-party-platforms/sign-xcode-applications).

Without any of the secrets, CI publishes a development image named `xinfer-desktop-<version>-darwin-arm64-metal-adhoc.dmg`. It is unnotarized and macOS may block it after download. Partial credentials, failed signing or a notarization rejection fail the job.

## Verification

The test bundle is labeled **xInfer Tests** and uses a separate temporary workspace, profile and instance lock. It can run alongside the installed app. It starts a real model, sends a prompt through WKWebView, hides the window while the request runs, restores it, checks the answer, opens Chat, verifies API access and stops the server.

```sh
desktop/macos/build.sh --smoke
app=target/desktop/tests.noindex/xInferSmoke.app/Contents/MacOS/xInfer
SMOKE_CASE=menu "$app"
# Test two successful launches, failed startup, cancellation and relaunch with Qwen3.5-4B and Qwen3-0.6B
SMOKE_CASE=save "$app" && SMOKE_CASE=restore "$app"
SMOKE_KV_TOKENS=8192 "$app"
SMOKE_CASE=capacity "$app"
SMOKE_CASE=capacity SMOKE_KV_TOKENS=recommended "$app"
SMOKE_CASE=capacity SMOKE_KV_TOKENS=max "$app"
SMOKE_CASE=capacity SMOKE_MODEL=Qwen3-0.6B SMOKE_KV_DTYPE=turbo4 SMOKE_KV_TOKENS=8192 "$app"
"$app"
SMOKE_CASE=cancel "$app"
SMOKE_CASE=invalid "$app"
SMOKE_CASE=quit "$app"
# Launch a second instance while hidden, then stop and immediately reuse the API port
SMOKE_CASE=reopen SMOKE_PORT=8010 "$app"
# Optional, with a second cached model that fits on the GPU
SMOKE_SWITCH_MODEL=Qwen3-0.6B "$app"
# Optional on a trusted LAN. Tests all three services and checks both credentials.
SMOKE_LAN=1 SMOKE_LANGUAGE=zh SMOKE_PORT=18603 "$app"
```

The default test expects a cached Qwen3.5-4B-Q3_K_M GGUF. Set `SMOKE_MODEL` to a unique substring of another available model's name to change it.

## Platform boundary

The CLI's `--list-local-models` command returns JSON without loading a checkpoint. The desktop launcher runs the bundled CLI with `--agent`, matching `--server` and `--agent-bind` addresses and `XINFER_DESKTOP_CHAT_DIR` pointing to the bundled Chat assets. It reads the private Agent link from the child process in memory. Normal CLI launches keep their existing network settings.

A Windows host could reuse the same model discovery and web assets with WebView2, the CUDA executable and its runtime libraries. The current desktop host and process management are macOS only. Windows would also need lifecycle management for the engine and its children and support for the Unix-only server control channel.
