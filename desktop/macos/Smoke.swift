// Compiled only into the disposable --smoke bundle, never into the shipped app.
import WebKit

@MainActor
enum Smoke {
    static weak var agent: WKWebView?
    static weak var chat: WKWebView?
    static func register(_ view: WKWebView, agent: Bool) {
        if agent { self.agent = view } else { self.chat = view }
    }

    static func wait(_ label: String, _ predicate: () async throws -> Bool) async throws {
        for _ in 0..<360 {
            if try await predicate() { print("PASS", label); fflush(stdout); return }
            if let error = Engine.shared.error { throw Failure(message: error) }
            try await Task.sleep(for: .milliseconds(250))
        }
        throw Failure(message: "Timeout: " + label)
    }
    struct Failure: Error { let message: String }

    static func verifyLAN(_ engine: Engine, clipboard: NSPasteboard) async throws {
        guard engine.copyKey(to: clipboard), let key = clipboard.string(forType: .string),
              let link = engine.operatorLink, let operatorURL = URL(string: link),
              let token = operatorURL.fragment?.dropFirst(6), token != key,
              let base = engine.apiBaseURL else { throw Failure(message: "Missing LAN credentials") }
        let config = URLSessionConfiguration.ephemeral
        config.connectionProxyDictionary = [:]
        let session = URLSession(configuration: config)
        defer { session.invalidateAndCancel() }
        func check(_ path: String, _ expected: Int, _ bearer: String? = nil) async throws -> Data {
            var request = URLRequest(url: URL(string: path)!, timeoutInterval: 5)
            if let bearer { request.setValue("Bearer " + bearer, forHTTPHeaderField: "Authorization") }
            let (data, response) = try await session.data(for: request)
            guard (response as? HTTPURLResponse)?.statusCode == expected else {
                throw Failure(message: "Unexpected response from " + path)
            }
            return data
        }
        let agent = String(link.prefix(while: { $0 != "#" })) + "api/runtime"
        _ = try await check(agent, 401, key)
        _ = try await check(agent, 200, String(token))
        _ = try await check(base + "/models", 401)
        _ = try await check(base + "/models", 401, String(token))
        _ = try await check(base + "/models", 200, key)
        let chat = try await check(engine.chatLink + "app-config.json", 200)
        let settings = try JSONDecoder().decode([String:String].self, from: chat)
        guard settings["apiKey"] == "", settings["serverUrl"] == base + "/" else {
            throw Failure(message: "Incorrect remote Chat settings")
        }
        // Exercise browser CORS rules from the LAN origin, including
        // the preflight for an explicit Authorization header.
        let configuration = WKWebViewConfiguration()
        configuration.websiteDataStore = .nonPersistent()
        let remote = WKWebView(frame: .zero, configuration: configuration)
        let origin = URL(string: engine.chatLink)!
        remote.load(URLRequest(url: origin))
        try await wait("LAN Chat browser") {
            remote.url == origin && !remote.isLoading
        }
        let reachedAPI = try await remote.callAsyncJavaScript("""
            const headers = {Authorization: 'Bearer ' + apiKey}
            const response = await fetch(api + '/models', {headers, credentials: 'omit'})
            return response.ok && (await response.json()).data.length > 0
            """, arguments: ["api": base, "apiKey": key], in: nil, contentWorld: .defaultClient)
        guard reachedAPI as? Bool == true else { throw Failure(message: "LAN Chat browser API request") }
        print("PASS LAN Agent, Chat, API and credential isolation")
    }

    static func run(_ engine: Engine, window: NSWindow, desktop: Desktop) {
        Task {
            do {
                if ProcessInfo.processInfo.environment["SMOKE_CASE"] == "menu" {
                    let menu = NSMenu()
                    let show = tr("Show xInfer", "显示 xInfer")
                    let hide = tr("Hide Window", "隐藏窗口")
                    @MainActor func click(_ title: String) throws {
                        desktop.menuNeedsUpdate(menu)
                        let actions = menu.items.filter { $0.title == show || $0.title == hide }
                        guard actions.count == 1, actions[0].title == title else {
                            throw Failure(message: "Expected only " + title)
                        }
                        menu.performActionForItem(at: menu.index(of: actions[0]))
                    }
                    try click(hide)
                    try await wait("menu hides visible window") { !window.isVisible }
                    try click(show)
                    try await wait("menu shows hidden window") { window.isVisible }
                    window.miniaturize(nil)
                    try await wait("minimized") { window.isMiniaturized }
                    try click(show)
                    try await wait("menu restores minimized window") { window.isVisible && !window.isMiniaturized }
                    NSApp.terminate(nil)
                    return
                }
                try await wait("model discovery") { !engine.scanning }
                var test = ServerSettings()
                for invalid in ["0", "65536", "not-a-port"] {
                    test.requestedPort = invalid
                    guard test.previewURL == nil else { throw Failure(message: "Invalid API preview") }
                    do {
                        _ = try test.prepare()
                        throw Failure(message: "Accepted invalid port")
                    } catch is SettingsError {}
                }
                guard try APIKey.make(fixed: false) != APIKey.make(fixed: false) else {
                    throw Failure(message: "Random key reused")
                }
                print("PASS port validation and random key rotation")
                let needle = ProcessInfo.processInfo.environment["SMOKE_MODEL"] ?? "Qwen3.5-4B-Q3_K_M"
                guard let model = engine.models.first(where: { $0.name.contains(needle) && $0.available })
                    else { throw Failure(message: "Missing model " + needle) }
                let env = ProcessInfo.processInfo.environment
                if let mode = env["SMOKE_CASE"], ["save", "restore"].contains(mode) {
                    guard let other = engine.models.first(where: { $0.name.contains("Qwen3-0.6B") && $0.available }) else {
                        throw Failure(message: "Missing second model")
                    }
                    let defaults = UserDefaults.standard
                    let port = env["SMOKE_PORT"] ?? "18671"
                    let keys = ["model", "browsedModel", "workspace", "lanAccess", "apiPort", "fixedKey",
                                model.cachePreferenceKey, other.cachePreferenceKey]
                    func preferences() -> NSDictionary {
                        defaults.dictionaryRepresentation().filter { keys.contains($0.key) } as NSDictionary
                    }
                    if mode == "save" {
                        for key in keys { defaults.removeObject(forKey: key) }
                        engine.settings = ServerSettings()
                        engine.settings.requestedPort = port
                        engine.workspace = FileManager.default.temporaryDirectory
                            .appendingPathComponent(UUID().uuidString).appendingPathComponent("LaunchWorkspace")
                        engine.language = .zh
                        for (item, dtype, size) in [(model, "q8_0", 2), (other, "turbo4", 3)] {
                            let previous = preferences()
                            engine.chooseModel(URL(fileURLWithPath: item.path))
                            try await wait("cache choices for " + item.name) { !engine.estimatingCache }
                            engine.selectCache(dtype: dtype, steps: size)
                            engine.start()
                            guard engine.phase == .loading, preferences() == previous else {
                                throw Failure(message: "Saved before the engine was ready")
                            }
                            try await wait("confirmed launch of " + item.name) {
                                engine.phase == .running && engine.runtime?.live.kv_total == size * KVRange.step
                            }
                            guard defaults.string(forKey: "model") == item.id,
                                  defaults.url(forKey: "browsedModel")?.path == item.path,
                                  defaults.dictionary(forKey: item.cachePreferenceKey)?["dtype"] as? String == dtype else {
                                throw Failure(message: "Successful launch was not saved")
                            }
                            engine.stop()
                            try await wait("returned to launcher") { engine.phase == .picker && !engine.estimatingCache }
                        }
                        let working = preferences()
                        engine.selectCache(dtype: "fp8", steps: 1)
                        engine.settings.requestedPort = "65536"
                        engine.settings.fixedKey = true
                        engine.start()
                        guard engine.error != nil, engine.phase == .picker, preferences() == working else {
                            throw Failure(message: "Invalid port replaced working preferences")
                        }
                        engine.error = nil
                        engine.settings.requestedPort = ""
                        engine.workspace = engine.workspace.appendingPathComponent("Draft")
                        engine.start()
                        guard engine.phase == .loading else { throw Failure(message: "Expected pending launch") }
                        engine.stop()
                        try await wait("cancelled startup") { engine.phase == .picker && !engine.estimatingCache }
                        guard preferences() == working, engine.kvDtype == "turbo4", engine.kvSteps == 3,
                              engine.settings.requestedPort == port, !engine.settings.fixedKey else {
                            throw Failure(message: "Cancellation replaced working preferences")
                        }
                        let invalid = engine.workspace.appendingPathComponent("invalid.gguf")
                        try Data("invalid".utf8).write(to: invalid)
                        engine.chooseModel(invalid)
                        try await wait("invalid GGUF estimate finished") { !engine.estimatingCache }
                        engine.settings.requestedPort = ""
                        engine.start()
                        try await wait("failed model load") { engine.phase == .picker && engine.error != nil }
                        engine.error = nil
                        engine.selection = model.id
                        try await wait("first model reselected") { !engine.estimatingCache }
                        engine.settings.lan = true
                        engine.settings.fixedKey = true
                        engine.settings.requestedPort = "8060"
                        engine.selectCache(dtype: "fp8", steps: 1)
                        guard preferences() == working else {
                            throw Failure(message: "Failed launch or unsaved edits changed preferences")
                        }
                    } else {
                        try await wait("restored second model cache") { !engine.estimatingCache }
                        guard engine.selection == other.id, engine.kvDtype == "turbo4", engine.kvSteps == 3,
                              !engine.settings.lan, engine.settings.requestedPort == port, !engine.settings.fixedKey,
                              engine.workspace.lastPathComponent == "LaunchWorkspace", engine.language == .zh else {
                            throw Failure(message: "Last successful launch did not survive relaunch")
                        }
                        engine.selection = model.id
                        try await wait("restored first model cache") { !engine.estimatingCache }
                        guard engine.kvDtype == "q8_0", engine.kvSteps == 2 else {
                            throw Failure(message: "Model preferences crossed")
                        }
                        defaults.set(["dtype": "auto", "tokens": 4096 * 10000], forKey: other.cachePreferenceKey)
                        engine.selection = other.id
                        try await wait("rechecked oversized cache") { !engine.estimatingCache }
                        guard let max = engine.kvRange?.steps, engine.kvSteps == max,
                              defaults.dictionary(forKey: other.cachePreferenceKey)?["tokens"] as? Int == 4096 * 10000 else {
                            throw Failure(message: "Unsafe or destructive cache restore")
                        }
                        engine.setCustomCache(false)
                        engine.selection = other.id
                        try await wait("discarded unlaunched Auto edit") { !engine.estimatingCache }
                        guard engine.kvSteps != nil else { throw Failure(message: "Unlaunched Auto size persisted") }
                        for key in keys { defaults.removeObject(forKey: key) }
                        engine.language = .en
                    }
                    print("PASS preferences", mode)
                    NSApp.terminate(nil)
                    return
                }
                UserDefaults.standard.removeObject(forKey: model.cachePreferenceKey)
                engine.selection = model.id
                engine.language = env["SMOKE_LANGUAGE"] == "zh" ? .zh : .en
                engine.settings.lan = env["SMOKE_LAN"] == "1"
                engine.settings.requestedPort = env["SMOKE_PORT"] ?? ""
                engine.settings.fixedKey = env["SMOKE_FIXED"] == "1"
                try await wait("KV estimate complete") { !engine.estimatingCache }
                if let initial = engine.kvRange {
                    let hasQ8 = engine.kvRanges.contains { $0.dtype == "q8_0" }
                    let expected = model.format.hasPrefix("GGUF") && hasQ8 ? "q8_0" : "auto"
                    guard initial.dtype == expected else { throw Failure(message: "Wrong initial KV dtype") }
                    print("PASS default KV dtype", initial.dtype)
                }
                if let dtype = env["SMOKE_KV_DTYPE"] {
                    guard engine.kvRanges.contains(where: { $0.dtype == dtype }) else {
                        throw Failure(message: "Unsupported KV dtype " + dtype)
                    }
                    engine.selectCache(dtype: dtype, steps: nil)
                }
                var requestedKV: Int?
                if let choice = env["SMOKE_KV_TOKENS"] {
                    guard let range = engine.kvRange, range.recommended_tokens.isMultiple(of: KVRange.step),
                          range.max_tokens.isMultiple(of: KVRange.step),
                          range.max_tokens * 10 <= range.recommended_tokens * 13 else {
                        throw Failure(message: "Invalid KV range")
                    }
                    switch choice {
                    case "max": requestedKV = range.max_tokens
                    case "recommended": requestedKV = range.recommended_tokens
                    default: requestedKV = Int(choice)
                    }
                    guard let tokens = requestedKV, tokens > 0, tokens <= range.max_tokens,
                          tokens.isMultiple(of: KVRange.step) else {
                        throw Failure(message: "Requested KV cache outside estimated range")
                    }
                    engine.setCustomCache(true)
                    guard engine.kvSteps == range.recommendedSteps else {
                        throw Failure(message: "Custom did not start at the recommended size")
                    }
                    if choice != "recommended" {
                        engine.selectCache(dtype: range.dtype, steps: tokens / KVRange.step)
                    }
                    print("PASS KV", range.dtype, "step bytes", range.step_bytes, "recommended",
                          range.recommended_tokens, "maximum", range.max_tokens, "selected", tokens)
                }
                if ProcessInfo.processInfo.environment["SMOKE_IMAGE"] != nil {
                    window.setContentSize(NSSize(width: 1220, height: 800))
                }
                try await Task.sleep(for: .milliseconds(500))
                @MainActor func capture(_ suffix: String) throws {
                    if let file = ProcessInfo.processInfo.environment["SMOKE_IMAGE"],
                       let view = window.contentView?.superview,
                       let rep = view.bitmapImageRepForCachingDisplay(in: view.bounds) {
                        view.cacheDisplay(in: view.bounds, to: rep)
                        let url = URL(fileURLWithPath: file).deletingPathExtension()
                        try rep.representation(using: .png, properties: [:])?.write(to:
                            URL(fileURLWithPath: url.path + suffix + ".png"))
                    }
                }
                try capture("")
                let mode = ProcessInfo.processInfo.environment["SMOKE_CASE"]
                if mode == "invalid" {
                    let bad = LocalModel(file: engine.workspace.appendingPathComponent("invalid.gguf"))
                    engine.models.insert(bad, at: 0)
                    engine.selection = bad.id
                    try FileManager.default.createDirectory(at: engine.workspace, withIntermediateDirectories: true)
                    try Data("invalid".utf8).write(to: URL(fileURLWithPath: bad.path))
                }
                let contextLimit = engine.kvRange?.context_tokens
                let autoEstimate = engine.kvSteps == nil ? engine.kvRange?.auto_tokens : nil
                let preview = engine.settings.previewURL
                engine.start()
                if engine.settings.fixedKey && engine.settings.lan {
                    defer { APIKey.removeTestKey() }
                    guard try APIKey.make(fixed: true) == APIKey.make(fixed: true) else {
                        throw Failure(message: "Keychain key changed")
                    }
                    print("PASS fixed key reuse")
                }
                let clipboard = NSPasteboard.withUniqueName()
                defer { clipboard.releaseGlobally() }
                guard !engine.copyAPIURL(to: clipboard) else { throw Failure(message: "API exposed while loading") }
                if mode == "invalid" {
                    try await wait("failed load returns to picker") { engine.phase == .picker && engine.error != nil }
                    exit(0)
                }
                if mode == "cancel" {
                    try await Task.sleep(for: .milliseconds(400))
                    engine.stop()
                    try await wait("cancel during startup") { engine.phase == .picker && engine.error == nil }
                    NSApp.terminate(nil)
                    return
                }
                if ProcessInfo.processInfo.environment["SMOKE_IMAGE"] != nil {
                    try await Task.sleep(for: .seconds(1))
                    try capture("-loading")
                }
                try await wait("engine startup") { engine.phase == .running }
                if let fixed = env["SMOKE_PORT"], Int(fixed) != engine.port {
                    throw Failure(message: "Fixed port changed")
                }
                print("PASS ports", engine.port, engine.settings.chatPort, engine.settings.agentPort)
                if mode == "reopen" {
                    window.performClose(nil)
                    let second = Process()
                    second.executableURL = Bundle.main.executableURL!
                    second.environment = ["SMOKE_CASE": "cancel"]
                    try second.run()
                    try await wait("second launch restores the original window") {
                        window.isVisible && !second.isRunning && second.terminationStatus == 0 && engine.phase == .running
                    }
                }
                test.requestedPort = String(engine.port)
                do {
                    _ = try test.prepare()
                    throw Failure(message: "Accepted an occupied port")
                } catch is SettingsError {}
                guard Language.current == engine.language else { throw Failure(message: "Language not saved") }
                guard engine.copyAPIURL(to: clipboard),
                      let copied = clipboard.string(forType: .string),
                      copied == "http://\(engine.settings.host):\(engine.port)/v1",
                      copied == preview,
                      let models = URL(string: "http://127.0.0.1:\(engine.port)/v1/models") else { throw Failure(message: "API URL copy") }
                let (modelData, response) = try await URLSession.shared.data(from: models)
                guard (response as? HTTPURLResponse)?.statusCode == 200 else { throw Failure(message: "Copied API unavailable") }
                print("PASS copied API", copied)
                if engine.lanActive { try await verifyLAN(engine, clipboard: clipboard) }
                try await wait("authenticated Agent WebUI") {
                    try await agent?.evaluateJavaScript("!!document.querySelector('.composer textarea') && !location.hash") as? Bool == true
                }
                try await wait("Agent language") {
                    try await agent?.evaluateJavaScript("document.documentElement.lang") as? String == engine.language.rawValue
                }
                try await wait("title bar model and KV capacity") {
                    guard let stats = engine.runtime else { return false }
                    return !stats.model.isEmpty && stats.live.kv_total > 0
                }
                if let tokens = requestedKV ?? autoEstimate {
                    let actual = engine.runtime?.live.kv_total ?? 0
                    if requestedKV == nil {
                        print("Auto KV estimate", tokens, "allocated", actual)
                        guard actual > 0, actual.isMultiple(of: 32) else {
                            throw Failure(message: "Invalid Metal KV block count")
                        }
                    } else if actual != tokens {
                        throw Failure(message: "Expected \(tokens) KV slots, got \(actual)")
                    }
                    print("PASS physical KV capacity", actual)
                    if mode == "capacity" {
                        let catalog = try JSONSerialization.jsonObject(with: modelData) as? [String: Any]
                        guard let model = (catalog?["data"] as? [[String: Any]])?.first,
                              let id = model["id"] as? String,
                              let context = model["max_model_len"] as? Int,
                              let contextLimit,
                              context == min(actual, contextLimit) else {
                            throw Failure(message: "Unexpected per-request context limit")
                        }
                        print("PASS per-request context", context)
                        var request = URLRequest(url: models.deletingLastPathComponent().appendingPathComponent("chat/completions"))
                        request.httpMethod = "POST"
                        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
                        request.httpBody = try JSONSerialization.data(withJSONObject: [
                            "model": id, "temperature": 0, "max_tokens": 8,
                            "messages": [["role": "user", "content": "Count from one to ten in words."]]
                        ])
                        let (data, reply) = try await URLSession.shared.data(for: request)
                        let result = try JSONSerialization.jsonObject(with: data) as? [String: Any]
                        guard (reply as? HTTPURLResponse)?.statusCode == 200,
                              let usage = result?["usage"] as? [String: Any],
                              (usage["completion_tokens"] as? Int ?? 0) > 1 else {
                            throw Failure(message: "KV decode failed")
                        }
                        print("PASS KV prefill and decode")
                        engine.stop()
                        try await wait("capacity test shutdown") { engine.phase == .picker }
                        NSApp.terminate(nil)
                        return
                    }
                }
                try capture("-ready")
                if ProcessInfo.processInfo.environment["SMOKE_IMAGE"] != nil {
                    window.setContentSize(NSSize(width: 900, height: 620))
                    try await Task.sleep(for: .milliseconds(350))
                    try capture("-narrow")
                }
                _ = try await agent?.evaluateJavaScript("""
                    var field = document.querySelector('.composer textarea');
                    Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, 'value').set.call(field,
                        'What is 2 plus 2? Reply with the single digit only. Do not use tools.');
                    field.dispatchEvent(new Event('input', { bubbles: true }));
                    """)
                try await wait("composer ready") {
                    try await agent?.evaluateJavaScript("!document.querySelector('.send').disabled") as? Bool == true
                }
                _ = try await agent?.evaluateJavaScript("document.querySelector('.send').click(); true")
                try await wait("request started") {
                    try await agent?.evaluateJavaScript("!!document.querySelector('.composer .stop')") as? Bool == true
                }
                if mode != "quit" {
                    try await wait("live inference statistics") { (engine.runtime?.requests ?? 0) > 0 }
                    try capture("-active")
                }
                window.performClose(nil)
                guard !window.isVisible, engine.phase == .running else { throw Failure(message: "Close did not hide") }
                print("PASS close keeps inference running on", engine.port)
                fflush(stdout)
                if mode == "quit" {
                    NSApp.terminate(nil)
                    return
                }
                try await Task.sleep(for: .seconds(2))
                desktop.show()
                guard window.isVisible else { throw Failure(message: "Window did not reopen") }
                try await wait("model answered 4") {
                    try await agent?.evaluateJavaScript("""
                        Array.from(document.querySelectorAll('.answer')).some(e => {
                            const text = e.cloneNode(true);
                            text.querySelectorAll('.byline,.receipt').forEach(node => node.remove());
                            const answer = text.textContent.trim();
                            return answer === '4' || answer === 'The answer is 4.';
                        })
                        """) as? Bool == true
                }
                engine.chat = true
                try await wait("Chat WebUI") {
                    try await chat?.evaluateJavaScript("!!document.querySelector('#root textarea')") as? Bool == true
                }
                try await wait("Chat language") {
                    try await chat?.evaluateJavaScript("JSON.parse(localStorage.chat_client_settings).language") as? String == engine.language.rawValue
                }
                let modelCount = try await chat?.callAsyncJavaScript("""
                    const config = await (await fetch('/app-config.json')).json()
                    return (await (await fetch(config.serverUrl+'models')).json()).data.length
                    """, arguments: [:], in: nil, contentWorld: .page)
                guard (modelCount as? Int ?? 0) > 0 else { throw Failure(message: "Chat could not reach API") }
                engine.chat = false
                if let target = ProcessInfo.processInfo.environment["SMOKE_SWITCH_MODEL"] {
                    _ = try await chat?.callAsyncJavaScript("""
                        const cfg = await (await fetch('/app-config.json')).json()
                        const model = (await (await fetch(cfg.serverUrl + 'models')).json()).data[0].id
                        window.completion = fetch(cfg.serverUrl + 'chat/completions', {
                            method:'POST', headers:{'Content-Type':'application/json'},
                            body: JSON.stringify({model, max_tokens:64, temperature:0, messages:[
                                {role:'user',content:'Count from 1 to 100 in words, one number per line.'}
                            ]})
                        }).then(r=>r.json())
                        return true
                        """, arguments: [:], in: nil, contentWorld: .page)
                    try await wait("decode speed") {
                        engine.runtime?.live.active.contains { ($0.rate ?? 0) > 0 } == true
                    }
                    try await Task.sleep(for: .milliseconds(150))
                    try capture("-decode")
                    try await wait("completed decode speed") {
                        engine.runtime?.requests == 0 && (engine.runtime?.last_rate ?? 0) > 0
                    }
                    let accepted = try await agent?.callAsyncJavaScript("""
                        const headers = {Authorization:'Bearer ' + sessionStorage.access, 'Content-Type':'application/json'}
                        const { instance } = await (await fetch('/api/state', {headers})).json()
                        const { models } = await (await fetch('/api/models', {headers})).json()
                        const model = models.find(m => !m.current && m.name.includes(target) && m.devices.length)
                        if (!model) return false
                        const response = await fetch('/api/server',{method:'POST', headers,
                           body: JSON.stringify({instance, action:'switch', confirmed:true, model:model.id, devices:model.devices})})
                        return response.ok
                        """, arguments: ["target": target], in: nil, contentWorld: .page)
                    guard accepted as? Bool == true else { throw Failure(message: "Switch failed") }
                    try await wait("model reload overlay") { engine.reloading }
                    guard !engine.copyAPIURL(to: clipboard) else { throw Failure(message: "API exposed during reload") }
                    try await wait("updated title bar model") { engine.runtime?.model.contains(target) == true }
                    guard engine.apiBaseURL == copied else { throw Failure(message: "API URL after model switch") }
                    if engine.lanActive { try await verifyLAN(engine, clipboard: clipboard) }
                }
                engine.stop()
                try await wait("engine exit") { engine.phase == .picker }
                guard !engine.copyAPIURL(to: clipboard) else { throw Failure(message: "API exposed after stop") }
                if mode == "reopen" {
                    try await wait("restored launch options") { !engine.estimatingCache }
                    engine.start()
                    try await wait("immediate restart on the same fixed port") {
                        engine.phase == .running && engine.apiBaseURL == copied
                    }
                    engine.stop()
                    try await wait("restarted engine exit") { engine.phase == .picker }
                }
                print("PASS native app")
                NSApp.terminate(nil)
            } catch {
                print("FAIL", error)
                engine.stop()
                try? await Task.sleep(for: .seconds(5))
                exit(1)
            }
        }
    }
}
