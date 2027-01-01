import AppKit
import Foundation

struct LocalModel: Decodable, Identifiable {
    struct Offload: Decodable {
        struct Choice: Decodable { let value: Int; let gpu_bytes: Int64 }
        let choices: [Choice]
    }
    let path: String
    let name: String
    let format: String
    let gpu_bytes: Int64
    let devices: [Int]
    let supported: Bool
    let reason: String?
    let offload: Offload?

    var id: String { path }
    var cachePreferenceKey: String { "kvCache." + path }
    var disk: Offload.Choice? { devices.isEmpty ? offload?.choices.last : nil }
    var available: Bool { supported && (!devices.isEmpty || disk != nil) }
    var status: String {
        if !supported {
            guard let reason else { return tr("Unsupported", "不支持") }
            switch reason {
            case "Missing or incomplete weights": return tr(reason, "权重缺失或不完整")
            case "Unsupported architecture": return tr(reason, "不支持的架构")
            case "Unsupported quantization for this build": return tr(reason, "当前版本不支持此量化格式")
            case "Incomplete model configuration": return tr(reason, "模型配置不完整")
            case "Mixed GGUF and safetensors directory": return tr(reason, "目录中混有 GGUF 和 safetensors")
            default: return reason
            }
        }
        if let disk { return tr("Disk offload · \(gib(disk.gpu_bytes)) on GPU", "磁盘卸载 · GPU 占用 \(gib(disk.gpu_bytes))") }
        return available ? tr("Ready", "可运行") : tr("Does not fit", "显存不足")
    }

    init(file: URL) {
        path = file.path
        name = file.lastPathComponent
        format = file.hasDirectoryPath ? tr("Model folder", "模型目录") : "GGUF"
        devices = [0]
        gpu_bytes = 0
        supported = true
        reason = nil
        offload = nil
    }
}

func gib(_ bytes: Int64) -> String { String(format: "%.1f GiB", Double(bytes) / 1073741824) }

private struct Library: Decodable {
    struct Card: Decodable { let free: Int64 }
    let models: [LocalModel]
    let gpus: [Card]
}

struct KVRange: Decodable {
    static let step = 4096
    let dtype: String
    var label: String {
        switch dtype {
        case "auto": return tr("Native", "原生精度")
        case "turbo8": return "Turbo8"
        case "turbo4": return "Turbo4"
        case "turbo3": return "Turbo3"
        default: return dtype.uppercased()
        }
    }
    let auto_tokens: Int
    let recommended_tokens: Int
    let max_tokens: Int
    let step_bytes: Int64
    var recommendedSteps: Int { recommended_tokens / Self.step }
    var steps: Int { max_tokens / Self.step }
}

func portAvailable(_ port: Int, address host: String) -> Bool {
    let fd = socket(AF_INET, SOCK_STREAM, 0)
    guard fd >= 0 else { return false }
    defer { close(fd) }
    // Match Tokio's listener so a recent shutdown (TIME_WAIT) does not
    // change the WebKit origin and hide local chat history.
    var reuse: Int32 = 1
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &reuse, socklen_t(MemoryLayout.size(ofValue: reuse)))
    var address = sockaddr_in()
    address.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
    address.sin_family = sa_family_t(AF_INET)
    address.sin_port = UInt16(port).bigEndian
    address.sin_addr.s_addr = inet_addr(host)
    return withUnsafePointer(to: &address) {
        $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
            bind(fd, $0, socklen_t(MemoryLayout<sockaddr_in>.size)) == 0
        }
    }
}

struct LayerProgress: Decodable, Equatable {
    var loaded = 0
    var total = 0
    var warming: Bool { total > 0 && loaded >= total }
}

struct RuntimeStats: Decodable, Equatable {
    struct Request: Decodable, Equatable {
        let rate: Double?
        let tokens: Int
    }
    struct Live: Decodable, Equatable {
        let active: [Request]
        let kv_used: Int
        let kv_total: Int
    }
    let model: String
    let live: Live
    let last_rate: Double?

    var requests: Int { live.active.count }
    var active: String { tr("\(requests) active", "\(requests) 个活动请求") }
    var status: String {
        if requests == 0 { return tr("Idle", "空闲") }
        return live.active.contains { $0.tokens > 0 } ? tr("Generating", "生成中") : tr("Prefill", "预填充")
    }
    var speed: String {
        let rates = live.active.compactMap(\.rate)
        let value = requests == 0 ? last_rate : (rates.isEmpty ? nil : rates.reduce(0, +))
        guard let value else { return "— tok/s" }
        return String(format: "%@%.1f tok/s", requests == 0 ? tr("Last ", "上次 ") : "", value)
    }
    var kv: String {
        guard live.kv_total > 0 else { return "KV —" }
        return String(format: "KV %.1f%%", 100 * Double(live.kv_used) / Double(live.kv_total))
    }
}

@MainActor
final class Engine: ObservableObject {
    static let shared = Engine()
    enum Phase { case picker, loading, running, stopping }
    @Published var phase = Phase.picker
    @Published var language = Language.current {
        didSet {
            UserDefaults.standard.set(language.rawValue, forKey: "desktopLanguage")
            NotificationCenter.default.post(name: .languageChanged, object: nil)
        }
    }
    @Published var settings = ServerSettings()
    @Published var models: [LocalModel] = []
    @Published var free: Int64?
    @Published var scanning = false
    @Published var selection: String? {
        didSet { estimateCache() }
    }
    @Published private(set) var kvRanges: [KVRange] = []
    @Published private(set) var kvDtype = "auto"
    @Published private(set) var kvSteps: Int?
    @Published private(set) var estimatingCache = false
    var kvRange: KVRange? { kvRanges.first { $0.dtype == kvDtype } }
    private var estimate: Task<Void, Never>?
    private var probe: Process?
    @Published var error: String?
    @Published var workspace: URL
    @Published var chat = false
    @Published private(set) var progress = LayerProgress()
    @Published private(set) var runtime: RuntimeStats?
    @Published private(set) var reloading = false
    private(set) var started = Date()
    private var monitor: Task<Void, Never>?
    private(set) var agentURL: URL?
    private var lanKey: String?
    var port: Int { settings.port }
    var apiBaseURL: String? {
        guard phase == .running, !reloading, port > 0 else { return nil }
        return settings.url
    }

    var lanActive: Bool { apiBaseURL != nil && settings.lan }
    var chatLink: String { "http://\(settings.host):\(settings.chatPort)/" }
    var operatorLink: String? {
        guard apiBaseURL != nil, let fragment = agentURL?.fragment else { return nil }
        return "http://\(settings.host):\(settings.agentPort)/#\(fragment)"
    }

    @discardableResult
    func copyKey(to pasteboard: NSPasteboard = .general) -> Bool {
        guard lanActive, let lanKey else { return false }
        pasteboard.clearContents()
        return pasteboard.setString(lanKey, forType: .string)
    }

    @discardableResult
    func copyAPIURL(to pasteboard: NSPasteboard = .general) -> Bool {
        guard let url = apiBaseURL else { return false }
        pasteboard.clearContents()
        return pasteboard.setString(url, forType: .string)
    }

    var base: String { "http://127.0.0.1:\(settings.agentPort)" }
    var chatURL: URL { URL(string: "http://127.0.0.1:\(settings.chatPort)/")! }
    var selected: LocalModel? { models.first { $0.id == selection } }
    private var server: Process?
    private var browsedModel: URL?
    private var savePendingLaunch: (() -> Void)?
    private var lastError = ""
    var onExit: ((Bool) -> Void)?
    private let home: URL
    private let binary = Bundle.main.executableURL!.deletingLastPathComponent().appendingPathComponent("xinfer-engine")

    private init() {
        #if SMOKE
        home = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        #else
        home = URL.applicationSupportDirectory.appendingPathComponent("xInfer Desktop")
        #endif
        workspace = Self.savedWorkspace(in: home)
    }

    private static func savedWorkspace(in home: URL) -> URL {
        if let saved = UserDefaults.standard.url(forKey: "workspace"), FileManager.default.fileExists(atPath: saved.path) {
            return saved
        }
        return home.appendingPathComponent("Workspace")
    }

    func setCustomCache(_ enabled: Bool) {
        guard let range = kvRange else { return }
        selectCache(dtype: range.dtype, steps: enabled ? range.recommendedSteps : nil)
    }

    func selectCache(dtype: String, steps: Int?) {
        guard let range = kvRanges.first(where: { $0.dtype == dtype }) else { return }
        let size = steps.flatMap { $0 > 0 && range.steps > 0 ? min($0, range.steps) : nil }
        guard kvDtype != dtype || kvSteps != size else { return }
        kvDtype = dtype
        kvSteps = size
    }

    private func estimateCache() {
        estimate?.cancel()
        if let probe, probe.isRunning { probe.terminate() }
        probe = nil
        kvSteps = nil
        kvRanges = []
        kvDtype = "auto"
        estimatingCache = false
        guard phase == .picker, let model = selected, model.available else { return }
        estimatingCache = true
        estimate = Task {
            // Debounce arrow-key navigation. The probe only reads local
            // model metadata and never allocates weights or starts a server.
            try? await Task.sleep(for: .milliseconds(180))
            guard !Task.isCancelled else { return }
            let process = Process(), output = Pipe()
            probe = process
            defer {
                if probe === process {
                    probe = nil
                    estimatingCache = false
                }
            }
            process.executableURL = binary
            let resident = model.disk?.gpu_bytes ?? model.gpu_bytes
            process.arguments = ["--estimate-kv-cache", String(resident), "--m", model.path]
            var env = ProcessInfo.processInfo.environment
            env["XINFER_METAL_DISK_CACHE_MB"] = model.disk.map { String($0.value) }
            env["NO_COLOR"] = "1"
            process.environment = env
            process.standardInput = FileHandle.nullDevice
            process.standardError = FileHandle.nullDevice
            process.standardOutput = output
            do { try process.run() } catch { return }
            let data = await Task.detached {
                let bytes = output.fileHandleForReading.readDataToEndOfFile()
                process.waitUntilExit()
                return bytes
            }.value
            guard !Task.isCancelled, process.terminationStatus == 0,
                  let line = data.split(separator: 10).last,
                  let ranges = try? JSONDecoder().decode([KVRange].self, from: Data(line)),
                  let preferred = ranges.first else { return }
            kvRanges = ranges
            let saved = UserDefaults.standard.dictionary(forKey: model.cachePreferenceKey)
            let dtype = saved?["dtype"] as? String
            guard let range = ranges.first(where: { $0.dtype == dtype }) else {
                kvDtype = preferred.dtype
                return
            }
            kvDtype = range.dtype
            if let tokens = saved?["tokens"] as? Int, tokens > 0,
               tokens.isMultiple(of: KVRange.step), range.steps > 0 {
                kvSteps = min(tokens / KVRange.step, range.steps)
            }
        }
    }

    func scan() {
        guard !scanning else { return }
        scanning = true
        error = nil
        let executable = binary
        Task {
            defer { scanning = false }
            do {
                let library = try await Task.detached {
                    let task = Process(), out = Pipe()
                    task.executableURL = executable
                    task.arguments = ["--list-local-models"]
                    task.standardOutput = out
                    task.standardError = FileHandle.nullDevice
                    try task.run()
                    let data = out.fileHandleForReading.readDataToEndOfFile()
                    task.waitUntilExit()
                    return try JSONDecoder().decode(Library.self, from: data)
                }.value
                free = library.gpus.first?.free
                models = library.models.sorted {
                    if $0.available != $1.available { return $0.available }
                    return $0.name.localizedStandardCompare($1.name) == .orderedAscending
                }
                let defaults = UserDefaults.standard
                if let url = defaults.url(forKey: "browsedModel"),
                   !models.contains(where: { $0.path == url.path }),
                   FileManager.default.fileExists(atPath: url.path),
                   url.pathExtension.lowercased() == "gguf" || FileManager.default.fileExists(atPath: url.appendingPathComponent("config.json").path) {
                    models.insert(LocalModel(file: url), at: 0)
                }
                let previous = selection ?? defaults.string(forKey: "model")
                selection = models.first { $0.id == previous && $0.available }?.id ?? models.first(where: \.available)?.id
            } catch { self.error = tr("Could not scan models. \(error.localizedDescription)", "无法扫描模型。\(error.localizedDescription)") }
        }
    }

    func browse(model: Bool) {
        let panel = NSOpenPanel()
        panel.canChooseFiles = model
        panel.canChooseDirectories = true
        panel.resolvesAliases = false
        panel.prompt = model ? tr("Select model", "选择模型") : tr("Use workspace", "使用工作区")
        panel.message = model ? tr("Choose a GGUF file or a model folder containing config.json.", "选择 GGUF 文件或包含 config.json 的模型目录。") : tr("Select a trusted project for the local executor.", "为本地执行器选择可信项目。")
        guard panel.runModal() == .OK, let url = panel.url else { return }
        if !model {
            workspace = url
            return
        }
        chooseModel(url)
    }

    func chooseModel(_ url: URL) {
        guard url.pathExtension.lowercased() == "gguf" || FileManager.default.fileExists(atPath: url.appendingPathComponent("config.json").path) else {
            error = tr("Select a .gguf file or a model folder with config.json.", "选择 .gguf 文件或包含 config.json 的模型目录。")
            return
        }
        if !models.contains(where: { $0.path == url.path }) { models.insert(LocalModel(file: url), at: 0) }
        browsedModel = url
        selection = url.path
        error = nil
    }

    func start() {
        guard phase == .picker, let model = selected, model.available else { return }
        do { lanKey = try settings.prepare() }
        catch { self.error = error.localizedDescription; return }
        let process = Process(), output = Pipe()
        process.executableURL = binary
        let profile = home.appendingPathComponent("Profile")
        let chatDir = Bundle.main.resourceURL!.appendingPathComponent("Chat")
        var env = ProcessInfo.processInfo.environment
        env["XINFER_DESKTOP_CHAT_DIR"] = chatDir.path
        env["XINFER_DESKTOP_WEB_PORTS"] = "\(settings.chatPort),\(settings.agentPort)"
        env["XINFER_DESKTOP_LAN"] = settings.lan ? settings.host : nil
        env["XINFER_METAL_DISK_CACHE_MB"] = model.disk.map { String($0.value) }
        env["NO_COLOR"] = "1"
        process.environment = env
        process.arguments = ["--agent", "--server", "\(settings.bind):\(port)", "--agent-bind", settings.bind,
                             "--agent-data", profile.path, "--agent-root", workspace.path, "--m", model.path]
        if let range = kvRange, range.dtype != "auto" {
            process.arguments?.append("--kvcache-dtype=\(range.dtype)")
        }
        if let steps = kvSteps, let range = kvRange, steps > 0, steps <= range.steps {
            process.arguments?.append("--max-model-len=\(steps * KVRange.step)")
            // One sequence and one pool of physical blocks, including prefix reuse.
            process.environment?["XINFER_KV_BLOCK_MULTIPLIER"] = "1"
        }
        process.currentDirectoryURL = workspace
        if let lanKey {
            // Write the short key before launch and close the pipe so the
            // supervisor cannot inherit an interactive terminal.
            let input = Pipe()
            input.fileHandleForWriting.write(Data(lanKey.utf8))
            input.fileHandleForWriting.closeFile()
            process.standardInput = input
        } else {
            process.standardInput = FileHandle.nullDevice
        }
        process.standardOutput = output
        process.standardError = output
        process.terminationHandler = { p in
            DispatchQueue.main.async { self.finished(p) }
        }
        do {
            try FileManager.default.createDirectory(at: workspace, withIntermediateDirectories: true)
            try process.run()
        } catch { lanKey = nil; self.error = error.localizedDescription; return }
        // Snapshot the launch before clearing the picker. Only the first
        // authenticated runtime response from this process commits it.
        savePendingLaunch = { [settings, workspace, browsedModel, kvDtype, kvSteps] in
            let defaults = UserDefaults.standard
            defaults.set(model.id, forKey: "model")
            defaults.set(workspace, forKey: "workspace")
            if let url = browsedModel, url.path == model.path {
                defaults.set(url, forKey: "browsedModel")
            }
            defaults.set(["dtype": kvDtype, "tokens": (kvSteps ?? 0) * KVRange.step],
                         forKey: model.cachePreferenceKey)
            settings.remember()
        }
        server = process
        started = Date()
        progress = LayerProgress()
        phase = .loading
        estimateCache()
        error = nil
        lastError = ""
        monitor = Task { await self.observe(process) }
        // Drain both pipes continuously. The operator link stays in memory.
        DispatchQueue.global().async {
            var buffer = Data()
            while true {
                let bytes = output.fileHandleForReading.availableData
                if bytes.isEmpty { break }
                buffer.append(bytes)
                while let end = buffer.firstIndex(of: 10) {
                    let line = String(decoding: buffer[..<end], as: UTF8.self)
                    buffer.removeSubrange(...end)
                    if line.contains("#token=") || line.contains("startup progress") ||
                        line.contains("Error") || line.contains("error:") || line.contains("panicked") {
                        DispatchQueue.main.async { self.consume(line, from: process) }
                    }
                }
                if buffer.count > 65536 { buffer.removeAll() }
            }
        }
    }

    // A single in-flight poll per process. The startup listener exposes only
    // aggregate layer counts. Send the operator token only once ready.
    private func observe(_ process: Process) async {
        let endpoint = URL(string: base + "/api/runtime")!
        let decoder = JSONDecoder()
        var failures = 0
        while !Task.isCancelled && process === server {
            let starting = phase == .loading || reloading
            var request = URLRequest(url: endpoint, cachePolicy: .reloadIgnoringLocalCacheData, timeoutInterval: 2)
            if !starting, let key = agentURL?.fragment?.dropFirst("token=".count) {
                request.setValue("Bearer " + key, forHTTPHeaderField: "Authorization")
            }
            do {
                let (data, response) = try await URLSession.shared.data(for: request)
                guard process === server, !Task.isCancelled else { return }
                let code = (response as? HTTPURLResponse)?.statusCode
                if starting, code == 503, phase == .loading || reloading {
                    let update = try decoder.decode(LayerProgress.self, from: data)
                    if update != progress { progress = update }
                } else if !starting, code == 200, phase == .running, !reloading {
                    let update = try decoder.decode(RuntimeStats.self, from: data)
                    if let save = savePendingLaunch, process.isRunning, !update.model.isEmpty {
                        save()
                        savePendingLaunch = nil
                    }
                    if update != runtime { runtime = update }
                }
                failures = 0
            } catch {
                failures += 1
                if failures > 1 && process === server { runtime = nil }
            }
            let delay = starting ? 220 : (runtime?.requests == 0 ? 950 : 450)
            try? await Task.sleep(for: .milliseconds(delay))
        }
    }

    private func consume(_ line: String, from process: Process) {
        guard process === server else { return }
        if line.contains("#token=") {
            let prefix = base + "/#token="
            guard let range = line.range(of: prefix) else { return }
            if reloading { reloading = false; return }
            guard phase == .loading else { return }
            let key = line[range.upperBound...].prefix { $0.isLetter || $0.isNumber || $0 == "-" || $0 == "_" }
            guard !key.isEmpty else { return }
            agentURL = URL(string: prefix + key)
            chat = false
            phase = .running
        } else if line.contains("startup progress") {
            if phase == .running {
                savePendingLaunch = nil
                started = Date()
                progress = LayerProgress()
                runtime = nil
                reloading = true
            }
        } else {
            lastError = String(line.prefix(500))
        }
    }

    private func finished(_ p: Process) {
        guard p === server else { return }
        if phase == .loading || (phase == .running && p.terminationStatus != 0) {
            error = lastError.isEmpty ? tr("The engine exited. Check model compatibility and available memory.", "推理引擎已退出，请检查模型兼容性和可用内存。") : lastError
        }
        monitor?.cancel()
        monitor = nil
        runtime = nil
        reloading = false
        server = nil
        agentURL = nil
        lanKey = nil
        let unconfirmed = savePendingLaunch != nil
        savePendingLaunch = nil
        phase = .picker
        if unconfirmed {
            settings = ServerSettings()
            workspace = Self.savedWorkspace(in: home)
            let saved = UserDefaults.standard.string(forKey: "model")
            selection = models.first { $0.id == saved && $0.available }?.id ?? selection
        } else {
            estimateCache()
        }
        let callback = onExit
        onExit = nil
        callback?(true)
    }

    func stop() {
        guard let p = server, phase != .stopping else { return }
        phase = .stopping
        // Closing during model load or restart may leave no HTTP listener.
        let terminate: @MainActor @Sendable () -> Void = {
            guard self.phase == .stopping, self.server === p, p.isRunning else { return }
            let pid = p.processIdentifier
            if pid > 1 && getpgid(pid) == pid { kill(-pid, SIGTERM) }
            else { p.terminate() }
        }
        guard let key = agentURL?.fragment?.dropFirst("token=".count) else { terminate(); return }
        DispatchQueue.main.asyncAfter(deadline: .now() + 4, execute: terminate)
        Task {
            do {
                var request = URLRequest(url: URL(string: base + "/api/state")!, timeoutInterval: 2)
                request.setValue("Bearer " + key, forHTTPHeaderField: "Authorization")
                let (data, _) = try await URLSession.shared.data(for: request)
                guard server === p, let state = try JSONSerialization.jsonObject(with: data) as? [String: Any],
                      let instance = state["instance"] as? String else { return }
                request.url = URL(string: base + "/api/server")!
                request.httpMethod = "POST"
                request.setValue("application/json", forHTTPHeaderField: "Content-Type")
                request.httpBody = try JSONSerialization.data(withJSONObject: ["action": "stop", "instance": instance, "confirmed": true])
                let (reply, response) = try await URLSession.shared.data(for: request)
                if server === p, (response as? HTTPURLResponse)?.statusCode == 400 {
                    phase = .running
                    onExit?(false)
                    onExit = nil
                    error = (try? JSONDecoder().decode([String:String].self, from: reply))?["error"]
                }
            } catch { terminate() }
        }
    }
}
