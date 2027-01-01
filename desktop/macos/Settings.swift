import SwiftUI
import Security

enum Language: String {
    case en, zh
    static var current: Language {
        Language(rawValue: UserDefaults.standard.string(forKey: "desktopLanguage") ?? "") ?? .en
    }
}

func tr(_ english: String, _ chinese: String) -> String {
    Language.current == .zh ? chinese : english
}

struct ServerSettings {
    var lan = UserDefaults.standard.bool(forKey: "lanAccess")
    var requestedPort = UserDefaults.standard.string(forKey: "apiPort") ?? ""
    var fixedKey = UserDefaults.standard.bool(forKey: "fixedKey")
    private(set) var host = "127.0.0.1"
    private(set) var port = 0
    private(set) var chatPort = 0
    private(set) var agentPort = 0
    var bind: String { lan ? "0.0.0.0" : "127.0.0.1" }
    var url: String { "http://\(host):\(port)/v1" }
    var mode: String {
        fixedKey ? tr("Fixed · Keychain", "固定 · 钥匙串") : tr("Random per start", "每次启动随机生成")
    }

    func remember() {
        let defaults = UserDefaults.standard
        defaults.set(lan, forKey: "lanAccess")
        let value = requestedPort.trimmingCharacters(in: .whitespacesAndNewlines)
        if value.isEmpty || (UInt16(value) ?? 0) > 0 {
            defaults.set(value, forKey: "apiPort")
        }
        defaults.set(fixedKey, forKey: "fixedKey")
    }

    var previewURL: String? {
        var preview = self
        do {
            try preview.resolvePorts()
            return preview.url
        } catch {
            return nil
        }
    }

    mutating func prepare() throws -> String? {
        // Availability may have changed since the launcher showed the preview.
        try resolvePorts()
        return lan ? try APIKey.make(fixed: fixedKey) : nil
    }

    private mutating func resolvePorts() throws {
        if lan {
            guard let ip = Self.lanIP() else {
                throw SettingsError(tr("Connect to Wi-Fi or Ethernet to enable LAN access.", "请先连接 Wi-Fi 或以太网，再启用局域网访问。"))
            }
            host = ip
        } else {
            host = "127.0.0.1"
        }
        requestedPort = requestedPort.trimmingCharacters(in: .whitespacesAndNewlines)
        // Check both wildcard and specific binds. macOS can let them
        // overlap with SO_REUSEADDR even if one already has a listener.
        let addresses = lan ? ["127.0.0.1", "0.0.0.0", host] : ["127.0.0.1", "0.0.0.0"]
        func available(_ candidate: Int) -> Bool {
            (1...65535).contains(candidate) && addresses.allSatisfy { portAvailable(candidate, address: $0) }
        }
        let pool = 18540..<18690
        if requestedPort.isEmpty {
            guard let first = stride(from: pool.lowerBound, to: pool.upperBound, by: 3).first(where: available) else {
                throw SettingsError(tr("No automatic API port is available. Enter a port.", "没有可自动分配的 API 端口，请指定端口。"))
            }
            port = first
        } else {
            guard let value = UInt16(requestedPort), value > 0 else {
                throw SettingsError(tr("Use a port from 1 to 65535, or leave it blank for Auto.", "端口范围为 1 到 65535，留空则自动选择。"))
            }
            guard available(Int(value)) else {
                throw SettingsError(tr("API port \(value) is unavailable. Stop the service using it, choose another port, or leave it blank for Auto.",
                                       "API 端口 \(value) 不可用。请停止占用该端口的服务、选择其他端口或留空自动分配。"))
            }
            port = Int(value)
        }
        // Preserve either conventional WebUI address that is still free.
        var used: Set<Int> = [port]
        func reserve(_ candidate: Int) -> Bool {
            guard !used.contains(candidate), available(candidate) else { return false }
            used.insert(candidate)
            return true
        }
        let chat = reserve(port + 1) ? port + 1 : nil
        let agent = reserve(port + 2) ? port + 2 : nil
        let nearby = (port + 3)..<(port + 16)
        func fallback() -> Int? { nearby.first(where: reserve) ?? pool.first(where: reserve) }
        guard let chat = chat ?? fallback(), let agent = agent ?? fallback() else {
            throw SettingsError(tr("Could not find free ports for Chat and Agent.", "找不到可供聊天和智能体使用的空闲端口。"))
        }
        chatPort = chat
        agentPort = agent
    }

    // Prefer a physical Wi-Fi/Ethernet address over a VPN or a virtual bridge.
    static func lanIP() -> String? {
        var head: UnsafeMutablePointer<ifaddrs>?
        guard getifaddrs(&head) == 0 else { return nil }
        defer { freeifaddrs(head) }
        var node = head
        while let entry = node?.pointee {
            node = entry.ifa_next
            guard (entry.ifa_flags & UInt32(IFF_UP)) != 0,
                  String(cString: entry.ifa_name).hasPrefix("en"),
                  let addr = entry.ifa_addr, addr.pointee.sa_family == AF_INET else { continue }
            var host = [CChar](repeating: 0, count: Int(INET_ADDRSTRLEN))
            if getnameinfo(addr, socklen_t(addr.pointee.sa_len), &host, socklen_t(host.count), nil, 0, NI_NUMERICHOST) == 0 {
                let ip = String(cString: host)
                if !ip.hasPrefix("169.254.") { return ip }
            }
        }
        return nil
    }
}

struct SettingsError: LocalizedError {
    let errorDescription: String?
    init(_ message: String) { errorDescription = message }
}

enum APIKey {
    #if SMOKE
    static let service = "xInferSmoke." + UUID().uuidString
    static func removeTestKey() {
        SecItemDelete([kSecClass: kSecClassGenericPassword, kSecAttrService: service] as CFDictionary)
    }
    #else
    static let service = Bundle.main.bundleIdentifier! + ".lan"
    #endif

    static func make(fixed: Bool) throws -> String {
        var random = [UInt8](repeating: 0, count: 32)
        guard SecRandomCopyBytes(kSecRandomDefault, random.count, &random) == errSecSuccess else {
            throw SettingsError(tr("Could not generate the API key.", "无法生成 API 密钥。"))
        }
        let key = random.map { String(format: "%02x", $0) }.joined()
        guard fixed else { return key }
        let item: [String: Any] = [
            kSecClass as String: kSecClassGenericPassword,
            kSecAttrService as String: service,
            kSecAttrAccount as String: "xInfer LAN API"
        ]
        var query = item
        query[kSecReturnData as String] = true
        var result: CFTypeRef?
        let status = SecItemCopyMatching(query as CFDictionary, &result)
        if status == errSecSuccess, let data = result as? Data, data.count == 64,
           let saved = String(data: data, encoding: .ascii), saved.allSatisfy(\.isHexDigit) {
            return saved
        }
        if status == errSecItemNotFound {
            var entry = item
            entry[kSecValueData as String] = Data(key.utf8)
            if SecItemAdd(entry as CFDictionary, nil) == errSecSuccess { return key }
        }
        throw SettingsError(tr("Cannot access the fixed API key in Keychain. Unlock it or select a random key.",
                               "无法访问钥匙串中的固定 API 密钥。请解锁钥匙串或选择随机密钥。"))
    }
}

struct ServerControls: View {
    @Binding var settings: ServerSettings
    @State private var preview: String?
    var body: some View {
        VStack(alignment: .leading, spacing: 9) {
            HStack(spacing: 14) {
                Label(tr("Server", "服务"), systemImage: "network").fontWeight(.semibold)
                Toggle(tr("LAN access", "局域网访问"), isOn: $settings.lan).toggleStyle(.switch).controlSize(.small)
                Divider().frame(height: 16)
                HStack(spacing: 6) {
                    Text(tr("API port", "API 端口"))
                    TextField(tr("Auto", "自动"), text: $settings.requestedPort).frame(width: 72)
                        .help(tr("Chat and Agent use the next two ports when available. Busy WebUI ports are reassigned automatically.", "聊天和智能体优先使用后两个端口，若被占用则自动选择其他端口。"))
                }
                Spacer()
                if settings.lan {
                    Picker(tr("API key", "API 密钥"), selection: $settings.fixedKey) {
                        Text(tr("Random per start", "每次启动随机生成")).tag(false)
                        Text(tr("Fixed · Keychain", "固定 · 钥匙串")).tag(true)
                    }.fixedSize()
                } else {
                    Text(tr("This Mac only · No API key required", "仅本机访问 · 无需 API 密钥")).foregroundStyle(.secondary)
                }
            }
            if settings.lan {
                Label(tr("Agent, Chat and API will listen on all interfaces over HTTP. Use only on a trusted network.",
                         "智能体、聊天和 API 将通过 HTTP 在所有网络接口上提供服务。请仅在可信网络上启用。"),
                      systemImage: "exclamationmark.shield").foregroundStyle(.orange)
            }
            if let preview {
                HStack(spacing: 8) {
                    Text(tr("API preview", "API 地址预览")).foregroundStyle(.secondary)
                    Text(verbatim: preview).monospacedDigit().textSelection(.enabled)
                }
            }
        }
        .onChange(of: settings.requestedPort, initial: true) { preview = settings.previewURL }
        .onChange(of: settings.lan) { preview = settings.previewURL }
        .onReceive(NotificationCenter.default.publisher(for: NSApplication.didBecomeActiveNotification)) { _ in
            preview = settings.previewURL
        }
        .font(.callout).padding(.horizontal, 16).padding(.vertical, 12)
        .background(Color(nsColor: .controlBackgroundColor), in: RoundedRectangle(cornerRadius: 12))
        .overlay(RoundedRectangle(cornerRadius: 12).stroke(.quaternary))
    }
}

private struct CacheSlider: View {
    let range: KVRange
    @Binding var steps: Int
    @FocusState private var focused: Bool

    private func select(_ value: Int) {
        steps = min(range.steps, max(1, value))
    }

    var body: some View {
        let extended = range.steps > range.recommendedSteps
        let above = steps > range.recommendedSteps
        let limit = CGFloat(range.recommendedSteps - 1) / CGFloat(range.steps - 1)
        let position = CGFloat(steps - 1) / CGFloat(range.steps - 1)
        let tint: Color = above ? .orange : .green
        let cap = "\(range.recommendedSteps * 4)K"
        let warning = tr("Exceeding the \(cap) recommendation may slow inference.",
                         "超出建议上限 \(cap)，推理速度可能降低。")
        VStack(spacing: 4) {
            HStack(spacing: 9) {
                Text("4K")
                GeometryReader { proxy in
                    let diameter: CGFloat = 17
                    let width = max(1, proxy.size.width - diameter)
                    ZStack(alignment: .leading) {
                        Capsule()
                            .fill(LinearGradient(stops: extended ? [
                                .init(color: .green.opacity(0.36), location: 0),
                                .init(color: .green.opacity(0.72), location: limit),
                                .init(color: .orange.opacity(0.75), location: limit + (1 - limit) * 0.4),
                                .init(color: .red.opacity(0.85), location: 1)
                            ] : [
                                .init(color: .green.opacity(0.36), location: 0),
                                .init(color: .green.opacity(0.72), location: 1)
                            ], startPoint: .leading, endPoint: .trailing))
                            .frame(width: width, height: 8).padding(.leading, diameter / 2)
                        if extended {
                            Capsule().fill(.primary.opacity(0.7)).frame(width: 2, height: 14)
                                .offset(x: diameter / 2 + limit * width - 1)
                        }
                        Circle().fill(.white).overlay(Circle().strokeBorder(tint, lineWidth: 2))
                            .shadow(color: .black.opacity(0.22), radius: 1.5, y: 1)
                            .frame(width: diameter, height: diameter)
                            .offset(x: position * width)
                    }
                    .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .leading)
                    .contentShape(Rectangle())
                    .gesture(DragGesture(minimumDistance: 0).onChanged { drag in
                        focused = true
                        let fraction = (drag.location.x - diameter / 2) / width
                        select(1 + Int((fraction * CGFloat(range.steps - 1)).rounded()))
                    })
                }
                .frame(height: 22)
                .focusable().focused($focused).focusEffectDisabled()
                .onMoveCommand { direction in
                    switch direction {
                    case .left, .down: select(steps - 1)
                    case .right, .up: select(steps + 1)
                    default: break
                    }
                }
                .accessibilityRepresentation {
                    Slider(value: Binding(get: { Double(steps) }, set: { select(Int($0.rounded())) }),
                           in: 1...Double(range.steps), step: 1) {
                        Text(tr("KV cache tokens", "KV 缓存词元数"))
                    }
                    .accessibilityValue("\(steps * KVRange.step) \(above ? warning : "")")
                }
                Text("\(range.steps * 4)K")
            }
            .monospacedDigit().foregroundStyle(.secondary)
            if extended {
                HStack(spacing: 5) {
                    Image(systemName: above ? "exclamationmark.triangle.fill" : "checkmark.circle.fill")
                        .foregroundStyle(tint)
                    Text(above ? warning : tr("Recommended up to \(cap)", "建议上限 \(cap)"))
                        .foregroundStyle(above ? .primary : .secondary)
                }.font(.caption)
            }
        }
    }
}

struct CacheControls: View {
    @ObservedObject var engine: Engine

    var body: some View {
        VStack(spacing: 6) {
            HStack(spacing: 14) {
                Label(tr("KV cache", "KV 缓存"), systemImage: "memorychip").fontWeight(.semibold)
                if let range = engine.kvRange {
                    Picker(tr("Cache precision", "缓存精度"), selection: Binding(
                        get: { engine.kvDtype },
                        set: { engine.selectCache(dtype: $0, steps: engine.kvSteps) }
                    )) {
                        ForEach(engine.kvRanges, id: \.dtype) { option in
                            let recommended = option.dtype == engine.kvRanges.first?.dtype
                            Text(option.label + (recommended ? tr(" · Recommended", " · 推荐") : ""))
                                .tag(option.dtype)
                        }
                    }
                    .labelsHidden().frame(width: 176).disabled(engine.kvRanges.count == 1)
                    if range.steps > 0 {
                        Picker(tr("Cache size", "缓存大小"), selection: Binding(
                            get: { engine.kvSteps != nil },
                            set: { engine.setCustomCache($0) }
                        )) {
                            Text(tr("Auto", "自动")).tag(false)
                            Text(tr("Custom", "自定义")).tag(true)
                        }.labelsHidden().pickerStyle(.segmented).frame(width: 136)
                        Spacer()
                        Text(poolSummary(range))
                            .monospacedDigit().multilineTextAlignment(.trailing)
                            .foregroundStyle(engine.kvSteps == nil ? .secondary : .primary)
                    } else {
                        Spacer()
                        automatic
                    }
                } else {
                    Spacer()
                    if engine.estimatingCache {
                        ProgressView().controlSize(.small)
                        Text(tr("Estimating capacity…", "正在估算容量…")).foregroundStyle(.secondary)
                    } else {
                        automatic
                    }
                }
            }.frame(minHeight: 24)
            if let range = engine.kvRange, let steps = engine.kvSteps, range.steps > 1 {
                CacheSlider(range: range, steps: Binding(
                    get: { steps }, set: { engine.selectCache(dtype: range.dtype, steps: $0) }
                ))
            }
        }
        .font(.callout).padding(.horizontal, 16).padding(.vertical, 10)
        .background(Color(nsColor: .controlBackgroundColor), in: RoundedRectangle(cornerRadius: 12))
        .overlay(RoundedRectangle(cornerRadius: 12).stroke(.quaternary))
        .help(tr("Auto sizes the shared pool after loading. Custom sets it in 4,096-token steps. Extra space can hold cached prefixes. Each request is limited by the pool and the model’s context window.",
                 "自动模式在模型加载后分配共享缓存池。自定义模式以 4,096 个词元为步长设置容量。额外空间可用于缓存前缀，单个请求的长度受缓存池容量和模型上下文窗口限制。"))
    }

    private func poolSummary(_ range: KVRange) -> String {
        let pool: String
        if let steps = engine.kvSteps {
            let bytes = Int64(steps) * range.step_bytes
            let memory = bytes < 1 << 30 ? "\(bytes >> 20) MiB" : gib(bytes)
            pool = tr("\(steps * 4)K pool · ≈ \(memory)", "缓存池 \(steps * 4)K · 约 \(memory)")
        } else {
            let size = String(format: "%.1fK", Double(range.auto_tokens) / 1024)
            pool = tr("Est. pool \(size)", "预计缓存池 \(size)")
        }
        let tokens = engine.kvSteps.map { $0 * KVRange.step } ?? range.auto_tokens
        guard tokens > range.context_tokens else { return pool }
        let limit = range.context_tokens.isMultiple(of: 1024)
            ? "\(range.context_tokens / 1024)K" : String(range.context_tokens)
        return pool + tr(" · \(limit) per request", " · 单次请求上限 \(limit)")
    }

    private var automatic: some View {
        Text(tr("Auto · Sized after loading", "自动 · 加载后分配")).foregroundStyle(.secondary)
    }
}
