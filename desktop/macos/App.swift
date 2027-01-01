import SwiftUI

extension Notification.Name {
    static let languageChanged = Notification.Name("xInferLanguageChanged")
    static let showDesktop = Notification.Name(Bundle.main.bundleIdentifier! + ".show")
}

private let menuIcon: NSImage? = {
    let image = Bundle.main.url(forResource: "MenuIcon", withExtension: "png").flatMap(NSImage.init(contentsOf:))
    image?.size = NSSize(width: 20, height: 20)
    image?.isTemplate = true
    return image
}()

@main
@MainActor
final class Desktop: NSObject, NSApplicationDelegate, NSWindowDelegate, NSMenuDelegate {
    private var window: NSWindow!
    private var status: NSStatusItem!
    private let controls = NSTitlebarAccessoryViewController()

    static func main() {
        // Finder normally reopens the app. Also serialize direct launches,
        // simultaneous starts, and launches from a second copy of the bundle.
        let id = Bundle.main.bundleIdentifier!
        let lock = URL.applicationSupportDirectory.appendingPathComponent(id + ".lock")
        let fd = open(lock.path, O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0o600)
        guard fd >= 0 else { NSAlert(error: POSIXError(.init(rawValue: errno) ?? .EIO)).runModal(); return }
        defer { close(fd) }
        guard flock(fd, LOCK_EX | LOCK_NB) == 0 else {
            if errno == EWOULDBLOCK {
                DistributedNotificationCenter.default().postNotificationName(
                    .showDesktop, object: nil, userInfo: nil, deliverImmediately: true)
            } else {
                NSAlert(error: POSIXError(.init(rawValue: errno) ?? .EIO)).runModal()
            }
            return
        }
        // An older build may already be running without a lock.
        if let existing = NSRunningApplication.runningApplications(withBundleIdentifier: id)
            .first(where: { $0.processIdentifier != getpid() && $0.isFinishedLaunching && !$0.isTerminated }) {
            existing.activate(options: [.activateAllWindows])
            return
        }
        let app = NSApplication.shared
        let delegate = Desktop()
        app.delegate = delegate
        app.setActivationPolicy(.regular)
        withExtendedLifetime(delegate) { app.run() }
    }

    @objc private func buildMenus() {
        let menu = NSMenu()
        func submenu(_ title: String) -> NSMenu {
            let group = NSMenu(title: title)
            menu.addItem(withTitle: title, action: nil, keyEquivalent: "").submenu = group
            return group
        }
        let app = submenu("xInfer")
        app.addItem(withTitle: tr("About xInfer", "关于 xInfer"), action: #selector(NSApplication.orderFrontStandardAboutPanel(_:)), keyEquivalent: "")
        app.addItem(.separator())
        app.addItem(withTitle: tr("Hide xInfer", "隐藏 xInfer"), action: #selector(NSApplication.hide(_:)), keyEquivalent: "h")
        app.addItem(withTitle: tr("Quit xInfer", "退出 xInfer"), action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
        let edit = submenu(tr("Edit", "编辑"))
        for (title, selector, key) in [(tr("Undo", "撤销"),"undo:","z"), (tr("Redo", "重做"),"redo:","Z"), (tr("Cut", "剪切"),"cut:","x"),
                                      (tr("Copy", "复制"),"copy:","c"), (tr("Paste", "粘贴"),"paste:","v"), (tr("Select All", "全选"),"selectAll:","a")] {
            edit.addItem(withTitle: title, action: NSSelectorFromString(selector), keyEquivalent: key)
        }
        let windows = submenu(tr("Window", "窗口"))
        windows.addItem(withTitle: tr("Show xInfer", "显示 xInfer"), action: #selector(show), keyEquivalent: "1").target = self
        windows.addItem(withTitle: tr("Minimize", "最小化"), action: #selector(NSWindow.performMiniaturize(_:)), keyEquivalent: "m")
        windows.addItem(withTitle: tr("Close Window", "关闭窗口"), action: #selector(NSWindow.performClose(_:)), keyEquivalent: "w")
        NSApp.mainMenu = menu

    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        buildMenus()
        NotificationCenter.default.addObserver(self, selector: #selector(buildMenus), name: .languageChanged, object: nil)
        status = NSStatusBar.system.statusItem(withLength: NSStatusItem.squareLength)
        status.button?.image = menuIcon
        status.button?.toolTip = "xInfer"
        let tray = NSMenu()
        tray.delegate = self
        status.menu = tray

        window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 1220, height: 800),
                          styleMask: [.titled, .closable, .miniaturizable, .resizable],
                          backing: .buffered, defer: false)
        window.title = "xInfer"
        window.delegate = self
        window.isReleasedWhenClosed = false
        window.contentView = NSHostingView(rootView: Content(engine: .shared))
        window.contentMinSize = NSSize(width: 900, height: 620)
        window.titleVisibility = .hidden
        controls.layoutAttribute = .right
        let bar = NSHostingView(rootView: TitleControls(engine: .shared))
        bar.sizingOptions = []
        controls.view = bar
        sizeTitleBar()
        window.addTitlebarAccessoryViewController(controls)
        window.center()
        window.setFrameAutosaveName("xInferWindow")
        DistributedNotificationCenter.default().addObserver(
            self, selector: #selector(reopenDesktop(_:)), name: .showDesktop, object: nil)
        show()
        Engine.shared.scan()
        #if SMOKE
        Smoke.run(.shared, window: window, desktop: self)
        #endif
    }

    private func sizeTitleBar() {
        controls.view.frame.size = NSSize(width: window.frame.width - 88, height: 28)
    }
    func windowDidResize(_ notification: Notification) { sizeTitleBar() }

    func menuNeedsUpdate(_ menu: NSMenu) {
        let engine = Engine.shared
        let stats = engine.runtime
        menu.removeAllItems()
        func item(_ title: String, _ action: Selector? = nil) {
            let entry = menu.addItem(withTitle: title, action: action, keyEquivalent: "")
            if action != nil { entry.target = self }
        }
        item(stats?.model ?? (engine.phase == .picker ? "xInfer" : engine.selected?.name ?? "xInfer"))
        item(stats.map { "\($0.status) · \($0.active) · \($0.speed) · \($0.kv)" }
             ?? (engine.phase == .picker ? tr("No model running", "尚未启动模型") :
                    engine.phase == .stopping ? tr("Stopping…", "正在停止…") : tr("Loading…", "正在加载…")))
        if let url = engine.apiBaseURL {
            menu.addItem(.separator())
            item(tr("Copy API URL", "复制 API 地址") + "   " + url, #selector(copyAPIURL))
            if engine.lanActive {
                item(tr("Copy API key", "复制 API 密钥") + " · " + engine.settings.mode, #selector(copyKey))
            }
            item(tr("Copy Chat URL", "复制聊天地址") + "   " + engine.chatLink, #selector(copyChat))
            item(tr("Copy private Agent link", "复制智能体私密链接") + "   \(engine.settings.host):\(engine.settings.agentPort)", #selector(copyOperator))
        }
        menu.addItem(.separator())
        if window.isVisible && !window.isMiniaturized && !NSApp.isHidden {
            item(tr("Hide Window", "隐藏窗口"), #selector(hideWindow))
        } else {
            item(tr("Show xInfer", "显示 xInfer"), #selector(show))
        }
        menu.addItem(.separator())
        menu.addItem(withTitle: tr("Quit xInfer", "退出 xInfer"), action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
    }

    @objc private func copyKey() { Engine.shared.copyKey() }
    @objc private func copyChat() {
        guard Engine.shared.apiBaseURL != nil else { return }
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(Engine.shared.chatLink, forType: .string)
    }
    @objc private func copyOperator() {
        guard let link = Engine.shared.operatorLink else { return }
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(link, forType: .string)
    }

    @objc private func copyAPIURL() { Engine.shared.copyAPIURL() }

    @objc private func reopenDesktop(_ notification: Notification) { show() }

    @objc func show() {
        NSApp.unhide(nil)
        if window.isMiniaturized { window.deminiaturize(nil) }
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
    }

    @objc private func hideWindow() { window.orderOut(nil) }
    func windowShouldClose(_ sender: NSWindow) -> Bool {
        hideWindow()
        return false
    }
    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows flag: Bool) -> Bool {
        show()
        return true
    }
    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { false }
    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        let engine = Engine.shared
        if engine.phase == .picker { return .terminateNow }
        // AppKit's terminateLater runs a modal loop which can block the
        // main-actor shutdown task. Quit again once the child has exited.
        engine.onExit = { stopped in
            if stopped { sender.terminate(nil) } else { self.show() }
        }
        engine.stop()
        return .terminateCancel
    }
}

private struct TitleControls: View {
    @ObservedObject var engine: Engine
    @State private var confirm = false
    var body: some View {
        GeometryReader { bounds in
            controls(compact: bounds.size.width < 960)
                .frame(maxHeight: .infinity)
        }
    }

    private func controls(compact: Bool) -> some View {
        HStack(spacing: compact ? 9 : 14) {
            if let menuIcon { Image(nsImage: menuIcon).resizable().frame(width: 17, height: 17) }
            #if SMOKE
            Text(tr("TEST", "测试")).font(.caption.bold()).foregroundStyle(.orange)
            #endif
            if let url = engine.apiBaseURL {
                Text(engine.runtime?.model ?? "xInfer")
                    .font(.system(size: 12, weight: .semibold)).lineLimit(1).truncationMode(.tail)
                    .help(engine.runtime?.model ?? "xInfer")
                Spacer(minLength: 0)
                APIAddress(engine: engine, url: url)
                Divider().frame(height: 14)
                if let stats = engine.runtime { InferenceStats(stats: stats, compact: compact) }
                Divider().frame(height: 14)
                Picker(tr("View", "视图"), selection: $engine.chat) {
                    Text(tr("Agent", "智能体")).tag(false)
                    Text(tr("Chat", "聊天")).tag(true)
                }.labelsHidden().pickerStyle(.segmented).frame(width: compact ? 118 : 140)
                Button(tr("Stop", "停止"), systemImage: "stop.circle") { confirm = true }
                    .help(tr("Stop the server and return to the model picker", "停止服务并返回模型选择界面"))
                    .confirmationDialog(tr("Stop the server and return to model selection?", "停止服务并返回模型选择界面？"), isPresented: $confirm) {
                        Button(tr("Stop server", "停止服务"), role: .destructive, action: engine.stop)
                    } message: { Text(tr("Active inference and agent turns will be interrupted.", "进行中的推理和智能体任务将被中断。")) }
            } else {
                Text("xInfer").font(.headline)
                Spacer()
                if engine.phase == .picker {
                    Picker("Language / 语言", selection: $engine.language) {
                        Text("English").tag(Language.en)
                        Text("简体中文").tag(Language.zh)
                    }.pickerStyle(.menu).labelsHidden().frame(width: 106)
                }
            }
            Button(tr("Quit", "退出"), systemImage: "power") { NSApp.terminate(nil) }
                .help(tr("Quit xInfer and stop the local server (⌘Q)", "退出 xInfer 并停止本地服务 (⌘Q)"))
        }.controlSize(.small).buttonStyle(.borderless).labelStyle(.titleAndIcon).padding(.trailing, 12)
    }
}

private struct APIAddress: View {
    let engine: Engine
    let url: String
    @State private var copied = false
    @State private var keyCopied = false

    var body: some View {
        Button {
            copied = engine.copyAPIURL()
        } label: {
            HStack(spacing: 5) {
                Text(verbatim: url).monospacedDigit()
                Image(systemName: copied ? "checkmark" : "doc.on.doc")
                    .foregroundStyle(copied ? Color.green : Color.accentColor)
                    .frame(width: 13)
            }.font(.system(size: 11, weight: .medium)).fixedSize()
        }
        .help(tr("Copy OpenAI-compatible API base URL", "复制兼容 OpenAI 的 API 基础地址"))
        .accessibilityLabel(tr("Copy API URL \(url)", "复制 API 地址 \(url)"))
        .task(id: copied) {
            guard copied else { return }
            try? await Task.sleep(for: .seconds(1.5))
            copied = false
        }
        if engine.lanActive {
            Button {
                keyCopied = engine.copyKey()
            } label: {
                Image(systemName: keyCopied ? "checkmark" : "key.fill")
                    .foregroundStyle(keyCopied ? Color.green : Color.accentColor)
                    .frame(width: 16)
            }
            .help(tr("Copy API key", "复制 API 密钥") + " · " + engine.settings.mode)
            .accessibilityLabel(tr("Copy API key", "复制 API 密钥"))
            .task(id: keyCopied) {
                guard keyCopied else { return }
                try? await Task.sleep(for: .seconds(1.5))
                keyCopied = false
            }
        }
    }
}

private struct Content: View {
    @ObservedObject var engine: Engine
    var body: some View {
        Group {
            switch engine.phase {
            case .picker:
                Launcher(engine: engine)
            case .loading, .stopping:
                Loading(engine: engine)
            case .running:
                if let url = engine.agentURL {
                    Workspace(engine: engine, url: url)
                        .disabled(engine.reloading)
                        .overlay { if engine.reloading { Loading(engine: engine) } }
                }
            }
        }
        .frame(minWidth: 900, maxWidth: .infinity, minHeight: 620, maxHeight: .infinity)
        .background(Color(nsColor: .windowBackgroundColor))
        .alert("xInfer", isPresented: Binding(get: { engine.error != nil }, set: { if !$0 { engine.error = nil } })) {
            Button(tr("OK", "确定")) { engine.error = nil }
        } message: { Text(engine.error ?? "") }
    }
}

private struct Launcher: View {
    @ObservedObject var engine: Engine
    @State private var query = ""
    var results: [LocalModel] {
        engine.models.filter { query.isEmpty || ($0.name + " " + $0.format).localizedCaseInsensitiveContains(query) }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 20) {
            HStack(spacing: 14) {
                Image(nsImage: NSApp.applicationIconImage).resizable().frame(width: 64, height: 64)
                VStack(alignment: .leading, spacing: 4) {
                    Text(tr("Choose a model", "选择模型")).font(.system(size: 26, weight: .semibold))
                    Text(tr("Run Chat and Agent locally on your Mac.", "在 Mac 上本地运行聊天和智能体。")).foregroundStyle(.secondary)
                }
                Spacer()
                if let memory = engine.free {
                    Label("Metal · " + gib(memory) + tr(" available", " 可用"), systemImage: "cpu").foregroundStyle(.secondary)
                }
            }
            VStack(spacing: 0) {
                HStack {
                    Image(systemName: "magnifyingglass").foregroundStyle(.secondary)
                    TextField(tr("Search local models", "搜索本地模型"), text: $query).textFieldStyle(.plain)
                    if engine.scanning { ProgressView().controlSize(.small) }
                    Button(action: engine.scan) { Image(systemName: "arrow.clockwise") }
                        .buttonStyle(.borderless).help(tr("Rescan model caches", "重新扫描模型缓存")).disabled(engine.scanning)
                    Divider().frame(height: 18).padding(.horizontal, 6)
                    Button(tr("Browse…", "浏览…")) { query = ""; engine.browse(model: true) }.disabled(engine.scanning)
                }.padding(14)
                Divider()
                ScrollViewReader { reader in
                    List(results, selection: $engine.selection) { model in
                        HStack(spacing: 12) {
                            Image(systemName: model.available ? "cube" : "cube.transparent")
                                .font(.system(size: 18)).frame(width: 28)
                            VStack(alignment: .leading, spacing: 4) {
                                Text(model.name).font(.system(size: 14, weight: .medium)).lineLimit(1).truncationMode(.middle)
                                Text(model.format + (model.gpu_bytes > 0 ? " · " + gib(model.gpu_bytes) : ""))
                                    .font(.callout).foregroundStyle(.secondary)
                            }
                            Spacer()
                            if model.available {
                                Image(systemName: model.disk == nil ? "checkmark.circle.fill" : "externaldrive.fill")
                                    .foregroundStyle(Color.green)
                                    .background(.white, in: RoundedRectangle(cornerRadius: model.disk == nil ? 8 : 3))
                            }
                            Text(model.status).font(.callout).lineLimit(1).help(model.status)
                        }
                        .padding(.vertical, 7).opacity(model.available ? 1 : 0.6)
                        .contentShape(Rectangle()).help(model.path)
                        .tag(model.id)
                    }
                    .scrollContentBackground(.hidden)
                    .onChange(of: engine.selection, initial: true) {
                        if let id = engine.selection { reader.scrollTo(id) }
                    }
                    .onChange(of: engine.kvSteps != nil) {
                        if let id = engine.selection { reader.scrollTo(id) }
                    }
                }
                .overlay {
                    if results.isEmpty && !engine.scanning {
                        ContentUnavailableView(tr("No matching models", "没有匹配的模型"), systemImage: "cube",
                            description: Text(tr("Browse for a GGUF file or a model folder.", "请选择 GGUF 文件或模型目录。")))
                    }
                }
            }
            .background(Color(nsColor: .controlBackgroundColor), in: RoundedRectangle(cornerRadius: 12))
            .overlay(RoundedRectangle(cornerRadius: 12).stroke(.quaternary))
            CacheControls(engine: engine)
            ServerControls(settings: $engine.settings).id(engine.language)
            HStack(spacing: 12) {
                Image(systemName: "folder").font(.title2)
                VStack(alignment: .leading, spacing: 3) {
                    Text(tr("Agent workspace", "智能体工作区")).fontWeight(.medium)
                    Text(engine.workspace.path).font(.callout).foregroundStyle(.secondary)
                        .lineLimit(1).truncationMode(.middle).help(engine.workspace.path)
                }
                Button(tr("Change…", "更改…")) { engine.browse(model: false) }
                Spacer(minLength: 30)
                Button(tr("Start xInfer", "启动 xInfer"), action: engine.start)
                    .buttonStyle(.borderedProminent).controlSize(.large).keyboardShortcut(.defaultAction)
                    .disabled(engine.scanning || engine.estimatingCache || !results.contains { $0.id == engine.selection && $0.available })
            }
        }
        .frame(maxWidth: 910, maxHeight: 800).padding(.horizontal, 48).padding(.vertical, 32)
    }
}

private struct Workspace: View {
    @ObservedObject var engine: Engine
    let url: URL
    @State private var openedChat = false
    var body: some View {
        ZStack {
            Web(url: url, engine: engine).opacity(engine.chat ? 0 : 1).allowsHitTesting(!engine.chat)
            if openedChat || engine.chat {
                Web(url: engine.chatURL, engine: engine).opacity(engine.chat ? 1 : 0).allowsHitTesting(engine.chat)
            }
        }
        .onChange(of: engine.chat) { _, chat in if chat { openedChat = true } }
    }
}
