import SwiftUI

private let aqua = Color(red: 0, green: 0.83, blue: 0.67)
private let ocean = Color(red: 0, green: 0.6, blue: 0.8)
private let cobalt = Color(red: 0.145, green: 0.39, blue: 0.92)
private let brandGradient = LinearGradient(colors: [aqua, ocean, cobalt], startPoint: .topLeading, endPoint: .bottomTrailing)

struct InferenceStats: View {
    let stats: RuntimeStats
    let compact: Bool
    var body: some View {
        HStack(spacing: compact ? 7 : 12) {
            HStack(spacing: 5) {
                Circle().fill(stats.requests == 0 ? Color.green : ocean).frame(width: 7, height: 7)
                Text(stats.status)
                if compact {
                    if stats.requests > 0 { Text(String(stats.requests)).help(stats.active) }
                } else {
                    Text("· " + stats.active).foregroundStyle(.secondary)
                }
            }
            Label(stats.speed, systemImage: "waveform.path.ecg")
                .help(stats.requests == 0 ? tr("Last measured decode speed", "上次测得的解码速度") : tr("Total decode speed across active requests", "所有活动请求的总解码速度"))
            HStack(spacing: 5) {
                ZStack {
                    Circle().stroke(.secondary.opacity(0.2), lineWidth: 2.5)
                    Circle().trim(from: 0, to: CGFloat(stats.live.kv_used) / CGFloat(max(1, stats.live.kv_total)))
                        .stroke(ocean, lineWidth: 2.5).rotationEffect(.degrees(-90))
                }.frame(width: 11, height: 11)
                Text(stats.kv)
            }
            .help(tr("Global KV cache · \(stats.live.kv_used.formatted()) of \(stats.live.kv_total.formatted()) token slots", "全局 KV 缓存 · 已用 \(stats.live.kv_used.formatted()) / \(stats.live.kv_total.formatted()) 个词元槽位"))
        }.font(.system(size: 11, weight: .medium)).monospacedDigit().fixedSize()
    }
}

struct Loading: View {
    @ObservedObject var engine: Engine
    @Environment(\.colorScheme) var scheme
    @Environment(\.accessibilityReduceMotion) var reduceMotion
    @State private var moving = false
    private var stop: Bool { engine.phase == .stopping }
    private var progress: LayerProgress { engine.progress }
    private var loadingLayers: Bool { !stop && progress.total > 0 && !progress.warming }
    private var stage: String {
        if stop { return tr("Releasing the model", "正在释放模型") }
        if progress.warming { return tr("Starting the inference server", "正在启动推理服务") }
        if loadingLayers { return tr("Loading weights · \(progress.loaded) of \(progress.total) layers", "正在加载权重 · \(progress.loaded) / \(progress.total) 层") }
        return tr("Preparing the Metal engine", "正在准备 Metal 引擎")
    }
    private var subtitle: String {
        guard !engine.reloading, let model = engine.selected else { return "Metal" }
        var detail = ["Metal", model.format]
        if model.gpu_bytes > 0 { detail.append(gib(model.gpu_bytes)) }
        if model.disk != nil { detail.append(tr("Disk offload", "磁盘卸载")) }
        return detail.joined(separator: "   ·   ")
    }
    var body: some View {
        ZStack {
            Color(nsColor: .windowBackgroundColor)
            RadialGradient(colors: [aqua.opacity(0.13), .clear], center: UnitPoint(x: 0.35, y: 0.35),
                           startRadius: 0, endRadius: 410)
            RadialGradient(colors: [cobalt.opacity(0.12), .clear], center: UnitPoint(x: 0.68, y: 0.61),
                           startRadius: 0, endRadius: 440)
            VStack(spacing: 0) {
                HStack(spacing: 0) {
                    Text("x").fontWeight(.semibold).foregroundStyle(brandGradient)
                    Text("Infer").fontWeight(.bold)
                        .foregroundStyle(scheme == .dark ? Color.white : Color(red: 0.118, green: 0.161, blue: 0.231))
                }.font(.system(size: 56)).accessibilityLabel("xInfer")
                VStack(spacing: 12) {
                    Text(engine.reloading ? tr("Restarting xInfer", "正在重启 xInfer") : engine.selected?.name ?? tr("Local model", "本地模型"))
                        .font(.system(size: 21, weight: .semibold)).lineLimit(1).truncationMode(.middle)
                    Text(subtitle).foregroundStyle(.secondary)
                    HStack {
                        Text(stage).fontWeight(.medium)
                        Spacer()
                        Text(engine.started, style: .timer).monospacedDigit().foregroundStyle(.secondary)
                            .multilineTextAlignment(.trailing).frame(width: 68)
                    }.padding(.top, 22)
                    GeometryReader { geometry in
                        let width = geometry.size.width
                        let fraction = loadingLayers ? Double(progress.loaded) / Double(progress.total) : 0.35
                        ZStack(alignment: .leading) {
                            Capsule().fill(.secondary.opacity(0.16))
                            Capsule().fill(brandGradient)
                                .frame(width: width * fraction)
                                .offset(x: loadingLayers ? 0 : width * (moving ? 0.65 : 0))
                                .animation(reduceMotion ? nil : .easeOut(duration: 0.2), value: progress.loaded)
                        }.clipShape(Capsule())
                    }
                    .frame(height: 6)
                    .accessibilityLabel(stage)
                }
                .padding(32).frame(width: 494)
                .background(.regularMaterial, in: RoundedRectangle(cornerRadius: 20))
                .overlay(RoundedRectangle(cornerRadius: 20).stroke(.white.opacity(0.3)))
                .shadow(color: .black.opacity(0.07), radius: 26, y: 12)
                .padding(.top, 32)
                if !stop {
                    Button(tr("Cancel", "取消"), action: engine.stop).keyboardShortcut(.cancelAction)
                        .controlSize(.large).padding(.top, 28)
                }
            }
        }
        .onAppear {
            if !reduceMotion { withAnimation(.easeInOut(duration: 1.25).repeatForever()) { moving = true } }
        }
    }
}
