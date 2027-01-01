import SwiftUI
@preconcurrency import WebKit

/// Only the two local WebUIs run inside the app. No script-to-native bridge.
struct Web: NSViewRepresentable {
    let url: URL
    @ObservedObject var engine: Engine

    func makeNSView(context: Context) -> WKWebView {
        let config = WKWebViewConfiguration()
        config.preferences.javaScriptCanOpenWindowsAutomatically = false
        // Set only the language before either WebUI reads its preferences.
        let language = engine.language.rawValue
        let script = url.port == engine.settings.agentPort
            ? "localStorage.setItem('language', '\(language)')"
            : """
            const key = 'chat_client_settings';
            const settings = JSON.parse(localStorage.getItem(key) || '{}');
            localStorage.setItem(key, JSON.stringify({...settings, language: '\(language)'}));
            """
        config.userContentController.addUserScript(WKUserScript(
            source: "(() => { \(script) })()", injectionTime: .atDocumentStart, forMainFrameOnly: true))
        let view = WKWebView(frame: .zero, configuration: config)
        view.navigationDelegate = context.coordinator
        view.uiDelegate = context.coordinator
        view.load(URLRequest(url: url))
        #if SMOKE
        Smoke.register(view, agent: url.port == engine.settings.agentPort)
        #endif
        return view
    }
    func updateNSView(_ view: WKWebView, context: Context) {}
    func makeCoordinator() -> Navigation { Navigation(engine) }

    @MainActor
    final class Navigation: NSObject, WKNavigationDelegate, WKUIDelegate {
        let engine: Engine
        init(_ engine: Engine) { self.engine = engine }

        func webView(_ webView: WKWebView, decidePolicyFor action: WKNavigationAction,
                     decisionHandler: @escaping (WKNavigationActionPolicy) -> Void) {
            guard let url = action.request.url else { decisionHandler(.cancel); return }
            if url.scheme == "http", url.host == "127.0.0.1",
               url.port == engine.settings.chatPort || url.port == engine.settings.agentPort {
                if action.targetFrame == nil {
                    engine.chat = url.port == engine.settings.chatPort
                    decisionHandler(.cancel)
                } else {
                    decisionHandler(.allow)
                }
                return
            }
            if ["https", "http"].contains(url.scheme), action.navigationType == .linkActivated || action.targetFrame == nil {
                NSWorkspace.shared.open(url)
            }
            decisionHandler(.cancel)
        }

        private func dialog(_ message: String, cancel: Bool = true) -> NSAlert {
            let alert = NSAlert()
            alert.messageText = message
            alert.addButton(withTitle: tr("OK", "确定"))
            if cancel { alert.addButton(withTitle: tr("Cancel", "取消")) }
            return alert
        }
        func webView(_ webView: WKWebView, runJavaScriptConfirmPanelWithMessage message: String,
                     initiatedByFrame frame: WKFrameInfo, completionHandler: @escaping (Bool) -> Void) {
            completionHandler(dialog(message).runModal() == .alertFirstButtonReturn)
        }
        func webView(_ webView: WKWebView, runJavaScriptAlertPanelWithMessage message: String,
                     initiatedByFrame frame: WKFrameInfo, completionHandler: @escaping () -> Void) {
            dialog(message, cancel: false).runModal()
            completionHandler()
        }
        func webView(_ webView: WKWebView, runJavaScriptTextInputPanelWithPrompt prompt: String,
                     defaultText: String?, initiatedByFrame frame: WKFrameInfo,
                     completionHandler: @escaping (String?) -> Void) {
            let alert = dialog(prompt)
            let field = NSTextField(frame: NSRect(x: 0, y: 0, width: 360, height: 24))
            field.stringValue = defaultText ?? ""
            alert.accessoryView = field
            alert.window.initialFirstResponder = field
            completionHandler(alert.runModal() == .alertFirstButtonReturn ? field.stringValue : nil)
        }
        func webView(_ webView: WKWebView, runOpenPanelWith parameters: WKOpenPanelParameters,
                     initiatedByFrame frame: WKFrameInfo, completionHandler: @escaping ([URL]?) -> Void) {
            let panel = NSOpenPanel()
            panel.allowsMultipleSelection = parameters.allowsMultipleSelection
            completionHandler(panel.runModal() == .OK ? panel.urls : nil)
        }
    }
}
