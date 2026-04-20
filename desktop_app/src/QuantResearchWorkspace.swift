import AppKit
import Foundation
import WebKit

enum DesktopConfig {
    static let appName = "Quant Research Workspace"
    static let windowTitle = "Quant Research Workspace"
    static let projectRoot = "/Users/zhoutaoran/Desktop/stock_platform"
    static let backendHealthURL = URL(string: "http://127.0.0.1:8000/api/health")!
    static let streamlitURL = URL(string: "http://127.0.0.1:8501")!
    static let frontendResourceFolder = "frontend"
    static let frontendIndexName = "index"
    static let frontendIndexExtension = "html"
    static let logDirectory = URL(fileURLWithPath: NSTemporaryDirectory())
        .appendingPathComponent("quant_research_desktop", isDirectory: true)
    static let backendLogURL = logDirectory.appendingPathComponent("backend.log")
    static let backendWrapperPath = "\(projectRoot)/scripts/quantml-python"
    static let backendArguments = [
        "-m",
        "uvicorn",
        "api_backend:create_api_app",
        "--factory",
        "--host",
        "127.0.0.1",
        "--port",
        "8000",
    ]
}

enum BackendError: LocalizedError {
    case invalidWrapperPath(String)
    case failedToLaunch(String)
    case occupiedButUnhealthy
    case healthTimeout

    var errorDescription: String? {
        switch self {
        case .invalidWrapperPath(let path):
            return "缺少 backend 启动入口：\(path)"
        case .failedToLaunch(let message):
            return "Backend 启动失败：\(message)"
        case .occupiedButUnhealthy:
            return "Backend 端口已被占用，但健康检查未通过。"
        case .healthTimeout:
            return "等待 backend 就绪超时。"
        }
    }
}

final class BackendManager {
    private let session: URLSession
    private let queue = DispatchQueue(label: "QuantResearchWorkspace.BackendManager")
    private(set) var startedProcess: Process?
    private var isEnsuring = false

    init() {
        let configuration = URLSessionConfiguration.ephemeral
        configuration.timeoutIntervalForRequest = 2
        configuration.timeoutIntervalForResource = 2
        session = URLSession(configuration: configuration)
    }

    func ensureBackendReady(
        statusUpdate: @escaping (_ title: String, _ detail: String) -> Void,
        completion: @escaping (Result<Void, BackendError>) -> Void
    ) {
        queue.async {
            if self.isEnsuring {
                return
            }
            self.isEnsuring = true
            self.checkBackendHealth { isHealthy in
                if isHealthy {
                    self.finishEnsure(result: .success(()), completion: completion)
                    return
                }

                statusUpdate("检查本地服务", "当前 backend 暂未就绪，正在判断是否需要启动。")
                if self.isPortListening(8000) {
                    statusUpdate("等待 backend", "检测到 8000 端口已监听，继续等待健康检查通过。")
                    self.waitForHealth(maxAttempts: 12) { success in
                        if success {
                            self.finishEnsure(result: .success(()), completion: completion)
                        } else {
                            self.finishEnsure(result: .failure(.occupiedButUnhealthy), completion: completion)
                        }
                    }
                    return
                }

                statusUpdate("启动 backend", "正在使用当前稳定环境启动 backend API。")
                do {
                    try self.startBackendProcess()
                } catch let error as BackendError {
                    self.finishEnsure(result: .failure(error), completion: completion)
                    return
                } catch {
                    self.finishEnsure(
                        result: .failure(.failedToLaunch(error.localizedDescription)),
                        completion: completion
                    )
                    return
                }

                statusUpdate("等待 backend 就绪", "Backend 已启动，正在等待健康检查通过。")
                self.waitForHealth(maxAttempts: 80) { success in
                    if success {
                        self.finishEnsure(result: .success(()), completion: completion)
                    } else {
                        self.finishEnsure(result: .failure(.healthTimeout), completion: completion)
                    }
                }
            }
        }
    }

    func backendStatusText(completion: @escaping (String) -> Void) {
        checkBackendHealth { isHealthy in
            DispatchQueue.main.async {
                if isHealthy {
                    completion("Backend 当前健康可用。")
                } else if self.isPortListening(8000) {
                    completion("Backend 端口已监听，但健康检查未通过。")
                } else {
                    completion("Backend 当前未运行。")
                }
            }
        }
    }

    func terminateOwnedBackendIfNeeded() {
        guard let process = startedProcess, process.isRunning else {
            return
        }
        process.terminate()
    }

    private func finishEnsure(
        result: Result<Void, BackendError>,
        completion: @escaping (Result<Void, BackendError>) -> Void
    ) {
        DispatchQueue.main.async {
            self.isEnsuring = false
            completion(result)
        }
    }

    private func checkBackendHealth(completion: @escaping (Bool) -> Void) {
        let task = session.dataTask(with: DesktopConfig.backendHealthURL) { _, response, _ in
            let isHealthy = (response as? HTTPURLResponse)?.statusCode == 200
            completion(isHealthy)
        }
        task.resume()
    }

    private func waitForHealth(maxAttempts: Int, completion: @escaping (Bool) -> Void) {
        guard maxAttempts > 0 else {
            completion(false)
            return
        }
        checkBackendHealth { isHealthy in
            if isHealthy {
                completion(true)
                return
            }
            self.queue.asyncAfter(deadline: .now() + 0.5) {
                self.waitForHealth(maxAttempts: maxAttempts - 1, completion: completion)
            }
        }
    }

    private func startBackendProcess() throws {
        let wrapperURL = URL(fileURLWithPath: DesktopConfig.backendWrapperPath)
        guard FileManager.default.isExecutableFile(atPath: wrapperURL.path) else {
            throw BackendError.invalidWrapperPath(wrapperURL.path)
        }

        try FileManager.default.createDirectory(
            at: DesktopConfig.logDirectory,
            withIntermediateDirectories: true
        )
        FileManager.default.createFile(atPath: DesktopConfig.backendLogURL.path, contents: nil)
        let logHandle = try FileHandle(forWritingTo: DesktopConfig.backendLogURL)
        logHandle.seekToEndOfFile()

        let process = Process()
        process.executableURL = wrapperURL
        process.arguments = DesktopConfig.backendArguments
        process.currentDirectoryURL = URL(fileURLWithPath: DesktopConfig.projectRoot)
        process.standardOutput = logHandle
        process.standardError = logHandle

        do {
            try process.run()
            startedProcess = process
        } catch {
            throw BackendError.failedToLaunch(error.localizedDescription)
        }
    }

    private func isPortListening(_ port: Int32) -> Bool {
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/sbin/lsof")
        process.arguments = ["-nP", "-iTCP:\(port)", "-sTCP:LISTEN"]
        let pipe = Pipe()
        process.standardOutput = pipe
        process.standardError = Pipe()

        do {
            try process.run()
            process.waitUntilExit()
            return process.terminationStatus == 0
        } catch {
            return false
        }
    }
}

final class LoadingOverlayView: NSVisualEffectView {
    let titleLabel = NSTextField(labelWithString: "")
    let detailLabel = NSTextField(labelWithString: "")
    let progressIndicator = NSProgressIndicator()
    let primaryButton = NSButton(title: "重试", target: nil, action: nil)
    let secondaryButton = NSButton(title: "打开 Streamlit 研究后台", target: nil, action: nil)

    override init(frame frameRect: NSRect) {
        super.init(frame: frameRect)
        material = .sidebar
        blendingMode = .behindWindow
        state = .active
        translatesAutoresizingMaskIntoConstraints = false

        titleLabel.font = NSFont.systemFont(ofSize: 22, weight: .semibold)
        titleLabel.textColor = NSColor.labelColor
        titleLabel.alignment = .center
        titleLabel.maximumNumberOfLines = 2

        detailLabel.font = NSFont.systemFont(ofSize: 13, weight: .regular)
        detailLabel.textColor = NSColor.secondaryLabelColor
        detailLabel.alignment = .center
        detailLabel.maximumNumberOfLines = 4
        detailLabel.lineBreakMode = .byWordWrapping

        progressIndicator.style = .spinning
        progressIndicator.controlSize = .regular
        progressIndicator.startAnimation(nil)

        primaryButton.bezelStyle = .rounded
        secondaryButton.bezelStyle = .rounded

        let buttonRow = NSStackView(views: [primaryButton, secondaryButton])
        buttonRow.orientation = .horizontal
        buttonRow.spacing = 12
        buttonRow.alignment = .centerY
        buttonRow.distribution = .fillProportionally

        let stack = NSStackView(views: [progressIndicator, titleLabel, detailLabel, buttonRow])
        stack.orientation = .vertical
        stack.alignment = .centerX
        stack.spacing = 14
        stack.translatesAutoresizingMaskIntoConstraints = false

        addSubview(stack)
        NSLayoutConstraint.activate([
            stack.centerXAnchor.constraint(equalTo: centerXAnchor),
            stack.centerYAnchor.constraint(equalTo: centerYAnchor),
            stack.leadingAnchor.constraint(greaterThanOrEqualTo: leadingAnchor, constant: 40),
            trailingAnchor.constraint(greaterThanOrEqualTo: stack.trailingAnchor, constant: 40),
            detailLabel.widthAnchor.constraint(lessThanOrEqualToConstant: 520),
        ])
    }

    required init?(coder: NSCoder) {
        fatalError("init(coder:) has not been implemented")
    }

    func setLoading(title: String, detail: String) {
        titleLabel.stringValue = title
        detailLabel.stringValue = detail
        progressIndicator.isHidden = false
        progressIndicator.startAnimation(nil)
        primaryButton.isHidden = true
        secondaryButton.isHidden = true
    }

    func setFailure(title: String, detail: String) {
        titleLabel.stringValue = title
        detailLabel.stringValue = detail
        progressIndicator.stopAnimation(nil)
        progressIndicator.isHidden = true
        primaryButton.isHidden = false
        secondaryButton.isHidden = false
    }
}

final class WorkspaceWindowController: NSWindowController, WKNavigationDelegate, WKScriptMessageHandler {
    private let backendManager = BackendManager()
    private let webView: WKWebView
    private let overlayView = LoadingOverlayView(frame: .zero)
    private let containerView = NSView(frame: .zero)
    private let backendProbeMessageHandlerName = "backendProbe"
    private var backendProbeTimeoutWorkItem: DispatchWorkItem?
    private let frontendBackendProbeJavaScript = """
    (() => {
      const postResult = (payload) => {
        if (window.webkit && window.webkit.messageHandlers && window.webkit.messageHandlers.backendProbe) {
          window.webkit.messageHandlers.backendProbe.postMessage(JSON.stringify(payload));
        }
      };

      fetch('http://127.0.0.1:8000/api/health', { cache: 'no-store' })
        .then((response) =>
          response.json()
            .catch(() => ({}))
            .then((body) => {
              postResult({
                ok: response.ok,
                status: response.status,
                body,
              });
            })
        )
        .catch((error) => {
          postResult({
            ok: false,
            error_message: String(error),
          });
        });
    })();
    """

    init() {
        let configuration = WKWebViewConfiguration()
        configuration.preferences.setValue(true, forKey: "developerExtrasEnabled")
        webView = WKWebView(frame: .zero, configuration: configuration)

        let window = NSWindow(
            contentRect: NSRect(x: 0, y: 0, width: 1460, height: 960),
            styleMask: [.titled, .closable, .miniaturizable, .resizable],
            backing: .buffered,
            defer: false
        )
        window.title = DesktopConfig.windowTitle
        window.isReleasedWhenClosed = false
        window.center()
        super.init(window: window)

        setupContent()
        setupActions()
        applyAppIdentity()
        webView.configuration.userContentController.add(self, name: backendProbeMessageHandlerName)
    }

    required init?(coder: NSCoder) {
        fatalError("init(coder:) has not been implemented")
    }

    deinit {
        backendProbeTimeoutWorkItem?.cancel()
        webView.configuration.userContentController.removeScriptMessageHandler(forName: backendProbeMessageHandlerName)
    }

    func startWorkspace() {
        showLoading(title: "正在准备量化研究工作台", detail: "先检查 backend 状态，再加载前端主工作台。")
        backendManager.ensureBackendReady(
            statusUpdate: { [weak self] title, detail in
                DispatchQueue.main.async {
                    self?.showLoading(title: title, detail: detail)
                }
            },
            completion: { [weak self] result in
                switch result {
                case .success:
                    self?.loadFrontend()
                case .failure(let error):
                    self?.showFailure(
                        title: "Backend 暂未就绪",
                        detail: "\(error.localizedDescription)\n\n这是本地桌面壳，只负责启动前端主工作台和 backend，不改写研究结论。"
                    )
                }
            }
        )
    }

    func reloadFrontend() {
        if webView.url != nil {
            webView.reload()
        } else {
            startWorkspace()
        }
    }

    func openStreamlitBackend() {
        NSWorkspace.shared.open(DesktopConfig.streamlitURL)
    }

    func showBackendStatusPanel() {
        backendManager.backendStatusText { message in
            let alert = NSAlert()
            alert.messageText = "Backend 状态"
            alert.informativeText = message
            alert.addButton(withTitle: "知道了")
            alert.runModal()
        }
    }

    func terminateOwnedBackendIfNeeded() {
        backendManager.terminateOwnedBackendIfNeeded()
    }

    private func setupContent() {
        guard let window = window else { return }
        containerView.translatesAutoresizingMaskIntoConstraints = false
        webView.translatesAutoresizingMaskIntoConstraints = false
        webView.navigationDelegate = self
        webView.allowsBackForwardNavigationGestures = false

        window.contentView = containerView
        containerView.addSubview(webView)
        containerView.addSubview(overlayView)

        NSLayoutConstraint.activate([
            webView.leadingAnchor.constraint(equalTo: containerView.leadingAnchor),
            webView.trailingAnchor.constraint(equalTo: containerView.trailingAnchor),
            webView.topAnchor.constraint(equalTo: containerView.topAnchor),
            webView.bottomAnchor.constraint(equalTo: containerView.bottomAnchor),
            overlayView.leadingAnchor.constraint(equalTo: containerView.leadingAnchor),
            overlayView.trailingAnchor.constraint(equalTo: containerView.trailingAnchor),
            overlayView.topAnchor.constraint(equalTo: containerView.topAnchor),
            overlayView.bottomAnchor.constraint(equalTo: containerView.bottomAnchor),
        ])
    }

    private func setupActions() {
        overlayView.primaryButton.target = self
        overlayView.primaryButton.action = #selector(retryStartup)
        overlayView.secondaryButton.target = self
        overlayView.secondaryButton.action = #selector(openStreamlitAction)
    }

    private func applyAppIdentity() {
        if let iconURL = Bundle.main.url(forResource: "AppIcon", withExtension: "icns"),
           let iconImage = NSImage(contentsOf: iconURL) {
            NSApplication.shared.applicationIconImage = iconImage
        }
    }

    private func showLoading(title: String, detail: String) {
        overlayView.isHidden = false
        overlayView.setLoading(title: title, detail: detail)
    }

    private func showFailure(title: String, detail: String) {
        overlayView.isHidden = false
        overlayView.setFailure(title: title, detail: detail)
    }

    private func hideOverlay() {
        overlayView.isHidden = true
    }

    private func loadFrontend() {
        guard let frontendDirectoryURL = Bundle.main.resourceURL?.appendingPathComponent(
            DesktopConfig.frontendResourceFolder,
            isDirectory: true
        ) else {
            showFailure(title: "前端资源缺失", detail: "无法找到打包后的前端资源目录。")
            return
        }

        let indexURL = frontendDirectoryURL
            .appendingPathComponent(DesktopConfig.frontendIndexName)
            .appendingPathExtension(DesktopConfig.frontendIndexExtension)

        guard FileManager.default.fileExists(atPath: indexURL.path) else {
            showFailure(title: "前端入口缺失", detail: "找不到 index.html，无法加载主工作台。")
            return
        }

        showLoading(title: "加载前端主工作台", detail: "Backend 已就绪，正在打开自定义前端。")
        webView.loadFileURL(indexURL, allowingReadAccessTo: frontendDirectoryURL)
    }

    private func verifyFrontendBackendBridge() {
        backendProbeTimeoutWorkItem?.cancel()
        showLoading(title: "检查前端连通性", detail: "前端资源已打开，正在确认桌面窗口内可以访问本地 backend。")
        webView.evaluateJavaScript(frontendBackendProbeJavaScript) { [weak self] _, error in
            guard let self else { return }
            if let error {
                self.showFailure(
                    title: "前端无法连接本地 backend",
                    detail: """
                    桌面窗口中的前端连通性探测脚本未能执行：\(error.localizedDescription)

                    这通常表示桌面壳对本地 HTTP API 的访问仍被拦住，或 backend 在启动后很快退出。
                    """
                )
                return
            }
            let timeoutWorkItem = DispatchWorkItem { [weak self] in
                self?.showFailure(
                    title: "前端无法连接本地 backend",
                    detail: """
                    前端资源已加载，但桌面窗口在等待 backend 探测结果时超时。

                    这通常表示桌面窗口对本地 HTTP API 的访问仍被拦住，或 backend 在启动后很快退出。
                    """
                )
            }
            self.backendProbeTimeoutWorkItem = timeoutWorkItem
            DispatchQueue.main.asyncAfter(deadline: .now() + 4, execute: timeoutWorkItem)
        }
    }

    func userContentController(_ userContentController: WKUserContentController, didReceive message: WKScriptMessage) {
        guard message.name == backendProbeMessageHandlerName else {
            return
        }

        backendProbeTimeoutWorkItem?.cancel()
        backendProbeTimeoutWorkItem = nil

        guard let payloadText = message.body as? String else {
            showFailure(
                title: "前端连通性结果异常",
                detail: "桌面窗口返回了无法识别的 backend 探测结果类型。"
            )
            return
        }

        guard
            let payloadData = payloadText.data(using: .utf8),
            let payload = try? JSONSerialization.jsonObject(with: payloadData) as? [String: Any],
            let ok = payload["ok"] as? Bool
        else {
            showFailure(
                title: "前端连通性结果异常",
                detail: "桌面窗口未能返回可解析的 backend 健康检查结果。"
            )
            return
        }

        if ok {
            hideOverlay()
            return
        }

        let statusText = (payload["status"] as? Int).map { "HTTP \($0)" } ?? "请求失败"
        let errorText = (payload["error_message"] as? String) ?? "前端未收到可用响应。"
        showFailure(
            title: "前端无法连接本地 backend",
            detail: """
            \(statusText)：\(errorText)

            backend 虽已通过原生健康检查，但桌面窗口内的 Web 前端仍无法访问它，因此当前功能不会正常可用。
            """
        )
    }

    @objc private func retryStartup() {
        startWorkspace()
    }

    @objc private func openStreamlitAction() {
        openStreamlitBackend()
    }

    func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
        verifyFrontendBackendBridge()
    }

    func webView(
        _ webView: WKWebView,
        didFail navigation: WKNavigation!,
        withError error: Error
    ) {
        showFailure(title: "前端加载失败", detail: error.localizedDescription)
    }

    func webView(
        _ webView: WKWebView,
        didFailProvisionalNavigation navigation: WKNavigation!,
        withError error: Error
    ) {
        showFailure(title: "前端入口不可用", detail: error.localizedDescription)
    }
}

final class AppDelegate: NSObject, NSApplicationDelegate {
    private var windowController: WorkspaceWindowController?

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.setActivationPolicy(.regular)
        NSApp.mainMenu = buildMenu()

        let windowController = WorkspaceWindowController()
        self.windowController = windowController
        windowController.showWindow(nil)
        NSApp.activate(ignoringOtherApps: true)
        windowController.startWorkspace()
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        true
    }

    func applicationWillTerminate(_ notification: Notification) {
        windowController?.terminateOwnedBackendIfNeeded()
    }

    @objc private func reloadFrontendAction() {
        windowController?.reloadFrontend()
    }

    @objc private func openStreamlitAction() {
        windowController?.openStreamlitBackend()
    }

    @objc private func checkBackendAction() {
        windowController?.showBackendStatusPanel()
    }

    private func buildMenu() -> NSMenu {
        let mainMenu = NSMenu()

        let appMenuItem = NSMenuItem()
        mainMenu.addItem(appMenuItem)
        let appMenu = NSMenu()
        appMenuItem.submenu = appMenu
        appMenu.addItem(withTitle: "关于 \(DesktopConfig.appName)", action: nil, keyEquivalent: "")
        appMenu.addItem(.separator())
        appMenu.addItem(withTitle: "退出 \(DesktopConfig.appName)", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")

        let workspaceItem = NSMenuItem()
        workspaceItem.title = "工作台"
        mainMenu.addItem(workspaceItem)
        let workspaceMenu = NSMenu(title: "工作台")
        workspaceItem.submenu = workspaceMenu

        let reloadItem = NSMenuItem(
            title: "重新加载前端",
            action: #selector(reloadFrontendAction),
            keyEquivalent: "r"
        )
        reloadItem.target = self
        workspaceMenu.addItem(reloadItem)

        let backendItem = NSMenuItem(
            title: "检查 Backend 状态",
            action: #selector(checkBackendAction),
            keyEquivalent: "b"
        )
        backendItem.target = self
        workspaceMenu.addItem(backendItem)

        let streamlitItem = NSMenuItem(
            title: "打开 Streamlit 研究后台",
            action: #selector(openStreamlitAction),
            keyEquivalent: "s"
        )
        streamlitItem.target = self
        workspaceMenu.addItem(streamlitItem)

        return mainMenu
    }
}

let app = NSApplication.shared
let delegate = AppDelegate()
app.delegate = delegate
app.run()
