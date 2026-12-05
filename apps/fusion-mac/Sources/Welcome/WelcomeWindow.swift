// First-run welcome wizard. Three-step flow: product intro, setup, and
// success. The setup step persists config and spawns the server.
//
// Architecture
//   • `WelcomeWindowController` is the AppKit owner of the NSWindow + the
//     SwiftUI `WelcomeView`. AppDelegate creates one on first run only —
//     returning users never see this window.
//   • `WelcomeViewModel` is a @MainActor ObservableObject holding the wizard
//     state across pages, the validation, and the "Start Server" action.
//
// First-run trigger lives in `AppDelegate` (PR 10 addition). When settings.json
// already exists (re-entry), the Welcome page is skipped via app boot flow.

import AppKit
import SwiftUI
import os

// MARK: - Window controller

@MainActor
final class WelcomeWindowController: NSObject, NSWindowDelegate {
    static let willCloseNotification = Notification.Name("FusionWelcomeWillClose")

    private var window: NSWindow?
    private var vm: WelcomeViewModel?
    private weak var services: AppServices?
    private weak var server: ServerProcess?
    private let didFinish: (AppConfig, ServerProcess?) -> Void
    private let openApp: (AppSection) -> Void

    init(
        services: AppServices,
        server: ServerProcess?,
        didFinish: @escaping (AppConfig, ServerProcess?) -> Void,
        openApp: @escaping (AppSection) -> Void = { _ in }
    ) {
        self.services = services
        self.server = server
        self.didFinish = didFinish
        self.openApp = openApp
        super.init()
    }

    func show() {
        if let window {
            window.makeKeyAndOrderFront(self)
            NSApp.activate(ignoringOtherApps: true)
            return
        }
        guard let services else { return }

        let vm = WelcomeViewModel(services: services, server: server)
        vm.onFinish = { [weak self] config, server in
            guard let self else { return }
            self.didFinish(config, server)
        }
        vm.onOpenDashboard = { [weak self] in
            self?.close()
        }
        vm.onOpenApp = { [weak self] section in
            guard let self else { return }
            self.close()
            // Let the close notification rebuild the menubar first.
            DispatchQueue.main.async {
                MainActor.assumeIsolated { self.openApp(section) }
            }
        }
        vm.onClose = { [weak self] in
            self?.close()
        }
        self.vm = vm

        let root = WelcomeView(vm: vm)
            .environment(services)

        let hosting = NSHostingController(rootView: root)
        hosting.view.frame = NSRect(x: 0, y: 0, width: 680, height: 620)

        let win = NSWindow(
            contentRect: NSRect(x: 0, y: 0, width: 680, height: 620),
            styleMask: [.titled, .closable, .fullSizeContentView],
            backing: .buffered,
            defer: false
        )
        win.title = String(localized: "welcome.window.title",
                           defaultValue: "Welcome to FusionMLX",
                           bundle: .l10n,
                           comment: "Window title bar text for the Welcome wizard")
        win.titleVisibility = .hidden
        win.titlebarAppearsTransparent = true
        win.titlebarSeparatorStyle = .none
        win.backgroundColor = .windowBackgroundColor
        win.isMovableByWindowBackground = true
        win.contentViewController = hosting
        win.center()
        win.delegate = self
        win.isReleasedWhenClosed = false
        self.window = win

        win.makeKeyAndOrderFront(self)
        NSApp.activate(ignoringOtherApps: true)
    }

    func close() {
        window?.close()
    }

    // NSWindowDelegate

    nonisolated func windowWillClose(_ notification: Notification) {
        DispatchQueue.main.async {
            MainActor.assumeIsolated {
                self.handleWillClose()
            }
        }
    }

    /// Closing before Start Server is cancellation, not partial setup. Do not
    /// write settings.json or create the base path; AppDelegate will terminate
    /// so the next launch starts from the Welcome intro again.
    private func handleWillClose() {
        NotificationCenter.default.post(
            name: WelcomeWindowController.willCloseNotification,
            object: nil
        )
    }
}

// MARK: - View model

enum WelcomeStep: Equatable, Sendable {
    case intro
    case setup
    case hardwareDetect
    case recommend
    case complete
}

@MainActor
final class WelcomeViewModel: ObservableObject {
    @Published var step: WelcomeStep = .intro
    @Published var basePath: String
    @Published var modelDir: String
    @Published var portText: String
    @Published var apiKey: String = ""
    @Published var lastError: String?
    @Published var isStarting: Bool = false
    @Published var startCompleted: Bool = false

    /// Model source mirror: huggingface | hf-mirror | modelscope
    /// huggingface | hf-mirror | modelscope. Mainland-China users default to
    /// the HF mirror (huggingface.co is unreliable there); applied to the
    /// server's download settings right after the server starts.
    @Published var modelSource: String = WelcomeViewModel.defaultModelSource()

    nonisolated static func defaultModelSource(region: Locale.Region? = Locale.current.region) -> String {
        region == .chinaMainland ? "hf-mirror" : "huggingface"
    }
    /// Use case: agent | coding | chat
    @Published var useCase: String = "agent"

    // MARK: Hardware detection + recommendation (whichllm bridge)
    /// Detected hardware. Seeded with a ProcessInfo quick-detect so the
    /// wizard shows something immediately; the whichllm bridge refines it.
    @Published var hardwareInfo: HardwareInfoDTO = HardwareInfoDTO.quickDetect()
    /// Model recommendations for the detected hardware + use case.
    @Published var recommendations: [ModelRecommendationDTO] = []
    @Published var selectedModelIndex: Int = 0
    @Published var recommendError: String?
    @Published var isRecommending: Bool = false

    func beginHardwareDetection() {
        step = .hardwareDetect
        hardwareInfo = HardwareInfoDTO.quickDetect()
        Logger(subsystem: "com.fusion.studio", category: "welcome").info("Hardware detection started (quickDetect: \(self.hardwareInfo.cpu, privacy: .public))")
    }

    func beginRecommendation() {
        step = .recommend
        Logger(subsystem: "com.fusion.studio", category: "welcome").info("Recommendation step entered (\(self.recommendations.count) cached rows)")
    }

    func backToSetup() {
        step = .setup
    }

    func backToHardwareDetect() {
        step = .hardwareDetect
    }

    // MARK: Editable recommendation fields
    @Published var editMaxContext: Int = 65536
    @Published var editMaxTokens: Int = 4096
    @Published var editCacheEnabled: Bool = true
    @Published var editIdleTimeout: Int = 300
    @Published var editDflash: Bool = false
    @Published var editDspark: Bool = false
    @Published var editTurboquant: Bool = false
    @Published var validationWarning: String?

    // MARK: Recommended model download
    /// Download state per model repo ID: repoId -> status
    @Published var modelDownloads: [String: String] = [:]  // idle|downloading|done|error
    @Published var downloadErrors: [String: String] = [:]
    /// Which models the user has checked for download
    @Published var selectedModels: Set<String> = []

    struct ModelOption: Identifiable {
        let id: String          // HF repo ID (MLX weights)
        let displayName: String
        let reason: String
        let sizeGB: Double      // approximate download size
    }

    /// MLX-format repos only (the server cannot run GGUF), sized to leave
    /// room for the KV cache in unified memory. Repo IDs verified on
    /// huggingface.co / hf-mirror.com (2026-12).
    var recommendedModels: [ModelOption] {
        Self.recommendedModels(useCase: useCase,
                               ramGB: Double(ProcessInfo.processInfo.physicalMemory) / 1_073_741_824)
    }

    static func recommendedModels(useCase: String, ramGB: Double) -> [ModelOption] {
        let fast = String(localized: "welcome.recommend.reason.fast",
                          defaultValue: "Fast and light",
                          bundle: .l10n,
                          comment: "Reason shown under a small recommended model")
        let balanced = String(localized: "welcome.recommend.reason.balanced",
                              defaultValue: "Best balance for \(Int(ramGB.rounded())) GB memory",
                              bundle: .l10n,
                              comment: "Reason under the top recommended model; placeholder is the Mac's memory in GB")
        let quality = String(localized: "welcome.recommend.reason.quality",
                             defaultValue: "Higher quality, slower",
                             bundle: .l10n,
                             comment: "Reason under the larger alternative recommended model")
        let moe = String(localized: "welcome.recommend.reason.moe",
                         defaultValue: "MoE: large-model quality at small-model speed",
                         bundle: .l10n,
                         comment: "Reason under a mixture-of-experts recommended model")
        let qwen3_4b = ModelOption(id: "mlx-community/Qwen3-4B-4bit", displayName: "Qwen3 4B", reason: fast, sizeGB: 2.3)
        let qwen3_8b = ModelOption(id: "mlx-community/Qwen3-8B-4bit", displayName: "Qwen3 8B", reason: balanced, sizeGB: 4.6)
        switch useCase {
        case "coding":
            if ramGB >= 48 {
                return [
                    ModelOption(id: "mlx-community/Qwen3-Coder-30B-A3B-Instruct-4bit", displayName: "Qwen3 Coder 30B-A3B", reason: balanced, sizeGB: 17.2),
                    ModelOption(id: "mlx-community/Qwen3-32B-4bit", displayName: "Qwen3 32B", reason: quality, sizeGB: 18.4),
                ]
            }
            if ramGB >= 16 { return [qwen3_8b, qwen3_4b] }
            return [ModelOption(id: qwen3_4b.id, displayName: qwen3_4b.displayName, reason: balanced, sizeGB: qwen3_4b.sizeGB)]
        case "agent":
            if ramGB >= 96 {
                return [
                    ModelOption(id: "mlx-community/Qwen3-30B-A3B-4bit", displayName: "Qwen3 30B-A3B", reason: balanced, sizeGB: 17.2),
                    ModelOption(id: "mlx-community/gpt-oss-120b-MXFP4-Q8", displayName: "gpt-oss 120B", reason: quality, sizeGB: 65.0),
                ]
            }
            if ramGB >= 32 {
                return [
                    ModelOption(id: "mlx-community/Qwen3-30B-A3B-4bit", displayName: "Qwen3 30B-A3B", reason: balanced, sizeGB: 17.2),
                    ModelOption(id: "mlx-community/gpt-oss-20b-MXFP4-Q8", displayName: "gpt-oss 20B", reason: moe, sizeGB: 12.1),
                ]
            }
            if ramGB >= 16 { return [qwen3_8b, qwen3_4b] }
            return [ModelOption(id: qwen3_4b.id, displayName: qwen3_4b.displayName, reason: balanced, sizeGB: qwen3_4b.sizeGB)]
        default: // chat
            if ramGB >= 48 {
                return [
                    ModelOption(id: "mlx-community/Qwen3.5-9B-4bit", displayName: "Qwen3.5 9B", reason: balanced, sizeGB: 5.6),
                    ModelOption(id: "mlx-community/gemma-3-27b-it-4bit", displayName: "Gemma 3 27B", reason: quality, sizeGB: 16.9),
                ]
            }
            if ramGB >= 16 {
                return [
                    ModelOption(id: "mlx-community/Qwen3.5-9B-4bit", displayName: "Qwen3.5 9B", reason: balanced, sizeGB: 5.6),
                    qwen3_4b,
                ]
            }
            return [ModelOption(id: qwen3_4b.id, displayName: qwen3_4b.displayName, reason: balanced, sizeGB: qwen3_4b.sizeGB)]
        }
    }

    /// Switch use case and pre-select its top pick, so a first-time user can
    /// press Start and end up with a working model.
    func selectUseCase(_ newValue: String) {
        useCase = newValue
        loadRecommendedEdits()
        selectedModels = recommendedModels.first.map { [$0.id] } ?? []
    }

    func toggleModelSelection(_ repoId: String) {
        if selectedModels.contains(repoId) { selectedModels.remove(repoId) }
        else { selectedModels.insert(repoId) }
    }

    func selectAllModels() {
        selectedModels = Set(recommendedModels.map(\.id))
    }

    func downloadSelectedModels() {
        guard let services else { return }
        for repoId in selectedModels {
            guard modelDownloads[repoId] != "downloading" else { continue }
            modelDownloads[repoId] = "downloading"
            Task {
                do {
                    let resp = try await services.client.startHFDownload(repoId: repoId, hfToken: "")
                    if resp.success {
                        modelDownloads[repoId] = "done"
                    } else {
                        modelDownloads[repoId] = "error"
                        downloadErrors[repoId] = "Failed to start"
                    }
                } catch {
                    modelDownloads[repoId] = "error"
                    downloadErrors[repoId] = error.localizedDescription
                }
            }
        }
    }

    // MARK: Recommended settings (computed from hardware + use case)
    var recommendedMaxContext: Int {
        let ramGB = Double(ProcessInfo.processInfo.physicalMemory) / 1_073_741_824
        if useCase == "coding" { return ramGB >= 64 ? 131072 : 65536 }
        if useCase == "agent" { return ramGB >= 64 ? 65536 : 32768 }
        return ramGB >= 64 ? 32768 : 16384
    }
    var recommendedMaxTokens: Int {
        let ramGB = Double(ProcessInfo.processInfo.physicalMemory) / 1_073_741_824
        if useCase == "coding" { return ramGB >= 64 ? 8192 : 4096 }
        return ramGB >= 64 ? 4096 : 2048
    }
    var recommendedCacheEnabled: Bool {
        (try? FileManager.default.attributesOfFileSystem(forPath: NSHomeDirectory()))
            .flatMap { $0[.systemFreeSize] as? Int64 }
            .map { $0 > 100_000_000_000 } ?? false
    }
    var recommendedIdleTimeout: Int {
        let ramGB = Double(ProcessInfo.processInfo.physicalMemory) / 1_073_741_824
        if useCase == "agent" { return ramGB >= 64 ? 600 : 1200 }
        return ramGB >= 64 ? 300 : 600
    }

    var recommendedModelReason: String {
        let ramGB = Double(ProcessInfo.processInfo.physicalMemory) / 1_073_741_824
        let chip = detectChipName()
        if useCase == "coding" {
            return "Best for coding: large context (\(recommendedMaxContext) tokens) on \(chip) with \(Int(ramGB))GB unified memory"
        }
        if useCase == "agent" {
            return "Best for agents: balanced throughput on \(chip) (\(Int(ramGB))GB RAM, \(gpuBandwidthFromChip(chip: chip) ?? 0)GB/s bandwidth)"
        }
        return "Best for chat: quality-speed balance on \(chip) (\(Int(ramGB))GB RAM)"
    }
    var recommendedDflash: Bool { useCase == "agent" }
    var recommendedDspark: Bool { useCase == "coding" }
    var recommendedTurboquant: Bool {
        let ramGB = Double(ProcessInfo.processInfo.physicalMemory) / 1_073_741_824
        return ramGB >= 64
    }

    func validateRecommendedSettings() {
        let ramGB = Double(ProcessInfo.processInfo.physicalMemory) / 1_073_741_824
        if editMaxContext > 262144 {
            validationWarning = "Max context 262K+ may exceed \(Int(ramGB))GB RAM capacity"
        } else if editMaxContext > 131072 && ramGB < 64 {
            validationWarning = "Max context 128K+ recommended only for 64GB+ RAM (you have \(Int(ramGB))GB)"
        } else if editMaxTokens > 16384 {
            validationWarning = "Max tokens 16K+ unusual for most models"
        } else if editIdleTimeout < 60 {
            validationWarning = "Idle timeout <60s may cause frequent reloads"
        } else if editIdleTimeout > 3600 && ramGB < 32 {
            validationWarning = "Long timeout on \(Int(ramGB))GB RAM may cause memory pressure"
        } else {
            validationWarning = nil
        }
    }

    func loadRecommendedEdits() {
        editMaxContext = recommendedMaxContext
        editMaxTokens = recommendedMaxTokens
        editCacheEnabled = recommendedCacheEnabled
        editIdleTimeout = recommendedIdleTimeout
        editDflash = recommendedDflash
        editDspark = recommendedDspark
        editTurboquant = recommendedTurboquant
        validationWarning = nil
    }

    func detectChipName() -> String {
        var size = 0; sysctlbyname("machdep.cpu.brand_string", nil, &size, nil, 0)
        guard size > 0 else { return "Apple Silicon" }
        var buf = [CChar](repeating: 0, count: size)
        sysctlbyname("machdep.cpu.brand_string", &buf, &size, nil, 0)
        return String(cString: buf).trimmingCharacters(in: .whitespaces)
    }

    func gpuBandwidthFromChip(chip: String) -> Int? {
        let c = chip.uppercased()
        if c.contains("M5 MAX") { return 614 }
        if c.contains("M5 PRO") { return 307 }
        if c.contains("M5") { return 153 }
        if c.contains("M4 ULTRA") { return 819 }
        if c.contains("M4 MAX") { return 546 }
        if c.contains("M4 PRO") { return 273 }
        if c.contains("M4") { return 120 }
        if c.contains("M3 ULTRA") { return 800 }
        if c.contains("M3 MAX") { return 400 }
        if c.contains("M3 PRO") { return 150 }
        if c.contains("M3") { return 100 }
        if c.contains("M2 ULTRA") { return 800 }
        if c.contains("M2 MAX") { return 400 }
        if c.contains("M2 PRO") { return 200 }
        if c.contains("M2") { return 100 }
        if c.contains("M1 ULTRA") { return 800 }
        if c.contains("M1 MAX") { return 400 }
        if c.contains("M1 PRO") { return 200 }
        if c.contains("M1") { return 68 }
        return nil
    }

    var onFinish: ((AppConfig, ServerProcess?) -> Void)?
    var onOpenDashboard: (() -> Void)?
    var onOpenApp: ((AppSection) -> Void)?
    var onClose: (() -> Void)?

    private weak var services: AppServices?
    private weak var server: ServerProcess?

    init(services: AppServices, server: ServerProcess?) {
        self.services = services
        self.server = server
        let cfg = services.config
        self.basePath = cfg.basePath.isEmpty ? AppConfig.defaultBasePath() : cfg.basePath
        self.modelDir = cfg.modelDir
        self.portText = String(cfg.port)
        self.apiKey = cfg.apiKey ?? ""
    }

    /// Single-page validation gate — runs Storage + API-key checks in
    /// sequence and surfaces the first failure into `lastError`.
    func validateSetup() -> Bool {
        validateStorage() && validateApiKey()
    }

    func beginSetup() {
        step = .setup
        lastError = nil
    }

    func backToIntro() {
        guard !isStarting else { return }
        step = .intro
        lastError = nil
    }

    func requestClose() {
        onClose?()
    }

    // MARK: Validation

    func validateStorage() -> Bool {
        let trimmedBase = basePath.trimmingCharacters(in: .whitespaces)
        guard !trimmedBase.isEmpty else {
            lastError = String(localized: "welcome.error.base_dir_required",
                               defaultValue: "Base directory is required.",
                               bundle: .l10n,
                               comment: "Welcome wizard validation: empty base path")
            return false
        }
        guard let port = Int(portText.trimmingCharacters(in: .whitespaces)),
              (1...65535).contains(port) else {
            lastError = String(localized: "welcome.error.port_out_of_range",
                               defaultValue: "Port must be a number between 1 and 65535.",
                               bundle: .l10n,
                               comment: "Welcome wizard validation: port not in valid range")
            return false
        }
        _ = port
        lastError = nil
        return true
    }

    func validateApiKey() -> Bool {
        let key = apiKey.trimmingCharacters(in: .whitespaces)
        guard key.count >= 4 else {
            lastError = String(localized: "welcome.error.key_too_short",
                               defaultValue: "API key must be at least 4 characters.",
                               bundle: .l10n,
                               comment: "Welcome wizard validation: api key below min length")
            return false
        }
        guard !key.contains(where: { $0.isWhitespace }) else {
            lastError = String(localized: "welcome.error.key_whitespace",
                               defaultValue: "API key must not contain whitespace.",
                               bundle: .l10n,
                               comment: "Welcome wizard validation: api key contains spaces")
            return false
        }
        guard key.unicodeScalars.allSatisfy({ $0.value >= 0x20 && $0.value < 0x7F }) else {
            lastError = String(localized: "welcome.error.key_non_ascii",
                               defaultValue: "API key must contain only printable ASCII.",
                               bundle: .l10n,
                               comment: "Welcome wizard validation: api key has non-printable or non-ASCII chars")
            return false
        }
        lastError = nil
        return true
    }

    // MARK: Folder picker

    func browseBaseDirectory() {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.canCreateDirectories = true
        panel.allowsMultipleSelection = false
        panel.prompt = String(localized: "welcome.browse.prompt",
                              defaultValue: "Select",
                              bundle: .l10n,
                              comment: "NSOpenPanel button label for the Welcome wizard's folder pickers")
        panel.message = String(localized: "welcome.browse.base_message",
                               defaultValue: "Choose a parent folder. A .fusion-mlx directory will be created inside it.",
                               bundle: .l10n,
                               comment: "NSOpenPanel message when picking the Base Directory in Welcome wizard")
        if panel.runModal() == .OK, let url = panel.url {
            basePath = url.appendingPathComponent(".fusion-mlx", isDirectory: true).path
        }
    }

    func browseModelDirectory() {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.canCreateDirectories = true
        panel.allowsMultipleSelection = false
        panel.prompt = String(localized: "welcome.browse.prompt",
                              defaultValue: "Select",
                              bundle: .l10n,
                              comment: "NSOpenPanel button label for the Welcome wizard's folder pickers")
        panel.message = String(localized: "welcome.browse.model_message",
                               defaultValue: "Choose the directory containing your model files.",
                               bundle: .l10n,
                               comment: "NSOpenPanel message when picking the Model Directory in Welcome wizard")
        if panel.runModal() == .OK, let url = panel.url {
            modelDir = url.path
        }
    }

    // MARK: Finish

    func startServer() async -> Bool {
        guard let services else { return false }
        isStarting = true
        defer { isStarting = false }

        // 1. Persist AppConfig.
        guard let port = Int(portText.trimmingCharacters(in: .whitespaces)) else {
            lastError = String(localized: "welcome.error.invalid_port",
                               defaultValue: "Invalid port.",
                               bundle: .l10n,
                               comment: "Welcome wizard: port field couldn't be parsed as an integer")
            return false
        }
        let trimmedKey = apiKey.trimmingCharacters(in: .whitespaces)
        let resolvedBase = ((basePath.trimmingCharacters(in: .whitespaces)
                             as NSString).expandingTildeInPath as NSString)
            .standardizingPath
        var config = services.config
        config.bindAddress = "127.0.0.1"
        config.basePath = resolvedBase
        config.port = port
        // modelDir is always a literal path. The wizard's "Reset" button
        // clears the field — interpret that as "use the default for the
        // basePath I just picked" rather than persisting an empty string.
        let trimmedDir = modelDir.trimmingCharacters(in: .whitespaces)
        let resolvedModelDir = trimmedDir.isEmpty
            ? AppConfig.defaultModelDir(forBasePath: resolvedBase)
            : trimmedDir
        config.setModelDirs([resolvedModelDir])
        // hf_endpoint is set later from Downloads → "HF Mirror" — we don't
        // touch the existing value here so a returning user's mirror choice
        // survives a re-entry into the wizard.
        config.apiKey = trimmedKey

        // Ensure the base directory exists before spawning the server. The
        // Python child creates `<base>/settings.json` on first start; if the
        // directory is missing, it bails with "Cannot create directory".
        do {
            try FileManager.default.createDirectory(
                at: URL(fileURLWithPath: resolvedBase),
                withIntermediateDirectories: true
            )
        } catch {
            lastError = String(localized: "welcome.error.mkdir_failed",
                               defaultValue: "Cannot create base directory: \(error.localizedDescription)",
                               bundle: .l10n,
                               comment: "Welcome wizard: mkdir on the base path failed; placeholder is the system error message")
            return false
        }

        // When the user kept the default ~/.fusion-mlx, clear every override.
        let isDefault = (resolvedBase == AppConfig.defaultBasePath())
        AppConfig.persistBasePath(isDefault ? nil : resolvedBase)

        do {
            try config.save()
        } catch {
            lastError = String(localized: "welcome.error.save_config_failed",
                               defaultValue: "Failed to save config: \(error.localizedDescription)",
                               bundle: .l10n,
                               comment: "Welcome wizard: writing settings.json failed; placeholder is the system error message")
            return false
        }
        services.updateConfig(config)

        // 2. Build a ServerProcess if AppDelegate didn't already pre-stage one
        // (first-run path defers spawning until the wizard finishes).
        let proc: ServerProcess
        if let existing = server {
            proc = existing
        } else {
            do {
                let runtime = try PythonRuntime.resolve()
                proc = ServerProcess(
                    runtime: runtime,
                    bindAddress: config.bindAddress,
                    port: config.port,
                    basePath: URL(fileURLWithPath: config.basePath, isDirectory: true)
                )
            } catch {
                lastError = String(localized: "welcome.error.python_runtime_failed",
                                   defaultValue: "Failed to locate Python runtime: \(error.localizedDescription)",
                                   bundle: .l10n,
                                   comment: "Welcome wizard: PythonRuntime.resolve() threw; placeholder is the system error message")
                return false
            }
        }
        services.bind(server: proc)

        // 3. Start the server (port-conflict surfaces inline; user can edit
        // the port and tap again).
        do {
            switch try proc.start() {
            case .started, .alreadyRunning:
                break
            case .portConflict(let conflict):
                lastError = conflict.isFusion
                    ? String(localized: "welcome.error.port_in_use_fusion",
                             defaultValue: "Port \(String(config.port)) is already in use (FusionMLX server already running).",
                             bundle: .l10n,
                             comment: "Welcome wizard: bind() failed because another FusionMLX instance owns the port")
                    : String(localized: "welcome.error.port_in_use",
                             defaultValue: "Port \(String(config.port)) is already in use.",
                             bundle: .l10n,
                             comment: "Welcome wizard: bind() failed because some other process owns the port")
                return false
            }
        } catch {
            lastError = String(localized: "welcome.error.start_server_failed",
                               defaultValue: "Failed to start server: \(error.localizedDescription)",
                               bundle: .l10n,
                               comment: "Welcome wizard: ServerProcess.start() threw; placeholder is the system error message")
            return false
        }

        // 4. Best-effort post-start fix-ups: setup-api-key (or login if the
        // server already had one) + hf_endpoint patch. None of these are
        // fatal on first run — the user can re-do them in Security /
        // Server screens.
        // Give the server a beat to bind, then wait until the health-check
        // loop has confirmed /health 200 (cap 8s so a hung server doesn't
        // freeze the wizard).
        try? await Task.sleep(for: .milliseconds(500))
        await waitUntilHealthyOrTimeout(proc: proc, timeout: 8)

        _ = await setupServerApiKey(client: services.client, key: trimmedKey)
        await applyModelSource(client: services.client)
        // Downloads go through the server, so they can only start now.
        if !selectedModels.isEmpty {
            downloadSelectedModels()
        }

        startCompleted = true
        step = .complete
        onFinish?(config, proc)
        return true
    }

    /// Opens the admin dashboard after the setup step has started the server.
    @discardableResult
    func openWebDashboard() -> Bool {
        guard let services else { return false }
        // Use /admin/auto-login with API key so the browser gets a session cookie
        if let url = MenubarController.webAdminURL(
            host: services.config.host,
            port: services.config.port,
            apiKey: services.config.apiKey
        ) {
            NSWorkspace.shared.open(url)
            onOpenDashboard?()
            return true
        }
        // Fallback: try the dashboard directly (will show login page)
        guard let url = AppConfig.httpURL(
            host: services.config.host,
            port: services.config.port,
            path: "/admin/auto-login"
        ) else {
            return false
        }
        NSWorkspace.shared.open(url)
        onOpenDashboard?()
        return true
    }

    static func hfEndpoint(forModelSource source: String) -> String {
        source == "hf-mirror" ? "https://hf-mirror.com" : ""
    }

    private func applyModelSource(client: FusionClient) async {
        let endpoint = Self.hfEndpoint(forModelSource: modelSource)
        do {
            _ = try await client.updateGlobalSettings(GlobalSettingsPatch(hfEndpoint: endpoint))
        } catch {
            Logger(subsystem: "com.fusion.studio", category: "welcome")
                .error("Applying model source \(self.modelSource, privacy: .public) failed: \(error.localizedDescription, privacy: .public)")
            lastError = String(localized: "welcome.error.model_source_failed",
                               defaultValue: "Server started, but the download source could not be saved. Set it in Downloads → Configure mirror.",
                               bundle: .l10n,
                               comment: "Welcome wizard: PATCH hf_endpoint failed after the server started")
        }
    }

    /// Opens the native app window on the screen that matters next: the
    /// download queue when models were picked, the model library otherwise.
    func openApp() {
        onOpenApp?(selectedModels.isEmpty ? .models : .downloads)
    }

    private func setupServerApiKey(client: FusionClient, key: String) async -> Bool {
        // Try setup-api-key (fresh install). When the server already has a
        // key set, the endpoint returns 400 — we swallow that and let
        // `FusionClient`'s 401 auto-login handle the next authenticated call.
        // The server is local-only on first run, so we don't need an
        // explicit login round-trip here.
        do {
            _ = try await client.setupApiKey(key, confirm: key)
            return true
        } catch {
            return false
        }
    }

    private func waitUntilHealthyOrTimeout(proc: ServerProcess, timeout: TimeInterval) async {
        let deadline = Date().addingTimeInterval(timeout)
        while Date() < deadline {
            if case .running = proc.state { return }
            try? await Task.sleep(for: .milliseconds(200))
        }
    }
}

// MARK: - View

struct WelcomeView: View {
    @ObservedObject var vm: WelcomeViewModel
    @Environment(\.colorScheme) private var scheme

    var body: some View {
        let theme = scheme == .dark ? FusionTheme.dark : FusionTheme.light
        ZStack {
            WelcomeBackdrop()
                .ignoresSafeArea()

            VStack(spacing: 0) {
                Group {
                    switch vm.step {
                    case .intro:
                        WelcomeIntroBody()
                    case .setup:
                        WelcomeSetupBody(vm: vm)
                    case .hardwareDetect:
                        WelcomeHardwareDetectBody(vm: vm)
                    case .recommend:
                        WelcomeRecommendBody(vm: vm)
                    case .complete:
                        WelcomeCompleteBody(vm: vm)
                    }
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)
                WelcomeFooter(vm: vm)
            }
        }
        .overlay(alignment: .topTrailing) {
            LanguageMenu()
                .padding(.top, 12)
                .padding(.trailing, 16)
        }
        .environment(\.fusionTheme, theme)
        .environment(\.locale, L10n.locale)
        .frame(width: 680, height: 620)
    }
}

// MARK: - Welcome redesign

private enum WelcomeStyle {
    static let bg = Color(nsColor: .windowBackgroundColor)
    static let panel = Color(nsColor: .controlBackgroundColor)
    static let panelBorder = Color(nsColor: .separatorColor)
    static let text = Color(nsColor: .labelColor)
    static let muted = Color(nsColor: .secondaryLabelColor)
    static let faint = Color(nsColor: .tertiaryLabelColor)
    static let fill = Color(nsColor: .quaternaryLabelColor).opacity(0.16)
    static let accent = Color.accentColor
}

private struct WelcomeBackdrop: View {
    var body: some View {
        WelcomeStyle.bg
    }
}

private struct WelcomeIntroBody: View {
    var body: some View {
        VStack(spacing: 24) {
            Spacer(minLength: 18)
            WelcomeIcon(size: 88)

            VStack(spacing: 14) {
                Text(String(localized: "welcome.header.title",
                            defaultValue: "FusionMLX",
                            bundle: .l10n,
                            comment: "Main heading shown on the Welcome wizard"))
                    .font(.fusionDisplay(48, weight: .semibold))
                    .foregroundStyle(WelcomeStyle.text)
                    .multilineTextAlignment(.center)
                    .fixedSize(horizontal: false, vertical: true)
                Text(String(localized: "welcome.header.subtitle",
                            defaultValue: "Local AI, no more waiting.",
                            bundle: .l10n,
                            comment: "Short tagline under the Welcome wizard's main heading"))
                    .font(.fusionDisplay(25, weight: .semibold))
                    .foregroundStyle(WelcomeStyle.text)
                    .multilineTextAlignment(.center)
                Text(String(localized: "welcome.header.tagline",
                            defaultValue: "macOS-native MLX server with smart caching.\nClaude Code, OpenClaw, and Cursor respond in 5 seconds, not 90.",
                            bundle: .l10n,
                            comment: "Sub-tagline under the Welcome wizard's main heading"))
                    .font(.fusionText(15))
                    .foregroundStyle(WelcomeStyle.muted)
                    .multilineTextAlignment(.center)
                    .lineSpacing(5)
                    .frame(maxWidth: 540)
                    .padding(.top, 6)
            }

            HStack(spacing: 10) {
                FeaturePill(icon: "lock.fill",
                            title: String(localized: "welcome.pill.local",
                                          defaultValue: "Runs locally",
                                          bundle: .l10n,
                                          comment: "Welcome intro feature pill: data stays on this Mac"))
                FeaturePill(icon: "memorychip", title: "MLX")
                FeaturePill(icon: "bolt.fill",
                            title: String(localized: "welcome.pill.cache",
                                          defaultValue: "Smart caching",
                                          bundle: .l10n,
                                          comment: "Welcome intro feature pill: prompt cache"))
            }
            .padding(.top, 8)

            Text(String(localized: "welcome.header.meta",
                        defaultValue: "Apple Silicon · macOS-native · Apache 2.0",
                        bundle: .l10n,
                        comment: "Short metadata line on the Welcome intro page"))
                .font(.fusionText(12))
                .foregroundStyle(WelcomeStyle.faint)

            Spacer(minLength: 28)
        }
        .frame(maxWidth: .infinity)
        .padding(.horizontal, 54)
    }
}

private struct WelcomeSetupBody: View {
    @ObservedObject var vm: WelcomeViewModel
    @State private var keyVisible: Bool = false

    private var settingsPathDisplay: String {
        let path = (vm.basePath as NSString).appendingPathComponent("settings.json")
        return (path as NSString).abbreviatingWithTildeInPath
    }

    var body: some View {
        VStack(spacing: 22) {
            WelcomeIcon(size: 70)

            VStack(spacing: 6) {
                Text(String(localized: "welcome.setup.title",
                            defaultValue: "Set up your local server",
                            bundle: .l10n,
                            comment: "Heading on the Welcome setup page"))
                    .font(.fusionDisplay(24, weight: .semibold))
                    .foregroundStyle(WelcomeStyle.text)
                Text(String(localized: "welcome.intro",
                            defaultValue: "Choose where models live, pick a port, and create the API key you'll use from apps and the web dashboard.",
                            bundle: .l10n,
                            comment: "Intro paragraph at the top of the Welcome wizard's setup body"))
                    .font(.fusionText(13))
                    .foregroundStyle(WelcomeStyle.muted)
                    .multilineTextAlignment(.center)
                    .lineSpacing(2)
                    .frame(maxWidth: 480)
            }

            VStack(alignment: .leading, spacing: 18) {
                VStack(spacing: 0) {
                    SettingRow(
                        icon: "number",
                        title: String(localized: "welcome.storage.port.label",
                                      defaultValue: "Port",
                                      bundle: .l10n,
                                      comment: "Row label for the server port field in Welcome wizard"),
                        subtitle: String(localized: "welcome.storage.port.sub",
                                         defaultValue: "Default 11435. Change this only if the port is already in use.",
                                         bundle: .l10n,
                                         comment: "Sublabel for the port field with the recommended default")
                    ) {
                        TextInput(text: $vm.portText, mono: true, width: 96)
                    }
                    .help(String(localized: "welcome.setup.local.body",
                                 defaultValue: "FusionMLX binds to 127.0.0.1 on first run, so clients on this Mac can use it without exposing the server to your network.",
                                 bundle: .l10n,
                                 comment: "Tooltip on the Welcome port row explaining the loopback-only bind"))

                    WelcomeDivider()

                    SettingRow(
                        icon: "folder",
                        title: String(localized: "welcome.storage.model_dir.label",
                                      defaultValue: "Model Directory",
                                      bundle: .l10n,
                                      comment: "Row label for the Model Directory picker in Welcome wizard"),
                        subtitle: String(localized: "welcome.storage.model_dir.sub",
                                         defaultValue: "Where downloaded models are stored.",
                                         bundle: .l10n,
                                         comment: "Sublabel explaining the model directory")
                    ) {
                        HStack(spacing: 8) {
                            Text(vm.modelDir.isEmpty
                                 ? AppConfig.defaultModelDir(forBasePath: vm.basePath)
                                 : vm.modelDir)
                                .font(.fusionMono(11))
                                .foregroundStyle(WelcomeStyle.muted)
                                .lineLimit(1)
                                .truncationMode(.middle)
                                .frame(width: 232, alignment: .trailing)
                            Button {
                                vm.browseModelDirectory()
                            } label: {
                                Image(systemName: "folder")
                                    .font(.system(size: 13, weight: .semibold))
                            }
                            .buttonStyle(.fusion(.normal, size: .small))
                            .disabled(vm.isStarting)
                            .help(String(localized: "welcome.button.browse",
                                         defaultValue: "Browse...",
                                         bundle: .l10n,
                                         comment: "Folder picker trigger button in Welcome wizard"))
                        }
                    }

                    WelcomeDivider()

                    SettingRow(
                        icon: "arrow.down.circle",
                        title: String(localized: "welcome.source.label",
                                      defaultValue: "Download Source",
                                      bundle: .l10n,
                                      comment: "Row label for the model download source picker in Welcome wizard"),
                        subtitle: String(localized: "welcome.source.sub",
                                         defaultValue: "Use the mirror if huggingface.co is slow or blocked.",
                                         bundle: .l10n,
                                         comment: "Sublabel explaining when to pick the HF mirror")
                    ) {
                        Segmented(selection: $vm.modelSource, options: [
                            ("huggingface", "huggingface.co"),
                            ("hf-mirror", String(localized: "welcome.source.mirror",
                                                 defaultValue: "HF Mirror",
                                                 bundle: .l10n,
                                                 comment: "Segment label for hf-mirror.com in the Welcome download source picker")),
                        ])
                        .frame(width: 232)
                    }

                    WelcomeDivider()

                    SettingRow(
                        icon: "key",
                        title: String(localized: "welcome.api_key.label",
                                  defaultValue: "API Key",
                                  bundle: .l10n,
                                  comment: "Row label for the primary API key field in Welcome wizard"),
                        subtitle: String(localized: "welcome.api_key.sub",
                                         defaultValue: "This key is also your Web Dashboard login password.",
                                         bundle: .l10n,
                                         comment: "Sublabel explaining API key usage")
                    ) {
                        HStack(spacing: 0) {
                            TextInput("welcome.api_key.placeholder", text: $vm.apiKey, placeholder: "sk-fusion-…", isSecure: !keyVisible, mono: true, width: 210)
                            Button {
                                keyVisible.toggle()
                            } label: {
                                Image(systemName: keyVisible ? "eye.slash" : "eye")
                                    .font(.system(size: 13, weight: .semibold))
                            }
                            .disabled(vm.isStarting)
                            .help(keyVisible
                                  ? String(localized: "welcome.api_key.hide",
                                           defaultValue: "Hide key",
                                           bundle: .l10n,
                                           comment: "Tooltip on the eye-slash button that masks the API key field")
                                  : String(localized: "welcome.api_key.show",
                                           defaultValue: "Show key",
                                           bundle: .l10n,
                                           comment: "Tooltip on the eye button that unmasks the API key field"))

                            Button {
                                vm.apiKey = APIKeyGenerator.random()
                                keyVisible = true
                            } label: {
                                Image(systemName: "arrow.triangle.2.circlepath")
                            }
                            .help(String(localized: "security.api_key.generate",
                                         defaultValue: "Generate a random key",
                                         bundle: .l10n,
                                         comment: "Tooltip on the API key regenerate button"))
                        }
                        .buttonStyle(.fusion(.plain, size: .small))
                    }
                }
                .background(WelcomeStyle.panel)
                .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
                .overlay(
                    RoundedRectangle(cornerRadius: 12, style: .continuous)
                        .strokeBorder(WelcomeStyle.panelBorder.opacity(0.45), lineWidth: 0.5)
                )

                Text(String(localized: "welcome.hint.settings_path_at",
                            defaultValue: "Settings are stored in \(settingsPathDisplay).",
                            bundle: .l10n,
                            comment: "Hint line under the API key section; placeholder is the settings.json path (home shortened to ~)"))
                    .font(.fusionText(11))
                    .foregroundStyle(WelcomeStyle.faint)
                    .frame(maxWidth: .infinity, alignment: .center)
            }
            .frame(width: 560)
        }
        .padding(.horizontal, 48)
        .padding(.top, 18)
        .padding(.bottom, 6)
        .disabled(vm.isStarting)
    }
}

private struct WelcomeCompleteBody: View {
    @ObservedObject var vm: WelcomeViewModel

    private var completeDescription: String {
        let address = "http://127.0.0.1:\(vm.portText)"
        return vm.selectedModels.isEmpty
            ? String(localized: "welcome.complete.description.no_models",
                     defaultValue: "FusionMLX is running at \(address). Download a model to start chatting or connect your coding tools.",
                     bundle: .l10n,
                     comment: "Welcome completion text when no model was picked; placeholder is the server URL")
            : String(localized: "welcome.complete.description.downloading",
                     defaultValue: "FusionMLX is running at \(address). Your models are downloading — follow the progress in the app.",
                     bundle: .l10n,
                     comment: "Welcome completion text when models are downloading; placeholder is the server URL")
    }

    var body: some View {
        VStack(spacing: 24) {
            Spacer(minLength: 34)
            WelcomeIcon(size: 84)

            Image(systemName: "checkmark.circle.fill")
                .font(.system(size: 42, weight: .semibold))
                .foregroundStyle(WelcomeStyle.accent)
                .accessibilityHidden(true)

            VStack(spacing: 10) {
                Text(String(localized: "welcome.complete.title",
                            defaultValue: "All set!",
                            bundle: .l10n,
                            comment: "Heading on the Welcome completion page"))
                    .font(.fusionDisplay(30, weight: .semibold))
                    .foregroundStyle(WelcomeStyle.text)
                Text(completeDescription)
                    .font(.fusionText(14))
                    .foregroundStyle(WelcomeStyle.muted)
                    .multilineTextAlignment(.center)
                    .lineSpacing(3)
                    .frame(maxWidth: 500)
            }
            Spacer(minLength: 40)
        }
        .frame(maxWidth: .infinity)
        .padding(.horizontal, 54)
    }
}

private struct WelcomeFooter: View {
    @ObservedObject var vm: WelcomeViewModel

    var body: some View {
        HStack(alignment: .center, spacing: 18) {
            if vm.step == .setup || vm.step == .hardwareDetect || vm.step == .recommend {
                Button {
                    switch vm.step {
                    case .setup: vm.backToIntro()
                    case .hardwareDetect: vm.step = .setup
                    case .recommend: vm.step = .hardwareDetect
                    default: vm.backToIntro()
                    }
                } label: {
                    Label(String(localized: "common.back",
                                 defaultValue: "Back",
                                 bundle: .l10n,
                                 comment: "Back button label"),
                          systemImage: "chevron.left")
                }
                .buttonStyle(.fusion(.plain))
                .disabled(vm.isStarting)
            } else {
                Spacer()
                    .frame(width: 90)
            }

            Spacer()

            if let error = vm.lastError {
                Text(error)
                    .font(.fusionText(11.5))
                    .foregroundStyle(Color(nsColor: .systemRed))
                    .lineLimit(2)
                    .multilineTextAlignment(.trailing)
                    .frame(maxWidth: 320, alignment: .trailing)
            }

            primaryButton
        }
        .padding(.horizontal, 28)
        .frame(height: 72)
        .background(WelcomeStyle.panel.opacity(0.68))
        .overlay(alignment: .top) {
            Rectangle()
                .fill(WelcomeStyle.panelBorder.opacity(0.5))
                .frame(height: 0.5)
        }
    }

    @ViewBuilder
    private var primaryButton: some View {
        switch vm.step {
        case .intro:
            WelcomeCTA(
                title: String(localized: "welcome.button.get_started",
                              defaultValue: "Get Started",
                              bundle: .l10n,
                              comment: "Primary footer button that advances from the intro to setup"),
                systemImage: "arrow.right",
                width: 142
            ) {
                vm.beginSetup()
            }

        case .setup:
            WelcomeCTA(
                title: String(localized: "welcome.button.continue",
                              defaultValue: "Continue",
                              bundle: .l10n,
                              comment: "Footer button that advances from setup to hardware detection"),
                systemImage: "arrow.right",
                width: 142
            ) {
                if vm.validateSetup() {
                    vm.step = .hardwareDetect
                }
            }

        case .hardwareDetect:
            WelcomeCTA(
                title: String(localized: "welcome.button.continue",
                              defaultValue: "Continue",
                              bundle: .l10n,
                              comment: "Footer button that advances from hardware detect to recommendations"),
                systemImage: "arrow.right",
                width: 142
            ) {
                vm.beginRecommendation()
            }

        case .recommend:
            WelcomeCTA(
                title: vm.isStarting
                    ? String(localized: "welcome.button.starting",
                             defaultValue: "Starting…",
                             bundle: .l10n,
                             comment: "Welcome footer button while the server is starting")
                    : (vm.selectedModels.isEmpty
                        ? String(localized: "welcome.button.start_server",
                                 defaultValue: "Start Server",
                                 bundle: .l10n,
                                 comment: "Welcome footer button: start the server without downloads")
                        : String(localized: "welcome.button.start_and_download",
                                 defaultValue: "Start & Download",
                                 bundle: .l10n,
                                 comment: "Welcome footer button: start the server, then download the selected models")),
                systemImage: vm.isStarting ? nil : "arrow.right",
                isBusy: vm.isStarting,
                width: 190
            ) {
                Task {
                    guard vm.validateSetup() else { return }
                    _ = await vm.startServer()
                }
            }
            .disabled(vm.isStarting)

        case .complete:
            HStack(spacing: 12) {
                Button {
                    _ = vm.openWebDashboard()
                } label: {
                    Label(String(localized: "welcome.button.web_dashboard",
                                 defaultValue: "Web Dashboard",
                                 bundle: .l10n,
                                 comment: "Secondary Welcome footer button that opens the browser dashboard"),
                          systemImage: "arrow.up.right")
                }
                .buttonStyle(.fusion(.plain))
                WelcomeCTA(
                    title: String(localized: "welcome.button.open_app",
                                  defaultValue: "Open FusionMLX",
                                  bundle: .l10n,
                                  comment: "Primary Welcome footer button that opens the main app window"),
                    systemImage: "arrow.right",
                    width: 190
                ) {
                    vm.openApp()
                }
            }
        }
    }
}



// MARK: - Hardware Detection Body

private struct WelcomeHardwareDetectBody: View {
    @ObservedObject var vm: WelcomeViewModel

    var body: some View {
        VStack(spacing: 22) {
            WelcomeIcon(size: 70)
            VStack(spacing: 6) {
                Text(String(localized: "welcome.hw.title",
                            defaultValue: "Your Mac",
                            bundle: .l10n,
                            comment: "Heading on the Welcome hardware step"))
                    .font(.fusionDisplay(24, weight: .semibold))
                    .foregroundStyle(WelcomeStyle.text)
                Text(String(localized: "welcome.hw.subtitle",
                            defaultValue: "Memory and bandwidth decide which models run well. Recommendations on the next page are based on this.",
                            bundle: .l10n,
                            comment: "Subtitle on the Welcome hardware step"))
                    .font(.fusionText(13))
                    .foregroundStyle(WelcomeStyle.muted)
                    .multilineTextAlignment(.center)
                    .lineSpacing(2)
                    .frame(maxWidth: 480)
            }
            VStack(alignment: .leading, spacing: 0) {
                let chip = detectChip()
                let memory = String(format: "%.0f GB", Double(ProcessInfo.processInfo.physicalMemory) / 1_073_741_824)
                HwRow(label: String(localized: "welcome.hw.chip",
                                    defaultValue: "Chip",
                                    bundle: .l10n,
                                    comment: "Welcome hardware row: chip name"),
                      value: chip)
                WelcomeDivider()
                HwRow(label: String(localized: "welcome.hw.cpu_cores",
                                    defaultValue: "CPU Cores",
                                    bundle: .l10n,
                                    comment: "Welcome hardware row: CPU core count"),
                      value: "\(ProcessInfo.processInfo.processorCount)")
                WelcomeDivider()
                if chip.hasPrefix("Apple") {
                    HwRow(label: String(localized: "welcome.hw.unified_memory",
                                        defaultValue: "Unified Memory",
                                        bundle: .l10n,
                                        comment: "Welcome hardware row: unified memory shared by CPU and GPU"),
                          value: memory)
                    WelcomeDivider()
                    if let bw = gpuBandwidth(chip: chip) {
                        HwRow(label: String(localized: "welcome.hw.bandwidth",
                                            defaultValue: "Memory Bandwidth",
                                            bundle: .l10n,
                                            comment: "Welcome hardware row: memory bandwidth"),
                              value: "\(bw) GB/s")
                        WelcomeDivider()
                    }
                } else {
                    HwRow(label: String(localized: "welcome.hw.system_ram",
                                        defaultValue: "System RAM",
                                        bundle: .l10n,
                                        comment: "Welcome hardware row: system RAM"),
                          value: memory)
                    WelcomeDivider()
                }
                HwRow(label: String(localized: "welcome.hw.disk_free",
                                    defaultValue: "Disk Free",
                                    bundle: .l10n,
                                    comment: "Welcome hardware row: free disk space"),
                      value: diskFree())
            }
            .background(WelcomeStyle.panel)
            .clipShape(RoundedRectangle(cornerRadius: 12))
            .overlay(RoundedRectangle(cornerRadius: 12).strokeBorder(WelcomeStyle.panelBorder.opacity(0.45), lineWidth: 0.5))
            .frame(width: 500)
        }
        .padding(.horizontal, 48).padding(.top, 18).padding(.bottom, 6)
    }

    private func detectChip() -> String {
        var size = 0; sysctlbyname("machdep.cpu.brand_string", nil, &size, nil, 0)
        guard size > 0 else { return "Apple Silicon" }
        var buf = [CChar](repeating: 0, count: size)
        sysctlbyname("machdep.cpu.brand_string", &buf, &size, nil, 0)
        return String(cString: buf).trimmingCharacters(in: .whitespaces)
    }

    private func diskFree() -> String {
        guard let attrs = try? FileManager.default.attributesOfFileSystem(forPath: NSHomeDirectory()),
              let free = attrs[.systemFreeSize] as? Int64 else { return "—" }
        return String(format: "%.0f GB", Double(free) / 1_073_741_824)
    }

    /// Apple Silicon GPU memory bandwidth lookup (GB/s)
    private func gpuBandwidth(chip: String) -> Int? {
        let c = chip.uppercased()
        if c.contains("M5 MAX") { return 614 }
        if c.contains("M5 PRO") { return 307 }
        if c.contains("M5") { return 153 }
        if c.contains("M4 ULTRA") { return 819 }
        if c.contains("M4 MAX") { return 546 }
        if c.contains("M4 PRO") { return 273 }
        if c.contains("M4") { return 120 }
        if c.contains("M3 ULTRA") { return 800 }
        if c.contains("M3 MAX") { return 400 }
        if c.contains("M3 PRO") { return 150 }
        if c.contains("M3") { return 100 }
        if c.contains("M2 ULTRA") { return 800 }
        if c.contains("M2 MAX") { return 400 }
        if c.contains("M2 PRO") { return 200 }
        if c.contains("M2") { return 100 }
        if c.contains("M1 ULTRA") { return 800 }
        if c.contains("M1 MAX") { return 400 }
        if c.contains("M1 PRO") { return 200 }
        if c.contains("M1") { return 68 }
        return nil
    }
}

private struct HwRow: View {
    let label: String; let value: String
    var body: some View {
        HStack(spacing: 12) {
            Text(label).font(.fusionText(13, weight: .medium)).foregroundStyle(WelcomeStyle.text)
            Spacer()
            Text(value).font(.fusionMono(12)).foregroundStyle(WelcomeStyle.muted)
        }.padding(.horizontal, 16).padding(.vertical, 10)
    }
}

// MARK: - Recommendation Body

private struct WelcomeRecommendBody: View {
    @ObservedObject var vm: WelcomeViewModel

    var body: some View {
        VStack(spacing: 18) {
            WelcomeIcon(size: 56)
            VStack(spacing: 6) {
                Text(String(localized: "welcome.recommend.title",
                            defaultValue: "Pick a starter model",
                            bundle: .l10n,
                            comment: "Heading on the Welcome recommendation step"))
                    .font(.fusionDisplay(24, weight: .semibold))
                    .foregroundStyle(WelcomeStyle.text)
                Text(String(localized: "welcome.recommend.subtitle",
                            defaultValue: "Chosen for this Mac. Selected models download as soon as the server starts.",
                            bundle: .l10n,
                            comment: "Subtitle on the Welcome recommendation step"))
                    .font(.fusionText(13))
                    .foregroundStyle(WelcomeStyle.muted)
                    .multilineTextAlignment(.center)
                    .frame(maxWidth: 480)
            }

            HStack(spacing: 8) {
                UseCaseButton(
                    title: String(localized: "welcome.usecase.agent",
                                  defaultValue: "Agent",
                                  bundle: .l10n,
                                  comment: "Welcome use-case card: agent workloads"),
                    icon: "wand.and.stars",
                    desc: String(localized: "welcome.usecase.agent.desc",
                                 defaultValue: "Tools and long tasks",
                                 bundle: .l10n,
                                 comment: "Welcome use-case card description: agent workloads"),
                    isSelected: vm.useCase == "agent"
                ) { vm.selectUseCase("agent") }
                UseCaseButton(
                    title: String(localized: "welcome.usecase.coding",
                                  defaultValue: "Coding",
                                  bundle: .l10n,
                                  comment: "Welcome use-case card: coding"),
                    icon: "chevron.left.forwardslash.chevron.right",
                    desc: String(localized: "welcome.usecase.coding.desc",
                                 defaultValue: "Claude Code, Cursor",
                                 bundle: .l10n,
                                 comment: "Welcome use-case card description: coding tools"),
                    isSelected: vm.useCase == "coding"
                ) { vm.selectUseCase("coding") }
                UseCaseButton(
                    title: String(localized: "welcome.usecase.chat",
                                  defaultValue: "Chat",
                                  bundle: .l10n,
                                  comment: "Welcome use-case card: chat"),
                    icon: "message",
                    desc: String(localized: "welcome.usecase.chat.desc",
                                 defaultValue: "Everyday questions",
                                 bundle: .l10n,
                                 comment: "Welcome use-case card description: general chat"),
                    isSelected: vm.useCase == "chat"
                ) { vm.selectUseCase("chat") }
            }

            VStack(spacing: 0) {
                ForEach(vm.recommendedModels) { opt in
                    ModelPickRow(option: opt, isSelected: vm.selectedModels.contains(opt.id)) {
                        vm.toggleModelSelection(opt.id)
                    }
                    if opt.id != vm.recommendedModels.last?.id {
                        WelcomeDivider().padding(.leading, 48)
                    }
                }
            }
            .background(WelcomeStyle.panel)
            .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 12, style: .continuous)
                    .strokeBorder(WelcomeStyle.panelBorder.opacity(0.45), lineWidth: 0.5)
            )

            Text(String(localized: "welcome.recommend.later",
                        defaultValue: "You can add or remove models anytime in Downloads.",
                        bundle: .l10n,
                        comment: "Hint under the Welcome recommended model list"))
                .font(.fusionText(11))
                .foregroundStyle(WelcomeStyle.faint)
        }
        .frame(width: 560)
        .padding(.horizontal, 48)
        .padding(.top, 18)
        .onAppear {
            if vm.selectedModels.isEmpty { vm.selectUseCase(vm.useCase) }
        }
    }
}

private struct ModelPickRow: View {
    let option: WelcomeViewModel.ModelOption
    let isSelected: Bool
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            HStack(spacing: 12) {
                Image(systemName: isSelected ? "checkmark.circle.fill" : "circle")
                    .font(.system(size: 18))
                    .foregroundStyle(isSelected ? WelcomeStyle.accent : WelcomeStyle.faint)
                    .contentTransition(.symbolEffect(.replace))
                VStack(alignment: .leading, spacing: 2) {
                    Text(option.displayName)
                        .font(.fusionText(13, weight: .semibold))
                        .foregroundStyle(WelcomeStyle.text)
                    Text(option.reason)
                        .font(.fusionText(11.5))
                        .foregroundStyle(WelcomeStyle.muted)
                }
                Spacer(minLength: 12)
                Text(String(format: "≈ %.0f GB", option.sizeGB.rounded(.up)))
                    .font(.fusionMono(11.5))
                    .foregroundStyle(WelcomeStyle.muted)
            }
            .padding(.horizontal, 16)
            .padding(.vertical, 12)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .help(option.id)
        .accessibilityAddTraits(isSelected ? .isSelected : [])
    }
}

private struct UseCaseButton: View {
    let title: String
    let icon: String
    let desc: String
    let isSelected: Bool
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            VStack(spacing: 5) {
                Image(systemName: icon)
                    .font(.system(size: 17, weight: .medium))
                    .foregroundStyle(isSelected ? WelcomeStyle.accent : WelcomeStyle.muted)
                    .frame(height: 20)
                Text(title)
                    .font(.fusionText(13, weight: .semibold))
                    .foregroundStyle(WelcomeStyle.text)
                Text(desc)
                    .font(.fusionText(11))
                    .foregroundStyle(WelcomeStyle.muted)
                    .lineLimit(1)
            }
            .frame(maxWidth: .infinity)
            .padding(.vertical, 12)
            .background(isSelected ? WelcomeStyle.accent.opacity(0.10) : WelcomeStyle.fill)
            .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 10, style: .continuous)
                    .strokeBorder(isSelected ? WelcomeStyle.accent.opacity(0.55) : .clear, lineWidth: 1)
            )
            .contentShape(Rectangle())
            .animation(.easeOut(duration: 0.15), value: isSelected)
        }
        .buttonStyle(.plain)
        .accessibilityAddTraits(isSelected ? .isSelected : [])
    }
}

private struct WelcomeCTA: View {
    let title: String
    var systemImage: String?
    var isBusy: Bool = false
    var width: CGFloat
    let action: () -> Void

    @Environment(\.isEnabled) private var isEnabled

    var body: some View {
        Button(action: action) {
            HStack(spacing: 8) {
                if isBusy {
                    ProgressView()
                        .controlSize(.small)
                }
                Text(title)
                    .font(.fusionText(13, weight: .medium))
                    .lineLimit(1)
                    .minimumScaleFactor(0.86)
                if let systemImage {
                    Image(systemName: systemImage)
                        .font(.system(size: 12, weight: .semibold))
                }
            }
            .foregroundStyle(Color.white)
            .frame(width: width, height: 32)
            .background(WelcomeStyle.accent)
            .clipShape(RoundedRectangle(cornerRadius: 7, style: .continuous))
            .opacity(isEnabled ? 1.0 : 0.55)
        }
        .buttonStyle(.plain)
    }
}

private struct WelcomeIcon: View {
    let size: CGFloat

    var body: some View {
        Image("AppLogo")
            .resizable()
            .interpolation(.high)
            .frame(width: size, height: size)
            .clipShape(RoundedRectangle(cornerRadius: size * 0.22, style: .continuous))
            .shadow(color: Color.black.opacity(0.10), radius: 12, y: 6)
            .accessibilityLabel("FusionMLX")
    }
}

private struct FeaturePill: View {
    let icon: String
    let title: String

    var body: some View {
        HStack(spacing: 6) {
            Image(systemName: icon)
                .font(.system(size: 11, weight: .semibold))
            Text(title)
                .font(.fusionText(12, weight: .medium))
        }
        .foregroundStyle(WelcomeStyle.muted)
        .padding(.horizontal, 11)
        .padding(.vertical, 7)
        .background(WelcomeStyle.fill)
        .clipShape(Capsule())
    }
}


private struct SettingRow<Content: View>: View {
    let icon: String
    let title: String
    let subtitle: String
    let content: () -> Content

    init(
        icon: String,
        title: String,
        subtitle: String,
        @ViewBuilder content: @escaping () -> Content
    ) {
        self.icon = icon
        self.title = title
        self.subtitle = subtitle
        self.content = content
    }

    var body: some View {
        HStack(alignment: .center, spacing: 14) {
            Image(systemName: icon)
                .font(.system(size: 15, weight: .medium))
                .foregroundStyle(WelcomeStyle.muted)
                .frame(width: 22)
            VStack(alignment: .leading, spacing: 2) {
                Text(title)
                    .font(.fusionText(13, weight: .medium))
                    .foregroundStyle(WelcomeStyle.text)
                Text(subtitle)
                    .font(.fusionText(11.5))
                    .foregroundStyle(WelcomeStyle.faint)
                    .lineLimit(2)
                    .fixedSize(horizontal: false, vertical: true)
            }
            Spacer(minLength: 16)
            content()
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 13)
    }
}

private struct WelcomeDivider: View {
    var body: some View {
        Rectangle()
            .fill(WelcomeStyle.panelBorder.opacity(0.42))
            .frame(height: 0.5)
            .padding(.leading, 52)
    }
}
