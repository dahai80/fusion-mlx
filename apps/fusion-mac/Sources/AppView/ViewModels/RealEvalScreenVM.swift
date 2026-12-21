import Foundation
import Observation
import os

struct PersistedEvalResult: Codable, Sendable {
    let jobID: String
    let ppl: Double?
    let nllPerToken: Double?
    let tokens: Int?
    let windows: Int?
    let window: Int?
}

@MainActor
@Observable
final class RealEvalScreenVM {
    private static let logger = Logger(subsystem: "ai.fusion.mlx", category: "RealEval")
    private static let resultsKey = "realEval.sanitizedResults.v1"
    private static let activeJobKey = "realEval.activeJobID.v1"

    var selectedModel = ""
    var selectedVariantPath = ""
    var datasetPath = ""
    var window = 2048
    var maxWindows = 8
    var leaseGB = 8.0
    var minLeaseGB = 0.0
    private(set) var variants: [EvalQuantVariantDTO] = []
    private(set) var currentJob: EvalJobDTO?
    private(set) var evalJobID: String?
    private(set) var persistedResults: [PersistedEvalResult] = []
    private(set) var isStarting = false
    private(set) var isCancelling = false
    private(set) var isPolling = false
    var lastError: String?

    @ObservationIgnored
    private weak var client: FusionClient?
    @ObservationIgnored
    private var pollTask: Task<Void, Never>?
    @ObservationIgnored
    private let pollInterval: TimeInterval
    @ObservationIgnored
    private let idlePollInterval: TimeInterval
    @ObservationIgnored
    private let defaults: UserDefaults

    init(pollInterval: TimeInterval = 2, idlePollInterval: TimeInterval = 8, defaults: UserDefaults = .standard) {
        self.pollInterval = pollInterval
        self.idlePollInterval = idlePollInterval
        self.defaults = defaults
        if let data = defaults.data(forKey: Self.resultsKey),
           let decoded = try? JSONDecoder().decode([PersistedEvalResult].self, from: data) {
            self.persistedResults = decoded
        }
        if let jobID = defaults.string(forKey: Self.activeJobKey), !jobID.isEmpty {
            self.evalJobID = jobID
        }
    }

    var canStart: Bool {
        !selectedVariantPath.isEmpty && !datasetPath.isEmpty && window >= 2 && maxWindows >= 1
            && leaseGB > 0 && minLeaseGB >= 0 && minLeaseGB <= leaseGB && !isStarting
    }

    var hasPersistedResult: Bool { !persistedResults.isEmpty }
    var isActive: Bool { currentJob.map { ["queued", "running", "cancelling"].contains($0.status) } ?? false }

    func start(client: FusionClient) async {
        self.client = client
        guard evalJobID != nil else { return }
        await pollOnce(client: client)
        if evalJobID != nil { startPolling(client: client) }
    }

    func loadVariants(client: FusionClient, model: String) async {
        self.client = client
        selectedModel = model
        do {
            let response = try await client.listEvalQuantVariants(model: model)
            variants = response.variants
            if !variants.contains(where: { $0.path == selectedVariantPath }) {
                selectedVariantPath = variants.first?.path ?? ""
            }
            lastError = nil
        } catch {
            Self.logger.error("Failed to load quant variants: \(error.fusionDescription, privacy: .public)")
            lastError = error.fusionDescription
        }
    }

    func startRealEval(model: String, path: String, window: Int, maxWindows: Int, leaseGB: Double, minLeaseGB: Double) async {
        selectedVariantPath = model
        datasetPath = path
        self.window = window
        self.maxWindows = maxWindows
        self.leaseGB = leaseGB
        self.minLeaseGB = minLeaseGB
        await startRealEval()
    }

    func startRealEval() async {
        guard canStart, let client else { return }
        isStarting = true
        lastError = nil
        defer { isStarting = false }
        do {
            let request = EvalJobRequest(model: selectedVariantPath, datasetPath: datasetPath, window: window,
                                         maxWindows: maxWindows, leaseGb: leaseGB, minLeaseGb: minLeaseGB)
            let response = try await client.startEvalJob(request)
            evalJobID = response.jobId
            defaults.set(response.jobId, forKey: Self.activeJobKey)
            await pollOnce(client: client)
            if isActive { startPolling(client: client) }
        } catch {
            Self.logger.error("Failed to start real eval: \(error.fusionDescription, privacy: .public)")
            lastError = error.fusionDescription
        }
    }

    func cancelRealEval() async {
        guard let evalJobID, let client, !isCancelling else { return }
        isCancelling = true
        defer { isCancelling = false }
        do {
            currentJob = try await client.cancelEvalJob(id: evalJobID)
            await pollOnce(client: client)
        } catch {
            Self.logger.error("Failed to cancel real eval: \(error.fusionDescription, privacy: .public)")
            lastError = error.fusionDescription
        }
    }

    func restoreJobID(_ id: String) {
        evalJobID = id
    }

    func pollOnce(client: FusionClient) async {
        guard let evalJobID else { return }
        do {
            let jobs = try await client.listEvalJobs()
            currentJob = jobs.first(where: { $0.jobId == evalJobID })
            guard let currentJob else { return }
            if ["succeeded", "failed", "cancelled"].contains(currentJob.status) {
                stopPolling()
                defaults.removeObject(forKey: Self.activeJobKey)
                persistTerminalResult(currentJob)
            }
            lastError = nil
        } catch {
            Self.logger.error("Failed to refresh real eval: \(error.fusionDescription, privacy: .public)")
            lastError = error.fusionDescription
        }
    }

    func startPolling(client: FusionClient) {
        guard evalJobID != nil, currentJob == nil || isActive, !isPolling else { return }
        self.client = client
        isPolling = true
        pollTask = Task { [weak self, weak client] in
            while !Task.isCancelled {
                guard let self, let client else { return }
                let continuation = await MainActor.run {
                    (self.evalJobID, self.isActive ? self.pollInterval : self.idlePollInterval)
                }
                guard continuation.0 != nil else {
                    await MainActor.run { self.stopPolling() }
                    return
                }
                try? await Task.sleep(for: .seconds(continuation.1))
                if Task.isCancelled { return }
                await self.pollOnce(client: client)
            }
        }
    }

    func stopPolling() {
        pollTask?.cancel()
        pollTask = nil
        isPolling = false
    }

    private func persistTerminalResult(_ job: EvalJobDTO) {
        guard job.status == "succeeded", let result = job.result,
              !persistedResults.contains(where: { $0.jobID == job.jobId }) else { return }
        let sanitized = PersistedEvalResult(jobID: job.jobId, ppl: result.ppl, nllPerToken: result.nllPerToken,
                                            tokens: result.tokens, windows: result.windows, window: result.window)
        persistedResults.insert(sanitized, at: 0)
        persistedResults = Array(persistedResults.prefix(20))
        do {
            defaults.set(try JSONEncoder().encode(persistedResults), forKey: Self.resultsKey)
        } catch {
            Self.logger.error("Failed to persist sanitized eval result: \(error.localizedDescription, privacy: .public)")
            lastError = error.localizedDescription
        }
    }
}
