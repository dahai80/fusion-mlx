import SwiftUI

@MainActor
@Observable
final class OperationsScreenVM {
    private(set) var lastGoodSnapshot: OperationsDTO?
    private(set) var isLoading = true
    private(set) var isPolling = false
    private(set) var availability = "loading"
    var lastError: String?

    @ObservationIgnored
    private let pollInterval: TimeInterval
    @ObservationIgnored
    private var pollTask: Task<Void, Never>?

    init(pollInterval: TimeInterval = 5) {
        self.pollInterval = pollInterval
    }

    var routing: RoutingSnapshotDTO? { lastGoodSnapshot?.routing }
    var models: [ModelRuntimeDTO] { lastGoodSnapshot?.models ?? [] }
    var requests: [RequestEvidenceDTO] { lastGoodSnapshot?.requests ?? [] }
    var leases: [MemoryLeaseDTO] { lastGoodSnapshot?.leases ?? [] }
    var prefixes: [PrefixPinDTO] { lastGoodSnapshot?.prefixes ?? [] }

    func load(client: FusionClient) async {
        do {
            let snapshot = try await client.getOperations(limit: 100)
            lastGoodSnapshot = snapshot
            availability = "available"
            lastError = nil
        } catch {
            availability = lastGoodSnapshot == nil
                ? Self.availability(for: error)
                : "stale"
            lastError = error.fusionDescription
            NSLog("FusionMLX: operations refresh failed: %@", availability)
        }
        isLoading = false
    }

    func startPolling(client: FusionClient) {
        pollTask?.cancel()
        isPolling = true
        pollTask = Task { @MainActor [weak self, weak client] in
            while !Task.isCancelled {
                guard let self, let client, !Task.isCancelled else { return }
                await self.load(client: client)
                do {
                    try await Task.sleep(for: .seconds(self.pollInterval))
                } catch {
                    break
                }
            }
        }
    }

    func stopPolling() {
        pollTask?.cancel()
        pollTask = nil
        isPolling = false
    }

    static func availability(for error: Error) -> String {
        if case .http(let status, _) = error as? FusionClientError, status == 404 {
            return "unsupported"
        }
        return "unavailable"
    }
}
