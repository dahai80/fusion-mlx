import SwiftUI

@MainActor
@Observable
final class ModelOperationsScreenVM {
    private(set) var lastGoodSnapshot: OperationsDTO?
    private(set) var adapters: [HotAdapterDTO] = []
    private(set) var isLoading = true
    private(set) var isPolling = false
    private(set) var availability = "loading"
    var lastError: String?

    @ObservationIgnored
    private let modelId: String
    @ObservationIgnored
    private let pollInterval: TimeInterval
    @ObservationIgnored
    private var pollTask: Task<Void, Never>?

    init(modelId: String, pollInterval: TimeInterval = 5) {
        self.modelId = modelId
        self.pollInterval = pollInterval
    }

    var prefixes: [PrefixPinDTO] { lastGoodSnapshot?.prefixes ?? [] }
    var cacheNamespaces: [String] {
        Array(Set(prefixes.map(\.cacheNamespace))).sorted()
    }

    func load(client: FusionClient) async {
        async let operationsResult = Result { try await client.getOperations(limit: 100) }
        async let adaptersResult = Result { try await client.listHotAdapters() }
        let (operations, liveAdapters) = await (operationsResult, adaptersResult)
        var unsupported = false
        var firstError: Error?
        do {
            lastGoodSnapshot = try operations.get()
        } catch {
            unsupported = unsupported || OperationsScreenVM.availability(for: error) == "unsupported"
            firstError = firstError ?? error
        }
        do {
            adapters = try liveAdapters.get().filter { $0.baseModel == modelId }
        } catch {
            unsupported = unsupported || OperationsScreenVM.availability(for: error) == "unsupported"
            firstError = firstError ?? error
        }
        if let firstError {
            lastError = firstError.fusionDescription
            availability = lastGoodSnapshot == nil
                ? (unsupported ? "unsupported" : "unavailable")
                : "stale"
            NSLog("FusionMLX: model operations refresh failed: %@", availability)
        } else {
            lastError = nil
            availability = "available"
        }
        isLoading = false
    }

    func retireAdapter(client: FusionClient, id: String) async -> Bool {
        do {
            let retired = try await client.retireHotAdapter(id: id)
            if let index = adapters.firstIndex(where: { $0.adapterId == id }) {
                adapters[index] = retired
            }
            lastError = nil
            return true
        } catch {
            lastError = error.fusionDescription
            NSLog("FusionMLX: adapter retire request failed")
            return false
        }
    }

    func releasePrefix(client: FusionClient, prefix: PrefixPinDTO) async -> Bool {
        do {
            _ = try await client.releasePrefixPin(ReleasePrefixPinRequest(
                prefixId: prefix.prefixId,
                cacheNamespace: prefix.cacheNamespace,
                role: prefix.role
            ))
            prefixesRemove(prefix)
            lastError = nil
            return true
        } catch {
            lastError = error.fusionDescription
            NSLog("FusionMLX: prefix release request failed")
            return false
        }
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

    private func prefixesRemove(_ prefix: PrefixPinDTO) {
        guard let snapshot = lastGoodSnapshot else { return }
        let retained = snapshot.prefixes.filter { $0.id != prefix.id }
        lastGoodSnapshot = snapshot.replacing(prefixes: retained)
    }
}

private extension Result {
    init(body: () async throws -> Success) async where Failure == Error {
        do {
            self = .success(try await body())
        } catch {
            self = .failure(error)
        }
    }
}
