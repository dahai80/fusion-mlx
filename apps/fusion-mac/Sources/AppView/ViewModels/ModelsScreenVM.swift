import SwiftUI

@MainActor
@Observable
final class ModelsScreenVM {
    private(set) var allModels: [ModelDTO] = []
    /// Last failure of the 2 s list poll; the next successful poll clears it.
    var lastError: String?
    /// Last failure of a user action (load / unload / delete). Kept apart
    /// from `lastError` so the poll cannot wipe it before the user sees it —
    /// previously a failed delete flashed for < 2 s and read as "no reaction".
    private(set) var actionError: String?
    var displayedError: String? { actionError ?? lastError }
    /// Library row the user just clicked "trash" on; non-nil drives the
    /// confirmation dialog. Cleared on cancel or after delete completes.
    var pendingRemoveID: String?
    /// While a delete is in flight, the row shows a spinner instead of the
    /// trash glyph and the whole row's button-stack is disabled to prevent
    /// double-tap deletes against a model the server is still unloading.
    private(set) var deletingID: String?

    @ObservationIgnored
    private weak var client: FusionClient?
    @ObservationIgnored
    private var pollTask: Task<Void, Never>?

    var activeModels: [ModelDTO] {
        allModels.filter { $0.loaded || $0.isLoading }
    }
    var libraryModels: [ModelDTO] { allModels }

    func start(client: FusionClient) async {
        self.client = client
        pollTask?.cancel()
        pollTask = Task { [weak self] in
            while !Task.isCancelled {
                guard let self else { return }
                await self.refresh()
                try? await Task.sleep(for: .seconds(2))
            }
        }
    }

    func stop() {
        pollTask?.cancel()
        pollTask = nil
    }

    func load(id: String, client: FusionClient) {
        Task { [weak self] in
            do {
                _ = try await client.loadModel(id: id)
                self?.actionError = nil
                await self?.refresh()
            } catch {
                guard let self else { return }
                self.actionError = error.fusionDescription
            }
        }
    }

    func unload(id: String, client: FusionClient) {
        Task { [weak self] in
            do {
                _ = try await client.unloadModel(id: id)
                self?.actionError = nil
                await self?.refresh()
            } catch {
                guard let self else { return }
                self.actionError = error.fusionDescription
            }
        }
    }

    func remove(id: String, client: FusionClient) {
        pendingRemoveID = nil
        deletingID = id
        Task { [weak self] in
            defer { Task { @MainActor [weak self] in self?.deletingID = nil } }
            do {
                _ = try await client.deleteHFModel(modelName: id)
                self?.actionError = nil
                await self?.refresh()
            } catch {
                guard let self else { return }
                self.actionError = error.fusionDescription
            }
        }
    }

    private func refresh() async {
        guard let client else { return }
        do {
            self.allModels = sortModelsByName(try await client.listModels().models)
            self.lastError = nil
        } catch {
            self.lastError = error.fusionDescription
        }
    }

}
