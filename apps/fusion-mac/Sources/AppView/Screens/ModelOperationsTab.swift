import SwiftUI

struct ModelCacheOperationsTab: View {
    let modelID: String
    let client: FusionClient
    @State private var vm: ModelOperationsScreenVM
    @State private var prefixPendingRelease: PrefixPinDTO?

    init(modelID: String, client: FusionClient) {
        self.modelID = modelID
        self.client = client
        _vm = State(initialValue: ModelOperationsScreenVM(modelId: modelID))
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            SectionHeader(
                String(localized: "operations.cache.title", defaultValue: "Prefix Cache Namespaces", bundle: .l10n, comment: "Model cache namespace heading"),
                subtitle: String(localized: "operations.cache.sub", defaultValue: "Pinned prefixes are isolated by namespace and role. Release requires confirmation.", bundle: .l10n, comment: "Model cache namespace explanation")
            ) {
                AvailabilityLabel(availability: vm.availability, detail: vm.lastError)
            }
            if vm.prefixes.isEmpty {
                Text(vm.isLoading
                     ? String(localized: "operations.availability.loading", defaultValue: "Loading…", bundle: .l10n, comment: "Operational data is loading")
                     : String(localized: "operations.cache.empty", defaultValue: "No pinned prefixes reported.", bundle: .l10n, comment: "No prefix cache pins state"))
                    .font(.fusionText(12)).foregroundStyle(.secondary).padding(.horizontal, 18)
            } else {
                ListGroup {
                    ForEach(Array(vm.prefixes.enumerated()), id: \.element.id) { index, prefix in
                        Row(
                            label: prefix.cacheNamespace,
                            sublabel: String(localized: "operations.value.prefix_shape", defaultValue: "\(prefix.role) · \(OperationsFormatting.integer(prefix.blocks)) blocks · \(OperationsFormatting.integer(prefix.tokens)) tokens", bundle: .l10n, comment: "Prefix namespace role, block and token counts"),
                            isLast: index == vm.prefixes.count - 1
                        ) {
                            Button(String(localized: "operations.cache.release", defaultValue: "Release", bundle: .l10n, comment: "Release a prefix cache pin"), role: .destructive) {
                                prefixPendingRelease = prefix
                            }
                            .buttonStyle(.fusion(.destructive, size: .small))
                        }
                    }
                }
            }
        }
        .task(id: modelID) { vm.startPolling(client: client) }
        .onDisappear { vm.stopPolling() }
        .confirmationDialog(
            String(localized: "operations.cache.release.confirm", defaultValue: "Release this prefix pin? Subsequent requests may need to recompute the prefix.", bundle: .l10n, comment: "Prefix release confirmation"),
            isPresented: Binding(get: { prefixPendingRelease != nil }, set: { if !$0 { prefixPendingRelease = nil } }),
            titleVisibility: .visible
        ) {
            Button(String(localized: "operations.cache.release", defaultValue: "Release", bundle: .l10n, comment: "Release a prefix cache pin"), role: .destructive) {
                if let prefix = prefixPendingRelease {
                    Task { _ = await vm.releasePrefix(client: client, prefix: prefix) }
                }
                prefixPendingRelease = nil
            }
            Button(String(localized: "common.cancel", defaultValue: "Cancel", bundle: .l10n, comment: "Common cancel button label"), role: .cancel) {
                prefixPendingRelease = nil
            }
        }
    }
}

struct ModelAdaptersOperationsTab: View {
    let modelID: String
    let client: FusionClient
    @State private var vm: ModelOperationsScreenVM
    @State private var adapterPendingRetire: HotAdapterDTO?

    init(modelID: String, client: FusionClient) {
        self.modelID = modelID
        self.client = client
        _vm = State(initialValue: ModelOperationsScreenVM(modelId: modelID))
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            SectionHeader(
                String(localized: "operations.adapters.title", defaultValue: "Live Adapters", bundle: .l10n, comment: "Live model adapters heading"),
                subtitle: String(localized: "operations.adapters.sub", defaultValue: "Registered, active and retired adapters. Zero traffic share is explicit; retirement waits for server success.", bundle: .l10n, comment: "Live model adapter explanation")
            ) {
                AvailabilityLabel(availability: vm.availability, detail: vm.lastError)
            }
            if vm.adapters.isEmpty {
                Text(vm.isLoading
                     ? String(localized: "operations.availability.loading", defaultValue: "Loading…", bundle: .l10n, comment: "Operational data is loading")
                     : String(localized: "operations.adapters.empty", defaultValue: "No live adapters for this model.", bundle: .l10n, comment: "No live adapters state"))
                    .font(.fusionText(12)).foregroundStyle(.secondary).padding(.horizontal, 18)
            } else {
                ListGroup {
                    ForEach(Array(vm.adapters.enumerated()), id: \.element.id) { index, adapter in
                        Row(
                            label: adapter.adapterId,
                            sublabel: String(localized: "operations.value.adapter_traffic", defaultValue: "\(adapter.state) · \(OperationsFormatting.percentage(adapter.trafficShare)) traffic", bundle: .l10n, comment: "Adapter lifecycle state and traffic share"),
                            isLast: index == vm.adapters.count - 1
                        ) {
                            if adapter.state != "retired" {
                                Button(String(localized: "operations.adapters.retire", defaultValue: "Retire", bundle: .l10n, comment: "Retire a live adapter"), role: .destructive) {
                                    adapterPendingRetire = adapter
                                }
                                .buttonStyle(.fusion(.destructive, size: .small))
                            }
                        }
                    }
                }
            }
        }
        .task(id: modelID) { vm.startPolling(client: client) }
        .onDisappear { vm.stopPolling() }
        .confirmationDialog(
            String(localized: "operations.adapters.retire.confirm", defaultValue: "Retire this adapter? Live traffic will no longer select it.", bundle: .l10n, comment: "Adapter retire confirmation"),
            isPresented: Binding(get: { adapterPendingRetire != nil }, set: { if !$0 { adapterPendingRetire = nil } }),
            titleVisibility: .visible
        ) {
            Button(String(localized: "operations.adapters.retire", defaultValue: "Retire", bundle: .l10n, comment: "Retire a live adapter"), role: .destructive) {
                if let adapter = adapterPendingRetire {
                    Task { _ = await vm.retireAdapter(client: client, id: adapter.adapterId) }
                }
                adapterPendingRetire = nil
            }
            Button(String(localized: "common.cancel", defaultValue: "Cancel", bundle: .l10n, comment: "Common cancel button label"), role: .cancel) {
                adapterPendingRetire = nil
            }
        }
    }
}
