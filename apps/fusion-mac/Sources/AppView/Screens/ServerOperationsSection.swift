import SwiftUI

struct ServerOperationsSection: View {
    let client: FusionClient
    @State private var limits: MemoryLimitsDTO?
    @State private var lastError: String?
    @State private var availability = "loading"

    var body: some View {
        SectionHeader(
            String(localized: "server.operations.memory.title", defaultValue: "Effective Memory Limits", bundle: .l10n, comment: "Effective memory limits heading"),
            subtitle: String(localized: "server.operations.memory.sub", defaultValue: "Exact authenticated server values. Headroom is the configured byte reservation, not an environment variable name.", bundle: .l10n, comment: "Effective memory limits explanation")
        ) {
            AvailabilityLabel(availability: availability, detail: lastError)
        }
        ListGroup {
            Row(label: String(localized: "server.operations.total_ram", defaultValue: "Physical RAM", bundle: .l10n, comment: "Physical memory byte limit")) {
                Text(OperationsFormatting.bytes(limits?.totalRamBytes)).font(.fusionMono(12))
            }
            Row(label: String(localized: "server.operations.available", defaultValue: "Currently Available", bundle: .l10n, comment: "Currently available physical memory")) {
                Text(OperationsFormatting.bytes(limits?.availableBytes)).font(.fusionMono(12))
            }
            Row(label: String(localized: "server.operations.iogpu_limit", defaultValue: "IOGPU Wired Limit", bundle: .l10n, comment: "IOGPU wired memory limit")) {
                Text(OperationsFormatting.bytes(limits?.iogpuWiredLimitBytes)).font(.fusionMono(12))
            }
            Row(label: String(localized: "server.operations.effective_cap", defaultValue: "Effective Metal Cap", bundle: .l10n, comment: "Effective Metal memory cap")) {
                Text(OperationsFormatting.bytes(limits?.effectiveMetalCapBytes)).font(.fusionMono(12))
            }
            Row(label: String(localized: "server.operations.engine_limit", defaultValue: "Engine Wired Limit", bundle: .l10n, comment: "Effective engine wired memory limit")) {
                Text(OperationsFormatting.bytes(limits?.engineWiredLimitBytes)).font(.fusionMono(12))
            }
            Row(label: String(localized: "server.operations.requested_limit", defaultValue: "Requested FusionMLX Limit", bundle: .l10n, comment: "Requested FusionMLX wired memory limit")) {
                Text(OperationsFormatting.bytes(limits?.fusionmlxWiredLimitRequestBytes)).font(.fusionMono(12))
            }
            Row(label: String(localized: "server.operations.headroom", defaultValue: "Configured Kernel Headroom", bundle: .l10n, comment: "Configured kernel headroom byte reservation"), isLast: true) {
                Text(OperationsFormatting.bytes(limits?.wiredHeadroomBytes)).font(.fusionMono(12))
            }
        }
        .task(id: ObjectIdentifier(client)) { await load() }
    }

    private func load() async {
        do {
            limits = try await client.getMemoryLimits()
            availability = "available"
            lastError = nil
        } catch {
            lastError = error.fusionDescription
            availability = OperationsScreenVM.availability(for: error)
            NSLog("FusionMLX: effective memory limits refresh failed: %@", availability)
        }
    }
}
