import SwiftUI

struct OperationsOverviewSection: View {
    let vm: OperationsScreenVM

    var body: some View {
        SectionHeader(
            String(localized: "operations.section.overview", defaultValue: "Live Operations", bundle: .l10n, comment: "Live operations overview heading"),
            subtitle: String(localized: "operations.section.overview.sub", defaultValue: "Server-reported cache, admission and training activity. Missing values are never estimated.", bundle: .l10n, comment: "Live operations overview explanation")
        ) {
            AvailabilityLabel(availability: vm.availability, detail: vm.lastError)
        }
        ListGroup {
            Row(label: String(localized: "operations.row.prefix_evidence", defaultValue: "Prefix Cache Evidence", bundle: .l10n, comment: "Prefix cache hits and misses row")) {
                let metrics = vm.lastGoodSnapshot?.metrics?.prefixCache
                Text(String(localized: "operations.value.hits_misses", defaultValue: "\(OperationsFormatting.integer(metrics?.hits)) hits · \(OperationsFormatting.integer(metrics?.misses)) misses", bundle: .l10n, comment: "Prefix cache hit and miss counts"))
                    .font(.fusionMono(12))
            }
            Row(label: String(localized: "operations.row.training_active", defaultValue: "Active Training Jobs", bundle: .l10n, comment: "Active durable training job count")) {
                Text(OperationsFormatting.integer(vm.lastGoodSnapshot?.trainingActive)).font(.fusionMono(12))
            }
            Row(label: String(localized: "operations.row.memory_pressure", defaultValue: "Memory Pressure", bundle: .l10n, comment: "Routing memory pressure level")) {
                Text(OperationsFormatting.integer(vm.routing?.pressureLevel)).font(.fusionMono(12))
            }
            Row(label: String(localized: "operations.row.routing_headroom", defaultValue: "Routing Headroom", bundle: .l10n, comment: "Available routing memory headroom")) {
                Text(OperationsFormatting.bytes(vm.routing?.headroomBytes)).font(.fusionMono(12))
            }
            Row(label: String(localized: "operations.row.prefix_hit_ratio", defaultValue: "Routing Prefix Hit Ratio", bundle: .l10n, comment: "Routing prefix cache hit ratio")) {
                Text(OperationsFormatting.percentage(vm.routing?.prefixCacheHitRatio)).font(.fusionMono(12))
            }
            Row(label: String(localized: "operations.row.kv_hot_free", defaultValue: "KV Hot Blocks Free", bundle: .l10n, comment: "Free hot KV cache blocks")) {
                Text(OperationsFormatting.integer(vm.routing?.kvHotBlocksFree)).font(.fusionMono(12))
            }
            Row(label: String(localized: "operations.row.kv_cold_size", defaultValue: "KV Cold Tier Size", bundle: .l10n, comment: "Cold KV tier byte size")) {
                Text(OperationsFormatting.bytes(vm.routing?.kvColdTierBytes)).font(.fusionMono(12))
            }
            Row(label: String(localized: "operations.row.queue", defaultValue: "Batch / Queue", bundle: .l10n, comment: "Running batch and waiting queue")) {
                Text(String(localized: "operations.value.batch_queue", defaultValue: "\(OperationsFormatting.integer(vm.routing?.runningBatch)) / \(OperationsFormatting.integer(vm.routing?.maxBatch)) · \(OperationsFormatting.integer(vm.routing?.waitingQueueLen)) waiting", bundle: .l10n, comment: "Running batch, maximum batch and waiting queue counts"))
                    .font(.fusionMono(12))
            }
            Row(label: String(localized: "operations.row.queued_prompt_tokens", defaultValue: "Queued Prompt Tokens", bundle: .l10n, comment: "Prompt tokens waiting for scheduling")) {
                Text(OperationsFormatting.integer(vm.routing?.queuedPromptTokens)).font(.fusionMono(12))
            }
            Row(label: String(localized: "operations.row.hol_wait", defaultValue: "Head-of-Line Wait P50 / P95", bundle: .l10n, comment: "Head of line scheduler wait percentiles"), isLast: true) {
                Text("\(OperationsFormatting.milliseconds(vm.routing?.holWaitP50Ms)) / \(OperationsFormatting.milliseconds(vm.routing?.holWaitP95Ms))")
                    .font(.fusionMono(12))
            }
        }
        RequestEvidenceSection(requests: vm.requests)
    }
}

struct RequestEvidenceSection: View {
    let requests: [RequestEvidenceDTO]

    var body: some View {
        SectionHeader(
            String(localized: "operations.section.requests", defaultValue: "Recent Request Evidence", bundle: .l10n, comment: "Bounded recent request evidence heading"),
            subtitle: String(localized: "operations.section.requests.sub", defaultValue: "Latest 100 requests. No prompts, credentials or token IDs.", bundle: .l10n, comment: "Request evidence privacy explanation")
        )
        if requests.isEmpty {
            Text(String(localized: "operations.requests.empty", defaultValue: "No request evidence reported.", bundle: .l10n, comment: "Empty recent request evidence state"))
                .font(.fusionText(12)).foregroundStyle(.secondary).padding(.horizontal, 18)
        } else {
            ListGroup {
                ForEach(Array(requests.enumerated()), id: \.element.id) { index, request in
                    Row(label: request.model ?? request.requestId, sublabel: "\(request.status ?? "—") · \(request.cacheNamespace ?? "—")", isLast: index == requests.count - 1) {
                        VStack(alignment: .trailing, spacing: 4) {
                            Text(String(localized: "operations.value.cached_prompt", defaultValue: "\(OperationsFormatting.integer(request.cachedTokens)) cached / \(OperationsFormatting.integer(request.promptTokens)) prompt", bundle: .l10n, comment: "Cached and total prompt token counts"))
                                .font(.fusionMono(11))
                            if request.aborted == true || request.partial == true {
                                Text(String(localized: "operations.value.request_flags", defaultValue: "\(request.aborted == true ? "aborted" : "") \(request.partial == true ? "partial" : "")", bundle: .l10n, comment: "Aborted and partial request evidence flags"))
                                    .font(.fusionText(10)).foregroundStyle(.secondary)
                            }
                        }
                    }
                }
            }
        }
    }
}

struct ModelRuntimeOperationsSection: View {
    let vm: OperationsScreenVM

    var body: some View {
        SectionHeader(
            String(localized: "operations.section.model_runtime", defaultValue: "Live Model Runtime", bundle: .l10n, comment: "Per model runtime operations heading"),
            subtitle: String(localized: "operations.section.model_runtime.sub", defaultValue: "Loaded engines only. Speculative mode is blank when absent or mixed.", bundle: .l10n, comment: "Per model runtime data explanation")
        ) {
            AvailabilityLabel(availability: vm.availability, detail: vm.lastError)
        }
        if vm.models.isEmpty {
            Text(String(localized: "operations.models.empty", defaultValue: "No loaded model runtime reported.", bundle: .l10n, comment: "Empty loaded model runtime state"))
                .font(.fusionText(12)).foregroundStyle(.secondary).padding(.horizontal, 18)
        } else {
            ListGroup {
                ForEach(Array(vm.models.enumerated()), id: \.element.id) { index, model in
                    FreeRow(isLast: index == vm.models.count - 1) {
                        VStack(alignment: .leading, spacing: 8) {
                            Text(model.model).font(.fusionText(12, weight: .medium)).lineLimit(1)
                            HStack(spacing: 16) {
                                runtimeValue(String(localized: "operations.model.concurrency", defaultValue: "Concurrency", bundle: .l10n, comment: "Per model concurrency limit"), OperationsFormatting.integer(model.concurrencyLimit))
                                runtimeValue(String(localized: "operations.model.active_waiting", defaultValue: "Active / Waiting", bundle: .l10n, comment: "Per model active and waiting requests"), "\(OperationsFormatting.integer(model.activeRequests)) / \(OperationsFormatting.integer(model.waitingRequests))")
                                runtimeValue(String(localized: "operations.model.prefill", defaultValue: "Prefill", bundle: .l10n, comment: "Per model prefill throughput"), OperationsFormatting.tokensPerSecond(model.prefillTokensPerSecond))
                                runtimeValue(String(localized: "operations.model.speculative", defaultValue: "Speculative", bundle: .l10n, comment: "Effective speculative decode method"), model.speculativeMethod ?? "—")
                            }
                        }
                    }
                }
            }
        }
    }

    private func runtimeValue(_ label: String, _ value: String) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(label).font(.fusionText(10)).foregroundStyle(.secondary)
            Text(value).font(.fusionMono(11)).lineLimit(1)
        }
    }
}
