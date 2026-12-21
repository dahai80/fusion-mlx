import AppKit
import SwiftUI

struct RealEvalSection: View {
    @Environment(AppServices.self) private var services
    @Bindable var vm: RealEvalScreenVM

    var body: some View {
        ListGroup {
            SectionHeader(
                String(localized: "eval.section.title", defaultValue: "Real Weight Perplexity",
                       bundle: .l10n, comment: "Real model eval section title"),
                subtitle: String(localized: "eval.section.subtitle",
                                 defaultValue: "Run a durable server-side evaluation. Results contain only aggregate metrics.",
                                 bundle: .l10n, comment: "Real model eval section subtitle")
            )
            Row(label: localized("eval.model", "Local model"), sublabel: localized("eval.model.help", "Quant variants are read from the local model directory")) {
                Picker("", selection: $vm.selectedModel) {
                    ForEach(services.accuracyBench.models) { model in
                        Text(model.displayName ?? model.id).tag(model.id)
                    }
                }
                .labelsHidden()
                .frame(width: 240)
                .onChange(of: vm.selectedModel) { _, model in
                    Task { await vm.loadVariants(client: services.client, model: model) }
                }
            }
            Row(label: localized("eval.variant", "Model variant")) {
                Picker("", selection: $vm.selectedVariantPath) {
                    ForEach(vm.variants) { variant in
                        Text(variant.name).tag(variant.path)
                    }
                }
                .labelsHidden()
                .frame(width: 240)
            }
            FreeRow {
                VStack(alignment: .leading, spacing: 8) {
                    Text(localized("eval.dataset", "Dataset path (JSONL)"))
                    HStack {
                        TextField("", text: $vm.datasetPath)
                            .textFieldStyle(.roundedBorder)
                            .accessibilityIdentifier("eval.dataset.path")
                        Button(localized("eval.browse", "Choose File")) { chooseDataset() }
                            .buttonStyle(.fusion(.normal, size: .small))
                    }
                }
            }
            Row(label: localized("eval.window", "Context window")) {
                TextField("", value: $vm.window, format: .number)
                    .textFieldStyle(.roundedBorder)
                    .frame(width: 100)
            }
            Row(label: localized("eval.max_windows", "Maximum windows")) {
                TextField("", value: $vm.maxWindows, format: .number)
                    .textFieldStyle(.roundedBorder)
                    .frame(width: 100)
            }
            Row(label: localized("eval.lease_gb", "Memory lease (GB)")) {
                TextField("", value: $vm.leaseGB, format: .number)
                    .textFieldStyle(.roundedBorder)
                    .frame(width: 100)
            }
            Row(label: localized("eval.min_lease_gb", "Minimum lease (GB)"), isLast: true) {
                TextField("", value: $vm.minLeaseGB, format: .number)
                    .textFieldStyle(.roundedBorder)
                    .frame(width: 100)
            }
            FreeRow {
                HStack {
                    Button(vm.isStarting ? localized("eval.starting", "Starting…") : localized("eval.button.start", "Start Evaluation")) {
                        Task { await vm.startRealEval() }
                    }
                    .buttonStyle(.fusion(.primary))
                    .disabled(!vm.canStart)
                    if vm.isActive {
                        Button(vm.isCancelling ? localized("eval.cancelling", "Cancelling…") : localized("eval.button.cancel", "Cancel Evaluation")) {
                            Task { await vm.cancelRealEval() }
                        }
                        .buttonStyle(.fusion(.normal, size: .small))
                        .disabled(vm.isCancelling)
                    }
                    Spacer()
                    if let job = vm.currentJob {
                        Text("\(localized("eval.job.status", "Status")): \(job.status)")
                            .foregroundStyle(.secondary)
                    }
                }
            }
        }
        if let error = vm.lastError {
            MessageBanner(error: error)
        }
        if let error = vm.currentJob?.error, !error.isEmpty {
            MessageBanner(error: error)
        }
        if let lease = vm.currentJob?.lease {
            ListGroup {
                Row(label: localized("eval.lease.granted", "Granted memory"), sublabel: lease.directive) {
                    Text(lease.grantedGb.map { String(format: "%.1f GB", $0) } ?? "—")
                }
                Row(label: localized("eval.lease.heartbeat", "Heartbeat age"), isLast: true) {
                    Text(lease.heartbeatAgeSeconds.map { String(format: "%.1f s", $0) } ?? "—")
                }
            }
        }
        results
    }

    @ViewBuilder private var results: some View {
        if let job = vm.currentJob, let result = job.result {
            ListGroup {
                SectionHeader(localized("eval.result.title", "Evaluation result"))
                Row(label: localized("eval.result.ppl", "Perplexity")) { metric(result.ppl) }
                Row(label: localized("eval.result.nll", "NLL / token")) { metric(result.nllPerToken) }
                Row(label: localized("eval.result.tokens", "Tokens")) { Text(result.tokens.map(String.init) ?? "—") }
                Row(label: localized("eval.result.windows", "Windows"), isLast: true) {
                    Text(result.windows.map(String.init) ?? "—")
                }
            }
        }
        if !vm.persistedResults.isEmpty {
            ListGroup {
                SectionHeader(localized("eval.history.title", "Saved results"))
                ForEach(Array(vm.persistedResults.enumerated()), id: \.element.jobID) { index, result in
                    Row(label: result.jobID, sublabel: localized("eval.history.sanitized", "Aggregate metrics only"), isLast: index == vm.persistedResults.count - 1) {
                        Text(result.ppl.map { String(format: "PPL %.4f", $0) } ?? "—")
                    }
                }
            }
        }
    }

    private func metric(_ value: Double?) -> some View {
        Text(value.map { String(format: "%.6f", $0) } ?? "—")
    }

    private func chooseDataset() {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = false
        panel.canChooseFiles = true
        panel.allowsMultipleSelection = false
        panel.allowedContentTypes = [.json, .propertyList, .plainText]
        panel.prompt = localized("eval.browse", "Choose File")
        if panel.runModal() == .OK, let url = panel.url {
            vm.datasetPath = url.path
        }
    }

    private func localized(_ key: String, _ fallback: String) -> String {
        let path = Bundle.l10n.path(forResource: "Localizable", ofType: "strings")
        let table = path.map { URL(fileURLWithPath: $0).deletingPathExtension().lastPathComponent }
        let value = NSLocalizedString(key, tableName: table, bundle: .l10n, value: fallback, comment: "Real eval UI label")
        return value == key ? fallback : value
    }
}
