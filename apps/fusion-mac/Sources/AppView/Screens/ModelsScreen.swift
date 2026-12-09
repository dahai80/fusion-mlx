// PR 8 — Models screen.
//
// Reads `/admin/api/models` (GET) and surfaces it as two sections:
//   • Active Models — currently-loaded engines, with an unload affordance
//   • Model Library — every discovered model on disk; load button + drill
//     into ModelSettingsScreen via the chevron.
//
// Polling at 2 s while visible: load/unload responses are eventual (engine
// pool is async) and we want the row state to converge without manual
// refresh. Drilling into a model sets `services.modelDetailID`, which
// AppView swaps the screen content for.

import SwiftUI

struct ModelsScreen: View {
    @Environment(AppServices.self) private var services
    @State private var vm = ModelsScreenVM()

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            ActiveModelsSection(
                models: vm.activeModels,
                onUnload: { id in vm.unload(id: id, client: services.client) }
            )

            LibrarySection(
                models: vm.libraryModels,
                isModelLoaded: { id in vm.activeModels.contains(where: { $0.id == id }) },
                deletingID: vm.deletingID,
                onLoad: { id in vm.load(id: id, client: services.client) },
                onUnload: { id in vm.unload(id: id, client: services.client) },
                onOpenSettings: { id in services.modelDetailID = id },
                onRequestRemove: { id in vm.pendingRemoveID = id }
            )

            if let error = vm.displayedError {
                Text(error)
                    .font(.fusionText(11))
                    .foregroundStyle(.red)
                    .padding(.horizontal, 18)
                    .padding(.top, 8)
            }
        }
        .task { await vm.start(client: services.client) }
        .onDisappear { vm.stop() }
        .confirmationDialog(
            String(localized: "models.delete.confirm_title",
                   defaultValue: "Delete this model from disk?",
                   bundle: .l10n,
                   comment: "Confirmation dialog title shown before deleting a model from disk"),
            isPresented: Binding(
                get: { vm.pendingRemoveID != nil },
                set: { if !$0 { vm.pendingRemoveID = nil } }
            ),
            titleVisibility: .visible,
            presenting: vm.pendingRemoveID
        ) { id in
            Button(String(localized: "models.delete.confirm_button",
                          defaultValue: "Delete \(id)",
                          bundle: .l10n,
                          comment: "Destructive button label inside the delete-model confirmation dialog; placeholder is the model id"),
                   role: .destructive) {
                vm.remove(id: id, client: services.client)
            }
            Button(String(localized: "common.cancel",
                          defaultValue: "Cancel",
                          bundle: .l10n,
                          comment: "Generic cancel button"),
                   role: .cancel) { vm.pendingRemoveID = nil }
        } message: { id in
            Text(String(localized: "models.delete.confirm_message",
                        defaultValue: "The model files will be permanently removed from disk and unloaded if currently running.",
                        bundle: .l10n,
                        comment: "Body text inside the delete-model confirmation dialog explaining the impact"))
        }
    }
}

// MARK: - Active section

private struct ActiveModelsSection: View {
    let models: [ModelDTO]
    let onUnload: (String) -> Void

    @Environment(\.fusionTheme) private var theme

    private var memoryFootprint: Int64 {
        models.reduce(0) { $0 + $1.estimatedSize }
    }

    var body: some View {
        SectionHeader(String(localized: "models.active.title",
                                    defaultValue: "Active Models",
                                    bundle: .l10n,
                                    comment: "Section heading for the list of currently-loaded models"),
                      subtitle: String(localized: "models.active.subtitle",
                                       defaultValue: "\(models.count) loaded · \(formatBytes(memoryFootprint))",
                                       bundle: .l10n,
                                       comment: "Subtitle for the Active Models section. Placeholders: count of loaded models, total memory footprint"))

        ListGroup {
            if models.isEmpty {
                FreeRow(isLast: false) {
                    Text(String(localized: "models.active.empty",
                                defaultValue: "No models loaded",
                                bundle: .l10n,
                                comment: "Empty-state message shown when no models are currently loaded"))
                        .font(.fusionText(12))
                        .foregroundStyle(theme.textTertiary)
                        .frame(maxWidth: .infinity, alignment: .center)
                        .padding(.vertical, 14)
                }
            } else {
                ForEach(Array(models.enumerated()), id: \.element.id) { idx, m in
                    FreeRow(isLast: idx == models.count - 1) {
                        HStack(spacing: 10) {
                            if m.pinned == true {
                                Image(systemName: "pin.fill")
                                    .font(.system(size: 11))
                                    .foregroundStyle(theme.textSecondary)
                            }
                            Text(m.displayTitle)
                                .font(.fusionText(13, weight: .medium))
                                .foregroundStyle(theme.text)
                                .lineLimit(1)
                                .truncationMode(.middle)
                            Spacer(minLength: 8)
                            ActiveBadge(model: m)
                            Text(m.estimatedSizeFormatted ?? formatBytes(m.estimatedSize))
                                .font(.fusionMono(11))
                                .foregroundStyle(theme.textSecondary)
                                .frame(minWidth: 60, alignment: .trailing)
                            Button {
                                onUnload(m.id)
                            } label: {
                                Image(systemName: "eject")
                                    .font(.system(size: 12))
                            }
                            .buttonStyle(.fusion(.plain, size: .small))
                            .help(String(localized: "models.active.unload.help",
                                         defaultValue: "Unload model",
                                         bundle: .l10n,
                                         comment: "Tooltip on the eject button that unloads an active model"))
                        }
                    }
                }
            }
        }
    }
}

private struct ActiveBadge: View {
    let model: ModelDTO
    @Environment(\.fusionTheme) private var theme

    var body: some View {
        if model.isLoading {
            StatusPill(status: .starting)
        } else if model.loaded {
            StatusPill(status: .custom(color: theme.greenDot,
                                       label: String(localized: "models.active.badge.loaded",
                                                     defaultValue: "Loaded",
                                                     bundle: .l10n,
                                                     comment: "Status pill label for a model that is currently loaded in memory"),
                                       fillBg: true))
        } else {
            StatusPill(status: .custom(color: theme.textTertiary,
                                       label: String(localized: "models.active.badge.idle",
                                                     defaultValue: "Idle",
                                                     bundle: .l10n,
                                                     comment: "Status pill label for a model that is not currently loaded"),
                                       fillBg: true))
        }
    }
}

// MARK: - Library section

private struct LibrarySection: View {
    let models: [ModelDTO]
    let isModelLoaded: (String) -> Bool
    let deletingID: String?
    let onLoad: (String) -> Void
    let onUnload: (String) -> Void
    let onOpenSettings: (String) -> Void
    let onRequestRemove: (String) -> Void

    @Environment(\.fusionTheme) private var theme
    @Environment(AppServices.self) private var services

    private var totalSize: Int64 {
        models.reduce(0) { $0 + $1.estimatedSize }
    }

    var body: some View {
        SectionHeader(String(localized: "models.library.title",
                                    defaultValue: "Model Library",
                                    bundle: .l10n,
                                    comment: "Section heading for the on-disk model library"),
                      subtitle: String(localized: "models.library.subtitle",
                                       defaultValue: "\(models.count) models · \(formatBytes(totalSize)) on disk",
                                       bundle: .l10n,
                                       comment: "Subtitle for the Model Library section. Placeholders: model count, total bytes on disk"))

        ListGroup {
            if models.isEmpty {
                FreeRow(isLast: true) {
                    VStack(spacing: 6) {
                        Text(String(localized: "models.library.empty.title",
                                    defaultValue: "No models discovered",
                                    bundle: .l10n,
                                    comment: "Empty-state title shown when no models have been discovered on disk"))
                            .font(.fusionText(12))
                            .foregroundStyle(theme.textTertiary)
                        Text(String(localized: "models.library.empty.sub",
                                    defaultValue: "Use the Downloads screen to fetch a model from Hugging Face.",
                                    bundle: .l10n,
                                    comment: "Empty-state subtitle directing the user to the Downloads screen"))
                            .font(.fusionText(11))
                            .foregroundStyle(theme.textTertiary)
                    }
                    .frame(maxWidth: .infinity, alignment: .center)
                    .padding(.vertical, 16)
                }
                FreeRow(isLast: true) {
                    Button {
                        services.requestedSection = .downloads
                    } label: {
                        Label(String(localized: "models.library.empty.cta",
                                     defaultValue: "Download a Model",
                                     bundle: .l10n,
                                     comment: "Button in the empty model library that opens the Downloads screen"),
                              systemImage: "arrow.down.circle")
                    }
                    .buttonStyle(.fusion(.primary, size: .small))
                    .frame(maxWidth: .infinity, alignment: .center)
                    .padding(.bottom, 12)
                }
            } else {
                ForEach(Array(models.enumerated()), id: \.element.id) { idx, m in
                    FreeRow(isLast: idx == models.count - 1) {
                        HStack(spacing: 10) {
                            Squircle(systemSymbol: iconName(for: m),
                                     size: 26,
                                     gradient: gradient(for: m))
                            VStack(alignment: .leading, spacing: 2) {
                                HStack(spacing: 4) {
                                    Text(m.displayTitle)
                                        .font(.fusionText(13, weight: .medium))
                                        .foregroundStyle(theme.text)
                                        .lineLimit(1)
                                        .truncationMode(.tail)
                                    CopyIconButton(value: m.id)
                                }
                                // The id only adds information when a display name hides it.
                                Text(m.displayTitle == m.id
                                     ? (m.estimatedSizeFormatted ?? formatBytes(m.estimatedSize))
                                     : "\(m.id) · \(m.estimatedSizeFormatted ?? formatBytes(m.estimatedSize))")
                                    .font(.fusionMono(11))
                                    .foregroundStyle(theme.textSecondary)
                                    .lineLimit(1)
                                    .truncationMode(.middle)
                            }
                            .layoutPriority(1)
                            Spacer(minLength: 8)
                            if isModelLoaded(m.id) {
                                Button(String(localized: "models.library.unload",
                                              defaultValue: "Unload",
                                              bundle: .l10n,
                                              comment: "Button label that unloads a library model from memory")) { onUnload(m.id) }
                                    .buttonStyle(.fusion(.plain, size: .small))
                            } else {
                                Button(String(localized: "models.library.load",
                                              defaultValue: "Load",
                                              bundle: .l10n,
                                              comment: "Button label that loads a library model into memory")) { onLoad(m.id) }
                                    .buttonStyle(.fusion(.normal, size: .small))
                                    .disabled(m.isLoading)
                            }
                            Button {
                                onOpenSettings(m.id)
                            } label: {
                                Image(systemName: "chevron.right")
                                    .font(.system(size: 11))
                            }
                            .buttonStyle(.fusion(.plain, size: .small))
                            .help(String(localized: "models.library.settings.help",
                                         defaultValue: "Settings",
                                         bundle: .l10n,
                                         comment: "Tooltip on the chevron that opens a model's settings screen"))
                            Button {
                                onRequestRemove(m.id)
                            } label: {
                                if deletingID == m.id {
                                    ProgressView()
                                        .controlSize(.mini)
                                } else {
                                    RemoveIcon()
                                }
                            }
                            .buttonStyle(.fusion(.plain, size: .small))
                            .disabled(deletingID != nil)
                            .help(String(localized: "models.library.remove.help",
                                         defaultValue: "Remove from disk",
                                         bundle: .l10n,
                                         comment: "Tooltip on the trash button that deletes a model from local storage"))
                        }
                    }
                }
            }
        }
    }

    private func gradient(for m: ModelDTO) -> [Color] {
        switch m.modelType {
        case "embed", "rerank": return SquircleGradient.downloads
        case "audio-stt", "audio-tts", "audio-sts": return SquircleGradient.integrations
        case "vlm":             return SquircleGradient.update
        default:                return SquircleGradient.models
        }
    }

    private func iconName(for m: ModelDTO) -> String {
        switch m.modelType {
        case "embed":   return "cube.transparent"
        case "rerank":  return "arrow.up.arrow.down"
        case "audio-stt", "audio-tts", "audio-sts": return "waveform"
        case "vlm":     return "eye"
        default:        return "cpu"
        }
    }
}

/// Quiet until hovered, so a long library doesn't read as a column of
/// red warnings.
private struct RemoveIcon: View {
    @State private var hovering = false
    @Environment(\.fusionTheme) private var theme

    var body: some View {
        Image(systemName: "trash")
            .font(.system(size: 11))
            .foregroundStyle(hovering ? theme.redDot : theme.textTertiary)
            .onHover { hovering = $0 }
            .animation(.easeOut(duration: 0.12), value: hovering)
    }
}

// MARK: - Helpers

func sortModelsByName(_ models: [ModelDTO]) -> [ModelDTO] {
    models.enumerated().sorted { lhs, rhs in
        switch lhs.element.displayTitle.localizedCaseInsensitiveCompare(
            rhs.element.displayTitle
        ) {
        case .orderedAscending:
            return true
        case .orderedDescending:
            return false
        case .orderedSame:
            return lhs.offset < rhs.offset
        }
    }.map(\.element)
}

extension ModelDTO {
    var displayTitle: String {
        if let name = displayName ?? settings?.displayName { return name }
        return Self.shortName(forID: id)
    }

    /// Model dirs named after an HF repo flatten "org/repo" to "org--repo"
    /// (HF cache dirs add a "models--" prefix). Show just the repo part as
    /// the title; the library row's second line still carries the full id,
    /// and copy/load keep using the id.
    static func shortName(forID id: String) -> String {
        guard !id.contains("/"),
              let r = id.range(of: "--", options: .backwards),
              r.upperBound < id.endIndex else { return id }
        return String(id[r.upperBound...])
    }
}

func formatBytes(_ bytes: Int64) -> String {
    var v = Double(bytes)
    let units = ["B", "KB", "MB", "GB", "TB"]
    var i = 0
    while v >= 1024 && i < units.count - 1 {
        v /= 1024
        i += 1
    }
    return String(format: v < 10 && i > 0 ? "%.2f %@" : "%.1f %@", v, units[i])
}
