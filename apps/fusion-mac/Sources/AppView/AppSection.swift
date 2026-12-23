// Top-level sections rendered by AppView's settings sidebar. Each case becomes
// one selectable row, with `title` driving the visible label (localized with a
// `defaultValue` fallback so the catalog isn't load-bearing) and `symbol`
// driving the SF Symbol on the row.
//
// Section groupings (Models / Server / Tools / General) live inline in
// AppView; the visual grouping is purely a layout decision in the shell.

import SwiftUI

enum AppSection: String, Hashable, CaseIterable, Identifiable, Sendable {
    case server, status, network, performance, logs
    case models, downloads, integrations, quantization
    case throughputBench, accuracyBench, fineTune, agentCanvas  // callers: AppView.swift screen(for:), SettingsSidebar
    case migration  // callers: AppView, SettingsSidebar; API: /admin/api/migrate/*
    case security, about

    var id: String { rawValue }

    var title: String {
        switch self {
        case .server:
            return String(localized: "sidebar.server",
                          defaultValue: "Server",
                          bundle: .l10n,
                          comment: "Sidebar row label / navigation title for the Server section")
        case .network:
            return String(localized: "sidebar.network",
                          defaultValue: "Network",
                          bundle: .l10n,
                          comment: "Sidebar row label / navigation title for the Network section")
        case .performance:
            return String(localized: "sidebar.performance",
                          defaultValue: "Performance",
                          bundle: .l10n,
                          comment: "Sidebar row label / navigation title for the Performance section")
        case .status:
            return String(localized: "sidebar.status",
                          defaultValue: "Overview",
                          bundle: .l10n,
                          comment: "Sidebar row label / navigation title for the Status section")
        case .logs:
            return String(localized: "sidebar.logs",
                          defaultValue: "Logs",
                          bundle: .l10n,
                          comment: "Sidebar row label / navigation title for the Logs section")
        case .models:
            return String(localized: "sidebar.models",
                          defaultValue: "Models",
                          bundle: .l10n,
                          comment: "Sidebar row label / navigation title for the Models section")
        case .downloads:
            return String(localized: "sidebar.downloads",
                          defaultValue: "Downloads",
                          bundle: .l10n,
                          comment: "Sidebar row label / navigation title for the Downloads section")
        case .integrations:
            return String(localized: "sidebar.integrations",
                          defaultValue: "Integrations",
                          bundle: .l10n,
                          comment: "Sidebar row label / navigation title for the Integrations section")
        case .quantization:
            return String(localized: "sidebar.quantization",
                          defaultValue: "Quantization",
                          bundle: .l10n,
                          comment: "Sidebar row label / navigation title for the Quantization section")
        case .throughputBench:
            return String(localized: "sidebar.throughputBench",
                          defaultValue: "Throughput",
                          bundle: .l10n,
                          comment: "Sidebar row label / navigation title for the Throughput benchmark section")
        case .accuracyBench:
            return String(localized: "sidebar.accuracyBench",
                          defaultValue: "Accuracy",
                          bundle: .l10n,
                          comment: "Sidebar row label / navigation title for the Accuracy benchmark section")
        case .fineTune:
            return String(localized: "sidebar.fineTune",
                          defaultValue: "Fine-Tune",
                          bundle: .l10n,
                          comment: "Sidebar row label / navigation title for the Fine-Tune section")
        case .agentCanvas:
            return String(localized: "sidebar.agentCanvas",
                          defaultValue: "Agent Canvas",
                          bundle: .l10n,
                          comment: "Sidebar row label / navigation title for Agent Canvas")
        case .migration:
            return String(localized: "sidebar.migration",
                          defaultValue: "Migration",
                          bundle: .l10n,
                          comment: "Sidebar row label / navigation title for the Migration wizard section")
        case .security:
            return String(localized: "sidebar.security",
                          defaultValue: "Security",
                          bundle: .l10n,
                          comment: "Sidebar row label / navigation title for the Security section")
        case .about:
            return String(localized: "sidebar.about",
                          defaultValue: "About FusionMLX",
                          bundle: .l10n,
                          comment: "Sidebar row label / navigation title for the About section")
        }
    }

    var symbol: String {
        switch self {
        case .server:          return "server.rack"
        case .network:         return "network"
        case .performance:     return "bolt.fill"
        case .status:          return "gauge.with.dots.needle.50percent"
        case .logs:            return "scroll"
        case .models:          return "cube.transparent"
        case .downloads:       return "icloud.and.arrow.down"
        case .integrations:    return "powerplug"
        case .quantization:    return "sparkles"
        case .throughputBench: return "speedometer"
        case .accuracyBench:   return "target"
        case .fineTune:        return "brain.head.profile"
        case .agentCanvas:     return "point.3.connected.trianglepath.dotted"
        case .migration:       return "arrow.triangle.branch"
        case .security:        return "lock"
        case .about:           return "info.circle"
        }
    }

    /// True when the screen wants to fill the content area vertically rather
    /// than ride inside the default outer scroll view. The Logs pane uses
    /// this so its monospace text block grows with the window.
    var fillsContentArea: Bool {
        switch self {
        case .logs: return true
        default:    return false
        }
    }
}
