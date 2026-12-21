import SwiftUI

struct AvailabilityLabel: View {
    let availability: String
    var detail: String?

    @Environment(\.fusionTheme) private var theme

    var body: some View {
        HStack(spacing: 8) {
            Text(label)
                .font(.fusionText(11, weight: .medium))
                .foregroundStyle(color)
                .padding(.horizontal, 8)
                .padding(.vertical, 4)
                .background(color.opacity(0.1), in: Capsule())
            if let detail, availability != "available" {
                Text(detail)
                    .font(.fusionText(11))
                    .foregroundStyle(theme.textSecondary)
                    .lineLimit(2)
                    .textSelection(.enabled)
            }
        }
    }

    private var label: String {
        switch availability {
        case "available":
            String(localized: "operations.availability.available", defaultValue: "Live", bundle: .l10n, comment: "Operational data is current")
        case "stale":
            String(localized: "operations.availability.stale", defaultValue: "Stale · last good data", bundle: .l10n, comment: "Operational data is retained after a refresh failure")
        case "unsupported":
            String(localized: "operations.availability.unsupported", defaultValue: "Requires a newer server", bundle: .l10n, comment: "Server does not expose operational endpoints")
        case "loading":
            String(localized: "operations.availability.loading", defaultValue: "Loading…", bundle: .l10n, comment: "Operational data is loading")
        default:
            String(localized: "operations.availability.unavailable", defaultValue: "Unavailable", bundle: .l10n, comment: "Operational data is unavailable")
        }
    }

    private var color: Color {
        switch availability {
        case "available": theme.greenDot
        case "stale": theme.amberDot
        case "loading": theme.textSecondary
        default: theme.redDot
        }
    }
}

enum OperationsFormatting {
    static func bytes(_ value: Int64?) -> String {
        guard let value else { return "—" }
        return ByteCountFormatter.string(fromByteCount: value, countStyle: .memory)
    }

    static func integer(_ value: Int?) -> String {
        value.map(String.init) ?? "—"
    }

    static func milliseconds(_ value: Double?) -> String {
        guard let value else { return "—" }
        return String(format: "%.1f ms", value)
    }

    static func tokensPerSecond(_ value: Double?) -> String {
        guard let value else { return "—" }
        return String(format: "%.1f tok/s", value)
    }

    static func percentage(_ value: Double?) -> String {
        guard let value else { return "—" }
        return String(format: "%.1f%%", value * 100)
    }
}
