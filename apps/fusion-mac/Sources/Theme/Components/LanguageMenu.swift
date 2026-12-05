// Compact globe menu for switching the UI language in place.

import SwiftUI

struct LanguageMenu: View {
    /// Draw the capsule fill. Off inside window toolbars, which bring their
    /// own button chrome.
    var showsBackground = true

    @Environment(\.fusionTheme) private var theme
    private let store = LanguageStore.shared

    var body: some View {
        Menu {
            Picker(selection: Binding(get: { store.language },
                                      set: { store.set($0) })) {
                ForEach(AppLanguage.allCases) { lang in
                    Text(lang.displayName).tag(lang)
                }
            } label: {
                EmptyView()
            }
            .pickerStyle(.inline)
        } label: {
            HStack(spacing: 5) {
                Image(systemName: "globe")
                    .font(.system(size: 12, weight: .medium))
                Text(store.language == .system
                     ? (L10n.isChinese ? AppLanguage.simplifiedChinese.shortName : AppLanguage.english.shortName)
                     : store.language.shortName)
                    .font(.fusionText(12, weight: .medium))
            }
            .foregroundStyle(theme.textSecondary)
            .padding(.horizontal, 10)
            .padding(.vertical, 5)
            .background(Capsule().fill(showsBackground ? theme.groupBg : .clear))
            .contentShape(Capsule())
        }
        .menuStyle(.borderlessButton)
        .menuIndicator(.hidden)
        .fixedSize()
        .help(String(localized: "language.menu.help",
                     defaultValue: "Language",
                     bundle: .l10n,
                     comment: "Tooltip on the globe language menu"))
    }
}
