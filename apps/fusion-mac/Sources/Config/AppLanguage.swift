// In-app language switching (English / 简体中文 / follow System).
//
// Every user-facing string goes through
// `String(localized:defaultValue:bundle: .l10n, comment:)`. `Bundle.l10n`
// resolves to the `.lproj` sub-bundle of the language the user picked, so
// switching takes effect immediately — no relaunch, which matters because
// quitting the app also stops the managed server.
//
// Live refresh:
//   • SwiftUI — reading `Bundle.l10n` on the main thread touches
//     `LanguageStore.shared.language`, so every view body that renders a
//     localized string is tracked by Observation and re-renders on change.
//   • AppKit (menubar NSMenu) — observes `L10n.didChange` and rebuilds.
//
// `String(localized:)` ignores Bundle subclass/swizzle overrides (verified
// on macOS 27), which is why the bundle is passed explicitly.

import Foundation
import Observation

enum AppLanguage: String, CaseIterable, Identifiable, Sendable {
    case system
    case english = "en"
    case simplifiedChinese = "zh-Hans"

    var id: String { rawValue }

    // English / 简体中文 stay in their own script so a user can always find
    // their language, whatever the current UI language is.
    var displayName: String {
        switch self {
        case .system:
            return String(localized: "language.system",
                          defaultValue: "Follow System",
                          bundle: .l10n,
                          comment: "Language picker option: use the macOS system language")
        case .english:
            return "English"
        case .simplifiedChinese:
            return "简体中文"
        }
    }

    var shortName: String {
        switch self {
        case .system: return displayName
        case .english: return "EN"
        case .simplifiedChinese: return "中文"
        }
    }
}

enum L10n {
    static let defaultsKey = "app.language"
    static let didChange = Notification.Name("app.fusion-mlx.languageDidChange")

    private static let lock = NSLock()
    nonisolated(unsafe) private static var current: AppLanguage = storedLanguage()
    nonisolated(unsafe) private static var cachedBundle: Bundle = makeBundle(for: storedLanguage())

    static var language: AppLanguage {
        if Thread.isMainThread {
            MainActor.assumeIsolated { LanguageStore.shared.track() }
        }
        return untrackedLanguage
    }

    /// Same as `language` without Observation tracking; used to seed
    /// `LanguageStore` (tracking there would recurse into its own init).
    static var untrackedLanguage: AppLanguage {
        lock.lock(); defer { lock.unlock() }
        return current
    }

    static var bundle: Bundle {
        if Thread.isMainThread {
            MainActor.assumeIsolated { LanguageStore.shared.track() }
        }
        lock.lock(); defer { lock.unlock() }
        return cachedBundle
    }

    /// Locale matching the resolved UI language, for formatters and the
    /// SwiftUI `\.locale` environment.
    static var locale: Locale {
        Locale(identifier: resolvedCode(for: language))
    }

    /// True when the UI is currently rendered in Chinese (explicit choice or
    /// a Chinese system language).
    static var isChinese: Bool {
        resolvedCode(for: language).hasPrefix("zh")
    }

    static func resolvedCode(for language: AppLanguage) -> String {
        switch language {
        case .english, .simplifiedChinese:
            return language.rawValue
        case .system:
            return Bundle.main.preferredLocalizations.first ?? "en"
        }
    }

    static func apply(_ language: AppLanguage) {
        let bundle = makeBundle(for: language)
        lock.lock()
        current = language
        cachedBundle = bundle
        lock.unlock()
        if language == .system {
            UserDefaults.standard.removeObject(forKey: defaultsKey)
        } else {
            UserDefaults.standard.set(language.rawValue, forKey: defaultsKey)
        }
    }

    private static func storedLanguage() -> AppLanguage {
        // Unit tests assert English copy; keep them independent of the
        // developer's system language.
        if ProcessInfo.processInfo.environment["XCTestConfigurationFilePath"] != nil {
            return .english
        }
        guard let raw = UserDefaults.standard.string(forKey: defaultsKey),
              let lang = AppLanguage(rawValue: raw) else { return .system }
        return lang
    }

    private static func makeBundle(for language: AppLanguage) -> Bundle {
        guard language != .system else { return .main }
        if let path = Bundle.main.path(forResource: language.rawValue, ofType: "lproj"),
           let bundle = Bundle(path: path) {
            return bundle
        }
        NSLog("FusionMLX: missing %@.lproj in app bundle; falling back to system language", language.rawValue)
        return .main
    }
}

@MainActor
@Observable
final class LanguageStore {
    static let shared = LanguageStore()

    private(set) var language: AppLanguage = L10n.untrackedLanguage

    func track() {
        _ = language
    }

    func set(_ newValue: AppLanguage) {
        guard newValue != language else { return }
        L10n.apply(newValue)
        language = newValue
        NotificationCenter.default.post(name: L10n.didChange, object: nil)
    }
}

extension Bundle {
    /// Bundle holding the strings for the language the user picked.
    static var l10n: Bundle { L10n.bundle }
}
