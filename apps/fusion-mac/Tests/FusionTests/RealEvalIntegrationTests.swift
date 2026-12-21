import XCTest
@testable import FusionMLX

@MainActor
final class RealEvalIntegrationTests: XCTestCase {
    private func source(_ relative: String) throws -> String {
        let root = URL(filePath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        return try String(contentsOf: root.appendingPathComponent(relative), encoding: .utf8)
    }

    func testRealEvalHasAppOwnedNavigationAndNativeControls() throws {
        let services = try source("Sources/AppView/AppServices.swift")
        let app = try source("Sources/AppView/AppView.swift")
        let accuracy = try source("Sources/AppView/Screens/AccuracyBenchScreen.swift")
        let realEval = try source("Sources/AppView/Screens/RealEvalSection.swift")
        XCTAssertTrue(services.contains("let realEval"))
        XCTAssertTrue(app.contains("AccuracyBenchScreen(vm: services.accuracyBench, realEvalVM: services.realEval)"))
        XCTAssertTrue(accuracy.contains("RealEvalSection(vm: realEvalVM"))
        XCTAssertTrue(realEval.contains("NSOpenPanel"))
        XCTAssertTrue(realEval.contains("vm.cancelRealEval()"))
        XCTAssertTrue(realEval.contains("vm.startRealEval()"))
    }

    func testFineTuneJobsExposeServerLeaseSnapshots() throws {
        let screen = try source("Sources/AppView/Screens/FineTuneScreen.swift")
        XCTAssertTrue(screen.contains("job.leases"))
        XCTAssertTrue(screen.contains("grantedGb"))
        XCTAssertTrue(screen.contains("heartbeatAgeSeconds"))
        XCTAssertTrue(screen.contains("directive"))
    }

    func testRealEvalLocalizationKeysHaveBothLanguages() throws {
        let root = URL(filePath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        let data = try Data(contentsOf: root.appendingPathComponent("Resources/Localizable.xcstrings"))
        let catalog = try JSONSerialization.jsonObject(with: data) as? [String: Any]
        let strings = catalog?["strings"] as? [String: Any] ?? [:]
        for (key, raw) in strings where key.hasPrefix("eval.") || key.hasPrefix("finetune.lease.") {
            let localizations = (raw as? [String: Any])?["localizations"] as? [String: Any] ?? [:]
            XCTAssertNotNil(localizations["en"], key)
            XCTAssertNotNil(localizations["zh-Hans"], key)
        }
        XCTAssertTrue(strings.keys.contains("eval.section.title"))
        XCTAssertTrue(strings.keys.contains("finetune.lease.granted"))
    }
}
