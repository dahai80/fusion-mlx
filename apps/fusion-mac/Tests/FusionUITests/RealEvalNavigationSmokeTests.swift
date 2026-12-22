import XCTest

final class RealEvalNavigationSmokeTests: XCTestCase {
    private var app: XCUIApplication?
    private var basePath: String?

    override func tearDownWithError() throws {
        app?.terminate()
        app = nil
        if let basePath {
            try? FileManager.default.removeItem(atPath: basePath)
        }
        basePath = nil
        try super.tearDownWithError()
    }

    func testAccuracyFineTuneNavigationPreservesRealEvalViewModel() throws {
        let root = NSTemporaryDirectory()
            .appending("fusion-navigation-smoke-")
            .appending(UUID().uuidString)
        try FileManager.default.createDirectory(atPath: root, withIntermediateDirectories: true)
        let settings: [String: Any] = [
            "server": [
                "host": "127.0.0.1",
                "port": 12435,
                "auto_start_on_launch": false,
            ],
            "auth": ["api_key": "test-only-key"],
        ]
        let data = try JSONSerialization.data(withJSONObject: settings)
        try data.write(to: URL(fileURLWithPath: root).appendingPathComponent("settings.json"))
        basePath = root

        let app = XCUIApplication()
        app.launchEnvironment["FUSION_BASE_PATH"] = root
        app.launchEnvironment["FUSION_HOST"] = "127.0.0.1"
        app.launchEnvironment["FUSION_PORT"] = "12435"
        app.launchArguments += ["-ApplePersistenceIgnoreState", "YES"]
        app.launchArguments += ["-FusionMLXOpenMainOnLaunch", "YES"]
        self.app = app
        app.launch()

        let accuracy = app.buttons["sidebar.accuracyBench"].firstMatch
        XCTAssertTrue(accuracy.waitForExistence(timeout: 15))
        accuracy.click()
        let dataset = app.textFields["eval.dataset.path"].firstMatch
        XCTAssertTrue(dataset.waitForExistence(timeout: 15))
        dataset.click()
        dataset.typeText("/tmp/navigation-smoke.jsonl")
        XCTAssertEqual(dataset.value as? String, "/tmp/navigation-smoke.jsonl")

        let fineTune = app.buttons["sidebar.fineTune"].firstMatch
        XCTAssertTrue(fineTune.waitForExistence(timeout: 15))
        fineTune.click()
        // Sidebar rows persist across navigation; the Accuracy detail
        // (dataset field) is what leaves the screen on Fine-Tune nav.
        XCTAssertTrue(dataset.waitForNonExistence(timeout: 15))

        accuracy.click()
        XCTAssertTrue(dataset.waitForExistence(timeout: 15))
        XCTAssertEqual(dataset.value as? String, "/tmp/navigation-smoke.jsonl")
        app.terminate()
        self.app = nil
        try FileManager.default.removeItem(atPath: root)
        basePath = nil
    }
}
