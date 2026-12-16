import Foundation
import XCTest
@testable import FusionMLX

final class ManagedAuthBootstrapTests: XCTestCase {
    func testPrepareCreatesOwnerOnlyFileWithoutChangingExistingKey() throws {
        let base = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: base, withIntermediateDirectories: true)
        defer {
            try? FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: base.path)
            try? FileManager.default.removeItem(at: base)
        }

        let key = try ManagedAuthBootstrap.prepare(basePath: base, configuredKey: nil)
        let url = base.appendingPathComponent("bootstrap-auth.json")
        let data = try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: String]
        XCTAssertEqual(data?["api_key"], key)
        let mode = try FileManager.default.attributesOfItem(atPath: url.path)[.posixPermissions] as? Int
        XCTAssertEqual(mode, 0o600)

        let settings = base.appendingPathComponent("settings.json")
        let settingsMode = try FileManager.default.attributesOfItem(atPath: settings.path)[.posixPermissions] as? Int
        XCTAssertEqual(settingsMode, 0o600)
        let bootstrap = base.appendingPathComponent("bootstrap-auth.json")
        try Data(#"{"api_key":"stale-secret"}"#.utf8).write(to: bootstrap)

        let existing = try ManagedAuthBootstrap.prepare(basePath: base, configuredKey: "existing-secret")
        XCTAssertEqual(existing, "existing-secret")
        XCTAssertFalse(FileManager.default.fileExists(atPath: bootstrap.path))
        XCTAssertEqual((try JSONSerialization.jsonObject(with: Data(contentsOf: settings)) as? [String: Any])?["auth"] as? [String: String], ["api_key": key])

        let cleanBase = base.appendingPathComponent("clean", isDirectory: true)
        try FileManager.default.createDirectory(at: cleanBase, withIntermediateDirectories: true)
        _ = try ManagedAuthBootstrap.prepare(basePath: cleanBase, configuredKey: "existing-secret")
        XCTAssertFalse(FileManager.default.fileExists(
            atPath: cleanBase.appendingPathComponent(ManagedAuthBootstrap.filename).path
        ))
    }

    func testSpawnEnvironmentOnlyAdvertisesAnExistingBootstrapFile() throws {
        let base = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: base, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: base) }
        let runtime = PythonRuntime(
            executable: URL(fileURLWithPath: "/usr/bin/true"),
            homebrewPaths: [],
            pythonPath: [],
            pythonHome: nil,
            isBundled: false
        )
        let server = ServerProcess(runtime: runtime, basePath: base)

        XCTAssertNil(server.spawnEnvironment()[ManagedAuthBootstrap.environmentKey])

        let bootstrap = base.appendingPathComponent(ManagedAuthBootstrap.filename)
        try Data(#"{"api_key":"test-only-secret"}"#.utf8).write(to: bootstrap)
        let environment = server.spawnEnvironment()
        XCTAssertEqual(environment[ManagedAuthBootstrap.environmentKey], bootstrap.path)
        XCTAssertFalse(environment.values.contains("test-only-secret"))
        XCTAssertFalse(server.spawnArgumentsForTests().contains("test-only-secret"))
        XCTAssertTrue(server.spawnArgumentsForTests().contains(base.path))
    }

    func testPrepareUsesOnlyTheRequestedBaseForFreshDefaults() throws {
        let base = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: base, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: base) }

        _ = try ManagedAuthBootstrap.prepare(basePath: base, configuredKey: nil)
        let settings = try AppConfig.readSettings(basePath: base.path)
        let expectedModelDir = AppConfig.defaultModelDir(forBasePath: base.path)
        XCTAssertEqual(settings.modelDir, expectedModelDir)
        XCTAssertEqual(settings.modelDirs, [expectedModelDir])
        XCTAssertFalse(FileManager.default.fileExists(atPath: AppConfig.defaultBasePath() + "/bootstrap-auth.json"))
    }

    func testPreparePreservesSettingsAndUsesNestedKey() throws {
        let base = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: base, withIntermediateDirectories: true)
        defer {
            try? FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: base.path)
            try? FileManager.default.removeItem(at: base)
        }
        let settings = base.appendingPathComponent("settings.json")
        try Data(#"{"model_settings":{"m":{"draft_tokens":4}}}"#.utf8).write(to: settings)

        let key = try ManagedAuthBootstrap.prepare(basePath: base, configuredKey: nil)
        let json = try JSONSerialization.jsonObject(with: Data(contentsOf: settings)) as? [String: Any]
        XCTAssertEqual((json?["auth"] as? [String: String])?["api_key"], key)
        XCTAssertNil(json?["api_key"])
        XCTAssertNotNil(json?["model_settings"])
    }
}
