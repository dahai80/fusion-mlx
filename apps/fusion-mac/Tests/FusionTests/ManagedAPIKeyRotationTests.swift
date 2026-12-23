import Darwin
import Foundation
import XCTest
@testable import FusionMLX

@MainActor
final class ManagedAPIKeyRotationTests: XCTestCase {
    private nonisolated(unsafe) static var savedPythonOverride: String?
    private nonisolated(unsafe) static var savedDevServerScript: String?

    override func setUpWithError() throws {
        let environment = ProcessInfo.processInfo.environment
        Self.savedPythonOverride = environment["Fusion_PYTHON_OVERRIDE"]
        Self.savedDevServerScript = environment["FUSION_DEV_SERVER_SCRIPT"]
        let testFile = URL(fileURLWithPath: #filePath)
        let appDirectory = testFile
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        let devScript = appDirectory.appendingPathComponent("Scripts/dev_server.py")
        guard FileManager.default.fileExists(atPath: devScript.path) else {
            throw XCTSkip("Development child unavailable at \(devScript.path)")
        }
        setenv("Fusion_PYTHON_OVERRIDE", "/usr/bin/python3", 1)
        setenv("FUSION_DEV_SERVER_SCRIPT", devScript.path, 1)
        addTeardownBlock {
            Self.restoreEnvironment("Fusion_PYTHON_OVERRIDE", value: Self.savedPythonOverride)
            Self.restoreEnvironment("FUSION_DEV_SERVER_SCRIPT", value: Self.savedDevServerScript)
        }
    }

    private static func restoreEnvironment(_ key: String, value: String?) {
        if let value {
            setenv(key, value, 1)
        } else {
            unsetenv(key)
        }
    }

    func testRotationPersistsBeforeRestartAndUsesNewKeyOnlyAfterAuthentication() async throws {
        let base = try makeBase()
        let port = 12435
        let server = makeServer(base: base, port: port)
        var config = AppConfig.default
        config.basePath = base.path
        config.port = port
        config.apiKey = "old-secret"
        try config.save()
        let services = AppServices(config: config, server: server)
        addTeardownBlock {
            await server.stop(timeout: 4)
        }

        try await services.rotateManagedAPIKey("new-secret")

        XCTAssertEqual(services.config.apiKey, "new-secret")
        XCTAssertEqual(services.client.apiKey, "new-secret")
        XCTAssertEqual(services.serverState.isRunningLike, true)
        let settings = try AppConfig.readSettingsForTests(basePath: base.path)
        XCTAssertEqual(settings.apiKey, "new-secret")
    }

    func testManagedRotationRejectsWrongNewKeyAndRestoresRunningOldKey() async throws {
        let base = try makeBase()
        let port = 12435
        let server = makeServer(base: base, port: port)
        var config = AppConfig.default
        config.basePath = base.path
        config.port = port
        config.apiKey = "old-secret"
        try config.save()
        let services = AppServices(config: config, server: server)
        addTeardownBlock {
            await server.stop(timeout: 4)
        }
        services.authenticatedHealthCheck = { host, port, key in
            let client = FusionClient(host: host, port: port, apiKey: key)
            if key == "new-secret" {
                throw FusionClientError.http(status: 503, body: "readiness injection")
            }
            try await client.authenticate()
        }

        do {
            try await services.rotateManagedAPIKey("new-secret")
            XCTFail("An injected new-key readiness failure must roll back")
        } catch {
            XCTAssertEqual(services.config.apiKey, "old-secret")
            XCTAssertEqual(services.client.apiKey, "old-secret")
            XCTAssertEqual(services.serverState.isRunningLike, true)
        }
        XCTAssertEqual(try AppConfig.readSettings(basePath: base.path).apiKey, "old-secret")
    }

    func testRemoteConfigurationDoesNotWriteManagedSettings() async throws {
        let base = try makeBase()
        var config = AppConfig.default
        config.basePath = base.path
        config.apiKey = "old-secret"
        config.port = Self.findFreePort()
        let services = AppServices(config: config)

        do {
            try await services.rotateManagedAPIKey("remote-secret")
            XCTFail("An unreachable remote endpoint must reject rotation")
        } catch {
            XCTAssertEqual(services.config.apiKey, "old-secret")
            XCTAssertEqual(services.client.apiKey, "old-secret")
        }
        XCTAssertFalse(FileManager.default.fileExists(
            atPath: AppConfig.settingsURL(basePath: base.path).path
        ))
    }

    private func makeBase() throws -> URL {
        let base = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: base, withIntermediateDirectories: true)
        addTeardownBlock {
            if FileManager.default.fileExists(atPath: base.path) {
                try? FileManager.default.removeItem(at: base)
            }
        }
        return base
    }

    private func makeServer(base: URL, port: Int) -> ServerProcess {
        let runtime = PythonRuntime(
            executable: URL(fileURLWithPath: "/usr/bin/python3"),
            homebrewPaths: [],
            pythonPath: [],
            pythonHome: nil,
            isBundled: false
        )
        return ServerProcess(runtime: runtime, bindAddress: "127.0.0.1", port: port, basePath: base)
    }

    private static func findFreePort() -> Int {
        let fd = socket(AF_INET, SOCK_STREAM, 0)
        guard fd >= 0 else { return 0 }
        defer { close(fd) }
        var addr = sockaddr_in()
        addr.sin_family = sa_family_t(AF_INET)
        addr.sin_port = 0
        addr.sin_addr.s_addr = inet_addr("127.0.0.1")
        let size = socklen_t(MemoryLayout<sockaddr_in>.size)
        guard withUnsafePointer(to: &addr, {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { Darwin.bind(fd, $0, size) }
        }) == 0 else { return 0 }
        var picked = sockaddr_in()
        var pickedSize = socklen_t(MemoryLayout<sockaddr_in>.size)
        guard withUnsafeMutablePointer(to: &picked, {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                Darwin.getsockname(fd, $0, &pickedSize)
            }
        }) == 0 else { return 0 }
        return Int(UInt16(bigEndian: picked.sin_port))
    }
}
