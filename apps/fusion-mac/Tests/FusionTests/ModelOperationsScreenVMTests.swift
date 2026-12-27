import XCTest
@testable import FusionMLX

@MainActor
final class ModelOperationsScreenVMTests: XCTestCase {
    fileprivate nonisolated static let lock = NSLock()
    fileprivate nonisolated(unsafe) static var responses: [String: (status: Int, body: String)] = [:]
    fileprivate nonisolated(unsafe) static var requestCount = 0
    fileprivate nonisolated(unsafe) static var methods: [String] = []

    private nonisolated func setResponses(_ responses: [String: (status: Int, body: String)]) {
        Self.lock.lock()
        Self.responses = responses
        Self.requestCount = 0
        Self.methods = []
        Self.lock.unlock()
    }

    private func requestCount() -> Int {
        Self.lock.lock()
        defer { Self.lock.unlock() }
        return Self.requestCount
    }

    private func client() -> FusionClient {
        let configuration = URLSessionConfiguration.ephemeral
        configuration.httpCookieStorage = nil
        configuration.protocolClasses = [ModelOperationsTestProtocol.self]
        return FusionClient(
            host: "127.0.0.1",
            port: 12435,
            apiKey: "test-only-key",
            sessionConfiguration: configuration
        )
    }

    override func tearDown() {
        setResponses([:])
        super.tearDown()
    }

    func testModelScopedLoadsPreserveZeroTrafficAndNamespace() async throws {
        setResponses([
            "/admin/api/operations": (200, #"{"prefixes":[{"prefix_id":"p0","cache_namespace":"tenant-a","role":"system","blocks":0,"tokens":0}]}"#),
            "/admin/api/adapters": (200, #"{"adapters":[{"adapter_id":"a0","adapter_path":"/private/adapter","base_model":"m1","traffic_share":0.0,"state":"registered","registered_at":0.0,"activated_at":null,"retired_at":null}]}"#),
        ])
        let vm = ModelOperationsScreenVM(modelId: "m1", pollInterval: 60)
        XCTAssertTrue(vm.isLoading)
        await vm.load(client: client())
        XCTAssertFalse(vm.isLoading)
        XCTAssertEqual(vm.lastGoodSnapshot?.prefixes.first?.cacheNamespace, "tenant-a")
        XCTAssertEqual(vm.adapters.first?.trafficShare, 0)
        XCTAssertEqual(vm.adapters.first?.state, "registered")
        XCTAssertNil(vm.lastError)
        XCTAssertEqual(vm.availability, "available")
    }

    func testOldServerKeepsModelOperationsUnsupported() async throws {
        setResponses([
            "/admin/api/operations": (404, "{}"),
            "/admin/api/adapters": (404, "{}"),
        ])
        let vm = ModelOperationsScreenVM(modelId: "m1", pollInterval: 60)
        await vm.load(client: client())
        XCTAssertNil(vm.lastGoodSnapshot)
        XCTAssertTrue(vm.adapters.isEmpty)
        XCTAssertEqual(vm.availability, "unsupported")
        XCTAssertEqual(vm.lastError, "HTTP 404")
    }

    func testTransientAdapterFailurePreservesLastGoodSnapshot() async throws {
        setResponses([
            "/admin/api/operations": (200, #"{"prefixes":[{"prefix_id":"p1","cache_namespace":"n1","role":"system"}]}"#),
            "/admin/api/adapters": (200, #"{"adapters":[{"adapter_id":"a1","adapter_path":"/adapter","base_model":"m1","traffic_share":0.0,"state":"active","registered_at":0.0}]}"#),
        ])
        let vm = ModelOperationsScreenVM(modelId: "m1", pollInterval: 60)
        await vm.load(client: client())
        setResponses([
            "/admin/api/operations": (200, #"{"prefixes":[{"prefix_id":"p1","cache_namespace":"n1","role":"system"}]}"#),
            "/admin/api/adapters": (503, "{}"),
        ])
        await vm.load(client: client())
        XCTAssertEqual(vm.adapters.first?.adapterId, "a1")
        XCTAssertEqual(vm.lastGoodSnapshot?.prefixes.first?.cacheNamespace, "n1")
        XCTAssertEqual(vm.availability, "stale")
        XCTAssertEqual(vm.lastError, "HTTP 503")
    }

    func testRetireAndReleaseChangeUIOnlyAfterServerSuccess() async throws {
        setResponses([
            "/admin/api/operations": (200, #"{"prefixes":[{"prefix_id":"p2","cache_namespace":"n2","role":"system"}]}"#),
            "/admin/api/adapters": (200, #"{"adapters":[{"adapter_id":"a2","adapter_path":"/adapter","base_model":"m1","traffic_share":0.0,"state":"active","registered_at":0.0}]}"#),
            "/admin/api/adapters/a2/retire": (200, #"{"adapter_id":"a2","adapter_path":"/adapter","base_model":"m1","traffic_share":0.0,"state":"retired","registered_at":0.0,"retired_at":1.0}"#),
            "/admin/api/prefix-cache/pins": (200, #"{"status":"released","prefix_id":"p2","engines":1}"#),
        ])
        let vm = ModelOperationsScreenVM(modelId: "m1", pollInterval: 60)
        await vm.load(client: client())
        let retired = await vm.retireAdapter(client: client(), id: "a2")
        XCTAssertTrue(retired)
        XCTAssertEqual(vm.adapters.first?.state, "retired")
        let released = await vm.releasePrefix(client: client(), prefix: vm.prefixes[0])
        XCTAssertTrue(released)
        XCTAssertTrue(vm.prefixes.isEmpty)
        let methods = await MainActor.run {
            Self.lock.lock()
            defer { Self.lock.unlock() }
            return Self.methods
        }
        XCTAssertTrue(methods.contains("POST /admin/api/adapters/a2/retire"))
        XCTAssertTrue(methods.contains("DELETE /admin/api/prefix-cache/pins"))
    }

    func testPollingCancellationStopsModelOperationsRequests() async throws {
        setResponses([
            "/admin/api/operations": (200, "{}"),
            "/admin/api/adapters": (200, #"{"adapters":[]}"#),
        ])
        let vm = ModelOperationsScreenVM(modelId: "m1", pollInterval: 0.01)
        let client = client()
        withExtendedLifetime(client) {
            vm.startPolling(client: client)
        }
        await Task.yield()
        let deadline = ContinuousClock.now + .seconds(2)
        while requestCount() < 4, ContinuousClock.now < deadline {
            try await Task.sleep(for: .milliseconds(10))
        }
        XCTAssertGreaterThanOrEqual(requestCount(), 4)
        vm.stopPolling()
        // Same drain-then-verify shape as testVisiblePollingStopsAfterDisappear
        // in OperationsScreenVMTests: requests already in flight when
        // stopPolling() lands legitimately complete afterwards, so a fixed
        // grace window races on a loaded runner (failed in the v0.10.101
        // DMG run). Drain until quiet, allow one second for stragglers,
        // then require the count to stay put.
        let drainDeadline = ContinuousClock.now + .seconds(5)
        var lastChange = ContinuousClock.now
        var last = requestCount()
        while ContinuousClock.now < drainDeadline {
            try await Task.sleep(for: .milliseconds(50))
            let now = requestCount()
            if now != last {
                last = now
                lastChange = ContinuousClock.now
            } else if ContinuousClock.now - lastChange > .milliseconds(300) {
                break
            }
        }
        try await Task.sleep(for: .seconds(1))
        XCTAssertFalse(vm.isPolling)
        let settled = requestCount()
        try await Task.sleep(for: .milliseconds(500))
        XCTAssertEqual(requestCount(), settled)
        XCTAssertFalse(vm.isPolling)
    }
}

private final class ModelOperationsTestProtocol: URLProtocol, @unchecked Sendable {
    override class func canInit(with request: URLRequest) -> Bool { true }

    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

    override nonisolated func startLoading() {
        let path = request.url?.path ?? ""
        ModelOperationsScreenVMTests.lock.lock()
        ModelOperationsScreenVMTests.requestCount += 1
        ModelOperationsScreenVMTests.methods.append("\(request.httpMethod ?? "GET") \(path)")
        let response = ModelOperationsScreenVMTests.responses[path] ?? (404, "{}")
        ModelOperationsScreenVMTests.lock.unlock()
        let http = HTTPURLResponse(
            url: request.url!,
            statusCode: response.status,
            httpVersion: nil,
            headerFields: ["Content-Type": "application/json"]
        )!
        client?.urlProtocol(self, didReceive: http, cacheStoragePolicy: .notAllowed)
        client?.urlProtocol(self, didLoad: Data(response.body.utf8))
        client?.urlProtocolDidFinishLoading(self)
    }

    override func stopLoading() {}
}
