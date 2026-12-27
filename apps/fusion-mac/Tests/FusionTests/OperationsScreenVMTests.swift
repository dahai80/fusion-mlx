import XCTest
@testable import FusionMLX

@MainActor
final class OperationsScreenVMTests: XCTestCase {
    fileprivate nonisolated static let lock = NSLock()
    fileprivate nonisolated(unsafe) static var responses: [(status: Int, body: String)] = []
    fileprivate nonisolated(unsafe) static var requestCount = 0

    private nonisolated func setResponses(_ responses: [(status: Int, body: String)]) {
        Self.lock.lock()
        Self.responses = responses
        Self.requestCount = 0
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
        configuration.protocolClasses = [OperationsTestProtocol.self]
        return FusionClient(
            host: "127.0.0.1",
            port: 12435,
            apiKey: "test-only-key",
            sessionConfiguration: configuration
        )
    }

    fileprivate nonisolated static func nextResponse() -> (status: Int, body: String) {
        lock.lock()
        defer { lock.unlock() }
        requestCount += 1
        return responses.count > 1 ? responses.removeFirst() : responses[0]
    }

    override func tearDown() {
        setResponses([])
        super.tearDown()
    }

    func testClientUsesRealOperationsPathAndDecodesResponse() async throws {
        setResponses([(200, "{}")])
        _ = try await client().getOperations(limit: 24)
        let (path, query) = await MainActor.run {
            Self.lock.lock()
            defer { Self.lock.unlock() }
            return (OperationsTestProtocol.lastPath, OperationsTestProtocol.lastQuery)
        }
        XCTAssertEqual(path, "/admin/api/operations")
        XCTAssertEqual(query, "limit=24")
    }

    func testOperationsLoadInitialEmptyAndZeroValues() async throws {
        setResponses([
            (200, #"{"training_active":0,"routing":{"pressure_level":0,"queued_prompt_tokens":0,"running_batch":0},"models":[{"model":"m1","active_requests":0,"waiting_requests":0}]}"#),
        ])
        let vm = OperationsScreenVM(pollInterval: 60)
        XCTAssertTrue(vm.isLoading)
        XCTAssertNil(vm.lastGoodSnapshot)
        await vm.load(client: client())
        XCTAssertFalse(vm.isLoading)
        XCTAssertEqual(vm.lastGoodSnapshot?.trainingActive, 0)
        XCTAssertEqual(vm.routing?.pressureLevel, 0)
        XCTAssertEqual(vm.routing?.queuedPromptTokens, 0)
        XCTAssertEqual(vm.models.first?.activeRequests, 0)
        XCTAssertNil(vm.lastError)
        XCTAssertEqual(vm.availability, "available")
    }

    func testOperationsUnsupportedEndpointKeepsEmptyDataExplicit() async throws {
        setResponses([(404, #"{"detail":"not found"}"#)])
        let vm = OperationsScreenVM(pollInterval: 60)
        await vm.load(client: client())
        XCTAssertNil(vm.lastGoodSnapshot)
        XCTAssertEqual(vm.availability, "unsupported")
        XCTAssertEqual(vm.lastError, "HTTP 404")
        XCTAssertTrue(vm.requests.isEmpty)
        XCTAssertTrue(vm.models.isEmpty)
    }

    func testTransientErrorPreservesLastGoodSnapshot() async throws {
        setResponses([
            (200, #"{"training_active":2,"models":[{"model":"m1","active_requests":1}]}"#),
            (503, #"{"detail":"temporary"}"#),
        ])
        let vm = OperationsScreenVM(pollInterval: 60)
        await vm.load(client: client())
        await vm.load(client: client())
        XCTAssertEqual(vm.lastGoodSnapshot?.trainingActive, 2)
        XCTAssertEqual(vm.models.first?.activeRequests, 1)
        XCTAssertEqual(vm.availability, "stale")
        XCTAssertEqual(vm.lastError, "HTTP 503")
    }

    func testVisiblePollingStopsAfterDisappear() async throws {
        setResponses([(200, "{}")])
        let vm = OperationsScreenVM(pollInterval: 0.01)
        let client = client()
        withExtendedLifetime(client) {
            vm.startPolling(client: client)
        }
        await Task.yield()
        let deadline = ContinuousClock.now + .seconds(2)
        while requestCount() < 2, ContinuousClock.now < deadline {
            try await Task.sleep(for: .milliseconds(10))
        }
        XCTAssertGreaterThanOrEqual(requestCount(), 2)
        vm.stopPolling()
        // A request already in flight when stopPolling() lands legitimately
        // completes afterwards, so a fixed grace window races on a loaded
        // runner (failed with 3 != 2 in the v0.10.101 DMG run). Drain first:
        // wait up to 5s for the count to go quiet, then one full second for
        // any in-flight straggler, then require the count to stay put.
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

private final class OperationsTestProtocol: URLProtocol, @unchecked Sendable {
    fileprivate nonisolated(unsafe) static var lastPath: String?
    fileprivate nonisolated(unsafe) static var lastQuery: String?

    override class func canInit(with request: URLRequest) -> Bool { true }

    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

    override nonisolated func startLoading() {
        OperationsScreenVMTests.lock.lock()
        OperationsTestProtocol.lastPath = request.url?.path
        OperationsTestProtocol.lastQuery = request.url?.query
        OperationsScreenVMTests.lock.unlock()
        let response = OperationsScreenVMTests.nextResponse()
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
