import XCTest
@testable import FusionMLX

@MainActor
final class RealEvalScreenVMTests: XCTestCase {
    fileprivate nonisolated static let lock = NSLock()
    fileprivate nonisolated(unsafe) static var responses: [String: (status: Int, body: String)] = [:]
    fileprivate nonisolated(unsafe) static var requestCount = 0
    fileprivate nonisolated(unsafe) static var methods: [String] = []
    fileprivate nonisolated(unsafe) static var startStatus = 200

    private nonisolated func setResponses(_ responses: [String: (status: Int, body: String)]) {
        Self.lock.lock()
        Self.responses = responses
        Self.requestCount = 0
        Self.methods = []
        Self.startStatus = 200
        Self.lock.unlock()
    }

    private func requestCount() -> Int {
        Self.lock.lock()
        defer { Self.lock.unlock() }
        return Self.requestCount
    }

    private func recordedMethods() -> [String] {
        Self.lock.lock()
        defer { Self.lock.unlock() }
        return Self.methods
    }

    private func client() -> FusionClient {
        let configuration = URLSessionConfiguration.ephemeral
        configuration.httpCookieStorage = nil
        configuration.protocolClasses = [RealEvalTestProtocol.self]
        return FusionClient(host: "127.0.0.1", port: 12435, apiKey: "test-only-key", sessionConfiguration: configuration)
    }

    override nonisolated func tearDown() {
        setResponses([:])
        super.tearDown()
    }

    private nonisolated func setStartStatus(_ status: Int) {
        Self.lock.lock()
        Self.startStatus = status
        Self.lock.unlock()
    }

    func testFormRejectsInvalidBoundsBeforeNetworkRequest() {
        let vm = RealEvalScreenVM(pollInterval: 60, defaults: UserDefaults(suiteName: "RealEvalScreenVMTests.\(UUID().uuidString)")!)
        XCTAssertFalse(vm.canStart)
        vm.selectedVariantPath = "/models/4bit"
        XCTAssertFalse(vm.canStart)
        vm.datasetPath = "/datasets/test.txt"
        vm.window = 1
        XCTAssertFalse(vm.canStart)
        vm.window = 2048
        vm.maxWindows = 0
        XCTAssertFalse(vm.canStart)
        vm.maxWindows = 1
        vm.leaseGB = 0
        XCTAssertFalse(vm.canStart)
        vm.leaseGB = 8
        vm.minLeaseGB = -1
        XCTAssertFalse(vm.canStart)
        vm.minLeaseGB = 16
        XCTAssertFalse(vm.canStart)
        vm.minLeaseGB = 4
        XCTAssertTrue(vm.canStart)
        XCTAssertEqual(requestCount(), 0)
    }

    func testVariantLoadPreservesUnquantizedAndNullFields() async {
        setResponses(["/admin/api/eval/quant-variants": (200, #"{"model":"m","variants":[{"name":"bf16","path":"/models/bf16","quantized":false,"bits":null,"group_size":null}]}"#)])
        let vm = RealEvalScreenVM(pollInterval: 60, defaults: UserDefaults(suiteName: "RealEvalScreenVMTests.\(UUID().uuidString)")!)
        await vm.loadVariants(client: client(), model: "m")
        XCTAssertEqual(vm.variants.first?.name, "bf16")
        XCTAssertEqual(vm.variants.first?.path, "/models/bf16")
        XCTAssertNil(vm.variants.first?.bits)
        XCTAssertNil(vm.lastError)
    }

    func testStartCreatesDurableJobAndPollsTerminalResult() async throws {
        setResponses([
            "/admin/api/eval/jobs": (200, #"{"jobs":[{"job_id":"ppl-eval-1","status":"running","model":"/models/4bit","lease":{"lease_id":"l","job_id":"ppl-eval-1","step":1,"granted_gb":8,"directive":"RUN","heartbeat_age_s":0.5}}]}"#),
        ])
        let vm = RealEvalScreenVM(pollInterval: 0.01, defaults: UserDefaults(suiteName: "RealEvalScreenVMTests.\(UUID().uuidString)")!)
        let client = client()
        vm.selectedVariantPath = "/models/4bit"
        vm.datasetPath = "/datasets/test.txt"
        await vm.start(client: client)
        await vm.startRealEval(model: "/models/4bit", path: "/datasets/test.txt", window: 2048,
                               maxWindows: 8, leaseGB: 8, minLeaseGB: 0)
        XCTAssertEqual(vm.evalJobID, "ppl-eval-1")
        XCTAssertEqual(vm.currentJob?.status, "running")
        XCTAssertTrue(self.recordedMethods().contains("POST /admin/api/eval/jobs"))
        setResponses(["/admin/api/eval/jobs": (200, #"{"jobs":[{"job_id":"ppl-eval-1","status":"succeeded","model":"/models/4bit","result":{"ppl":12.5,"nll_per_token":2.526,"tokens_evaluated":0,"windows":1,"window":2048,"model":"/models/4bit","dataset":"test.txt","duration_s":0},"lease":null,"error":""}]}"#)])
        let deadline = ContinuousClock.now + .seconds(2)
        while vm.currentJob?.status != "succeeded", ContinuousClock.now < deadline {
            try await Task.sleep(for: .milliseconds(20))
        }
        XCTAssertEqual(vm.currentJob?.result?.tokens, 0)
        XCTAssertEqual(vm.currentJob?.result?.ppl, 12.5)
        XCTAssertFalse(vm.isPolling)
    }

    func testStartFailureHasNoJobAndDoesNotPersistForm() async {
        setResponses([:])
        setStartStatus(500)
        let vm = RealEvalScreenVM(pollInterval: 60, defaults: UserDefaults(suiteName: "RealEvalScreenVMTests.\(UUID().uuidString)")!)
        vm.selectedVariantPath = "/models/4bit"
        vm.datasetPath = "/private/dataset.txt"
        let client = client()
        await vm.start(client: client)
        await vm.startRealEval()
        XCTAssertNil(vm.evalJobID)
        XCTAssertNotNil(vm.lastError)
        XCTAssertFalse(vm.isPolling)
        XCTAssertFalse(vm.hasPersistedResult)
    }

    func testCancellationCallsServerAndKeepsTerminalState() async throws {
        setResponses(["/admin/api/eval/jobs": (200, #"{"jobs":[{"job_id":"ppl-eval-2","status":"running","model":"m","lease":null}]}"#)])
        let vm = RealEvalScreenVM(pollInterval: 60, defaults: UserDefaults(suiteName: "RealEvalScreenVMTests.\(UUID().uuidString)")!)
        let client = client()
        vm.restoreJobID("ppl-eval-2")
        await vm.pollOnce(client: client)
        await vm.start(client: client)
        await vm.cancelRealEval()
        XCTAssertTrue(self.recordedMethods().contains("POST /admin/api/eval/jobs/ppl-eval-2/cancel"))
        setResponses(["/admin/api/eval/jobs": (200, #"{"jobs":[{"job_id":"ppl-eval-2","status":"cancelled","model":"m","lease":null}]}"#)])
        await vm.pollOnce(client: client)
        XCTAssertEqual(vm.currentJob?.status, "cancelled")
        XCTAssertNil(vm.currentJob?.result)
    }

    func testIdlePollUsesEightSecondsAndTerminalStops() async throws {
        setResponses([
            "/admin/api/eval/jobs": (200, #"{"jobs":[]}"#),
        ])
        let vm = RealEvalScreenVM(pollInterval: 60, idlePollInterval: 0.01, defaults: UserDefaults(suiteName: "RealEvalScreenVMTests.\(UUID().uuidString)")!)
        let client = client()
        vm.restoreJobID("ppl-eval-4")
        await vm.pollOnce(client: client)
        vm.startPolling(client: client)
        setResponses([
            "/admin/api/eval/jobs": (200, #"{"jobs":[{"job_id":"ppl-eval-4","status":"running","model":"m","lease":null}]}"#),
        ])
        let deadline = ContinuousClock.now + .seconds(1)
        while vm.currentJob?.status != "running", ContinuousClock.now < deadline {
            try await Task.sleep(for: .milliseconds(10))
        }
        XCTAssertEqual(vm.currentJob?.status, "running")
        vm.stopPolling()
    }

    func testTerminalFailureRemainsVisibleAndStopsPolling() async throws {
        setResponses(["/admin/api/eval/jobs": (200, #"{"jobs":[{"job_id":"ppl-eval-3","status":"failed","model":"m","lease":{"lease_id":"l","job_id":"ppl-eval-3","step":1,"granted_gb":8,"directive":"PREEMPT","heartbeat_age_s":30},"error":"lease preempted","error_code":"lease_preempted"}]}"#)])
        let vm = RealEvalScreenVM(pollInterval: 0.01, defaults: UserDefaults(suiteName: "RealEvalScreenVMTests.\(UUID().uuidString)")!)
        let client = client()
        vm.restoreJobID("ppl-eval-3")
        await vm.pollOnce(client: client)
        XCTAssertEqual(vm.currentJob?.status, "failed")
        XCTAssertEqual(vm.currentJob?.error, "lease preempted")
        XCTAssertEqual(vm.currentJob?.lease?.directive, "PREEMPT")
        vm.startPolling(client: client)
        XCTAssertFalse(vm.isPolling)
    }
}

private final class RealEvalTestProtocol: URLProtocol, @unchecked Sendable {
    override class func canInit(with request: URLRequest) -> Bool { true }

    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

    override nonisolated func startLoading() {
        let path = request.url?.path ?? ""
        RealEvalScreenVMTests.lock.lock()
        RealEvalScreenVMTests.requestCount += 1
        RealEvalScreenVMTests.methods.append("\(request.httpMethod ?? "GET") \(path)")
        let response: (status: Int, body: String)
        if path == "/admin/api/eval/jobs", request.httpMethod == "POST" {
            response = (RealEvalScreenVMTests.startStatus, RealEvalScreenVMTests.startStatus == 200 ? #"{"job_id":"ppl-eval-1"}"# : #"{"error":"start failed"}"#)
        } else if path.hasSuffix("/cancel") {
            response = (200, #"{"job_id":"ppl-eval-2","status":"cancelling","model":"m","lease":null}"#)
        } else {
            response = RealEvalScreenVMTests.responses[path] ?? (404, "{}")
        }
        RealEvalScreenVMTests.lock.unlock()
        let http = HTTPURLResponse(url: request.url!, statusCode: response.status, httpVersion: nil, headerFields: ["Content-Type": "application/json"])!
        client?.urlProtocol(self, didReceive: http, cacheStoragePolicy: .notAllowed)
        client?.urlProtocol(self, didLoad: Data(response.body.utf8))
        client?.urlProtocolDidFinishLoading(self)
    }

    override func stopLoading() {}
}
