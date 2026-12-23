import XCTest
import WebKit
@testable import FusionMLX

@MainActor
final class AgentCanvasScreenVMTests: XCTestCase {
    func testCanvasURLUsesConfiguredNonDefaultEndpoint() throws {
        let vm = AgentCanvasScreenVM()
        let configuration = URLSessionConfiguration.ephemeral
        configuration.httpCookieStorage = nil
        let client = FusionClient(host: "127.0.0.2", port: 12435, apiKey: "test-only-key", sessionConfiguration: configuration)
        XCTAssertEqual(vm.canvasURL(client: client).absoluteString, "http://127.0.0.2:12435/admin/canvas")
        XCTAssertNil(vm.canvasURL(client: client).query)
    }

    func testCanvasWebConfigurationUsesSharedPersistentSession() {
        let configuration = AgentCanvasWebView.makeConfiguration()
        XCTAssertTrue(configuration.websiteDataStore === WKWebsiteDataStore.default())
    }

    func testGraphListSupportsEmptyState() async {
        let vm = AgentCanvasScreenVM()
        let client = canvasClient(responses: [
            "/admin/api/canvas/graphs": (200, "[]"),
        ])
        await vm.loadGraphs(client: client)
        XCTAssertTrue(vm.graphs.isEmpty)
        XCTAssertTrue(vm.isEmpty)
        XCTAssertNil(vm.lastError)
    }

    func testSaveUsesActualGraphBridgeAndSurfacesBridgeError() async {
        let vm = AgentCanvasScreenVM()
        let bridge = StubCanvasBridge(result: .failure(CanvasBridgeError.functionFailed("getGraphData is unavailable")))
        await vm.saveCurrentGraph(client: canvasClient(), bridge: bridge)
        XCTAssertEqual(vm.lastError, "getGraphData is unavailable")
        XCTAssertTrue(vm.statusMessage.isEmpty)
    }

    func testSaveUsesActualGraphDataAndReloadsList() async {
        let vm = AgentCanvasScreenVM()
        let client = canvasClient(responses: [
            "POST /admin/api/canvas/graphs": (200, #"{"id":"graph-1","status":"saved"}"#),
            "GET /admin/api/canvas/graphs": (200, #"[{"id":"graph-1","name":"Native graph","node_count":1,"edge_count":0,"updated_at":1}]"#),
        ])
        let graph: [String: Any] = [
            "id": "canvas-native-test",
            "name": "Native graph",
            "nodes": ["node_1": ["type": "start", "label": "Start", "x": 100, "y": 100]],
            "edges": [],
            "start_node_id": "node_1",
        ]
        let bridge = StubCanvasBridge(result: .success(graph))
        await vm.saveCurrentGraph(client: client, bridge: bridge)
        XCTAssertNil(vm.lastError)
        XCTAssertEqual(vm.graphs.first?.id, "graph-1")
        XCTAssertEqual(vm.selectedGraphID, "graph-1")
        XCTAssertEqual(bridge.functionNames, ["getGraphData"])
    }

    func testLoadInvokesActualCanvasRenderer() async {
        let vm = AgentCanvasScreenVM()
        let graph: [String: Any] = [
            "id": "graph-1",
            "name": "Native graph",
            "nodes": ["node_1": ["type": "start", "label": "Start"]],
            "edges": [],
            "start_node_id": "node_1",
        ]
        let data = try! JSONSerialization.data(withJSONObject: graph)
        let client = canvasClient(responses: [
            "GET /admin/api/canvas/graphs/graph-1": (200, String(data: data, encoding: .utf8)!),
        ])
        vm.graphs = [CanvasGraphSummary(id: "graph-1", name: "Native graph", description: "", nodeCount: 1, edgeCount: 0, updatedAt: 1)]
        vm.selectedGraphID = "graph-1"
        let bridge = StubCanvasBridge(result: .success(graph))
        await vm.loadSelectedGraph(client: client, bridge: bridge)
        XCTAssertNil(vm.lastError)
        XCTAssertEqual(bridge.functionNames, ["loadGraphData"])
        XCTAssertEqual(bridge.arguments.first?["id"] as? String, "graph-1")
    }

    func testLoadRequiresSelectionAndShowsEmptyState() async {
        let vm = AgentCanvasScreenVM()
        await vm.loadSelectedGraph(client: canvasClient(), bridge: StubCanvasBridge(result: .success([:])))
        XCTAssertEqual(vm.lastError, "Select a saved graph to load.")
    }

    private func canvasClient(responses: [String: (status: Int, body: String)] = [:]) -> FusionClient {
        CanvasTestProtocol.responses = responses
        CanvasTestProtocol.requests = []
        let configuration = URLSessionConfiguration.ephemeral
        configuration.httpCookieStorage = nil
        configuration.protocolClasses = [CanvasTestProtocol.self]
        return FusionClient(host: "127.0.0.1", port: 12435, apiKey: "test-only-key", sessionConfiguration: configuration)
    }
}

private final class StubCanvasBridge: CanvasBridge {
    let result: Result<[String: Any], Error>
    private(set) var functionNames: [String] = []
    private(set) var arguments: [[String: Any]] = []

    init(result: Result<[String: Any], Error>) {
        self.result = result
    }

    func graphData() async throws -> [String: Any] {
        functionNames.append("getGraphData")
        return try result.get()
    }

    func loadGraph(_ graph: [String: Any]) async throws {
        functionNames.append("loadGraphData")
        arguments.append(graph)
    }
}

private final class CanvasTestProtocol: URLProtocol, @unchecked Sendable {
    nonisolated(unsafe) static var responses: [String: (status: Int, body: String)] = [:]
    nonisolated(unsafe) static var requests: [String] = []

    override class func canInit(with request: URLRequest) -> Bool { true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

    override func startLoading() {
        let path = request.url?.path ?? ""
        Self.requests.append("\(request.httpMethod ?? "GET") \(path)")
        let key = "\(request.httpMethod ?? "GET") \(path)"
        let response = Self.responses[key] ?? Self.responses[path] ?? (404, #"{"detail":"not found"}"#)
        let http = HTTPURLResponse(url: request.url!, statusCode: response.status, httpVersion: nil, headerFields: ["Content-Type": "application/json"])!
        client?.urlProtocol(self, didReceive: http, cacheStoragePolicy: .notAllowed)
        client?.urlProtocol(self, didLoad: Data(response.body.utf8))
        client?.urlProtocolDidFinishLoading(self)
    }

    override func stopLoading() {}
}
