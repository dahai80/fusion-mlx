import Foundation
import WebKit

struct CanvasGraphSummary: Decodable, Identifiable, Sendable {
    let id: String
    let name: String
    let description: String
    let nodeCount: Int
    let edgeCount: Int
    let updatedAt: Double

    enum CodingKeys: String, CodingKey {
        case id, name, description, nodeCount, edgeCount, updatedAt
    }

    init(from decoder: Decoder) throws {
        let values = try decoder.container(keyedBy: CodingKeys.self)
        id = try values.decode(String.self, forKey: .id)
        name = try values.decodeIfPresent(String.self, forKey: .name) ?? "Untitled"
        description = try values.decodeIfPresent(String.self, forKey: .description) ?? ""
        nodeCount = try values.decodeIfPresent(Int.self, forKey: .nodeCount) ?? 0
        edgeCount = try values.decodeIfPresent(Int.self, forKey: .edgeCount) ?? 0
        updatedAt = try values.decodeIfPresent(Double.self, forKey: .updatedAt) ?? 0
    }

    init(id: String, name: String, description: String, nodeCount: Int, edgeCount: Int, updatedAt: Double) {
        self.id = id
        self.name = name
        self.description = description
        self.nodeCount = nodeCount
        self.edgeCount = edgeCount
        self.updatedAt = updatedAt
    }
}

struct CanvasGraphMutationResponse: Decodable, Sendable {
    let id: String
    let status: String
}

enum CanvasBridgeError: Error, LocalizedError, Equatable {
    case functionFailed(String)

    var errorDescription: String? {
        switch self {
        case .functionFailed(let message): message
        }
    }
}

@MainActor
protocol CanvasBridge: AnyObject {
    func graphData() async throws -> [String: Any]
    func loadGraph(_ graph: [String: Any]) async throws
}

@MainActor
final class WebKitCanvasBridge: NSObject, CanvasBridge {
    private weak var webView: WKWebView?

    init(webView: WKWebView) {
        self.webView = webView
    }

    func graphData() async throws -> [String: Any] {
        let value = try await evaluate("getGraphData()")
        guard let graph = value as? [String: Any] else {
            throw CanvasBridgeError.functionFailed("Canvas returned invalid graph data.")
        }
        return graph
    }

    func loadGraph(_ graph: [String: Any]) async throws {
        let data = try JSONSerialization.data(withJSONObject: graph, options: [.sortedKeys])
        guard let json = String(data: data, encoding: .utf8) else {
            throw CanvasBridgeError.functionFailed("Canvas graph is not valid JSON.")
        }
        _ = try await evaluate("loadGraphData(\(json))")
    }

    private func evaluate(_ script: String) async throws -> Any? {
        guard let webView else {
            throw CanvasBridgeError.functionFailed("Canvas is not ready. Reload and try again.")
        }
        do {
            return try await webView.evaluateJavaScript(script)
        } catch {
            NSLog("FusionMLX: canvas JavaScript bridge failed: %@", error.localizedDescription)
            throw CanvasBridgeError.functionFailed("Canvas bridge failed: \(error.localizedDescription)")
        }
    }
}

@MainActor
@Observable
final class AgentCanvasScreenVM {
    var graphs: [CanvasGraphSummary] = []
    var isLoading = false
    var isMutating = false
    var lastError: String?
    var statusMessage = ""
    var selectedGraphID: String?
    var loadRevision = 0

    var isEmpty: Bool { graphs.isEmpty && !isLoading }

    func canvasURL(client: FusionClient) -> URL {
        var components = URLComponents()
        components.scheme = "http"
        components.host = client.host
        components.port = client.port
        components.path = "/admin/canvas"
        guard let url = components.url else {
            NSLog("FusionMLX: configured canvas endpoint is invalid")
            return URL(string: "about:blank")!
        }
        return url
    }

    func loadGraphs(client: FusionClient) async {
        isLoading = true
        defer { isLoading = false }
        do {
            graphs = try await client.listCanvasGraphs()
            if let selectedGraphID, !graphs.contains(where: { $0.id == selectedGraphID }) {
                self.selectedGraphID = nil
            }
            lastError = nil
        } catch {
            lastError = error.fusionDescription
            NSLog("FusionMLX: canvas graph list failed: %@", lastError ?? "unknown")
        }
    }

    func saveCurrentGraph(client: FusionClient, bridge: CanvasBridge) async {
        isMutating = true
        defer { isMutating = false }
        do {
            let graph = try await bridge.graphData()
            let nodes = graph["nodes"] as? [String: Any] ?? [:]
            guard !nodes.isEmpty else {
                throw CanvasBridgeError.functionFailed("Add a node before saving the graph.")
            }
            let data = try JSONSerialization.data(withJSONObject: graph, options: [.sortedKeys])
            let response = try await client.saveCanvasGraph(data: data)
            statusMessage = "Saved graph \(response.id)."
            selectedGraphID = response.id
            await refreshAfterMutation(client: client)
        } catch {
            lastError = error.fusionDescription
            statusMessage = ""
            NSLog("FusionMLX: canvas graph save failed: %@", lastError ?? "unknown")
        }
    }

    func loadSelectedGraph(client: FusionClient, bridge: CanvasBridge) async {
        guard let selectedGraphID, !selectedGraphID.isEmpty else {
            lastError = "Select a saved graph to load."
            return
        }
        isMutating = true
        defer { isMutating = false }
        do {
            let data = try await client.loadCanvasGraph(id: selectedGraphID)
            guard let graph = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
                throw CanvasBridgeError.functionFailed("Server returned invalid graph data.")
            }
            try await bridge.loadGraph(graph)
            lastError = nil
            statusMessage = "Loaded graph \(selectedGraphID)."
        } catch {
            lastError = error.fusionDescription
            statusMessage = ""
            NSLog("FusionMLX: canvas graph load failed: %@", lastError ?? "unknown")
        }
    }

    private func refreshAfterMutation(client: FusionClient) async {
        do {
            graphs = try await client.listCanvasGraphs()
            lastError = nil
        } catch {
            lastError = error.fusionDescription
        }
    }
}
