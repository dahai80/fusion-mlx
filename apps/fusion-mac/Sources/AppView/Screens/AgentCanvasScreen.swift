import SwiftUI
import WebKit

struct AgentCanvasScreen: View {
    @Environment(AppServices.self) private var services
    @Bindable var vm: AgentCanvasScreenVM
    @State private var bridge: WebKitCanvasBridge?
    @State private var showLoadPicker = false

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            ScreenHeader(
                eyebrow: String(localized: "canvas.header.eyebrow", defaultValue: "Agent Canvas", bundle: .l10n),
                title: String(localized: "canvas.header.title", defaultValue: "Build and run agent graphs", bundle: .l10n),
                subtitle: String(localized: "canvas.header.subtitle", defaultValue: "Drag nodes, connect tools and models, then save or run the graph on your configured FusionMLX server.", bundle: .l10n)
            )
            HStack(spacing: 12) {
                Button {
                    guard let bridge else { return }
                    Task { await vm.saveCurrentGraph(client: services.client, bridge: bridge) }
                } label: {
                    Label("Save graph", systemImage: "square.and.arrow.down")
                }
                .buttonStyle(.fusion(.primary, size: .small))
                .disabled(vm.isMutating || bridge == nil || vm.isLoading)

                Button {
                    showLoadPicker.toggle()
                    if showLoadPicker {
                        Task { await vm.loadGraphs(client: services.client) }
                    }
                } label: {
                    Label("Load graph", systemImage: "folder")
                }
                .buttonStyle(.fusion(.normal, size: .small))
                .disabled(vm.isMutating)

                Button {
                    vm.loadRevision += 1
                    bridge = nil
                    Task { await vm.loadGraphs(client: services.client) }
                } label: {
                    Label("Reload", systemImage: "arrow.clockwise")
                }
                .buttonStyle(.fusion(.normal, size: .small))
                .disabled(vm.isMutating)

                if vm.isMutating { ProgressView().controlSize(.small) }
                Spacer()
                Text(vm.isEmpty ? "No saved graphs" : "\(vm.graphs.count) saved graphs")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
            if showLoadPicker {
                HStack(spacing: 12) {
                    Picker("Saved graphs", selection: $vm.selectedGraphID) {
                        Text("Select a graph").tag(String?.none)
                        ForEach(vm.graphs) { graph in
                            Text("\(graph.name) · \(graph.nodeCount) nodes").tag(String?.some(graph.id))
                        }
                    }
                    .labelsHidden()
                    .frame(maxWidth: 420)
                    Button("Open selected graph") {
                        guard let bridge else { return }
                        Task { await vm.loadSelectedGraph(client: services.client, bridge: bridge) }
                    }
                    .buttonStyle(.fusion(.primary, size: .small))
                    .disabled(vm.selectedGraphID == nil || bridge == nil || vm.isMutating)
                    if vm.isEmpty {
                        Text("Save a graph in the canvas first.")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                }
                .padding(12)
                .background(.quaternary.opacity(0.2), in: RoundedRectangle(cornerRadius: 12))
            }
            if let error = vm.lastError {
                Label(error, systemImage: "exclamationmark.triangle.fill")
                    .font(.callout)
                    .foregroundStyle(.orange)
                    .textSelection(.enabled)
            } else if !vm.statusMessage.isEmpty {
                Label(vm.statusMessage, systemImage: "checkmark.circle.fill")
                    .font(.callout)
                    .foregroundStyle(.green)
            }
            ZStack {
                RoundedRectangle(cornerRadius: 16)
                    .fill(.background)
                    .overlay(RoundedRectangle(cornerRadius: 16).stroke(.quaternary, lineWidth: 1))
                AgentCanvasWebView(
                    url: vm.canvasURL(client: services.client),
                    loadRevision: vm.loadRevision,
                    isLoading: $vm.isLoading,
                    lastError: $vm.lastError,
                    bridge: $bridge
                )
                .clipShape(RoundedRectangle(cornerRadius: 16))
                if vm.isLoading {
                    VStack(spacing: 12) {
                        ProgressView()
                        Text("Loading Agent Canvas…")
                            .font(.callout)
                    }
                    .padding(24)
                    .background(.regularMaterial, in: RoundedRectangle(cornerRadius: 16))
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            Text("Use the canvas toolbar to add nodes, connect edges, run and export. Native Save and Load use the same graph and authenticated session.")
                .font(.caption)
                .foregroundStyle(.secondary)
        }
        .padding(24)
        .task(id: vm.loadRevision) {
            await vm.loadGraphs(client: services.client)
        }
    }
}

struct AgentCanvasWebView: NSViewRepresentable {
    let url: URL
    let loadRevision: Int
    @Binding var isLoading: Bool
    @Binding var lastError: String?
    @Binding var bridge: WebKitCanvasBridge?

    static func makeConfiguration() -> WKWebViewConfiguration {
        let configuration = WKWebViewConfiguration()
        configuration.websiteDataStore = .default()
        return configuration
    }

    func makeCoordinator() -> Coordinator {
        Coordinator(parent: self)
    }

    func makeNSView(context: Context) -> WKWebView {
        let webView = WKWebView(frame: .zero, configuration: Self.makeConfiguration())
        webView.navigationDelegate = context.coordinator
        webView.allowsMagnification = true
        webView.setValue(false, forKey: "drawsBackground")
        bridge = WebKitCanvasBridge(webView: webView)
        webView.load(URLRequest(url: url))
        return webView
    }

    func updateNSView(_ webView: WKWebView, context: Context) {
        context.coordinator.parent = self
        if context.coordinator.lastRevision != loadRevision || context.coordinator.lastURL != url {
            context.coordinator.lastRevision = loadRevision
            context.coordinator.lastURL = url
            bridge = WebKitCanvasBridge(webView: webView)
            webView.load(URLRequest(url: url))
        }
    }

    @MainActor
    final class Coordinator: NSObject, WKNavigationDelegate {
        var parent: AgentCanvasWebView
        var lastRevision: Int
        var lastURL: URL?

        init(parent: AgentCanvasWebView) {
            self.parent = parent
            lastRevision = parent.loadRevision
            lastURL = parent.url
        }

        func webView(_ webView: WKWebView, didStartProvisionalNavigation navigation: WKNavigation!) {
            parent.isLoading = true
        }

        func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
            parent.isLoading = false
            parent.lastError = nil
            NSLog("FusionMLX: Agent Canvas loaded")
        }

        func webView(_ webView: WKWebView, didFail navigation: WKNavigation!, withError error: Error) {
            fail(error)
        }

        func webView(_ webView: WKWebView, didFailProvisionalNavigation navigation: WKNavigation!, withError error: Error) {
            fail(error)
        }

        func webView(_ webView: WKWebView, decidePolicyFor navigationResponse: WKNavigationResponse) async -> WKNavigationResponsePolicy {
            if let response = navigationResponse.response as? HTTPURLResponse, response.statusCode >= 400 {
                parent.isLoading = false
                parent.lastError = "Canvas server returned HTTP \(response.statusCode). Check Server and Security settings."
                return .cancel
            }
            return .allow
        }

        private func fail(_ error: Error) {
            parent.isLoading = false
            parent.lastError = "Canvas failed to load: \(error.localizedDescription)"
            NSLog("FusionMLX: Agent Canvas navigation failed: %@", error.localizedDescription)
        }
    }
}
