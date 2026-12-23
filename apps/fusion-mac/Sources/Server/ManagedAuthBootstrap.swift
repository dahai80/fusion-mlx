import Foundation

struct ManagedAuthBootstrap {
    static let filename = "bootstrap-auth.json"
    static let environmentKey = "FUSION_MLX_BOOTSTRAP_AUTH_FILE"

    static func prepare(basePath: URL, configuredKey: String?) throws -> String {
        if let configuredKey, !configuredKey.isEmpty {
            let bootstrap = basePath.appendingPathComponent(filename)
            if FileManager.default.fileExists(atPath: bootstrap.path) {
                try FileManager.default.removeItem(at: bootstrap)
                NSLog("FusionMLX: removed stale managed auth bootstrap at %@", bootstrap.path)
            }
            return configuredKey
        }
        let key = APIKeyGenerator.random()
        var config = (try? AppConfig.readSettings(basePath: basePath.path)).map {
            AppConfig(
                bindAddress: $0.bindAddress ?? "127.0.0.1",
                port: $0.port ?? 11435,
                autoStartOnLaunch: $0.autoStartOnLaunch ?? true,
                apiKey: key,
                basePath: basePath.path,
                modelDir: $0.modelDir ?? AppConfig.defaultModelDir(forBasePath: basePath.path),
                modelDirs: $0.modelDirs,
                hfEndpoint: $0.hfEndpoint ?? ""
            )
        } ?? AppConfig.default
        config.basePath = basePath.path
        config.apiKey = key
        try config.save()
        let url = basePath.appendingPathComponent(filename)
        try FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: basePath.path)
        let data = try JSONSerialization.data(withJSONObject: ["api_key": key])
        try data.write(to: url, options: [.atomic])
        try FileManager.default.setAttributes([.posixPermissions: 0o600], ofItemAtPath: url.path)
        NSLog("FusionMLX: prepared owner-only managed auth bootstrap at %@", url.path)
        return key
    }
}
