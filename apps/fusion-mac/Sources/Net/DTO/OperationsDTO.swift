import Foundation

struct OperationsDTO: Decodable, Sendable {
    let leases: [MemoryLeaseDTO]
    let prefixes: [PrefixPinDTO]
    let zones: [CacheZoneDTO]
    let metrics: CacheMetricsDTO?
    let trainingActive: Int?
    let requests: [RequestEvidenceDTO]
    let availability: OperationsAvailabilityDTO?
    let routing: RoutingSnapshotDTO?
    let models: [ModelRuntimeDTO]

    enum CodingKeys: String, CodingKey {
        case leases
        case prefixes
        case zones
        case metrics
        case trainingActive
        case requests
        case availability
        case routing
        case models
    }

    init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        leases = try container.decodeIfPresent([MemoryLeaseDTO].self, forKey: .leases) ?? []
        prefixes = try container.decodeIfPresent([PrefixPinDTO].self, forKey: .prefixes) ?? []
        zones = try container.decodeIfPresent([CacheZoneDTO].self, forKey: .zones) ?? []
        metrics = try container.decodeIfPresent(CacheMetricsDTO.self, forKey: .metrics)
        trainingActive = try container.decodeIfPresent(Int.self, forKey: .trainingActive)
        requests = try container.decodeIfPresent([RequestEvidenceDTO].self, forKey: .requests) ?? []
        availability = try container.decodeIfPresent(
            OperationsAvailabilityDTO.self,
            forKey: .availability
        )
        routing = try container.decodeIfPresent(RoutingSnapshotDTO.self, forKey: .routing)
        models = try container.decodeIfPresent([ModelRuntimeDTO].self, forKey: .models) ?? []
    }

    func replacing(prefixes: [PrefixPinDTO]) -> OperationsDTO {
        OperationsDTO(
            leases: leases,
            prefixes: prefixes,
            zones: zones,
            metrics: metrics,
            trainingActive: trainingActive,
            requests: requests,
            availability: availability,
            routing: routing,
            models: models
        )
    }

    private init(
        leases: [MemoryLeaseDTO],
        prefixes: [PrefixPinDTO],
        zones: [CacheZoneDTO],
        metrics: CacheMetricsDTO?,
        trainingActive: Int?,
        requests: [RequestEvidenceDTO],
        availability: OperationsAvailabilityDTO?,
        routing: RoutingSnapshotDTO?,
        models: [ModelRuntimeDTO]
    ) {
        self.leases = leases
        self.prefixes = prefixes
        self.zones = zones
        self.metrics = metrics
        self.trainingActive = trainingActive
        self.requests = requests
        self.availability = availability
        self.routing = routing
        self.models = models
    }
}

struct RoutingSnapshotDTO: Decodable, Sendable {
    let pressureLevel: Int?
    let headroomBytes: Int64?
    let prefixCacheHitRatio: Double?
    let kvHotBlocksFree: Int?
    let kvColdTierBytes: Int64?
    let runningBatch: Int?
    let maxBatch: Int?
    let waitingQueueLen: Int?
    let queuedPromptTokens: Int?
    let holWaitP50Ms: Double?
    let holWaitP95Ms: Double?
}

struct ModelRuntimeDTO: Decodable, Identifiable, Sendable {
    let model: String
    let concurrencyLimit: Int?
    let activeRequests: Int?
    let waitingRequests: Int?
    let prefillTokensPerSecond: Double?
    let speculativeMethod: String?
    var id: String { model }
}

struct MemoryLimitsDTO: Decodable, Sendable {
    let totalRamBytes: Int64?
    let availableBytes: Int64?
    let iogpuWiredLimitBytes: Int64?
    let effectiveMetalCapBytes: Int64?
    let engineWiredLimitBytes: Int64?
    let fusionmlxWiredLimitRequestBytes: Int64?
    let wiredHeadroomBytes: Int64?
    let wiredHeadroomGib: Double?
}

struct MemoryLeaseDTO: Decodable, Identifiable, Sendable {
    let jobId: String
    let kind: String?
    let status: String?
    let requestedGb: Double?
    let reservedGb: Double?
    let owner: String?
    let directive: String?
    let acquiredAt: Double?
    let heartbeatAt: Double?
    let expiresAt: Double?
    let updatedAt: Double?
    var id: String { jobId }
}

struct PrefixPinDTO: Decodable, Identifiable, Sendable {
    let prefixId: String
    let cacheNamespace: String
    let role: String
    let blocks: Int?
    let tokens: Int?
    var id: String { "\(cacheNamespace)/\(role)/\(prefixId)" }
}

struct CacheZoneDTO: Decodable, Identifiable, Sendable {
    let model: String?
    let zoneId: String
    let quotaBytes: Int64?
    let usedBytes: Int64?
    let utilization: Double?
    var id: String { zoneId }
}

struct CacheMetricsDTO: Decodable, Sendable {
    let prefixCache: PrefixCacheMetricsDTO?
}

struct PrefixCacheMetricsDTO: Decodable, Sendable {
    let hits: Int?
    let misses: Int?
}

struct OperationsAvailabilityDTO: Decodable, Sendable {
    let prefixes: String?
    let leases: String?
    let metrics: String?
    let training: String?
    let requests: String?
    let routing: String?
}

struct RequestEvidenceDTO: Decodable, Identifiable, Sendable {
    let requestId: String
    let model: String?
    let cachedTokens: Int?
    let promptCacheHitTokens: Int?
    let promptCacheMissTokens: Int?
    let promptTokens: Int?
    let completionTokens: Int?
    let status: String?
    let aborted: Bool?
    let partial: Bool?
    let cacheNamespace: String?
    let timestamp: Double?
    let promptCacheHit: Bool?
    let prefixCacheHit: Bool?
    let cacheSource: String?
    let provenance: String?
    let promptTokensDetails: PromptTokensDetailsDTO?
    var id: String { requestId }
}

struct PromptTokensDetailsDTO: Decodable, Sendable {
    let cachedTokens: Int?
    let cacheSource: String?
}
