import Foundation

struct OperationsDTO: Decodable, Sendable {
    let leases: [MemoryLeaseDTO]
    let prefixes: [PrefixPinDTO]
    let zones: [CacheZoneDTO]
    let metrics: CacheMetricsDTO?
    let trainingActive: Int?
    let requests: [RequestEvidenceDTO]
    let availability: OperationsAvailabilityDTO?

    enum CodingKeys: String, CodingKey {
        case leases
        case prefixes
        case zones
        case metrics
        case trainingActive
        case requests
        case availability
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
    }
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
