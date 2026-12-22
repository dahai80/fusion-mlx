import Foundation

struct HotAdapterListResponse: Decodable, Sendable {
    let adapters: [HotAdapterDTO]
}

struct HotAdapterDTO: Decodable, Identifiable, Sendable {
    let adapterId: String
    let adapterPath: String
    let baseModel: String
    let trafficShare: Double
    let state: String
    let registeredAt: Double
    let activatedAt: Double?
    let retiredAt: Double?
    var id: String { adapterId }
}

struct RegisterHotAdapterRequest: Codable, Sendable {
    let adapterId: String
    let adapterPath: String
    let baseModel: String
}

struct ActivateHotAdapterRequest: Codable, Sendable {
    let trafficShare: Double
    let leaseId: String?
    let fencingToken: Int64?

    init(trafficShare: Double, leaseId: String? = nil, fencingToken: Int64? = nil) {
        self.trafficShare = trafficShare
        self.leaseId = leaseId
        self.fencingToken = fencingToken
    }
}

struct AdapterLeaseRequest: Codable, Sendable {
    let leaseId: String?
    let fencingToken: Int64?

    init(leaseId: String? = nil, fencingToken: Int64? = nil) {
        self.leaseId = leaseId
        self.fencingToken = fencingToken
    }
}

struct ReleasePrefixPinRequest: Codable, Sendable {
    let prefixId: String
    let cacheNamespace: String
    let role: String
    let leaseId: String?
    let fencingToken: Int64?

    init(
        prefixId: String,
        cacheNamespace: String = "default",
        role: String = "system",
        leaseId: String? = nil,
        fencingToken: Int64? = nil
    ) {
        self.prefixId = prefixId
        self.cacheNamespace = cacheNamespace
        self.role = role
        self.leaseId = leaseId
        self.fencingToken = fencingToken
    }
}

struct ReleasePrefixPinResponse: Decodable, Sendable {
    let status: String
    let prefixId: String
    let engines: Int
}
