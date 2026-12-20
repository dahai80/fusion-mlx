import Foundation

struct EvalJobListResponse: Decodable, Sendable {
    let jobs: [EvalJobDTO]
}

struct EvalJobDTO: Decodable, Identifiable, Sendable {
    let jobId: String
    let status: String
    let model: String
    let request: EvalJobRequest?
    let result: EvalResultDTO?
    let error: String?
    let errorCode: String?
    let createdAt: Double
    let startedAt: Double?
    let finishedAt: Double?
    let lease: EvalLeaseDTO?
    var id: String { jobId }
}

struct EvalJobRequest: Codable, Sendable {
    let model: String
    let datasetPath: String?
    let window: Int
    let maxWindows: Int?
    let leaseGb: Double
    let minLeaseGb: Double
}

struct EvalResultDTO: Decodable, Sendable {
    let model: String?
    let dataset: String?
    let durationSeconds: Double?
    let ppl: Double?
    let tokens: Int?
    let windows: Int?

    enum CodingKeys: String, CodingKey {
        case model
        case dataset
        case durationSeconds = "durationS"
        case ppl
        case tokens
        case windows
    }
}

struct EvalLeaseDTO: Decodable, Sendable {
    let leaseId: String?
    let jobId: String?
    let step: Int?
    let grantedGb: Double?
    let directive: String?
    let heartbeatAgeSeconds: Double?

    enum CodingKeys: String, CodingKey {
        case leaseId
        case jobId
        case step
        case grantedGb
        case directive
        case heartbeatAgeSeconds = "heartbeatAgeS"
    }
}

struct CreateEvalJobResponse: Decodable, Sendable {
    let jobId: String
}
