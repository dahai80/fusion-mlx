// Fine-Tune DTOs for /admin/api/fine-tune/* endpoints.
// callers: FusionClient (API methods), FineTuneScreenVM (state), FineTuneScreen (rendering)
// API: POST/GET /admin/api/fine-tune/jobs, GET .../stream, GET/DELETE .../adapters, GET .../models
// User instruction: "开始做，注意设计方案需要有GUI的设计和落地方案，提交给macos app"

import Foundation

struct FineTuneJobDTO: Decodable, Identifiable, Sendable {
    let job_id: String
    let model_id: String
    let dataset: String?
    let config: FineTuneConfigDTO?
    var status: String
    var progress: FineTuneProgressDTO
    let created_at: Double?
    let started_at: Double?
    let finished_at: Double?
    let adapter_path: String?
    let adapter_name: String?
    let error: String?
    let leases: [EvalLeaseDTO]?

    var id: String { job_id }

    enum CodingKeys: String, CodingKey {
        case jobId
        case modelId
        case dataset
        case config
        case status
        case progress
        case createdAt
        case startedAt
        case finishedAt
        case adapterPath
        case adapterName
        case error
        case leases
    }

    init(from decoder: Decoder) throws {
        let values = try decoder.container(keyedBy: CodingKeys.self)
        job_id = try values.decode(String.self, forKey: .jobId)
        model_id = try values.decode(String.self, forKey: .modelId)
        dataset = try values.decodeIfPresent(String.self, forKey: .dataset)
        config = try values.decodeIfPresent(FineTuneConfigDTO.self, forKey: .config)
        status = try values.decode(String.self, forKey: .status)
        progress = try values.decodeIfPresent(FineTuneProgressDTO.self, forKey: .progress) ?? FineTuneProgressDTO()
        created_at = try values.decodeIfPresent(Double.self, forKey: .createdAt)
        started_at = try values.decodeIfPresent(Double.self, forKey: .startedAt)
        finished_at = try values.decodeIfPresent(Double.self, forKey: .finishedAt)
        adapter_path = try values.decodeIfPresent(String.self, forKey: .adapterPath)
        adapter_name = try values.decodeIfPresent(String.self, forKey: .adapterName)
        error = try values.decodeIfPresent(String.self, forKey: .error)
        leases = try values.decodeIfPresent([EvalLeaseDTO].self, forKey: .leases)
    }
}

struct FineTuneConfigDTO: Codable, Equatable, Sendable {
    var lora_layers: Int = 16
    var lora_rank: Int = 8
    var lora_alpha: Double = 16.0
    var lora_dropout: Double = 0.0
    var fine_tune_type: String = "lora"
    var optimizer: String = "adamw"
    var learning_rate: Double = 1e-5
    var batch_size: Int = 4
    var iters: Int = 100
    var val_batches: Int = 25
    var steps_per_report: Int = 10
    var steps_per_eval: Int = 200
    var steps_per_save: Int = 100
    var max_seq_length: Int = 2048
    var gradient_checkpointing: Bool = false
    var grad_accumulation_steps: Int = 1
    var seed: Int = 0
    var mask_prompt: Bool = false

    enum CodingKeys: String, CodingKey {
        case lora_layers = "loraLayers"
        case lora_rank = "loraRank"
        case lora_alpha = "loraAlpha"
        case lora_dropout = "loraDropout"
        case fine_tune_type = "fineTuneType"
        case optimizer
        case learning_rate = "learningRate"
        case batch_size = "batchSize"
        case iters
        case val_batches = "valBatches"
        case steps_per_report = "stepsPerReport"
        case steps_per_eval = "stepsPerEval"
        case steps_per_save = "stepsPerSave"
        case max_seq_length = "maxSeqLength"
        case gradient_checkpointing = "gradientCheckpointing"
        case grad_accumulation_steps = "gradAccumulationSteps"
        case seed
        case mask_prompt = "maskPrompt"
    }
}

struct FineTuneProgressDTO: Codable, Equatable, Sendable {
    var step: Int = 0
    var total_steps: Int = 0
    var train_loss: Double = 0.0
    var val_loss: Double?
    var learning_rate: Double = 0.0
    var tokens_per_second: Double = 0.0
    var iterations_per_second: Double = 0.0
    var trained_tokens: Int = 0
    var peak_memory_gb: Double = 0.0
    var elapsed_seconds: Double = 0.0
    var eta_seconds: Double = 0.0

    enum CodingKeys: String, CodingKey {
        case step
        case totalSteps
        case trainLoss
        case valLoss
        case learningRate
        case tokensPerSecond
        case iterationsPerSecond
        case trainedTokens
        case peakMemoryGb
        case elapsedSeconds
        case etaSeconds
    }

    init() {}

    init(from decoder: Decoder) throws {
        let values = try decoder.container(keyedBy: CodingKeys.self)
        step = try values.decodeIfPresent(Int.self, forKey: .step) ?? 0
        total_steps = try values.decodeIfPresent(Int.self, forKey: .totalSteps) ?? 0
        train_loss = try values.decodeIfPresent(Double.self, forKey: .trainLoss) ?? 0
        val_loss = try values.decodeIfPresent(Double.self, forKey: .valLoss)
        learning_rate = try values.decodeIfPresent(Double.self, forKey: .learningRate) ?? 0
        tokens_per_second = try values.decodeIfPresent(Double.self, forKey: .tokensPerSecond) ?? 0
        iterations_per_second = try values.decodeIfPresent(Double.self, forKey: .iterationsPerSecond) ?? 0
        trained_tokens = try values.decodeIfPresent(Int.self, forKey: .trainedTokens) ?? 0
        peak_memory_gb = try values.decodeIfPresent(Double.self, forKey: .peakMemoryGb) ?? 0
        elapsed_seconds = try values.decodeIfPresent(Double.self, forKey: .elapsedSeconds) ?? 0
        eta_seconds = try values.decodeIfPresent(Double.self, forKey: .etaSeconds) ?? 0
    }

    func encode(to encoder: Encoder) throws {
        var values = encoder.container(keyedBy: CodingKeys.self)
        try values.encode(step, forKey: .step)
        try values.encode(total_steps, forKey: .totalSteps)
        try values.encode(train_loss, forKey: .trainLoss)
        try values.encodeIfPresent(val_loss, forKey: .valLoss)
        try values.encode(learning_rate, forKey: .learningRate)
        try values.encode(tokens_per_second, forKey: .tokensPerSecond)
        try values.encode(iterations_per_second, forKey: .iterationsPerSecond)
        try values.encode(trained_tokens, forKey: .trainedTokens)
        try values.encode(peak_memory_gb, forKey: .peakMemoryGb)
        try values.encode(elapsed_seconds, forKey: .elapsedSeconds)
        try values.encode(eta_seconds, forKey: .etaSeconds)
    }
}

struct FineTuneAdapterDTO: Codable, Identifiable, Sendable {
    let model_id: String
    let adapter_name: String
    let adapter_path: String
    let has_weights: Bool
    let has_config: Bool
    let lora_layers: Int?
    let lora_rank: Int?
    let fine_tune_type: String?

    var id: String { "\(model_id)/\(adapter_name)" }

    enum CodingKeys: String, CodingKey {
        case model_id = "modelId"
        case adapter_name = "adapterName"
        case adapter_path = "adapterPath"
        case has_weights = "hasWeights"
        case has_config = "hasConfig"
        case lora_layers = "loraLayers"
        case lora_rank = "loraRank"
        case fine_tune_type = "fineTuneType"
    }
}

struct FineTuneModelDTO: Codable, Identifiable, Sendable {
    let model_id: String
    let model_type: String?
    let model_path: String
    let loaded: Bool

    var id: String { model_id }

    enum CodingKeys: String, CodingKey {
        case model_id = "modelId"
        case model_type = "modelType"
        case model_path = "modelPath"
        case loaded
    }
}

struct CreateFineTuneJobRequest: Encodable, Sendable {
    let model_id: String
    let dataset: String
    let adapter_name: String?
    let config: FineTuneConfigDTO?
}

struct DeleteAdapterRequest: Encodable, Sendable {
    let model_id: String
    let adapter_name: String
}
