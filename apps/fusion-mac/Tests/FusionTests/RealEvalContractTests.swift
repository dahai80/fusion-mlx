import XCTest
@testable import FusionMLX

@MainActor
final class RealEvalContractTests: XCTestCase {
    private func decoder() -> JSONDecoder {
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        return decoder
    }

    func testQuantVariantDecodesQuantizationAndExplicitZero() throws {
        let response = try decoder().decode(EvalQuantVariantsResponse.self, from: Data(#"{"model":"m","variants":[{"name":"4bit","path":"/models/4bit","quantized":true,"bits":4,"group_size":0},{"name":"bf16","path":"/models/bf16","quantized":false,"bits":null,"group_size":null}]}"#.utf8))
        XCTAssertEqual(response.model, "m")
        XCTAssertEqual(response.variants.count, 2)
        XCTAssertEqual(response.variants[0].bits, 4)
        XCTAssertEqual(response.variants[0].groupSize, 0)
        XCTAssertFalse(response.variants[1].quantized)
        XCTAssertNil(response.variants[1].bits)
    }

    func testEvalResultDecodesAllComputedFields() throws {
        let result = try decoder().decode(EvalResultDTO.self, from: Data(#"{"ppl":12.5,"nll_per_token":2.526,"tokens_evaluated":0,"windows":1,"window":2048,"model":"m","dataset":"injected","duration_s":0.0}"#.utf8))
        XCTAssertEqual(result.tokens, 0)
        XCTAssertEqual(result.nllPerToken, 2.526)
        XCTAssertEqual(result.window, 2048)
        XCTAssertEqual(result.windows, 1)
        XCTAssertEqual(result.durationS, 0)
    }

    func testFineTuneConfigDecodesActualSnakeCaseWireKeys() throws {
        let job = try decoder().decode(FineTuneJobDTO.self, from: Data(#"{"job_id":"full","model_id":"m","dataset":"/data/train.jsonl","status":"running","config":{"lora_layers":24,"lora_rank":16,"lora_alpha":32.0,"lora_dropout":0.05,"fine_tune_type":"dora","optimizer":"adamw","learning_rate":0.0001,"batch_size":2,"iters":200,"val_batches":4,"steps_per_report":5,"steps_per_eval":20,"steps_per_save":50,"max_seq_length":1024,"gradient_checkpointing":true,"grad_accumulation_steps":4,"seed":42,"mask_prompt":true},"progress":{"step":1,"total_steps":200},"leases":[]}"#.utf8))
        XCTAssertEqual(job.config?.lora_layers, 24)
        XCTAssertEqual(job.config?.fine_tune_type, "dora")
        XCTAssertEqual(job.config?.grad_accumulation_steps, 4)
        XCTAssertEqual(job.config?.max_seq_length, 1024)
        XCTAssertEqual(job.config?.mask_prompt, true)
    }

    func testEvalJobLeaseAndFineTuneLeasesUseTheirActualWireShapes() throws {
        let eval = try decoder().decode(EvalJobDTO.self, from: Data(#"{"job_id":"j","status":"failed","model":"m","lease":{"lease_id":"l","job_id":"j","step":0,"granted_gb":8.0,"directive":"PREEMPT","heartbeat_age_s":1.5},"error":"lease preempted"}"#.utf8))
        XCTAssertEqual(eval.lease?.directive, "PREEMPT")
        XCTAssertEqual(eval.lease?.heartbeatAgeSeconds, 1.5)
        let training = try decoder().decode(FineTuneJobDTO.self, from: Data(#"{"job_id":"t","model_id":"m","status":"failed","leases":[{"lease_id":"tl","job_id":"t","step":12,"granted_gb":16.0,"directive":"THROTTLE","heartbeat_age_s":0.25}],"error":"stale fencing token"}"#.utf8))
        XCTAssertEqual(training.leases?.first?.grantedGb, 16)
        XCTAssertEqual(training.progress.total_steps, 0)
        let liveTraining = try decoder().decode(FineTuneJobDTO.self, from: Data(#"{"job_id":"t4","model_id":"m","status":"running","progress":{"step":8,"total_steps":20,"train_loss":1.25,"trained_tokens":4096,"peak_memory_gb":12.5,"elapsed_seconds":4.0,"eta_seconds":6.0}}"#.utf8))
        XCTAssertEqual(liveTraining.progress.step, 8)
        XCTAssertEqual(liveTraining.progress.total_steps, 20)
        XCTAssertEqual(liveTraining.progress.trained_tokens, 4096)
        XCTAssertEqual(liveTraining.progress.peak_memory_gb, 12.5)
        XCTAssertEqual(training.leases?.first?.directive, "THROTTLE")
        XCTAssertEqual(training.leases?.first?.heartbeatAgeSeconds, 0.25)
        XCTAssertEqual(training.error, "stale fencing token")
        let released = try decoder().decode(FineTuneJobDTO.self, from: Data(#"{"job_id":"t2","model_id":"m","status":"succeeded","leases":[]}"#.utf8))
        XCTAssertEqual(released.leases?.isEmpty, true)
        let legacy = try decoder().decode(FineTuneJobDTO.self, from: Data(#"{"job_id":"t3","model_id":"m","status":"queued"}"#.utf8))
        XCTAssertNil(legacy.leases)
    }
}
