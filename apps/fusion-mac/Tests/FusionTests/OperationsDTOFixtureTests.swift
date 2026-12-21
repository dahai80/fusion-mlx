import XCTest
@testable import FusionMLX

final class OperationsDTOFixtureTests: XCTestCase {
    private static func decoder() -> JSONDecoder {
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        return decoder
    }

    private static func encoder() -> JSONEncoder {
        let encoder = JSONEncoder()
        encoder.keyEncodingStrategy = .convertToSnakeCase
        return encoder
    }

    private func fixture(_ name: String) throws -> Data {
        let url = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .appendingPathComponent("Fixtures/\(name).json")
        return try Data(contentsOf: url)
    }

    private func decode<T: Decodable>(_ type: T.Type, _ name: String) throws -> T {
        try Self.decoder().decode(type, from: try fixture(name))
    }

    func testOperationsCompleteFixtureDecodesExactNamespaceAndTokens() throws {
        let response = try decode(OperationsDTO.self, "operations-complete")
        XCTAssertEqual(response.leases.first?.leaseId, "lease-1")
        XCTAssertEqual(response.leases.first?.jobId, "job-1")
        XCTAssertEqual(response.leases.first?.pid, 4321)
        XCTAssertEqual(response.leases.first?.requestedGb, 8.0)
        XCTAssertEqual(response.leases.first?.minGb, 4.0)
        XCTAssertEqual(response.leases.first?.grantedGb, 8.0)
        XCTAssertEqual(response.leases.first?.step, 12)
        XCTAssertEqual(response.leases.first?.directive, "RUN")
        XCTAssertEqual(response.leases.first?.heartbeatAgeS, 0.5)
        XCTAssertEqual(response.leases.first?.ageS, 30.0)
        XCTAssertEqual(response.prefixes.first?.prefixId, "pin-1")
        XCTAssertEqual(response.prefixes.first?.cacheNamespace, "tenant-a")
        XCTAssertEqual(response.prefixes.first?.role, "system")
        XCTAssertEqual(response.prefixes.first?.tokens, 256)
        XCTAssertEqual(response.zones.first?.zoneId, "zone-a")
        XCTAssertEqual(response.zones.first?.utilization, 0.25)
        XCTAssertEqual(response.metrics?.prefixCache?.hits, 64)
        XCTAssertEqual(response.metrics?.prefixCache?.misses, 36)
        XCTAssertEqual(response.trainingActive, 0)
        XCTAssertEqual(response.routing?.pressureLevel, 0)
        XCTAssertEqual(response.routing?.queuedPromptTokens, 0)
        XCTAssertEqual(response.routing?.maxBatch, 8)
        XCTAssertEqual(response.models.first?.prefillTokensPerSecond, 128.5)
        XCTAssertEqual(response.models.first?.speculativeMethod, "mtp")
        XCTAssertEqual(response.models.first?.activeRequests, 0)
        let request = try XCTUnwrap(response.requests.first)
        XCTAssertEqual(request.requestId, "req-1")
        XCTAssertEqual(request.cacheNamespace, "tenant-a")
        XCTAssertEqual(request.cachedTokens, 64)
        XCTAssertEqual(request.promptCacheHitTokens, 64)
        XCTAssertEqual(request.promptCacheMissTokens, 36)
        XCTAssertEqual(request.promptTokens, 100)
        XCTAssertEqual(request.completionTokens, 0)
        XCTAssertEqual(request.status, "aborted")
        XCTAssertEqual(request.aborted, true)
        XCTAssertEqual(request.partial, true)
        XCTAssertEqual(request.cacheSource, "paged_prefix")
        XCTAssertEqual(request.provenance, "partial")
        XCTAssertEqual(request.promptTokensDetails?.cachedTokens, 64)
        XCTAssertEqual(response.availability?.prefixes, "available")
    }

    func testOperationsEmptyFixturePreservesUnavailableAndEmptyStates() throws {
        let response = try decode(OperationsDTO.self, "operations-empty")
        XCTAssertTrue(response.leases.isEmpty)
        XCTAssertTrue(response.prefixes.isEmpty)
        XCTAssertTrue(response.zones.isEmpty)
        XCTAssertTrue(response.requests.isEmpty)
        XCTAssertNil(response.metrics)
        XCTAssertNil(response.trainingActive)
        XCTAssertEqual(response.availability?.prefixes, "empty")
        XCTAssertEqual(response.availability?.metrics, "unavailable")
        XCTAssertEqual(response.availability?.training, "unavailable")
        let oldServer = try Self.decoder().decode(
            OperationsDTO.self,
            from: Data("{}".utf8)
        )
        XCTAssertTrue(oldServer.leases.isEmpty)
        XCTAssertTrue(oldServer.prefixes.isEmpty)
        XCTAssertTrue(oldServer.zones.isEmpty)
        XCTAssertTrue(oldServer.requests.isEmpty)
        XCTAssertNil(oldServer.metrics)
        XCTAssertNil(oldServer.trainingActive)
        XCTAssertNil(oldServer.availability)
        XCTAssertNil(oldServer.routing)
        XCTAssertTrue(oldServer.models.isEmpty)
    }

    func testMemoryLimitsDecodeExactConfiguredHeadroom() throws {
        let response = try Self.decoder().decode(
            MemoryLimitsDTO.self,
            from: Data(
                #"{"total_ram_bytes":128,"available_bytes":32,"iogpu_wired_limit_bytes":96,"effective_metal_cap_bytes":96,"engine_wired_limit_bytes":80,"fusionmlx_wired_limit_request_bytes":88,"wired_headroom_bytes":17179869184,"wired_headroom_gib":16.0}"#.utf8
            )
        )
        XCTAssertEqual(response.totalRamBytes, 128)
        XCTAssertEqual(response.iogpuWiredLimitBytes, 96)
        XCTAssertEqual(response.effectiveMetalCapBytes, 96)
        XCTAssertEqual(response.engineWiredLimitBytes, 80)
        XCTAssertEqual(response.fusionmlxWiredLimitRequestBytes, 88)
        XCTAssertEqual(response.wiredHeadroomBytes, 17179869184)
        XCTAssertEqual(response.wiredHeadroomGib, 16.0)
    }

    func testOperationsZeroFixtureKeepsMissAndPartialZeroDistinct() throws {
        let response = try decode(OperationsDTO.self, "operations-zero")
        XCTAssertEqual(response.metrics?.prefixCache?.hits, 0)
        XCTAssertEqual(response.metrics?.prefixCache?.misses, 0)
        XCTAssertEqual(response.trainingActive, 0)
        let request = try XCTUnwrap(response.requests.first)
        XCTAssertEqual(request.cachedTokens, 0)
        XCTAssertEqual(request.promptCacheHitTokens, 0)
        XCTAssertEqual(request.promptCacheMissTokens, 0)
        XCTAssertEqual(request.promptTokens, 0)
        XCTAssertEqual(request.completionTokens, 0)
        XCTAssertEqual(request.aborted, false)
        XCTAssertEqual(request.partial, false)
        XCTAssertEqual(request.promptCacheHit, false)
        XCTAssertEqual(request.prefixCacheHit, false)
        XCTAssertEqual(request.timestamp, 0.0)
        XCTAssertNil(request.cacheSource)
        XCTAssertNil(request.provenance)
        XCTAssertEqual(request.promptTokensDetails?.cachedTokens, 0)
    }

    func testEvalCompleteFixtureDecodesDurableResultAndZeroLeaseAge() throws {
        let response = try decode(EvalJobListResponse.self, "eval-jobs-complete")
        let job = try XCTUnwrap(response.jobs.first)
        XCTAssertEqual(job.jobId, "ppl-eval-1")
        XCTAssertEqual(job.status, "succeeded")
        XCTAssertEqual(job.model, "test-model")
        XCTAssertEqual(job.request?.window, 2048)
        XCTAssertEqual(job.request?.maxWindows, 2)
        XCTAssertEqual(job.request?.leaseGb, 8.0)
        XCTAssertEqual(job.result?.durationSeconds, 12.5)
        XCTAssertEqual(job.result?.ppl, 4.25)
        XCTAssertEqual(job.result?.tokens, 512)
        XCTAssertEqual(job.result?.windows, 2)
        XCTAssertEqual(job.lease?.heartbeatAgeSeconds, 0.0)
        XCTAssertEqual(job.lease?.grantedGb, 8.0)
        XCTAssertEqual(job.lease?.leaseId, "lease-1")
        XCTAssertEqual(job.lease?.jobId, "ppl-eval-1")
        XCTAssertEqual(job.error, "")
        XCTAssertEqual(job.errorCode, "")
        XCTAssertEqual(job.startedAt, 101.0)
        XCTAssertEqual(job.finishedAt, 102.0)
    }

    func testEvalOldServerFixtureLeavesAbsentFieldsNil() throws {
        let response = try decode(EvalJobListResponse.self, "eval-jobs-old-server")
        let job = try XCTUnwrap(response.jobs.first)
        XCTAssertEqual(job.jobId, "old-eval")
        XCTAssertNil(job.request)
        XCTAssertNil(job.result)
        XCTAssertNil(job.error)
        XCTAssertNil(job.errorCode)
        XCTAssertNil(job.startedAt)
        XCTAssertNil(job.finishedAt)
        XCTAssertNil(job.lease)
    }

    func testEvalRequestEncoderUsesExactServerKeys() throws {
        let request = EvalJobRequest(
            model: "test-model",
            datasetPath: "/tmp/eval.jsonl",
            window: 2048,
            maxWindows: 2,
            leaseGb: 8.0,
            minLeaseGb: 1.0
        )
        let data = try Self.encoder().encode(request)
        let object = try XCTUnwrap(
            JSONSerialization.jsonObject(with: data) as? [String: Any]
        )
        XCTAssertEqual(object["model"] as? String, "test-model")
        XCTAssertEqual(object["dataset_path"] as? String, "/tmp/eval.jsonl")
        XCTAssertEqual(object["window"] as? Int, 2048)
        XCTAssertEqual(object["max_windows"] as? Int, 2)
        XCTAssertEqual(object["lease_gb"] as? Double, 8.0)
        XCTAssertEqual(object["min_lease_gb"] as? Double, 1.0)
    }

    func testHotAdaptersCompleteAndEmptyFixturesDecodeLifecycle() throws {
        let response = try decode(HotAdapterListResponse.self, "hot-adapters-complete")
        let canary = try XCTUnwrap(response.adapters.first(where: { $0.adapterId == "canary" }))
        let live = try XCTUnwrap(response.adapters.first(where: { $0.adapterId == "live" }))
        XCTAssertEqual(canary.adapterPath, "/Users/test/adapters/canary")
        XCTAssertEqual(canary.baseModel, "test-model")
        XCTAssertEqual(canary.state, "registered")
        XCTAssertEqual(canary.trafficShare, 0.0)
        XCTAssertNil(canary.activatedAt)
        XCTAssertNil(canary.retiredAt)
        XCTAssertEqual(live.state, "active")
        XCTAssertEqual(live.trafficShare, 0.25)
        XCTAssertEqual(live.activatedAt, 101.0)
        let empty = try decode(HotAdapterListResponse.self, "hot-adapters-empty")
        XCTAssertTrue(empty.adapters.isEmpty)
    }

    func testHotAdapterRequestsAndReleaseResponseUseExactContracts() throws {
        let registration = RegisterHotAdapterRequest(
            adapterId: "canary",
            adapterPath: "/tmp/canary",
            baseModel: "test-model"
        )
        let activation = ActivateHotAdapterRequest(
            trafficShare: 0.25,
            leaseId: "lease-1",
            fencingToken: 2
        )
        let release = ReleasePrefixPinRequest(
            prefixId: "pin-1",
            cacheNamespace: "tenant-a",
            role: "system",
            leaseId: nil,
            fencingToken: nil
        )
        func encodedObject<T: Encodable>(_ value: T) throws -> [String: Any] {
            let data = try Self.encoder().encode(value)
            return try XCTUnwrap(
                JSONSerialization.jsonObject(with: data) as? [String: Any]
            )
        }
        let registrationObject = try encodedObject(registration)
        let activationObject = try encodedObject(activation)
        let releaseObject = try encodedObject(release)
        XCTAssertEqual(registrationObject["adapter_id"] as? String, "canary")
        XCTAssertEqual(registrationObject["base_model"] as? String, "test-model")
        XCTAssertEqual(activationObject["traffic_share"] as? Double, 0.25)
        XCTAssertEqual(activationObject["fencing_token"] as? Int, 2)
        XCTAssertEqual(releaseObject["cache_namespace"] as? String, "tenant-a")
        XCTAssertEqual(releaseObject["role"] as? String, "system")
        let response = try Self.decoder().decode(
            ReleasePrefixPinResponse.self,
            from: Data(#"{"status":"released","prefix_id":"pin-1","engines":2}"#.utf8)
        )
        XCTAssertEqual(response.status, "released")
        XCTAssertEqual(response.prefixId, "pin-1")
        XCTAssertEqual(response.engines, 2)
        let lease = AdapterLeaseRequest()
        XCTAssertEqual(lease.leaseId, nil)
        XCTAssertEqual(lease.fencingToken, nil)
    }

    func testDraftTokenSettingsRemainInEncodedPatch() throws {
        let patch = ModelSettingsPatch(
            mtpNumDraftTokens: 4,
            dsparkDraftTokens: 3
        )
        let data = try Self.encoder().encode(patch)
        let object = try JSONSerialization.jsonObject(with: data) as? [String: Any]
        XCTAssertEqual(object?["mtp_num_draft_tokens"] as? Int, 4)
        XCTAssertEqual(object?["dspark_draft_tokens"] as? Int, 3)
    }
}
