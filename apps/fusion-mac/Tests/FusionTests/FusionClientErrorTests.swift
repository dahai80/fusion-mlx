import XCTest
@testable import FusionMLX

final class FusionClientErrorTests: XCTestCase {
    func testStructuredConflictDescriptionIncludesOnlySanitizedDetail() {
        let body = #"{"detail":"adapter already registered\nAuthorization: Bearer top-secret","cookie":"session-secret","api_key":"secret"}"#
        let error = FusionClientError.http(status: 409, body: body)
        let text = error.description
        XCTAssertTrue(text.contains("HTTP 409"))
        XCTAssertTrue(text.contains("adapter already registered"))
        XCTAssertTrue(text.contains("[redacted]"))
        XCTAssertFalse(text.contains("session-secret"))
        XCTAssertFalse(text.contains("top-secret"))
        XCTAssertFalse(text.lowercased().contains("authorization"))
        XCTAssertFalse(text.lowercased().contains("cookie"))
        XCTAssertFalse(text.lowercased().contains("api_key"))
    }

    func testGoneAndValidationDescriptionsUseStructuredDetail() {
        XCTAssertTrue(FusionClientError.http(
            status: 410,
            body: #"{"detail":"memory lease expired"}"#
        ).description.contains("memory lease expired"))
        XCTAssertTrue(FusionClientError.http(
            status: 422,
            body: #"{"detail":"traffic_share must be between 0 and 1"}"#
        ).description.contains("traffic_share"))
    }

    func testValidationErrorArrayDoesNotEchoSecretInputs() {
        let body = #"{"detail":[{"loc":["body","api_key"],"msg":"field required","input":"secret"}]}"#
        let text = FusionClientError.http(status: 422, body: body).description
        XCTAssertTrue(text.contains("field required"))
        XCTAssertFalse(text.contains("secret"))
        XCTAssertFalse(text.contains("api_key"))
    }

    func testDescriptionCapsLongDetailAndDropsOtherStatuses() {
        let longDetail = String(repeating: "x", count: 2000)
        let body = #"{"detail":""# + longDetail + #""}"#
        let text = FusionClientError.http(status: 422, body: body).description
        XCTAssertLessThanOrEqual(text.count, 540)
        XCTAssertTrue(text.hasSuffix("..."))
        XCTAssertEqual(FusionClientError.http(status: 500, body: body).description, "HTTP 500")
        XCTAssertEqual(FusionClientError.http(status: 409, body: "not-json").description, "HTTP 409")
    }

    func testStructuredErrorDetailKeysAreNotSerialized() throws {
        let error = FusionClientError.http(status: 422, body: #"{"detail":"invalid adapter"}"#)
        XCTAssertEqual(error.description, "HTTP 422: invalid adapter")
    }

    func testOperationEndpointsMatchMountedAdminRoutes() {
        XCTAssertEqual(AdminAPI.operations, "/admin/api/operations")
        XCTAssertEqual(AdminAPI.evalJobs, "/admin/api/eval/jobs")
        XCTAssertEqual(AdminAPI.evalJobCancel("job 1"), "/admin/api/eval/jobs/job%201/cancel")
        XCTAssertEqual(AdminAPI.hotAdapters, "/admin/api/adapters")
        XCTAssertEqual(AdminAPI.hotAdapterActivate("a/b"), "/admin/api/adapters/a%2Fb/activate")
        XCTAssertEqual(AdminAPI.hotAdapterRetire("a/b"), "/admin/api/adapters/a%2Fb/retire")
        XCTAssertEqual(AdminAPI.prefixCachePins, "/admin/api/prefix-cache/pins")
    }
}
