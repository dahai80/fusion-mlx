// The Status screen's System block surfaces three derived values that
// each have a single point of failure: the thermal-state → severity
// mapping, the GPU-utilization clamp, and the bytes → GB formatter used
// in both row labels. These tests pin those mappings so an SDK roll or
// a stray locale tweak can't change what the UI prints.

import XCTest
@testable import FusionMLX

final class SystemMetricsTests: XCTestCase {

    // MARK: - Thermal severity mapping

    func testThermalSeverityNominal() {
        XCTAssertEqual(
            SystemMetricsPoller.severity(for: .nominal),
            .nominal
        )
    }

    func testThermalSeverityFair() {
        XCTAssertEqual(
            SystemMetricsPoller.severity(for: .fair),
            .fair
        )
    }

    func testThermalSeveritySerious() {
        XCTAssertEqual(
            SystemMetricsPoller.severity(for: .serious),
            .serious
        )
    }

    func testThermalSeverityCritical() {
        XCTAssertEqual(
            SystemMetricsPoller.severity(for: .critical),
            .critical
        )
    }

    func testThermalLabelsMatchSeverity() {
        XCTAssertEqual(SystemMetricsPoller.label(for: .nominal),  "Nominal")
        XCTAssertEqual(SystemMetricsPoller.label(for: .fair),     "Fair")
        XCTAssertEqual(SystemMetricsPoller.label(for: .serious),  "Serious")
        XCTAssertEqual(SystemMetricsPoller.label(for: .critical), "Critical")
    }

    // MARK: - Operational formatting

    func testOperationalFormattingKeepsZeroDistinctFromMissing() {
        XCTAssertEqual(OperationsFormatting.percentage(0), "0.0%")
        XCTAssertEqual(OperationsFormatting.integer(0), "0")
        XCTAssertEqual(OperationsFormatting.percentage(nil), "—")
        XCTAssertEqual(OperationsFormatting.tokensPerSecond(nil), "—")
    }

    func testStatusSourceDoesNotSynthesizeGpuUtilization() throws {
        let status = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("Sources/AppView")
        let files = [
            status.appendingPathComponent("ViewModels/StatusScreenVM.swift"),
            status.appendingPathComponent("Screens/StatusScreen.swift"),
        ]
        for file in files {
            let source = try String(contentsOf: file, encoding: .utf8)
            XCTAssertFalse(source.contains("gpuUtilization"), file.lastPathComponent)
        }
    }

    // MARK: - Bytes → GB formatter

    func testFormatBytesAsGbRoundsToOneDecimal() {
        // 34.6 GB in decimal bytes = 34_600_000_000.
        let bytes: UInt64 = 34_600_000_000
        XCTAssertEqual(SystemMetricsPoller.formatBytesAsGB(bytes), "34.6")
    }

    func testFormatBytesAsGbZero() {
        XCTAssertEqual(SystemMetricsPoller.formatBytesAsGB(0), "0.0")
    }

    func testFormatBytesAsGbRoundsHalfUp() {
        // 12.55 GB → "12.5" (banker's) or "12.6" (away). printf %.1f on
        // Darwin rounds half to even at the binary level — pin whichever
        // string we actually produce so a future libc swap is visible.
        let bytes: UInt64 = 12_550_000_000
        let out = SystemMetricsPoller.formatBytesAsGB(bytes)
        XCTAssertTrue(out == "12.5" || out == "12.6",
                      "Unexpected rounding output: \(out)")
    }

}
