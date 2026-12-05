import AppKit
import SwiftUI
import XCTest
@testable import FusionMLX

final class ThemeTests: XCTestCase {

    func testLightWindowBackgroundUsesStandardWindowColor() {
        let actual = resolvedRGBA(FusionTheme.light.windowBg, appearance: .aqua)
        let expected = resolvedRGBA(Color(nsColor: .windowBackgroundColor),
                                    appearance: .aqua)
        let underPage = resolvedRGBA(Color(nsColor: .underPageBackgroundColor),
                                     appearance: .aqua)

        assertClose(actual, expected)
        // The exact system values depend on the SDK the binary links against:
        // pre-macOS 26 SDKs resolve window = 0.925 / under-page = 0.588, while
        // macOS 26+ SDKs resolve window = 1.0 / under-page = 0.965. Assert only
        // what holds in both: a light surface that is lighter than under-page.
        XCTAssertGreaterThan(actual.red, 0.9)
        XCTAssertGreaterThan(actual.red, underPage.red)
    }

    func testDarkWindowBackgroundKeepsUnderPageColor() {
        let actual = resolvedRGBA(FusionTheme.dark.windowBg, appearance: .darkAqua)
        let expected = resolvedRGBA(Color(nsColor: .underPageBackgroundColor),
                                    appearance: .darkAqua)

        assertClose(actual, expected)
    }

    func testLightGroupBackgroundIsSubtleGrayWash() {
        let actual = resolvedRGBA(FusionTheme.light.groupBg, appearance: .aqua)

        XCTAssertLessThan(actual.red, 0.01)
        XCTAssertLessThan(actual.green, 0.01)
        XCTAssertLessThan(actual.blue, 0.01)
        XCTAssertGreaterThan(actual.alpha, 0.025)
        XCTAssertLessThan(actual.alpha, 0.05)
    }

    private typealias RGBA = (
        red: CGFloat,
        green: CGFloat,
        blue: CGFloat,
        alpha: CGFloat
    )

    private func resolvedRGBA(_ color: Color, appearance: NSAppearance.Name) -> RGBA {
        let nsColor = NSColor(color)
        var components: RGBA?
        NSAppearance(named: appearance)!.performAsCurrentDrawingAppearance {
            let resolved = nsColor.usingColorSpace(.sRGB)!
            components = (
                red: resolved.redComponent,
                green: resolved.greenComponent,
                blue: resolved.blueComponent,
                alpha: resolved.alphaComponent
            )
        }
        return components!
    }

    private func assertClose(
        _ actual: RGBA,
        _ expected: RGBA,
        accuracy: CGFloat = 0.001,
        file: StaticString = #filePath,
        line: UInt = #line
    ) {
        XCTAssertEqual(
            actual.red,
            expected.red,
            accuracy: accuracy,
            file: file,
            line: line
        )
        XCTAssertEqual(
            actual.green,
            expected.green,
            accuracy: accuracy,
            file: file,
            line: line
        )
        XCTAssertEqual(
            actual.blue,
            expected.blue,
            accuracy: accuracy,
            file: file,
            line: line
        )
        XCTAssertEqual(
            actual.alpha,
            expected.alpha,
            accuracy: accuracy,
            file: file,
            line: line
        )
    }
}
