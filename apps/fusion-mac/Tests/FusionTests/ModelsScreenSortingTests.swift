import XCTest
@testable import FusionMLX

final class ModelsScreenSortingTests: XCTestCase {

    func testSortModelsByNameIgnoresCase() {
        let models = [
            makeModel("Qwen"),
            makeModel("gpt"),
            makeModel("Llama"),
            makeModel("mistral"),
        ]

        let ids = sortModelsByName(models).map(\.id)

        XCTAssertEqual(ids, ["gpt", "Llama", "mistral", "Qwen"])
    }

    func testSortModelsByNamePreservesInputOrderForCaseOnlyTies() {
        let models = [
            makeModel("qwen"),
            makeModel("Qwen"),
            makeModel("QWEN"),
        ]

        let ids = sortModelsByName(models).map(\.id)

        XCTAssertEqual(ids, ["qwen", "Qwen", "QWEN"])
    }

    func testSortModelsByNameUsesDisplayNameWhenPresent() {
        let models = [
            makeModel("llama", displayName: "Meta/llama"),
            makeModel("Qwen", displayName: "deepsweet/Qwen"),
            makeModel("gemma", displayName: "Google/gemma"),
        ]

        let ids = sortModelsByName(models).map(\.id)

        XCTAssertEqual(ids, ["Qwen", "gemma", "llama"])
    }

    func testDisplayTitleDropsFlattenedRepoOrg() {
        XCTAssertEqual(makeModel("mlx-community--Qwen3-32B-4bit").displayTitle, "Qwen3-32B-4bit")
        XCTAssertEqual(makeModel("models--mlx-community--Qwen3.5-4B-MLX-4bit").displayTitle, "Qwen3.5-4B-MLX-4bit")
        XCTAssertEqual(makeModel("Qwen--Qwen3-8B").displayTitle, "Qwen3-8B")
    }

    func testDisplayTitleKeepsPlainIdsAndExplicitNames() {
        XCTAssertEqual(makeModel("Qwen3-0.6B-4bit-fused").displayTitle, "Qwen3-0.6B-4bit-fused")
        XCTAssertEqual(makeModel("mlx-community/Qwen3-8B-4bit").displayTitle, "mlx-community/Qwen3-8B-4bit")
        XCTAssertEqual(makeModel("trailing--").displayTitle, "trailing--")
        XCTAssertEqual(makeModel("org--repo", displayName: "Custom").displayTitle, "Custom")
    }

    private func makeModel(_ id: String, displayName: String? = nil) -> ModelDTO {
        ModelDTO(
            id: id,
            displayName: displayName,
            modelPath: nil,
            loaded: false,
            isLoading: false,
            estimatedSize: 0,
            estimatedSizeFormatted: nil,
            pinned: nil,
            isDefault: nil,
            engineType: nil,
            modelType: nil,
            configModelType: nil,
            thinkingDefault: nil,
            dflashCompatible: nil,
            dflashCompatibilityReason: nil,
            dflashSsdCacheAvailable: nil,
            mtpCompatible: nil,
            mtpCompatibilityReason: nil,
            settings: nil
        )
    }
}
