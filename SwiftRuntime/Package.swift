// swift-tools-version: 6.2
import PackageDescription

let package = Package(
    name: "Inkling2MiniAppleSilicon",
    platforms: [
        .macOS(.v15)
    ],
    products: [
        .library(
            name: "Inkling2AppleCore",
            targets: ["Inkling2AppleCore"]
        ),
        .executable(
            name: "inkling2-apple",
            targets: ["Inkling2AppleCLI"]
        ),
    ],
    dependencies: [
        .package(url: "https://github.com/ml-explore/mlx-swift", .upToNextMinor(from: "0.33.0")),
        .package(url: "https://github.com/huggingface/swift-transformers.git", from: "1.4.0"),
        .package(
            url: "https://github.com/aleroot/mlx-swift-lm.git",
            revision: "09d7821133ba18f63b50e794d6f253629bcd57b6"
        ),
    ],
    targets: [
        .target(
            name: "Inkling2AppleCore",
            dependencies: [
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXRandom", package: "mlx-swift"),
                .product(name: "Tokenizers", package: "swift-transformers"),
                .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
                .product(name: "MLXVLM", package: "mlx-swift-lm"),
                .product(name: "MLXGuidedGeneration", package: "mlx-swift-lm"),
                .product(name: "MLXFoundationModels", package: "mlx-swift-lm"),
            ]
        ),
        .executableTarget(
            name: "Inkling2AppleCLI",
            dependencies: [
                "Inkling2AppleCore",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
            ]
        ),
        .testTarget(
            name: "Inkling2AppleTests",
            dependencies: [
                "Inkling2AppleCore",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
                .product(name: "MLXGuidedGeneration", package: "mlx-swift-lm"),
            ]
        ),
    ],
    cxxLanguageStandard: .cxx17
)
