// swift-tools-version: 6.2
import PackageDescription

let package = Package(
    name: "Inkling2CoreAIOnly",
    platforms: [
        .macOS("27.0")
    ],
    products: [
        .library(
            name: "Inkling2CoreAI",
            targets: ["Inkling2CoreAI"]
        ),
        .executable(
            name: "inkling2-coreai",
            targets: ["Inkling2CoreAICLI"]
        ),
    ],
    dependencies: [
        // ZERO mlx-swift, ZERO Python! Only Hugging Face Tokenizers + system CoreAI/Metal/Accelerate/ImageIO.
        .package(url: "https://github.com/huggingface/swift-transformers", from: "1.4.0"),
    ],
    targets: [
        .target(
            name: "Inkling2CoreAI",
            dependencies: [
                .product(name: "Tokenizers", package: "swift-transformers"),
            ],
            swiftSettings: [
                .enableExperimentalFeature("Lifetimes"),
            ]
        ),
        .executableTarget(
            name: "Inkling2CoreAICLI",
            dependencies: [
                "Inkling2CoreAI",
            ]
        ),
        .testTarget(
            name: "Inkling2CoreAITests",
            dependencies: [
                "Inkling2CoreAI",
            ]
        ),
    ]
)
