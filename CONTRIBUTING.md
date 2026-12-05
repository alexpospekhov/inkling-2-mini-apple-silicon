# Contributing

Hardware measurements across M2, M3, M4, and M5 Macs are the most useful contribution right now.

## Submitting a Benchmark on Your Mac

1. Build `SwiftRuntime` in release mode (`cd SwiftRuntime && swift build -c release -j 6`).
2. Record real memory using `footprint --wired --swapped` rather than Activity Monitor RSS alone.
3. Include your exact model identifier (`sysctl hw.model`), macOS version, Xcode/Swift version, RAM size, and whether swap stayed at `0 B`.
4. Open an issue using the **Apple Silicon Benchmark Report** template.

## Pull Requests

- Keep Swift code warning-free under Swift 6 strict concurrency (`swift build -c release`).
- Run `MTL_SHADER_VALIDATION=1 swift test --filter KernelOracleTests` before changing any `.metal` kernel.
- Include both winning and rejected numbers when proposing kernel or scheduling changes.
- Do not commit model weights (`.safetensors`, `.aimodel`, `.aimodelc`, `.mlmodelc`).
