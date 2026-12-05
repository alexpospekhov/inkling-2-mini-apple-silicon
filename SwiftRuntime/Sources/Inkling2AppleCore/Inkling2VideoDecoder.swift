import AVFoundation
import CoreGraphics
import CoreImage
import CoreVideo
import Foundation
import MLX
import VideoToolbox

public struct VideoDecodeResult {
    public let frameCount: Int
    public let durationSeconds: Double
    public let decodeMs: Double
    public let frames: [CGImage]
}

public enum VideoDecoderError: Error, LocalizedError {
    case unreadableAsset(String)
    case noVideoTrack(String)

    public var errorDescription: String? {
        switch self {
        case .unreadableAsset(let p): return "Unable to open video asset: \(p)"
        case .noVideoTrack(let p): return "No video track found in: \(p)"
        }
    }
}

/// Pure Apple Silicon Hardware Media Engine video decoder (`AVAssetReader` + `VideoToolbox`).
/// Zero FFmpeg, zero Python, hardware H.264/HEVC/ProRes decode straight to `CVPixelBuffer` -> `CGImage`.
public enum Inkling2VideoDecoder {
    public static func decodeKeyframes(
        from url: URL,
        maxFrames: Int = 8
    ) async throws -> VideoDecodeResult {
        let t0 = Date()
        let asset = AVURLAsset(url: url)
        let tracks = try await asset.loadTracks(withMediaType: .video)
        guard let videoTrack = tracks.first else {
            throw VideoDecoderError.noVideoTrack(url.path)
        }
        let duration = try await asset.load(.duration)
        let durSec = max(CMTimeGetSeconds(duration), 0.001)

        let reader = try AVAssetReader(asset: asset)
        let outputSettings: [String: Any] = [
            kCVPixelBufferPixelFormatTypeKey as String: Int(kCVPixelFormatType_32BGRA),
            kCVPixelBufferIOSurfacePropertiesKey as String: [:],
        ]
        let trackOutput = AVAssetReaderTrackOutput(track: videoTrack, outputSettings: outputSettings)
        trackOutput.alwaysCopiesSampleData = false
        guard reader.canAdd(trackOutput) else {
            throw VideoDecoderError.unreadableAsset(url.path)
        }
        reader.add(trackOutput)
        guard reader.startReading() else {
            throw VideoDecoderError.unreadableAsset(reader.error?.localizedDescription ?? url.path)
        }

        var allBuffers: [(time: Double, image: CGImage)] = []
        while let sample = trackOutput.copyNextSampleBuffer() {
            guard let pixelBuffer = CMSampleBufferGetImageBuffer(sample) else { continue }
            let pts = CMTimeGetSeconds(CMSampleBufferGetPresentationTimeStamp(sample))
            var cgImg: CGImage?
            let status = VTCreateCGImageFromCVPixelBuffer(pixelBuffer, options: nil, imageOut: &cgImg)
            if status == noErr, let img = cgImg {
                allBuffers.append((pts, img))
            }
        }

        // Uniformly subsample up to `maxFrames` frames across the clip
        let selected: [CGImage]
        if allBuffers.count <= maxFrames {
            selected = allBuffers.map { $0.image }
        } else {
            var picks: [CGImage] = []
            picks.reserveCapacity(maxFrames)
            for i in 0 ..< maxFrames {
                let idx = Int(Double(i) * Double(allBuffers.count - 1) / Double(max(maxFrames - 1, 1)))
                picks.append(allBuffers[idx].image)
            }
            selected = picks
        }

        let decodeMs = Date().timeIntervalSince(t0) * 1000.0
        return VideoDecodeResult(
            frameCount: selected.count, durationSeconds: durSec, decodeMs: decodeMs, frames: selected
        )
    }

    /// Hardware-decodes video keyframes via VideoToolbox and encodes every frame on `h15c` ANE!
    public static func encodeVideoOnANE(
        url: URL,
        visionANE: Inkling2VisionANE,
        maxFrames: Int = 8
    ) async throws -> (embeddings: [MLXArray], decodeMs: Double, totalAneMs: Double) {
        let dec = try await decodeKeyframes(from: url, maxFrames: maxFrames)
        var embeds: [MLXArray] = []
        var aneMs = 0.0
        for img in dec.frames {
            let (pixels, rows, cols) = try Inkling2VisionANE.preprocessCGImage(img)
            let res = try visionANE.encodePreprocessed(pixels: pixels, rows: rows, cols: cols)
            embeds.append(res.embeddings)
            aneMs += res.aneMs
        }
        return (embeds, dec.decodeMs, aneMs)
    }
}
