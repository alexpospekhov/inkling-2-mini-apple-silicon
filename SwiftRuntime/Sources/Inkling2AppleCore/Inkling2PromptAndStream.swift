import Foundation
import MLX
import MLXGuidedGeneration
import MLXLMCommon
import Tokenizers

// MARK: - Local Offline Tokenizer Adapter (swift-transformers -> MLXLMCommon.Tokenizer)

public final class LocalInkling2Tokenizer: MLXLMCommon.Tokenizer, @unchecked Sendable {
    private let base: any Tokenizers.Tokenizer

    public init(base: any Tokenizers.Tokenizer) {
        self.base = base
    }

    public static func load(from directory: URL) async throws -> LocalInkling2Tokenizer {
        let tok = try await AutoTokenizer.from(modelFolder: directory)
        return LocalInkling2Tokenizer(base: tok)
    }

    public func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        base.encode(text: text, addSpecialTokens: addSpecialTokens)
    }

    public func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        base.decode(tokens: tokenIds, skipSpecialTokens: skipSpecialTokens)
    }

    public func convertTokenToId(_ token: String) -> Int? {
        base.convertTokenToId(token)
    }

    public func convertIdToToken(_ id: Int) -> String? {
        base.convertIdToToken(id)
    }

    public var bosToken: String? { base.bosToken }
    public var eosToken: String? { base.eosToken }
    public var unknownToken: String? { base.unknownToken }

    public func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        try base.applyChatTemplate(
            messages: messages, tools: tools, additionalContext: additionalContext
        )
    }
}

// MARK: - Inkling 2 Frame Stream Parser (Thinking / Content / Tool Calls)

public struct Inkling2ToolCall: Codable, Sendable {
    public let id: String
    public let name: String
    public let arguments: String
}

public struct Inkling2ParsedMessage: Codable, Sendable {
    public let reasoningContent: String
    public let content: String
    public let toolCalls: [Inkling2ToolCall]
}

public enum Inkling2StreamDelta: Sendable {
    case reasoning(String)
    case content(String)
    case toolCall(Inkling2ToolCall)
}

/// Token-aware Inkling 2 frame parser:
/// `<|message_model|>name<|content_thinking|>/<|content_text|>/<|content_invoke_tool_json|>payload<|end_message|>...<|content_model_end_sampling|>`
public final class Inkling2FrameStreamParser {
    private enum FrameKind { case thinking, text, toolJSON, toolText }
    private enum State {
        case between
        case header([Int])
        case payload(FrameKind, String, [Int])
        case finished
    }

    private let tokenizer: LocalInkling2Tokenizer
    private let idMessageModel: Int
    private let idEndMessage: Int
    private let idEndSampling: Int
    private let kindMap: [Int: FrameKind]
    private var state: State = .between

    public private(set) var fullReasoning: String = ""
    public private(set) var fullContent: String = ""
    public private(set) var toolCalls: [Inkling2ToolCall] = []

    public init(tokenizer: LocalInkling2Tokenizer) {
        self.tokenizer = tokenizer
        self.idMessageModel = tokenizer.convertTokenToId("<|message_model|>") ?? 200_002
        self.idEndMessage = tokenizer.convertTokenToId("<|end_message|>") ?? 200_004
        self.idEndSampling = tokenizer.convertTokenToId("<|content_model_end_sampling|>") ?? 200_006
        var km: [Int: FrameKind] = [:]
        if let id = tokenizer.convertTokenToId("<|content_thinking|>") { km[id] = .thinking }
        if let id = tokenizer.convertTokenToId("<|content_text|>") { km[id] = .text }
        if let id = tokenizer.convertTokenToId("<|content_invoke_tool_json|>") { km[id] = .toolJSON }
        if let id = tokenizer.convertTokenToId("<|content_invoke_tool_text|>") { km[id] = .toolText }
        self.kindMap = km
    }

    @discardableResult
    public func push(token: Int) -> Inkling2StreamDelta? {
        if token == idEndSampling {
            state = .finished
            return nil
        }
        switch state {
        case .finished:
            return nil
        case .between:
            if token == idMessageModel {
                state = .header([])
                return nil
            }
            if let kind = kindMap[token] {
                state = .payload(kind, "", [])
                return nil
            }
            // Fallback raw text outside frames
            let piece = tokenizer.decode(tokenIds: [token], skipSpecialTokens: true)
            if !piece.isEmpty {
                fullContent += piece
                return .content(piece)
            }
            return nil
        case .header(var hdr):
            if let kind = kindMap[token] {
                let name = tokenizer.decode(tokenIds: hdr, skipSpecialTokens: false)
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                state = .payload(kind, name, [])
                return nil
            }
            if token == idEndMessage {
                state = .between
                return nil
            }
            hdr.append(token)
            state = .header(hdr)
            return nil
        case .payload(let kind, let name, var buf):
            if token == idEndMessage {
                state = .between
                if kind == .toolJSON || kind == .toolText {
                    let rawArgs = tokenizer.decode(tokenIds: buf, skipSpecialTokens: true)
                        .trimmingCharacters(in: .whitespacesAndNewlines)
                    var resolvedName = name
                    var resolvedArgs = rawArgs
                    if kind == .toolJSON,
                        let rawData = rawArgs.data(using: .utf8),
                        let obj = (try? JSONSerialization.jsonObject(with: rawData)) as? [String: Any]
                    {
                        if resolvedName.isEmpty, let fnName = obj["name"] as? String, !fnName.isEmpty {
                            resolvedName = fnName
                        }
                        if let innerArgs = obj["args"] ?? obj["arguments"] {
                            if let innerStr = innerArgs as? String {
                                resolvedArgs = innerStr
                            } else if JSONSerialization.isValidJSONObject(innerArgs),
                                let innerData = try? JSONSerialization.data(withJSONObject: innerArgs, options: [.sortedKeys]),
                                let innerStr = String(data: innerData, encoding: .utf8)
                            {
                                resolvedArgs = innerStr
                            }
                        }
                    }
                    let call = Inkling2ToolCall(
                        id: "call_\(UUID().uuidString.prefix(8))",
                        name: resolvedName.isEmpty ? "tool" : resolvedName,
                        arguments: resolvedArgs
                    )
                    toolCalls.append(call)
                    return .toolCall(call)
                }
                return nil
            }
            if token == idMessageModel {
                state = .header([])
                return nil
            }
            buf.append(token)
            state = .payload(kind, name, buf)
            switch kind {
            case .thinking:
                let piece = tokenizer.decode(tokenIds: [token], skipSpecialTokens: true)
                if !piece.isEmpty { fullReasoning += piece; return .reasoning(piece) }
            case .text:
                let piece = tokenizer.decode(tokenIds: [token], skipSpecialTokens: true)
                if !piece.isEmpty { fullContent += piece; return .content(piece) }
            case .toolJSON, .toolText:
                break
            }
            return nil
        }
    }

    public func parsedMessage() -> Inkling2ParsedMessage {
        Inkling2ParsedMessage(
            reasoningContent: fullReasoning,
            content: fullContent,
            toolCalls: toolCalls
        )
    }
}

// MARK: - Zero-Broken-JSON Grammar Constrainer (XGrammar + "x-order" Fix apple/coreai-models#393)

public final class Inkling2JSONGrammar {
    private let grammarTokenizer: GrammarTokenizer
    private let constraint: GrammarConstraint

    public init(tokenizer: LocalInkling2Tokenizer, rawJSONSchema: String) throws {
        let normalizedSchema = try Self.sortSchemaPropertiesByXOrder(rawJSONSchema)
        let extracted = TokenizerVocabExtractor.extractForGrammar(from: tokenizer)
        let eosId = Int32(tokenizer.convertTokenToId("<|end_message|>") ?? Inkling2AppleRuntimeInfo.stopSamplingTokenId)
        self.grammarTokenizer = try GrammarTokenizer(
            vocab: extracted.vocab, vocabType: extracted.vocabType, eosTokenId: eosId
        )
        self.constraint = try GrammarConstraint(
            tokenizer: grammarTokenizer, jsonSchema: normalizedSchema,
            fastForward: false, hostTokenizer: nil
        )
    }

    /// Workaround for `apple/coreai-models#393`: recursively re-orders JSON Schema `properties`
    /// according to `"x-order"` (or deterministic alphabetical order) so XGrammar emits keys in
    /// the exact sequence expected by Swift `Codable` / `FoundationModels.GenerationSchema`.
    public static func sortSchemaPropertiesByXOrder(_ schemaString: String) throws -> String {
        guard let data = schemaString.data(using: .utf8),
            let obj = try JSONSerialization.jsonObject(with: data) as? [String: Any]
        else {
            return schemaString
        }
        return serializeOrdered(obj)
    }

    private static func serializeOrdered(_ value: Any) -> String {
        if let dict = value as? [String: Any] {
            let keys = Array(dict.keys).sorted()
            if let props = dict["properties"] as? [String: Any],
                let order = dict["x-order"] as? [String]
            {
                let orderedProps = order.filter { props[$0] != nil }
                    + props.keys.filter { !order.contains($0) }.sorted()
                var pairs: [String] = []
                for k in keys where k != "x-order" {
                    let kJson = encodeJSONString(k)
                    if k == "properties" {
                        let propPairs = orderedProps.map { pk in
                            "\(encodeJSONString(pk)):\(serializeOrdered(props[pk]!))"
                        }
                        pairs.append("\(kJson):{\(propPairs.joined(separator: ","))}")
                    } else {
                        pairs.append("\(kJson):\(serializeOrdered(dict[k]!))")
                    }
                }
                return "{\(pairs.joined(separator: ","))}"
            }
            let pairs = keys.map { "\(encodeJSONString($0)):\(serializeOrdered(dict[$0]!))" }
            return "{\(pairs.joined(separator: ","))}"
        }
        if let arr = value as? [Any] {
            return "[\(arr.map(serializeOrdered).joined(separator: ","))]"
        }
        if let s = value as? String { return encodeJSONString(s) }
        if let b = value as? Bool { return b ? "true" : "false" }
        if let n = value as? NSNumber {
            if CFGetTypeID(n) == CFBooleanGetTypeID() { return n.boolValue ? "true" : "false" }
            return n.stringValue
        }
        return "null"
    }

    private static func encodeJSONString(_ s: String) -> String {
        guard let data = try? JSONEncoder().encode(s), let str = String(data: data, encoding: .utf8)
        else { return "\"\(s)\"" }
        return str
    }

    /// Applies the active XGrammar bitmask directly to `[V]` FP32 logits (setting disallowed tokens to `-inf`).
    public func maskLogits(_ logits: MLXArray) throws -> (masked: MLXArray, isTerminated: Bool) {
        let res = try constraint.computeMask()
        if res.isTerminated {
            return (logits, true)
        }
        guard res.needsApply, !res.mask.isEmpty else {
            return (logits, false)
        }
        let v = logits.dim(-1)
        var scores = logits.asType(.float32).asArray(Float.self)
        let bitmask = res.mask
        let limit = min(v, bitmask.count * 32)
        for tid in 0 ..< limit {
            let word = bitmask[tid >> 5]
            let bit = Int32(1) &<< (tid & 31)
            if (word & bit) == 0 {
                scores[tid] = -Float.infinity
            }
        }
        return (MLXArray(scores), false)
    }

    public func commit(tokenId: Int) throws -> Bool {
        let res = try constraint.commitToken(Int32(tokenId))
        return res.isTerminated
    }

    public func rollback(_ count: Int) throws {
        try constraint.rollback(Int32(count))
    }
}

// MARK: - Prompt Builder Helper

public enum Inkling2PromptBuilder {
    /// Builds Inkling 2 chat prompt token IDs using `chat_template.jinja`, with float
    /// `reasoningEffort` (`0.0`..`1.0`) and optional vision `<|image_pad|>` token splicing.
    public static func buildChatPrompt(
        tokenizer: LocalInkling2Tokenizer,
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]? = nil,
        reasoningEffort: Float = 0.5,
        imageGridCount: Int? = nil,
        imageTokenId: Int = 200_054
    ) -> [Int] {
        // Exact Inkling 2 wire-format matching upstream `chat_template.jinja` character-for-character!
        // Note: `swift-transformers` ignores `additionalContext["reasoning_effort"]` on Inkling 2's Jinja template
        // and silently defaults to 0.9, so building the canonical wire tokens directly guarantees exact effort control!
        let effortStr: String
        if reasoningEffort <= 0.05 {
            effortStr = "0"
        } else {
            let clamped = min(max(reasoningEffort, 0.0), 0.99)
            effortStr = String(format: "%g", clamped)
        }
        let effortBlock = "<|message_system|><|content_text|>Thinking effort level: \(effortStr)<|end_message|>"
        var raw = ""
        if let tools, !tools.isEmpty,
            let tData = try? JSONSerialization.data(withJSONObject: tools, options: [.sortedKeys]),
            let tStr = String(data: tData, encoding: .utf8)
        {
            raw += "<|message_system|>tool_declare<|content_xml|>\(tStr)<|end_message|>"
        }
        var effortEmitted = false
        for msg in messages {
            let role = (msg["role"] as? String) ?? "user"
            let content = (msg["content"] as? String) ?? ""
            if !effortEmitted && role != "system" {
                raw += effortBlock
                effortEmitted = true
            }
            if role == "system" {
                raw += "<|message_system|><|content_text|>\(content)<|end_message|>"
            } else if role == "user" {
                if content.contains("<|image_pad|>") {
                    let clean = content.replacingOccurrences(of: "<|image_pad|>\n", with: "")
                        .replacingOccurrences(of: "<|image_pad|>", with: "")
                    raw += "<|message_user|><|content_image|><|unused_200054|><|end_message|>"
                    if !clean.isEmpty {
                        raw += "<|message_user|><|content_text|>\(clean)<|end_message|>"
                    }
                } else {
                    raw += "<|message_user|><|content_text|>\(content)<|end_message|>"
                }
            } else if role == "assistant" {
                let tcWire = (msg["tool_calls_wire"] as? String) ?? ""
                if !content.isEmpty {
                    raw += "<|message_model|><|content_text|>\(content)<|end_message|>"
                }
                if !tcWire.isEmpty {
                    raw += tcWire
                }
                raw += "<|content_model_end_sampling|>"
            } else if role == "tool" {
                let name = (msg["name"] as? String) ?? ""
                if content.contains("<|image_pad|>") {
                    let clean = content.replacingOccurrences(of: "<|image_pad|>\n", with: "")
                        .replacingOccurrences(of: "<|image_pad|>", with: "")
                    raw += "<|message_tool|>\(name)<|content_image|><|unused_200054|><|end_message|>"
                    if !clean.isEmpty {
                        raw += "<|message_tool|>\(name)<|content_text|>\(clean)<|end_message|>"
                    }
                } else {
                    raw += "<|message_tool|>\(name)<|content_text|>\(content)<|end_message|>"
                }
            }
        }
        if !effortEmitted {
            raw += effortBlock
        }
        let ids = tokenizer.encode(text: raw, addSpecialTokens: false)
        return spliceImageTokens(ids, count: imageGridCount, imageTokenId: imageTokenId)
    }

    private static func spliceImageTokens(_ ids: [Int], count: Int?, imageTokenId: Int) -> [Int] {
        guard let count, count > 0 else { return ids }
        if ids.contains(imageTokenId) {
            var expanded: [Int] = []
            expanded.reserveCapacity(ids.count + count)
            var done = false
            for id in ids {
                if id == imageTokenId && !done {
                    expanded.append(contentsOf: Array(repeating: imageTokenId, count: count))
                    done = true
                } else {
                    expanded.append(id)
                }
            }
            return expanded
        }
        // Prepend image pads right after the first `<|content_text|>` user token if no placeholder existed
        return Array(repeating: imageTokenId, count: count) + ids
    }
}
