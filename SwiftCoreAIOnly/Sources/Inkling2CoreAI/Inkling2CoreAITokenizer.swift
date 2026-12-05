import Foundation
import Tokenizers

public final class CoreAIInkling2Tokenizer: @unchecked Sendable {
    private let base: any Tokenizers.Tokenizer

    public init(base: any Tokenizers.Tokenizer) {
        self.base = base
    }

    public static func load(from directory: URL) async throws -> CoreAIInkling2Tokenizer {
        let tok = try await AutoTokenizer.from(modelFolder: directory)
        return CoreAIInkling2Tokenizer(base: tok)
    }

    public func encode(text: String, addSpecialTokens: Bool = false) -> [Int] {
        base.encode(text: text, addSpecialTokens: addSpecialTokens)
    }

    public func decode(tokenIds: [Int], skipSpecialTokens: Bool = false) -> String {
        base.decode(tokens: tokenIds, skipSpecialTokens: skipSpecialTokens)
    }

    public func convertTokenToId(_ token: String) -> Int? {
        base.convertTokenToId(token)
    }
}

public struct CoreAIToolCall: Codable, Sendable {
    public let id: String
    public let name: String
    public let arguments: String
}

public struct CoreAIParsedMessage: Codable, Sendable {
    public let reasoningContent: String
    public let content: String
    public let toolCalls: [CoreAIToolCall]
}

public enum CoreAIStreamDelta: Sendable {
    case reasoning(String)
    case content(String)
    case toolCall(CoreAIToolCall)
}

/// Token-aware Inkling 2 frame parser with UTF-8 multi-byte safe O(1) incremental streaming
/// (zero broken Cyrillic/emoji surrogate splits across SSE chunks, zero O(N^2) history re-decode!).
public final class CoreAIFrameStreamParser {
    private enum FrameKind { case thinking, text, toolJSON, toolText }
    private enum State {
        case between
        case header([Int])
        /// For `.thinking`/`.text`: O(1) anchor-window incremental state (`anchor`, `anchorText`, `pending`).
        /// For `.toolJSON`/`.toolText`: accumulates `pending` and decodes once at `<|end_message|>`.
        case payload(FrameKind, String, [Int], String, [Int])
        case finished
    }

    private let tokenizer: CoreAIInkling2Tokenizer
    private let idMessageModel: Int
    private let idEndMessage: Int
    private let idEndSampling: Int
    private let kindMap: [Int: FrameKind]
    private var state: State = .between

    public private(set) var fullReasoning: String = ""
    public private(set) var fullContent: String = ""
    public private(set) var toolCalls: [CoreAIToolCall] = []

    public init(tokenizer: CoreAIInkling2Tokenizer, startInTextContent: Bool = false) {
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
        if startInTextContent {
            self.state = .payload(.text, "", [], "", [])
        }
    }

    /// O(1) anchor-window UTF-8 safe incremental decode (decodes only `anchor + pending` <= ~8 tokens,
    /// using UTF-8 byte-prefix slicing so Cyrillic, emoji, skin-tone/ZWJ sequences, and BPE spaces are 100% exact).
    private func flushDeltaO1(
        anchor: [Int],
        anchorText: String,
        pending: [Int]
    ) -> (delta: String, newAnchor: [Int], newAnchorText: String, newPending: [Int]) {
        let window = anchor.isEmpty ? pending : (anchor + pending)
        let combined = tokenizer.decode(tokenIds: window, skipSpecialTokens: true)
        if combined.hasSuffix("\u{FFFD}") && pending.count < 8 {
            return ("", anchor, anchorText, pending)
        }
        let piece: String
        if anchor.isEmpty {
            piece = combined
        } else if combined.utf8.starts(with: anchorText.utf8) {
            let cut = combined.utf8.index(combined.utf8.startIndex, offsetBy: anchorText.utf8.count)
            piece = String(decoding: combined.utf8[cut...], as: UTF8.self)
        } else {
            // Rare fallback if a special/control token alters anchor prefix
            piece = tokenizer.decode(tokenIds: pending, skipSpecialTokens: true)
        }
        if piece.isEmpty {
            return ("", anchor, anchorText, [])
        }
        let nextAnchorText = tokenizer.decode(tokenIds: pending, skipSpecialTokens: true)
        if !nextAnchorText.isEmpty && !nextAnchorText.contains("\u{FFFD}") {
            return (piece, pending, nextAnchorText, [])
        }
        // Keep combined window capped if pending alone has replacement markers
        if anchor.count + pending.count <= 8 && !combined.contains("\u{FFFD}") {
            return (piece, window, combined, [])
        }
        return (piece, anchor, anchorText, [])
    }

    @discardableResult
    public func push(token: Int) -> CoreAIStreamDelta? {
        if token == idEndSampling {
            state = .finished
            return nil
        }
        switch state {
        case .finished:
            return nil
        case .between:
            if token == idMessageModel { state = .header([]); return nil }
            if let kind = kindMap[token] { state = .payload(kind, "", [], "", []); return nil }
            let piece = tokenizer.decode(tokenIds: [token], skipSpecialTokens: true)
            if !piece.isEmpty && piece != "\u{FFFD}" {
                fullContent += piece
                return .content(piece)
            }
            return nil
        case .header(var hdr):
            if let kind = kindMap[token] {
                let name = tokenizer.decode(tokenIds: hdr, skipSpecialTokens: false)
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                state = .payload(kind, name, [], "", [])
                return nil
            }
            if token == idEndMessage { state = .between; return nil }
            hdr.append(token)
            state = .header(hdr)
            return nil
        case .payload(let kind, let name, let anchor, let anchorText, var pending):
            if token == idEndMessage {
                state = .between
                if kind == .toolJSON || kind == .toolText {
                    let rawArgs = tokenizer.decode(tokenIds: pending, skipSpecialTokens: true)
                        .trimmingCharacters(in: .whitespacesAndNewlines)
                    var resolvedName = name
                    var resolvedArgs = rawArgs
                    // Unwrap Inkling-2 native `{"name":"fn","args":{...}}` envelope into clean OpenAI `arguments` JSON!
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
                    let call = CoreAIToolCall(
                        id: "call_\(UUID().uuidString.prefix(8))",
                        name: resolvedName.isEmpty ? "tool" : resolvedName,
                        arguments: resolvedArgs
                    )
                    toolCalls.append(call)
                    return .toolCall(call)
                }
                return nil
            }
            if token == idMessageModel { state = .header([]); return nil }
            pending.append(token)
            switch kind {
            case .thinking:
                let (piece, nAnc, nAncTxt, nPend) = flushDeltaO1(anchor: anchor, anchorText: anchorText, pending: pending)
                state = .payload(kind, name, nAnc, nAncTxt, nPend)
                if !piece.isEmpty { fullReasoning += piece; return .reasoning(piece) }
            case .text:
                let (piece, nAnc, nAncTxt, nPend) = flushDeltaO1(anchor: anchor, anchorText: anchorText, pending: pending)
                state = .payload(kind, name, nAnc, nAncTxt, nPend)
                if !piece.isEmpty { fullContent += piece; return .content(piece) }
            case .toolJSON, .toolText:
                state = .payload(kind, name, anchor, anchorText, pending)
            }
            return nil
        }
    }

    public func parsedMessage() -> CoreAIParsedMessage {
        CoreAIParsedMessage(reasoningContent: fullReasoning, content: fullContent, toolCalls: toolCalls)
    }
}

public enum CoreAIPromptBuilder {
    public static let imageTokenId = 200_054
    public static let endSamplingTokenId = 200_006

    public static func buildChatPrompt(
        tokenizer: CoreAIInkling2Tokenizer,
        userPrompt: String,
        systemPrompt: String? = nil,
        reasoningEffort: Float = 0.0,
        imageGridCount: Int? = nil
    ) -> [Int] {
        var msgs: [[String: String]] = []
        if let sys = systemPrompt, !sys.isEmpty {
            msgs.append(["role": "system", "content": sys])
        }
        msgs.append(["role": "user", "content": imageGridCount != nil ? "<|image_pad|>\n\(userPrompt)" : userPrompt])
        return buildChatPrompt(
            tokenizer: tokenizer, messages: msgs, tools: nil,
            reasoningEffort: reasoningEffort, imageGridCount: imageGridCount
        )
    }

    /// Multi-turn Inkling-2 wire-format prompt builder matching upstream `chat_template.jinja`
    /// with float `reasoningEffort`, XML tool declarations, and `<|image_pad|>` expansion.
    public static func buildChatPrompt(
        tokenizer: CoreAIInkling2Tokenizer,
        messages: [[String: String]],
        tools: [[String: Any]]? = nil,
        reasoningEffort: Float = 0.5,
        imageGridCount: Int? = nil,
        imageGridCounts: [Int] = [],
        prefillDirectContent: Bool = false
    ) -> [Int] {
        let effortStr: String
        if reasoningEffort <= 0.05 {
            effortStr = "0"
        } else {
            effortStr = String(format: "%g", min(max(reasoningEffort, 0.0), 0.99))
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
            let role = msg["role"] ?? "user"
            let content = msg["content"] ?? ""
            if !effortEmitted && role != "system" {
                raw += effortBlock
                effortEmitted = true
            }
            if role == "system" {
                raw += "<|message_system|><|content_text|>\(content)<|end_message|>"
            } else if role == "user" || role == "tool" {
                let name = (role == "tool") ? (msg["name"] ?? "") : ""
                let rtok = (role == "tool") ? "<|message_tool|>\(name)" : "<|message_user|>"
                if content.contains("<|image_pad|>") {
                    let imgCount = max(1, content.components(separatedBy: "<|image_pad|>").count - 1)
                    let clean = content.replacingOccurrences(of: "<|image_pad|>\n", with: "")
                        .replacingOccurrences(of: "<|image_pad|>", with: "")
                    for _ in 0 ..< imgCount {
                        raw += "\(rtok)<|content_image|><|unused_200054|><|end_message|>"
                    }
                    if !clean.isEmpty {
                        raw += "\(rtok)<|content_text|>\(clean)<|end_message|>"
                    }
                } else {
                    raw += "\(rtok)<|content_text|>\(content)<|end_message|>"
                }
            } else if role == "assistant" {
                let tcWire = msg["tool_calls_wire"] ?? ""
                if !content.isEmpty {
                    raw += "<|message_model|><|content_text|>\(content)<|end_message|>"
                }
                if !tcWire.isEmpty {
                    raw += tcWire
                }
                raw += "<|content_model_end_sampling|>"
            }
        }
        if !effortEmitted { raw += effortBlock }
        if prefillDirectContent {
            raw += "<|message_model|><|content_text|>"
        }
        let ids = tokenizer.encode(text: raw, addSpecialTokens: false)
        let counts: [Int] = !imageGridCounts.isEmpty
            ? imageGridCounts
            : ((imageGridCount ?? 0) > 0 ? [imageGridCount!] : [])
        guard !counts.isEmpty else { return ids }
        var expanded: [Int] = []
        expanded.reserveCapacity(ids.count + counts.reduce(0, +))
        var cursor = 0
        for id in ids {
            if id == imageTokenId && cursor < counts.count {
                expanded.append(contentsOf: Array(repeating: imageTokenId, count: max(1, counts[cursor])))
                cursor += 1
            } else {
                expanded.append(id)
            }
        }
        if cursor == 0 {
            let prefix = counts.flatMap { Array(repeating: imageTokenId, count: max(1, $0)) }
            return prefix + ids
        }
        return expanded
    }
}
