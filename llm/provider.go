package llm

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"
)

// EventType identifies the kind of streaming event from the LLM.
type EventType int

const (
	EventTextDelta EventType = iota
	EventToolCallStart
	EventToolCallDelta
	EventToolCallDone
	EventDone
	EventError
	// EventThinkingBlock is emitted when the model returns an extended-thinking
	// block. The runtime must echo these back in subsequent turns verbatim.
	EventThinkingBlock
)

// ImageContent holds image data for multimodal messages. MimeType
// "application/pdf" is carried as a PDF document (not an image) by
// providers that support it (e.g. Anthropic emits a `document` block);
// providers without PDF support report a clear error or placeholder
// instead of silently mishandling the bytes.
type ImageContent struct {
	MimeType string // "image/jpeg", "image/png", "application/pdf", etc.
	Data     []byte // raw bytes
}

// Message represents a conversation message.
// ThinkingBlock holds an opaque thinking/reasoning block returned by models
// that support extended thinking (e.g. Anthropic with thinking enabled,
// DeepSeek-v4-pro). The Signature field is the provider-supplied integrity
// token that must be echoed back verbatim in subsequent turns.
type ThinkingBlock struct {
	Thinking  string `json:"thinking"`
	Signature string `json:"signature,omitempty"`
}

type Message struct {
	Role           string          `json:"role"` // "user", "assistant", "system"
	Content        string          `json:"content,omitempty"`
	Images         []ImageContent  `json:"-"` // image attachments (not serialized)
	ToolCalls      []ToolCall      `json:"tool_calls,omitempty"`
	ToolCallID     string          `json:"tool_call_id,omitempty"`    // for tool results
	IsError        bool            `json:"is_error,omitempty"`        // for tool results
	ThinkingBlocks []ThinkingBlock `json:"thinking_blocks,omitempty"` // echoed back for thinking-mode models
	// CacheControl requests a cache breakpoint on the final cacheable block of
	// this logical message. Nil means no explicit breakpoint.
	CacheControl *CacheControl `json:"cache_control,omitempty"`
}

// ToolCall represents a tool invocation requested by the LLM.
type ToolCall struct {
	ID    string          `json:"id"`
	Name  string          `json:"name"`
	Input json.RawMessage `json:"input"`
	// ThoughtSignature is the opaque signature a Gemini thinking model
	// attaches to a function call. Gemini 3 requires it back on the
	// function calls of the turn in progress. Other providers ignore it.
	ThoughtSignature []byte `json:"thought_signature,omitempty"`
}

// ToolDef defines a tool for the LLM.
type ToolDef struct {
	Name         string          `json:"name"`
	Description  string          `json:"description"`
	Parameters   json.RawMessage `json:"parameters"` // JSON Schema
	CacheControl *CacheControl   `json:"cache_control,omitempty"`
}

// CacheControl is provider-neutral prompt-cache metadata. Type is currently
// "ephemeral"; TTL is empty/"5m" or "1h".
type CacheControl struct {
	Type string `json:"type"`
	TTL  string `json:"ttl,omitempty"`
}

// Diagnostic describes a single normalization or clamping event emitted
// by NormalizeToolSchema or per-provider reasoning mapping. The runtime
// logs these via slog; they are advisory, not fatal.
type Diagnostic struct {
	ToolName string // empty for non-tool diagnostics (e.g., reasoning)
	Field    string // dotted JSON path: "properties.url.format" — empty for whole-tool actions
	Action   string // "stripped" | "rewritten" | "rejected" | "clamped" | "ignored"
	Reason   string // human-readable; safe to log
}

// SystemPromptPart is one segment of the system prompt. Providers that
// support prompt caching attach a cache marker to parts where Cache=true;
// providers that don't simply concatenate Text fields together.
type SystemPromptPart struct {
	Text string
	// Cache requests that the prefix up to and including this part be cached.
	// Anthropic-only; ignored elsewhere.
	Cache        bool
	CacheControl *CacheControl
}

// ReasoningMode is the unified reasoning/thinking knob across providers.
// Zero value (ReasoningOff) means no extended reasoning — safe default
// for existing call sites that don't set the field. Each provider maps
// this to its native config (Anthropic thinking budget, OpenAI
// reasoning_effort, Gemini ThinkingConfig).
type ReasoningMode string

const (
	ReasoningOff    ReasoningMode = ""
	ReasoningLow    ReasoningMode = "low"
	ReasoningMedium ReasoningMode = "medium"
	ReasoningHigh   ReasoningMode = "high"
)

// NativeReasoningConfig preserves an inbound provider reasoning request when
// Harness is used as a protocol proxy. A nil config means the client omitted
// the provider's reasoning controls; this is deliberately different from an
// explicit disabled config because some models think by default.
//
// Type is "adaptive", "enabled", or "disabled". BudgetTokens applies to
// enabled thinking and Effort is one of "low", "medium", "high", or "max".
// Providers that cannot represent the requested semantics must reject the
// request instead of silently changing it.
type NativeReasoningConfig struct {
	Type         string
	BudgetTokens int64
	Effort       string
	Display      string
	// OutputFormat is the provider-native structured-output format object.
	// It is kept as JSON so a protocol proxy can preserve schemas without
	// forcing provider-specific types into the portable llm package.
	OutputFormat json.RawMessage
}

// Enabled reports whether the client explicitly requested reasoning.
func (c *NativeReasoningConfig) Enabled() bool {
	return c != nil && (c.Type == "adaptive" || c.Type == "enabled")
}

// ParseReasoningMode parses a config string into a ReasoningMode.
// Accepts "" or "off" for ReasoningOff; "low", "medium", "high" for
// the named levels. Case-sensitive. Returns an error for unknown values.
func ParseReasoningMode(s string) (ReasoningMode, error) {
	switch s {
	case "", "off":
		return ReasoningOff, nil
	case "low":
		return ReasoningLow, nil
	case "medium":
		return ReasoningMedium, nil
	case "high":
		return ReasoningHigh, nil
	default:
		return ReasoningOff, fmt.Errorf("unknown reasoning mode %q (want off|low|medium|high)", s)
	}
}

// ChatRequest is the input to a streaming chat call.
// CallRoute identifies the constructed provider client for local admission and
// accounting. It is not sent to the provider. Destination must distinguish
// custom endpoints from explicitly named provider defaults.
type CallRoute struct {
	Provider    string `json:"provider"`
	Destination string `json:"destination"`
}

type ChatRequest struct {
	Route CallRoute `json:"-"`

	Model       string
	Messages    []Message
	Tools       []ToolDef
	MaxTokens   int
	Temperature float64
	// TemperatureSet distinguishes an omitted sampling parameter from an
	// explicit zero, which is material when proxying an existing API request.
	TemperatureSet bool
	SystemPrompt   string
	// SystemPromptParts, when non-empty, replaces SystemPrompt. Providers
	// that support caching emit one block per part, attaching cache markers
	// per Cache flag. Providers that don't support caching concatenate
	// Text fields with "\n" separators.
	SystemPromptParts []SystemPromptPart
	// CacheLastMessage requests that the final block of the final user
	// message also be cache-marked. Anthropic-only; ignored elsewhere.
	CacheLastMessage bool
	// CacheControl enables provider-level automatic prompt caching.
	CacheControl *CacheControl
	// SessionID is routing metadata only and is not sent to providers.
	SessionID string
	Reasoning ReasoningMode // zero value = ReasoningOff; safe default
	// NativeReasoning takes precedence over the portable Reasoning knob and
	// preserves exact inbound proxy semantics, including omitted vs disabled.
	NativeReasoning *NativeReasoningConfig
}

// Usage tracks token usage.
// InputTokens is total input including cached input. Cache counters are
// subsets used for pricing/analysis and must not be added again for context.
type Usage struct {
	InputTokens              int `json:"input_tokens"`
	OutputTokens             int `json:"output_tokens"`
	CacheCreationInputTokens int `json:"cache_creation_input_tokens,omitempty"`
	CacheReadInputTokens     int `json:"cache_read_input_tokens,omitempty"`
}

// ChatEvent is a single streaming event from the LLM.
type ChatEvent struct {
	Type          EventType
	Text          string
	ToolCall      *ToolCall
	ThinkingBlock *ThinkingBlock // populated on EventThinkingBlock
	Usage         *Usage
	Error         error
	// StopReason carries the provider's terminal stop reason on EventDone
	// ("end_turn", "tool_use", "max_tokens", "refusal", ...). Empty when
	// the provider doesn't report one. StopReasonRefusal is the value the
	// runtime branches on: Claude Fable 5 safety classifiers decline a
	// request with HTTP 200 + stop_reason=refusal and empty content —
	// without surfacing it the turn looks like a silent empty success.
	StopReason string
	// StopCategory is the refusal policy category from stop_details
	// ("cyber", "bio", "reasoning_extraction"); informational only and
	// may be empty even on a refusal.
	StopCategory string
}

// StopReasonRefusal is the StopReason value for safety-classifier and
// model-initiated refusals (Claude Fable 5+).
const StopReasonRefusal = "refusal"

// ModelInfo describes an available model.
type ModelInfo struct {
	ID       string
	Name     string
	Provider string
}

// LLMProvider is the interface for all LLM backends.
type LLMProvider interface {
	ChatStream(ctx context.Context, req ChatRequest) (<-chan ChatEvent, error)
	Models() []ModelInfo
	// NormalizeToolSchema rewrites tool JSON Schemas to the subset the
	// provider accepts. Returns the normalized tool list (input order
	// preserved) and a diagnostic per stripped/rewritten/rejected field.
	// Implementations must be deterministic — same input → same output
	// in the same diagnostic order — to preserve prompt cache stability.
	NormalizeToolSchema(tools []ToolDef) ([]ToolDef, []Diagnostic)
}

// NonStreamingProvider is an optional capability some providers implement
// alongside ChatStream. The runtime type-asserts to it when a stream
// dies mid-flight (some tokens received, then EventError before
// EventDone) and retries the same request as a non-streaming call —
// the partial output is discarded so the prompt cache prefix stays
// byte-identical to what would have been there on a clean stream.
//
// Returns the events the provider would have emitted on a successful
// stream (text deltas, tool_call_start, tool_call_done, done with
// usage). Caller drains the channel as it would for ChatStream;
// channel closes when complete.
type NonStreamingProvider interface {
	ChatNonStreaming(ctx context.Context, req ChatRequest) (<-chan ChatEvent, error)
}

// PromptCachingProvider is an optional capability interface: providers
// that implement Anthropic-style explicit prompt caching (cache_control
// breakpoints, CacheLastMessage) declare it here. The runtime gates
// caching on this capability rather than on the provider's configured
// NAME — a user-named provider block ("platformai", "bedrock", any
// relay) wrapping an Anthropic-shaped API must still get caching;
// matching the name string alone silently disabled it for every
// renamed provider.
type PromptCachingProvider interface {
	SupportsPromptCaching() bool
}

// ParseProviderModel splits "provider/model" into (provider, model).
// If no slash is present, returns ("", name) and the caller should use a default.
func ParseProviderModel(name string) (provider, model string) {
	parts := strings.SplitN(name, "/", 2)
	if len(parts) == 2 {
		return parts[0], parts[1]
	}
	return "", name
}

// concatSystemPromptParts joins parts back into a single string with "\n"
// separators. Used by every provider that doesn't implement caching.
// Empty Text fields are skipped. Returns "" for a nil/empty slice.
func concatSystemPromptParts(parts []SystemPromptPart) string {
	if len(parts) == 0 {
		return ""
	}
	var nonEmpty []string
	for _, p := range parts {
		if p.Text != "" {
			nonEmpty = append(nonEmpty, p.Text)
		}
	}
	return strings.Join(nonEmpty, "\n")
}

// JoinSystemPromptParts is the exported variant of concatSystemPromptParts
// for callers outside the llm package (e.g., agent runtime token estimation
// that needs the joined string for tokens.Estimate).
func JoinSystemPromptParts(parts []SystemPromptPart) string {
	return concatSystemPromptParts(parts)
}

// ProviderOptions holds connection details for creating an LLM provider.
// Kept here so consumers can pass a single struct around even though the
// concrete provider constructors live in subpackages
// (harness/providers/{anthropic,openai,gemini,litellm,openrouter}). Each
// subpackage's New() takes the relevant fields directly.
type ProviderOptions struct {
	APIKey  string
	BaseURL string
	Kind    string // "anthropic" | "openai" | "openai-compatible" | "local" | "gemini"
}

// CurrentTurn is the index of the last user message that is not a tool
// result: the turn in progress (its tool loop included) starts there.
// Providers whose reasoning tokens are only valid within the turn they were
// made in (signed thinking, thought signatures) use it.
func CurrentTurn(msgs []Message) int {
	for i := len(msgs) - 1; i >= 0; i-- {
		if msgs[i].Role == "user" && msgs[i].ToolCallID == "" {
			return i
		}
	}
	return 0
}
