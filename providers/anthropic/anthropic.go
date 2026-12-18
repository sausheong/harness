package anthropic

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"log/slog"
	"strings"

	anthropic "github.com/anthropics/anthropic-sdk-go"
	"github.com/anthropics/anthropic-sdk-go/option"
	"github.com/anthropics/anthropic-sdk-go/packages/param"
	"github.com/sausheong/harness/llm"
)

// AnthropicProvider implements llm.LLMProvider using the Anthropic Messages API.
type AnthropicProvider struct {
	client anthropic.Client
}

// NewAnthropicProvider creates a new Anthropic LLM provider.
// If baseURL is non-empty, the client points to that endpoint.
func NewAnthropicProvider(apiKey, baseURL string) *AnthropicProvider {
	opts := []option.RequestOption{option.WithAPIKey(apiKey)}
	if baseURL != "" {
		opts = append(opts, option.WithBaseURL(baseURL))
	}
	client := anthropic.NewClient(opts...)
	return &AnthropicProvider{client: client}
}

// NewAnthropicProviderWithOptions creates a provider from Anthropic SDK request
// options, for endpoints NewAnthropicProvider can't express: gateways that want
// a bearer token (option.WithAuthToken) instead of X-Api-Key, or that reject the
// SDK's version header (option.WithHeaderDel("anthropic-version")). The SDK's
// environment defaults (ANTHROPIC_API_KEY, ANTHROPIC_AUTH_TOKEN,
// ANTHROPIC_BASE_URL) still apply first; opts override them.
func NewAnthropicProviderWithOptions(opts ...option.RequestOption) *AnthropicProvider {
	return &AnthropicProvider{client: anthropic.NewClient(opts...)}
}

// SupportsPromptCaching implements llm.PromptCachingProvider: the
// Anthropic Messages API honours cache_control breakpoints regardless
// of what the provider block is named in user config.
func (p *AnthropicProvider) SupportsPromptCaching() bool { return true }

func (p *AnthropicProvider) Models() []llm.ModelInfo {
	return []llm.ModelInfo{
		{ID: "claude-sonnet-4-5-20250514", Name: "Claude Sonnet 4.5", Provider: "anthropic"},
		{ID: "claude-opus-4-0-20250514", Name: "Claude Opus 4", Provider: "anthropic"},
		{ID: "claude-haiku-3-5-20241022", Name: "Claude Haiku 3.5", Provider: "anthropic"},
	}
}

// buildMessageParams assembles the anthropic.MessageNewParams shared by
// ChatStream and ChatNonStreaming. Pure: same input → same output (so a
// stream-fallback non-streaming retry sends the same bytes the streaming
// call did, preserving the prompt cache prefix).
func (p *AnthropicProvider) buildMessageParams(req llm.ChatRequest) anthropic.MessageNewParams {
	msgs := buildAnthropicMessages(req.Messages, req.CacheLastMessage)

	tools := make([]anthropic.ToolUnionParam, 0, len(req.Tools))
	for _, t := range req.Tools {
		tool := anthropic.ToolParam{
			Name:        t.Name,
			Description: anthropic.String(t.Description),
			InputSchema: anthropicInputSchema(t.Parameters),
		}
		if cacheRequested(t.CacheControl) {
			tool.CacheControl = anthropicCacheControl(t.CacheControl)
		}
		tools = append(tools, anthropic.ToolUnionParam{OfTool: &tool})
	}

	maxTokens := int64(req.MaxTokens)
	if maxTokens == 0 {
		maxTokens = 4096
	}
	model := req.Model
	if model == "" {
		model = "claude-sonnet-4-5-20250514"
	}

	params := anthropic.MessageNewParams{
		Model:     anthropic.Model(model),
		MaxTokens: maxTokens,
		Messages:  msgs,
	}
	if cacheRequested(req.CacheControl) {
		params.CacheControl = anthropicCacheControl(req.CacheControl)
	}
	if len(tools) > 0 {
		params.Tools = tools
	}
	if sys := buildAnthropicSystem(req); len(sys) > 0 {
		params.System = sys
	}
	if req.TemperatureSet {
		// Protocol-proxy requests must preserve even an explicit zero. Let the
		// upstream API reject an incompatible client combination unchanged.
		params.Temperature = anthropic.Float(req.Temperature)
	} else if req.Temperature > 0 && !anthropicAdaptiveThinkingOnly(model) {
		// Portable Harness callers retain the provider's compatibility guard:
		// adaptive-only models reject sampling parameters while thinking.
		params.Temperature = anthropic.Float(req.Temperature)
	}
	if native := req.NativeReasoning; native != nil {
		// Proxy mode preserves exactly what the client requested. Do not infer a
		// model default, silently remove sampling controls, or enlarge max_tokens:
		// the upstream should accept or reject the same semantics as a direct call.
		switch native.Type {
		case "adaptive":
			params.Thinking = anthropic.ThinkingConfigParamUnion{
				OfAdaptive: &anthropic.ThinkingConfigAdaptiveParam{
					Display: anthropic.ThinkingConfigAdaptiveDisplay(native.Display),
				},
			}
		case "enabled":
			params.Thinking = anthropic.ThinkingConfigParamUnion{
				OfEnabled: &anthropic.ThinkingConfigEnabledParam{
					BudgetTokens: native.BudgetTokens,
					Display:      anthropic.ThinkingConfigEnabledDisplay(native.Display),
				},
			}
		case "disabled":
			params.Thinking = anthropic.ThinkingConfigParamUnion{
				OfDisabled: &anthropic.ThinkingConfigDisabledParam{},
			}
		}
		if native.Effort != "" {
			params.OutputConfig = anthropic.OutputConfigParam{
				Effort: anthropic.OutputConfigEffort(native.Effort),
			}
		}
		if len(native.OutputFormat) > 0 {
			var format anthropic.JSONOutputFormatParam
			if err := json.Unmarshal(native.OutputFormat, &format); err == nil {
				params.OutputConfig.Format = format
			} else {
				// Decoders are expected to validate this before constructing the
				// request. Keep this defensive diagnostic for direct Harness callers.
				slog.Error("invalid native Anthropic output format", "err", err)
			}
		}
	} else if anthropicAdaptiveThinkingOnly(model) {
		// Fable 5 / Mythos 5 / Opus 4.7+ / Opus 5 / Sonnet 5 reject the
		// legacy enabled+budget_tokens config (400 "thinking.type.enabled
		// is not supported"). They take {type:"adaptive"} plus
		// output_config.effort; sampling params are also removed.
		if req.Reasoning != llm.ReasoningOff {
			params.Thinking = anthropic.ThinkingConfigParamUnion{
				OfAdaptive: &anthropic.ThinkingConfigAdaptiveParam{},
			}
			params.OutputConfig = anthropic.OutputConfigParam{
				Effort: anthropicEffort(req.Reasoning),
			}
			slog.Info("anthropic adaptive thinking",
				"model", model,
				"effort", string(anthropicEffort(req.Reasoning)))
		} else if anthropicThinksBetweenTools(model) {
			// Sonnet 5.5 rejects {type:"disabled"}: its "off" is
			// {type:"between_tools"} (no thinking before responding; the
			// short updates between tool calls come back as thinking blocks).
			params.Thinking = anthropic.ThinkingConfigParamUnion{
				OfBetweenTools: &anthropic.ThinkingConfigBetweenToolsParam{},
			}
		} else if anthropicRejectsDisabledThinking(model) {
			// Opus 5.5 can't turn thinking off: {type:"disabled"} is a 400
			// ("use thinking.type.adaptive and output_config.effort").
			// Adaptive at low effort is the closest accepted "off".
			params.Thinking = anthropic.ThinkingConfigParamUnion{
				OfAdaptive: &anthropic.ThinkingConfigAdaptiveParam{},
			}
			params.OutputConfig = anthropic.OutputConfigParam{
				Effort: anthropic.OutputConfigEffortLow,
			}
		} else if anthropicThinksByDefault(model) {
			// Opus 5 and Sonnet 5 think by default when the thinking
			// param is omitted entirely (unlike Opus 4.7/4.8, Fable 5,
			// and Mythos, where omitting it means no thinking) — so
			// expressing "reasoning off" here requires an explicit
			// {type:"disabled"}. Accepted at effort high or below;
			// our ReasoningMode never asks for more than high.
			params.Thinking = anthropic.ThinkingConfigParamUnion{
				OfDisabled: &anthropic.ThinkingConfigDisabledParam{},
			}
		}
		// Else (Fable 5 / Mythos / Opus 4.7/4.8, reasoning off): omit
		// thinking entirely. Fable 5 and Mythos reject an explicit
		// {type:"disabled"} at any effort; Opus 4.7/4.8 already default
		// to no thinking when the param is omitted, so there's nothing
		// to disable.
	} else if cfg, ok := p.BuildThinkingConfig(model, req.Reasoning); ok {
		required := cfg.BudgetTokens + 4096
		if maxTokens < required {
			maxTokens = required
			params.MaxTokens = maxTokens
		}
		params.Thinking = anthropic.ThinkingConfigParamUnion{
			OfEnabled: &anthropic.ThinkingConfigEnabledParam{
				BudgetTokens: cfg.BudgetTokens,
			},
		}
		slog.Info("anthropic thinking enabled",
			"model", model,
			"budget_tokens", cfg.BudgetTokens,
			"max_tokens", maxTokens)
	} else if req.Reasoning != llm.ReasoningOff {
		slog.Info("reasoning ignored",
			"provider", "anthropic",
			"model", model,
			"requested", string(req.Reasoning),
			"reason", "model does not support thinking")
	}
	return params
}

func (p *AnthropicProvider) ChatStream(ctx context.Context, req llm.ChatRequest) (<-chan llm.ChatEvent, error) {
	params := p.buildMessageParams(req)

	// Create stream
	stream := p.client.Messages.NewStreaming(ctx, params)

	events := make(chan llm.ChatEvent, 100)

	go func() {
		defer close(events)
		defer stream.Close()

		// Track tool calls being built up across events.
		//
		// startInput captures any input that arrives on content_block_start.
		// Canonical Anthropic streams send `{}` here and stream the real
		// input via input_json_delta events, but Anthropic-shaped proxies
		// that route non-Anthropic responses (e.g., platformai routing
		// Gemini-Pro/Flash through an Anthropic API) emit the FULL tool
		// input on content_block_start with NO subsequent deltas — Gemini
		// doesn't natively stream tool arguments. Without capturing it
		// here we'd hand the MCP tool an empty input and the server would
		// reject the JSON-RPC envelope as Bad Request.
		type pendingTC struct {
			id         string
			name       string
			inputJSON  strings.Builder // built from input_json_delta events
			startInput string          // captured from content_block_start (proxy fallback)
		}
		var pendingTools []pendingTC
		var currentBlockType string
		var inputTokens, cacheCreationTokens, cacheReadTokens int64
		var pendingThinking strings.Builder
		var pendingThinkingSignature string

		for stream.Next() {
			event := stream.Current()

			switch event.Type {
			case "message_start":
				u := event.Message.Usage
				inputTokens = u.InputTokens
				cacheCreationTokens = u.CacheCreationInputTokens
				cacheReadTokens = u.CacheReadInputTokens

			case "content_block_start":
				cb := event.ContentBlock
				switch cb.Type {
				case "text":
					currentBlockType = "text"
				case "thinking":
					currentBlockType = "thinking"
					pendingThinking.Reset()
					pendingThinkingSignature = ""
				case "tool_use":
					currentBlockType = "tool_use"
					pending := pendingTC{
						id:   cb.ID,
						name: cb.Name,
					}
					if cb.Input != nil {
						if data, err := json.Marshal(cb.Input); err == nil {
							s := string(data)
							if s != "null" && s != "{}" {
								pending.startInput = s
							}
						}
					}
					pendingTools = append(pendingTools, pending)
					events <- llm.ChatEvent{
						Type: llm.EventToolCallStart,
						ToolCall: &llm.ToolCall{
							ID:   cb.ID,
							Name: cb.Name,
						},
					}
				}

			case "content_block_delta":
				delta := event.Delta
				switch delta.Type {
				case "text_delta":
					events <- llm.ChatEvent{
						Type: llm.EventTextDelta,
						Text: delta.Text,
					}
				case "thinking_delta":
					pendingThinking.WriteString(delta.Thinking)
				case "signature_delta":
					pendingThinkingSignature += delta.Signature
				case "input_json_delta":
					if len(pendingTools) > 0 {
						pendingTools[len(pendingTools)-1].inputJSON.WriteString(delta.PartialJSON)
					}
				}

			case "content_block_stop":
				if currentBlockType == "thinking" {
					events <- llm.ChatEvent{
						Type: llm.EventThinkingBlock,
						ThinkingBlock: &llm.ThinkingBlock{
							Thinking:  pendingThinking.String(),
							Signature: pendingThinkingSignature,
						},
					}
					pendingThinking.Reset()
					pendingThinkingSignature = ""
				}
				if currentBlockType == "tool_use" && len(pendingTools) > 0 {
					// Index in place rather than copying the element: the
					// pendingTC holds a strings.Builder, which must not be
					// copied after first write (vet copylock).
					tc := &pendingTools[len(pendingTools)-1]
					// Prefer streamed deltas (canonical Anthropic). Fall
					// back to start-time input (proxy emitting full input
					// upfront). Default to "{}" so MCP servers receive a
					// valid empty-args envelope rather than null/empty.
					inp := tc.inputJSON.String()
					if inp == "" {
						inp = tc.startInput
					}
					if inp == "" {
						inp = "{}"
					}
					events <- llm.ChatEvent{
						Type: llm.EventToolCallDone,
						ToolCall: &llm.ToolCall{
							ID:    tc.id,
							Name:  tc.name,
							Input: json.RawMessage(inp),
						},
					}
				}
				currentBlockType = ""

			case "message_delta":
				stopReason := string(event.Delta.StopReason)
				stopCategory := string(event.Delta.StopDetails.Category)
				if stopReason == llm.StopReasonRefusal {
					slog.Warn("anthropic refusal stop reason",
						"category", stopCategory,
						"output_tokens", event.Usage.OutputTokens)
				}
				if event.Usage.OutputTokens > 0 || cacheCreationTokens > 0 || cacheReadTokens > 0 || stopReason != "" {
					slog.Info("anthropic stream usage",
						"input_tokens", inputTokens,
						"output_tokens", event.Usage.OutputTokens,
						"cache_creation_input_tokens", cacheCreationTokens,
						"cache_read_input_tokens", cacheReadTokens,
					)
					events <- llm.ChatEvent{
						Type: llm.EventDone,
						Usage: &llm.Usage{
							InputTokens:              int(inputTokens + cacheCreationTokens + cacheReadTokens),
							OutputTokens:             int(event.Usage.OutputTokens),
							CacheCreationInputTokens: int(cacheCreationTokens),
							CacheReadInputTokens:     int(cacheReadTokens),
						},
						StopReason:   stopReason,
						StopCategory: stopCategory,
					}
				}

			case "message_stop":
				// Final event — nothing extra to emit

			case "error":
				// The SDK surfaces error detail via stream.Err() (handled after
				// the loop); this in-band branch must not be a silent no-op —
				// emit an EventError so the runtime treats it as a failure.
				slog.Error("anthropic stream error event", "event", event.Type)
				events <- llm.ChatEvent{
					Type:  llm.EventError,
					Error: fmt.Errorf("anthropic stream error event"),
				}
			}
		}

		if err := stream.Err(); err != nil {
			events <- llm.ChatEvent{
				Type:  llm.EventError,
				Error: err,
			}
		}
	}()

	return events, nil
}

// ChatNonStreaming implements llm.NonStreamingProvider — same request
// shape as ChatStream, but uses the non-streaming Messages.New endpoint
// and synthesises the same event sequence the streaming path would have
// emitted on success. The runtime falls back to this when a stream dies
// mid-flight; the partial output of the failed stream is discarded so
// the prompt cache prefix on the next turn stays byte-identical.
//
// Thinking blocks are surfaced as EventThinkingBlock events so the runtime
// can store and echo them back in subsequent turns.
// Tool-use input is converted to JSON via the SDK's RawJSON field.
func (p *AnthropicProvider) ChatNonStreaming(ctx context.Context, req llm.ChatRequest) (<-chan llm.ChatEvent, error) {
	params := p.buildMessageParams(req)
	msg, err := p.client.Messages.New(ctx, params)
	if err != nil {
		return nil, err
	}

	events := make(chan llm.ChatEvent, 16)
	go func() {
		defer close(events)
		for _, block := range msg.Content {
			switch block.Type {
			case "thinking":
				if block.Thinking != "" || block.Signature != "" {
					events <- llm.ChatEvent{
						Type: llm.EventThinkingBlock,
						ThinkingBlock: &llm.ThinkingBlock{
							Thinking:  block.Thinking,
							Signature: block.Signature,
						},
					}
				}
			case "text":
				if block.Text != "" {
					events <- llm.ChatEvent{Type: llm.EventTextDelta, Text: block.Text}
				}
			case "tool_use":
				// Stream path emits Start then Done; mirror that so the
				// runtime's collection loop sees the same event ordering
				// either way.
				events <- llm.ChatEvent{
					Type: llm.EventToolCallStart,
					ToolCall: &llm.ToolCall{
						ID:   block.ID,
						Name: block.Name,
					},
				}
				inputJSON, mErr := json.Marshal(block.Input)
				if mErr != nil || len(inputJSON) == 0 || string(inputJSON) == "null" {
					// Default to "{}" so MCP / tool adapters never receive
					// null/empty inputs that would be rejected at the
					// transport layer (Bad Request).
					inputJSON = []byte("{}")
				}
				events <- llm.ChatEvent{
					Type: llm.EventToolCallDone,
					ToolCall: &llm.ToolCall{
						ID:    block.ID,
						Name:  block.Name,
						Input: json.RawMessage(inputJSON),
					},
				}
			}
		}
		events <- llm.ChatEvent{
			Type: llm.EventDone,
			Usage: &llm.Usage{
				InputTokens:              int(msg.Usage.InputTokens + msg.Usage.CacheCreationInputTokens + msg.Usage.CacheReadInputTokens),
				OutputTokens:             int(msg.Usage.OutputTokens),
				CacheCreationInputTokens: int(msg.Usage.CacheCreationInputTokens),
				CacheReadInputTokens:     int(msg.Usage.CacheReadInputTokens),
			},
			StopReason:   string(msg.StopReason),
			StopCategory: string(msg.StopDetails.Category),
		}
	}()
	return events, nil
}

// NormalizeToolSchema returns tools unchanged. The Anthropic Messages
// API accepts the full JSON Schema draft-7 dialect (including anyOf,
// oneOf, format, $ref, and definitions), so no fields need stripping
// to be portable. Identity behavior is intentional and durable, not a
// placeholder.
func (p *AnthropicProvider) NormalizeToolSchema(tools []llm.ToolDef) ([]llm.ToolDef, []llm.Diagnostic) {
	return tools, nil
}

// AnthropicThinkingConfig is a provider-internal representation of
// Anthropic's thinking config. Exported for testability — production
// code uses BuildThinkingConfig and wires the result into the SDK
// inside ChatStream.
type AnthropicThinkingConfig struct {
	BudgetTokens int64
}

// BuildThinkingConfig maps a llm.ReasoningMode to Anthropic's thinking
// budget. Returns (nil, false) when reasoning is off or the model
// doesn't support thinking. Mapping: low=1024, medium=4096, high=16384.
//
// Models without thinking support (legacy claude-3.x except 3-7-sonnet)
// always return (nil, false); when the caller sees this for a non-off
// mode it should emit an "ignored" diagnostic.
func (p *AnthropicProvider) BuildThinkingConfig(model string, mode llm.ReasoningMode) (*AnthropicThinkingConfig, bool) {
	if mode == llm.ReasoningOff {
		return nil, false
	}
	if !anthropicSupportsThinking(model) {
		return nil, false
	}
	switch mode {
	case llm.ReasoningLow:
		return &AnthropicThinkingConfig{BudgetTokens: 1024}, true
	case llm.ReasoningMedium:
		return &AnthropicThinkingConfig{BudgetTokens: 4096}, true
	case llm.ReasoningHigh:
		return &AnthropicThinkingConfig{BudgetTokens: 16384}, true
	default:
		return nil, false
	}
}

// anthropicAdaptiveThinkingOnly reports whether the model accepts ONLY
// adaptive thinking: Claude Fable 5, Claude Mythos 5, Opus 4.7+, Opus 5,
// and Sonnet 5. On these the legacy {type:"enabled", budget_tokens:N}
// config and sampling params (temperature/top_p/top_k) return HTTP 400.
// Matched by substring so gateway model-group names
// (claude-fable-5-global) and Bedrock-style IDs
// (us.anthropic.claude-opus-4-8-v1) are covered.
func anthropicAdaptiveThinkingOnly(model string) bool {
	adaptiveOnly := []string{
		"claude-fable-5",
		"claude-mythos-5",
		"claude-mythos-preview",
		"claude-opus-4-7",
		"claude-opus-4-8",
		"claude-opus-4-9", // future-proof within the 4.x line
		"claude-opus-5",
		"claude-sonnet-5",
	}
	for _, marker := range adaptiveOnly {
		if strings.Contains(model, marker) {
			return true
		}
	}
	return false
}

// anthropicThinksByDefault reports whether the model runs adaptive
// thinking when the thinking param is omitted entirely — true for Opus 5
// and Sonnet 5 only. Fable 5, Mythos, and Opus 4.7/4.8 do NOT think by
// default (omitting thinking means no thinking on those), so expressing
// "reasoning off" there is a no-op omission; on Opus 5 / Sonnet 5 it
// requires an explicit {type:"disabled"} or the model thinks anyway.
func anthropicThinksByDefault(model string) bool {
	thinksByDefault := []string{
		"claude-opus-5",
		"claude-sonnet-5",
	}
	for _, marker := range thinksByDefault {
		if strings.Contains(model, marker) {
			return true
		}
	}
	return false
}

// anthropicThinksBetweenTools reports models whose reasoning-off setting is
// {type:"between_tools"} rather than {type:"disabled"}.
func anthropicThinksBetweenTools(model string) bool {
	return strings.Contains(model, "claude-sonnet-5-5")
}

// anthropicRejectsDisabledThinking reports whether the model returns a 400
// for thinking {type:"disabled"}. Checked before anthropicThinksByDefault,
// whose "claude-opus-5" marker also matches Opus 5.5 IDs.
func anthropicRejectsDisabledThinking(model string) bool {
	return strings.Contains(model, "claude-opus-5-5")
}

// anthropicEffort maps the unified ReasoningMode onto output_config.effort
// for adaptive-thinking-only models.
func anthropicEffort(mode llm.ReasoningMode) anthropic.OutputConfigEffort {
	switch mode {
	case llm.ReasoningLow:
		return anthropic.OutputConfigEffortLow
	case llm.ReasoningMedium:
		return anthropic.OutputConfigEffortMedium
	default:
		return anthropic.OutputConfigEffortHigh
	}
}

// anthropicSupportsThinking returns true for Claude models that accept
// extended thinking. Conservative — unknown IDs default to true so we
// let the API decide rather than silently drop a knob the user set.
func anthropicSupportsThinking(model string) bool {
	noThink := []string{
		"claude-3-haiku", "claude-3-5-haiku",
		"claude-3-sonnet", "claude-3-5-sonnet",
		"claude-3-opus",
	}
	for _, prefix := range noThink {
		if strings.HasPrefix(model, prefix) {
			return false
		}
	}
	return true
}

// anthropicInputSchema converts a tool's JSON Schema into the SDK's
// input_schema param.
//
// properties always gets a value: a tool without arguments has a schema of
// just {"type":"object"}, and with Properties and Required both zero the
// SDK's omitzero drops input_schema from the request entirely, which the
// API rejects with 400 "tools.N.custom.input_schema: Field required".
//
// The rest of the schema (additionalProperties, $defs, ...) is sent as
// written: dropping $defs would leave its $refs dangling. The schema goes
// out as one map, which encoding/json writes with sorted keys, so the
// tools stay byte-identical across requests and the prompt cache holds
// (the SDK's ExtraFields are written in map iteration order).
func anthropicInputSchema(parameters json.RawMessage) anthropic.ToolInputSchemaParam {
	var schema map[string]any
	if err := json.Unmarshal(parameters, &schema); err != nil || schema == nil {
		schema = map[string]any{}
	}
	schema["type"] = "object"
	if schema["properties"] == nil {
		schema["properties"] = map[string]any{}
	}
	return param.Override[anthropic.ToolInputSchemaParam](schema)
}

// buildAnthropicMessages converts the provider-neutral []llm.Message into
// Anthropic's []MessageParam. Consecutive tool-result user messages are
// coalesced into a single user message with multiple tool_result content
// blocks, which is what the Anthropic Messages API requires when an
// assistant turn contained multiple tool_use blocks (e.g. parallel tool
// calls). Without coalescing, the API rejects the second tool_result
// because the immediately preceding message is itself a tool_result, not
// an assistant message containing the matching tool_use.
func buildAnthropicMessages(in []llm.Message, cacheLast bool) []anthropic.MessageParam {
	msgs := make([]anthropic.MessageParam, 0, len(in))
	turn := llm.CurrentTurn(in)
	for i := 0; i < len(in); i++ {
		m := in[i]
		switch m.Role {
		case "user":
			if m.ToolCallID != "" {
				// Collect a run of consecutive tool_result user messages.
				var blocks []anthropic.ContentBlockParamUnion
				for ; i < len(in); i++ {
					cur := in[i]
					if cur.Role != "user" || cur.ToolCallID == "" {
						i-- // un-consume; outer loop will re-process
						break
					}
					block := buildToolResultBlock(cur)
					if cacheRequested(cur.CacheControl) {
						setCacheControlOnBlock(&block, cur.CacheControl)
					}
					blocks = append(blocks, block)
				}
				msgs = append(msgs, anthropic.NewUserMessage(blocks...))
			} else if len(m.Images) > 0 {
				var blocks []anthropic.ContentBlockParamUnion
				for _, img := range m.Images {
					encoded := base64.StdEncoding.EncodeToString(img.Data)
					if img.MimeType == "application/pdf" {
						blocks = append(blocks, anthropic.NewDocumentBlock(anthropic.Base64PDFSourceParam{Data: encoded}))
						continue
					}
					blocks = append(blocks, anthropic.NewImageBlockBase64(img.MimeType, encoded))
				}
				if m.Content != "" {
					blocks = append(blocks, anthropic.NewTextBlock(m.Content))
				}
				if cacheRequested(m.CacheControl) && len(blocks) > 0 {
					setCacheControlOnBlock(&blocks[len(blocks)-1], m.CacheControl)
				}
				msgs = append(msgs, anthropic.NewUserMessage(blocks...))
			} else {
				block := anthropic.NewTextBlock(m.Content)
				if cacheRequested(m.CacheControl) {
					setCacheControlOnBlock(&block, m.CacheControl)
				}
				msgs = append(msgs, anthropic.NewUserMessage(block))
			}
		case "assistant":
			var blocks []anthropic.ContentBlockParamUnion
			// Thinking blocks must come first, before text and tool_use.
			// Only the turn in progress sends them back: its tool loop
			// needs them, while a block of an earlier turn is bound to the
			// prefix it was made with and, once that prefix changed (history
			// compacted, edited, or a turn answered by another model), the
			// API answers 400 "Invalid `signature` in `thinking` block.
			// The block is bound to a different conversation". A block with
			// no signature is another provider's reasoning (e.g. an
			// OpenAI-compatible reasoning_content) and is never valid here.
			for _, tb := range m.ThinkingBlocks {
				if i < turn || tb.Signature == "" {
					continue
				}
				blocks = append(blocks, anthropic.ContentBlockParamUnion{
					OfThinking: &anthropic.ThinkingBlockParam{
						Type:      "thinking",
						Thinking:  tb.Thinking,
						Signature: tb.Signature,
					},
				})
			}
			if m.Content != "" {
				blocks = append(blocks, anthropic.NewTextBlock(m.Content))
			}
			for _, tc := range m.ToolCalls {
				var input any
				if err := json.Unmarshal(tc.Input, &input); err != nil {
					input = map[string]any{}
				}
				blocks = append(blocks, anthropic.NewToolUseBlock(tc.ID, input, tc.Name))
			}
			if len(blocks) > 0 {
				if cacheRequested(m.CacheControl) {
					setCacheControlOnBlock(&blocks[len(blocks)-1], m.CacheControl)
				}
				msgs = append(msgs, anthropic.NewAssistantMessage(blocks...))
			}
		}
	}
	// Cache marker on the last block of the last message. Anthropic accepts
	// up to 4 cache_control markers per request; combined with the static
	// system block this is at most 2.
	if cacheLast && len(msgs) > 0 {
		tail := &msgs[len(msgs)-1]
		if len(tail.Content) > 0 {
			setCacheControlOnBlock(&tail.Content[len(tail.Content)-1], nil)
		}
	}
	return msgs
}

// setCacheControlOnBlock attaches an ephemeral cache_control marker to the
// underlying param of any ContentBlockParamUnion variant that has a
// CacheControl field. The SDK union type does not expose a direct setter,
// so we mutate the variant struct directly. Variants other than text /
// tool_result / image / tool_use are out of scope; the runtime never
// produces them as the tail of a user message.
func setCacheControlOnBlock(block *anthropic.ContentBlockParamUnion, cache *llm.CacheControl) {
	cc := anthropicCacheControl(cache)
	switch {
	case block.OfText != nil:
		block.OfText.CacheControl = cc
	case block.OfToolResult != nil:
		block.OfToolResult.CacheControl = cc
	case block.OfImage != nil:
		block.OfImage.CacheControl = cc
	case block.OfDocument != nil:
		block.OfDocument.CacheControl = cc
	case block.OfToolUse != nil:
		block.OfToolUse.CacheControl = cc
	}
}

// buildToolResultBlock converts a single tool_result llm.Message (a user
// message with ToolCallID set) into an Anthropic ContentBlockParamUnion
// suitable for inclusion in a NewUserMessage. Preserves the
// with-images and without-images branches: image-bearing results build
// a structured content slice; plain results use the SDK helper.
func buildToolResultBlock(m llm.Message) anthropic.ContentBlockParamUnion {
	if len(m.Images) > 0 {
		var content []anthropic.ToolResultBlockParamContentUnion
		for _, img := range m.Images {
			encoded := base64.StdEncoding.EncodeToString(img.Data)
			if img.MimeType == "application/pdf" {
				content = append(content, anthropic.ToolResultBlockParamContentUnion{
					OfDocument: &anthropic.DocumentBlockParam{
						Source: anthropic.DocumentBlockParamSourceUnion{
							OfBase64: &anthropic.Base64PDFSourceParam{Data: encoded},
						},
					},
				})
				continue
			}
			content = append(content, anthropic.ToolResultBlockParamContentUnion{
				OfImage: &anthropic.ImageBlockParam{
					Source: anthropic.ImageBlockParamSourceUnion{
						OfBase64: &anthropic.Base64ImageSourceParam{
							Data:      encoded,
							MediaType: anthropic.Base64ImageSourceMediaType(img.MimeType),
						},
					},
				},
			})
		}
		if m.Content != "" {
			content = append(content, anthropic.ToolResultBlockParamContentUnion{
				OfText: &anthropic.TextBlockParam{Text: m.Content},
			})
		}
		toolBlock := anthropic.ToolResultBlockParam{
			ToolUseID: m.ToolCallID,
			IsError:   anthropic.Bool(m.IsError),
			Content:   content,
		}
		return anthropic.ContentBlockParamUnion{OfToolResult: &toolBlock}
	}
	return anthropic.NewToolResultBlock(m.ToolCallID, m.Content, m.IsError)
}

// buildAnthropicSystem builds the System param array from a llm.ChatRequest.
// Prefers SystemPromptParts when set: each non-empty part becomes one
// TextBlockParam; parts with Cache=true get an ephemeral cache_control marker.
// Falls back to a single un-cached block built from SystemPrompt when parts
// are absent. Returns nil when both inputs are empty.
func buildAnthropicSystem(req llm.ChatRequest) []anthropic.TextBlockParam {
	if len(req.SystemPromptParts) > 0 {
		blocks := make([]anthropic.TextBlockParam, 0, len(req.SystemPromptParts))
		for _, p := range req.SystemPromptParts {
			if p.Text == "" {
				continue
			}
			b := anthropic.TextBlockParam{Text: p.Text}
			if p.Cache || cacheRequested(p.CacheControl) {
				b.CacheControl = anthropicCacheControl(p.CacheControl)
			}
			blocks = append(blocks, b)
		}
		if len(blocks) > 0 {
			return blocks
		}
		return nil
	}
	if req.SystemPrompt != "" {
		return []anthropic.TextBlockParam{{Text: req.SystemPrompt}}
	}
	return nil
}

func cacheRequested(cache *llm.CacheControl) bool {
	return cache != nil && (cache.Type == "" || cache.Type == "ephemeral")
}

func anthropicCacheControl(cache *llm.CacheControl) anthropic.CacheControlEphemeralParam {
	cc := anthropic.NewCacheControlEphemeralParam()
	if cache != nil && cache.TTL != "" {
		cc.TTL = anthropic.CacheControlEphemeralTTL(cache.TTL)
	}
	return cc
}
