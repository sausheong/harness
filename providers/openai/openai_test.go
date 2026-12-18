package openai

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	openai "github.com/sashabaranov/go-openai"
	"github.com/stretchr/testify/require"
	"github.com/sausheong/harness/llm"
)

// captureOpenAIRequest points an OpenAI provider at an httptest server,
// drives one ChatStream call, and returns the captured request body.
// Surfaces any unmarshal error after the stream drains so a silent SDK
// shape change shows up as a clean test failure rather than a nil-pointer
// panic at the call site.
func captureOpenAIRequest(t *testing.T, req llm.ChatRequest) *openai.ChatCompletionRequest {
	t.Helper()
	var (
		captured     openai.ChatCompletionRequest
		unmarshalErr error
	)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		unmarshalErr = json.Unmarshal(body, &captured)
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte("data: [DONE]\n\n"))
	}))
	t.Cleanup(srv.Close)

	p := NewOpenAIProviderWithKind("test-key", srv.URL+"/v1", "openai-compatible")
	stream, err := p.ChatStream(context.Background(), req)
	require.NoError(t, err)
	for range stream {
	}
	require.NoError(t, unmarshalErr, "captured request body did not parse as openai.ChatCompletionRequest")
	return &captured
}

func TestOpenAIChatStreamUsesSystemPromptParts(t *testing.T) {
	captured := captureOpenAIRequest(t, llm.ChatRequest{
		SystemPromptParts: []llm.SystemPromptPart{
			{Text: "static"},
			{Text: "dynamic"},
		},
	})
	require.NotNil(t, captured)
	require.GreaterOrEqual(t, len(captured.Messages), 1)
	require.Equal(t, "system", string(captured.Messages[0].Role))
	require.Equal(t, "static\ndynamic", captured.Messages[0].Content)
}

func TestOpenAIChatStreamFallsBackToSystemPromptString(t *testing.T) {
	captured := captureOpenAIRequest(t, llm.ChatRequest{
		SystemPrompt: "legacy",
	})
	require.NotNil(t, captured)
	require.GreaterOrEqual(t, len(captured.Messages), 1)
	require.Equal(t, "system", string(captured.Messages[0].Role))
	require.Equal(t, "legacy", captured.Messages[0].Content)
}

func TestOpenAIChatStreamPartsBeatString(t *testing.T) {
	captured := captureOpenAIRequest(t, llm.ChatRequest{
		SystemPrompt:      "legacy",
		SystemPromptParts: []llm.SystemPromptPart{{Text: "new"}},
	})
	require.NotNil(t, captured)
	require.GreaterOrEqual(t, len(captured.Messages), 1)
	require.Equal(t, "new", captured.Messages[0].Content)
}

// TestOpenAIChatStream_PDFToolResultOmittedWithPlaceholder verifies that a
// PDF attachment on a tool result is never emitted as an image_url data
// URI (which would be invalid — image_url expects an image MIME type) and
// that the placeholder text takes its place; a real image attachment in
// the same result is still emitted.
func TestOpenAIChatStream_PDFToolResultOmittedWithPlaceholder(t *testing.T) {
	pngBytes := []byte{0x89, 0x50, 0x4E, 0x47}
	pdfBytes := []byte("%PDF-1.4 fake")
	captured := captureOpenAIRequest(t, llm.ChatRequest{
		Messages: []llm.Message{
			{
				Role:       "user",
				ToolCallID: "T1",
				Content:    "see attached",
				Images: []llm.ImageContent{
					{MimeType: "image/png", Data: pngBytes},
					{MimeType: "application/pdf", Data: pdfBytes},
				},
			},
		},
	})
	require.NotNil(t, captured)

	var sawImage, sawPlaceholder bool
	for _, m := range captured.Messages {
		for _, part := range m.MultiContent {
			if part.Type == openai.ChatMessagePartTypeImageURL && part.ImageURL != nil {
				require.NotContains(t, part.ImageURL.URL, "application/pdf", "a PDF must never be sent as image_url")
				sawImage = true
			}
			if part.Type == openai.ChatMessagePartTypeText && strings.Contains(part.Text, pdfAttachmentPlaceholder) {
				sawPlaceholder = true
			}
		}
	}
	require.True(t, sawImage, "the PNG attachment must still be emitted as image_url")
	require.True(t, sawPlaceholder, "the PDF attachment must be replaced with the placeholder text")
}

// TestOpenAIChatStream_PDFUserMessageOmittedWithPlaceholder covers the
// plain user-message image branch (not a tool result).
func TestOpenAIChatStream_PDFUserMessageOmittedWithPlaceholder(t *testing.T) {
	pdfBytes := []byte("%PDF-1.4 fake")
	captured := captureOpenAIRequest(t, llm.ChatRequest{
		Messages: []llm.Message{
			{
				Role:    "user",
				Content: "read this",
				Images:  []llm.ImageContent{{MimeType: "application/pdf", Data: pdfBytes}},
			},
		},
	})
	require.NotNil(t, captured)

	var sawImageURL, sawPlaceholder bool
	for _, m := range captured.Messages {
		for _, part := range m.MultiContent {
			if part.Type == openai.ChatMessagePartTypeImageURL {
				sawImageURL = true
			}
			if part.Type == openai.ChatMessagePartTypeText && strings.Contains(part.Text, pdfAttachmentPlaceholder) {
				sawPlaceholder = true
			}
		}
	}
	require.False(t, sawImageURL, "a PDF must never be sent as image_url")
	require.True(t, sawPlaceholder, "the PDF attachment must be replaced with the placeholder text")
}

func TestEmitToolCalls_OrderedByIndex(t *testing.T) {
	mk := func(id, name string) *pendingTC {
		p := &pendingTC{id: id, name: name}
		p.args.WriteString("{}")
		return p
	}
	toolCalls := map[int]*pendingTC{2: mk("c", "third"), 0: mk("a", "first"), 1: mk("b", "second")}
	ch := make(chan llm.ChatEvent, 10)
	emitToolCalls(ch, toolCalls)
	close(ch)
	var ids []string
	for ev := range ch {
		if ev.Type == llm.EventToolCallDone {
			ids = append(ids, ev.ToolCall.ID)
		}
	}
	require.Equal(t, []string{"a", "b", "c"}, ids, "tool calls must emit in index order")
}

// streamOpenAI points a provider of the given kind at an httptest server that
// answers with the given stream chunks, and returns the request body it got
// and the events of the stream.
func streamOpenAI(t *testing.T, kind string, req llm.ChatRequest, chunks ...string) (map[string]any, []llm.ChatEvent) {
	t.Helper()
	var sent map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		require.NoError(t, json.Unmarshal(body, &sent))
		w.Header().Set("Content-Type", "text/event-stream")
		for _, c := range chunks {
			_, _ = w.Write([]byte("data: " + c + "\n\n"))
		}
		_, _ = w.Write([]byte("data: [DONE]\n\n"))
	}))
	t.Cleanup(srv.Close)
	stream, err := NewOpenAIProviderWithKind("test-key", srv.URL+"/v1", kind).ChatStream(context.Background(), req)
	require.NoError(t, err)
	var events []llm.ChatEvent
	for ev := range stream {
		events = append(events, ev)
	}
	return sent, events
}

// An OpenAI-compatible thinking model (DeepSeek) streams reasoning_content:
// it comes back as a thinking block, and an assistant message's thinking goes
// out again as reasoning_content, which DeepSeek requires within a tool loop.
func TestReasoningContentRoundTrip(t *testing.T) {
	history := []llm.Message{
		{Role: "user", Content: "what time is it"},
		{Role: "assistant", ToolCalls: []llm.ToolCall{{ID: "c0", Name: "clock", Input: json.RawMessage(`{}`)}},
			ThinkingBlocks: []llm.ThinkingBlock{{Thinking: "first thought"}}},
		{Role: "user", ToolCallID: "c0", Content: "16:14"},
	}
	sent, events := streamOpenAI(t, "openai-compatible", llm.ChatRequest{Model: "deepseek-chat", Messages: history},
		`{"choices":[{"index":0,"delta":{"role":"assistant","reasoning_content":"The user asks "}}]}`,
		`{"choices":[{"index":0,"delta":{"reasoning_content":"the time."}}]}`,
		`{"choices":[{"index":0,"delta":{"content":"It is 16:14."}}]}`,
		`{"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}`)
	var thinking []string
	for _, ev := range events {
		if ev.Type == llm.EventThinkingBlock {
			thinking = append(thinking, ev.ThinkingBlock.Thinking)
		}
	}
	require.Equal(t, []string{"The user asks the time."}, thinking)
	assistant := sent["messages"].([]any)[1].(map[string]any)
	require.Equal(t, "first thought", assistant["reasoning_content"])

	// OpenAI's own API has no reasoning_content on messages.
	sent, _ = streamOpenAI(t, "openai", llm.ChatRequest{Model: "gpt-4o", Messages: history})
	require.NotContains(t, sent["messages"].([]any)[1].(map[string]any), "reasoning_content")
}

// Reasoning explicitly disabled reaches an OpenAI-compatible endpoint as
// reasoning_effort "none" (DeepSeek and Ollama think unless told); OpenAI's
// own API, where non-reasoning models reject the field, gets no field.
func TestNativeReasoningDisabledSendsEffortNone(t *testing.T) {
	req := llm.ChatRequest{Model: "deepseek-chat",
		NativeReasoning: &llm.NativeReasoningConfig{Type: "disabled"},
		Messages:        []llm.Message{{Role: "user", Content: "hi"}}}
	require.Equal(t, "none", captureOpenAIRequest(t, req).ReasoningEffort)

	req.Model = "gpt-4o"
	sent, _ := streamOpenAI(t, "openai", req)
	require.NotContains(t, sent, "reasoning_effort")
}
