package gemini

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/stretchr/testify/require"
	"google.golang.org/genai"

	"github.com/sausheong/harness/llm"
)

// streamGemini points a provider at an httptest server that answers with the
// given SSE chunks, and returns the request body it got and the stream's events.
func streamGemini(t *testing.T, req llm.ChatRequest, chunks ...string) (map[string]any, []llm.ChatEvent) {
	t.Helper()
	var sent map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		require.NoError(t, json.Unmarshal(body, &sent))
		w.Header().Set("Content-Type", "text/event-stream")
		for _, c := range chunks {
			_, _ = w.Write([]byte("data: " + c + "\n\n"))
		}
	}))
	t.Cleanup(srv.Close)
	client, err := genai.NewClient(context.Background(), &genai.ClientConfig{
		APIKey: "test-key", Backend: genai.BackendGeminiAPI,
		HTTPOptions: genai.HTTPOptions{BaseURL: srv.URL},
	})
	require.NoError(t, err)
	stream, err := (&GeminiProvider{client: client}).ChatStream(context.Background(), req)
	require.NoError(t, err)
	var events []llm.ChatEvent
	for ev := range stream {
		require.NoError(t, ev.Error)
		events = append(events, ev)
	}
	return sent, events
}

// functionCallSignatures lists, per model content of a request body, the
// thoughtSignature of each functionCall part ("" when absent).
func functionCallSignatures(body map[string]any) [][]string {
	var out [][]string
	for _, c := range body["contents"].([]any) {
		content := c.(map[string]any)
		if content["role"] != "model" {
			continue
		}
		sigs := []string{}
		for _, p := range content["parts"].([]any) {
			part := p.(map[string]any)
			if part["functionCall"] == nil {
				continue
			}
			sig, _ := part["thoughtSignature"].(string)
			sigs = append(sigs, sig)
		}
		out = append(out, sigs)
	}
	return out
}

// A thinking model's function call comes with a thought signature; Gemini 3
// rejects the next request of the tool loop unless the call goes back with it
// (400 "Function call is missing a thought_signature").
func TestThoughtSignatureRoundTrip(t *testing.T) {
	sig := base64.StdEncoding.EncodeToString([]byte("opaque-signature"))
	_, events := streamGemini(t, llm.ChatRequest{Model: "gemini-3-flash",
		Messages: []llm.Message{{Role: "user", Content: "what time is it"}}},
		`{"candidates":[{"content":{"role":"model","parts":[{"functionCall":{"name":"clock","args":{}},"thoughtSignature":"`+sig+`"}]}}]}`)
	var call *llm.ToolCall
	for _, ev := range events {
		if ev.Type == llm.EventToolCallDone {
			call = ev.ToolCall
		}
	}
	require.NotNil(t, call)
	require.Equal(t, []byte("opaque-signature"), call.ThoughtSignature)

	sent, _ := streamGemini(t, llm.ChatRequest{Model: "gemini-3-flash", Messages: []llm.Message{
		{Role: "user", Content: "what time is it"},
		{Role: "assistant", ToolCalls: []llm.ToolCall{*call}},
		{Role: "user", ToolCallID: call.ID, Content: "16:14"},
	}})
	require.Equal(t, [][]string{{sig}}, functionCallSignatures(sent))
}

// A step of the turn in progress whose function calls have no signature
// (made by another provider) gets Google's documented placeholder on its
// first call, else Gemini 3 answers 400 "function call ... is missing a
// thought_signature". Earlier turns and signed steps are left as they are.
func TestUnsignedFunctionCallOfCurrentTurnGetsPlaceholder(t *testing.T) {
	sent, _ := streamGemini(t, llm.ChatRequest{Model: "gemini-3-flash", Messages: []llm.Message{
		{Role: "user", Content: "what time is it"},
		{Role: "assistant", ToolCalls: []llm.ToolCall{{ID: "a", Name: "clock", Input: json.RawMessage(`{}`)}}},
		{Role: "user", ToolCallID: "a", Content: "16:14"},
		{Role: "assistant", Content: "It is 16:14."},
		{Role: "user", Content: "and the weather?"},
		{Role: "assistant", ToolCalls: []llm.ToolCall{
			{ID: "b", Name: "weather", Input: json.RawMessage(`{}`)},
			{ID: "c", Name: "clock", Input: json.RawMessage(`{}`)},
		}},
		{Role: "user", ToolCallID: "b", Content: "sunny"},
		{Role: "user", ToolCallID: "c", Content: "16:15"},
		{Role: "assistant", ToolCalls: []llm.ToolCall{
			{ID: "d", Name: "clock", Input: json.RawMessage(`{}`), ThoughtSignature: []byte("own")},
		}},
		{Role: "user", ToolCallID: "d", Content: "16:16"},
	}})
	placeholder := base64.StdEncoding.EncodeToString(skipThoughtSignature)
	require.Equal(t, [][]string{{""}, {}, {placeholder, ""}, {base64.StdEncoding.EncodeToString([]byte("own"))}},
		functionCallSignatures(sent))
	b, err := base64.StdEncoding.DecodeString(placeholder)
	require.NoError(t, err)
	require.Equal(t, "skip_thought_signature_validator", base64.URLEncoding.EncodeToString(b))
}
