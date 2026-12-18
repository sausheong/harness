//go:build live

package gemini

import (
	"context"
	"encoding/json"
	"os"
	"testing"

	"github.com/stretchr/testify/require"
	"google.golang.org/genai"

	"github.com/sausheong/harness/llm"
)

// liveProvider is a provider on the Gemini API (GEMINI_API_KEY) or on Vertex
// AI with application default credentials (GOOGLE_CLOUD_PROJECT, and
// GOOGLE_CLOUD_LOCATION, default "global").
func liveProvider(t *testing.T) *GeminiProvider {
	t.Helper()
	cfg := &genai.ClientConfig{APIKey: os.Getenv("GEMINI_API_KEY"), Backend: genai.BackendGeminiAPI}
	if cfg.APIKey == "" {
		project := os.Getenv("GOOGLE_CLOUD_PROJECT")
		if project == "" {
			t.Skip("neither GEMINI_API_KEY nor GOOGLE_CLOUD_PROJECT set")
		}
		location := os.Getenv("GOOGLE_CLOUD_LOCATION")
		if location == "" {
			location = "global"
		}
		cfg = &genai.ClientConfig{Backend: genai.BackendVertexAI, Project: project, Location: location}
	}
	client, err := genai.NewClient(context.Background(), cfg)
	require.NoError(t, err)
	return &GeminiProvider{client: client}
}

func liveModel() string {
	if m := os.Getenv("GEMINI_TEST_MODEL"); m != "" {
		return m
	}
	return "gemini-3-flash-preview"
}

var clockTool = llm.ToolDef{Name: "clock", Description: "Returns the current time.",
	Parameters: json.RawMessage(`{"type":"object","properties":{}}`)}

// chat runs one request and returns its text, tool calls and error.
func chat(t *testing.T, p *GeminiProvider, msgs []llm.Message) (string, []llm.ToolCall, error) {
	t.Helper()
	stream, err := p.ChatStream(context.Background(), llm.ChatRequest{Model: liveModel(), MaxTokens: 512,
		Tools: []llm.ToolDef{clockTool}, Messages: msgs})
	if err != nil {
		return "", nil, err
	}
	var text string
	var calls []llm.ToolCall
	for ev := range stream {
		switch ev.Type {
		case llm.EventError:
			err = ev.Error
		case llm.EventTextDelta:
			text += ev.Text
		case llm.EventToolCallDone:
			calls = append(calls, *ev.ToolCall)
		}
	}
	return text, calls, err
}

// A tool loop of Gemini's own: its function call goes back signed.
//
//	GEMINI_API_KEY=... go test -tags live -run TestLiveThoughtSignature ./providers/gemini/
func TestLiveThoughtSignatureOwnToolLoop(t *testing.T) {
	p := liveProvider(t)
	msgs := []llm.Message{{Role: "user", Content: "What time is it? Use the clock tool."}}
	_, calls, err := chat(t, p, msgs)
	require.NoError(t, err)
	require.NotEmpty(t, calls)
	require.NotEmpty(t, calls[0].ThoughtSignature, "a thinking model signs its function call")
	msgs = append(msgs, llm.Message{Role: "assistant", ToolCalls: calls})
	for _, c := range calls {
		msgs = append(msgs, llm.Message{Role: "user", ToolCallID: c.ID, Content: "16:14"})
	}
	text, _, err := chat(t, p, msgs)
	require.NoError(t, err)
	require.NotEmpty(t, text)
}

// A function call of the turn in progress made by another provider has no
// signature; Gemini 3 must still take the history.
func TestLiveThoughtSignatureForeignToolCall(t *testing.T) {
	p := liveProvider(t)
	text, _, err := chat(t, p, []llm.Message{
		{Role: "user", Content: "What time is it? Use the clock tool."},
		{Role: "assistant", ToolCalls: []llm.ToolCall{{ID: "toolu_01", Name: "clock", Input: json.RawMessage(`{}`)}}},
		{Role: "user", ToolCallID: "toolu_01", Content: "16:14"},
	})
	require.NoError(t, err)
	require.NotEmpty(t, text)
}
