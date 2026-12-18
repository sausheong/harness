package runtime

import (
	"encoding/json"
	"testing"

	"github.com/sausheong/harness/session"
)

// A tool call's thought signature (Gemini) survives the session: the runtime
// rebuilds the history of every request of a tool loop from session entries,
// and the provider must send the signature back with the call.
func TestAssembleMessagesKeepsThoughtSignature(t *testing.T) {
	msgs := assembleMessages([]session.SessionEntry{
		session.UserMessageEntry("what time is it"),
		session.ToolCallEntryWithSignature("a", "clock", json.RawMessage(`{}`), []byte("sig")),
		session.ToolResultEntry("a", "16:14", "", nil),
	})
	if len(msgs) != 3 || len(msgs[1].ToolCalls) != 1 {
		t.Fatalf("unexpected history: %+v", msgs)
	}
	if got := string(msgs[1].ToolCalls[0].ThoughtSignature); got != "sig" {
		t.Fatalf("ThoughtSignature = %q, want %q", got, "sig")
	}
}
