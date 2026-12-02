package kiro

import (
	"bytes"
	"context"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
	"github.com/tidwall/gjson"
)

func TestBuildResponsesPayloadForOpus55(t *testing.T) {
	body := []byte(`{
		"model":"claude-opus-5-5",
		"system":"Follow the request.",
		"messages":[
			{"role":"user","content":"Read the file"},
			{"role":"assistant","content":[{"type":"tool_use","id":"toolu_read","name":"read_file","input":{"path":"/tmp/a"}}]},
			{"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_read","content":"content"},{"type":"text","text":"Summarize it"}]}
		],
		"tools":[{"name":"read_file","description":"Read a file","input_schema":{"type":"object","properties":{"path":{"type":"string"}}}}],
		"max_tokens":512
	}`)
	legacy, err := BuildKiroPayloadWithContinuation(body, "claude-opus-5.5", "profile-arn", "AI_EDITOR", nil, &KiroContinuation{ConversationID: "conversation", AgentContinuationID: "continuation"})
	require.NoError(t, err)
	payload, err := BuildResponsesPayload(legacy.Payload)
	require.NoError(t, err)

	require.Equal(t, "claude-opus-5.5", gjson.GetBytes(payload, "model").String())
	require.True(t, gjson.GetBytes(payload, "stream").Bool())
	require.Equal(t, "AI_EDITOR", gjson.GetBytes(payload, "origin").String())
	require.Equal(t, "profile-arn", gjson.GetBytes(payload, "profileArn").String())
	require.Equal(t, "conversation", gjson.GetBytes(payload, "metadata.kiro:conversation_id").String())
	require.Equal(t, "continuation", gjson.GetBytes(payload, "metadata.kiro:agent_continuation_id").String())
	require.Equal(t, "function_call", gjson.GetBytes(payload, "input.#(type==\"function_call\").type").String())
	require.Equal(t, "toolu_read", gjson.GetBytes(payload, "input.#(type==\"function_call_output\").call_id").String())
	require.Equal(t, "read_file", gjson.GetBytes(payload, "tools.0.name").String())
	require.EqualValues(t, 512, gjson.GetBytes(payload, "max_output_tokens").Int())
}

func TestStreamResponsesSSEAsAnthropicWithContext(t *testing.T) {
	body := strings.NewReader("data: {\"type\":\"response.reasoning_text.delta\",\"delta\":\"plan\"}\n\n" +
		"data: {\"type\":\"response.output_text.delta\",\"delta\":\"Hello\"}\n\n" +
		"data: {\"type\":\"response.output_item.added\",\"item\":{\"type\":\"function_call\",\"call_id\":\"call_1\",\"name\":\"read_file\"}}\n\n" +
		"data: {\"type\":\"response.function_call_arguments.delta\",\"delta\":\"{\\\"path\\\":\\\"/tmp/a\\\"}\"}\n\n" +
		"data: {\"type\":\"response.function_call_arguments.done\"}\n\n" +
		"data: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}\n\n")
	var output bytes.Buffer
	result, err := StreamResponsesSSEAsAnthropicWithContext(context.Background(), body, &output, "claude-opus-5-5", 4, KiroRequestContext{ThinkingEnabled: true})
	require.NoError(t, err)
	require.NotNil(t, result)
	stream := output.String()
	require.Contains(t, stream, `"thinking":""`)
	require.Contains(t, stream, `"thinking_delta"`)
	require.Contains(t, stream, `"text":"Hello"`)
	require.Contains(t, stream, `"id":"call_1"`)
	require.Contains(t, stream, `"partial_json":"{\"path\":\"/tmp/a\"}"`)
	require.Contains(t, stream, `"stop_reason":"tool_use"`)
}

func TestStreamResponsesSSEAsAnthropicReturnsStreamError(t *testing.T) {
	body := strings.NewReader("data: {\"type\":\"response.failed\",\"response\":{\"error\":{\"code\":\"model_error\",\"message\":\"unavailable\"}}}\n\n")
	var output bytes.Buffer
	_, err := StreamResponsesSSEAsAnthropicWithContext(context.Background(), body, &output, "claude-opus-5-5", 1, KiroRequestContext{})
	require.Error(t, err)
	require.ErrorIs(t, err, ErrResponsesStream)
	require.Contains(t, err.Error(), "unavailable")
}
