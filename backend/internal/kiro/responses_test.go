package kiro

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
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
	require.False(t, gjson.GetBytes(payload, "max_output_tokens").Exists())
}

func TestWindowResponsesHistoryBoundsLongTranscript(t *testing.T) {
	history := prependSystemHistory(nil, "system", "claude-opus-5.5", "AI_EDITOR")
	for index := 0; index < 60; index++ {
		history = append(history,
			KiroHistoryMessage{UserInputMessage: &KiroUserInputMessage{Content: fmt.Sprintf("user-%d", index)}},
			KiroHistoryMessage{AssistantResponseMessage: &KiroAssistantResponseMessage{Content: fmt.Sprintf("assistant-%d", index)}},
		)
	}
	window := windowResponsesHistory(history, KiroUserInputMessage{Content: "current"}, maxResponsesHistoryInputItems)
	require.LessOrEqual(t, responsesHistoryInputCost(window), maxResponsesHistoryInputItems)
	require.Equal(t, "system", window[0].UserInputMessage.Content)
	require.Equal(t, kiroSystemAcknowledgement, window[1].AssistantResponseMessage.Content)
	require.Equal(t, "assistant-59", window[len(window)-1].AssistantResponseMessage.Content)
	require.NotContains(t, fmt.Sprint(window), "user-0")
}

func TestWindowResponsesHistoryBoundsSerializedInputBytes(t *testing.T) {
	history := prependSystemHistory(nil, "system", "claude-opus-5.5", "AI_EDITOR")
	for index := range 4 {
		history = append(history,
			KiroHistoryMessage{UserInputMessage: &KiroUserInputMessage{Content: fmt.Sprintf("user-%d-%s", index, strings.Repeat("u", 60000))}},
			KiroHistoryMessage{AssistantResponseMessage: &KiroAssistantResponseMessage{Content: fmt.Sprintf("assistant-%d-%s", index, strings.Repeat("a", 60000))}},
		)
	}
	window := windowResponsesHistory(history, KiroUserInputMessage{Content: "current"}, maxResponsesHistoryInputItems)
	require.LessOrEqual(t, responsesHistoryInputCost(window), maxResponsesHistoryInputItems)
	require.LessOrEqual(t, responsesHistoryInputBytes(window), maxResponsesHistoryInputBytes)
	require.Equal(t, "system", window[0].UserInputMessage.Content)
	require.Equal(t, kiroSystemAcknowledgement, window[1].AssistantResponseMessage.Content)
	require.Equal(t, "assistant-3-"+strings.Repeat("a", 60000), window[len(window)-1].AssistantResponseMessage.Content)
	require.NotContains(t, window[len(window)-1].AssistantResponseMessage.Content, "assistant-0-")
}

func TestWindowResponsesHistoryKeepsCallForCurrentToolResult(t *testing.T) {
	history := prependSystemHistory(nil, "system", "claude-opus-5.5", "AI_EDITOR")
	for index := 0; index < 60; index++ {
		history = append(history, KiroHistoryMessage{UserInputMessage: &KiroUserInputMessage{Content: fmt.Sprintf("old-%d", index)}}, KiroHistoryMessage{AssistantResponseMessage: &KiroAssistantResponseMessage{Content: "done"}})
	}
	history = append(history, KiroHistoryMessage{AssistantResponseMessage: &KiroAssistantResponseMessage{ToolUses: []KiroToolUse{{ToolUseID: "call-current", Name: "read", Input: map[string]any{}}}}})
	current := KiroUserInputMessage{Content: "summarize", UserInputMessageContext: &KiroUserInputMessageContext{ToolResults: []KiroToolResult{{ToolUseID: "call-current", Content: []KiroTextContent{{Text: "result"}}}}}}
	window := windowResponsesHistory(history, current, maxResponsesHistoryInputItems)
	input := make([]any, 0)
	for _, message := range window {
		input = appendResponsesInput(input, message)
	}
	input = appendResponsesUserInput(input, current)
	encoded, err := json.Marshal(input)
	require.NoError(t, err)
	calls := gjson.GetBytes(encoded, "#(type==\"function_call\")")
	outputs := gjson.GetBytes(encoded, "#(type==\"function_call_output\")")
	require.Equal(t, "call-current", calls.Get("call_id").String())
	require.Equal(t, "call-current", outputs.Get("call_id").String())
	require.Less(t, strings.Index(string(encoded), `"type":"function_call"`), strings.Index(string(encoded), `"type":"function_call_output"`))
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
