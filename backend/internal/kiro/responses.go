package kiro

import (
	"bufio"
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"strings"

	"github.com/tidwall/gjson"
)

// ErrResponsesStream marks a terminal error emitted by Kiro's Responses SSE.
// It lets outer OpenAI bridges send an explicit upstream_error instead of [DONE].
var ErrResponsesStream = errors.New("kiro responses stream failed")

const (
	maxResponsesHistoryInputItems = 100
	maxResponsesHistoryInputBytes = 160 << 10
)

// UsesResponsesAPI selects Kiro's current Responses endpoint only for the
// Claude 5.5 family. Older models remain on GenerateAssistantResponse until
// their response semantics have been verified against the new endpoint.
func UsesResponsesAPI(model string) bool {
	model = strings.ToLower(strings.TrimSpace(model))
	return strings.HasPrefix(model, "claude-opus-5.5")
}

// BuildResponsesPayload translates the existing, policy-normalized Kiro
// conversation representation into the wire format used by CreateResponse.
func BuildResponsesPayload(legacyPayload []byte) ([]byte, error) {
	var legacy KiroPayload
	if err := json.Unmarshal(legacyPayload, &legacy); err != nil {
		return nil, fmt.Errorf("decode legacy Kiro payload: %w", err)
	}
	state := legacy.ConversationState
	history := windowResponsesHistory(state.History, state.CurrentMessage.UserInputMessage, maxResponsesHistoryInputItems)
	input := make([]any, 0, responsesHistoryInputCost(history)+responsesUserInputCost(state.CurrentMessage.UserInputMessage))
	for _, message := range history {
		input = appendResponsesInput(input, message)
	}
	input = appendResponsesUserInput(input, state.CurrentMessage.UserInputMessage)

	metadata := map[string]string{
		"kiro:agent_mode":      "vibe",
		"kiro:conversation_id": state.ConversationID,
	}
	if state.AgentContinuationID != "" {
		metadata["kiro:agent_continuation_id"] = state.AgentContinuationID
	}
	payload := map[string]any{
		"model":    state.CurrentMessage.UserInputMessage.ModelID,
		"input":    input,
		"stream":   true,
		"origin":   state.CurrentMessage.UserInputMessage.Origin,
		"metadata": metadata,
	}
	if legacy.ProfileArn != "" {
		payload["profileArn"] = legacy.ProfileArn
	}
	if tools := responsesTools(state.CurrentMessage.UserInputMessage); len(tools) > 0 {
		payload["tools"] = tools
	}
	return json.Marshal(payload)
}

func appendResponsesInput(input []any, message KiroHistoryMessage) []any {
	if message.UserInputMessage != nil {
		return appendResponsesUserInput(input, *message.UserInputMessage)
	}
	if message.AssistantResponseMessage == nil {
		return input
	}
	assistant := message.AssistantResponseMessage
	if assistant.Content != "" {
		input = append(input, map[string]any{"role": "assistant", "content": assistant.Content})
	}
	for _, tool := range assistant.ToolUses {
		arguments, _ := json.Marshal(tool.Input)
		input = append(input, map[string]any{"type": "function_call", "call_id": tool.ToolUseID, "name": tool.Name, "arguments": string(arguments)})
	}
	return input
}

func appendResponsesUserInput(input []any, message KiroUserInputMessage) []any {
	if message.UserInputMessageContext != nil {
		for _, result := range message.UserInputMessageContext.ToolResults {
			parts := make([]string, 0, len(result.Content))
			for _, content := range result.Content {
				parts = append(parts, content.Text)
			}
			input = append(input, map[string]any{"type": "function_call_output", "call_id": result.ToolUseID, "output": strings.Join(parts, "\n")})
		}
	}
	if message.Content != "" {
		input = append(input, map[string]any{"role": "user", "content": message.Content})
	}
	return input
}

func responsesTools(message KiroUserInputMessage) []any {
	if message.UserInputMessageContext == nil {
		return nil
	}
	tools := make([]any, 0, len(message.UserInputMessageContext.Tools))
	for _, tool := range message.UserInputMessageContext.Tools {
		spec := tool.ToolSpecification
		tools = append(tools, map[string]any{"type": "function", "name": spec.Name, "description": spec.Description, "parameters": spec.InputSchema.JSON})
	}
	return tools
}

func windowResponsesHistory(history []KiroHistoryMessage, current KiroUserInputMessage, maxItems int) []KiroHistoryMessage {
	if maxItems <= 0 || len(history) == 0 || (responsesHistoryInputCost(history) <= maxItems && responsesHistoryInputBytes(history) <= maxResponsesHistoryInputBytes) {
		return history
	}
	prefixLength := responsesSystemPrefixLength(history)
	prefix := history[:prefixLength]
	remainingItems := maxItems - responsesHistoryInputCost(prefix)
	remainingBytes := maxResponsesHistoryInputBytes - responsesHistoryInputBytes(prefix)
	if remainingItems < 0 {
		remainingItems = 0
	}
	if remainingBytes < 0 {
		remainingBytes = 0
	}
	groups := responsesHistoryGroups(history[prefixLength:])
	currentToolIDs := responseToolResultIDs(current)
	selected := make([][]KiroHistoryMessage, 0, len(groups))
	for index := len(groups) - 1; index >= 0; index-- {
		group := groups[index]
		items := responsesHistoryInputCost(group)
		bytes := responsesHistoryInputBytes(group)
		mandatory := responseGroupContainsToolCall(group, currentToolIDs)
		if (items > remainingItems || bytes > remainingBytes) && !mandatory {
			break
		}
		selected = append(selected, group)
		remainingItems -= items
		remainingBytes -= bytes
		if remainingItems <= 0 || remainingBytes <= 0 {
			break
		}
	}
	result := make([]KiroHistoryMessage, 0, len(prefix)+len(history))
	result = append(result, prefix...)
	for index := len(selected) - 1; index >= 0; index-- {
		result = append(result, selected[index]...)
	}
	return result
}

func responsesSystemPrefixLength(history []KiroHistoryMessage) int {
	if len(history) < 2 || history[0].UserInputMessage == nil || history[1].AssistantResponseMessage == nil {
		return 0
	}
	acknowledgement := history[1].AssistantResponseMessage
	if acknowledgement.Content == kiroSystemAcknowledgement && len(acknowledgement.ToolUses) == 0 {
		return 2
	}
	return 0
}

func responsesHistoryGroups(history []KiroHistoryMessage) [][]KiroHistoryMessage {
	groups := make([][]KiroHistoryMessage, 0, len(history))
	for index := 0; index < len(history); index++ {
		group := []KiroHistoryMessage{history[index]}
		if index+1 < len(history) && responseMessagesAreToolPair(history[index], history[index+1]) {
			group = append(group, history[index+1])
			index++
		}
		groups = append(groups, group)
	}
	return groups
}

func responseMessagesAreToolPair(assistant, user KiroHistoryMessage) bool {
	if assistant.AssistantResponseMessage == nil || user.UserInputMessage == nil || assistant.AssistantResponseMessage.ToolUses == nil || user.UserInputMessage.UserInputMessageContext == nil {
		return false
	}
	calls := make(map[string]bool, len(assistant.AssistantResponseMessage.ToolUses))
	for _, tool := range assistant.AssistantResponseMessage.ToolUses {
		calls[tool.ToolUseID] = true
	}
	for _, result := range user.UserInputMessage.UserInputMessageContext.ToolResults {
		if calls[result.ToolUseID] {
			return true
		}
	}
	return false
}

func responsesHistoryInputCost(history []KiroHistoryMessage) int {
	cost := 0
	for _, message := range history {
		if message.UserInputMessage != nil {
			cost += responsesUserInputCost(*message.UserInputMessage)
		}
		if message.AssistantResponseMessage != nil {
			if message.AssistantResponseMessage.Content != "" {
				cost++
			}
			cost += len(message.AssistantResponseMessage.ToolUses)
		}
	}
	return cost
}

func responsesHistoryInputBytes(history []KiroHistoryMessage) int {
	input := make([]any, 0, responsesHistoryInputCost(history))
	for _, message := range history {
		input = appendResponsesInput(input, message)
	}
	encoded, err := json.Marshal(input)
	if err != nil {
		return maxResponsesHistoryInputBytes + 1
	}
	return len(encoded)
}

func responsesUserInputCost(message KiroUserInputMessage) int {
	cost := 0
	if message.UserInputMessageContext != nil {
		cost += len(message.UserInputMessageContext.ToolResults)
	}
	if message.Content != "" {
		cost++
	}
	return cost
}

func responseToolResultIDs(message KiroUserInputMessage) map[string]bool {
	ids := make(map[string]bool)
	if message.UserInputMessageContext == nil {
		return ids
	}
	for _, result := range message.UserInputMessageContext.ToolResults {
		ids[result.ToolUseID] = true
	}
	return ids
}

func responseGroupContainsToolCall(group []KiroHistoryMessage, ids map[string]bool) bool {
	for _, message := range group {
		if message.AssistantResponseMessage == nil {
			continue
		}
		for _, tool := range message.AssistantResponseMessage.ToolUses {
			if ids[tool.ToolUseID] {
				return true
			}
		}
	}
	return false
}

// StreamResponsesSSEAsAnthropicWithContext adapts Kiro Responses SSE records
// to the existing semantic event converter. Keeping one Anthropic emitter
// preserves the established tool, thinking, and usage behavior.
func StreamResponsesSSEAsAnthropicWithContext(ctx context.Context, body io.Reader, w io.Writer, model string, inputTokens int, requestCtx KiroRequestContext) (*StreamResult, error) {
	reader, writer := io.Pipe()
	go func() { writer.CloseWithError(convertResponsesSSE(body, writer)) }()
	return StreamEventStreamAsAnthropicWithContext(ctx, reader, w, model, inputTokens, requestCtx)
}

func convertResponsesSSE(body io.Reader, target io.Writer) error {
	scanner := bufio.NewScanner(body)
	scanner.Buffer(make([]byte, 64*1024), 4<<20)
	var data []string
	activeCalls := map[string]string{}
	streamedArguments := map[string]bool{}
	activeCallID := ""
	flush := func() error {
		if len(data) == 0 {
			return nil
		}
		raw := strings.Join(data, "\n")
		data = nil
		if raw == "[DONE]" {
			return nil
		}
		var event map[string]any
		if err := json.Unmarshal([]byte(raw), &event); err != nil {
			return nil
		}
		typ := gjson.GetBytes([]byte(raw), "type").String()
		emit := func(eventType string, value any) error { return writeResponsesSyntheticEvent(target, eventType, value) }
		switch typ {
		case "response.output_text.delta", "response.refusal.delta":
			if delta := gjson.GetBytes([]byte(raw), "delta").String(); delta != "" {
				return emit("assistantResponseEvent", map[string]any{"assistantResponseEvent": map[string]any{"content": delta}})
			}
		case "response.reasoning_text.delta", "response.reasoning.delta":
			if delta := gjson.GetBytes([]byte(raw), "delta").String(); delta != "" {
				return emit("reasoningContentEvent", map[string]any{"reasoningContentEvent": map[string]any{"text": delta}})
			}
		case "response.refusal.done":
			if refusal := gjson.GetBytes([]byte(raw), "refusal").String(); refusal != "" {
				return emit("assistantResponseEvent", map[string]any{"assistantResponseEvent": map[string]any{"content": refusal}})
			}
		case "response.output_item.added":
			item := gjson.GetBytes([]byte(raw), "item")
			if item.Get("type").String() == "function_call" {
				id := firstResponseCallID(item)
				activeCalls[id] = item.Get("name").String()
				activeCallID = id
				if id != "" {
					return emit("toolUseEvent", map[string]any{"toolUseEvent": map[string]any{"toolUseId": id, "name": activeCalls[id], "input": item.Get("arguments").String()}})
				}
			}
		case "response.function_call_arguments.delta":
			if delta := gjson.GetBytes([]byte(raw), "delta").String(); delta != "" && activeCallID != "" {
				streamedArguments[activeCallID] = true
				return emit("toolUseEvent", map[string]any{"toolUseEvent": map[string]any{"toolUseId": activeCallID, "input": delta}})
			}
		case "response.function_call_arguments.done":
			if activeCallID != "" {
				return emit("toolUseEvent", map[string]any{"toolUseEvent": map[string]any{"toolUseId": activeCallID, "name": activeCalls[activeCallID], "stop": true}})
			}
		case "response.output_item.done":
			item := gjson.GetBytes([]byte(raw), "item")
			if item.Get("type").String() == "function_call" {
				id := firstResponseCallID(item)
				if id == "" {
					id = activeCallID
				}
				if id != "" && !streamedArguments[id] {
					return emit("toolUseEvent", map[string]any{"toolUseEvent": map[string]any{"toolUseId": id, "name": activeCalls[id], "input": item.Get("arguments").String(), "stop": true}})
				}
			}
		case "error", "response.failed":
			errValue := gjson.GetBytes([]byte(raw), "error")
			if typ == "response.failed" {
				errValue = gjson.GetBytes([]byte(raw), "response.error")
			}
			return fmt.Errorf("%w: %s", ErrResponsesStream, firstNonEmptyResponse(errValue.Get("message").String(), errValue.Get("code").String(), errValue.Get("type").String(), "unknown"))
		}
		return nil
	}
	for scanner.Scan() {
		line := scanner.Text()
		if line == "" {
			if err := flush(); err != nil {
				return err
			}
			continue
		}
		if strings.HasPrefix(line, "data:") {
			data = append(data, strings.TrimSpace(strings.TrimPrefix(line, "data:")))
		}
	}
	if err := scanner.Err(); err != nil {
		return err
	}
	return flush()
}

func firstResponseCallID(item gjson.Result) string {
	return firstNonEmptyResponse(item.Get("call_id").String(), item.Get("id").String())
}
func firstNonEmptyResponse(values ...string) string {
	for _, value := range values {
		if strings.TrimSpace(value) != "" {
			return value
		}
	}
	return ""
}

func writeResponsesSyntheticEvent(target io.Writer, eventType string, payload any) error {
	encoded, err := json.Marshal(payload)
	if err != nil {
		return err
	}
	headers := make([]byte, 0, len(eventType)+16)
	headers = append(headers, byte(len(":event-type")))
	headers = append(headers, ":event-type"...)
	headers = append(headers, 7)
	var length [2]byte
	binary.BigEndian.PutUint16(length[:], uint16(len(eventType)))
	headers = append(headers, length[:]...)
	headers = append(headers, eventType...)

	totalLength := uint32(12 + len(headers) + len(encoded) + 4)
	var prelude [12]byte
	binary.BigEndian.PutUint32(prelude[0:4], totalLength)
	binary.BigEndian.PutUint32(prelude[4:8], uint32(len(headers)))
	if _, err := target.Write(prelude[:]); err != nil {
		return err
	}
	if _, err := target.Write(headers); err != nil {
		return err
	}
	if _, err := target.Write(encoded); err != nil {
		return err
	}
	var crc [4]byte
	_, err = target.Write(crc[:])
	return err
}
