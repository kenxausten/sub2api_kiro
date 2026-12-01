package apicompat

import (
	"encoding/json"
	"testing"

	"github.com/stretchr/testify/require"
)

func TestResponsesToAnthropicRequest_Opus55MinimalEffortMapsToLow(t *testing.T) {
	req := &ResponsesRequest{
		Model:     "claude-opus-5-5",
		Input:     json.RawMessage(`[{"role":"user","content":"hello"}]`),
		Reasoning: &ResponsesReasoning{Effort: "minimal"},
	}

	out, err := ResponsesToAnthropicRequest(req)
	require.NoError(t, err)
	require.NotNil(t, out.Thinking)
	require.Equal(t, "adaptive", out.Thinking.Type)
	require.NotNil(t, out.OutputConfig)
	require.Equal(t, "low", out.OutputConfig.Effort)
}
