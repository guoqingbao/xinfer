## Tool Call Parsing

This project uses the model-specific parsers for parsing tool calls for both
streaming and non-streaming responses. The goal is to keep parsing logic
consistent across models while remaining robust to partial output and format
differences.

### Parser selection

Parser selection follows this order:

1. `--enforce-parser` (if provided and valid).
2. Model-based heuristics (model type + model id).
3. Fallback to `passthrough`.

If you pass an invalid name to `--enforce-parser`, the server returns an error
and includes the list of valid parser names.

Available parser names:

- passthrough
- json
- mistral
- qwen
- qwen_coder
- pythonic
- llama
- deepseek
- glm45_moe
- glm47_moe
- step3
- kimik2
- minimax_m2

### Streaming parsing

Streaming requests use incremental parsing logic. Each incoming token is appended to an internal buffer and fed into the parser. The parser emits streaming tool call fragments, which are accumulated into full tool calls.

When an end marker is detected (token id or `</tool_call>` tag), the stream parser:

1. Flushes any unstreamed arguments from the external parser.
2. Builds tool calls from the accumulated fragments.
3. If no tool calls were produced, falls back to `parse_complete_with_fallback`
   on the buffered content.

If parsing still fails, the buffered content is emitted as normal text so the
client does not lose output.

### Non-streaming parsing

Non-streaming requests reuse the same stream parser and call
`parse_complete_with_fallback`. This keeps parser selection and fallback logic
identical between streaming and non-streaming paths.

### Enforcing a parser

CLI (Rust server):

```
--enforce-parser qwen_coder
```

Python server example (`server.py` or `xinfer.server`):

```
--enforce-parser qwen_coder
```

### Tool choice and validation

OpenAI `required` and named function choices, and Anthropic `any` and named tool choices, automatically use guided decoding with the Qwen, Qwen Coder, MiniMax M2 and GLM 4.7 parsers. Other parsers depend on model output. The server still checks a requested function name. The `--enable-tool-grammar` flag also enables grammar generation for automatic tool selection.

Streaming and non-streaming use the same checks. Unknown tools, repeated or blank IDs and arguments that cannot be decoded to an object are rejected. Required keys are checked by default. This is a change from the previous permissive streaming default. To allow incomplete objects for a retry loop, set `strict: false` on an OpenAI tool or set `XINFER_STRICT_TOOL_CALL=0` for tools with no explicit strictness. Applications should validate arguments against their complete schema and authorize actions before execution.

### History and prefix reuse

Send the assistant's structured calls back with their IDs. Follow each OpenAI call batch with one `role: tool` message per ID. For Anthropic, put the matching `tool_result` blocks first in the next user message. Results are paired by ID and rendered in call order for templates that omit IDs.

The server escapes literal model control markers in the render copy of user text, tool results and argument values. It inserts a zero-width non-joiner inside the marker. Stored messages and structured protocol delimiters stay intact. Send the original history on each turn. Changing earlier content, tool definitions or reasoning settings can still shorten the shared token prefix.

The local SDK regression test is described in [the agent test guide](../tests/agent/README.md#tool-protocols).
