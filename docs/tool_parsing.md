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
- deepseek_v41
- glm45_moe
- glm47_moe
- step3
- kimik2
- minimax_m2

### Streaming parsing

The inference loop sends token IDs to the HTTP server. Each API request
owns its incremental decoder. An `ApiEvent::Token` pairs a text fragment
with every ID consumed since the last fragment. A multibyte character
can require several tokens. The CLI and library retain their existing
`StreamItem::Token` interface. Non-streaming requests replay generated IDs
through the same parser when the tokenizer provides native markers.

Both Chat Completions and Anthropic Messages pass these fragments to
`StreamToolParser::feed`. It selects a parser and marker configuration
by model. Some formats have dedicated control IDs. Others require text
matching across fragments.

- When both reasoning markers have dedicated IDs, those IDs select the
  channel. Spelling the same text with ordinary tokens does not switch
  channels. A tool example in reasoning stays in reasoning, and a
  reasoning marker inside a buffered call stays in the argument.
- Several DSML tags share the token `｜DSML｜`. Fullwidth vertical lines
  (U+FF5C) are required. The two newlines before `<｜DSML｜ calls>` belong
  to the opener. The chat template adds them back on replay. When the
  tokenizer provides a DSML ID, the parser checks the ID and validates
  the surrounding tag syntax before accepting a batch.
- Muse Glimmer uses ATEM tags and preserves the whitespace before a call.
  Other formats retain their existing model parsers and text adapters.

For Chat Completions, the streaming path works in three stages.

1. The parser separates text from possible tool payloads. It can fall
   back to parsing a complete envelope, including at end of stream.
   An unfinished DeepSeek batch cannot dispatch its individual calls.
2. With `XINFER_STREAM_AS_REASONING_CONTENT` enabled, the server routes
   text into `delta.content` or `delta.reasoning_content`. A prompt ending
   in a reasoning opener starts in reasoning mode. The server holds a
   possible partial marker until it can classify it. A marker inside
   a parsed argument belongs to the argument.
3. The server applies the requested tool choice and validation policy
   before emitting complete indexed calls in `delta.tool_calls`, followed
   by a finish chunk and optional usage. The agent consumes text and
   structured calls. It does not append reasoning deltas to visible text.

Anthropic Messages converts parsed events into indexed content blocks. Test each endpoint separately. In particular, compare
the concatenated fields and parsed arguments across chunk boundaries,
since the number of fragments can vary.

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

### OpenAI Responses and assistant phases

POST `/v1/responses` supports text conversations with client-executed function tools and plain-text custom tools. For the wire format see [OpenAI’s function calling guide](https://developers.openai.com/api/docs/guides/function-calling) and [Responses migration guide](https://developers.openai.com/api/docs/guides/migrate-to-responses).

| Feature | Responses | Chat Completions |
| --- | --- | --- |
| Function definition | `type: function` with top-level `name`, `parameters` and optional `strict` | Definition nested under `function` |
| Call | A `function_call` output item with a JSON argument string | An assistant `tool_calls` entry with `function.arguments` |
| Result | A `function_call_output` with the same `call_id` as the call | A `tool` message whose `tool_call_id` matches the call's `id` |
| Choice | `auto`, `none`, `required`, named function or `allowed_tools` with `mode` and `tools` | Same modes with nested `function` and `allowed_tools` objects |
| Multiple calls | Return one result per call, in any order within a batch | Same rule. Set `parallel_tool_calls: false` on either API to return at most one call |

OpenAI defines [phase on assistant messages](https://developers.openai.com/api/docs/guides/reasoning#phase-parameter). The agent asks the model to place brief progress text alongside real calls and to answer after checking the results. xInfer assigns `commentary` to preambles and `final_answer` to completed answers using the model's finish reason. Calls, results and user messages carry no phase. Truncated output has no final phase. During streaming the phase becomes known when the assistant message finishes. Use the `response.output_item.done` item or the final response for replay. Chat Completions accepts assistant phases in replayed history. A model template can read `message.phase` when it supports that field.

With `strict: true`, close each object with `additionalProperties: false` and require every property. Represent optional values with nullable types. xInfer checks the generated arguments against the schema. A required choice fails if no valid call is produced. Multiple calls describe a batch. The built-in agent still applies permissions to each action and runs local tools serially.

#### Continuing from a tool call

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="local")
model = client.models.list().data[0].id
tools = [dict(type="function", name="lookup", strict=True, parameters={
    "type": "object", "properties": {"city": {"type": "string"}},
    "required": ["city"], "additionalProperties": False,
})]
history = [dict(role="user", content="Look up the tag for Paris.")]
first = client.responses.create(model=model, input=history, tools=tools,
                                tool_choice="required", parallel_tool_calls=False, store=False)
history.extend(first.output)
for item in first.output:
    if item.type == "function_call":
        # A local fixture supplies the result. Validate and authorize real calls first.
        history.append(dict(type="function_call_output", call_id=item.call_id, output="COBALT"))
final = client.responses.create(model=model, input=history, tools=tools, tool_choice="none", store=False)
print(final.output_text)
```

Replay all output items in order, including reasoning and commentary. For [server-side continuation](https://developers.openai.com/api/docs/guides/conversation-state), opt in with `store: true` on the earlier request and send `previous_response_id` plus only the new items. Send current instructions and tools again. Local storage defaults to off. A server holds up to 128 histories or 16 MiB in memory. IDs expire after one hour, eviction or restart. Treat IDs as private.

For `type: custom` with text input, use `custom_tool_call` and `custom_tool_call_output`. The adapter wraps free text in a single string argument for the local parser. The endpoint streams [Responses SSE events](https://developers.openai.com/api/docs/guides/streaming-responses) and sends argument deltas once a complete call passes validation. This covers foreground text and tool workflows. Hosted tools, grammar-constrained custom tools, encrypted reasoning, background jobs and remote conversation management are outside this endpoint’s scope.

### History and prefix reuse

Send the assistant's structured calls back with their IDs. For Chat Completions, follow each call batch with one `role: tool` message per ID. For Anthropic, put the matching `tool_result` blocks first in the next user message. Results are paired by ID and rendered in call order for templates that omit IDs.

Send the original history on each turn. Put reasoning in `reasoning_content`
when available. Changing earlier content, tool definitions or reasoning
settings can shorten the shared token prefix.

At model load, xInfer checks byte-level and byte-fallback BPE tokenizers.
The single-sequence post-processor must preserve the input IDs, and every
added marker must round-trip as ordinary text without producing reserved
IDs. For compatible tokenizers, a literal `<think>` in a message,
tool result, argument or tool description keeps its exact spelling. The
template's own `<think>` still produces the reasoning control ID. A
temporary separator distinguishes the two during rendering and is removed
before tokenization. Stored history stays unchanged.

Use message input when counting chat tokens. Raw text input to
`/tokenize` uses the native tokenizer directly, so re-encoding a rendered
string alone can give a different count. Tokenizers that fail the
compatibility checks retain the existing zero-width non-joiner fallback
for message text.

The local SDK regression test is described in [the agent test guide](../tests/agent/README.md#tool-protocols).
