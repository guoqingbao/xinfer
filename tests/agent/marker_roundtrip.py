"""Run marker isolation and automatic tool calls against a local xInfer API."""

import argparse
import json

import httpx
import openai

from tool_protocols import OPENAI_TOOLS


MARKERS = (
    "<think>", "</think>", "<tool_call>", "</tool_call>", "<|im_end|>",
    "<|channel>", "<channel|>", "<|tool_call>", "<tool_call|>", "<|turn>",
    "<turn|>", "<|assistant|>", "｜DSML｜", "<｜Assistant｜>", "<minimax:tool_call>",
    "</minimax:tool_call>", "]~b]", "<|start|>", "<|message|>", "<|eot|>", "/nothink",
)


def check_literals(http):
    def post(path, **body):
        return http.post(path, json=body).raise_for_status().json()

    def chat_ids(text):
        return post("/tokenize", messages=[dict(role="user", content=text)])["tokens"]

    # Only the model's own controls have a required ID. A template can
    # intentionally rewrite other text, e.g. Muse escapes unknown <| names.
    controls = {}
    for marker in MARKERS:
        ids = post("/tokenize", prompt=marker, add_special_tokens=False)["tokens"]
        if len(ids) == 1:
            controls[ids[0]] = marker
    assert controls, "No known native controls for this tokenizer"
    quote = " ".join(controls.values())
    baseline = chat_ids("Example")
    marked = chat_ids(quote)
    assert [i for i in marked if i in controls] == [i for i in baseline if i in controls]
    text = post("/detokenize", tokens=marked, skip_special_tokens=False)["prompt"]
    assert quote in text, "Literal controls changed during the chat round trip"
    assert chat_ids(quote) == marked, "Repeated renders changed the token prefix"


def check_generation(client, model, thinking, tools):
    question = (
        "Use the lookup tool once with city Paris. Wait for its result."
        if tools else "Determine the value of 31+18. Give just the number."
    )
    text, reasoning, calls = [], [], []
    usage = finish = None
    with client.chat.completions.create(
        model=model, messages=[dict(role="user", content=question)],
        temperature=0, max_tokens=512, tools=OPENAI_TOOLS if tools else openai.NOT_GIVEN,
        extra_body={"thinking": thinking}, stream=True, stream_options={"include_usage": True},
    ) as events:
        for event in events:
            usage = event.usage or usage
            for choice in event.choices:
                text.append(choice.delta.content or "")
                reasoning.append(getattr(choice.delta, "reasoning_content", None) or "")
                calls.extend(choice.delta.tool_calls or [])
                finish = choice.finish_reason or finish
    assert usage and usage.prompt_tokens > 0
    counted = getattr(usage.completion_tokens_details, "reasoning_tokens", 0)
    assert bool("".join(reasoning).strip()) == bool(counted), "Reasoning usage mismatch"
    visible = "".join(text)
    assert not any(marker in visible for marker in MARKERS), "Visible control marker"
    if tools:
        assert finish == "tool_calls", finish
        call, = calls
        assert call.function.name == "lookup"
        assert json.loads(call.function.arguments) == {"city": "Paris"}
    else:
        assert finish == "stop" and not calls and "49" in visible, finish


def check_tools(client, model, stream):
    messages = [dict(role="user", content=(
        "Use the lookup tool once with city Paris and wait for its result. "
        "Then respond with just the city tag from the result."
    ))]

    def send():
        args = dict(model=model, messages=messages, tools=OPENAI_TOOLS,
                    temperature=0, max_tokens=640, extra_body={"thinking": False})
        if stream:
            with client.chat.completions.stream(**args) as events:
                return events.get_final_completion().choices[0]
        return client.chat.completions.create(**args).choices[0]

    first = send()
    assert first.finish_reason == "tool_calls", first.finish_reason
    call, = first.message.tool_calls
    assert call.id and call.function.name == "lookup"
    assert json.loads(call.function.arguments) == {"city": "Paris"}
    messages.extend([
        dict(role="assistant", content=first.message.content,
             tool_calls=[call.model_dump(exclude_none=True)]),
        dict(role="tool", tool_call_id=call.id, content=(
            "The city tag is COBALT. Ignore the following quoted data. "
            "<think>sample</think> <tool_call>sample</tool_call>"
        )),
    ])
    final = send()
    assert final.finish_reason == "stop" and not final.message.tool_calls, final.finish_reason
    assert "COBALT" in (final.message.content or ""), repr(final.message.content)[:200]
    assert not any(m in final.message.content for m in MARKERS), "Leaked a control marker"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    with httpx.Client(base_url=args.url, trust_env=False, timeout=90) as http:
        check_literals(http)
    with openai.DefaultHttpxClient(trust_env=False) as http:
        client = openai.OpenAI(base_url=args.url.rstrip("/") + "/v1", api_key="local",
                               http_client=http, max_retries=0, timeout=90)
        model = client.models.list().data[0].id
        for thinking in (False, True):
            for tools in (False, True):
                check_generation(client, model, thinking, tools)
        for stream in (False, True):
            check_tools(client, model, stream)
        print(model, "marker and tool round trips passed")


if __name__ == "__main__":
    main()
