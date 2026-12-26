//! Responses wire adapter for client-executed tools. Both delivery modes consume
//! the same validated, normalized chat stream. No tool is executed by this route.
use super::{
    server,
    streaming::{ChatResponse, Streamer, StreamingStatus},
    ChatCompletionRequest, ChatMessage, ChatResponder, PublicToolCall, ServerData, Usage,
};
use crate::utils::chat_template::assistant_phase;
use anyhow::{bail, ensure, Context, Result};
use axum::{
    extract::State,
    response::{
        sse::{Event, KeepAlive},
        IntoResponse, Response, Sse,
    },
    Extension, Json,
};
use serde_json::{json, Value};
use std::{
    collections::{HashSet, VecDeque},
    convert::Infallible,
    sync::Arc,
    time::{Duration, Instant},
};

fn id(prefix: &str) -> String {
    format!("{prefix}_{}", uuid::Uuid::new_v4().simple())
}

// Keep explicit store=true continuations local to this router. Unpredictable
// response IDs are bearer capabilities. Never inherit a prior instructions field.
#[derive(Default, Clone)]
pub(super) struct Store(Arc<parking_lot::Mutex<VecDeque<(Instant, String, Vec<u8>)>>>);
impl Store {
    fn get(&self, id: &str) -> Result<Vec<Value>> {
        let entries = self.0.lock();
        let (_, _, bytes) = entries.iter()
            .find(|(t, key, _)| key == id && t.elapsed() < Duration::from_secs(3600))
            .context("Unknown or expired previous_response_id. Replay history or set store=true on the earlier request.")?;
        Ok(serde_json::from_slice(bytes)?)
    }
    fn put(&self, id: &str, history: &[Value]) -> Result<()> {
        const MAX: usize = 16 * 1024 * 1024;
        let bytes = serde_json::to_vec(history)?;
        ensure!(bytes.len() <= MAX, "Response history too large to store");
        let mut entries = self.0.lock();
        while entries.len() >= 128
            || entries.iter().map(|e| e.2.len()).sum::<usize>() + bytes.len() > MAX
        {
            entries.pop_front();
        }
        entries.push_back((Instant::now(), id.to_owned(), bytes));
        Ok(())
    }
}

fn text(value: &Value) -> Result<String> {
    if let Some(s) = value.as_str() {
        return Ok(s.into());
    }
    let mut s = String::new();
    for part in value
        .as_array()
        .context("Expected a string or text content parts")?
    {
        ensure!(
            matches!(
                part["type"].as_str(),
                Some(
                    "input_text"
                        | "output_text"
                        | "text"
                        | "reasoning_text"
                        | "summary_text"
                        | "refusal"
                )
            ),
            "Only text content is supported"
        );
        s.push_str(
            part["text"]
                .as_str()
                .or_else(|| part["refusal"].as_str())
                .context("Missing text")?,
        );
    }
    Ok(s)
}

fn field<'a>(item: &'a Value, key: &str) -> Result<&'a str> {
    item[key]
        .as_str()
        .filter(|s| !s.trim().is_empty())
        .with_context(|| format!("Missing {key}"))
}

fn messages(input: &[Value]) -> Result<Vec<ChatMessage>> {
    let mut out: Vec<ChatMessage> = vec![];
    let mut reasoning = None;
    let mut pending = std::collections::HashMap::new();
    for item in input {
        let kind = item["type"].as_str().unwrap_or("message");
        ensure!(
            item["phase"].is_null() || (kind == "message" && item["role"] == "assistant"),
            "phase is only valid on assistant messages"
        );
        match kind {
            "message" => {
                let role = match field(item, "role")? {
                    "developer" => "system",
                    role @ ("system" | "user" | "assistant") => role,
                    _ => bail!("Invalid message role"),
                };
                let mut m = ChatMessage::text(role, text(&item["content"])?);
                m.phase = serde_json::from_value(item["phase"].clone())?;
                if role == "assistant" {
                    m.reasoning_content = reasoning.take();
                }
                out.push(m);
            }
            "reasoning" => {
                ensure!(
                    item["encrypted_content"].is_null(),
                    "Encrypted reasoning is not supported"
                );
                let parts = if item["content"].is_array() {
                    &item["content"]
                } else {
                    &item["summary"]
                };
                reasoning = Some(text(parts)?);
            }
            "function_call" | "custom_tool_call" => {
                let custom = kind == "custom_tool_call";
                let call = field(item, "call_id")?;
                let args = if custom {
                    json!({"input":item["input"].as_str().context("Missing custom input")?})
                        .to_string()
                } else {
                    field(item, "arguments")?.to_owned()
                };
                ensure!(
                    serde_json::from_str::<Value>(&args)?.is_object(),
                    "Function arguments must encode an object"
                );
                let tc = crate::tools::new_tool_call(call, field(item, "name")?, args);
                ensure!(pending.insert(call, custom).is_none(), "Duplicate call_id");
                if out.last().is_none_or(|m| {
                    m.role != "assistant"
                        || m.phase == Some(crate::utils::chat_template::AssistantPhase::FinalAnswer)
                }) {
                    out.push(ChatMessage::with_tool_calls(vec![]));
                }
                let m = out.last_mut().unwrap();
                if reasoning.is_some() {
                    m.reasoning_content = reasoning.take();
                }
                m.tool_calls.get_or_insert_with(Vec::new).push(tc);
            }
            "function_call_output" | "custom_tool_call_output" => {
                let call = field(item, "call_id")?;
                ensure!(
                    pending.remove(call) == Some(kind == "custom_tool_call_output"),
                    "Unmatched or duplicate tool output for {call}"
                );
                out.push(ChatMessage::tool_result(call, text(&item["output"])?));
            }
            _ => bail!("Unsupported input item {kind}"),
        }
    }
    ensure!(
        pending.is_empty(),
        "Provide a matching output for every tool call"
    );
    ensure!(!out.is_empty(), "Missing input messages");
    Ok(out)
}

fn named(tool: &Value) -> Result<Value> {
    ensure!(
        matches!(tool["type"].as_str(), Some("function" | "custom")),
        "Expected a function or custom tool"
    );
    Ok(json!({"type":"function","function":{"name":field(tool,"name")?}}))
}

fn choice(v: &Value) -> Result<Value> {
    if v.is_null() || v.is_string() {
        return Ok(v.clone());
    }
    if v["type"] == "allowed_tools" {
        let tools = v["tools"]
            .as_array()
            .context("Missing allowed tools")?
            .iter()
            .map(named)
            .collect::<Result<Vec<_>>>()?;
        return Ok(
            json!({"type":"allowed_tools","allowed_tools":{"mode":v["mode"],"tools":tools}}),
        );
    }
    named(v)
}

struct Turn {
    response: Value,
    history: Vec<Value>,
    store: Store,
    custom: HashSet<String>,
    queue: VecDeque<Value>,
    sequence: usize,
    streaming: bool,
    reasoning: String,
    content: String,
    calls: Vec<PublicToolCall>,
    done: bool,
}

impl Turn {
    fn new(store: Store, r: Value) -> Result<(Self, ChatCompletionRequest)> {
        ensure!(
            r["background"] != true
                && r["conversation"].is_null()
                && r["context_management"].is_null()
                && r["prompt"].is_null(),
            "Use explicit input or previous_response_id with foreground generation"
        );
        for key in ["store", "stream", "parallel_tool_calls"] {
            ensure!(
                r[key].is_null() || r[key].is_boolean(),
                "{key} must be a boolean"
            );
        }
        let mut history = if r["previous_response_id"].is_null() {
            vec![]
        } else {
            store.get(field(&r, "previous_response_id")?)?
        };
        match &r["input"] {
            Value::String(s) => history.push(json!({"type":"message","role":"user","content":s})),
            Value::Array(a) => history.extend(a.iter().cloned()),
            _ => bail!("Expected string or array input"),
        }
        let mut msgs = messages(&history)?;
        if let Some(prompt) = r["instructions"].as_str() {
            msgs.insert(0, ChatMessage::text("system", prompt));
        }
        let mut tools = vec![];
        let mut custom = HashSet::new();
        let mut names = HashSet::new();
        let requested = if r["tools"].is_null() {
            vec![]
        } else {
            r["tools"]
                .as_array()
                .context("tools must be an array")?
                .clone()
        };
        for tool in &requested {
            let kind = field(tool, "type")?;
            ensure!(
                matches!(kind, "custom" | "function"),
                "Unsupported tool type {kind}"
            );
            let name = field(tool, "name")?;
            ensure!(names.insert(name), "Duplicate tool {name}");
            let mut function = tool.clone();
            function.as_object_mut().unwrap().remove("type");
            if kind == "custom" {
                ensure!(
                    tool["format"].is_null() || tool["format"]["type"] == "text",
                    "Only plain-text custom tools are supported"
                );
                custom.insert(name.to_owned());
                function = json!({"name":name,"description":tool["description"],"strict":true,"parameters":{"type":"object","properties":{"input":{"type":"string"}},"required":["input"],"additionalProperties":false}});
            } else if function["parameters"].is_null() {
                function["parameters"] = json!({"type":"object","properties":{},"required":[],"additionalProperties":false});
            }
            tools.push(json!({"type":"function","function":function}));
        }
        let selected = if r["tool_choice"].is_null() {
            json!("auto")
        } else {
            r["tool_choice"].clone()
        };
        let mut mode = choice(&selected)?;
        if selected.is_object() {
            let targets = if selected["type"] == "allowed_tools" {
                selected["tools"]
                    .as_array()
                    .context("Expected tools list")?
                    .as_slice()
            } else {
                std::slice::from_ref(&selected)
            };
            for target in targets {
                let name = field(target, "name")?;
                ensure!(
                    names.contains(name) && custom.contains(name) == (target["type"] == "custom"),
                    "Unknown tool or incorrect tool type for {name}"
                );
            }
        }
        if tools.is_empty() {
            ensure!(
                mode == "auto" || mode == "none",
                "tool_choice requires available tools"
            );
            mode = json!("none");
        }
        let format = &r["text"]["format"];
        let response_format = match format["type"].as_str() {
            Some("json_schema") => json!({"type":"json_schema","json_schema":format}),
            Some("json_object") => format.clone(),
            None | Some("text") => Value::Null,
            _ => bail!("Unsupported text format"),
        };
        let model = field(&r, "model")?;
        let parallel = r["parallel_tool_calls"].as_bool().unwrap_or(true);
        let req: ChatCompletionRequest = serde_json::from_value(
            json!({"model":model,"messages":msgs,"stream":true,
            "temperature":r["temperature"],"top_p":r["top_p"],"max_tokens":r["max_output_tokens"],"tools":tools,
            "tool_choice":mode,"parallel_tool_calls":parallel,"thinking":r["thinking"],"reasoning_effort":r["reasoning"]["effort"],"response_format":response_format}),
        )?;
        let response = json!({"id":id("resp"),"object":"response","created_at":chrono::Utc::now().timestamp(),
            "status":"in_progress","error":null,"incomplete_details":null,"instructions":r["instructions"],
            "previous_response_id":r["previous_response_id"],"model":model,"output":[],"parallel_tool_calls":parallel,
            "tool_choice":selected,"tools":requested,"store":r["store"]==true,"usage":null,"metadata":r["metadata"],
            "max_output_tokens":r["max_output_tokens"],"temperature":r["temperature"],"top_p":r["top_p"],"reasoning":r["reasoning"],"text":r["text"]});
        let mut turn = Self {
            response,
            history,
            store,
            custom,
            queue: VecDeque::new(),
            sequence: 0,
            streaming: r["stream"] == true,
            content: String::new(),
            reasoning: String::new(),
            calls: vec![],
            done: false,
        };
        turn.emit("response.created", json!({"response":turn.response}));
        turn.emit("response.in_progress", json!({"response":turn.response}));
        Ok((turn, req))
    }

    fn emit(&mut self, kind: &str, mut fields: Value) {
        if self.streaming {
            fields["type"] = json!(kind);
            fields["sequence_number"] = json!(self.sequence);
            self.sequence += 1;
            self.queue.push_back(fields);
        }
    }
    fn add(&mut self, item: Value) -> usize {
        let list = self.response["output"].as_array_mut().unwrap();
        let i = list.len();
        list.push(item.clone());
        self.emit(
            "response.output_item.added",
            json!({"output_index":i,"item":item}),
        );
        i
    }
    fn finish_item(&mut self, i: usize) {
        self.emit(
            "response.output_item.done",
            json!({"output_index":i,"item":self.response["output"][i]}),
        );
    }
    fn finish_reasoning(&mut self) {
        if self.reasoning.is_empty() {
            return;
        }
        let i=self.add(json!({"id":id("rs"),"type":"reasoning","status":"in_progress","summary":[],"content":[]}));
        self.response["output"][i]["content"] =
            json!([{"type":"reasoning_text","text":std::mem::take(&mut self.reasoning)}]);
        self.response["output"][i]["status"] = json!("completed");
        self.finish_item(i);
    }
    fn delta(&mut self, s: &str) {
        if s.is_empty() {
            return;
        }
        if self.content.is_empty() {
            self.finish_reasoning();
            let i=self.add(json!({"id":id("msg"),"type":"message","role":"assistant","status":"in_progress","content":[]}));
            self.emit("response.content_part.added",json!({"output_index":i,"content_index":0,"item_id":self.response["output"][i]["id"],"part":{"type":"output_text","text":"","annotations":[],"logprobs":[]}}));
        }
        self.content.push_str(s);
        let i = self.response["output"].as_array().unwrap().len() - 1;
        self.emit("response.output_text.delta",json!({"output_index":i,"content_index":0,"item_id":self.response["output"][i]["id"],"delta":s,"logprobs":[]}));
    }
    fn call(&mut self, call: PublicToolCall) -> Result<()> {
        let custom = self.custom.contains(&call.function.name);
        let args = call.function.arguments.context("Missing arguments")?;
        let (kind, key, prefix, value) = if custom {
            let parsed: Value = serde_json::from_str(&args)?;
            (
                "custom_tool_call",
                "input",
                "custom_tool_call_input",
                parsed["input"]
                    .as_str()
                    .context("Expected custom input")?
                    .to_owned(),
            )
        } else {
            (
                "function_call",
                "arguments",
                "function_call_arguments",
                args,
            )
        };
        let item_id = id(if custom { "ctc" } else { "fc" });
        let i=self.add(json!({"type":kind,"id":item_id,"call_id":call.id,"name":call.function.name,"status":"in_progress",(key):""}));
        self.emit(
            &format!("response.{prefix}.delta"),
            json!({"output_index":i,"item_id":item_id,"delta":value}),
        );
        self.emit(
            &format!("response.{prefix}.done"),
            json!({"output_index":i,"item_id":item_id,"name":call.function.name,(key):value}),
        );
        let item = &mut self.response["output"][i];
        item[key] = json!(value);
        item["status"] = json!("completed");
        self.finish_item(i);
        Ok(())
    }
    fn complete(&mut self, reason: &str) -> Result<()> {
        let status = if reason == "length" {
            "incomplete"
        } else {
            "completed"
        };
        if self.content.is_empty() {
            self.finish_reasoning();
        } else {
            let i = self.response["output"].as_array().unwrap().len() - 1;
            let item_id = self.response["output"][i]["id"].clone();
            let part =
                json!({"type":"output_text","text":self.content,"annotations":[],"logprobs":[]});
            self.emit("response.output_text.done",json!({"output_index":i,"content_index":0,"item_id":item_id,"text":self.content,"logprobs":[]}));
            self.emit(
                "response.content_part.done",
                json!({"output_index":i,"content_index":0,"item_id":item_id,"part":part}),
            );
            let item = &mut self.response["output"][i];
            item["content"] = json!([part]);
            item["status"] = json!(status);
            item["phase"] = json!(assistant_phase(reason));
            self.finish_item(i);
        }
        for call in std::mem::take(&mut self.calls) {
            self.call(call)?;
        }
        if reason == "length" {
            self.response["incomplete_details"] = json!({"reason":"max_output_tokens"});
        }
        self.response["status"] = json!(status);
        self.response["completed_at"] = json!(chrono::Utc::now().timestamp());
        if self.response["store"] == true {
            self.history
                .extend_from_slice(self.response["output"].as_array().unwrap());
            self.store
                .put(field(&self.response, "id")?, &self.history)?;
        }
        self.emit(
            &format!("response.{status}"),
            json!({"response":self.response}),
        );
        self.done = true;
        Ok(())
    }
    fn usage(&mut self, u: Usage) {
        self.response["usage"] = json!({"input_tokens":u.prompt_tokens,"output_tokens":u.completion_tokens,
            "total_tokens":u.total_tokens,"input_tokens_details":{"cached_tokens":u.prompt_tokens_details.map_or(0,|d|d.cached_tokens)},
            "output_tokens_details":{"reasoning_tokens":u.completion_tokens_details.map_or(0,|d|d.reasoning_tokens)}});
    }
    async fn step(&mut self, stream: &mut Streamer) -> Result<()> {
        match stream.rx.recv().await {
            Some(ChatResponse::Chunk(chunk)) => {
                if let Some(u) = chunk.usage {
                    self.usage(u);
                }
                for choice in chunk.choices {
                    if let Some(err) = choice.error {
                        bail!(
                            "{}",
                            err.first()
                                .and_then(|e| e.message.as_deref())
                                .unwrap_or("Generation failed")
                        );
                    }
                    if let Some(s) = choice.delta.reasoning_content {
                        self.reasoning.push_str(&s);
                    }
                    if let Some(s) = choice.delta.content {
                        self.delta(&s);
                    }
                    // xInfer publishes one complete validated batch, indexed in call order.
                    if let Some(calls) = choice.delta.tool_calls {
                        self.calls.extend(calls);
                    }
                    if let Some(reason) = choice.finish_reason {
                        stream.status = StreamingStatus::Stopped;
                        self.complete(&reason)?;
                    }
                }
            }
            Some(
                ChatResponse::InternalError(e)
                | ChatResponse::ModelError(e)
                | ChatResponse::ValidationError(e),
            ) => bail!(e),
            _ => bail!("Interrupted generation"),
        }
        Ok(())
    }
}

fn error(status: axum::http::StatusCode, message: String) -> Response {
    let kind = if status.is_client_error() {
        "invalid_request_error"
    } else {
        "server_error"
    };
    (
        status,
        Json(json!({"error":{"type":kind,"message":message,"code":kind,"param":null}})),
    )
        .into_response()
}

pub(super) async fn create(
    State(data): State<Arc<ServerData>>,
    Extension(store): Extension<Store>,
    Json(r): Json<Value>,
) -> Response {
    let (mut turn, req) = match Turn::new(store, r) {
        Ok(pair) => pair,
        Err(e) => return error(axum::http::StatusCode::BAD_REQUEST, e.to_string()),
    };
    let mut raw = match server::chat_completion(State(data), Json(req)).await {
        ChatResponder::Streamer(s) => s,
        ChatResponder::ValidationError(e) => return error(axum::http::StatusCode::BAD_REQUEST, e),
        other => return other.into_response(),
    };
    if !turn.streaming {
        while !turn.done {
            if let Err(e) = turn.step(&mut raw).await {
                return error(axum::http::StatusCode::INTERNAL_SERVER_ERROR, e.to_string());
            }
        }
        return Json(turn.response).into_response();
    }
    let events = futures::stream::unfold((turn, raw), |(mut turn, mut raw)| async move {
        while turn.queue.is_empty() && !turn.done {
            if let Err(e) = turn.step(&mut raw).await {
                turn.response["status"] = json!("failed");
                turn.response["error"] = json!({"code":"server_error","message":e.to_string()});
                turn.emit("response.failed", json!({"response":turn.response}));
                turn.done = true;
            }
        }
        let v = turn.queue.pop_front()?;
        let event = Event::default()
            .event(v["type"].as_str().unwrap())
            .data(v.to_string());
        Some((Ok::<_, Infallible>(event), (turn, raw)))
    });
    Sse::new(events)
        .keep_alive(KeepAlive::default())
        .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        server::build_messages_and_images, tools::FunctionCall,
        utils::chat_template::AssistantPhase,
    };

    #[test]
    fn commentary_is_message_metadata_and_survives_continuation() -> Result<()> {
        let store = Store::default();
        let (mut t, _) = Turn::new(
            store.clone(),
            json!({"model":"local","input":"check","stream":true,
            "instructions":"one turn only","store":true,"tools":[{"type":"function","name":"lookup"}]}),
        )?;
        t.delta("Checking.");
        t.calls.push(PublicToolCall {
            index: Some(0),
            id: "call_one".into(),
            type_: "function".into(),
            function: FunctionCall {
                name: "lookup".into(),
                arguments: Some("{}".into()),
            },
        });
        t.complete("tool_calls")?;
        let items = &t.response["output"];
        assert_eq!(items[0]["phase"], "commentary");
        assert!(items[1].get("phase").is_none());
        assert_eq!(items[1]["call_id"], "call_one");
        assert_ne!(items[1]["id"], "call_one");
        assert_eq!(t.queue.back().unwrap()["type"], "response.completed");
        for (i, e) in t.queue.iter().enumerate() {
            assert_eq!(e["sequence_number"], i);
        }
        assert!(t.queue.iter().any(
            |e| e["type"] == "response.output_item.done" && e["item"]["phase"] == "commentary"
        ));
        let (mut second, req) = Turn::new(
            store.clone(),
            json!({"model":"local","previous_response_id":t.response["id"],
            "input":[{"type":"function_call_output","call_id":"call_one","output":[{"type":"input_text","text":"ok"}]}]}),
        )?;
        let (history, _) = build_messages_and_images(&req.messages, None)?;
        assert_eq!(history.len(), 3);
        assert_eq!(history[0].role, "user");
        assert_eq!(history[1].phase, Some(AssistantPhase::Commentary));
        assert_eq!(history[2].content, "ok");
        second.delta("All done");
        second.complete("stop")?;
        assert_eq!(second.response["output"][0]["phase"], "final_answer");
        assert!(store.get(field(&second.response, "id")?).is_err());
        Ok(())
    }

    #[test]
    fn rejects_misplaced_phases_unmatched_outputs_and_unsupported_tools() {
        for item in [
            json!({"role":"user","phase":"commentary","content":"abc"}),
            json!({"role":"assistant","phase":"progress","content":"abc"}),
            json!({"type":"function_call","phase":"final_answer","call_id":"a","name":"file","arguments":"{}"}),
            json!({"type":"function_call_output","call_id":"unknown","output":"ok"}),
            json!({"type":"function_call","call_id":"a","name":"file","arguments":"{}"}),
        ] {
            assert!(messages(&[item]).is_err());
        }
        assert!(Turn::new(
            Store::default(),
            json!({"input":"hi","model":"x","tools":[{"type":"web_search"}]})
        )
        .is_err());
    }

    #[test]
    fn replay_multiple_tools_by_id_and_keep_custom_input_as_text() -> Result<()> {
        let (mut t, req) = Turn::new(
            Store::default(),
            json!({"input":[
            {"role":"user","content":"Read both"},
            {"type":"function_call","call_id":"a","name":"lookup","arguments":"{}"},
            {"type":"custom_tool_call","call_id":"b","name":"code","input":"print('ok')"},
            {"type":"custom_tool_call_output","call_id":"b","output":"second"},
            {"type":"function_call_output","call_id":"a","output":"first"}],
            "tools":[{"type":"custom","name":"code"}],"model":"x"}),
        )?;
        let (h, _) = build_messages_and_images(&req.messages, None)?;
        assert_eq!(h[2].content, "first");
        assert_eq!(h[3].content, "second");
        let call = &req.messages[1].tool_calls.as_ref().unwrap()[1];
        t.call(PublicToolCall {
            index: None,
            id: call.id.clone(),
            type_: "function".into(),
            function: call.function.clone(),
        })?;
        assert_eq!(t.response["output"][0]["input"], "print('ok')");
        assert_eq!(t.response["output"][0]["type"], "custom_tool_call");
        Ok(())
    }
}
