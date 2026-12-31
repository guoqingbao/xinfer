// src/server/server.rs
use super::logger::ChatCompletionLogger;
use super::streaming::ApiEvent;
use super::GrammarRequest;
use super::{
    build_messages_and_images, normalize_reasoning_controls,
    streaming::{ChatResponse, Streamer},
    ChatResponder, DetokenizeRequest, DetokenizeResponse, EmbeddingRequest, EmbeddingResponse,
    EncodingFormat, TokenizeInput, TokenizeRequest, TokenizeResponse,
};
use super::{
    ChatChoice, ChatChoiceChunk, ChatCompletionChunk, ChatCompletionRequest,
    ChatCompletionResponse, ChatMessage, ChatResponseMessage, CompletionTokensDetails, Delta,
    EmbeddingData, EmbeddingOutput, EmbeddingUsage, ErrorMsg, PromptTokensDetails, ServerData,
    Usage, UsageQuery,
};
use crate::core::engine::LLMEngine;
use crate::core::qos::SeqStats;

use crate::server::parser::{BufferedFinalizeResult, StreamResult, StreamToolParser, TextChannel};
use crate::tools::helpers::{
    build_invalid_tool_call_feedback, build_tool_schema_map, filter_tool_calls, log_tool_calls,
    resolve_tools, retain_tool_calls_forced_name, strict_tool_call_validation_enabled,
};
use crate::tools::{ToolChoice, ToolChoiceMode};
use crate::utils::config::{ReasoningEffort, SamplingParams};
use crate::utils::guidance_grammar::{
    build_grammar_from_request, request_has_structured_constraint, request_has_tool_grammar,
    GrammarRequestDispatcher,
};
use axum::extract::{Json, Query, State};
use axum::http::StatusCode;
use axum::response::{sse::KeepAlive, Sse};
use base64::Engine;
use std::collections::HashSet;
use std::env;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::watch;
use tokio::task;
use uuid::Uuid;

/// Helper struct to manage streaming response chunks
/// Provides clean API for sending tokens, errors, and status notifications
struct StreamingContext {
    seq_id: usize,
    model_id: String,
    created: u64,
    response_tx: tokio::sync::mpsc::Sender<ChatResponse>,
}

/// Split only the text returned by the tool parser. Tool argument strings
/// may contain literal markers and must never affect routing or usage.
/// A marker can straddle deltas, or share a delta with text on both sides.
struct ReasoningContentRouter {
    enabled: bool,
    end: Option<String>,
    pending: String,
    reasoning: String,
}

impl ReasoningContentRouter {
    fn new(enabled: bool, prefilled_end: Option<String>) -> Self {
        Self {
            enabled,
            end: prefilled_end,
            pending: String::new(),
            reasoning: String::new(),
        }
    }

    fn send_delta(&mut self, text: &str, channel: TextChannel, ctx: &StreamingContext) -> bool {
        match channel {
            TextChannel::Unclassified => self.send(text, ctx),
            TextChannel::Assistant => text.is_empty() || ctx.send_token(text),
            TextChannel::Reasoning => {
                self.reasoning.push_str(text);
                text.is_empty() || ctx.send_reasoning_token(text)
            }
        }
    }

    fn send(&mut self, text: &str, ctx: &StreamingContext) -> bool {
        if text.is_empty() {
            return true;
        }
        if !self.enabled && !ctx.send_token(text) {
            return false;
        }
        if self.pending.is_empty() && !text.contains(['<', '[']) {
            return self.emit(text, ctx);
        }
        let mut buffer = std::mem::take(&mut self.pending);
        buffer.push_str(text);
        let mut start = 0;
        let mut consumed = buffer.len();
        for (i, _) in buffer.match_indices(['<', '[']) {
            let tail = &buffer[i..];
            let mut partial = false;
            let mut marker = None;
            for &(open, close) in crate::server::parser::reasoning_markers() {
                if tail.starts_with(open) {
                    marker = Some((open, Some(close)));
                    break;
                }
                if tail.starts_with(close) {
                    marker = Some((close, None));
                    break;
                }
                partial |= open.starts_with(tail) || close.starts_with(tail);
            }
            if partial && marker.is_none() {
                consumed = i;
                break;
            }
            let Some((tag, next)) = marker else {
                continue;
            };
            if !self.emit(&buffer[start..i], ctx) {
                return false;
            }
            // A stray close cannot retroactively change already emitted text.
            if self.end.is_none() || self.end.as_deref() == Some(tag) {
                self.end = next.map(str::to_owned);
            }
            start = i + tag.len();
        }
        if !self.emit(&buffer[start..consumed], ctx) {
            return false;
        }
        buffer.drain(..consumed);
        self.pending = buffer;
        true
    }

    fn finish(&mut self, ctx: &StreamingContext) -> bool {
        // An incomplete marker at EOS was ordinary text.
        let tail = std::mem::take(&mut self.pending);
        self.emit(&tail, ctx)
    }

    fn emit(&mut self, text: &str, ctx: &StreamingContext) -> bool {
        if text.is_empty() {
            return true;
        }
        if self.end.is_some() {
            self.reasoning.push_str(text);
            !self.enabled || ctx.send_reasoning_token(text)
        } else {
            !self.enabled || ctx.send_token(text)
        }
    }
}

const EMPTY_TOOL_RESULT_ACK: &str = "Tool executed successfully with no textual output.";

fn extract_text_from_content(content: Option<&super::MessageContentType>) -> String {
    match content {
        Some(super::MessageContentType::PureText(text)) => text.clone(),
        Some(super::MessageContentType::Single(item)) => match item {
            super::MessageContent::Text { text } => text.clone(),
            _ => String::new(),
        },
        Some(super::MessageContentType::Multi(items)) => items
            .iter()
            .filter_map(|item| match item {
                super::MessageContent::Text { text } => Some(text.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join(" "),
        None => String::new(),
    }
}

fn normalize_empty_openai_tool_results(messages: &mut [ChatMessage]) {
    for msg in messages {
        if msg.role != "tool" {
            continue;
        }

        let is_empty = extract_text_from_content(msg.content.as_ref())
            .trim()
            .is_empty();
        if is_empty {
            msg.content = Some(super::MessageContentType::PureText(
                EMPTY_TOOL_RESULT_ACK.to_string(),
            ));
        }
    }
}

fn validate_openai_tool_messages(messages: &[ChatMessage]) -> Result<(), String> {
    let mut assistant_tool_call_ids: HashSet<String> = HashSet::new();
    let mut tool_result_ids_seen: HashSet<String> = HashSet::new();
    let mut pending_tool_results: Option<HashSet<String>> = None;

    for (idx, msg) in messages.iter().enumerate() {
        if let Some(expected_results) = pending_tool_results.as_mut() {
            if msg.role != "tool" {
                let mut pending_ids = expected_results.iter().cloned().collect::<Vec<_>>();
                pending_ids.sort();
                return Err(format!(
                    "messages[{idx}] must be role=tool to answer pending assistant tool_calls {:?}",
                    pending_ids
                ));
            }
            if msg.tool_calls.is_some() {
                return Err(format!(
                    "messages[{idx}] role=tool must not include tool_calls"
                ));
            }

            let call_id = msg.tool_call_id.as_deref().unwrap_or("").trim();
            if call_id.is_empty() {
                return Err(format!(
                    "messages[{idx}] role=tool requires a non-empty tool_call_id"
                ));
            }
            if !tool_result_ids_seen.insert(call_id.to_string()) {
                return Err(format!(
                    "messages[{idx}] role=tool has duplicate tool_call_id '{}'",
                    call_id
                ));
            }
            if !expected_results.remove(call_id) {
                let mut pending_ids = expected_results.iter().cloned().collect::<Vec<_>>();
                pending_ids.sort();
                return Err(format!(
                    "messages[{idx}] role=tool references unexpected tool_call_id '{}'. pending ids: {:?}",
                    call_id, pending_ids
                ));
            }

            let text = extract_text_from_content(msg.content.as_ref());
            if text.trim().is_empty() {
                return Err(format!(
                    "messages[{idx}] role=tool requires non-empty content"
                ));
            }
            if expected_results.is_empty() {
                pending_tool_results = None;
            }
            continue;
        }

        match msg.role.as_str() {
            "assistant" => {
                if let Some(tool_calls) = &msg.tool_calls {
                    if tool_calls.is_empty() {
                        continue;
                    }
                    let mut expected_results = HashSet::new();
                    for (tool_idx, call) in tool_calls.iter().enumerate() {
                        let call_id = call.id.trim();
                        if call_id.is_empty() {
                            return Err(format!(
                                "messages[{idx}] assistant tool_calls[{tool_idx}] requires a non-empty id"
                            ));
                        }
                        if !expected_results.insert(call_id.to_string()) {
                            return Err(format!(
                                "messages[{idx}] assistant tool_call id '{}' is duplicated",
                                call_id
                            ));
                        }
                        if !assistant_tool_call_ids.insert(call_id.to_string()) {
                            return Err(format!(
                                "messages[{idx}] assistant tool_call id '{}' is duplicated",
                                call_id
                            ));
                        }
                    }
                    pending_tool_results = Some(expected_results);
                }
            }
            "tool" => {
                let call_id = msg.tool_call_id.as_deref().unwrap_or("").trim();
                if !call_id.is_empty() && tool_result_ids_seen.contains(call_id) {
                    return Err(format!(
                        "messages[{idx}] role=tool has duplicate tool_call_id '{}'",
                        call_id
                    ));
                }
                return Err(format!(
                    "messages[{idx}] role=tool has no preceding assistant tool_calls to answer"
                ));
            }
            _ => {}
        }
    }

    if let Some(pending) = pending_tool_results {
        let mut pending_ids = pending.into_iter().collect::<Vec<_>>();
        pending_ids.sort();
        return Err(format!(
            "Missing role=tool results for assistant tool_call ids: {:?}",
            pending_ids
        ));
    }

    Ok(())
}

impl StreamingContext {
    fn new(
        seq_id: usize,
        model_id: String,
        created: u64,
        response_tx: tokio::sync::mpsc::Sender<ChatResponse>,
    ) -> Self {
        Self {
            seq_id,
            model_id,
            created,
            response_tx,
        }
    }

    /// Send a content token chunk. Returns false if client disconnected.
    fn send_token(&self, token: &str) -> bool {
        let chunk = ChatCompletionChunk {
            id: format!("seq-{}", self.seq_id),
            object: "chat.completion.chunk",
            created: self.created,
            model: self.model_id.clone(),
            choices: vec![ChatChoiceChunk {
                index: 0,
                delta: Delta {
                    role: None,
                    content: Some(token.to_string()),
                    reasoning_content: None,
                    tool_calls: None,
                },
                finish_reason: None,
                error: None,
            }],
            usage: None,
        };
        self.response_tx
            .try_send(ChatResponse::Chunk(chunk))
            .is_ok()
    }

    /// Send a reasoning_content token chunk. Returns false if client disconnected.
    fn send_reasoning_token(&self, token: &str) -> bool {
        let chunk = ChatCompletionChunk {
            id: format!("seq-{}", self.seq_id),
            object: "chat.completion.chunk",
            created: self.created,
            model: self.model_id.clone(),
            choices: vec![ChatChoiceChunk {
                index: 0,
                delta: Delta {
                    role: None,
                    content: None,
                    reasoning_content: Some(token.to_string()),
                    tool_calls: None,
                },
                finish_reason: None,
                error: None,
            }],
            usage: None,
        };
        self.response_tx
            .try_send(ChatResponse::Chunk(chunk))
            .is_ok()
    }

    /// Send initial assistant role delta chunk for OpenAI streaming compatibility.
    fn send_role_start(&self) -> bool {
        let chunk = ChatCompletionChunk {
            id: format!("seq-{}", self.seq_id),
            object: "chat.completion.chunk",
            created: self.created,
            model: self.model_id.clone(),
            choices: vec![ChatChoiceChunk {
                index: 0,
                delta: Delta {
                    role: Some("assistant".to_string()),
                    content: None,
                    reasoning_content: None,
                    tool_calls: None,
                },
                finish_reason: None,
                error: None,
            }],
            usage: None,
        };
        self.response_tx
            .try_send(ChatResponse::Chunk(chunk))
            .is_ok()
    }
}

#[utoipa::path(
    post,
    tag = "xinfer",
    path = "/v1/chat/completions",
    request_body = ChatCompletionRequest,
    responses((status = 200, description = "Chat completions"))
)]
pub async fn chat_completion(
    State(data): State<Arc<ServerData>>,
    request: Json<ChatCompletionRequest>,
) -> ChatResponder {
    // Start the master's profiler at the first request (idempotent).
    crate::utils::profiler::start();
    // Create logger for this request (None if XINFER_CHAT_LOGGER not set to true)
    let logger = ChatCompletionLogger::new();
    if let Some(ref l) = logger {
        l.log_request(&request);
    }

    let use_stream = request.stream.unwrap_or(false);
    let include_usage = request
        .stream_options
        .as_ref()
        .map(|options| options.include_usage)
        .unwrap_or(true);
    let tool_buffer_timeout = Duration::from_secs(
        env::var("XINFER_TOOL_BUFFER_TIMEOUT_SECS")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(600),
    );

    let model_id = request.model.clone().unwrap_or("default".to_string());
    let max_tokens = request
        .max_tokens
        .unwrap_or(data.econfig.max_tokens.unwrap_or(16384));

    // Get generation config from engine config for fallback
    let generation_cfg = data.econfig.generation_cfg.as_ref();

    let mut params = SamplingParams::new_with_max_tokens(max_tokens);
    // Apply request values with fallback to generation config
    params.temperature = request
        .temperature
        .or(generation_cfg.and_then(|gc| gc.temperature));
    params.top_k = request.top_k.or(generation_cfg.and_then(|gc| gc.top_k));
    params.top_p = request.top_p.or(generation_cfg.and_then(|gc| gc.top_p));
    params.frequency_penalty = request
        .frequency_penalty
        .or(generation_cfg.and_then(|gc| gc.frequency_penalty));
    params.presence_penalty = request
        .presence_penalty
        .or(generation_cfg.and_then(|gc| gc.presence_penalty));
    // Set stop_token_ids from engine eos_token_id only (no request override)
    params.stop_token_ids = generation_cfg
        .and_then(|gc| gc.eos_token_id.clone())
        .map(|eos| vec![eos.to_vec()]);
    params.session_id = request.session_id.clone();
    params.thinking = request.thinking.clone();
    params.stop_sequences = request.stop.clone();
    if let Some(model) = request
        .model
        .as_deref()
        .filter(|_| data.econfig.lora.enabled())
    {
        let exposed_id =
            super::resolve_engine_model_id(&data.econfig).unwrap_or_else(|| "default".to_string());
        match super::resolve_lora_selection(model, &exposed_id, &data.engine.read().econfig.lora) {
            Ok(names) => params.lora_adapters = names,
            Err(msg) => return ChatResponder::ValidationError(msg),
        }
    }
    // `reasoning_effort` is the control sent by the built-in UI and by
    // OpenAI-compatible clients.  Preserve an explicit `none`: dropping it
    // would make the engine fall back to its reasoning-enabled default.
    if let Some(effort) = request
        .reasoning_effort
        .as_ref()
        .map(|value| ReasoningEffort::from_str(value.clone()))
    {
        params.thinking = Some(effort.is_enabled());
        params.reasoning_effort = Some(effort);
    }
    let (img_cfg, model_type, tool_config, engine_config, guidance_tokens) = {
        let e = data.engine.read();
        (
            e.img_cfg.clone(),
            e.model_type.clone(),
            e.tool_config.clone(),
            e.econfig.clone(),
            e.guidance_tokens.clone(),
        )
    };

    normalize_reasoning_controls(&mut params, &guidance_tokens);

    let grammar = if request_has_structured_constraint(&request)
        || request_has_tool_grammar(&request, engine_config.enable_tool_grammar)
    {
        let enforce_parser = engine_config.enforce_parser.clone();
        let tool_parser_name = if let Some(ref enforced) = enforce_parser {
            enforced.clone()
        } else {
            let parser_model_id =
                super::resolve_engine_model_id(&engine_config).unwrap_or_else(|| model_id.clone());
            StreamToolParser::parser_name_for_model(&model_type, &parser_model_id).to_string()
        };

        // Set max_tokens on request if not already set (needed by grammar dispatcher)
        let mut grammar_request = request.clone();
        if grammar_request.max_tokens.is_none() {
            grammar_request.max_tokens = Some(max_tokens);
        }

        let (tokenizer, chat_template) = {
            let engine = data.engine.read();
            (engine.tokenizer.clone(), engine.get_chat_template())
        };
        let dispatcher = GrammarRequestDispatcher::new(
            &grammar_request,
            &guidance_tokens,
            &tool_config,
            engine_config.enable_tool_grammar,
            tool_parser_name,
            &tokenizer,
            Some(chat_template),
            engine_config.disable_reasoning,
        );
        dispatcher.build_grammar()
    } else {
        None
    };

    let mcp_tools = data
        .mcp_manager
        .as_ref()
        .map(|manager| manager.cached_tools())
        .unwrap_or_default();
    let mut resolved_tools = resolve_tools(request.tools.as_deref(), &mcp_tools);
    let mut forced_tool_name: Option<String> = None;
    let mut tool_choice_required = false;

    // Set tool mode for streaming tool call handling:
    // - None: No tools, ignore </tool_call> detection
    // - Some(true): Tools enabled, finish stream at </tool_call> for external handling
    match request.tool_choice.as_ref() {
        Some(ToolChoice::Mode(ToolChoiceMode::None)) => {
            resolved_tools.clear();
        }
        Some(ToolChoice::Function { function, .. }) => {
            tool_choice_required = true;
            forced_tool_name = Some(function.name.clone());
        }
        Some(ToolChoice::Mode(ToolChoiceMode::Required)) => {
            tool_choice_required = true;
        }
        Some(ToolChoice::Mode(ToolChoiceMode::Auto)) | None => {}
    }

    if tool_choice_required && resolved_tools.is_empty() {
        return ChatResponder::ValidationError(
            "tool_choice requires at least one tool but none were provided".to_string(),
        );
    }

    if let Some(name) = forced_tool_name.clone() {
        let selected = resolved_tools
            .iter()
            .find(|tool| tool.function.name == name)
            .cloned();
        match selected {
            Some(tool) => {
                resolved_tools = vec![tool];
            }
            None => {
                return ChatResponder::ValidationError(format!(
                    "tool_choice requires tool '{}' but it was not provided",
                    name
                ));
            }
        }
    }

    let tool_schemas = Arc::new(build_tool_schema_map(&resolved_tools));
    let has_tools = !resolved_tools.is_empty();
    params.mcp_mode = if has_tools { Some(true) } else { None };

    if has_tools {
        crate::log_warn!("Tools enabled for request");
    }

    let mut chat_messages = request.messages.clone();
    normalize_empty_openai_tool_results(&mut chat_messages);
    if let Err(err) = validate_openai_tool_messages(&chat_messages) {
        return ChatResponder::ValidationError(err);
    }
    let parser_model_id =
        super::resolve_engine_model_id(&engine_config).unwrap_or_else(|| model_id.clone());
    let enforce_parser = engine_config.enforce_parser.clone();

    let (messages, image_data) = match build_messages_and_images(&chat_messages, img_cfg.as_ref()) {
        Ok(output) => output,
        Err(e) => {
            crate::log_error!("Image processing failed: {:?}", e);
            return ChatResponder::InternalError(format!("Internal server error {:?}", e));
        }
    };

    let created = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_millis() as u64;

    // Set grammar from unified generation.
    // When a grammar is active, pass reasoning end token IDs so that
    // GuidanceState defers grammar constraints until reasoning ends.
    if let Some(g) = grammar {
        params.grammar = Some(g);
        if !guidance_tokens.reasoning_end_ids.is_empty() {
            params.guidance_reasoning_end_ids = guidance_tokens.reasoning_end_ids.clone();
        }
    }

    if use_stream {
        let session_id = params.session_id.clone();
        if let Some(sid) = session_id {
            crate::log_warn!("Stream request has session_id {sid}");
        }
        let preprocessed = {
            let e = data.engine.read();
            match e.preprocess(
                std::slice::from_ref(&params),
                std::slice::from_ref(&messages),
                &resolved_tools,
                false,
            ) {
                Ok(mut p) => p.pop().expect("preprocess returned 0 items for 1 input"),
                Err(e) => {
                    crate::log_error!("Stream preprocess failed: {:?}", e);
                    return ChatResponder::ValidationError(format!(
                        "Stream preprocess failed: {:?}",
                        e
                    ));
                }
            }
        };
        let (seq_id, prompt_length, prefilled_reasoning_end, stream) = {
            let mut e = data.engine.write();
            match e.generate_api_stream(preprocessed, image_data, &logger) {
                Ok((seq_id, prompt_length, prefilled_reasoning_end, stream)) => {
                    (seq_id, prompt_length, prefilled_reasoning_end, stream)
                }
                Err(e) => {
                    crate::log_error!("Stream generation failed: {:?}", e);
                    return ChatResponder::ValidationError(format!(
                        "Stream generation failed: {:?}",
                        e
                    ));
                }
            }
        };

        let stream = stream;
        let buf_size: usize = env::var("XINFER_SSE_BUFFER_SIZE")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(256);
        let (response_tx, client_rx) = tokio::sync::mpsc::channel(buf_size);
        let (disconnect_tx, mut disconnect_rx) = watch::channel(false);

        // Clone data needed for the async task
        let engine_clone = data.engine.clone();
        let _img_cfg_clone = img_cfg.clone();

        let tool_config = tool_config.clone();
        let mut tool_parser = StreamToolParser::new_with_config(
            &model_type,
            parser_model_id.clone(),
            tool_config,
            resolved_tools.clone(),
            enforce_parser.clone(),
        );
        tool_parser.set_initial_reasoning_end_marker(prefilled_reasoning_end.clone());
        let separate_reasoning = crate::utils::env::stream_as_reasoning_content();
        tool_parser.bind_tokens(stream.tokenizer(), separate_reasoning);
        let forced_tool_name = forced_tool_name.clone();
        let stream_tool_schemas = tool_schemas.clone();
        if let Some(ref l) = logger {
            l.log_start_response();
        }
        let stream_logger = logger.clone();

        task::spawn(async move {
            #[allow(unused_assignments)]
            let mut decode_start_time = 0u64;
            let mut total_decoded_tokens = 0usize;
            let mut pending_tool_calls: Vec<crate::tools::ToolCall> = Vec::new();
            let mut suppressed_tool_markup: String = String::new();
            let mut buffering_since: Option<Instant> = None;
            let mut buffering_cancel_requested = false;
            let mut buffering_warned = false;

            // Create streaming context for clean helper methods
            let stream_ctx =
                StreamingContext::new(seq_id, model_id.to_string(), created, response_tx.clone());
            if !stream_ctx.send_role_start() {
                let mut e = engine_clone.write();
                e.cancel(seq_id);
                let _ = response_tx.try_send(ChatResponse::Done);
                return;
            }

            // Initialize the stream tool parser (handles all tool call detection internally)
            let mut tool_parser = tool_parser;
            let should_parse_tools = has_tools.clone();

            let mut reasoning_router =
                ReasoningContentRouter::new(separate_reasoning, prefilled_reasoning_end);

            let mut current_stream = stream;
            let current_seq_id = seq_id;

            loop {
                let item = tokio::select! {
                    item = current_stream.recv() => item,
                    res = disconnect_rx.changed() => {
                        if res.is_err() {
                            break;
                        }
                        if *disconnect_rx.borrow() {
                            crate::log_warn!(
                                "[Seq {}] Stream client disconnected during prefill/stream",
                                current_seq_id
                            );
                            let mut e = engine_clone.write();
                            e.cancel(current_seq_id);
                            break;
                        }
                        continue;
                    }
                };

                let item = match item {
                    Some(item) => item,
                    None => break,
                };

                match item {
                    ApiEvent::Token(token, token_ids) => {
                        if decode_start_time == 0 {
                            decode_start_time = std::time::SystemTime::now()
                                .duration_since(std::time::UNIX_EPOCH)
                                .unwrap()
                                .as_millis() as u64;
                        }

                        let (result, channel) = tool_parser
                            .feed(token_ids, &token, should_parse_tools)
                            .await;
                        match result {
                            StreamResult::Content(text) => {
                                buffering_since = None;
                                buffering_cancel_requested = false;
                                buffering_warned = false;
                                if text.is_empty() {
                                    continue;
                                }
                                if should_parse_tools
                                    && !tool_parser.in_reasoning()
                                    && !tool_parser.has_native_tools()
                                    && tool_parser.contains_tool_markup(&text)
                                {
                                    suppressed_tool_markup.push_str(&text);
                                    crate::log_warn!(
                                            "[Seq {}] Suppressing {} tool-markup chars pending final tool parsing",
                                            current_seq_id,
                                            text.len()
                                        );
                                    continue;
                                }
                                if !pending_tool_calls.is_empty() {
                                    if text.trim().is_empty() {
                                        continue;
                                    }
                                    crate::log_warn!(
                                            "[Seq {}] Dropping {} trailing text chars after tool call emission",
                                            current_seq_id,
                                            text.len()
                                        );
                                    continue;
                                }
                                // Send content to client (routed to reasoning_content if inside <think>)
                                if let Some(ref l) = stream_logger {
                                    l.log_stream_token(&text);
                                }
                                if !reasoning_router.send_delta(&text, channel, &stream_ctx) {
                                    crate::log_error!(
                                        "[Seq {}] Stream send error (disconnected)",
                                        current_seq_id
                                    );
                                    let mut e = engine_clone.write();
                                    e.cancel(current_seq_id);
                                    break;
                                }
                            }
                            StreamResult::Buffering => {
                                // Parser is buffering, don't send anything to client yet.
                                if buffering_since.is_none() {
                                    buffering_since = Some(Instant::now());
                                    buffering_warned = false;
                                }
                                if tool_parser.take_buffer_parse_activity() {
                                    buffering_since = Some(Instant::now());
                                    buffering_cancel_requested = false;
                                    buffering_warned = false;
                                }
                                if let Some(ref l) = stream_logger {
                                    l.log_stream_token(&token);
                                }
                                if !buffering_warned
                                    && buffering_since.is_some_and(|since| {
                                        since.elapsed() >= Duration::from_secs(120)
                                    })
                                {
                                    crate::log_warn!(
                                            "[Seq {}] Tool call buffering exceeded 120s; still waiting for completion",
                                            current_seq_id
                                        );
                                    buffering_warned = true;
                                }
                                if !buffering_cancel_requested
                                    && !tool_buffer_timeout.is_zero()
                                    && buffering_since
                                        .is_some_and(|since| since.elapsed() >= tool_buffer_timeout)
                                {
                                    crate::log_warn!(
                                            "[Seq {}] Tool buffering exceeded {:?}, cancelling sequence for EOS finalization",
                                            current_seq_id,
                                            tool_buffer_timeout
                                        );
                                    let mut e = engine_clone.write();
                                    e.cancel(current_seq_id);
                                    buffering_cancel_requested = true;
                                }
                            }
                            StreamResult::FlushBuffer(text) => {
                                buffering_since = None;
                                buffering_cancel_requested = false;
                                buffering_warned = false;
                                if text.is_empty() {
                                    continue;
                                }
                                if tool_parser.contains_tool_markup(&text) {
                                    suppressed_tool_markup.push_str(&text);
                                    crate::log_warn!(
                                            "[Seq {}] Suppressing {} buffered tool-markup chars pending final tool parsing",
                                            current_seq_id,
                                            text.len()
                                        );
                                    continue;
                                }
                                if !pending_tool_calls.is_empty() {
                                    if text.trim().is_empty() {
                                        continue;
                                    }
                                    crate::log_warn!(
                                            "[Seq {}] Dropping {} buffered chars after tool call emission",
                                            current_seq_id,
                                            text.len()
                                        );
                                    continue;
                                }
                                let safe_text = tool_parser.sanitize_tool_markup_for_display(&text);
                                if safe_text != text {
                                    crate::log_warn!(
                                        "[Seq {}] Sanitized leaked tool markup in flushed text",
                                        current_seq_id
                                    );
                                }
                                // False positive - flush buffered content as text
                                crate::log_info!(
                                    "[Seq {}] Flushing {} chars (false positive)",
                                    current_seq_id,
                                    safe_text.len()
                                );
                                if let Some(ref l) = stream_logger {
                                    l.log_stream_token(&safe_text);
                                }
                                if !reasoning_router.send(&safe_text, &stream_ctx) {
                                    let mut e = engine_clone.write();
                                    e.cancel(current_seq_id);
                                    break;
                                }
                            }
                            StreamResult::ToolCalls(tools) => {
                                buffering_since = None;
                                buffering_cancel_requested = false;
                                buffering_warned = false;
                                pending_tool_calls.extend(tools);
                            }
                        }
                    }
                    ApiEvent::Done((
                        prompt_start_time,
                        decode_start_time_done,
                        decode_finish_time,
                        final_decoded_length,
                        _stop_sequence,
                    )) => {
                        total_decoded_tokens += final_decoded_length;

                        // Flush any buffered content at end of stream
                        if should_parse_tools {
                            if let Some(finalized) =
                                tool_parser.finalize_buffered_tool_calls().await
                            {
                                match finalized {
                                    BufferedFinalizeResult::ToolCalls(calls) => {
                                        pending_tool_calls.extend(calls);
                                    }
                                    BufferedFinalizeResult::FlushBuffer(buffer) => {
                                        if !buffer.is_empty() {
                                            if tool_parser.contains_tool_markup(&buffer) {
                                                suppressed_tool_markup.push_str(&buffer);
                                                crate::log_warn!(
                                                    "[Seq {}] Suppressing {} buffered tool-markup chars at stream end",
                                                    current_seq_id,
                                                    buffer.len()
                                                );
                                            } else if !pending_tool_calls.is_empty() {
                                                crate::log_warn!(
                                                    "[Seq {}] Dropping {} buffered chars because tool calls were already parsed",
                                                    current_seq_id,
                                                    buffer.len()
                                                );
                                            } else {
                                                let safe_buffer = tool_parser
                                                    .sanitize_tool_markup_for_display(&buffer);
                                                if safe_buffer != buffer {
                                                    crate::log_warn!(
                                                        "[Seq {}] Sanitized leaked tool markup in partial buffer",
                                                        current_seq_id
                                                    );
                                                }
                                                crate::log_warn!(
                                                    "[Seq {}] Tool parse partial, flushing {} chars",
                                                    current_seq_id,
                                                    safe_buffer.len()
                                                );
                                                reasoning_router.send_delta(
                                                    &safe_buffer,
                                                    tool_parser.channel(),
                                                    &stream_ctx,
                                                );
                                            }
                                        }
                                    }
                                }
                            }
                            if pending_tool_calls.is_empty() && tool_parser.allow_text_reparse() {
                                let accumulated = tool_parser.accumulated_output().to_string();
                                let reparsed =
                                    tool_parser.parse_complete_with_fallback(&accumulated).await;
                                if !reparsed.is_empty() {
                                    crate::log_warn!(
                                        "[Seq {}] Recovered {} tool call(s) from full-output fallback parse",
                                        current_seq_id,
                                        reparsed.len()
                                    );
                                    pending_tool_calls.extend(reparsed);
                                } else {
                                    let stripped =
                                        tool_parser.accumulated_output_without_reasoning();
                                    if stripped != accumulated && !stripped.trim().is_empty() {
                                        let reparsed_stripped = tool_parser
                                            .parse_complete_with_fallback(&stripped)
                                            .await;
                                        if !reparsed_stripped.is_empty() {
                                            crate::log_warn!(
                                                "[Seq {}] Recovered {} tool call(s) from reasoning-stripped fallback parse",
                                                current_seq_id,
                                                reparsed_stripped.len()
                                            );
                                            pending_tool_calls.extend(reparsed_stripped);
                                        }
                                    }
                                }
                            }
                            if pending_tool_calls.is_empty() && !suppressed_tool_markup.is_empty() {
                                let safe_suppressed = tool_parser
                                    .sanitize_tool_markup_for_display(&suppressed_tool_markup);
                                crate::log_warn!(
                                    "[Seq {}] Releasing {} suppressed tool-markup chars as sanitized text (no tool calls recovered)",
                                    current_seq_id,
                                    safe_suppressed.len()
                                );
                                if let Some(ref l) = stream_logger {
                                    l.log_stream_token(&safe_suppressed);
                                }
                                if !reasoning_router.send(&safe_suppressed, &stream_ctx) {
                                    let mut e = engine_clone.write();
                                    e.cancel(current_seq_id);
                                    break;
                                }
                            } else if !pending_tool_calls.is_empty()
                                && !suppressed_tool_markup.is_empty()
                            {
                                crate::log_warn!(
                                    "[Seq {}] Dropping {} suppressed tool-markup chars because tool calls were recovered",
                                    current_seq_id,
                                    suppressed_tool_markup.len()
                                );
                            }
                        }

                        if !reasoning_router.finish(&stream_ctx) {
                            break;
                        }

                        let dropped = retain_tool_calls_forced_name(
                            &mut pending_tool_calls,
                            forced_tool_name.as_deref(),
                        );
                        if dropped > 0 {
                            crate::log_warn!(
                                "[Seq {}] Dropped {} tool call(s) that did not match forced tool_choice",
                                current_seq_id,
                                dropped
                            );
                        }

                        let (validated_calls, invalid_calls) =
                            filter_tool_calls(&pending_tool_calls, stream_tool_schemas.as_ref());

                        if !invalid_calls.is_empty() {
                            crate::log_error!(
                                "[Seq {}] Found {} invalid tool call(s)",
                                current_seq_id,
                                invalid_calls.len()
                            );
                            log_tool_calls("Invalid", &invalid_calls);
                            if let Some(ref l) = logger {
                                l.log_tool_calls("Invalid", &invalid_calls);
                            }
                        }
                        let invalid_feedback = build_invalid_tool_call_feedback(
                            &invalid_calls,
                            stream_tool_schemas.as_ref(),
                            forced_tool_name.as_deref(),
                        );

                        let (valid_calls, invalid_feedback) = if !invalid_calls.is_empty()
                            && !strict_tool_call_validation_enabled()
                        {
                            crate::log_error!("Invalid tool call feedback {:?}", invalid_feedback);
                            (pending_tool_calls, None)
                        } else {
                            (validated_calls, invalid_feedback)
                        };

                        let tool_calls: Option<Vec<crate::server::PublicToolCall>> =
                            if valid_calls.is_empty() {
                                None
                            } else {
                                log_tool_calls("Valid", &valid_calls);
                                Some(
                                    valid_calls
                                        .into_iter()
                                        .enumerate()
                                        .map(|(i, tc)| crate::server::PublicToolCall {
                                            index: Some(i),
                                            id: tc.id,
                                            type_: tc.tool_type,
                                            function: tc.function,
                                        })
                                        .collect(),
                                )
                            };
                        let has_any_tool_calls = tool_calls.is_some();
                        if let Some(ref streamed_tool_calls) = tool_calls {
                            let tool_chunk = ChatCompletionChunk {
                                id: format!("seq-{}", current_seq_id),
                                object: "chat.completion.chunk",
                                created,
                                model: model_id.to_string(),
                                choices: vec![ChatChoiceChunk {
                                    index: 0,
                                    delta: Delta {
                                        role: None,
                                        content: None,
                                        reasoning_content: None,
                                        tool_calls: Some(streamed_tool_calls.clone()),
                                    },
                                    finish_reason: None,
                                    error: None,
                                }],
                                usage: None,
                            };
                            let _ = response_tx.try_send(ChatResponse::Chunk(tool_chunk));
                        }
                        if !has_any_tool_calls {
                            if let Some(feedback) = invalid_feedback {
                                if let Some(ref l) = stream_logger {
                                    l.log_stream_token(&feedback);
                                }
                                if !stream_ctx.send_token(&feedback) {
                                    crate::log_error!(
                                        "[Seq {}] Stream send error (disconnected)",
                                        current_seq_id
                                    );
                                    let mut e = engine_clone.write();
                                    e.cancel(current_seq_id);
                                    break;
                                }
                            }
                        }
                        if tool_choice_required && !has_any_tool_calls {
                            crate::log_warn!(
                                "[Seq {}] Tool choice required but no tool calls were produced",
                                current_seq_id
                            );
                        }
                        // Send final chunk
                        let final_chunk = ChatCompletionChunk {
                            id: format!("seq-{}", current_seq_id),
                            object: "chat.completion.chunk",
                            created,
                            model: model_id.to_string(),
                            choices: vec![ChatChoiceChunk {
                                index: 0,
                                delta: Delta {
                                    role: None,
                                    content: None,
                                    reasoning_content: None,
                                    tool_calls: None,
                                },
                                finish_reason: if has_any_tool_calls {
                                    Some("tool_calls".to_string())
                                } else if total_decoded_tokens >= max_tokens {
                                    Some("length".to_string())
                                } else {
                                    Some("stop".to_string())
                                },
                                error: None,
                            }],
                            usage: include_usage.then_some({
                                let engine = engine_clone.read();
                                let cached = engine
                                    .get_num_cached_tokens_for_seq(current_seq_id)
                                    .unwrap_or(0);
                                let reasoning_tokens = if reasoning_router.reasoning.is_empty() {
                                    0
                                } else {
                                    engine
                                        .tokenizer
                                        .encode(reasoning_router.reasoning.as_str(), false)
                                        .map(|enc| enc.len())
                                        .unwrap_or(0)
                                };
                                Usage {
                                    prompt_tokens: prompt_length,
                                    completion_tokens: total_decoded_tokens,
                                    total_tokens: prompt_length + total_decoded_tokens,
                                    prompt_tokens_details: (cached > 0).then_some(
                                        PromptTokensDetails {
                                            cached_tokens: cached,
                                        },
                                    ),
                                    completion_tokens_details: (reasoning_tokens > 0)
                                        .then_some(CompletionTokensDetails { reasoning_tokens }),
                                }
                            }),
                        };

                        if has_any_tool_calls {
                            crate::log_info!(
                                "Final chunk emitted after tool-call delta chunk(s): {:?}",
                                final_chunk
                            );
                        }
                        if let Some(ref l) = stream_logger {
                            l.log_stream_end(&final_chunk);
                        }
                        let _ = response_tx.try_send(ChatResponse::Chunk(final_chunk));

                        // Performance metrics (unified emission)
                        let prompt_time_taken = if decode_start_time_done > prompt_start_time {
                            (decode_start_time_done - prompt_start_time) as f64 / 1000.0
                        } else {
                            0.0
                        };
                        let decode_time_taken = if decode_finish_time > decode_start_time_done {
                            (decode_finish_time - decode_start_time_done) as f64 / 1000.0
                        } else {
                            0.0
                        };
                        let report_lines = {
                            let mut engine = engine_clone.write();
                            let cached = engine.get_num_cached_tokens_for_seq(current_seq_id).unwrap_or(0);
                            let actual = prompt_length.saturating_sub(cached);
                            let gain_start = engine.scheduler.take_qos_gain_at_admission(current_seq_id);
                            let policy = engine.scheduler.policy();
                            let stats = SeqStats {
                                prompt_tokens_total: prompt_length,
                                prompt_tokens_cached: cached,
                                prompt_tokens_actual: actual,
                                prompt_time_s: prompt_time_taken,
                                prompt_tps_actual: if prompt_time_taken > 0.0 { actual as f64 / prompt_time_taken } else { 0.0 },
                                prompt_tps_synthetic: if prompt_time_taken > 0.0 { prompt_length as f64 / prompt_time_taken } else { 0.0 },
                                decode_tokens: total_decoded_tokens,
                                decode_time_s: decode_time_taken,
                                decode_tps: if decode_time_taken > 0.0 { total_decoded_tokens as f64 / decode_time_taken } else { 0.0 },
                                qos_active: policy.active(),
                                qos_class: Default::default(),
                                prefill_steps: 0,
                                chunk_shrunk: 0,
                                preempted: 0,
                                swapped: 0,
                                gain_start,
                                gain_end: policy.gain(),
                                itl_ms: policy.itl_ms(),
                                itl_slo_ms: Some(policy.slo_ms()),
                                output_len: total_decoded_tokens,
                                lora_active: false,
                                lora_tenant: String::new(),
                                lora_modules: 0,
                                lora_layers: 0,
                                lora_delta_time_us: 0,
                                lora_delta_mem_bytes: 0,
                                lora_activation_time_us: 0,
                                lora_moe_delta_time_us: 0,
                                lora_embed_delta_time_us: 0,
                                lora_mla_correction_time_us: 0,
                                lora_stacked_time_us: 0,
                                pd_line: engine.scheduler.get_pd_line_for_seq(current_seq_id).unwrap_or_default(),
                                model_label: String::new(),
                                pd_stats: engine.scheduler.get_pd_stats_for_seq(current_seq_id),
                            };
                            engine.metrics.push(stats.clone());
                            stats.format_report(current_seq_id)
                        };
                        crate::log_warn!("--- Performance Metrics ---");
                        for line in report_lines {
                            crate::log_info!("{line}");
                        }
                        // The master-side flamegraph for this sequence (the
                        // profile feature; a no-op twin when off).
                        crate::utils::profiler::dump("master", current_seq_id);

                        break;
                    }
                    ApiEvent::Error(e) => {
                        crate::log_error!("[Seq {}] Stream error: {}", current_seq_id, e);
                        let error_chunk = ChatCompletionChunk {
                            id: format!("seq-{}", current_seq_id),
                            object: "chat.completion.chunk",
                            created,
                            model: model_id.to_string(),
                            choices: vec![ChatChoiceChunk {
                                index: 0,
                                delta: Delta {
                                    role: None,
                                    content: None,
                                    reasoning_content: None,
                                    tool_calls: None,
                                },
                                finish_reason: None,
                                error: Some(vec![ErrorMsg { message: Some(e) }]),
                            }],
                            usage: None,
                        };

                        let _ = response_tx.try_send(ChatResponse::Chunk(error_chunk));
                        break;
                    }
                }
            }

            let _ = response_tx.try_send(ChatResponse::Done);
        });

        ChatResponder::Streamer(
            Sse::new(Streamer::new(client_rx, Some(disconnect_tx))).keep_alive(
                KeepAlive::new()
                    .interval(Duration::from_millis(
                        env::var("KEEP_ALIVE_INTERVAL")
                            .map(|val| val.parse::<u64>().unwrap_or(100))
                            .unwrap_or(100),
                    ))
                    .text("keep-alive-text"),
            ),
        )
    } else {
        // Non-streaming
        let current_params = params.clone();
        let mut total_prompt_tokens = 0;
        let mut total_decoded_tokens = 0;
        let mut choices = Vec::new();
        let tokenizer = {
            let e = data.engine.read();
            Arc::new(e.tokenizer.clone())
        };

        crate::log_info!(
            "Received completion request with {} messages",
            messages.len()
        );
        let preprocessed = {
            let e = data.engine.read();
            match e.preprocess(
                std::slice::from_ref(&current_params),
                std::slice::from_ref(&messages),
                &resolved_tools,
                false,
            ) {
                Ok(p) => p,
                Err(e) => {
                    crate::log_error!("Preprocess failed: {:?}", e);
                    return ChatResponder::InternalError(format!("Internal server error {:?}", e));
                }
            }
        };
        let prefilled = preprocessed.first().and_then(|pp| {
            crate::server::parser::prefilled_reasoning_end(&pp.prompt, &pp.token_ids, &tokenizer)
        });
        let receivers = {
            let mut e = data.engine.write();
            match e.generate_sync(preprocessed, image_data, &logger) {
                Ok(receivers) => receivers,
                Err(e) => {
                    crate::log_error!("Completion generation failed: {:?}", e);
                    return ChatResponder::InternalError(format!("Internal server error {:?}", e));
                }
            }
        };
        if let Some(ref l) = logger {
            l.log_start_response();
        }
        let mut results =
            match LLMEngine::collect_results_with_ids(receivers, tokenizer.clone(), logger.clone())
                .await
            {
                Ok(results) => results,
                Err(e) => {
                    crate::log_error!("Failed to collect completion results: {:?}", e);
                    return ChatResponder::InternalError(format!("Internal server error {:?}", e));
                }
            };

        // Per-seq cached counts and decode_output snapshots read after the
        // loop, summed/scanned into single figures for the response Usage.
        let mut sync_seq_ids: Vec<usize> = Vec::with_capacity(results.len());
        let mut sync_reasoning = Vec::with_capacity(results.len());
        // Non-consuming tuple iteration: #559 parses by token id, while the
        // QoS metrics loop after this one still borrows `results` for the
        // per-seq SeqStats report (hence `iter_mut`, not `into_iter`).
        for (output, ids) in results.iter_mut() {
            sync_seq_ids.push(output.seq_id);
            total_prompt_tokens += output.prompt_length;
            total_decoded_tokens += output.decoded_length;

            let separate = crate::utils::env::stream_as_reasoning_content();
            let mut tool_parser = StreamToolParser::new_with_config(
                &model_type,
                parser_model_id.clone(),
                tool_config.clone(),
                resolved_tools.clone(),
                enforce_parser.clone(),
            );
            tool_parser.set_initial_reasoning_end_marker(prefilled.clone());
            let parsed = match tool_parser
                .parse_completion(&tokenizer, &model_type, &ids, separate, has_tools)
                .await
            {
                Ok(parsed) => parsed,
                Err(e) => {
                    return ChatResponder::InternalError(format!("Decoding completion failed: {e}"))
                }
            };
            let mut native_reasoning = None;
            let mut native_calls = None;
            if let Some(parsed) = parsed {
                native_reasoning = parsed.reasoning;
                output.decode_output = parsed.content;
                native_calls = Some(parsed.calls);
            }
            sync_reasoning.push(native_reasoning.clone().or_else(|| {
                crate::utils::chat_template::extract_reasoning_content(&output.decode_output)
                    .map(|(r, _)| r)
            }));
            let (content, tool_calls) = if has_tools {
                let parsed_by_id = native_calls.is_some();
                let mut parsed_calls = match native_calls {
                    Some(calls) => calls,
                    None => {
                        tool_parser
                            .parse_complete_with_fallback(&output.decode_output)
                            .await
                    }
                };
                if !parsed_by_id && parsed_calls.is_empty() {
                    let stripped =
                        crate::server::parser::strip_reasoning_blocks(&output.decode_output);
                    if stripped != output.decode_output && !stripped.trim().is_empty() {
                        parsed_calls = tool_parser.parse_complete_with_fallback(&stripped).await;
                        if !parsed_calls.is_empty() {
                            crate::log_warn!(
                                "Recovered {} tool call(s) from reasoning-stripped fallback parse",
                                parsed_calls.len()
                            );
                        }
                    }
                }
                let dropped =
                    retain_tool_calls_forced_name(&mut parsed_calls, forced_tool_name.as_deref());
                if dropped > 0 {
                    crate::log_warn!(
                        "Dropped {} tool call(s) that did not match forced tool_choice",
                        dropped
                    );
                }
                let (validated_calls, invalid_calls) =
                    filter_tool_calls(&parsed_calls, tool_schemas.as_ref());

                if !invalid_calls.is_empty() {
                    crate::log_warn!("Found {} invalid tool call(s)", invalid_calls.len());
                    log_tool_calls("Invalid", &invalid_calls);
                }
                let invalid_feedback = build_invalid_tool_call_feedback(
                    &invalid_calls,
                    tool_schemas.as_ref(),
                    forced_tool_name.as_deref(),
                );

                let valid_calls = validated_calls;
                if valid_calls.is_empty() {
                    if tool_choice_required {
                        crate::log_warn!("Tool choice required but no tool calls were produced");
                    }
                    let fallback_text = if let Some(feedback) = invalid_feedback {
                        feedback
                    } else {
                        if !parsed_by_id && tool_parser.contains_tool_markup(&output.decode_output)
                        {
                            tool_parser.sanitize_tool_markup_for_display(&output.decode_output)
                        } else {
                            output.decode_output.clone()
                        }
                    };
                    (Some(fallback_text), None)
                } else {
                    log_tool_calls("Valid", &valid_calls);
                    let public_calls = valid_calls
                        .into_iter()
                        .map(|tc| crate::server::PublicToolCall {
                            index: None,
                            id: tc.id,
                            type_: tc.tool_type,
                            function: tc.function,
                        })
                        .collect();
                    let prose = (parsed_by_id && !output.decode_output.is_empty())
                        .then_some(output.decode_output.clone());
                    (prose, Some(public_calls))
                }
            } else {
                (Some(output.decode_output.clone()), None)
            };

            // For external tool calls (not MCP), return to client
            let has_tool_calls = tool_calls.is_some();
            let (content, reasoning_content) = if let Some(reasoning) = native_reasoning {
                (
                    content.filter(|s| !s.is_empty()),
                    (!reasoning.is_empty()).then_some(reasoning),
                )
            } else if separate {
                match content {
                    Some(text) => {
                        match crate::utils::chat_template::extract_reasoning_content(&text) {
                            Some((reasoning, remaining)) => {
                                let c = if remaining.is_empty() {
                                    None
                                } else {
                                    Some(remaining)
                                };
                                (c, Some(reasoning))
                            }
                            None => (Some(text), None),
                        }
                    }
                    None => (None, None),
                }
            } else {
                (content, None)
            };
            choices.push(ChatChoice {
                index: 0,
                message: ChatResponseMessage {
                    role: "assistant".to_string(),
                    content,
                    reasoning_content,
                    tool_calls,
                },
                finish_reason: if has_tool_calls {
                    Some("tool_calls".to_string())
                } else {
                    Some("stop".to_string())
                },
            });
        }

        crate::log_warn!("--- Performance Metrics ---");
        // #559 made `results` a Vec<(GenerationOutput, Vec<u32>)>; destructure
        // so the per-seq SeqStats fields resolve on the output element.
        for (output, _) in &results {
            let prompt_time_s = (output.decode_start_time as f64 - output.prompt_start_time as f64) / 1000.0;
            let decode_time_s = (output.decode_finish_time as f64 - output.decode_start_time as f64) / 1000.0;
            let report_lines = {
                let mut e = data.engine.write();
                let cached = e.get_num_cached_tokens_for_seq(output.seq_id).unwrap_or(0);
                let actual = output.prompt_length.saturating_sub(cached);
                let stats = SeqStats {
                    prompt_tokens_total: output.prompt_length,
                    prompt_tokens_cached: cached,
                    prompt_tokens_actual: actual,
                    prompt_time_s,
                    prompt_tps_actual: if prompt_time_s > 0.0 { actual as f64 / prompt_time_s } else { 0.0 },
                    prompt_tps_synthetic: if prompt_time_s > 0.0 { output.prompt_length as f64 / prompt_time_s } else { 0.0 },
                    decode_tokens: output.decoded_length,
                    decode_time_s,
                    decode_tps: if decode_time_s > 0.0 { output.decoded_length as f64 / decode_time_s } else { 0.0 },
                    pd_line: e.scheduler.get_pd_line_for_seq(output.seq_id).unwrap_or_default(),
                    pd_stats: e.scheduler.get_pd_stats_for_seq(output.seq_id),
                    ..Default::default()
                };
                e.metrics.push(stats.clone());
                stats.format_report(output.seq_id)
            };
            for line in report_lines {
                crate::log_info!("{line}");
            }
        }

        let (cached_tokens_total, reasoning_tokens_total): (usize, usize) = {
            let engine = data.engine.read();
            let cached: usize = sync_seq_ids
                .iter()
                .filter_map(|sid| engine.get_num_cached_tokens_for_seq(*sid))
                .sum();
            let reasoning: usize = sync_reasoning
                .iter()
                .flatten()
                .filter(|s| !s.is_empty())
                .filter_map(|text| engine.tokenizer.encode(text.as_str(), false).ok())
                .map(|enc| enc.get_ids().len())
                .sum();
            (cached, reasoning)
        };

        let response = ChatCompletionResponse {
            id: "cmpl-".to_string() + &Uuid::new_v4().to_string()[..8],
            object: "chat.completion",
            created,
            model: model_id.to_string(),
            choices,
            usage: {
                Usage {
                    prompt_tokens: total_prompt_tokens,
                    completion_tokens: total_decoded_tokens,
                    total_tokens: total_prompt_tokens + total_decoded_tokens,
                    prompt_tokens_details: (cached_tokens_total > 0).then_some(
                        PromptTokensDetails {
                            cached_tokens: cached_tokens_total,
                        },
                    ),
                    completion_tokens_details: (reasoning_tokens_total > 0).then_some(
                        CompletionTokensDetails {
                            reasoning_tokens: reasoning_tokens_total,
                        },
                    ),
                }
            },
        };

        if let Some(ref l) = logger {
            l.log_response(&response);
        }
        ChatResponder::Completion(response)
    }
}

#[utoipa::path(
    post,
    tag = "xinfer",
    path = "/v1/embeddings",
    request_body = EmbeddingRequest,
    responses((status = 200, description = "Embeddings"))
)]
pub async fn create_embeddings(
    State(data): State<Arc<ServerData>>,
    request: Json<EmbeddingRequest>,
) -> ChatResponder {
    let EmbeddingRequest {
        model,
        input,
        encoding_format,
        embedding_type,
    } = request.0;
    let inputs = input.into_vec();
    if inputs.is_empty() {
        return ChatResponder::ValidationError("input cannot be empty".to_string());
    }

    let model_name = model.unwrap_or_else(|| "default".to_string());

    let mut engine = data.engine.write();
    if engine.econfig.lora.enabled()
        && model_name.contains(':')
        && super::resolve_engine_model_id(&engine.econfig).as_deref() != Some(&model_name)
    {
        return ChatResponder::ValidationError("LoRA cannot be used with embeddings".into());
    }
    let (vectors, prompt_tokens) = match engine.embed(&inputs, embedding_type.clone()) {
        Ok(res) => res,
        Err(e) => return ChatResponder::ModelError(format!("Embedding generation failed: {e:?}")),
    };

    crate::log_warn!(
        "Finished with {} embedding vectors and {} prompt tokens",
        vectors.len(),
        prompt_tokens
    );
    let data: Vec<EmbeddingData> = vectors
        .into_iter()
        .enumerate()
        .map(|(idx, vec)| {
            let embedding = match encoding_format {
                EncodingFormat::Float => EmbeddingOutput::Vector(vec),
                EncodingFormat::Base64 => {
                    let bytes = bytemuck::cast_slice::<f32, u8>(&vec);
                    EmbeddingOutput::Base64(base64::engine::general_purpose::STANDARD.encode(bytes))
                }
            };
            EmbeddingData {
                object: "embedding",
                embedding,
                index: idx,
            }
        })
        .collect();

    ChatResponder::Embedding(EmbeddingResponse {
        object: "list",
        data,
        model: model_name,
        usage: EmbeddingUsage {
            prompt_tokens,
            total_tokens: prompt_tokens,
        },
    })
}

#[utoipa::path(
    get,
    tag = "xinfer",
    path = "/v1/usage",
    params(("session_id" = Option<String>, Query, description = "Chat session to inspect")),
    responses((status = 200, description = "Token Usage Request"))
)]
pub async fn get_usage(
    State(state): State<Arc<ServerData>>,
    Query(request): Query<UsageQuery>,
) -> ChatResponder {
    match state.engine.read().get_usage_stats(request.session_id) {
        Ok(stats) => ChatResponder::Usage(stats),
        Err(e) => ChatResponder::InternalError(format!("Failed to obtain usage status {:?}", e)),
    }
}

#[derive(serde::Deserialize)]
pub struct LoraLoadRequest {
    name: String,
    source: String,
}
#[derive(serde::Deserialize)]
pub struct LoraUnloadRequest {
    name: String,
}

pub async fn list_lora_adapters(State(state): State<Arc<ServerData>>) -> Json<serde_json::Value> {
    let engine = state.engine.read();
    let names: Vec<_> = engine
        .econfig
        .lora
        .adapters
        .iter()
        .map(|(name, _)| name)
        .collect();
    Json(serde_json::json!({"adapters":names}))
}

type LoraResponse = Result<Json<serde_json::Value>, (StatusCode, String)>;

fn manage_adapter(
    state: &ServerData,
    headers: axum::http::HeaderMap,
    name: String,
    source: Option<String>,
) -> LoraResponse {
    use crate::core::runner::RunnerType;
    use subtle::ConstantTimeEq;
    let token = std::env::var("XINFER_LORA_ADMIN_TOKEN").unwrap_or_default();
    let supplied = headers
        .get(axum::http::header::AUTHORIZATION)
        .and_then(|h| h.to_str().ok())
        .and_then(|s| s.strip_prefix("Bearer "))
        .unwrap_or_default();
    if token.is_empty() || !bool::from(token.as_bytes().ct_eq(supplied.as_bytes())) {
        return Err((
            StatusCode::UNAUTHORIZED,
            "Missing or invalid bearer token".into(),
        ));
    }
    // Hold admission and the runner together so no request sees a half-published catalog.
    let mut engine = state.engine.write();
    if !engine.is_idle() || !engine.scheduler.is_finished() {
        return Err((StatusCode::CONFLICT, "Retry when the engine is idle".into()));
    }
    let runners = engine.runners.clone();
    let mut runners = runners.write();
    let RunnerType::Thread(runner) = &mut *runners else {
        return Err((StatusCode::CONFLICT, "Requires an in-process runner".into()));
    };
    let catalog = runner
        .lora
        .as_mut()
        .ok_or((StatusCode::CONFLICT, "LoRA disabled".into()))?;
    if let Some(source) = source {
        let invalid = || {
            (
                StatusCode::BAD_REQUEST,
                "Expected a directory name under --lora-admin-dir".to_string(),
            )
        };
        let root = engine
            .econfig
            .lora
            .admin_dir
            .as_ref()
            .ok_or_else(invalid)?
            .canonicalize()
            .map_err(|_| invalid())?;
        let dir = crate::core::lora::admin_source(&root, &source).ok_or_else(invalid)?;
        let path = dir.to_str().ok_or_else(invalid)?;
        catalog
            .load(&name, path, &engine.econfig)
            .map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?;
        engine
            .econfig
            .lora
            .adapters
            .push((name.clone(), path.to_owned()));
    } else {
        if !catalog.unload(&name) {
            return Err((StatusCode::NOT_FOUND, "Unknown adapter".into()));
        }
        engine.econfig.lora.adapters.retain(|(id, _)| id != &name);
    }
    Ok(Json(serde_json::json!({"name":name})))
}

pub async fn load_lora_adapter(
    State(state): State<Arc<ServerData>>,
    headers: axum::http::HeaderMap,
    Json(req): Json<LoraLoadRequest>,
) -> LoraResponse {
    manage_adapter(&state, headers, req.name, Some(req.source))
}
pub async fn unload_lora_adapter(
    State(state): State<Arc<ServerData>>,
    headers: axum::http::HeaderMap,
    Json(req): Json<LoraUnloadRequest>,
) -> LoraResponse {
    manage_adapter(&state, headers, req.name, None)
}

#[utoipa::path(
    post,
    tag = "xinfer",
    path = "/tokenize",
    request_body = TokenizeRequest,
    responses((status = 200, description = "Tokenize text or messages"))
)]
pub async fn tokenize(
    State(data): State<Arc<ServerData>>,
    request: Json<TokenizeRequest>,
) -> ChatResponder {
    let add_special_tokens = request.add_special_tokens.unwrap_or(true);

    // Get text to tokenize based on input type
    let (text, input_type) = match &request.0.input {
        TokenizeInput::Text { prompt } => (
            crate::utils::chat_template::RenderedPrompt::direct(prompt.clone()),
            "text",
        ),
        TokenizeInput::Messages { messages } => {
            // For messages, we need to apply chat template
            // First convert to internal Message format
            let img_cfg = {
                let e = data.engine.read();
                e.img_cfg.clone()
            };
            let (converted_messages, _) =
                match build_messages_and_images(messages, img_cfg.as_ref()) {
                    Ok(result) => result,
                    Err(e) => {
                        return ChatResponder::ValidationError(format!(
                            "Message processing failed: {:?}",
                            e
                        ));
                    }
                };

            // Apply chat template using engine's template
            let engine = data.engine.read();
            let mut template = engine.get_chat_template();
            template.set_messages(&converted_messages);
            let prompt = match template.render_prompt(&Vec::new(), false) {
                Ok(prompt) => prompt,
                Err(e) => {
                    return ChatResponder::InternalError(format!(
                        "Failed to apply chat template: {:?}",
                        e
                    ));
                }
            };
            (prompt, "messages")
        }
    };

    // Get tokenizer and tokenize
    let tokenizer = {
        let e = data.engine.read();
        e.tokenizer.clone()
    };

    let (text, tokens) = match text.encode(&tokenizer, add_special_tokens) {
        Ok(enc) => enc,
        Err(e) => {
            return ChatResponder::InternalError(format!("Tokenization failed: {:?}", e));
        }
    };

    let input_chars = text.len();
    let count = tokens.len();

    crate::log_info!(
        "[Tokenize] input_type={}, input_chars={}, output_tokens={}",
        input_type,
        input_chars,
        count
    );

    ChatResponder::Tokenize(TokenizeResponse {
        tokens,
        count,
        max_model_len: data.econfig.max_model_len,
    })
}

#[utoipa::path(
    post,
    tag = "xinfer",
    path = "/detokenize",
    request_body = DetokenizeRequest,
    responses((status = 200, description = "Detokenize tokens to text"))
)]
pub async fn detokenize(
    State(data): State<Arc<ServerData>>,
    request: Json<DetokenizeRequest>,
) -> ChatResponder {
    let skip_special_tokens = request.skip_special_tokens.unwrap_or(true);

    let tokenizer = {
        let e = data.engine.read();
        e.tokenizer.clone()
    };

    let input_tokens = request.tokens.len();

    let prompt = match tokenizer.decode(&request.tokens, skip_special_tokens) {
        Ok(text) => text,
        Err(e) => {
            return ChatResponder::InternalError(format!("Detokenization failed: {:?}", e));
        }
    };

    crate::log_info!(
        "[Detokenize] input_tokens={}, output_chars={}",
        input_tokens,
        prompt.len()
    );

    ChatResponder::Detokenize(DetokenizeResponse { prompt })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_test_ctx() -> (StreamingContext, tokio::sync::mpsc::Receiver<ChatResponse>) {
        let (tx, rx) = tokio::sync::mpsc::channel(256);
        let ctx = StreamingContext::new(1, "test-model".to_string(), 0, tx);
        (ctx, rx)
    }

    fn collect_deltas(
        rx: &mut tokio::sync::mpsc::Receiver<ChatResponse>,
    ) -> Vec<(Option<String>, Option<String>)> {
        let mut deltas = Vec::new();
        while let Ok(resp) = rx.try_recv() {
            if let ChatResponse::Chunk(chunk) = resp {
                for choice in &chunk.choices {
                    deltas.push((
                        choice.delta.content.clone(),
                        choice.delta.reasoning_content.clone(),
                    ));
                }
            }
        }
        deltas
    }

    #[test]
    fn reasoning_router_disabled_sends_all_as_content() {
        let (ctx, mut rx) = make_test_ctx();
        let mut router = ReasoningContentRouter::new(false, None);
        assert!(router.send("<think>hello</think>world", &ctx));
        let deltas = collect_deltas(&mut rx);
        assert_eq!(deltas.len(), 1);
        assert_eq!(deltas[0].0.as_deref(), Some("<think>hello</think>world"));
        assert_eq!(deltas[0].1, None);
    }

    #[test]
    fn reasoning_router_disabled_no_tools_sends_reasoning_as_content() {
        let (ctx, mut rx) = make_test_ctx();
        let mut router = ReasoningContentRouter::new(false, None);
        assert!(router.send("<think>", &ctx));
        assert!(router.send("reasoning text", &ctx));
        assert!(router.send("</think>", &ctx));
        assert!(router.send("main content", &ctx));
        let deltas = collect_deltas(&mut rx);
        assert_eq!(deltas.len(), 4);
        for d in &deltas {
            assert!(
                d.1.is_none(),
                "reasoning_content must be None when router is disabled"
            );
        }
        assert_eq!(deltas[0].0.as_deref(), Some("<think>"));
        assert_eq!(deltas[1].0.as_deref(), Some("reasoning text"));
        assert_eq!(deltas[2].0.as_deref(), Some("</think>"));
        assert_eq!(deltas[3].0.as_deref(), Some("main content"));
    }

    #[test]
    fn reasoning_router_strips_markers_and_routes_reasoning() {
        let (ctx, mut rx) = make_test_ctx();
        let mut router = ReasoningContentRouter::new(true, None);
        assert!(router.send("<think>hello", &ctx));
        let deltas = collect_deltas(&mut rx);
        assert_eq!(deltas.len(), 1);
        assert_eq!(deltas[0].0, None);
        assert_eq!(deltas[0].1.as_deref(), Some("hello"));
    }

    #[test]
    fn reasoning_router_strips_end_marker_routes_content() {
        let (ctx, mut rx) = make_test_ctx();
        let mut router = ReasoningContentRouter::new(true, None);
        assert!(router.send("</think>world", &ctx));
        let deltas = collect_deltas(&mut rx);
        assert_eq!(deltas.len(), 1);
        assert_eq!(deltas[0].0.as_deref(), Some("world"));
        assert_eq!(deltas[0].1, None);
    }

    #[test]
    fn reasoning_router_handles_split_tokens() {
        let (ctx, mut rx) = make_test_ctx();
        let mut router = ReasoningContentRouter::new(true, None);
        // Simulating: <think> | reasoning part | </think> | content part
        assert!(router.send("<think>", &ctx)); // marker only, stripped
        assert!(router.send("reasoning part", &ctx));
        assert!(router.send("</think>", &ctx)); // marker only, stripped
        assert!(router.send("content part", &ctx));
        let deltas = collect_deltas(&mut rx);
        assert_eq!(deltas.len(), 2);
        assert_eq!(deltas[0].0, None);
        assert_eq!(deltas[0].1.as_deref(), Some("reasoning part"));
        assert_eq!(deltas[1].0.as_deref(), Some("content part"));
        assert_eq!(deltas[1].1, None);
    }

    #[test]
    fn reasoning_router_handles_prefilled_reasoning() {
        let (ctx, mut rx) = make_test_ctx();
        let mut router = ReasoningContentRouter::new(true, Some("</think>".to_owned()));
        assert!(router.send("I'm thinking", &ctx));
        assert!(router.send("</think>", &ctx));
        assert!(router.send("answer", &ctx));
        let deltas = collect_deltas(&mut rx);
        assert_eq!(deltas.len(), 2);
        assert_eq!(deltas[0].0, None);
        assert_eq!(deltas[0].1.as_deref(), Some("I'm thinking"));
        assert_eq!(deltas[1].0.as_deref(), Some("answer"));
        assert_eq!(deltas[1].1, None);
    }

    #[test]
    fn reasoning_router_handles_qwen_markers() {
        let (ctx, mut rx) = make_test_ctx();
        let mut router = ReasoningContentRouter::new(true, None);
        assert!(router.send("<|think|>reasoning", &ctx));
        assert!(router.send("<|/think|>answer", &ctx));
        let deltas = collect_deltas(&mut rx);
        assert_eq!(deltas.len(), 2);
        assert_eq!(deltas[0].0, None);
        assert_eq!(deltas[0].1.as_deref(), Some("reasoning"));
        assert_eq!(deltas[1].0.as_deref(), Some("answer"));
        assert_eq!(deltas[1].1, None);
    }

    #[test]
    fn reasoning_router_empty_text_is_noop() {
        let (ctx, mut rx) = make_test_ctx();
        let mut router = ReasoningContentRouter::new(true, None);
        assert!(router.send("", &ctx));
        let deltas = collect_deltas(&mut rx);
        assert!(deltas.is_empty());
    }

    #[test]
    fn reasoning_router_marker_only_token_sends_nothing() {
        let (ctx, mut rx) = make_test_ctx();
        let mut router = ReasoningContentRouter::new(true, None);
        assert!(router.send("<think>", &ctx));
        assert!(router.send("</think>", &ctx));
        let deltas = collect_deltas(&mut rx);
        assert!(
            deltas.is_empty(),
            "Pure marker tokens should produce no output"
        );
    }

    #[test]
    fn reasoning_router_plain_content_no_markers() {
        let (ctx, mut rx) = make_test_ctx();
        let mut router = ReasoningContentRouter::new(true, None);
        assert!(router.send("hello world", &ctx));
        let deltas = collect_deltas(&mut rx);
        assert_eq!(deltas.len(), 1);
        assert_eq!(deltas[0].0.as_deref(), Some("hello world"));
        assert_eq!(deltas[0].1, None);
    }

    #[test]
    fn reasoning_router_preserves_both_sides_of_markers_at_any_split() {
        for &(open, close) in crate::server::parser::reasoning_markers() {
            let text = format!("start{open}one{close}between{open}two{close}end<thi");
            for split in text.char_indices().map(|(i, _)| i) {
                let (ctx, mut rx) = make_test_ctx();
                let mut router = ReasoningContentRouter::new(true, None);
                assert!(router.send(&text[..split], &ctx));
                assert!(router.send(&text[split..], &ctx));
                assert!(router.finish(&ctx));
                let deltas = collect_deltas(&mut rx);
                let content: String = deltas.iter().filter_map(|d| d.0.as_deref()).collect();
                let reasoning: String = deltas.iter().filter_map(|d| d.1.as_deref()).collect();
                assert_eq!(content, "startbetweenend<thi");
                assert_eq!(reasoning, "onetwo");
                assert_eq!(router.reasoning, reasoning);
            }
        }
    }

    #[tokio::test]
    async fn xml_tool_arguments_do_not_change_reasoning_channels() {
        use crate::utils::config::ModelType;
        for (family, call) in [
            (ModelType::DeepSeekV4, concat!(
                "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"lookup\">\n",
                "<｜DSML｜ parameter name=\"city\" string=\"true\">Paris</think></｜DSML｜ parameter>\n",
                "</｜DSML｜ invoke>\n</｜DSML｜ calls>"
            )),
            (ModelType::MuseGlimmer, concat!(
                "<atem:function_calls><atem:invoke name=\"lookup\">",
                "<atem:parameter name=\"city\">Paris</think></atem:parameter>",
                "</atem:invoke></atem:function_calls>"
            )),
        ] {
            for prefilled in [false, true] {
                let end = prefilled.then(|| "</think>".to_owned());
                let mut parser = StreamToolParser::new(family.clone(), String::new());
                parser.set_initial_reasoning_end_marker(end.clone());
                parser.set_detect_tools_in_reasoning(true);
                let mut router = ReasoningContentRouter::new(true, end);
                let (ctx, mut rx) = make_test_ctx();
                let mut calls = Vec::new();
                let start = if prefilled { "" } else { "<think>" };
                let output = format!("{start}private</think>Looking up…{call}");
                for c in output.chars() {
                    match parser.process_token(0, &c.to_string()).await {
                        StreamResult::Content(text) => assert!(router.send(&text, &ctx)),
                        StreamResult::ToolCalls(items) => calls.extend(items),
                        StreamResult::Buffering => (),
                        other => panic!("{other:?}"),
                    }
                }
                assert!(router.finish(&ctx));
                let deltas = collect_deltas(&mut rx);
                let content: String = deltas.iter().filter_map(|d| d.0.as_deref()).collect();
                let reasoning: String = deltas.iter().filter_map(|d| d.1.as_deref()).collect();
                assert_eq!(content, "Looking up…");
                assert_eq!(reasoning, "private");
                assert_eq!(reasoning, router.reasoning);
                assert_eq!(calls.len(), 1, "{family:?}");
                let args: serde_json::Value = serde_json::from_str(calls[0].function.arguments.as_deref().unwrap()).unwrap();
                assert_eq!(args["city"], "Paris</think>");
            }
        }
    }

    #[test]
    fn reasoning_usage_only_counts_the_streamed_reasoning_channel() {
        let (ctx, mut rx) = make_test_ctx();
        let mut router = ReasoningContentRouter::new(true, None);
        for token in ["public", "</think>", "<thi", "nk>private", " text"] {
            assert!(router.send(token, &ctx));
        }
        assert!(router.finish(&ctx));
        let deltas = collect_deltas(&mut rx);
        assert_eq!(
            deltas
                .iter()
                .filter_map(|d| d.0.as_deref())
                .collect::<String>(),
            "public"
        );
        assert_eq!(router.reasoning, "private text");
    }

    #[test]
    fn validates_openai_tool_messages_with_known_tool_call_id() {
        let messages = vec![
            ChatMessage {
                role: "assistant".to_string(),
                content: None,
                tool_calls: Some(vec![crate::tools::new_tool_call("call_1", "lookup", "{}")]),
                tool_call_id: None,
                reasoning_content: None,
            },
            ChatMessage::tool_result("call_1", "{\"ok\":true}"),
        ];

        assert!(validate_openai_tool_messages(&messages).is_ok());
    }

    #[test]
    fn rejects_openai_tool_message_with_unknown_tool_call_id() {
        let messages = vec![
            ChatMessage {
                role: "assistant".to_string(),
                content: None,
                tool_calls: Some(vec![crate::tools::new_tool_call("call_1", "lookup", "{}")]),
                tool_call_id: None,
                reasoning_content: None,
            },
            ChatMessage::tool_result("call_unknown", "{\"ok\":true}"),
        ];

        let err = validate_openai_tool_messages(&messages).unwrap_err();
        assert!(err.contains("unexpected tool_call_id"));
    }

    #[test]
    fn rejects_duplicate_openai_tool_result_ids() {
        let messages = vec![
            ChatMessage {
                role: "assistant".to_string(),
                content: None,
                tool_calls: Some(vec![crate::tools::new_tool_call("call_1", "lookup", "{}")]),
                tool_call_id: None,
                reasoning_content: None,
            },
            ChatMessage::tool_result("call_1", "{\"ok\":true}"),
            ChatMessage::tool_result("call_1", "{\"ok\":false}"),
        ];

        let err = validate_openai_tool_messages(&messages).unwrap_err();
        assert!(err.contains("duplicate tool_call_id"));
    }

    #[test]
    fn rejects_non_adjacent_openai_tool_result_response() {
        let messages = vec![
            ChatMessage {
                role: "assistant".to_string(),
                content: None,
                tool_calls: Some(vec![crate::tools::new_tool_call("call_1", "lookup", "{}")]),
                tool_call_id: None,
                reasoning_content: None,
            },
            ChatMessage::text("user", "let us skip the tool result"),
        ];

        let err = validate_openai_tool_messages(&messages).unwrap_err();
        assert!(err.contains("must be role=tool"));
    }

    #[test]
    fn validates_openai_multiple_tool_results_in_order() {
        let messages = vec![
            ChatMessage {
                role: "assistant".to_string(),
                content: None,
                tool_calls: Some(vec![
                    crate::tools::new_tool_call("call_1", "lookup", "{}"),
                    crate::tools::new_tool_call("call_2", "lookup", "{}"),
                ]),
                tool_call_id: None,
                reasoning_content: None,
            },
            ChatMessage::tool_result("call_1", "{\"ok\":true}"),
            ChatMessage::tool_result("call_2", "{\"ok\":true}"),
            ChatMessage::text("assistant", "done"),
        ];

        assert!(validate_openai_tool_messages(&messages).is_ok());
    }
}

#[utoipa::path(
    post,
    tag = "vllm-rs",
    path = "/v1/grammar",
    request_body = GrammarRequest,
    responses((status = 200, description = "Grammar-based completion"))
)]
pub async fn grammar_completion(
    State(data): State<Arc<ServerData>>,
    request: Json<GrammarRequest>,
) -> ChatResponder {
    if !data.econfig.enable_tool_grammar {
        return ChatResponder::ValidationError(
            "Grammar endpoint requires --enable-tool-grammar CLI flag".to_string(),
        );
    }

    // Parse grammar to validate it
    let _grammar = match build_grammar_from_request(&request.grammar_type, &request.grammar) {
        Ok(g) => g,
        Err(e) => return ChatResponder::ValidationError(e.to_string()),
    };

    // TODO: Wire grammar endpoint to chat_completion inference path
    ChatResponder::ValidationError(
        "/v1/grammar endpoint is not yet fully implemented. Use /v1/chat/completions with structured_outputs instead.".to_string()
    )
}
