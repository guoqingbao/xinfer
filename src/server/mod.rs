// src/server/mod.rs
use clap::Parser;
use serde::{Deserialize, Serialize};
pub mod claude_server;
pub mod logger;
pub mod parser;
pub mod server;
pub mod streaming;
use crate::core::engine::LLMEngine;
use crate::core::qos::{PdServed, SeqStats};
use crate::server::streaming::Streamer;
use crate::transfer::PdRole;
use crate::utils::chat_template::Message;
use crate::utils::config::{EngineConfig, SamplingParams};
use crate::utils::downloader::selection::Request;
use crate::utils::guidance::GuidanceTokens;
use crate::utils::image::{
    compute_tokens_per_image, get_tensor_raw_data, load_image_from_base64, load_image_from_url,
    ImageData, ImageProcessConfig, ImageProcessTrait, IMAGE_PLACEHOLDER,
};
use axum::extract::{ConnectInfo, State};
use axum::http::{self, StatusCode};
use axum::response::{sse::KeepAliveStream, IntoResponse, Sse};
use axum::routing::{get, post};
use axum::Json;
use axum::Router;
use candle_core::{Result, Tensor};
use colored::*;
use local_ip_address::{local_ip, local_ipv6};
use parking_lot::RwLock;
use regex::Regex;
use rustchatui::start_ui_server;
use serde_json::json;
use std::collections::HashMap;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, ToSocketAddrs};
use std::path::Path;
use std::sync::Arc;
use tower_http::cors::{Any, CorsLayer};
use url::Url;

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum StopSequences {
    One(String),
    Many(Vec<String>),
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct StreamOptions {
    #[serde(default)]
    pub include_usage: bool,
}

fn deserialize_stop_sequences<'de, D>(
    deserializer: D,
) -> std::result::Result<Option<Vec<String>>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let value = Option::<StopSequences>::deserialize(deserializer)?;
    Ok(value.map(|stop| match stop {
        StopSequences::One(single) => vec![single],
        StopSequences::Many(many) => many,
    }))
}

#[derive(Debug, Deserialize, Serialize, Clone)]
pub struct ChatCompletionRequest {
    pub messages: Vec<ChatMessage>,
    pub model: Option<String>,
    pub temperature: Option<f32>,
    pub max_tokens: Option<usize>,
    pub top_k: Option<isize>,
    pub top_p: Option<f32>,
    pub frequency_penalty: Option<f32>,
    pub presence_penalty: Option<f32>,
    #[serde(alias = "enable_thinking")]
    pub thinking: Option<bool>,
    #[serde(
        default,
        alias = "stop_sequences",
        deserialize_with = "deserialize_stop_sequences"
    )]
    pub stop: Option<Vec<String>>,
    pub stream: Option<bool>,
    #[serde(default)]
    pub stream_options: Option<StreamOptions>,
    pub session_id: Option<String>,
    /// Tools available for the model to call
    #[serde(default)]
    pub tools: Option<Vec<crate::tools::Tool>>,
    /// How the model should choose which tool to call
    #[serde(default)]
    pub tool_choice: Option<crate::tools::ToolChoice>,
    /// OpenAI-style response format for structured outputs
    #[serde(default)]
    pub response_format: Option<ResponseFormat>,
    /// Extra body for OpenAI-compatible clients (e.g. structured_outputs)
    #[serde(default)]
    pub extra_body: Option<ExtraBody>,
    /// Direct structured_outputs for convenience (parsed from extra_body if not present)
    #[serde(default, alias = "structured_outputs")]
    pub structured_outputs: Option<StructuredOutputs>,
    /// Legacy constraint field for llguidance (llg-new.diff pattern)
    /// Use constraint_type to specify grammar format: "regex", "lark", "json_schema"
    #[serde(alias = "grammar", default)]
    pub constraint: Option<String>,
    /// Type of constraint for legacy constraint field
    #[serde(default)]
    pub constraint_type: Option<String>,
    /// Reasoning effort level for OpenAI-compatible reasoning API
    /// Values: "none", "low", "medium", "high", or "xhigh".
    #[serde(default, alias = "reasoning")]
    pub reasoning_effort: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct GrammarRequest {
    /// Messages for the conversation (without system prompt)
    pub messages: Vec<ChatMessage>,
    /// LLGuidance grammar definition (Lark format)
    pub grammar: String,
    /// Type of grammar: "lark", "json_schema", "regex", "choice"
    #[serde(default = "default_grammar_type")]
    pub grammar_type: String,
    /// Optional system prompt override (plain text, not Jinja2)
    #[serde(default)]
    pub system_prompt_override: Option<String>,
    /// Whether to stream the response
    #[serde(default)]
    pub stream: bool,
    /// Maximum tokens to generate
    #[serde(default)]
    pub max_tokens: Option<usize>,
    /// Temperature for sampling
    #[serde(default)]
    pub temperature: Option<f32>,
    /// Top-k for sampling
    #[serde(default)]
    pub top_k: Option<isize>,
    /// Top-p for sampling
    #[serde(default)]
    pub top_p: Option<f32>,
    /// Frequency penalty
    #[serde(default)]
    pub frequency_penalty: Option<f32>,
    /// Presence penalty
    #[serde(default)]
    pub presence_penalty: Option<f32>,
    /// Session ID for conversation persistence
    #[serde(default)]
    pub session_id: Option<String>,
    /// Extra thinking parameters
    #[serde(default, alias = "enable_thinking")]
    pub thinking: Option<bool>,
    /// Stop sequences
    #[serde(
        default,
        alias = "stop_sequences",
        deserialize_with = "deserialize_stop_sequences"
    )]
    pub stop: Option<Vec<String>>,
}

fn default_grammar_type() -> String {
    "lark".to_string()
}

#[derive(Debug, Serialize)]
pub struct GrammarResponse {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub model: String,
    pub choices: Vec<GrammarChoice>,
    pub usage: Usage,
    pub grammar_metadata: Option<GrammarMetadata>,
}

#[derive(Debug, Serialize)]
pub struct GrammarChoice {
    pub index: usize,
    pub message: GrammarMessage,
    pub finish_reason: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct GrammarMessage {
    pub role: String,
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub grammar_metadata: Option<GrammarMetadata>,
}

#[derive(Debug, Serialize)]
pub struct GrammarMetadata {
    pub grammar_type: String,
    pub matched_cache: bool,
}

pub fn resolve_engine_model_id(econfig: &EngineConfig) -> Option<String> {
    if let Some(model_id) = &econfig.model_id {
        if !model_id.trim().is_empty() {
            return Some(model_id.clone());
        }
    }

    if let Some(weight_path) = &econfig.weight_path {
        let trimmed = weight_path.trim_end_matches(['/', '\\']);
        let path = Path::new(trimmed);
        // For paired DeepSeek GGUFs the loader uses weight_path for Engram.
        // Advertise the backbone family while preserving explicit IDs.
        if path.extension().is_some_and(|ext| ext == "gguf")
            && econfig
                .gguf_paths
                .as_ref()
                .is_some_and(|p| p.deepseek_engram.is_some())
        {
            if let Some(file) = econfig
                .weight_file
                .as_deref()
                .and_then(|p| Path::new(p).file_name())
                .and_then(|s| s.to_str())
            {
                let family = crate::utils::downloader::selection::family_name(file);
                return Some(family.strip_suffix(".gguf").unwrap_or(family).to_owned());
            }
        }
        if let Some(name) = path.file_name().and_then(|s| s.to_str()) {
            if !name.is_empty() {
                return Some(name.to_string());
            }
        }
        if let Some(component) = path.components().last() {
            let name = component.as_os_str().to_string_lossy().to_string();
            if !name.is_empty() {
                return Some(name);
            }
        }
    }

    if let Some(weight_file) = &econfig.weight_file {
        let path = Path::new(weight_file);
        if let Some(name) = path.file_name().and_then(|s| s.to_str()) {
            if !name.is_empty() {
                return Some(name.to_string());
            }
        }
    }

    None
}

#[test]
fn paired_gguf_advertises_backbone() {
    let mut config = EngineConfig {
        gguf_paths: Some(crate::utils::downloader::ModelPaths {
            deepseek_engram: Some("engram.gguf".into()),
            ..Default::default()
        }),
        weight_path: Some("/aux/engram.gguf".into()),
        weight_file: Some("/models/DeepSeek-IQ1_M-00001-of-00003.gguf".into()),
        ..Default::default()
    };
    assert_eq!(
        resolve_engine_model_id(&config).as_deref(),
        Some("DeepSeek-IQ1_M")
    );
    config.model_id = Some("alias".into());
    assert_eq!(resolve_engine_model_id(&config).as_deref(), Some("alias"));
}

/// Only interpret a suffix when the operator enabled LoRA. An exact match
/// always identifies the base, including IDs containing a colon.
pub fn resolve_lora_selection(
    model: &str,
    exposed_id: &str,
    lora: &crate::utils::config::LoraConfig,
) -> std::result::Result<Vec<String>, String> {
    if !lora.enabled() || model == exposed_id || !model.contains(':') {
        return Ok(vec![]);
    }
    let suffix = model
        .strip_prefix(exposed_id)
        .and_then(|s| s.strip_prefix(':'))
        .ok_or_else(|| format!("Expected base model '{exposed_id}'"))?;
    let names: Vec<_> = suffix.split('+').map(|s| s.trim().to_owned()).collect();
    if names.len() > lora.max_tenants {
        return Err("Adapter stack exceeds the configured limit".into());
    }
    if names
        .iter()
        .enumerate()
        .any(|(i, n)| n.is_empty() || names[..i].contains(n))
    {
        return Err("Empty or duplicate adapter in LoRA selection".into());
    }
    if let Err(err) = lora.validate_selection(&names) {
        if lora.allow_base_fallback {
            return Ok(vec![]);
        }
        return Err(err.to_string());
    }
    Ok(names)
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EncodingFormat {
    Float,
    Base64,
}

impl Default for EncodingFormat {
    fn default() -> Self {
        Self::Float
    }
}

#[derive(Debug, Serialize, Deserialize, Clone)]
#[serde(rename_all = "snake_case")]
pub struct StructuredOutputs {
    #[serde(default)]
    pub choice: Option<Vec<String>>,
    #[serde(default)]
    pub regex: Option<String>,
    #[serde(default)]
    pub json: Option<serde_json::Value>,
    #[serde(default)]
    pub grammar: Option<String>,
    #[serde(default)]
    pub structural_tag: Option<serde_json::Value>,
}

#[derive(Debug, Serialize, Deserialize, Clone)]
#[serde(rename_all = "snake_case")]
pub struct ResponseFormatJsonSchema {
    #[serde(default)]
    pub name: Option<String>,
    pub schema: serde_json::Value,
}

#[derive(Debug, Serialize, Deserialize, Clone)]
#[serde(rename_all = "snake_case")]
pub struct ResponseFormat {
    #[serde(rename = "type")]
    pub format_type: String,
    #[serde(default)]
    pub json_schema: Option<ResponseFormatJsonSchema>,
}

#[derive(Debug, Serialize, Deserialize, Clone)]
#[serde(rename_all = "snake_case")]
pub struct ExtraBody {
    #[serde(default)]
    pub structured_outputs: Option<StructuredOutputs>,
    #[serde(flatten)]
    pub extra: HashMap<String, serde_json::Value>,
}

pub fn normalize_reasoning_controls(params: &mut SamplingParams, guidance_tokens: &GuidanceTokens) {
    let Some(effort) = params.reasoning_effort.as_ref() else {
        return;
    };
    if !effort.is_enabled() {
        // An explicit `reasoning_effort: "none"` must override the engine's
        // reasoning-enabled default, including for clients that do not send
        // the legacy `thinking` field.
        params.thinking = Some(false);
        return;
    }

    let has_reasoning_tokens = !guidance_tokens.reasoning_start_ids.is_empty()
        && !guidance_tokens.reasoning_end_ids.is_empty();
    if !has_reasoning_tokens {
        crate::log_warn!(
            "reasoning_effort requested but current model/tokenizer does not expose reasoning tokens; disabling reasoning_effort"
        );
        params.reasoning_effort = None;
        params.thinking = Some(false);
        return;
    }

    params.thinking = Some(true);
}

#[derive(Serialize, Deserialize, Debug, Clone)]
#[serde(rename_all = "snake_case")]
pub enum EmbeddingStrategy {
    Mean,
    Last,
}

impl Default for EmbeddingStrategy {
    fn default() -> Self {
        Self::Mean
    }
}

#[derive(Serialize, Deserialize, Clone, Debug)]
#[serde(untagged)]
pub enum ImageUrlContent {
    Url(String),
    Object {
        url: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        detail: Option<String>,
    },
}

impl ImageUrlContent {
    pub fn url(&self) -> &str {
        match self {
            Self::Url(url) => url,
            Self::Object { url, .. } => url,
        }
    }
}

#[derive(Serialize, Deserialize, Clone, Debug)]
#[serde(tag = "type")]
pub enum MessageContent {
    // pure text (classic chat format)
    #[serde(alias = "input_text", alias = "text")]
    Text { text: String },

    // URL image: "image_url": "https://..."
    #[serde(alias = "image_url")]
    ImageUrl { image_url: ImageUrlContent },

    // Base64 format: "data:image/jpeg;base64,xxxxx"
    #[serde(alias = "image_base64")]
    ImageBase64 { image_base64: String },
}

#[derive(Serialize, Deserialize, Clone, Debug)]
#[serde(untagged)]
pub enum MessageContentType {
    PureText(String),
    Single(MessageContent),
    Multi(Vec<MessageContent>),
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content: Option<MessageContentType>,
    /// Tool calls made by the assistant
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<crate::tools::ToolCall>>,
    /// Tool call ID when role is "tool"
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    /// Reasoning/thinking content for the assistant turn (used by some clients)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
}

impl ChatMessage {
    /// Create a simple text message
    pub fn text(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: Some(MessageContentType::PureText(content.into())),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        }
    }

    /// Create an assistant message with tool calls
    pub fn with_tool_calls(tool_calls: Vec<crate::tools::ToolCall>) -> Self {
        Self {
            role: "assistant".to_string(),
            content: None,
            tool_calls: Some(tool_calls),
            tool_call_id: None,
            reasoning_content: None,
        }
    }

    /// Create a tool result message
    pub fn tool_result(tool_call_id: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: "tool".to_string(),
            content: Some(MessageContentType::PureText(content.into())),
            tool_calls: None,
            tool_call_id: Some(tool_call_id.into()),
            reasoning_content: None,
        }
    }
}

#[derive(Serialize)]
pub struct ChatCompletionResponse {
    pub id: String,
    pub object: &'static str,
    pub created: u64,
    pub model: String,
    pub choices: Vec<ChatChoice>,
    pub usage: Usage,
}

#[derive(Serialize)]
pub struct ChatChoice {
    pub index: usize,
    pub message: ChatResponseMessage,
    pub finish_reason: Option<String>,
}

/// Public tool call structure with correct serialization fields
#[derive(Serialize, Debug, Clone)]
pub struct PublicToolCall {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub index: Option<usize>,
    pub id: String,
    #[serde(rename = "type")]
    pub type_: String,
    pub function: crate::tools::FunctionCall,
}

/// Message in the response (may contain tool calls)
#[derive(Serialize)]
pub struct ChatResponseMessage {
    pub role: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<PublicToolCall>>,
}

#[derive(Serialize, Debug)]
pub struct PromptTokensDetails {
    pub cached_tokens: usize,
}

#[derive(Serialize, Debug)]
pub struct CompletionTokensDetails {
    pub reasoning_tokens: usize,
}

#[derive(Serialize, Debug)]
pub struct Usage {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub total_tokens: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_tokens_details: Option<PromptTokensDetails>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub completion_tokens_details: Option<CompletionTokensDetails>,
}

#[derive(Serialize, Debug)]
pub struct ChatCompletionChunk {
    pub id: String,
    pub object: &'static str,
    pub created: u64,
    pub model: String,
    pub choices: Vec<ChatChoiceChunk>,
    pub usage: Option<Usage>,
}

#[derive(Serialize, Debug)]
pub struct ErrorMsg {
    pub message: Option<String>,
}

#[derive(Serialize, Debug)]
pub struct ChatChoiceChunk {
    pub index: usize,
    pub delta: Delta,
    pub finish_reason: Option<String>,
    pub error: Option<Vec<ErrorMsg>>,
}

#[derive(Serialize, Debug)]
pub struct Delta {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<PublicToolCall>>,
}

#[derive(Serialize)]
pub struct EmbeddingUsage {
    pub prompt_tokens: usize,
    pub total_tokens: usize,
}

#[derive(Serialize)]
pub struct EmbeddingResponse {
    pub object: &'static str,
    pub data: Vec<EmbeddingData>,
    pub model: String,
    pub usage: EmbeddingUsage,
}

#[derive(Serialize)]
pub struct EmbeddingData {
    pub object: &'static str,
    pub embedding: EmbeddingOutput,
    pub index: usize,
}

#[derive(Serialize)]
#[serde(untagged)]
pub enum EmbeddingOutput {
    Vector(Vec<f32>),
    Base64(String),
}

#[derive(Deserialize, Clone)]
#[serde(untagged)]
pub enum EmbeddingInput {
    Single(String),
    Multiple(Vec<String>),
}

impl EmbeddingInput {
    pub fn into_vec(self) -> Vec<String> {
        match self {
            EmbeddingInput::Single(s) => vec![s],
            EmbeddingInput::Multiple(v) => v,
        }
    }
}

#[derive(Deserialize)]
pub struct EmbeddingRequest {
    pub model: Option<String>,
    pub input: EmbeddingInput,
    #[serde(default)]
    pub encoding_format: EncodingFormat,
    #[serde(default)]
    pub embedding_type: EmbeddingStrategy,
}

// === Tokenize API ===

/// Input for tokenize request - either plain text or chat messages
#[derive(Deserialize)]
#[serde(untagged)]
pub enum TokenizeInput {
    /// Chat messages input (will apply chat template)
    Messages { messages: Vec<ChatMessage> },
    /// Plain text input
    Text { prompt: String },
}

/// Request body for /tokenize endpoint
#[derive(Deserialize)]
pub struct TokenizeRequest {
    pub model: Option<String>,
    #[serde(flatten)]
    pub input: TokenizeInput,
    /// Whether to add special tokens (default: true)
    #[serde(default)]
    pub add_special_tokens: Option<bool>,
}

/// Response from /tokenize endpoint
#[derive(Serialize)]
pub struct TokenizeResponse {
    /// List of token IDs
    pub tokens: Vec<u32>,
    /// Number of tokens
    pub count: usize,
    /// Maximum model context length (if known)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_model_len: Option<usize>,
}

// === Detokenize API ===

/// Request body for /detokenize endpoint
#[derive(Deserialize)]
pub struct DetokenizeRequest {
    pub model: Option<String>,
    /// Token IDs to decode
    pub tokens: Vec<u32>,
    /// Whether to skip special tokens in output (default: true)
    #[serde(default)]
    pub skip_special_tokens: Option<bool>,
}

/// Response from /detokenize endpoint
#[derive(Serialize)]
pub struct DetokenizeResponse {
    /// Decoded text
    pub prompt: String,
}

#[derive(Deserialize)]
pub struct UsageQuery {
    pub session_id: Option<String>,
    // pub user_id: Option<String>,
    // pub detail: Option<bool>,
}

#[derive(Debug, Serialize)]
pub struct UsageResponse {
    pub token_used: usize,
    pub max_model_len: usize,
    pub used_kvcache_tokens: usize,
    pub total_kv_cache_tokens: usize,
    pub swap_used: f32,
    pub total_swap_memory: f32,
    pub session_status: String,
}

pub struct ServerData {
    pub engine: Arc<RwLock<LLMEngine>>,
    pub econfig: EngineConfig,
    pub mcp_manager: Option<Arc<crate::mcp::McpClientManager>>,
}

trait ErrorToResponse: Serialize {
    fn to_response(&self, code: StatusCode) -> axum::response::Response {
        let mut r = Json(self).into_response();
        *r.status_mut() = code;
        r
    }
}

#[derive(Serialize)]
struct JsonError {
    message: String,
}

impl JsonError {
    fn new(message: String) -> Self {
        Self { message }
    }
}
impl ErrorToResponse for JsonError {}

pub enum ChatResponder {
    Streamer(Sse<KeepAliveStream<Streamer>>),
    Completion(ChatCompletionResponse),
    Usage(UsageResponse),
    Embedding(EmbeddingResponse),
    Tokenize(TokenizeResponse),
    Detokenize(DetokenizeResponse),
    ModelError(String),
    InternalError(String),
    ValidationError(String),
}

impl IntoResponse for ChatResponder {
    fn into_response(self) -> axum::response::Response {
        match self {
            ChatResponder::Streamer(s) => s.into_response(),
            ChatResponder::Completion(s) => Json(s).into_response(),
            ChatResponder::Usage(s) => Json(s).into_response(),
            ChatResponder::Embedding(s) => Json(s).into_response(),
            ChatResponder::Tokenize(s) => Json(s).into_response(),
            ChatResponder::Detokenize(s) => Json(s).into_response(),
            ChatResponder::InternalError(e) => {
                JsonError::new(e).to_response(http::StatusCode::INTERNAL_SERVER_ERROR)
            }
            ChatResponder::ValidationError(e) => {
                JsonError::new(e).to_response(http::StatusCode::UNPROCESSABLE_ENTITY)
            }
            ChatResponder::ModelError(msg) => {
                JsonError::new(msg).to_response(http::StatusCode::INTERNAL_SERVER_ERROR)
            }
        }
    }
}

#[derive(Parser, Debug)]
#[command(author, version, about, long_about = None)]
pub struct Args {
    /// Maximum active sequences to schedule together. Defaults to 1; raise this for batched server requests.
    #[arg(long, default_value_t = 1)]
    pub max_num_seqs: usize,

    /// Size of a block
    #[arg(long)]
    pub max_model_len: Option<usize>,

    /// Print local model metadata and placement estimates as JSON without loading weights.
    #[arg(long)]
    pub list_local_models: bool,

    /// Estimate the desktop KV range before loading weights. Zero uses file sizes.
    #[cfg(feature = "metal")]
    #[arg(long, hide = true, value_name = "RESIDENT_BYTES")]
    pub estimate_kv_cache: Option<u64>,

    /// Exact shared KV pool selected by the desktop launcher.
    #[cfg(feature = "metal")]
    #[arg(long, hide = true, conflicts_with_all = ["max_model_len", "estimate_kv_cache"])]
    pub desktop_kv_tokens: Option<usize>,

    /// Model source: Hugging Face model id, local HF-style directory, or local GGUF file.
    #[arg(long = "m")]
    pub model_id: Option<String>,

    /// List current Hub GGUF choices even when a complete selection is cached.
    #[arg(long)]
    pub refresh_gguf: bool,

    /// GGUF vision projector filename or local path. Use none for text only.
    #[arg(long, value_name = "FILE")]
    pub mmproj: Option<String>,

    /// Qwen4 n-gram GGUF or DeepSeek V4.1 Engram file or checkpoint directory.
    #[arg(long, value_name = "PATH")]
    pub ngram: Option<String>,

    /// Packed n-gram cache in MiB (0 disables). DeepSeek defaults to 20% of available RAM
    /// and accepts -1 to preload. Mapped Qwen4 GGUF on Metal defaults to 32 MiB.
    #[arg(long, value_name = "MIB", allow_negative_numbers = true, value_parser = clap::value_parser!(i64).range(-1..))]
    pub ngram_cache_mib: Option<i64>,

    /// Legacy local directory containing safetensor weights and json files.
    /// Prefer --m <local_dir> for new commands.
    #[arg(long = "w")]
    pub weight_path: Option<String>,

    /// GGUF filename, subfolder or quantization under --m, or a standalone local GGUF path.
    #[arg(long = "f")]
    pub weight_file: Option<String>,

    /// Enforce a specific tool-call parser (e.g., qwen, qwen_coder, json)
    #[arg(long, default_value = None)]
    pub enforce_parser: Option<String>,

    pub hf_token: Option<String>,

    pub hf_token_path: Option<String>,

    #[arg(long)]
    pub dtype: Option<String>,

    #[arg(long, default_value_t = false)]
    pub cpu: bool,

    #[arg(long = "d", value_delimiter = ',')]
    pub device_ids: Option<Vec<usize>>,

    #[arg(long, default_value_t = false)]
    pub log: bool,

    #[arg(long, value_delimiter = '|')]
    pub prompts: Option<Vec<String>>,

    // in-site quantization, e.g. q4_k, q2_k, q8_0, etc.
    // if not provided, it will not perform in-situ quantization for the original model
    // do not use this option if you are using a gguf file
    #[arg(long, default_value = None)]
    pub isq: Option<String>,

    #[arg(long = "i", default_value_t = false)]
    pub interactive: bool,

    /// max tokens for each request
    #[arg(long, default_value_t = 16384)]
    pub max_tokens: usize,

    /// Continue generation after the model emits an EOS token.
    #[arg(long, default_value_t = false)]
    pub ignore_eos: bool,

    /// for batch performance test
    #[arg(long, default_value = None)]
    pub batch: Option<usize>,

    #[arg(long, default_value = None)]
    pub temperature: Option<f32>,

    #[arg(long, default_value = None)]
    pub top_k: Option<isize>,

    #[arg(long, default_value = None)]
    pub top_p: Option<f32>,

    #[arg(long, default_value = None)]
    pub frequency_penalty: Option<f32>,

    #[arg(long, default_value = None)]
    pub presence_penalty: Option<f32>,

    #[arg(long, default_value = None)]
    pub seed: Option<u64>, //seed for reproduce the results

    #[arg(long)]
    pub tool_prompt: Option<String>,

    /// Disable prefix caching (enabled by default)
    #[arg(long, default_value_t = false)]
    pub disable_prefix_cache: bool,

    /// Max cached prefix size in tokens (rounded down to block size).
    #[arg(long, default_value = None)]
    pub prefix_cache_max_tokens: Option<usize>,

    /// Enable server mode. Optionally specify a bind address.
    ///
    /// The API defaults to 0.0.0.0:8000 (TCP), including --ui-server and --agent.
    ///
    /// With a value, accepts one of:
    ///   - `host:port`         → TCP (e.g. 127.0.0.1:8080)
    ///   - `file:///path`      → Unix socket at /path
    ///   - `socket:///path`    → Unix socket at /path
    ///   - `unix:///path`      → Unix socket at /path
    #[arg(long, num_args = 0..=1, default_value = "", default_missing_value = "0.0.0.0")]
    pub server: String,

    /// TCP port for server mode. Ignored when --server specifies a host:port value.
    /// Deprecated: use `--server host:port` instead.
    #[arg(long, visible_alias = "p")]
    pub port: Option<usize>,

    #[arg(long, default_value = None, help = "KV cache dtype: auto (default, uses model dtype), fp8, turbo8, turbo4, turbo3, nvfp4, q8_0 (Metal, CUDA Neutrino2 or SM80+ GGUF)")]
    pub kvcache_dtype: Option<String>,

    // After model loading, the percentage of the remaining gpu memory for kvcache
    #[arg(long, default_value = None)]
    pub kv_fraction: Option<f32>,

    // For hybrid mamba models, percentage of cache budget reserved for mamba states
    #[arg(long, default_value = None)]
    pub mamba_fraction: Option<f32>,

    #[arg(long, default_value = None)]
    pub cpu_mem_fold: Option<f32>, //the percentage of cpu vs. gpu kvcache size

    #[arg(long, default_value_t = false)]
    pub pd_server: bool, //PD server mode

    #[arg(long, default_value_t = false)]
    pub pd_client: bool, //PD client mode

    #[arg(long)]
    pub pd_url: Option<String>, //Url for PD server mode (server in remote)

    /// The D-side prefiller endpoints (the multi-prefiller pool). Repeatable: each
    /// `--prefiller ADDR` adds one prefiller the decoder routes prefills across.
    /// When absent, the single `--pd-url` is used (the 1:1 behavior).
    #[arg(long = "prefiller", value_name = "ADDR")]
    pub prefiller: Vec<String>,

    #[arg(long, default_value_t = false)]
    pub ui_server: bool, //Start the web chat

    /// Start the token-protected agent workspace and statistics UI (API port + 2) and chat (API port + 1)
    #[arg(long, conflicts_with_all = ["pd_server", "interactive", "batch"])]
    pub agent: bool,

    /// Agent workspace IPv4 bind address. Use 127.0.0.1 for local access only.
    #[arg(long, requires = "agent", default_value = "0.0.0.0")]
    pub agent_bind: Ipv4Addr,

    /// Initial local workspace and root for optional executor sharing (default current directory)
    #[arg(long, requires = "agent")]
    pub agent_root: Option<std::path::PathBuf>,

    /// Separate agent profile for workspaces, history and metrics (outside all project folders)
    #[arg(long, requires = "agent")]
    pub agent_data: Option<std::path::PathBuf>,

    /// MCP server command to spawn for tool discovery and calls
    #[arg(long, default_value = None)]
    pub mcp_command: Option<String>,

    /// MCP config file path for multi-server setups
    #[arg(long, default_value = None)]
    pub mcp_config: Option<String>,

    /// MCP server arguments (comma-separated)
    #[arg(long, value_delimiter = ',', default_value = None)]
    pub mcp_args: Option<Vec<String>>,

    /// YARN RoPE scaling factor (explicit override, no auto-calculation)
    #[arg(long, default_value = None)]
    pub yarn_scaling_factor: Option<f64>,

    /// Disable reasoning/thinking by default when requests do not pass
    /// `thinking` / `enable_thinking`.
    #[arg(long, default_value_t = false)]
    pub disable_reasoning: bool,

    /// Disable CUDA graph capture (enabled by default when compiled with cuda feature)
    #[arg(long, default_value_t = false)]
    pub disable_cuda_graph: bool,

    /// Base prefill chunk size in tokens. Rounded to 1k, clamped to 1k..32k.
    /// Metal halves the base with a 1k minimum, or accepts 256 and 512 as exact sizes.
    #[arg(long, default_value_t = crate::utils::config::DEFAULT_PREFILL_CHUNK_SIZE)]
    pub prefill_chunk_size: usize,

    /// Total number of nodes for multi-node tensor-parallel inference.
    /// Each node runs local GPU workers; NCCL is bootstrapped across nodes via TCP.
    #[arg(long, default_value_t = 1)]
    pub num_nodes: usize,

    /// This node's rank (0-indexed). Node 0 is the coordinator (runs scheduler + API).
    #[arg(long, default_value_t = 0)]
    pub node_rank: usize,

    /// Master node address for multi-node NCCL bootstrap (e.g., 192.168.1.100).
    /// Required on all nodes when --num-nodes > 1.
    #[arg(long, default_value = None)]
    pub master_addr: Option<String>,

    /// Master node port for multi-node NCCL bootstrap and forward-pass coordination.
    #[arg(long, default_value_t = 29500)]
    pub master_port: u16,

    /// Maximum draft tokens per step (MTP, DFlash2, or 1–5 for DeepSeek V4.1 DSpark).
    #[arg(long, default_value = None)]
    pub num_speculative_tokens: Option<usize>,

    /// DFlash2 model (HF id or directory) or a DSpark-3 GGUF filename, local path or checkpoint directory.
    /// DeepSeek V4.1 uses its original DSpark weights when only the token count is set.
    #[arg(long, default_value = None)]
    pub draft_model: Option<String>,

    /// Register a local or Hugging Face PEFT adapter. Repeat for multiple adapters.
    #[arg(long, value_name = "NAME=SOURCE")]
    pub lora: Vec<String>,
    /// Maximum resident adapters. Startup fails if exceeded.
    #[arg(long, default_value_t = 16)]
    pub lora_max_tenants: usize,
    /// Maximum resident adapter weight bytes per rank.
    #[arg(long, default_value_t = 268435456)]
    pub lora_max_bytes: u64,
    /// Enable idle-time adapter management from this local directory.
    /// Requires XINFER_LORA_ADMIN_TOKEN and a single in-process runner.
    #[arg(long)]
    pub lora_admin_dir: Option<std::path::PathBuf>,
    /// Serve the base model if any requested adapter name is unknown.
    #[arg(long)]
    pub lora_allow_base_fallback: bool,

    /// Enable grammar-based generation: tool grammar, structured outputs, and client constraints
    #[arg(long, default_value = "false")]
    pub enable_tool_grammar: bool,

    /// QoS profile persistence. Without the flag: the profile is re-measured
    /// at every boot (no persistence). With the flag and no value: stored
    /// alongside the model weights. With a value (a directory or a file
    /// path): stored there.
    #[arg(long = "qos-profile", num_args = 0..=1, default_value = None, default_missing_value = "")]
    pub qos_profile_persist: Option<String>,
}

impl Args {
    /// Select and materialize files once, before spawning any workers.
    pub fn prepare_model_args(&mut self) -> Result<Option<crate::utils::downloader::ModelPaths>> {
        let paths = prepare_server_model(
            &mut self.model_id,
            &mut self.weight_path,
            &mut self.weight_file,
            &mut self.draft_model,
            self.agent,
            Request {
                engram: self.ngram.as_deref(),
                speculative: self.num_speculative_tokens.is_some_and(|n| n > 0),
                vision: self.mmproj.as_deref(),
                refresh: self.refresh_gguf,
                token: self.hf_token.clone(),
                token_path: self.hf_token_path.clone(),
                ..Default::default()
            },
        )?;
        self.ngram = None;
        Ok(paths)
    }

    pub fn normalize_model_args(&mut self) -> Result<()> {
        normalize_server_paths(
            &mut self.model_id,
            &mut self.weight_path,
            &mut self.weight_file,
            self.ngram.take().as_deref(),
        )
    }
}

/// Shared by the CLI and the Python server worker. Embedded engines never prompt.
pub(crate) fn prepare_server_model(
    model_id: &mut Option<String>,
    weight_path: &mut Option<String>,
    weight_file: &mut Option<String>,
    draft_model: &mut Option<String>,
    agent: bool,
    options: Request<'_>,
) -> Result<Option<crate::utils::downloader::ModelPaths>> {
    if model_id.is_some() && weight_path.is_some() {
        candle_core::bail!("Use either --m <model> or legacy --w <local_dir>, not both.");
    }
    let source = model_id
        .as_ref()
        .or(weight_path.as_ref())
        .or(weight_file.as_ref())
        .ok_or_else(|| candle_core::Error::msg("Supply --m <model> or --f <local.gguf>"))?;
    let single = model_id.is_none() && weight_path.is_none();
    if weight_path.is_some() && !Path::new(source).is_dir() {
        candle_core::bail!("Local directory not found: {source}");
    }
    if single && !Path::new(source).is_file() {
        candle_core::bail!("Local GGUF file not found: {source}");
    }
    let selected = Request {
        source,
        selector: if single { None } else { weight_file.as_deref() },
        draft: draft_model.as_deref(),
        interactive: true,
        native_loader: true,
        ..options
    }
    .resolve()
    .map_err(|e| candle_core::Error::Msg(format!("{e:#}")))?;
    let Some(selected) = selected else {
        normalize_server_paths(model_id, weight_path, weight_file, options.engram)?;
        return Ok(None);
    };
    #[cfg(unix)]
    if agent {
        crate::agent::control::GgufSelection {
            ngram_cache_mib: None,
            file: (!single && !Path::new(source).is_file()).then_some(selected.selector),
            engram: selected.engram.clone(),
            draft: selected.draft.clone(),
            vision: selected.paths.auxiliary_filenames.first().cloned(),
        }
        .remember();
    }
    if Path::new(source).exists() {
        *model_id = None;
    }
    *weight_file = Some(selected.primary.to_string_lossy().into_owned());
    *weight_path = selected
        .engram
        .filter(|_| selected.paths.deepseek_engram.is_some())
        .map(|p| p.to_string_lossy().into_owned());
    if let Some(path) = selected.draft {
        *draft_model = Some(path.to_string_lossy().into_owned());
    }
    Ok(Some(selected.paths))
}

fn normalize_server_paths(
    model_id: &mut Option<String>,
    weight_path: &mut Option<String>,
    weight_file: &mut Option<String>,
    ngram: Option<&str>,
) -> Result<()> {
    normalize_model_source(model_id, weight_path, weight_file)?;
    if let Some(dir) = ngram {
        let source = weight_file
            .as_ref()
            .or(weight_path.as_ref())
            .ok_or_else(|| {
                candle_core::Error::msg("--ngram requires a local GGUF file or directory with --m")
            })?;
        // Preserve the shard filename when it is a symlink.
        let path = std::path::absolute(source)?;
        let aux = std::path::absolute(dir)?;
        if model_id.is_some()
            || (aux.is_file() && !has_gguf_extension(&aux))
            || !crate::models::deepseek4::is_checkpoint(&aux)
            || (!has_gguf_extension(&path) && !crate::utils::contains_gguf(&path))
        {
            candle_core::bail!("Expected --m <GGUF backbone> --ngram <Engram directory or GGUF>.");
        }
        *weight_file = Some(path.to_string_lossy().into_owned());
        *weight_path = Some(aux.to_string_lossy().into_owned());
    }
    Ok(())
}

/// Keep local paths distinct from repository IDs in the API and agent catalog.
pub(crate) fn normalize_model_source(
    model_id: &mut Option<String>,
    weight_path: &mut Option<String>,
    weight_file: &mut Option<String>,
) -> Result<()> {
    let Some(model) = model_id.as_deref() else {
        return Ok(());
    };
    if weight_path.is_some() {
        candle_core::bail!("Use either --m <model> or legacy --w <local_dir>, not both.");
    }
    let path = Path::new(model);
    if !path.exists() {
        return Ok(());
    }
    if weight_file.is_some() && !path.is_dir() {
        candle_core::bail!("Use --f with a repository or directory, or --m <local.gguf> alone.");
    }
    if path.is_dir() || crate::utils::downloader::is_ferm_v51(path) {
        *weight_path = model_id.take();
    } else if path.is_file() && has_gguf_extension(path) {
        *weight_file = model_id.take();
    } else {
        candle_core::bail!(
            "--m local files must be GGUF or FERMV510. Use --m <local_dir> for safetensors models."
        );
    }
    Ok(())
}

fn has_gguf_extension(path: &Path) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .map(|ext| ext.eq_ignore_ascii_case("gguf"))
        .unwrap_or(false)
}

/// Result of executing tool calls via MCP
#[allow(dead_code)]
pub struct ToolExecutionResult {
    /// Messages to add for follow-up (assistant tool_calls + tool results)
    followup_messages: Vec<ChatMessage>,
    /// The tool calls that were executed
    tool_calls: Vec<crate::tools::ToolCall>,
}

/// Default timeout for individual tool calls (60 seconds)
const TOOL_CALL_TIMEOUT_SECS: u64 = 60;

/// Execute tool calls via MCP manager and return messages for follow-up generation
/// Each tool call has a timeout of TOOL_CALL_TIMEOUT_SECS seconds
pub async fn execute_mcp_tool_calls_async(
    tool_calls: Vec<crate::tools::ToolCall>,
    mcp_manager: std::sync::Arc<crate::mcp::McpClientManager>,
    base_messages: Vec<ChatMessage>,
) -> ToolExecutionResult {
    let mut followup_messages = base_messages.clone();
    followup_messages.push(ChatMessage::with_tool_calls(tool_calls.clone()));

    for call in &tool_calls {
        let args_str = call.function.arguments.as_deref().unwrap_or("{}");
        let args_value: serde_json::Value =
            serde_json::from_str(args_str).unwrap_or_else(|_| serde_json::json!({"raw": args_str}));
        let args_map = args_value
            .as_object()
            .cloned()
            .unwrap_or_default()
            .into_iter()
            .collect::<HashMap<String, serde_json::Value>>();

        let call_name = call.function.name.clone();
        let call_id = call.id.clone();
        let mcp_manager_clone = mcp_manager.clone();
        crate::log_info!(
            "Executing tool call: {} with args {:?}",
            call_name,
            args_map
        );

        let start = std::time::Instant::now();

        // Execute tool call with timeout using spawn_blocking
        let timeout_duration = std::time::Duration::from_secs(TOOL_CALL_TIMEOUT_SECS);
        let tool_result = match tokio::time::timeout(
            timeout_duration,
            tokio::task::spawn_blocking(move || mcp_manager_clone.call_tool(&call_name, args_map)),
        )
        .await
        {
            Ok(Ok(Ok(result))) => {
                // Success: spawn_blocking succeeded, call_tool succeeded
                let elapsed = start.elapsed();
                crate::log_info!(
                    "Tool '{}' completed in {:.2}s",
                    call.function.name,
                    elapsed.as_secs_f32()
                );
                let mut content = result
                    .content
                    .iter()
                    .filter_map(|c| match c {
                        crate::mcp::ToolContent::Text { text } => Some(text.clone()),
                        crate::mcp::ToolContent::Resource { text, .. } => text.clone(),
                        _ => None,
                    })
                    .collect::<Vec<_>>()
                    .join("\n");
                if content.trim().is_empty() {
                    content = "Tool executed successfully with no textual output.".to_string();
                }
                ChatMessage::tool_result(call_id, content)
            }
            Ok(Ok(Err(err))) => {
                // Tool execution failed
                let elapsed = start.elapsed();
                crate::log_error!(
                    "Tool '{}' failed after {:.2}s: {:?}",
                    call.function.name,
                    elapsed.as_secs_f32(),
                    err
                );
                ChatMessage::tool_result(
                    call_id,
                    format!("<tool_use_error>Tool execution failed: {err}</tool_use_error>"),
                )
            }
            Ok(Err(join_err)) => {
                // spawn_blocking panicked
                crate::log_error!(
                    "Tool '{}' task panicked: {:?}",
                    call.function.name,
                    join_err
                );
                ChatMessage::tool_result(
                    call_id,
                    format!("<tool_use_error>Tool execution panicked: {join_err}</tool_use_error>"),
                )
            }
            Err(_timeout_err) => {
                // Timeout occurred
                crate::log_error!(
                    "Tool '{}' timed out after {}s",
                    call.function.name,
                    TOOL_CALL_TIMEOUT_SECS
                );
                ChatMessage::tool_result(
                    call_id,
                    format!(
                        "<tool_use_error>Tool execution timed out after {}s</tool_use_error>",
                        TOOL_CALL_TIMEOUT_SECS
                    ),
                )
            }
        };
        followup_messages.push(tool_result);
    }

    ToolExecutionResult {
        followup_messages,
        tool_calls,
    }
}

pub fn convert_chat_message(
    msg: &ChatMessage,
    processor: &mut Option<Box<dyn ImageProcessTrait + Send>>,
    images_tensors: &mut Vec<(Tensor, Vec<(usize, usize)>)>,
) -> Result<Message> {
    let role = msg.role.clone();
    let mut prompt = String::new();
    let mut images = Vec::new();

    // Keep assistant tool-call turns structured so chat templates can render proper
    // function-calling transcripts (same as vLLM/OpenAI style history).
    if role == "assistant" {
        if let Some(tool_calls) = &msg.tool_calls {
            let mut content = String::new();
            if let Some(existing) = &msg.content {
                content = extract_text_content(existing);
            }
            let template_calls = tool_calls
                .iter()
                .map(to_template_tool_call)
                .collect::<Vec<_>>();
            return Ok(Message {
                role,
                content,
                num_images: 0,
                tool_calls: Some(template_calls),
                tool_call_id: None,
                reasoning_content: msg.reasoning_content.clone(),
            });
        }
    }

    // Handle tool result messages specially
    if role == "tool" {
        let content = msg
            .content
            .as_ref()
            .map(extract_text_content)
            .unwrap_or_default()
            .trim()
            .to_owned();
        return Ok(Message {
            role,
            content,
            num_images: 0,
            tool_calls: None,
            tool_call_id: msg.tool_call_id.clone(),
            reasoning_content: None,
        });
    }

    // Normal message handling
    if let Some(content) = &msg.content {
        match content {
            MessageContentType::PureText(text) => {
                prompt.push_str(text);
            }
            MessageContentType::Single(item) => {
                append_message_item(item, &mut prompt, &mut images)?;
                prompt.push(' '); // keep spacing readable
            }
            MessageContentType::Multi(items) => {
                for item in items {
                    append_message_item(item, &mut prompt, &mut images)?;
                    prompt.push(' '); // keep spacing readable
                }
            }
        }
    }

    if !images.is_empty() && processor.is_some() {
        if let Some(processor) = processor.as_mut() {
            let (images_tensor, image_sizes) = processor.process_inputs(&mut prompt, &images)?;
            images_tensors.push((images_tensor, image_sizes));
        }
    }

    let mut message = Message::new(role.clone(), prompt.trim().to_owned(), images.len());
    if role == "assistant" {
        message.reasoning_content = msg.reasoning_content.clone();
    }
    Ok(message)
}

fn extract_text_content(content: &MessageContentType) -> String {
    match content {
        MessageContentType::PureText(text) => text.clone(),
        MessageContentType::Single(item) => match item {
            MessageContent::Text { text } => text.clone(),
            _ => String::new(),
        },
        MessageContentType::Multi(items) => items
            .iter()
            .filter_map(|item| match item {
                MessageContent::Text { text } => Some(text.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join(" "),
    }
}

fn to_template_tool_call(call: &crate::tools::ToolCall) -> serde_json::Value {
    let args = parse_template_tool_arguments(call.function.arguments.as_deref());

    serde_json::json!({
        "id": call.id.clone(),
        "type": call.tool_type.clone(),
        "function": {
            "name": call.function.name.clone(),
            "arguments": args
        }
    })
}

fn parse_template_tool_arguments(arguments: Option<&str>) -> serde_json::Value {
    let Some(raw) = arguments.map(str::trim).filter(|s| !s.is_empty()) else {
        return serde_json::json!({});
    };

    match serde_json::from_str::<serde_json::Value>(raw).ok() {
        Some(serde_json::Value::Object(obj)) => serde_json::Value::Object(obj),
        // Some clients double-encode arguments as a JSON string. Handle that
        // shape so chat templates expecting a mapping still receive one.
        Some(serde_json::Value::String(inner)) => {
            match serde_json::from_str::<serde_json::Value>(inner.trim()).ok() {
                Some(serde_json::Value::Object(obj)) => serde_json::Value::Object(obj),
                _ => serde_json::json!({}),
            }
        }
        _ => serde_json::json!({}),
    }
}

fn append_message_item(
    item: &MessageContent,
    prompt: &mut String,
    images: &mut Vec<image::DynamicImage>,
) -> Result<()> {
    match item {
        MessageContent::Text { text } => {
            prompt.push_str(text);
        }
        MessageContent::ImageUrl { image_url } => {
            let url = image_url.url();
            let img = if url.starts_with("data:") {
                let img = load_image_from_base64(url)?;
                crate::log_info!("Chat image decoded: {} x {}", img.width(), img.height());
                img
            } else {
                let img = load_image_from_url(url)?;
                crate::log_info!("Chat image downloaded: {} x {}", img.width(), img.height());
                img
            };
            prompt.push_str(&IMAGE_PLACEHOLDER);
            images.push(img);
        }
        MessageContent::ImageBase64 { image_base64 } => {
            let img = load_image_from_base64(image_base64)?;
            crate::log_info!("Chat image decoded: {} x {}", img.width(), img.height());
            prompt.push_str(&IMAGE_PLACEHOLDER);
            images.push(img);
        }
    }
    Ok(())
}

pub fn build_messages_and_images(
    messages: &[ChatMessage],
    img_cfg: Option<&ImageProcessConfig>,
) -> Result<(Vec<Message>, Option<ImageData>)> {
    use crate::models::qwen3_vl::input::Qwen3VLImageProcessor;
    use crate::utils::config::ModelType;
    use crate::utils::image::ImageProcessor;

    let mut processor: Option<Box<dyn ImageProcessTrait + Send>> = if let Some(cfg) = img_cfg {
        if matches!(cfg.model_type, ModelType::Qwen3VL) {
            Some(Box::new(Qwen3VLImageProcessor::default(cfg)))
        } else {
            Some(Box::new(ImageProcessor::new(cfg)))
        }
    } else {
        None
    };

    let mut images: Vec<(Tensor, Vec<(usize, usize)>)> = vec![];

    let messages: Vec<Message> = messages
        .iter()
        .map(|m| convert_chat_message(m, &mut processor, &mut images))
        .collect::<Result<Vec<_>>>()?;

    let image_data = if !images.is_empty() && img_cfg.is_some() {
        let mut image_sizes = Vec::new();
        let mut image_tensors = Vec::new();
        for (t, s) in &images {
            image_tensors.push(t);
            image_sizes.extend(s);
        }
        let images_tensor = Tensor::cat(&image_tensors, 0)?;
        let (images_raw, images_shape) = get_tensor_raw_data(&images_tensor)?;
        crate::log_info!(
            "{} images detected in the chat message, combined image shape {:?}",
            images_shape[0],
            images_shape
        );
        let cfg = img_cfg.unwrap();
        let tokens_per_image = compute_tokens_per_image(cfg, &image_sizes);
        Some(ImageData {
            raw: images_raw,
            shape: images_shape,
            patches: image_sizes,
            image_idx: 0,
            image_token_offset: 0,
            tokens_per_image,
            image_token_id: cfg.image_token_id,
        })
    } else {
        None
    };

    Ok((messages, image_data))
}

/// Represents either a TCP socket address or a Unix socket path for the API server.
#[derive(Debug, Clone)]
pub enum ServerAddr {
    Tcp(SocketAddr),
    Unix(std::path::PathBuf),
}

pub fn validate_tcp_port(port: usize, source: &str) -> candle_core::Result<u16> {
    u16::try_from(port).map_err(|_| {
        candle_core::Error::Msg(format!("{source} must be between 0 and 65535, got {port}."))
    })
}

/// Convert raw `--server` and `--port` values into a `ServerAddr`.
pub fn resolve_server_addr(
    server: &str,
    port: Option<usize>,
    default_port: u16,
) -> candle_core::Result<ServerAddr> {
    let port_arg = port.map(|po| validate_tcp_port(po, "--port")).transpose()?;

    // Unix socket URIs → extract path
    if ["file://", "socket://", "unix://"]
        .iter()
        .any(|p| server.starts_with(*p))
    {
        if port_arg.is_some() {
            candle_core::bail!("--port can only be used with TCP --server bindings.");
        }
        let Ok(srv_url) = Url::parse(server) else {
            candle_core::bail!("Cannot parse --server socket path.");
        };
        return Ok(ServerAddr::Unix(std::path::PathBuf::from(srv_url.path())));
    }

    // Url::parse doesn't handle bare ip6 addresses
    let is_bare_ip6 =
        !server.contains('[') && server.matches(':').count() - server.matches("://").count() > 1;

    // bare ip6 cannot contain port
    let brc_ip = if !is_bare_ip6 {
        server.to_string()
    } else {
        let shr = Regex::new(r"^(?<s>(?:\w+://)?)(?<h>.*)$").unwrap();
        shr.replace(server, "$s[$h]").to_string()
    };

    let srv_addr_str = if brc_ip.is_empty() {
        "tcp://0.0.0.0".to_string()
    } else if brc_ip.contains("://") {
        brc_ip.to_string()
    } else {
        format!("tcp://{brc_ip}")
    };

    let Ok(srv_addr_url) = Url::parse(&srv_addr_str) else {
        candle_core::bail!("Cannot parse --server value as address.");
    };

    let Some(h) = srv_addr_url
        .host_str()
        .map(|s| s.trim_start_matches('[').trim_end_matches(']'))
    else {
        candle_core::bail!("No host in --server value.");
    };

    let p = srv_addr_url
        .port()
        .unwrap_or(port_arg.unwrap_or(default_port));

    if port_arg.is_some_and(|po| p != po) {
        candle_core::bail!(
            "--server host:{p} and --port {} are both given and don't agree.",
            port_arg.unwrap()
        );
    }

    // Resolve hostname to a socket address.
    let sock_addr = (h, p)
        .to_socket_addrs()
        .map_err(|e| candle_core::Error::Msg(format!("Failed to resolve '{h}': {e}")))?
        .next()
        .ok_or_else(|| candle_core::Error::Msg(format!("No addresses resolved for '{h}'")))?;

    Ok(ServerAddr::Tcp(sock_addr))
}

/// Check that the normal API server bind target is available before loading a model.
pub fn ensure_server_addr_available(addr: &ServerAddr) -> candle_core::Result<()> {
    match addr {
        ServerAddr::Tcp(sock_addr) => {
            std::net::TcpListener::bind(sock_addr).map_err(|e| {
                candle_core::Error::Msg(format!(
                    "Address {sock_addr} is already in use ({e}). Free the address or choose a different one with --server host:port."
                ))
            })?;
        }
        #[cfg(not(unix))]
        ServerAddr::Unix(path) => {
            candle_core::bail!(
                "Unix socket {} is not supported on this platform; use --server host:port.",
                path.display()
            );
        }
        #[cfg(unix)]
        ServerAddr::Unix(path) => {
            let listener = std::os::unix::net::UnixListener::bind(path).map_err(|e| {
                candle_core::Error::Msg(format!(
                    "Unix socket {} is not available ({e}). Free the path or choose a different one with --server unix:///path.",
                    path.display()
                ))
            })?;
            drop(listener);
            std::fs::remove_file(path).map_err(|e| {
                candle_core::Error::Msg(format!(
                    "Failed to clean up temporary Unix socket check at {} ({e}).",
                    path.display()
                ))
            })?;
        }
    }
    Ok(())
}

// The CLI keeps its adjacent-port convention. The desktop launcher can
// move either WebUI independently when a neighboring port is occupied.
pub(crate) struct WebPorts {
    pub chat: u16,
    pub agent: Option<u16>,
}

impl WebPorts {
    pub(crate) fn for_api(api: u16) -> Result<Self> {
        let explicit =
            desktop_chat_dir().and_then(|_| std::env::var("XINFER_DESKTOP_WEB_PORTS").ok());
        Self::resolve(api, explicit.as_deref())
    }

    fn resolve(api: u16, explicit: Option<&str>) -> Result<Self> {
        if let Some(ports) = explicit {
            let pair = ports
                .split_once(',')
                .and_then(|(a, b)| Some((a.parse::<u16>().ok()?, b.parse::<u16>().ok()?)));
            if let Some((chat, agent)) = pair {
                if chat != 0 && agent != 0 && chat != agent && chat != api && agent != api {
                    return Ok(Self {
                        chat,
                        agent: Some(agent),
                    });
                }
            }
            candle_core::bail!("Invalid desktop WebUI ports");
        }
        let chat = api.checked_add(1).ok_or_else(|| {
            candle_core::Error::Msg(
                "Cannot start UI server because API port 65535 has no following UI port."
                    .to_owned(),
            )
        })?;
        Ok(Self {
            chat,
            agent: api.checked_add(2),
        })
    }
}

/// Check API and optional UI bind targets before loading a model.
pub fn ensure_server_bindings_available(
    addr: &ServerAddr,
    with_ui_server: bool,
) -> candle_core::Result<()> {
    if with_ui_server {
        let ServerAddr::Tcp(sock_addr) = addr else {
            candle_core::bail!("--ui-server is not supported with Unix sockets.");
        };
        ensure_server_addr_available(addr)?;
        let ui_port = WebPorts::for_api(sock_addr.port())?.chat;
        let ui_addr = ServerAddr::Tcp(SocketAddr::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), ui_port));
        ensure_server_addr_available(&ui_addr)?;
    } else {
        ensure_server_addr_available(addr)?;
    }

    Ok(())
}

/// CLI preflight that preserves the historical immediate-exit behavior for occupied TCP ports.
pub fn ensure_server_bindings_or_exit(
    addr: &ServerAddr,
    with_ui_server: bool,
) -> candle_core::Result<()> {
    if with_ui_server && matches!(addr, ServerAddr::Unix(_)) {
        candle_core::bail!("--ui-server is not supported with Unix sockets.");
    }

    match addr {
        ServerAddr::Tcp(sock_addr) => {
            crate::utils::ensure_port_free(&sock_addr.to_string());
        }
        ServerAddr::Unix(_) => ensure_server_addr_available(addr)?,
    }

    if with_ui_server {
        let ServerAddr::Tcp(sock_addr) = addr else {
            candle_core::bail!("--ui-server is not supported with Unix sockets.");
        };
        let ui_port = WebPorts::for_api(sock_addr.port())?.chat;
        crate::utils::ensure_port_free(&format!("0.0.0.0:{ui_port}"));
    }

    Ok(())
}

fn ui_api_config_for_addr(sock_addr: SocketAddr) -> (Option<u16>, Option<String>) {
    if sock_addr.ip().is_unspecified() {
        (Some(sock_addr.port()), None)
    } else {
        (None, Some(format!("http://{sock_addr}/v1/")))
    }
}

pub(crate) fn desktop_chat_dir() -> Option<std::path::PathBuf> {
    std::env::var_os("XINFER_DESKTOP_CHAT_DIR").map(std::path::PathBuf::from)
}

pub(crate) static DESKTOP_API_KEY: std::sync::OnceLock<String> = std::sync::OnceLock::new();

// The bundled Agent and Chat use loopback. Check the TCP peer, never
// forwarded headers, before granting that exception on a LAN launch.
async fn desktop_auth(
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    req: axum::extract::Request,
    next: axum::middleware::Next,
) -> axum::response::Response {
    if peer.ip().is_loopback()
        || DESKTOP_API_KEY
            .get()
            .is_some_and(|key| crate::agent::authorized(req.headers(), key))
    {
        return next.run(req).await;
    }
    (
        StatusCode::UNAUTHORIZED,
        [(http::header::WWW_AUTHENTICATE, "Bearer")],
    )
        .into_response()
}

/// Start the API server.
///
/// `addr` determines how the server listens:
///   - `ServerAddr::Tcp(sock_addr)`  → TCP at `sock_addr`
///   - `ServerAddr::Unix(path)`      → Unix socket at `path`
///
/// When `--pd-server` is active the address is ignored (binds `0.0.0.0:0` instead).
pub async fn run_server(
    engine: Arc<RwLock<LLMEngine>>,
    econfig: EngineConfig,
    addr: ServerAddr,
    with_ui_server: bool,
) -> Result<()> {
    use axum::extract::DefaultBodyLimit;
    let (has_vision, model_name, resolved_max_model_len) = {
        let e = engine.read();
        e.get_model_info()
    };
    let has_vision = Arc::new(has_vision);
    let exposed_model_id = resolve_engine_model_id(&econfig).unwrap_or_else(|| model_name.clone());
    let exposed_max_model_len = resolved_max_model_len;
    let catalog_engine = econfig.lora.enabled().then(|| engine.clone());
    let admin_enabled = econfig.lora.admin_dir.is_some();

    let is_pd_server = if let Some(cfg) = &econfig.pd_config {
        matches!(cfg.role, PdRole::Server)
    } else {
        false
    };

    let mcp_manager_config = if let Some(path) = &econfig.mcp_config {
        match crate::mcp::manager::McpManagerConfig::from_file(path) {
            Ok(cfg) => Some(cfg),
            Err(err) => {
                crate::log_error!("Failed to load MCP config file: {:?}", err);
                None
            }
        }
    } else if let Some(command) = econfig.mcp_command.clone() {
        Some(crate::mcp::manager::McpManagerConfig::from_single(
            crate::mcp::manager::McpToolConfig::new(
                command,
                econfig.mcp_args.clone().unwrap_or_default(),
            ),
        ))
    } else {
        None
    };

    let mcp_manager = if let Some(cfg) = mcp_manager_config {
        match crate::mcp::McpClientManager::new(cfg) {
            Ok(manager) => Some(Arc::new(manager)),
            Err(err) => {
                crate::log_error!("Failed to start MCP client manager: {:?}", err);
                None
            }
        }
    } else {
        None
    };

    let telemetry = engine.read().telemetry.clone();
    let server_data = ServerData {
        engine,
        econfig,
        mcp_manager,
    };

    let desktop_chat = desktop_chat_dir().filter(|_| with_ui_server);
    let mut desktop_lan = None;
    let cors = CorsLayer::new().allow_methods(Any).allow_headers(Any);
    let cors = match (&addr, &desktop_chat) {
        (ServerAddr::Tcp(api), Some(_)) => {
            let port = WebPorts::for_api(api.port())?.chat;
            let mut origins =
                vec![http::HeaderValue::from_str(&format!("http://127.0.0.1:{port}")).unwrap()];
            if !api.ip().is_loopback() {
                let ip = std::env::var("XINFER_DESKTOP_LAN")
                    .ok()
                    .and_then(|host| host.parse::<Ipv4Addr>().ok());
                let Some(ip) = ip.filter(|ip| !ip.is_loopback() && !ip.is_unspecified()) else {
                    candle_core::bail!("Missing desktop LAN address");
                };
                if DESKTOP_API_KEY.get().is_none() {
                    candle_core::bail!("Missing desktop LAN key");
                }
                desktop_lan = Some(ip);
                origins.push(http::HeaderValue::from_str(&format!("http://{ip}:{port}")).unwrap());
            }
            // A wildcard does not authorize the browser's Authorization header.
            cors.allow_origin(origins)
                .allow_headers([http::header::AUTHORIZATION, http::header::CONTENT_TYPE])
        }
        _ => cors.allow_origin(Any),
    };

    let app = Router::new()
        .route(
            "/v1/models",
            get(move || {
                let lora_adapter_names: Vec<_> = catalog_engine
                    .as_ref()
                    .map(|engine| {
                        engine
                            .read()
                            .econfig
                            .lora
                            .adapters
                            .iter()
                            .map(|(name, _)| name.clone())
                            .collect()
                    })
                    .unwrap_or_default();
                async move {
                    let m = if *has_vision {
                        vec!["text", "image"]
                    } else {
                        vec!["text", "embedding"]
                    };
                    let created = std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .unwrap()
                        .as_millis() as i64;
                    let mut data = vec![json!({
                        "id": exposed_model_id,
                        "object": "model",
                        "created": created,
                        "owned_by": "xinfer",
                        "permission": [],
                        "modalities": m,
                        "max_model_len": exposed_max_model_len,
                    })];
                    for adapter_name in &lora_adapter_names {
                        data.push(json!({
                            "id": format!("{exposed_model_id}:{adapter_name}"),
                            "object": "model",
                            "created": created,
                            "owned_by": "xinfer",
                            "permission": [],
                            "modalities": ["text"],
                            "max_model_len": exposed_max_model_len,
                            "parent": exposed_model_id,
                        }));
                    }
                    Json(json!({
                        "object": "list",
                        "data": data
                    }))
                }
            }),
        )
        .route("/v1/chat/completions", post(server::chat_completion))
        .route("/v1/grammar", post(server::grammar_completion))
        .route("/v1/messages", post(claude_server::messages))
        .route(
            "/v1/messages/count_tokens",
            post(claude_server::count_tokens),
        )
        .route("/v1/embeddings", post(server::create_embeddings))
        .route("/v1/usage", get(server::get_usage));
    let app = if server_data.econfig.lora.enabled() {
        app.route("/v1/lora", get(server::list_lora_adapters))
    } else {
        app
    };
    let app = if admin_enabled {
        app.route("/v1/lora/load", post(server::load_lora_adapter))
            .route("/v1/lora/unload", post(server::unload_lora_adapter))
    } else {
        app
    };
    let app = app
        .route("/tokenize", post(server::tokenize))
        .route("/detokenize", post(server::detokenize))
        .route(
            "/metrics",
            get(|state: State<Arc<ServerData>>| async move {
                let lines = {
                    let engine = state.engine.read();
                    let scheduler = &engine.scheduler;
                    let policy = scheduler.policy();
                    let profile = policy.profile();
                    let metrics_snapshot: Vec<SeqStats> =
                        engine.metrics.history().iter().cloned().collect();
                    let bm_total = scheduler.block_manager.get_num_total_blocks();
                    let bm_free = scheduler.block_manager.get_num_free_blocks();
                    let running = scheduler.num_running();
                    let mut lines = vec![
                        format!("# HELP xinfer_qos_active Whether the QoS controller is active"),
                        format!("# TYPE xinfer_qos_active gauge"),
                        format!("xinfer_qos_active {}", if policy.active() { 1 } else { 0 }),
                        format!("# HELP xinfer_qos_suppress Current prefill suppression level [0,1]"),
                        format!("# TYPE xinfer_qos_suppress gauge"),
                        format!("xinfer_qos_suppress {}", policy.suppress()),
                        format!("# HELP xinfer_qos_itl_ms Current ITL EMA (ms)"),
                        format!("# TYPE xinfer_qos_itl_ms gauge"),
                        format!("xinfer_qos_itl_ms {}", policy.itl_ms()),
                        format!("# HELP xinfer_qos_slo_ms The ITL SLO target (ms)"),
                        format!("# TYPE xinfer_qos_slo_ms gauge"),
                        format!("xinfer_qos_slo_ms {}", policy.slo_ms()),
                        format!("# HELP xinfer_qos_calibrated Whether the profile is calibrated"),
                        format!("# TYPE xinfer_qos_calibrated gauge"),
                        format!("xinfer_qos_calibrated {}", if policy.calibrated() { 1 } else { 0 }),
                        format!("# HELP xinfer_qos_prefill_peak_tps Measured peak prefill throughput"),
                        format!("# TYPE xinfer_qos_prefill_peak_tps gauge"),
                        format!("xinfer_qos_prefill_peak_tps {}", profile.prefill_peak_tps),
                        format!("# HELP xinfer_qos_max_concurrent_prefill The largest served concurrent prefill step (tokens)"),
                        format!("# TYPE xinfer_qos_max_concurrent_prefill gauge"),
                        format!("xinfer_qos_max_concurrent_prefill {}", profile.max_concurrent_prefill),
                    ];
                    for (ctx, chunk, tps) in &profile.prefill_by_ctx {
                        lines.push(format!("# HELP xinfer_qos_prefill_chunk The measured optimal prefill chunk for the context class"));
                        lines.push(format!("# TYPE xinfer_qos_prefill_chunk gauge"));
                        lines.push(format!("xinfer_qos_prefill_chunk{{ctx=\"{ctx}\"}} {chunk}"));
                        lines.push(format!("# HELP xinfer_qos_prefill_tps The measured prefill throughput for the context class"));
                        lines.push(format!("# TYPE xinfer_qos_prefill_tps gauge"));
                        lines.push(format!("xinfer_qos_prefill_tps{{ctx=\"{ctx}\"}} {tps}"));
                    }
                    for (ctx, tps) in &profile.decode_solo_by_ctx {
                        lines.push(format!("# HELP xinfer_qos_decode_solo_tps Measured solo decode throughput per context class"));
                        lines.push(format!("# TYPE xinfer_qos_decode_solo_tps gauge"));
                        lines.push(format!("xinfer_qos_decode_solo_tps{{ctx=\"{ctx}\"}} {tps}"));
                    }
                    for (n, tps) in &profile.decode_batch_by_n {
                        lines.push(format!("# HELP xinfer_qos_decode_batch_tps Measured batch decode throughput per concurrency"));
                        lines.push(format!("# TYPE xinfer_qos_decode_batch_tps gauge"));
                        lines.push(format!("xinfer_qos_decode_batch_tps{{n=\"{n}\"}} {tps}"));
                    }
                    for (i, s) in metrics_snapshot.iter().enumerate() {
                        let idx = i;
                        lines.push(format!("# HELP xinfer_seq_prompt_tokens_total Total prompt tokens per completed sequence"));
                        lines.push(format!("# TYPE xinfer_seq_prompt_tokens_total gauge"));
                        lines.push(format!("xinfer_seq_prompt_tokens_total{{idx=\"{idx}\"}} {}", s.prompt_tokens_total));
                        lines.push(format!("# HELP xinfer_seq_prompt_tokens_cached Prefix-cache hits per completed sequence"));
                        lines.push(format!("# TYPE xinfer_seq_prompt_tokens_cached gauge"));
                        lines.push(format!("xinfer_seq_prompt_tokens_cached{{idx=\"{idx}\"}} {}", s.prompt_tokens_cached));
                        lines.push(format!("# HELP xinfer_seq_prompt_tps_actual Raw prefill compute rate per completed sequence"));
                        lines.push(format!("# TYPE xinfer_seq_prompt_tps_actual gauge"));
                        lines.push(format!("xinfer_seq_prompt_tps_actual{{idx=\"{idx}\"}} {}", s.prompt_tps_actual));
                        lines.push(format!("# HELP xinfer_seq_prompt_tps_synthetic Capacity-planning prefill rate (incl. cache) per completed sequence"));
                        lines.push(format!("# TYPE xinfer_seq_prompt_tps_synthetic gauge"));
                        lines.push(format!("xinfer_seq_prompt_tps_synthetic{{idx=\"{idx}\"}} {}", s.prompt_tps_synthetic));
                        lines.push(format!("# HELP xinfer_seq_decode_tps Decode throughput per completed sequence"));
                        lines.push(format!("# TYPE xinfer_seq_decode_tps gauge"));
                        lines.push(format!("xinfer_seq_decode_tps{{idx=\"{idx}\"}} {}", s.decode_tps));
                        // PD stats (conditional: only when the sequence was served via PD).
                        if let Some(pd) = &s.pd_stats {
                            lines.push(format!("# HELP xinfer_pd_served PD serving mode (0=NotPd, 1=Transferred, 2=ServedLocal)"));
                            lines.push(format!("# TYPE xinfer_pd_served gauge"));
                            let mode = match pd.served {
                                PdServed::NotPd => 0,
                                PdServed::Transferred => 1,
                                PdServed::ServedLocal => 2,
                            };
                            lines.push(format!("xinfer_pd_served{{idx=\"{idx}\"}} {mode}"));
                            lines.push(format!("# HELP xinfer_pd_local_cached_tokens Tokens held by the D's own prefix cache"));
                            lines.push(format!("# TYPE xinfer_pd_local_cached_tokens gauge"));
                            lines.push(format!("xinfer_pd_local_cached_tokens{{idx=\"{idx}\"}} {}", pd.local_cached_tokens));
                            lines.push(format!("# HELP xinfer_pd_prefiller_idx The prefiller index that served this sequence"));
                            lines.push(format!("# TYPE xinfer_pd_prefiller_idx gauge"));
                            lines.push(format!("xinfer_pd_prefiller_idx{{idx=\"{idx}\"}} {}", pd.prefiller_idx.unwrap_or(0)));
                            lines.push(format!("# HELP xinfer_pd_route_reason Why this prefiller was chosen"));
                            lines.push(format!("# TYPE xinfer_pd_route_reason gauge"));
                            lines.push(format!("xinfer_pd_route_reason{{idx=\"{idx}\",reason=\"{}\"}} 1", pd.route_reason));
                            lines.push(format!("# HELP xinfer_pd_dispatch_ms D-side dispatch wall (ms)"));
                            lines.push(format!("# TYPE xinfer_pd_dispatch_ms gauge"));
                            lines.push(format!("xinfer_pd_dispatch_ms{{idx=\"{idx}\"}} {}", pd.dispatch_ms));
                            lines.push(format!("# HELP xinfer_pd_prefill_ms P-side prefill wall (ms)"));
                            lines.push(format!("# TYPE xinfer_pd_prefill_ms gauge"));
                            lines.push(format!("xinfer_pd_prefill_ms{{idx=\"{idx}\"}} {}", pd.prefill_ms));
                            lines.push(format!("# HELP xinfer_pd_transfer_ms D-side transfer wall (ms)"));
                            lines.push(format!("# TYPE xinfer_pd_transfer_ms gauge"));
                            lines.push(format!("xinfer_pd_transfer_ms{{idx=\"{idx}\"}} {}", pd.transfer_ms));
                            lines.push(format!("# HELP xinfer_pd_kv_bytes KV bytes moved P→D"));
                            lines.push(format!("# TYPE xinfer_pd_kv_bytes gauge"));
                            lines.push(format!("xinfer_pd_kv_bytes{{idx=\"{idx}\"}} {}", pd.kv_bytes));
                            lines.push(format!("# HELP xinfer_pd_gdn_bytes GDN bytes moved P→D"));
                            lines.push(format!("# TYPE xinfer_pd_gdn_bytes gauge"));
                            lines.push(format!("xinfer_pd_gdn_bytes{{idx=\"{idx}\"}} {}", pd.gdn_bytes));
                        }
                    }
                    lines.push(format!("# HELP xinfer_kv_pool_total_blocks Total KV cache blocks allocated at boot"));
                    lines.push(format!("# TYPE xinfer_kv_pool_total_blocks gauge"));
                    lines.push(format!("xinfer_kv_pool_total_blocks {bm_total}"));
                    lines.push(format!("# HELP xinfer_kv_pool_free_blocks Currently free KV cache blocks"));
                    lines.push(format!("# TYPE xinfer_kv_pool_free_blocks gauge"));
                    lines.push(format!("xinfer_kv_pool_free_blocks {bm_free}"));
                    lines.push(format!("# HELP xinfer_kv_pool_used_blocks Currently used KV cache blocks"));
                    lines.push(format!("# TYPE xinfer_kv_pool_used_blocks gauge"));
                    lines.push(format!("xinfer_kv_pool_used_blocks {}", bm_total.saturating_sub(bm_free)));
                    lines.push(format!("# HELP xinfer_active_sequences Currently running sequences"));
                    lines.push(format!("# TYPE xinfer_active_sequences gauge"));
                    lines.push(format!("xinfer_active_sequences {running}"));
                    lines
                };
                (
                    StatusCode::OK,
                    [(axum::http::header::CONTENT_TYPE, "text/plain; version=0.0.4; charset=utf-8")],
                    lines.join("\n") + "\n",
                )
            }),
        )
        .layer(DefaultBodyLimit::max(100 * 1024 * 1024)) // 100MB body size limit
        .with_state(Arc::new(server_data));

    let app = if desktop_lan.is_some() {
        app.layer(axum::middleware::from_fn(desktop_auth))
    } else {
        app
    };
    // Keep browser preflight outside authentication.
    let app = app.layer(cors);

    let app = if let Some(telemetry) = telemetry {
        app.layer(axum::middleware::from_fn_with_state(
            telemetry,
            crate::agent::metrics::observe_api,
        ))
    } else {
        app
    };

    // ── PD server ───────────────────────────────────────────────────────
    if is_pd_server {
        crate::log_warn!("🚀 PD server started, waiting for prefill request(s)...",);
        let listener = tokio::net::TcpListener::bind("0.0.0.0:0").await?;
        if let Err(e) = axum::serve(listener, app).await {
            eprintln!("API server error: {e:?}");
        }
        return Ok(());
    }

    // ── Normal server: bind the appropriate listener ────────────────────
    let mut tasks = Vec::new();

    match addr {
        ServerAddr::Tcp(sock_addr) => {
            let listener = tokio::net::TcpListener::bind(sock_addr).await?;

            // Display
            let display_url = format!("http://{}/v1/", sock_addr);
            if sock_addr.ip().is_unspecified() {
                // local_ip returns one address but the machine may have multiple.
                let example_ip = if sock_addr.is_ipv4() {
                    local_ip().unwrap_or(IpAddr::V4(Ipv4Addr::LOCALHOST))
                } else {
                    local_ipv6().unwrap_or(IpAddr::V6(Ipv6Addr::LOCALHOST))
                };
                let example_sock = SocketAddr::new(example_ip, sock_addr.port());
                let example_url = format!("http://{example_sock}/v1/");
                println!(
                    "{}",
                    format!("🧠 API server running at:\n   -  {display_url} (Bind Address) \n   -  {example_url}")
                        .cyan()
                );
            } else {
                println!(
                    "{}",
                    format!("🧠 API server running at:\n   -  {display_url} (Bind Address)").cyan()
                );
            }

            tasks.push(tokio::spawn(async move {
                if let Err(e) = axum::serve(
                    listener,
                    app.into_make_service_with_connect_info::<SocketAddr>(),
                )
                .await
                {
                    eprintln!("API server error: {e:?}");
                }
            }));

            if with_ui_server {
                let ui_port = WebPorts::for_api(sock_addr.port())?.chat;
                let (api_port, api_url) = ui_api_config_for_addr(sock_addr);
                // Serve the bundled dist on the same interface as the API.
                // A remote browser supplies its own key in Chat settings.
                if let Some(dir) = desktop_chat {
                    let listener = tokio::net::TcpListener::bind((sock_addr.ip(), ui_port))
                        .await
                        .map_err(candle_core::Error::wrap)?;
                    let chat = Router::new()
                        .route(
                            "/app-config.json",
                            get(
                                move |ConnectInfo(peer): ConnectInfo<SocketAddr>| async move {
                                    let host = if peer.ip().is_loopback() {
                                        Ipv4Addr::LOCALHOST
                                    } else {
                                        desktop_lan.unwrap_or(Ipv4Addr::LOCALHOST)
                                    };
                                    let url = format!("http://{host}:{}/v1/", sock_addr.port());
                                    Json(json!({"serverUrl": url, "apiKey": ""}))
                                },
                            ),
                        )
                        .fallback_service(tower_http::services::ServeDir::new(dir));
                    tasks.push(tokio::spawn(async move {
                        if let Err(e) = axum::serve(
                            listener,
                            chat.into_make_service_with_connect_info::<SocketAddr>(),
                        )
                        .await
                        {
                            eprintln!("Desktop chat server error: {e}");
                        }
                    }));
                } else {
                    tasks.push(tokio::spawn(async move {
                        match api_url {
                            Some(api_url) => {
                                start_ui_server(ui_port, None, Some(api_url), None).await
                            }
                            None => start_ui_server(ui_port, api_port, None, None).await,
                        }
                        .unwrap();
                    }));
                }
            }
        }
        #[cfg(not(unix))]
        ServerAddr::Unix(path) => {
            candle_core::bail!(
                "Unix socket {} is not supported on this platform; use --server host:port.",
                path.display()
            );
        }
        #[cfg(unix)]
        ServerAddr::Unix(path) => {
            if with_ui_server {
                candle_core::bail!("--ui-server is not supported with Unix sockets.");
            }
            let listener = tokio::net::UnixListener::bind(&path)?;

            println!(
                "{}",
                format!("🧠 API server running at: http+unix://{}", path.display()).cyan()
            );

            tasks.push(tokio::spawn(async move {
                if let Err(e) = axum::serve(listener, app).await {
                    eprintln!("API server error: {e:?}");
                }
            }));
        }
    }

    println!(
        "{}",
        format!("📡 Supported endpoints (OpenAI/Claude):").yellow()
    );
    println!("{}", format!("   - POST /v1/chat/completions").yellow());
    println!("{}", format!("   - POST /v1/messages").yellow());
    println!(
        "{}",
        format!("   - POST /v1/messages/count_tokens").yellow()
    );
    println!("{}", format!("   - POST /v1/embeddings").yellow());
    println!("{}", format!("   - GET  /v1/models").yellow());
    println!("{}", format!("   - GET  /v1/usage").yellow());
    println!("{}", format!("   - POST /tokenize").yellow());
    println!("{}", format!("   - POST /detokenize").yellow());
    println!("");
    println!(
        "🛑 {}",
        format!("EXIT: Ctrl+C to quit. If unresponsive: Ctrl+P → Ctrl+Q (last resort).")
            .bold()
            .red()
    );
    println!("");

    futures::future::try_join_all(tasks)
        .await
        .map_err(candle_core::Error::wrap)?;

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::utils::config::ReasoningEffort;
    use clap::Parser;

    fn temp_test_path(name: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!("xinfer-args-{}-{name}", std::process::id()))
    }

    #[test]
    fn normalize_model_args_pairs_gguf_with_original_directory() {
        let dir = temp_test_path("ngram");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), r#"{"model_type":"deepseek_v41"}"#).unwrap();
        let shard = dir.join("model.gguf");
        std::fs::write(&shard, b"").unwrap();
        for source in [&dir, &shard] {
            let mut args = Args::try_parse_from([
                "xinfer",
                "--m",
                source.to_str().unwrap(),
                "--ngram",
                dir.to_str().unwrap(),
                "--ngram-cache-mib",
                "4096",
            ])
            .unwrap();
            assert_eq!(args.ngram_cache_mib, Some(4096));
            args.normalize_model_args().unwrap();
            assert!(args.model_id.is_none());
            assert_eq!(args.weight_path.as_deref(), dir.to_str());
            assert_eq!(args.weight_file.as_deref(), source.to_str());
        }
        let engram = dir.join("Engram-IQ4_NL.gguf");
        std::fs::write(&engram, b"").unwrap();
        let mut args = Args::try_parse_from([
            "xinfer",
            "--m",
            shard.to_str().unwrap(),
            "--ngram",
            engram.to_str().unwrap(),
            "--draft-model",
            "dspark.gguf",
            "--num-speculative-tokens",
            "5",
        ])
        .unwrap();
        args.normalize_model_args().unwrap();
        assert_eq!(args.weight_path.as_deref(), engram.to_str());
        assert_eq!(args.weight_file.as_deref(), shard.to_str());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn normalize_model_args_maps_local_dir_from_m_to_weight_path() {
        let dir = temp_test_path("local-dir");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let mut args = Args::try_parse_from(["xinfer", "--m", dir.to_str().unwrap()]).unwrap();
        args.normalize_model_args().unwrap();

        assert_eq!(args.model_id, None);
        assert_eq!(args.weight_path.as_deref(), dir.to_str());
        assert_eq!(args.weight_file, None);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn normalize_model_args_maps_local_gguf_from_m_to_weight_file() {
        let file = temp_test_path("model.gguf");
        let _ = std::fs::remove_file(&file);
        std::fs::write(&file, b"").unwrap();

        let mut args = Args::try_parse_from(["xinfer", "--m", file.to_str().unwrap()]).unwrap();
        args.normalize_model_args().unwrap();

        assert_eq!(args.model_id, None);
        assert_eq!(args.weight_path, None);
        assert_eq!(args.weight_file.as_deref(), file.to_str());

        let _ = std::fs::remove_file(&file);
    }

    #[test]
    fn normalize_model_args_keeps_remote_gguf_repo_and_file() {
        let mut args = Args::try_parse_from([
            "xinfer",
            "--m",
            "unsloth/Qwen3-0.6B-GGUF",
            "--f",
            "Qwen3-0.6B-Q4_K_M.gguf",
        ])
        .unwrap();

        args.normalize_model_args().unwrap();

        assert_eq!(args.model_id.as_deref(), Some("unsloth/Qwen3-0.6B-GGUF"));
        assert_eq!(args.weight_path, None);
        assert_eq!(args.weight_file.as_deref(), Some("Qwen3-0.6B-Q4_K_M.gguf"));
    }

    #[test]
    fn port_accepts_p_alias() {
        let args =
            Args::try_parse_from(["xinfer", "--m", "Qwen/Qwen3-0.6B", "--p", "9000"]).unwrap();

        assert_eq!(args.port, Some(9000));
    }

    #[test]
    fn build_messages_without_images() {
        let messages = vec![ChatMessage {
            role: "user".to_string(),
            content: Some(MessageContentType::PureText("hello world".to_string())),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        }];

        let (converted, images) = build_messages_and_images(&messages, None).unwrap();

        assert!(images.is_none());
        assert_eq!(converted.len(), 1);
        assert_eq!(converted[0].role, "user");
        assert_eq!(converted[0].content, "hello world");
        assert_eq!(converted[0].num_images, 0);
    }

    #[test]
    fn test_chat_message_helpers() {
        let text_msg = ChatMessage::text("user", "Hello!");
        assert_eq!(text_msg.role, "user");
        assert!(text_msg.content.is_some());

        let tool_result = ChatMessage::tool_result("call_123", r#"{"result": 42}"#);
        assert_eq!(tool_result.role, "tool");
        assert_eq!(tool_result.tool_call_id, Some("call_123".to_string()));
    }

    #[test]
    fn preserves_assistant_tool_calls_in_template_message() {
        let tool_call =
            crate::tools::new_tool_call("call_1", "Read", r#"{"file_path":"ReadMe.md"}"#);
        let msg = ChatMessage {
            role: "assistant".to_string(),
            content: None,
            tool_calls: Some(vec![tool_call]),
            tool_call_id: None,
            reasoning_content: None,
        };
        let mut processor = None;
        let mut images = Vec::new();
        let converted = convert_chat_message(&msg, &mut processor, &mut images).unwrap();

        assert_eq!(converted.role, "assistant");
        assert_eq!(converted.content, "");
        assert!(converted.tool_calls.is_some());
        let calls = converted.tool_calls.unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0]["function"]["name"], "Read");
        assert!(calls[0]["function"]["arguments"].is_object());
        assert_eq!(calls[0]["function"]["arguments"]["file_path"], "ReadMe.md");
    }

    #[test]
    fn preserves_tool_result_metadata_in_template_message() {
        let msg = ChatMessage::tool_result("call_1", "{\"ok\":true}");
        let mut processor = None;
        let mut images = Vec::new();
        let converted = convert_chat_message(&msg, &mut processor, &mut images).unwrap();

        assert_eq!(converted.role, "tool");
        assert_eq!(converted.content, "{\"ok\":true}");
        assert_eq!(converted.tool_call_id, Some("call_1".to_string()));
    }

    #[test]
    fn test_tokenize_request_text_parsing() {
        let json = r#"{"prompt": "Hello, world!"}"#;
        let request: TokenizeRequest = serde_json::from_str(json).unwrap();
        match request.input {
            TokenizeInput::Text { prompt } => assert_eq!(prompt, "Hello, world!"),
            _ => panic!("Expected TokenizeInput::Text"),
        }
    }

    #[test]
    fn test_tokenize_request_messages_parsing() {
        let json = r#"{"messages": [{"role": "user", "content": "Hello"}]}"#;
        let request: TokenizeRequest = serde_json::from_str(json).unwrap();
        match request.input {
            TokenizeInput::Messages { messages } => {
                assert_eq!(messages.len(), 1);
                assert_eq!(messages[0].role, "user");
            }
            _ => panic!("Expected TokenizeInput::Messages"),
        }
    }

    #[test]
    fn test_tokenize_request_with_options() {
        let json = r#"{"prompt": "test", "add_special_tokens": false}"#;
        let request: TokenizeRequest = serde_json::from_str(json).unwrap();
        assert_eq!(request.add_special_tokens, Some(false));
    }

    #[test]
    fn test_detokenize_request_parsing() {
        let json = r#"{"tokens": [1, 2, 3, 4]}"#;
        let request: DetokenizeRequest = serde_json::from_str(json).unwrap();
        assert_eq!(request.tokens, vec![1, 2, 3, 4]);
    }

    #[test]
    fn test_detokenize_request_with_options() {
        let json = r#"{"tokens": [1, 2], "skip_special_tokens": false}"#;
        let request: DetokenizeRequest = serde_json::from_str(json).unwrap();
        assert_eq!(request.skip_special_tokens, Some(false));
    }

    #[test]
    fn test_tokenize_response_serialization() {
        let response = TokenizeResponse {
            tokens: vec![1, 2, 3],
            count: 3,
            max_model_len: Some(4096),
        };
        let json = serde_json::to_string(&response).unwrap();
        assert!(json.contains("\"count\":3"));
        assert!(json.contains("\"tokens\":[1,2,3]"));
    }

    #[test]
    fn test_detokenize_response_serialization() {
        let response = DetokenizeResponse {
            prompt: "Hello, world!".to_string(),
        };
        let json = serde_json::to_string(&response).unwrap();
        assert!(json.contains("\"prompt\":\"Hello, world!\""));
    }

    #[test]
    fn test_chat_completion_tool_choice_required_parsing() {
        let json = r#"{"messages": [{"role":"user","content":"hi"}], "tool_choice": "required"}"#;
        let request: ChatCompletionRequest = serde_json::from_str(json).unwrap();
        assert!(matches!(
            request.tool_choice,
            Some(crate::tools::ToolChoice::Mode(
                crate::tools::ToolChoiceMode::Required
            ))
        ));
    }

    #[test]
    fn test_chat_completion_stop_parsing() {
        let json = r#"{"messages":[{"role":"user","content":"hi"}],"stop":["END"]}"#;
        let request: ChatCompletionRequest = serde_json::from_str(json).unwrap();
        assert_eq!(request.stop, Some(vec!["END".to_string()]));
    }

    #[test]
    fn test_chat_completion_stop_string_parsing() {
        let json = r#"{"messages":[{"role":"user","content":"hi"}],"stop":"END"}"#;
        let request: ChatCompletionRequest = serde_json::from_str(json).unwrap();
        assert_eq!(request.stop, Some(vec!["END".to_string()]));
    }

    #[test]
    fn test_chat_completion_stream_options_parsing() {
        let json = r#"{
            "messages":[{"role":"user","content":"hi"}],
            "stream":true,
            "stream_options":{"include_usage":true}
        }"#;
        let request: ChatCompletionRequest = serde_json::from_str(json).unwrap();
        assert_eq!(request.stream, Some(true));
        assert_eq!(
            request.stream_options.map(|options| options.include_usage),
            Some(true)
        );
    }

    #[test]
    fn test_chat_completion_reasoning_effort_xhigh_parsing() {
        let json = r#"{
            "messages":[{"role":"user","content":"hi"}],
            "reasoning_effort":"xhigh"
        }"#;
        let request: ChatCompletionRequest = serde_json::from_str(json).unwrap();
        assert_eq!(request.reasoning_effort.as_deref(), Some("xhigh"));
    }

    #[test]
    #[cfg(not(feature = "python"))]
    fn test_normalize_reasoning_controls_enables_thinking() {
        let mut params = SamplingParams::new_with_max_tokens(32);
        params.thinking = Some(false);
        params.reasoning_effort = Some(ReasoningEffort::Low);
        let guidance_tokens = GuidanceTokens {
            bos_token_ids: Vec::new(),
            eos_token_ids: vec![2],
            reasoning_start_ids: vec![101],
            reasoning_end_ids: vec![102],
            tool_call_start_ids: Vec::new(),
            tool_call_end_ids: Vec::new(),
            add_bos_token: false,
        };

        normalize_reasoning_controls(&mut params, &guidance_tokens);

        assert_eq!(params.thinking, Some(true));
        assert_eq!(params.reasoning_effort, Some(ReasoningEffort::Low));
    }

    #[test]
    #[cfg(not(feature = "python"))]
    fn test_normalize_reasoning_controls_disables_unsupported_reasoning() {
        let mut params = SamplingParams::new_with_max_tokens(32);
        params.thinking = Some(false);
        params.reasoning_effort = Some(ReasoningEffort::High);
        let guidance_tokens = GuidanceTokens {
            bos_token_ids: Vec::new(),
            eos_token_ids: vec![2],
            reasoning_start_ids: Vec::new(),
            reasoning_end_ids: Vec::new(),
            tool_call_start_ids: Vec::new(),
            tool_call_end_ids: Vec::new(),
            add_bos_token: false,
        };

        normalize_reasoning_controls(&mut params, &guidance_tokens);

        assert_eq!(params.thinking, Some(false));
        assert_eq!(params.reasoning_effort, None);
    }

    #[test]
    #[cfg(not(feature = "python"))]
    fn test_normalize_reasoning_controls_disables_explicit_none() {
        let mut params = SamplingParams::new_with_max_tokens(32);
        params.reasoning_effort = Some(ReasoningEffort::None);
        let guidance_tokens = GuidanceTokens {
            bos_token_ids: Vec::new(),
            eos_token_ids: vec![2],
            reasoning_start_ids: vec![101],
            reasoning_end_ids: vec![102],
            tool_call_start_ids: Vec::new(),
            tool_call_end_ids: Vec::new(),
            add_bos_token: false,
        };

        normalize_reasoning_controls(&mut params, &guidance_tokens);

        assert_eq!(params.thinking, Some(false));
        assert_eq!(params.reasoning_effort, Some(ReasoningEffort::None));
    }

    #[test]
    fn usage_omits_token_details_when_none() {
        let usage = Usage {
            prompt_tokens: 100,
            completion_tokens: 50,
            total_tokens: 150,
            prompt_tokens_details: None,
            completion_tokens_details: None,
        };

        let value: serde_json::Value = serde_json::to_value(&usage).expect("serialize usage");
        let object = value.as_object().expect("usage is a JSON object");

        assert_eq!(object.get("prompt_tokens"), Some(&serde_json::json!(100)));
        assert_eq!(
            object.get("completion_tokens"),
            Some(&serde_json::json!(50))
        );
        assert_eq!(object.get("total_tokens"), Some(&serde_json::json!(150)));
        assert!(
            !object.contains_key("prompt_tokens_details"),
            "prompt_tokens_details should be omitted when None, got: {value}"
        );
        assert!(
            !object.contains_key("completion_tokens_details"),
            "completion_tokens_details should be omitted when None, got: {value}"
        );
    }

    #[test]
    fn usage_includes_prompt_tokens_details_when_some() {
        let usage = Usage {
            prompt_tokens: 200,
            completion_tokens: 64,
            total_tokens: 264,
            prompt_tokens_details: Some(PromptTokensDetails { cached_tokens: 128 }),
            completion_tokens_details: None,
        };

        let value: serde_json::Value = serde_json::to_value(&usage).expect("serialize usage");
        assert_eq!(
            value
                .pointer("/prompt_tokens_details/cached_tokens")
                .and_then(|v| v.as_u64()),
            Some(128),
            "cached_tokens should round-trip under prompt_tokens_details, got: {value}",
        );
    }

    #[test]
    fn usage_includes_completion_tokens_details_when_some() {
        let usage = Usage {
            prompt_tokens: 64,
            completion_tokens: 256,
            total_tokens: 320,
            prompt_tokens_details: None,
            completion_tokens_details: Some(CompletionTokensDetails {
                reasoning_tokens: 192,
            }),
        };

        let value: serde_json::Value = serde_json::to_value(&usage).expect("serialize usage");
        assert_eq!(
            value
                .pointer("/completion_tokens_details/reasoning_tokens")
                .and_then(|v| v.as_u64()),
            Some(192),
            "reasoning_tokens should round-trip under completion_tokens_details, got: {value}",
        );
    }

    #[test]
    fn agent_listens_on_all_interfaces_unless_overridden() {
        let args = Args::try_parse_from(["xinfer", "--m", "test", "--agent"]).unwrap();
        assert_eq!(args.agent_bind, Ipv4Addr::UNSPECIFIED);
        let local = Args::try_parse_from([
            "xinfer",
            "--m",
            "test",
            "--agent",
            "--agent-bind",
            "127.0.0.1",
        ])
        .unwrap();
        assert_eq!(local.agent_bind, Ipv4Addr::LOCALHOST);
        assert!(
            Args::try_parse_from(["xinfer", "--m", "test", "--agent-bind", "127.0.0.1"]).is_err()
        );
    }

    #[test]
    fn test_server_flag_accepts_no_value() {
        let args = Args::try_parse_from(["xinfer", "--m", "test", "--server"]).unwrap();
        assert_eq!(args.server, "0.0.0.0");
    }

    #[test]
    fn test_server_flag_accepts_hostport_value() {
        let args =
            Args::try_parse_from(["xinfer", "--m", "test", "--server", "127.0.0.1:8080"]).unwrap();
        assert_eq!(args.server, "127.0.0.1:8080");
    }

    #[test]
    fn test_server_flag_accepts_ipv6_value() {
        let args =
            Args::try_parse_from(["xinfer", "--m", "test", "--server", "[::1]:8080"]).unwrap();
        assert_eq!(args.server, "[::1]:8080");
    }

    #[test]
    fn test_server_flag_optional_with_port_fallback() {
        // --port alone still works
        let args = Args::try_parse_from(["xinfer", "--m", "test", "--port", "9000"]).unwrap();
        assert_eq!(args.server, "");
        assert_eq!(args.port, Some(9000));
    }

    #[test]
    fn test_server_prefers_value_over_port() {
        // Both --server value and --port; --server value takes precedence in main.rs logic
        let args = Args::try_parse_from([
            "xinfer",
            "--m",
            "test",
            "--server",
            "0.0.0.0:8080",
            "--port",
            "9000",
        ])
        .unwrap();
        assert_eq!(args.server, "0.0.0.0:8080");
        assert_eq!(args.port, Some(9000));
    }

    #[test]
    fn test_resolve_server_addr_defaults_to_unspecified() {
        for (input, port, expected_port) in [
            ("", None, 8000),
            ("0.0.0.0", None, 8000),
            ("", Some(9000), 9000),
            ("0.0.0.0", Some(9000), 9000),
        ] {
            let addr = resolve_server_addr(input, port, 8000).unwrap();
            assert!(matches!(addr, ServerAddr::Tcp(_)));
            if let ServerAddr::Tcp(sa) = addr {
                assert_eq!(sa.port(), expected_port);
                assert!(sa.ip().is_unspecified());
            }
        }
    }

    #[test]
    fn test_resolve_server_addr_accepts_default_port_override() {
        let addr = resolve_server_addr("", None, 7000).unwrap();
        if let ServerAddr::Tcp(sa) = addr {
            assert_eq!(sa.port(), 7000);
            assert!(sa.ip().is_unspecified());
        }
    }

    #[test]
    fn test_resolve_server_addr_ipv4() {
        for (input, port, expected_port) in [
            ("127.0.0.1:8080", None, 8080),
            ("127.0.0.1", None, 8000),
            ("127.0.0.1", Some(7000), 7000),
        ] {
            let addr = resolve_server_addr(input, port, 8000).unwrap();
            if let ServerAddr::Tcp(sa) = addr {
                assert_eq!(sa.port(), expected_port);
                assert!(sa.ip().is_loopback());
            }
        }
    }

    #[test]
    fn test_resolve_server_addr_hostname() {
        for (input, port, expected_port) in
            [("localhost", None, 8000), ("localhost:9000", None, 9000)]
        {
            let addr = resolve_server_addr(input, port, 8000).unwrap();
            if let ServerAddr::Tcp(sa) = addr {
                assert_eq!(sa.port(), expected_port);
            }
        }
    }

    #[test]
    fn test_resolve_server_addr_ipv6_loopback() {
        for (input, port, expected_port) in [
            ("[::1]:9090", None, 9090),
            ("[::1]", None, 8000),
            ("::1", None, 8000), // bare — url can't parse natively
            ("::1", Some(7070), 7070),
            ("[::1]:6060", None, 6060),
        ] {
            let addr = match resolve_server_addr(input, port, 8000) {
                Ok(a) => a,
                Err(_) => return, // skip entire test if IPv6 unavailable
            };
            if let ServerAddr::Tcp(sa) = addr {
                assert_eq!(sa.port(), expected_port);
                assert!(sa.ip().is_loopback());
            }
        }
    }

    #[test]
    fn test_resolve_server_addr_ipv6_unspecified() {
        for input in ["::", "[::]"] {
            let addr = resolve_server_addr(input, None, 8000).unwrap();
            if let ServerAddr::Tcp(sa) = addr {
                assert_eq!(sa.port(), 8000);
                assert!(sa.ip().is_unspecified());
            }
        }
    }

    #[test]
    fn test_resolve_server_addr_unix_socket() {
        for scheme in ["file", "socket", "unix"] {
            let addr =
                resolve_server_addr(&format!("{scheme}:///tmp/xinfer.sock"), None, 8000).unwrap();
            assert!(matches!(addr, ServerAddr::Unix(_)));
        }
    }

    #[test]
    fn test_resolve_server_addr_rejects_port_with_unix_socket() {
        let result = resolve_server_addr("unix:///tmp/xinfer.sock", Some(8000), 8000);
        assert!(result.is_err());
    }

    #[test]
    fn test_resolve_server_addr_port_mismatch_errors() {
        let result = resolve_server_addr("0.0.0.0:8080", Some(9000), 8000);
        assert!(result.is_err());
    }

    #[test]
    fn test_resolve_server_addr_rejects_invalid_port() {
        assert!(resolve_server_addr("", Some(70000), 8000).is_err());
        assert!(resolve_server_addr("127.0.0.1:8080", Some(70000), 8000).is_err());
        assert!(validate_tcp_port(70000, "port").is_err());
    }

    #[test]
    fn test_ensure_server_addr_available_detects_bound_tcp() {
        let listener = std::net::TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let addr = listener.local_addr().unwrap();

        assert!(ensure_server_addr_available(&ServerAddr::Tcp(addr)).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn test_ensure_server_addr_available_checks_and_cleans_unix_socket() {
        let path = temp_test_path("preflight.sock");
        let _ = std::fs::remove_file(&path);
        let addr = ServerAddr::Unix(path.clone());

        ensure_server_addr_available(&addr).unwrap();
        assert!(
            !path.exists(),
            "Unix socket preflight should not leave a socket file behind"
        );

        let listener = std::os::unix::net::UnixListener::bind(&path).unwrap();
        drop(listener);
        std::fs::remove_file(path).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn test_ensure_server_addr_available_detects_bound_unix_socket() {
        let path = temp_test_path("bound.sock");
        let _ = std::fs::remove_file(&path);
        let listener = std::os::unix::net::UnixListener::bind(&path).unwrap();

        assert!(ensure_server_addr_available(&ServerAddr::Unix(path.clone())).is_err());

        drop(listener);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn desktop_web_ports_are_distinct_and_do_not_move_the_api() {
        let ports = WebPorts::resolve(65535, Some("18550,18563")).unwrap();
        assert_eq!((ports.chat, ports.agent), (18550, Some(18563)));
        for invalid in [
            "", "1", "0,1", "1,0", "2,2", "80,2", "2,80", "1,65536", "1,2,3",
        ] {
            assert!(WebPorts::resolve(80, Some(invalid)).is_err());
        }
        let cli = WebPorts::resolve(8000, None).unwrap();
        assert_eq!((cli.chat, cli.agent), (8001, Some(8002)));
        assert!(WebPorts::resolve(65534, None).unwrap().agent.is_none());
    }

    #[test]
    fn test_ensure_server_bindings_available_rejects_ui_port_overflow() {
        let addr = ServerAddr::Tcp(SocketAddr::from((Ipv4Addr::LOCALHOST, u16::MAX)));
        assert!(ensure_server_bindings_available(&addr, true).is_err());
    }

    #[test]
    fn test_ensure_server_bindings_available_rejects_unix_socket_ui() {
        let path = temp_test_path("ui.sock");
        let _ = std::fs::remove_file(&path);

        assert!(ensure_server_bindings_available(&ServerAddr::Unix(path), true).is_err());
    }

    #[test]
    fn test_ensure_server_bindings_available_detects_bound_ui_port() {
        let ui_listener = std::net::TcpListener::bind((Ipv4Addr::UNSPECIFIED, 0)).unwrap();
        let ui_port = ui_listener.local_addr().unwrap().port();
        let api_port = ui_port - 1;
        let api_addr = ServerAddr::Tcp(SocketAddr::from((Ipv4Addr::LOCALHOST, api_port)));

        assert!(ensure_server_bindings_available(&api_addr, true).is_err());
    }

    #[test]
    fn test_ui_api_config_uses_explicit_url_for_specific_bind() {
        let addr = SocketAddr::from((Ipv4Addr::LOCALHOST, 8080));
        let (api_port, api_url) = ui_api_config_for_addr(addr);

        assert_eq!(api_port, None);
        assert_eq!(api_url.as_deref(), Some("http://127.0.0.1:8080/v1/"));
    }

    #[test]
    fn test_ui_api_config_keeps_prompt_for_unspecified_bind() {
        let addr = SocketAddr::from((Ipv4Addr::UNSPECIFIED, 8080));
        let (api_port, api_url) = ui_api_config_for_addr(addr);

        assert_eq!(api_port, Some(8080));
        assert_eq!(api_url, None);
    }

    #[test]
    fn adapter_selection_is_opt_in() {
        let mut cfg = crate::utils::config::LoraConfig::default();
        assert!(resolve_lora_selection("q:latest", "q", &cfg)
            .unwrap()
            .is_empty());
        cfg.adapters = vec![("a".into(), "path".into()), ("b".into(), "path".into())];
        assert!(resolve_lora_selection("q:tag", "q:tag", &cfg)
            .unwrap()
            .is_empty());
        assert_eq!(
            resolve_lora_selection("q:tag:a+b", "q:tag", &cfg).unwrap(),
            ["a", "b"]
        );
        for invalid in ["q:", "q:+a", "q:a+a", "wrong:a", "q:missing"] {
            assert!(resolve_lora_selection(invalid, "q", &cfg).is_err());
        }
        cfg.allow_base_fallback = true;
        assert!(resolve_lora_selection("q:a+unknown", "q", &cfg)
            .unwrap()
            .is_empty());
    }
}

#[test]
fn engram_budget_cli() {
    for flag in [
        "--ngram-cache-mib=-1",
        "--ngram-cache-mib -1",
        "--ngram-cache-mib 0",
    ] {
        let args =
            Args::try_parse_from(std::iter::once("xinfer").chain(flag.split_whitespace())).unwrap();
        assert_eq!(
            args.ngram_cache_mib,
            Some(if flag.ends_with('0') { 0 } else { -1 })
        );
    }
    assert!(Args::try_parse_from(["xinfer", "--ngram-cache-mib", "-2"]).is_err());
}
