use crate::core::engine::LLMEngine;
use crate::core::engine::StreamItem;
use crate::core::engine::GLOBAL_RT;
use crate::core::GenerationOutput;
use crate::server::{ensure_server_bindings_available, resolve_server_addr, run_server};
use crate::transfer::{PdConfig, PdMethod, PdRole};
use crate::utils::chat_template::Message;
use crate::utils::config::ReasoningEffort;
use crate::utils::config::{EngineConfig, GenerationConfig, SamplingParams};
use crate::utils::get_dtype;
use llguidance::api::TopLevelGrammar;
use parking_lot::RwLock;
use pyo3::exceptions::PyStopIteration;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::collections::BTreeMap;
use std::net::Ipv4Addr;
use std::path::PathBuf;
use std::sync::Arc;
use tokio::sync::mpsc;

/// Python wrapper
#[pyclass]
pub struct Engine {
    engine: Arc<RwLock<LLMEngine>>,
    #[pyo3(get, set)]
    econfig: EngineConfig,
}

#[pymethods]
impl Engine {
    #[new]
    #[pyo3(text_signature = "(econfig, dtype)")]
    pub fn new(mut econfig: EngineConfig, dtype: String) -> PyResult<Self> {
        if econfig.server_mode == Some(true) && econfig.gguf_paths.is_none() {
            crate::server::normalize_model_source(
                &mut econfig.model_id,
                &mut econfig.weight_path,
                &mut econfig.weight_file,
            )
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        }
        let dtype_parsed = match dtype.as_str() {
            "f16" | "bf16" | "f32" => get_dtype(Some(dtype)),
            _ => {
                return Err(PyValueError::new_err(
                    "Invalid data type (only f16, bf16 and f32 are supported)",
                ))
            }
        };

        match LLMEngine::new(&econfig, dtype_parsed) {
            Ok(engine) => Ok(Self { engine, econfig }),
            Err(e) => Err(PyValueError::new_err(format!("Engine init failed: {e:?}"))),
        }
    }

    #[pyo3(signature = (port, with_ui_server, *, host=None, agent=false,
        agent_bind=None, agent_root=None, agent_data=None))]
    pub fn start_server(
        &self,
        port: usize,
        with_ui_server: bool,
        host: Option<&str>,
        agent: bool,
        agent_bind: Option<&str>,
        agent_root: Option<PathBuf>,
        agent_data: Option<PathBuf>,
    ) -> PyResult<()> {
        if !agent && (agent_bind.is_some() || agent_root.is_some() || agent_data.is_some()) {
            return Err(PyValueError::new_err("Agent options require agent=True"));
        }
        if agent
            && matches!(
                self.econfig.pd_config.as_ref().map(|pd| &pd.role),
                Some(PdRole::Server)
            )
        {
            return Err(PyValueError::new_err(
                "Agent mode conflicts with PD server mode",
            ));
        }
        let addr = resolve_server_addr(host.unwrap_or_default(), Some(port), 8000)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let with_ui_server = with_ui_server || agent;
        GLOBAL_RT.block_on(async move {
            if agent {
                let bind = agent_bind
                    .unwrap_or("0.0.0.0")
                    .parse::<Ipv4Addr>()
                    .map_err(|_| PyValueError::new_err("agent_bind must be an IPv4 address"))?;
                ensure_server_bindings_available(&addr, true)
                    .map_err(|e| PyValueError::new_err(e.to_string()))?;
                let workspace = crate::agent::prepare(&addr, bind, agent_root, agent_data)
                    .await
                    .map_err(|e| PyValueError::new_err(format!("Agent setup failed: {e:#}")))?;
                workspace
                    .start(self.engine.clone())
                    .await
                    .map_err(|e| PyValueError::new_err(format!("Agent start failed: {e:#}")))?;
            }
            run_server(
                self.engine.clone(),
                self.econfig.clone(),
                addr,
                with_ui_server,
            )
            .await
            .map_err(|e| PyValueError::new_err(format!("Server error: {e:?}")))
        })
    }

    #[pyo3(
        name = "generate_sync",
        text_signature = "($self, params, message_list)"
    )]
    pub fn generate_sync(
        &mut self,
        params: Vec<SamplingParams>,
        message_list: Vec<Vec<Message>>,
    ) -> PyResult<Vec<GenerationOutput>> {
        tokio::task::block_in_place(|| {
            GLOBAL_RT.block_on(async {
                let (preprocessed, tokenizer) = {
                    let engine = self.engine.read();
                    (
                        engine
                            .preprocess(&params, &message_list, &Vec::new(), false)
                            .map_err(|e| {
                                PyValueError::new_err(format!("preprocess failed: {:?}", e))
                            })?,
                        Arc::new(engine.tokenizer.clone()),
                    )
                };
                let receivers = {
                    let mut engine = self.engine.write();
                    engine
                        .generate_sync(preprocessed, None, &None)
                        .map_err(|e| {
                            PyValueError::new_err(format!("generate_sync failed: {:?}", e))
                        })?
                };

                let results = LLMEngine::collect_sync_results(receivers, tokenizer, None)
                    .await
                    .map_err(|e| {
                        PyValueError::new_err(format!("collect_sync_results failed: {:?}", e))
                    })?;

                // GenerationOutput is returned directly
                let outputs: Vec<GenerationOutput> = results;

                Ok(outputs)
            })
        })
    }

    #[pyo3(name = "generate_stream", text_signature = "($self, params, messages)")]
    pub fn generate_stream(
        &mut self,
        params: SamplingParams,
        messages: Vec<Message>,
    ) -> PyResult<(usize, usize, EngineStream)> {
        let preprocessed = {
            let engine = self.engine.read();
            let mut p = engine
                .preprocess(
                    std::slice::from_ref(&params),
                    std::slice::from_ref(&messages),
                    &Vec::new(),
                    false,
                )
                .map_err(|e| PyValueError::new_err(format!("preprocess error: {:?}", e)))?;
            p.pop()
                .ok_or_else(|| PyValueError::new_err("preprocess returned 0 items"))?
        };
        let (seq_id, prompt_length, _prefilled_reasoning_end, stream) = {
            let mut engine = self.engine.write();
            engine
                .generate_stream(preprocessed, None, &None)
                .map_err(|e| PyValueError::new_err(format!("stream error: {:?}", e)))?
        };

        Ok((
            seq_id,
            prompt_length,
            EngineStream {
                engine: self.engine.clone(),
                finished: false,
                seq_id,
                prompt_length,
                cancelled: false,
                rx: std::sync::Mutex::new(stream),
            },
        ))
    }

    #[pyo3(name = "get_num_cached_tokens", text_signature = "($self)")]
    pub fn get_num_cached_tokens(&mut self) -> PyResult<usize> {
        let engine = self.engine.read();
        Ok(engine.get_num_cached_tokens())
    }

    /// Per-sequence prefix-cache hit count. Returns `None` when the seq id
    /// is unknown (e.g. swept long ago and dropped from the side-cache).
    #[pyo3(
        name = "get_num_cached_tokens_for_seq",
        text_signature = "($self, seq_id)"
    )]
    pub fn get_num_cached_tokens_for_seq(&mut self, seq_id: usize) -> PyResult<Option<usize>> {
        let engine = self.engine.read();
        Ok(engine.get_num_cached_tokens_for_seq(seq_id))
    }

    #[pyo3(name = "get_available_kv_tokens", text_signature = "($self)")]
    pub fn get_available_kv_tokens(&mut self) -> PyResult<usize> {
        let engine = self.engine.read();
        Ok(engine.get_available_kv_tokens())
    }
}

#[pyclass(name = "StreamItem")]
#[derive(Clone)]
pub struct PyStreamItem(StreamItem);
use pyo3::IntoPyObjectExt;
#[pymethods]
impl PyStreamItem {
    /// A string representing the type of the stream item.
    /// e.g., "TOKEN", "DONE", "ERROR".
    #[getter]
    fn datatype(&self) -> &'static str {
        match self.0 {
            StreamItem::Token(_, _) => "TOKEN",
            StreamItem::TokenID(_) => "TOKEN_ID",
            StreamItem::Completion(_) => "COMPLETION",
            StreamItem::Done(_) => "DONE",
            StreamItem::Error(_) => "ERROR",
        }
    }

    /// The data associated with the stream item. The Python type of this
    /// data depends on the `type`.
    /// - "TOKEN": str
    /// - "DONE": tuple[int, int, int, int]
    /// - "ERROR": str
    /// etc.
    #[getter]
    fn data(&self, py: Python) -> PyResult<Py<PyAny>> {
        match &self.0 {
            StreamItem::Token(s, id) => (s, id).into_py_any(py),
            StreamItem::TokenID(id) => id.into_py_any(py),
            StreamItem::Completion(c) => (c.0, c.1, c.2, c.3.clone()).into_py_any(py),
            StreamItem::Done(d) => (d.0, d.1, d.2, d.3).into_py_any(py),
            StreamItem::Error(e) => e.into_py_any(py),
        }
    }

    fn __repr__(&self) -> String {
        format!("<StreamItem type={}>", self.datatype())
    }

    fn __str__(&self) -> String {
        self.__repr__()
    }
}

#[pyclass]
#[allow(unused_variables)]
pub struct EngineStream {
    engine: Arc<RwLock<LLMEngine>>,
    rx: std::sync::Mutex<mpsc::Receiver<StreamItem>>,
    #[pyo3(get, set)]
    finished: bool,
    #[pyo3(get, set)]
    seq_id: usize,
    #[pyo3(get, set)]
    prompt_length: usize,
    #[pyo3(get, set)]
    cancelled: bool, // User cancellation flag
}

#[pymethods]
impl EngineStream {
    fn __iter__(slf: PyRef<Self>) -> PyRef<Self> {
        slf
    }

    fn cancel(mut slf: PyRefMut<Self>) {
        slf.cancelled = true;
        let mut engine_guard = slf.engine.write();
        engine_guard.cancel(slf.seq_id);
    }

    fn __next__(&mut self) -> PyResult<PyStreamItem> {
        // If the stream was already marked as finished on the previous
        // iteration, stop now.
        if self.finished {
            return Err(PyStopIteration::new_err(""));
        }

        let mut rx = self.rx.lock().unwrap();

        // Block and wait for the next item from the channel.
        match GLOBAL_RT.block_on(rx.recv()) {
            Some(item) => {
                // If this is a terminal item (Done or Error), we'll return it
                // to the user this time, but set a flag so that the *next*
                // call to __next__ raises StopIteration.
                if matches!(item, StreamItem::Done(_) | StreamItem::Error(_)) {
                    self.finished = true;
                }

                // Wrap the Rust enum in our PyO3 class and return it.
                Ok(PyStreamItem(item))
            }
            // The channel is empty and disconnected, so the stream is finished.
            _ => {
                self.finished = true;
                Err(PyStopIteration::new_err("[DONE]"))
            }
        }
    }
}

#[pymethods]
impl Message {
    #[new]
    #[pyo3(signature = (role, content, num_images=0))]
    pub fn new(role: String, content: String, num_images: usize) -> Self {
        Message {
            role,
            content,
            num_images,
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        }
    }
}

#[pymethods]
impl EngineConfig {
    /// Resolve GGUF choices once in the launcher, before Engine starts any GPU runners.
    #[pyo3(signature = (*, ngram=None, mmproj=None, refresh_gguf=false, agent=false))]
    fn _prepare_server_model(
        &mut self,
        py: Python<'_>,
        ngram: Option<String>,
        mmproj: Option<String>,
        refresh_gguf: bool,
        agent: bool,
    ) -> PyResult<()> {
        use crate::utils::downloader::selection::Request;
        self.prompt_ngram_cache = true;
        self.gguf_paths = py
            .allow_threads(|| {
                crate::server::prepare_server_model(
                    &mut self.model_id,
                    &mut self.weight_path,
                    &mut self.weight_file,
                    &mut self.draft_model,
                    agent,
                    Request {
                        engram: ngram.as_deref(),
                        vision: mmproj.as_deref(),
                        refresh: refresh_gguf,
                        speculative: self.num_speculative_tokens.is_some_and(|n| n > 0),
                        token: self.hf_token.clone(),
                        token_path: self.hf_token_path.clone(),
                        ..Default::default()
                    },
                )
            })
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(())
    }

    /// Configure a named startup adapter before constructing the engine.
    fn add_lora(&mut self, name: String, source: String) -> PyResult<()> {
        if !crate::core::lora::valid_name(&name) || source.trim().is_empty() {
            return Err(PyValueError::new_err(
                "Expected a valid LoRA name and nonempty source",
            ));
        }
        if self
            .lora
            .adapters
            .iter()
            .any(|(existing, _)| existing == &name)
        {
            return Err(PyValueError::new_err(format!(
                "Duplicate LoRA name '{name}'"
            )));
        }
        self.lora.adapters.push((name, source));
        Ok(())
    }

    #[getter]
    fn lora(&self) -> BTreeMap<String, String> {
        self.lora.adapters.iter().cloned().collect()
    }

    #[getter]
    fn lora_max_tenants(&self) -> usize {
        self.lora.max_tenants
    }

    #[getter]
    fn lora_max_bytes(&self) -> u64 {
        self.lora.max_bytes
    }

    #[getter]
    fn lora_admin_dir(&self) -> Option<PathBuf> {
        self.lora.admin_dir.clone()
    }

    #[getter]
    fn lora_allow_base_fallback(&self) -> bool {
        self.lora.allow_base_fallback
    }

    #[new]
    #[pyo3(signature = (model_id=None, weight_path=None, weight_file=None,
        hf_token=None, hf_token_path=None, enforce_parser=None,
        max_num_seqs=Some(32), config_model_len=None, max_model_len=Some(1024), max_tokens=None,
        isq=None, num_shards=Some(1), device_ids=None,
        generation_cfg=None, seed=None, disable_prefix_cache=false, prefix_cache_max_tokens=None,
        kvcache_dtype=None, server_mode=None, cpu_mem_fold=None, kv_fraction=None, mamba_fraction=None, pd_config=None,
        mcp_command=None, mcp_config=None, mcp_args=None,
        tool_prompt_template=None,
        pd_server_prefix_cache_ratio=None, pd_client_prefix_cache_ratio=None, yarn_scaling_factor=None,
        disable_reasoning=false, disable_cuda_graph=false, prefill_chunk_size=Some(8192),
        num_nodes=1, node_rank=0, master_addr=None, master_port=29500,
        enable_tool_grammar=false, num_speculative_tokens=None,
        draft_model=None, *, lora=None, lora_max_tenants=None, lora_max_bytes=None,
        lora_admin_dir=None, lora_allow_base_fallback=false, qos_profile_persist=None))]
    fn py_new(
        model_id: Option<String>,
        weight_path: Option<String>,
        weight_file: Option<String>,
        hf_token: Option<String>,
        hf_token_path: Option<String>,
        enforce_parser: Option<String>,
        max_num_seqs: Option<usize>,
        config_model_len: Option<usize>,
        max_model_len: Option<usize>,
        max_tokens: Option<usize>,
        isq: Option<String>,
        num_shards: Option<usize>,
        device_ids: Option<Vec<usize>>,
        generation_cfg: Option<GenerationConfig>,
        seed: Option<u64>,
        disable_prefix_cache: bool,
        prefix_cache_max_tokens: Option<usize>,
        kvcache_dtype: Option<String>,
        server_mode: Option<bool>,
        cpu_mem_fold: Option<f32>,
        kv_fraction: Option<f32>,
        mamba_fraction: Option<f32>,
        pd_config: Option<PdConfig>,
        mcp_command: Option<String>,
        mcp_config: Option<String>,
        mcp_args: Option<Vec<String>>,
        tool_prompt_template: Option<String>,
        pd_server_prefix_cache_ratio: Option<f32>,
        pd_client_prefix_cache_ratio: Option<f32>,
        yarn_scaling_factor: Option<f64>,
        disable_reasoning: bool,
        disable_cuda_graph: bool,
        prefill_chunk_size: Option<usize>,
        num_nodes: usize,
        node_rank: usize,
        master_addr: Option<String>,
        master_port: u16,
        enable_tool_grammar: bool,
        num_speculative_tokens: Option<usize>,
        draft_model: Option<String>,
        lora: Option<BTreeMap<String, String>>,
        lora_max_tenants: Option<usize>,
        lora_max_bytes: Option<u64>,
        lora_admin_dir: Option<PathBuf>,
        lora_allow_base_fallback: bool,
        qos_profile_persist: Option<String>,
    ) -> PyResult<Self> {
        let mut cfg = Self::new(
            model_id,
            weight_path,
            weight_file,
            hf_token,
            hf_token_path,
            enforce_parser,
            max_num_seqs,
            config_model_len,
            max_model_len,
            max_tokens,
            isq,
            num_shards,
            device_ids,
            generation_cfg,
            seed,
            disable_prefix_cache,
            prefix_cache_max_tokens,
            kvcache_dtype,
            server_mode,
            cpu_mem_fold,
            kv_fraction,
            mamba_fraction,
            pd_config,
            mcp_command,
            mcp_config,
            mcp_args,
            tool_prompt_template,
            pd_server_prefix_cache_ratio,
            pd_client_prefix_cache_ratio,
            yarn_scaling_factor,
            disable_reasoning,
            disable_cuda_graph,
            prefill_chunk_size,
            num_nodes,
            node_rank,
            master_addr,
            master_port,
            enable_tool_grammar,
            num_speculative_tokens,
            draft_model,
            crate::utils::config::LoraConfig::default(),
            qos_profile_persist,
        );
        if let Some(max) = lora_max_tenants {
            cfg.lora.max_tenants = max;
        }
        if let Some(max) = lora_max_bytes {
            cfg.lora.max_bytes = max;
        }
        cfg.lora.admin_dir = lora_admin_dir;
        cfg.lora.allow_base_fallback = lora_allow_base_fallback;
        for (name, source) in lora.unwrap_or_default() {
            cfg.add_lora(name, source)?;
        }
        Ok(cfg)
    }
}

impl SamplingParams {
    pub fn new(
        temperature: Option<f32>,
        max_tokens: Option<usize>,
        ignore_eos: Option<bool>,
        top_k: Option<isize>,
        top_p: Option<f32>,
        session_id: Option<String>,
        frequency_penalty: Option<f32>,
        presence_penalty: Option<f32>,
        thinking: Option<bool>,
        grammar_json: Option<String>,
    ) -> Self {
        // Convert grammar_json to TopLevelGrammar if present
        let grammar = grammar_json
            .as_ref()
            .and_then(|s| serde_json::from_str::<TopLevelGrammar>(s).ok());

        Self {
            temperature,
            max_tokens,
            ignore_eos: ignore_eos.unwrap_or(false),
            top_k,
            top_p,
            session_id,
            frequency_penalty,
            presence_penalty,
            mcp_mode: None,
            stop_sequences: None,
            stop_token_ids: None,
            thinking,
            grammar_json,
            grammar,
            reasoning_effort: None,
            guidance_reasoning_end_ids: Vec::new(),
            lora_adapters: Vec::new(),
        }
    }
}

#[pymethods]
impl SamplingParams {
    #[new]
    #[pyo3(signature = (temperature=None, max_tokens=None,
        ignore_eos=Some(false), top_k=None, top_p=None, session_id=None,
        frequency_penalty=None, presence_penalty=None, thinking=None,
        grammar_json=None, *, lora_adapters=None))]
    fn py_new(
        temperature: Option<f32>,
        max_tokens: Option<usize>,
        ignore_eos: Option<bool>,
        top_k: Option<isize>,
        top_p: Option<f32>,
        session_id: Option<String>,
        frequency_penalty: Option<f32>,
        presence_penalty: Option<f32>,
        thinking: Option<bool>,
        grammar_json: Option<String>,
        lora_adapters: Option<Vec<String>>,
    ) -> Self {
        let mut params = Self::new(
            temperature,
            max_tokens,
            ignore_eos,
            top_k,
            top_p,
            session_id,
            frequency_penalty,
            presence_penalty,
            thinking,
            grammar_json,
        );
        params.lora_adapters = lora_adapters.unwrap_or_default();
        params
    }

    #[staticmethod]
    pub fn new_with_max_tokens(max_tokens: usize) -> Self {
        Self {
            temperature: None,
            max_tokens: Some(max_tokens),
            ignore_eos: false,
            top_k: None,
            top_p: None,
            session_id: None,
            frequency_penalty: None,
            presence_penalty: None,
            mcp_mode: None,
            stop_sequences: None,
            stop_token_ids: None,
            thinking: None,
            grammar_json: None,
            grammar: None,
            reasoning_effort: None,
            guidance_reasoning_end_ids: Vec::new(),
            lora_adapters: Vec::new(),
        }
    }

    #[getter]
    fn grammar_json(&self) -> Option<String> {
        self.grammar
            .as_ref()
            .and_then(|g| serde_json::to_string(g).ok())
    }

    #[setter]
    fn set_grammar_json(&mut self, value: Option<String>) {
        self.grammar_json = value.clone();
        // Also update grammar from JSON if provided
        if let Some(ref s) = value {
            self.grammar = serde_json::from_str::<TopLevelGrammar>(s).ok();
        } else {
            self.grammar = None;
        }
    }

    #[getter]
    fn reasoning_effort(&self) -> Option<String> {
        self.reasoning_effort.as_ref().map(|effort| match effort {
            ReasoningEffort::None => "none".to_string(),
            ReasoningEffort::ModelDefault => "model_default".to_string(),
            ReasoningEffort::Low => "low".to_string(),
            ReasoningEffort::Medium => "medium".to_string(),
            ReasoningEffort::High => "high".to_string(),
            ReasoningEffort::ChainOfThought => "chain_of_thought".to_string(),
        })
    }

    #[setter]
    fn set_reasoning_effort(&mut self, value: Option<String>) {
        self.reasoning_effort = value.map(ReasoningEffort::from_str);
    }
}

#[pymethods]
impl GenerationConfig {
    #[new]
    #[pyo3(signature = (temperature=None, top_p=None, top_k=None, frequency_penalty=None, presence_penalty=None))]
    pub fn new(
        temperature: Option<f32>,
        top_p: Option<f32>,
        top_k: Option<isize>,
        frequency_penalty: Option<f32>,
        presence_penalty: Option<f32>,
    ) -> Self {
        Self {
            temperature,
            top_p,
            top_k,
            frequency_penalty,
            presence_penalty,
            bos_token_id: None,
            eos_token_id: None,
        }
    }
}

#[pymethods]
impl PdConfig {
    #[new]
    #[pyo3(signature = (role, method, url=None, prefiller_urls=None))]
    pub fn new(role: PdRole, method: PdMethod, url: Option<String>, prefiller_urls: Option<Vec<String>>) -> Self {
        #[cfg(not(feature = "cuda"))]
        if url.is_none() {
            panic!("Non-CUDA platform does not support LocalIPC, please provide pd-url (e.g., server: 0.0.0.0:8100, client: server_id:8100)!");
        }
        Self { role, method, url, prefiller_urls: prefiller_urls.unwrap_or_default() }
    }
}
