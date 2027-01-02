pub mod block_manager;
pub(crate) mod decode;
pub mod engine;
pub(crate) mod lora;
#[cfg(test)]
pub(crate) mod lora_tests;
pub mod prefix_cache;
pub mod qos;
pub mod runner;
pub mod scheduler;
pub mod sequence;
#[cfg(feature = "python")]
use pyo3::pyclass;

#[cfg(feature = "python")]
#[pyclass]
#[derive(Debug, Clone)]
pub struct GenerationOutput {
    #[pyo3(get)]
    pub seq_id: usize,
    #[pyo3(get)]
    pub prompt_length: usize,
    #[pyo3(get)]
    pub prompt_start_time: usize,
    #[pyo3(get)]
    pub decode_start_time: usize,
    #[pyo3(get)]
    pub decode_finish_time: usize,
    #[pyo3(get)]
    pub decoded_length: usize,
    #[pyo3(get)]
    pub decode_output: String,
    #[pyo3(get)]
    pub stop_sequence: Option<String>,
}

#[cfg(not(feature = "python"))]
#[derive(Debug, Clone)]
pub struct GenerationOutput {
    pub seq_id: usize,
    pub prompt_length: usize,
    pub prompt_start_time: usize,
    pub decode_start_time: usize,
    pub decode_finish_time: usize,
    pub decoded_length: usize,
    pub decode_output: String,
    pub stop_sequence: Option<String>,
}

#[macro_export]
macro_rules! log_info {
    ($($arg:tt)*) => {
        {
            #[cfg(feature = "python")]
            {
                use colored::Colorize;
                let s = format!($($arg)*);
                println!("{}", String::from(s).truecolor(211, 211, 211));
            }
            #[cfg(not(feature = "python"))]
            {
                tracing::info!($($arg)*);
            }
        }
    };
}

#[macro_export]
macro_rules! log_warn {
    ($($arg:tt)*) => {
        {
            #[cfg(feature = "python")]
            {
                use colored::Colorize;
                let s = format!($($arg)*);
                eprintln!("{}", String::from(s).yellow());
            }
            #[cfg(not(feature = "python"))]
            {
                tracing::warn!($($arg)*);
            }
        }
    };
}

#[macro_export]
macro_rules! log_error {
    ($($arg:tt)*) => {
        {
            #[cfg(feature = "python")]
            {
                use colored::Colorize;
                let s = format!($($arg)*);
                eprintln!("{}", String::from(s).red());
            }
            #[cfg(not(feature = "python"))]
            {
                tracing::error!($($arg)*);
            }
        }
    };
}

pub trait DecodeStreamTrait: Send + Sync {
    fn step(&mut self, id: u32) -> candle_core::Result<Option<String>>;
}

/// Per-request state for tokenizers' DecodeStream. Borrow the engine's
/// tokenizer for each step so streams need neither a vocabulary copy nor
/// a self-referential lifetime.
#[derive(Default)]
pub(crate) struct StreamDecoder {
    neutrino: Option<crate::models::neutrino2::MessageDecoder>,
    recipient: Option<crate::utils::muse_chat::RecipientDecoder>,
    ids: Vec<u32>,
    prefix: String,
    prefix_index: usize,
}

impl StreamDecoder {
    pub(crate) fn for_model(model: &crate::utils::config::ModelType) -> Self {
        use crate::utils::config::ModelType;
        Self {
            neutrino: matches!(model, ModelType::Neutrino2).then(Default::default),
            recipient: matches!(model, ModelType::MuseGlimmer).then(Default::default),
            ..Default::default()
        }
    }

    pub(crate) fn step(
        &mut self,
        tokenizer: &tokenizers::Tokenizer,
        id: u32,
    ) -> candle_core::Result<Option<String>> {
        let text = tokenizers::tokenizer::step_decode_stream(
            tokenizer,
            id,
            false,
            &mut self.ids,
            &mut self.prefix,
            &mut self.prefix_index,
        )
        .map_err(candle_core::Error::wrap)?;
        if let Some(decoder) = &mut self.neutrino {
            return Ok(text.and_then(|s| decoder.push(s)));
        }
        match (&mut self.recipient, text) {
            (Some(decoder), Some(chunk)) => {
                let body = decoder.push(&chunk);
                Ok((!body.is_empty()).then_some(body))
            }
            (_, text) => Ok(text),
        }
    }
}

#[test]
fn interleaved_streams_match_tokenizer_decoders() {
    let model = tokenizers::models::wordlevel::WordLevel::builder()
        .vocab(
            ["one", "two", "three"]
                .into_iter()
                .enumerate()
                .map(|(i, word)| (word.to_string(), i as u32))
                .collect(),
        )
        .build()
        .unwrap();
    let tokenizer = tokenizers::Tokenizer::new(model);
    let mut streams = [StreamDecoder::default(), StreamDecoder::default()];
    let mut reference = [
        tokenizer.decode_stream(false),
        tokenizer.decode_stream(false),
    ];
    for (row, token) in [(0, 1), (1, 2), (0, 0), (0, 2), (1, 1)] {
        assert_eq!(
            streams[row].step(&tokenizer, token).unwrap(),
            reference[row].step(token).unwrap()
        );
    }
}

#[macro_export]
macro_rules! build_model {
    ($model_type:expr, $vb:expr, $comm:expr, $config:expr, $dtype:expr, $is_rope_i:expr, $device:expr, $reporter:expr,
        { $( $variant:ident => $ctor:ident ),+ $(,)? }
    ) => {{
        match $model_type {
            $( ModelType::$variant => Ok::<Model, candle_core::Error>(Model::$variant(Arc::new($ctor::new(
                $vb,
                $comm.clone(),
                $config,
                $dtype,
                $is_rope_i,
                $device,
                Arc::clone(&$reporter),
            )?))), )+
            _ => {
                candle_core::bail!("Unsupported model type: {:?}", $model_type);
            }
        }
    }};
}

#[macro_export]
macro_rules! model_call {
    ($model:expr, $method:ident,
        ($input_ids:expr, $positions:expr, $kv:expr, $input_metadata:expr),
        { $( $variant:ident => $extra:expr ),+ $(,)? }
        $(, $fallback:expr )?
    ) => {{
        match $model {
            $( Model::$variant(model) => model.$method($input_ids, $positions, $kv, $input_metadata, $extra), )+
            $( _ => $fallback, )?
        }
    }};
}

#[cfg(all(feature = "cuda", feature = "graph"))]
#[macro_export]
macro_rules! graph_extra_arg {
    (EmbedInputs, $embeded_inputs:ident) => {
        $embeded_inputs
    };
    (NoneArg, $embeded_inputs:ident) => {
        None
    };
}

#[cfg(all(feature = "cuda", feature = "graph"))]
#[macro_export]
macro_rules! graph_model_forward {
    (Qwen4, $model:ident, $input_ids:ident, $positions:ident, $kv_caches:ident,
        $input_metadata:ident, $embeded_inputs:expr) => {
        $model.forward_graph(
            $input_ids,
            $positions,
            $kv_caches,
            $input_metadata,
            $embeded_inputs,
        )
    };
    ($variant:ident, $model:ident, $input_ids:ident, $positions:ident, $kv_caches:ident,
        $input_metadata:ident, $embeded_inputs:expr) => {
        $model.forward(
            $input_ids,
            $positions,
            $kv_caches,
            $input_metadata,
            $embeded_inputs,
        )
    };
}

#[cfg(all(feature = "cuda", feature = "graph"))]
#[macro_export]
macro_rules! graph_wrapper {
    ($model:expr, $device:expr,
        { $( $variant:ident => $arg:tt ),+ $(,)? }
    ) => {{
        match $model {
            $( Model::$variant(m) => {
                let model_arc = Arc::clone(m);
                let closure = move |input_ids: &Tensor,
                                    positions: &Tensor,
                                    kv_caches: Option<&Vec<(Tensor, Tensor)>>,
                                    input_metadata: &InputMetadata,
                                    embeded_inputs: bool| {
                    crate::graph_model_forward!(
                        $variant,
                        model_arc,
                        input_ids,
                        positions,
                        kv_caches,
                        input_metadata,
                        crate::graph_extra_arg!($arg, embeded_inputs)
                    )
                };
                let boxed_closure: Box<ModelFn> = Box::new(closure);
                CudaGraphWrapper::new(boxed_closure, $device.as_cuda_device()?.clone().into())
            }, )+
        }
    }};
}

/// Cumulative per-sequence lookup counters. No prompts or cache keys cross IPC.
#[derive(Debug, Clone, Copy, Default, serde::Serialize, serde::Deserialize)]
pub struct CacheStatus {
    pub seq: usize,
    pub prefill: bool,
    pub hits: u64,
    pub gpu_hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub used: u64,
    pub capacity: u64,
    pub wait_ms: u64,
    pub waiting: bool,
    pub log: bool,
}
