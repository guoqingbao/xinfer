use anyhow::Result;
use candle_core::quantized::gguf_file::{self, Value};
use std::collections::HashMap;
use std::path::PathBuf;
use tokenizers::pre_tokenizers::{
    sequence::Sequence,
    split::{Split, SplitPattern},
    PreTokenizerWrapper,
};
use tokenizers::tokenizer::normalizer::SplitDelimiterBehavior;
use tokenizers::{
    decoders::{
        self, byte_fallback::ByteFallback, byte_level::ByteLevel, fuse::Fuse, strip::Strip,
    },
    models::{bpe::BpeBuilder, unigram::Unigram},
    normalizers::{self, Prepend, Replace},
    processors, AddedToken, DecoderWrapper, ModelWrapper, NormalizerWrapper, Tokenizer,
};

/// Qwen4 stores a per-block recurrence mask instead of a fixed attention interval.
pub(super) fn add_qwen4_config(
    ct: &gguf_file::Content,
    layers: usize,
    extra: &mut serde_json::Value,
) -> candle_core::Result<()> {
    let field = |key: &str| {
        ct.metadata
            .get(&format!("qwen4exp.{key}"))
            .ok_or_else(|| candle_core::Error::Msg(format!("Missing GGUF qwen4exp.{key}")))
    };
    let size = |key: &str| -> candle_core::Result<usize> {
        let value = field(key)?.to_u32()? as usize;
        if value == 0 {
            candle_core::bail!("Invalid zero qwen4exp.{key}");
        }
        Ok(value)
    };
    let top_k = size("expert_used_count")?;
    if top_k > size("expert_count")? || top_k > u16::MAX as usize {
        candle_core::bail!("Invalid Qwen4 GGUF expert top-k {top_k}");
    }
    let recurrent = field("attention.recurrent_layers")?.to_vec()?;
    let ratios = field("attention.compress_ratios")?.to_vec()?;
    if layers == 0 || recurrent.len() < layers || ratios.len() < layers {
        candle_core::bail!("Incomplete Qwen4 hybrid layer metadata for {layers} layers");
    }
    let mut types = Vec::with_capacity(layers);
    let mut ratio = None;
    for i in 0..layers {
        if recurrent[i].to_bool()? {
            types.push("linear_attention");
        } else {
            let r = super::gguf_value_u32(&ratios[i]).unwrap_or(0);
            if r == 0 || ratio.is_some_and(|prev| prev != r) {
                candle_core::bail!("Unsupported Qwen4 compression ratio at layer {i}");
            }
            ratio = Some(r);
            types.push("full_attention");
        }
    }
    extra["layer_types"] = serde_json::json!(types);
    extra["indexer_compress_ratio"] = ratio.into();
    for (name, key) in [
        ("hc_count", "hyper_connection.count"),
        ("hc_lowrank", "hyper_connection.low_rank"),
        ("indexer_n_heads", "attention.indexer.head_count"),
        ("indexer_head_dim", "attention.indexer.key_length"),
        ("indexer_budget", "attention.indexer.top_k"),
    ] {
        extra[name] = size(key)?.into();
    }
    if let Some(ids) = ct.metadata.get("qwen4exp.ple.layers") {
        let mut layer_ids = Vec::new();
        for id in ids.to_vec()? {
            let id = super::gguf_value_u32(id)
                .filter(|&id| (id as usize) < layers)
                .ok_or_else(|| {
                    candle_core::Error::Msg("Invalid Qwen4 GGUF PLE layer index".into())
                })?;
            // xInfer's PLE layer numbers start at one.
            layer_ids.push(id + 1);
        }
        let ngram = size("ple.ngram_size")?;
        let heads = size("ple.heads_per_ngram")?;
        let dim = size("embedding_length_per_layer_input")?;
        let width = (ngram - 1)
            .checked_mul(heads)
            .and_then(|n| n.checked_mul(dim))
            .filter(|&width| width > 0)
            .ok_or_else(|| candle_core::Error::Msg("Invalid Qwen4 GGUF PLE width".into()))?;
        extra["ple_layer_ids"] = serde_json::json!(layer_ids);
        extra["ngram_size"] = ngram.into();
        extra["heads_per_ngram"] = heads.into();
        extra["ple_embed_dim"] = width.into();
        extra["ple_conv_kernel_size"] = size("ple.conv_kernel")?.into();
    }
    Ok(())
}

fn parse_gguf_value(value: &Value) -> String {
    match value {
        Value::Array(vs) => vs
            .iter()
            .map(parse_gguf_value)
            .collect::<Vec<String>>()
            .join(", "),
        Value::Bool(b) => b.to_string(),
        Value::F32(x) => x.to_string(),
        Value::F64(x) => x.to_string(),
        Value::I8(x) => x.to_string(),
        Value::I16(x) => x.to_string(),
        Value::I32(x) => x.to_string(),
        Value::I64(x) => x.to_string(),
        Value::String(x) => x.to_string(),
        Value::U8(x) => x.to_string(),
        Value::U16(x) => x.to_string(),
        Value::U32(x) => x.to_string(),
        Value::U64(x) => x.to_string(),
    }
}

// Internal invariant: contents and readers must be paired.
/// This abstracts the files for a GGUF model and enables multiple files to be used.
#[allow(dead_code)]
pub struct Content<'a, R: std::io::Seek + std::io::Read> {
    contents: Vec<gguf_file::Content>,
    readers: &'a mut [&'a mut R],
    all_metadata: HashMap<String, Value>,
}

impl<'a, R: std::io::Seek + std::io::Read> Content<'a, R> {
    /// Create a `Content` from a set of file readers.
    pub fn from_readers(readers: &'a mut [&'a mut R]) -> candle_core::Result<Self> {
        let mut contents = Vec::new();
        let n_readers = readers.len();
        for reader in readers.iter_mut() {
            contents.push(gguf_file::Content::read(reader)?);
        }
        let n_splits = contents
            .iter()
            .filter_map(|ct| {
                ct.metadata
                    .get("split.count")
                    .map(|val| val.to_u64().unwrap_or(0))
            })
            .fold(Vec::new(), |mut accum, x| {
                if !accum.contains(&x) {
                    accum.push(x);
                }
                accum
            });

        // Early DeepSeek packs counted the separate Engram file as shard six.
        let external_engram = n_splits == [6]
            && n_readers == 5
            && contents[0]
                .metadata
                .get("general.architecture")
                .is_some_and(|v| v.to_string().is_ok_and(|arch| arch == "deepseek41"));
        if !external_engram
            && !n_splits.is_empty()
            && n_splits[0] > 0
            && n_readers != n_splits[0] as usize
        {
            candle_core::bail!(
                "Number of GGUF files does not match the number of splits, expected {} files.",
                n_splits[0]
            );
        } else if n_splits.len() == 1 {
            crate::log_info!("GGUF file has been split into {} shards", n_splits[0]);
        }

        let mut all_metadata = HashMap::new();
        for content in &contents {
            all_metadata.extend(content.metadata.clone())
        }

        Ok(Self {
            contents,
            readers,
            all_metadata,
        })
    }

    /// Get all metadatas
    pub fn get_metadata(&self) -> &HashMap<String, Value> {
        &self.all_metadata
    }
}

pub struct ContentMetadata<'a> {
    pub path_prefix: &'a str,
    pub metadata: &'a HashMap<String, gguf_file::Value>,
}

impl ContentMetadata<'_> {
    // Retrieve a prop the struct needs by querying the metadata content:
    pub fn get_value<T: TryFromValue>(&self, field_name: &str) -> Result<T, anyhow::Error> {
        let prop_key = format!("{prefix}.{field_name}", prefix = self.path_prefix);
        let value = self.metadata.get(&prop_key).cloned();

        // Unwrap the inner value of the `Value` enum via trait method,
        // otherwise format error with prop key as context:
        value
            .try_value_into()
            .or_else(|e| anyhow::bail!("`{prop_key}` `{e}`"))
    }

    // Retrieve a prop the struct needs by querying the metadata content:
    pub fn get_option_value<T: TryFromValue>(
        &self,
        field_name: &str,
    ) -> Result<Option<T>, anyhow::Error> {
        let prop_key = format!("{prefix}.{field_name}", prefix = self.path_prefix);
        let value = self.metadata.get(&prop_key).cloned();

        // Unwrap the inner value of the `Value` enum via trait method,
        // otherwise format error with prop key as context:
        value
            .map(|v| {
                v.try_value_into()
                    .or_else(|e| anyhow::bail!("`{prop_key}` `{e}`"))
            })
            .map_or(Ok(None), |res| res.map(Some))
    }

    // Fail early - Catch all missing mandatory keys upfront:
    pub fn has_required_keys(&self, fields: &[&str]) -> Result<()> {
        let mut all_props_are_present = true;

        for field_name in fields {
            let prop_key = format!("{prefix}.{field_name}", prefix = self.path_prefix);

            if !self.metadata.contains_key(&prop_key) {
                all_props_are_present = false;
                crate::log_info!("Expected GGUF metadata to have key: `{prop_key}`");
            }
        }

        anyhow::ensure!(all_props_are_present, "Tokenizer is missing required props");
        Ok(())
    }
}

// These traits below are a workaround for converting candles GGUF `Value` enum type wrapper.
// A better upstream approach would instead be to provide serialize/deserialize support?
pub trait TryFromValue {
    fn try_from_value(value: gguf_file::Value) -> Result<Self, candle_core::Error>
    where
        Self: Sized;
}

use akin::akin;

// Value wrapped types, each has a different conversion method:
// NOTE: Type conversion methods internally bail with "not a <into type> <input value>"
// https://docs.rs/candle-core/latest/candle_core/quantized/gguf_file/enum.Value.html#variants
akin! {
    let &types = [String, bool, f32, f64, i8, i16, i32, i64, u8, u16, u32, u64];
    let &to_type = [
        value.to_string().cloned(),
        value.to_bool(),
        value.to_f32(),
        value.to_f64(),
        value.to_i8(),
        value.to_i16(),
        value.to_i32(),
        value.to_i64(),
        value.to_u8(),
        value.to_u16(),
        value.to_u32(),
        value.to_u64(),
    ];

    impl TryFromValue for *types {
        fn try_from_value(value: gguf_file::Value) -> Result<Self, candle_core::Error> {
            *to_type.or_else(|_| candle_core::bail!("value is not a `*types`"))
        }
    }
}

// Vec<Value> to Vec<T> from above types:
impl<T: TryFromValue> TryFromValue for Vec<T> {
    fn try_from_value(value_vec: gguf_file::Value) -> Result<Self, candle_core::Error> {
        value_vec
            .to_vec()
            .or_else(|_| candle_core::bail!("value is not a `Vec`"))?
            .clone()
            .into_iter()
            .map(|item| T::try_from_value(item))
            .collect()
    }
}

pub trait TryValueInto<T>: Sized {
    fn try_value_into(self) -> Result<T, candle_core::Error>;
}

impl<T: TryFromValue> TryValueInto<T> for gguf_file::Value {
    fn try_value_into(self) -> Result<T, candle_core::Error> {
        T::try_from_value(self)
    }
}

impl<T: TryFromValue> TryValueInto<T> for Option<gguf_file::Value> {
    fn try_value_into(self) -> Result<T, candle_core::Error> {
        match self {
            Some(value) => value.try_value_into(),
            None => candle_core::bail!("Expected `Option<gguf_file::Value>` to contain a value"),
        }
    }
}

struct PropsGGUFTemplate {
    chat_template: Option<String>,
}

impl TryFrom<ContentMetadata<'_>> for PropsGGUFTemplate {
    type Error = anyhow::Error;

    fn try_from(c: ContentMetadata) -> Result<Self, Self::Error> {
        // No required keys

        let props = Self {
            chat_template: c.get_option_value("chat_template")?,
        };

        Ok(props)
    }
}

// Get chat template from GGUF metadata if it exists
pub fn get_gguf_chat_template<R: std::io::Seek + std::io::Read>(
    content: &Content<'_, R>,
) -> Result<Option<String>> {
    let metadata = ContentMetadata {
        path_prefix: "tokenizer",
        metadata: content.get_metadata(),
    };
    let props = PropsGGUFTemplate::try_from(metadata)?;
    Ok(props.chat_template)
}

pub fn load_gguf_info_from_files(paths: &[PathBuf]) -> Result<GGUFInfo> {
    let mut readers = paths
        .iter()
        .map(|p| std::fs::File::open(p).map(std::io::BufReader::new))
        .collect::<std::io::Result<Vec<_>>>()?;
    let mut reader_refs = readers.iter_mut().collect::<Vec<_>>();
    let content = Content::from_readers(&mut reader_refs)?;
    get_gguf_info(&content)
}

pub struct GGUFInfo {
    pub tokenizer: Tokenizer,
    pub bos: Option<String>,
    pub eos: Option<String>,
    pub unk: Option<String>,
    pub pad_token: Option<String>,
    pub context_length: Option<usize>,
    pub chat_template: Option<String>,
}

struct PropsGGUF {
    model: String,
    pre: Option<String>,
    tokens: Vec<String>,
    added_tokens: Option<Vec<String>>,
    scores: Option<Vec<f32>>,
    merges: Option<Vec<String>>,
    unk: Option<u32>,
    eos: Option<u32>,
    bos: Option<u32>,
    pad: Option<u32>,
}

impl TryFrom<ContentMetadata<'_>> for PropsGGUF {
    type Error = anyhow::Error;

    fn try_from(c: ContentMetadata) -> Result<Self, Self::Error> {
        let required = ["model", "tokens", "eos_token_id"];
        c.has_required_keys(&required)?;

        let props = Self {
            model: c.get_value("model")?,
            pre: c.get_value("pre").ok(),
            tokens: c.get_value("tokens")?,
            added_tokens: c.get_value("added_tokens").ok(),
            scores: c.get_value("scores").ok(),
            merges: c.get_value("merges").ok(),
            unk: c.get_value("unknown_token_id").ok(),
            eos: c.get_value("eos_token_id").ok(),
            bos: c.get_value("bos_token_id").ok(),
            pad: c
                .get_value("pad_token_id")
                .or_else(|_| c.get_value("padding_token_id"))
                .ok(),
        };

        Ok(props)
    }
}

pub fn get_gguf_info<R: std::io::Seek + std::io::Read>(
    content: &Content<'_, R>,
) -> Result<GGUFInfo> {
    let chat_template = {
        match get_gguf_chat_template(content) {
            Ok(c) => c,
            _ => None,
        }
    };

    let metadata = ContentMetadata {
        path_prefix: "tokenizer.ggml",
        metadata: content.get_metadata(),
    };
    let md_get = |s: &str| match metadata.metadata.get(s) {
        None => candle_core::bail!("cannot find {s} in metadata"),
        Some(v) => Ok(v),
    };

    let mut context_length = 4096;
    let mut token_types = Vec::<i32>::new();
    for key in metadata.metadata.keys() {
        if key.contains(".context_length") {
            context_length = md_get(key)?.to_u32()?;
        }
        if !key.contains("tokenizer.") && key != "deepseek41.engram.token_map" {
            crate::log_info!("{key} : {:?}", parse_gguf_value(&md_get(key).unwrap()));
        }

        if key.contains("tokenizer.ggml.token_type") {
            for ty in md_get(key)?.to_vec()? {
                token_types.push(ty.to_i32()?);
            }
        }
    }
    let deepseek = md_get("general.architecture")
        .is_ok_and(|v| v.to_string().is_ok_and(|a| a == "deepseek41"));
    let props = PropsGGUF::try_from(metadata)?;
    if deepseek {
        anyhow::ensure!(
            props.model == "gpt2"
                && props.tokens.len() == 129_280
                && props.bos == Some(0)
                && props.eos == Some(1)
                && props.tokens.len() == token_types.len(),
            "Invalid DeepSeek V4.1 GGUF tokenizer"
        );
    }

    for id in [props.bos, props.eos, props.pad, props.unk]
        .into_iter()
        .flatten()
    {
        anyhow::ensure!(
            (id as usize) < props.tokens.len(),
            "GGUF tokenizer ID {id} is out of range"
        );
    }
    let (mut tokenizer, kind) = match props.model.as_str() {
        "llama" | "replit" => unigram_tokenizer(&props)?,
        "gpt2" => bpe_tokenizer(&props, deepseek)?,
        "gemma4" => gemma4_bpe_tokenizer(&props)?,
        other => {
            anyhow::bail!("Tokenizer model `{other}` not supported.");
        }
    };

    let mut num_special_tokens = 0;
    if deepseek {
        // GGUF marks role, reasoning and DSML markers as control tokens, but
        // V4.1 must preserve them on decode even when skipping special tokens.
        let added: Vec<_> = props
            .tokens
            .iter()
            .zip(&token_types)
            .enumerate()
            .filter(|(_, (_, ty))| **ty != 1)
            .map(|(id, (token, _))| {
                let text = (128_799..=128_845).contains(&id);
                let special = !text && !(129_264..=129_270).contains(&id);
                AddedToken::from(token.clone(), special).normalized(text)
            })
            .collect();
        num_special_tokens = added.iter().filter(|t| t.special).count();
        tokenizer.add_tokens(&added);
        anyhow::ensure!(
            tokenizer.get_vocab_size(true) == props.tokens.len(),
            "Incomplete DeepSeek V4.1 GGUF vocabulary"
        );
    } else if token_types.len() == props.tokens.len() {
        let special: Vec<_> = props
            .tokens
            .iter()
            .zip(&token_types)
            .filter(|(_, ty)| **ty != 1)
            .map(|(tk, _)| AddedToken::from(tk.clone(), true))
            .collect();
        num_special_tokens = special.len();
        tokenizer.add_special_tokens(&special);
    }

    crate::log_info!(
        "GGUF tokenizer model is `{model}`, kind: `{kind:?}`, num tokens: {}, num special tokens: {}, num added tokens: {}, num merges: {}, num scores: {}",
        tokenizer.get_vocab_size(true),
        num_special_tokens,
        props.added_tokens.as_ref().map(|x| x.len()).unwrap_or(0),
        props.merges.as_ref().map(|x| x.len()).unwrap_or(0),
        props.scores.as_ref().map(|x| x.len()).unwrap_or(0),
        model = props.model,
    );

    let bos = match props.bos {
        Some(u) => Some(props.tokens[u as usize].clone()),
        _ => None,
    };

    let eos = match props.eos {
        Some(u) => Some(props.tokens[u as usize].clone()),
        _ => None,
    };

    let unk = match props.unk {
        Some(u) => Some(props.tokens[u as usize].clone()),
        _ => None,
    };

    let pad_token = match props.pad {
        Some(u) => Some(props.tokens[u as usize].clone()),
        _ => None,
    };

    Ok(GGUFInfo {
        tokenizer,
        bos,
        eos,
        unk,
        pad_token,
        context_length: Some(context_length as usize),
        chat_template,
    })
}

// TODO: Add support for additional tokenizer models: WordPiece, WordLevel
// https://docs.rs/tokenizers/latest/tokenizers/models/enum.ModelWrapper.html
#[derive(Debug)]
enum TokenizerKind {
    Unigram,
    Bpe,
}

fn bpe_tokenizer(p: &PropsGGUF, deepseek: bool) -> Result<(Tokenizer, TokenizerKind)> {
    // BPE merges have each string item as a space-delimited pair:
    // https://github.com/EricLBuehler/mistral.rs/pull/397#discussion_r1631988370
    let merges = p
        .merges
        .as_ref()
        .ok_or(anyhow::Error::msg("BPE tokenizer must include merges"))?
        .iter()
        .map(|merge| {
            let (a, b) = merge
                .split_once(' ')
                .ok_or_else(|| anyhow::anyhow!("Malformed GGUF BPE merge {merge:?}"))?;
            Ok((a.to_owned(), b.to_owned()))
        })
        .collect::<Result<Vec<_>>>()?;

    let mut vocab = ahash::AHashMap::new();
    // The remaining V4.1 tokens are added in ID order after constructing BPE.
    let base = if deepseek { 128_000 } else { p.tokens.len() };
    for (i, token) in p.tokens.iter().take(base).enumerate() {
        #[allow(clippy::cast_possible_truncation)]
        vocab.insert(token.clone(), i as u32);
    }

    let PropsGGUF { eos, bos, unk, .. } = *p;

    let mut bpe = BpeBuilder::new().vocab_and_merges(vocab, merges);
    if p.pre.as_deref() == Some("inkling2") {
        bpe = bpe.ignore_merges(true);
    }
    if let Some(unk) = unk {
        bpe = bpe.unk_token(p.tokens[unk as usize].to_string());
    };

    let bpe = bpe.build().map_err(anyhow::Error::msg)?;

    let mut tokenizer = TokenizerX::new(
        ModelWrapper::BPE(bpe),
        Some(Decoder::ByteLevel(true, true, true)),
        None,
    )?;

    // V4.1 uses three ordered, isolated splits before byte conversion.
    // Combining them into one alternation changes boundaries for mixed scripts.
    let patterns: &[&str] = if deepseek {
        &[
            r"\p{N}{1,3}",
            r"[一-龥\x{3040}-\x{30ff}]+",
            r##"[!"#$%&'()*+,\-./:;<=>?@\[\\\]^`_{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"##,
        ]
    } else {
        &[bpe_pre_tokenizer_regex(p.pre.as_deref())]
    };
    let mut pre = Vec::new();
    for pattern in patterns {
        let split = Split::new(
            SplitPattern::Regex((*pattern).into()),
            SplitDelimiterBehavior::Isolated,
            false,
        )
        .map_err(anyhow::Error::msg)?;
        pre.push(PreTokenizerWrapper::Split(split));
    }
    pre.push(PreTokenizerWrapper::ByteLevel(ByteLevel::new(
        false, deepseek, false,
    )));
    tokenizer.with_pre_tokenizer(Some(Sequence::new(pre)));
    tokenizer.with_decoder(Some(decoders::byte_level::ByteLevel::new(
        deepseek, deepseek, deepseek,
    )));
    tokenizer.with_post_processor(Some(processors::byte_level::ByteLevel::new(
        deepseek, false, deepseek,
    )));

    for i in [bos, eos, unk] {
        if i.is_some() {
            let tk = p.tokens[i.unwrap() as usize].clone();
            tokenizer.add_special_tokens(&[AddedToken::from(tk.to_string(), true)]);
        }
    }

    Ok((tokenizer, TokenizerKind::Bpe))
}

/// Gemma4: SentencePiece-style BPE ("▁" for spaces, byte fallback, no space prefix),
/// matching HF `tokenizer.json`. Its whitespace Split pre-tokenizer runs after the
/// normalizer has already replaced every space, so it is a no-op and omitted.
fn gemma4_bpe_tokenizer(p: &PropsGGUF) -> Result<(Tokenizer, TokenizerKind)> {
    let merges = p
        .merges
        .as_ref()
        .ok_or(anyhow::Error::msg("gemma4 tokenizer must include merges"))?
        .iter()
        .map(|merge| {
            let (a, b) = merge
                .split_once(' ')
                .ok_or_else(|| anyhow::anyhow!("malformed gemma4 merge `{merge}`"))?;
            Ok((a.to_string(), b.to_string()))
        })
        .collect::<Result<Vec<_>>>()?;

    let mut vocab = ahash::AHashMap::new();
    for (i, token) in p.tokens.iter().enumerate() {
        #[allow(clippy::cast_possible_truncation)]
        vocab.insert(token.clone(), i as u32);
    }

    let mut bpe = BpeBuilder::new()
        .vocab_and_merges(vocab, merges)
        .byte_fallback(true)
        .fuse_unk(true);
    if let Some(unk) = p.unk {
        bpe = bpe.unk_token(p.tokens[unk as usize].to_string());
    }
    let bpe = bpe.build().map_err(anyhow::Error::msg)?;

    let mut tokenizer = TokenizerX::new(
        ModelWrapper::BPE(bpe),
        Some(Decoder::Sequence(vec![
            Decoder::Replace("▁", " "),
            Decoder::ByteFallback,
            Decoder::Fuse,
        ])),
        Some(Normalizer::Replace(" ", "▁")),
    )?;

    for i in [p.bos, p.eos, p.unk].into_iter().flatten() {
        let tk = p.tokens[i as usize].clone();
        tokenizer.add_special_tokens(&[AddedToken::from(tk, true)]);
    }

    Ok((tokenizer, TokenizerKind::Bpe))
}

fn bpe_pre_tokenizer_regex(pre: Option<&str>) -> &'static str {
    match pre {
        Some("inkling2") => concat!(
            r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
            r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
            r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
        ),
        Some("qwen35" | "qwen4") => {
            "(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"
        }
        Some("qwen2") | Some("deepseek-r1-qwen") | Some("kormo") => {
            "(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"
        }
        _ => {
            "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"
        }
    }
}

fn unigram_tokenizer(p: &PropsGGUF) -> Result<(Tokenizer, TokenizerKind)> {
    let PropsGGUF { unk, eos, bos, .. } = *p;
    // Unigram (SentencePiece) default UNK is 0
    let unk = unk.unwrap_or(0);

    // Create the Tokenizer model:
    let model = {
        let vocab: Vec<(String, f64)> = {
            let Some(s) = p.scores.as_ref() else {
                anyhow::bail!(
                    "`llama` unigram tokenizer is missing required metadata `tokenizer.ggml.scores`"
                );
            };
            let scores = s.iter().cloned().map(|f_32| f_32 as f64);

            p.tokens.iter().cloned().zip(scores).collect()
        };

        Unigram::from(vocab, Some(unk as usize), true).map_err(anyhow::Error::msg)?
    };

    // Decoder + Normalizer config reference:
    // https://github.com/EricLBuehler/mistral.rs/pull/389#discussion_r1630620763
    let decoder = Decoder::Sequence(vec![
        Decoder::Replace("▁", " "),
        Decoder::ByteFallback,
        Decoder::Fuse,
        Decoder::Strip(' ', 1, 0),
    ]);

    let normalizer = Normalizer::Sequence(vec![
        Normalizer::Prepend("▁"),
        Normalizer::Replace(" ", "▁"),
    ]);

    let mut tokenizer: Tokenizer = TokenizerX::new(
        ModelWrapper::Unigram(model),
        Some(decoder),
        Some(normalizer),
    )?;

    // Add special tokens (bos, eos, unk):
    for i in [bos, eos, Some(unk)] {
        if i.is_some() {
            let tk = p.tokens[i.unwrap() as usize].clone();
            tokenizer.add_special_tokens(&[AddedToken::from(tk.to_string(), true)]);
        }
    }

    Ok((tokenizer, TokenizerKind::Unigram))
}

// This is a workaround to have a better builder API.
// Upstream `TokenizerBuilder` is difficult to work with:
// https://github.com/huggingface/tokenizers/issues/1549
struct TokenizerX;

impl TokenizerX {
    #[allow(clippy::new_ret_no_self)]
    fn new<'a>(
        model: ModelWrapper,
        decoder: Option<Decoder<'a>>,
        normalizer: Option<Normalizer<'a>>,
    ) -> Result<Tokenizer> {
        let mut tokenizer = Tokenizer::new(model);

        // Handle local enum to remote enum type:
        if let Some(decoder) = decoder {
            let d = DecoderWrapper::try_from(decoder)?;
            tokenizer.with_decoder(Some(d));
        }
        if let Some(normalizer) = normalizer {
            let n: NormalizerWrapper = NormalizerWrapper::try_from(normalizer)?;
            tokenizer.with_normalizer(Some(n));
        }

        Ok(tokenizer)
    }
}

// Convenient alternative to upstream:
// https://docs.rs/tokenizers/latest/tokenizers/decoders/enum.DecoderWrapper.html
enum Decoder<'a> {
    ByteFallback,
    Fuse,
    Replace(&'a str, &'a str),
    Strip(char, usize, usize),
    Sequence(Vec<Self>),
    ByteLevel(bool, bool, bool),
}

// Convert into upstream type wrapped enum variants:
impl TryFrom<Decoder<'_>> for DecoderWrapper {
    type Error = anyhow::Error;

    fn try_from(variant: Decoder) -> Result<Self, Self::Error> {
        let value: DecoderWrapper = match variant {
            Decoder::ByteFallback => ByteFallback::default().into(),
            Decoder::Fuse => Fuse::default().into(),
            Decoder::Replace(pattern, content) => Replace::new(pattern, content)
                .map_err(anyhow::Error::msg)?
                .into(),
            Decoder::Strip(content, start, stop) => Strip::new(content, start, stop).into(),
            Decoder::Sequence(decoders) => {
                let seq = decoders
                    .into_iter()
                    .map(DecoderWrapper::try_from)
                    .collect::<Result<Vec<DecoderWrapper>>>()?;

                decoders::sequence::Sequence::new(seq).into()
            }
            Decoder::ByteLevel(add_prefix_space, trim_offsets, use_regex) => {
                ByteLevel::new(add_prefix_space, trim_offsets, use_regex).into()
            }
        };

        Ok(value)
    }
}

// Convenient alternative to upstream:
// https://docs.rs/tokenizers/latest/tokenizers/normalizers/enum.NormalizerWrapper.html
enum Normalizer<'a> {
    Prepend(&'a str),
    Replace(&'a str, &'a str),
    Sequence(Vec<Self>),
}

impl TryFrom<Normalizer<'_>> for NormalizerWrapper {
    type Error = anyhow::Error;

    fn try_from(variant: Normalizer) -> Result<Self, Self::Error> {
        let value: NormalizerWrapper = match variant {
            Normalizer::Prepend(prepend) => Prepend::new(prepend.to_owned()).into(),
            Normalizer::Replace(pattern, content) => Replace::new(pattern, content)
                .map_err(anyhow::Error::msg)?
                .into(),
            Normalizer::Sequence(decoders) => {
                let seq = decoders
                    .into_iter()
                    .map(NormalizerWrapper::try_from)
                    .collect::<Result<Vec<NormalizerWrapper>>>()?;

                normalizers::Sequence::new(seq).into()
            }
        };

        Ok(value)
    }
}

pub fn undo_tiled_v_heads_first_dim(
    x: &candle_core::Tensor,
    num_k_heads: usize,
    num_v_heads: usize,
    head_dim: usize,
) -> candle_core::Result<candle_core::Tensor> {
    if num_k_heads == num_v_heads {
        return Ok(x.clone());
    }
    let num_v_per_k = num_v_heads / num_k_heads;
    let dims = x.dims().to_vec();
    if dims.is_empty() || dims[0] != num_v_heads * head_dim {
        candle_core::bail!(
            "undo_tiled_v_heads_first_dim expects leading dim {}, got {:?}",
            num_v_heads * head_dim,
            x.shape()
        );
    }
    let mut reshaped = vec![num_v_per_k, num_k_heads, head_dim];
    reshaped.extend_from_slice(&dims[1..]);
    x.reshape(reshaped)?
        .transpose(0, 1)?
        .contiguous()?
        .reshape(dims)
}

pub fn undo_tiled_v_heads_last_dim(
    x: &candle_core::Tensor,
    num_k_heads: usize,
    num_v_heads: usize,
    head_dim: usize,
) -> candle_core::Result<candle_core::Tensor> {
    if num_k_heads == num_v_heads {
        return Ok(x.clone());
    }
    let num_v_per_k = num_v_heads / num_k_heads;
    let dims = x.dims().to_vec();
    let last = *dims.last().ok_or_else(|| {
        candle_core::Error::Msg("undo_tiled_v_heads_last_dim expects non-empty tensor".into())
    })?;
    if last != num_v_heads * head_dim {
        candle_core::bail!(
            "undo_tiled_v_heads_last_dim expects trailing dim {}, got {:?}",
            num_v_heads * head_dim,
            x.shape()
        );
    }
    let split_dim = dims.len() - 1;
    let mut reshaped = dims[..split_dim].to_vec();
    reshaped.extend_from_slice(&[num_v_per_k, num_k_heads, head_dim]);
    x.reshape(reshaped)?
        .transpose(split_dim, split_dim + 1)?
        .contiguous()?
        .reshape(dims)
}

pub fn restore_qwen35_qkv_weight(
    weight: &candle_core::Tensor,
    key_dim: usize,
    num_k_heads: usize,
    num_v_heads: usize,
    head_v_dim: usize,
) -> candle_core::Result<candle_core::Tensor> {
    let q = weight.narrow(0, 0, key_dim)?;
    let k = weight.narrow(0, key_dim, key_dim)?;
    let v = undo_tiled_v_heads_first_dim(
        &weight.narrow(0, key_dim * 2, num_v_heads * head_v_dim)?,
        num_k_heads,
        num_v_heads,
        head_v_dim,
    )?;
    candle_core::Tensor::cat(&[&q, &k, &v], 0)
}

pub fn restore_qwen35_a_log_from_gguf(
    a: &candle_core::Tensor,
) -> candle_core::Result<candle_core::Tensor> {
    a.neg()?.log()
}

#[cfg(test)]
mod tests {
    use super::bpe_pre_tokenizer_regex;

    #[test]
    fn qwen35_gguf_bpe_uses_qwen35_regex() {
        let regex = bpe_pre_tokenizer_regex(Some("qwen35"));
        assert_eq!(regex, bpe_pre_tokenizer_regex(Some("qwen4")));
        assert!(regex.contains("\\p{M}"));
        assert!(regex.contains("(?:'[sS]"));
    }

    #[test]
    fn default_gguf_bpe_regex_stays_generic() {
        let regex = bpe_pre_tokenizer_regex(None);
        assert!(regex.contains("(?i:'s|'t|'re|'ve|'m|'ll|'d)"));
    }
}
