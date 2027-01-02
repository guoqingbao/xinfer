//! Keep template controls distinct from identical text in message data.
//! Only tokenizers with byte coverage that can represent every added token as
//! ordinary text can use this path. Build the plain encoder once per model.
use super::*;
use std::{borrow::Cow, collections::HashSet};
use tokenizers::{
    processors::{template::Template, PostProcessorWrapper},
    AddedVocabulary, DecoderWrapper, ModelWrapper,
};

#[derive(Debug)]
pub(super) struct Segments {
    plain: Tokenizer,
    markers: Regex,
    reserved: HashSet<u32>,
}

impl Segments {
    pub(super) fn new(tokenizer: &Tokenizer) -> Option<Arc<Self>> {
        // Directly appending control IDs is only valid for processors that
        // never inject BOS/EOS or change IDs at region boundaries.
        let ModelWrapper::BPE(bpe) = tokenizer.get_model() else {
            return None;
        };
        let byte_coverage = match tokenizer.get_decoder() {
            Some(DecoderWrapper::ByteLevel(_)) => true,
            // Gemma uses a space normalizer and a byte fallback decoder.
            Some(DecoderWrapper::Sequence(_)) => bpe.byte_fallback,
            _ => false,
        };
        let identity = match tokenizer.get_post_processor() {
            None | Some(PostProcessorWrapper::ByteLevel(_)) => true,
            Some(PostProcessorWrapper::Template(t)) => t.single == Template::try_from("$A").ok()?,
            _ => false,
        };
        if !byte_coverage
            || !identity
            || tokenizer.get_truncation().is_some()
            || tokenizer.get_padding().is_some()
        {
            return None;
        }
        let added = tokenizer.get_added_tokens_decoder();
        if added.is_empty()
            || added.values().any(|t| {
                t.single_word
                    || t.lstrip
                    || t.rstrip
                    || t.content.chars().count() < 2
                    || !(t.special || should_escape_marker(&t.content) || t.content == "/nothink")
            })
        {
            return None;
        }
        let reserved: HashSet<_> = added.keys().copied().collect();
        let mut plain = tokenizer.clone();
        plain.with_added_vocabulary(AddedVocabulary::new());
        let mut patterns = Vec::with_capacity(added.len());
        for (id, marker) in added {
            let text = marker.content.as_str();
            let encoded = plain.encode_fast(text, false).ok()?;
            if tokenizer.token_to_id(text) != Some(id)
                || encoded.get_ids().iter().any(|id| reserved.contains(id))
                || plain.decode(encoded.get_ids(), false).ok()? != text
            {
                return None;
            }
            patterns.push(marker.content);
        }
        patterns.sort_by_key(|s| std::cmp::Reverse(s.len()));
        let pattern = patterns
            .iter()
            .map(|s| regex::escape(s))
            .collect::<Vec<_>>()
            .join("|");
        let markers = Regex::new(&pattern).ok()?;
        Some(Arc::new(Self {
            plain,
            markers,
            reserved,
        }))
    }
}

/// A request-local separator interrupts only literal marker spellings
/// while Jinja combines and reorders fields. Never tokenize the separator.
pub(super) struct Literals {
    encoder: Arc<Segments>,
    separator: String,
}

impl Literals {
    pub(super) fn new(encoder: &Arc<Segments>) -> Self {
        Self {
            encoder: encoder.clone(),
            separator: format!("__{}__", uuid::Uuid::new_v4().as_u128()),
        }
    }

    pub(super) fn protect(&self, text: &mut String, preserve: &[String]) {
        let replaced = self
            .encoder
            .markers
            .replace_all(text, |caps: &regex::Captures<'_>| {
                let marker = &caps[0];
                if preserve.iter().any(|p| p == marker) {
                    return marker.to_owned();
                }
                let (first, rest) = marker.split_at(marker.chars().next().unwrap().len_utf8());
                format!("{first}{}{rest}", self.separator)
            });
        if let Cow::Owned(s) = replaced {
            *text = s;
        }
    }

    pub(super) fn json(&self, value: &mut serde_json::Value) {
        match value {
            serde_json::Value::String(s) => self.protect(s, &[]),
            serde_json::Value::Array(items) => items.iter_mut().for_each(|v| self.json(v)),
            serde_json::Value::Object(map) => self.map(map),
            _ => {}
        }
    }

    fn map(&self, map: &mut serde_json::Map<String, serde_json::Value>) {
        for (mut key, mut value) in std::mem::take(map) {
            self.protect(&mut key, &[]);
            self.json(&mut value);
            map.insert(key, value);
        }
    }

    pub(super) fn tools(&self, tools: &[Tool]) -> Vec<Tool> {
        let mut tools = tools.to_vec();
        for tool in &mut tools {
            let function = &mut tool.function;
            self.protect(&mut function.name, &[]);
            if let Some(s) = &mut function.description {
                self.protect(s, &[]);
            }
            if let Some(schema) = &mut function.parameters {
                self.json(schema);
            }
            self.map(&mut function.extra);
        }
        tools
    }
}

pub(crate) struct RenderedPrompt {
    pub(super) marked: String,
    pub(super) literals: Option<Literals>,
}

impl RenderedPrompt {
    pub(crate) fn direct(text: String) -> Self {
        Self {
            marked: text,
            literals: None,
        }
    }

    /// Apply generation-suffix trimming before restoring literal spellings.
    pub(crate) fn trim_suffix(&mut self, trim: impl FnOnce(&str) -> usize) {
        self.marked.truncate(trim(&self.marked));
    }

    pub(crate) fn into_text(self) -> String {
        match self.literals {
            Some(lit) => self.marked.replace(&lit.separator, ""),
            None => self.marked,
        }
    }

    pub(crate) fn encode(
        self,
        native: &Tokenizer,
        add_special: bool,
    ) -> candle_core::Result<(String, Vec<u32>)> {
        let Some(lit) = self
            .literals
            .filter(|lit| self.marked.contains(&lit.separator))
        else {
            let ids = native
                .encode_fast(self.marked.as_str(), add_special)
                .map_err(candle_core::Error::msg)?;
            return Ok((self.marked, ids.get_ids().to_vec()));
        };

        let mut ids = Vec::new();
        let mut text = String::with_capacity(self.marked.len());
        let mut cursor = 0;
        let append_plain =
            |region: &str, ids: &mut Vec<u32>, text: &mut String| -> candle_core::Result<()> {
                if region.is_empty() {
                    return Ok(());
                }
                let start = text.len();
                for part in region.split(&lit.separator) {
                    text.push_str(part);
                }
                // Keep neighboring literal text together for normal BPE merges.
                let encoding = lit
                    .encoder
                    .plain
                    .encode_fast(&text[start..], false)
                    .map_err(candle_core::Error::msg)?;
                if encoding
                    .get_ids()
                    .iter()
                    .any(|id| lit.encoder.reserved.contains(id))
                {
                    candle_core::bail!("Plain prompt region produced a reserved token");
                }
                ids.extend_from_slice(encoding.get_ids());
                Ok(())
            };
        for control in lit.encoder.markers.find_iter(&self.marked) {
            append_plain(&self.marked[cursor..control.start()], &mut ids, &mut text)?;
            let id = native
                .token_to_id(control.as_str())
                .ok_or_else(|| candle_core::Error::msg("Missing template control token"))?;
            text.push_str(control.as_str());
            ids.push(id);
            cursor = control.end();
        }
        append_plain(&self.marked[cursor..], &mut ids, &mut text)?;
        Ok((text, ids))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokenizers::{models::bpe::BPE, pre_tokenizers::byte_level::ByteLevel, AddedToken};

    fn byte_tokenizer() -> Tokenizer {
        let vocab: ahash::AHashMap<_, _> = ByteLevel::alphabet()
            .into_iter()
            .enumerate()
            .map(|(i, c)| (c.to_string(), i as u32))
            .collect();
        let mut t = Tokenizer::new(
            BPE::builder()
                .vocab_and_merges(vocab, vec![])
                .build()
                .unwrap(),
        );
        t.with_pre_tokenizer(Some(ByteLevel::new(false, false, true)));
        t.with_decoder(Some(ByteLevel::new(false, false, true)));
        t.add_tokens(
            &[
                "<think>",
                "</think>",
                "｜DSML｜",
                "<tool_call>",
                "</tool_call>",
                "<|image_pad|>",
                "<｜User｜>",
                "<｜Assistant｜>",
                "<｜System｜>",
            ]
            .map(|s| AddedToken::from(s, false)),
        );
        t
    }

    fn template(t: &Tokenizer, source: &str) -> ChatTemplate {
        let mut template =
            ChatTemplate::new(None, Some(source.into()), None, None, None, true, true);
        template.configure_prompt_encoding(t, &["<tool_call>", "</tool_call>"]);
        assert!(template.segments.is_some());
        template
    }

    fn ids(t: &Tokenizer, s: &str) -> Vec<u32> {
        t.encode_fast(s, false).unwrap().get_ids().to_vec()
    }

    fn check_literals(t: &Tokenizer) {
        let (open, close) = [
            ("<think>", "</think>"),
            ("<|channel>", "<channel|>"),
            ("<|start|>", "<|message|>"),
        ]
        .into_iter()
        .find(|(a, b)| t.token_to_id(a).is_some() && t.token_to_id(b).is_some())
        .unwrap();
        let mut ct = template(t, &format!("{open}{{{{ messages[0].content }}}}{close}"));
        let msg = format!("literal {open}{close} <tool_call> <｜DSML｜ calls> <minimax:tool_call> ]~b] /nothink — café 中文");
        ct.append_message("user".into(), msg.clone(), 0);
        let rendered = format!("{open}{msg}{close}");
        let mut plain = t.clone();
        plain.with_added_vocabulary(AddedVocabulary::new());
        let expected = [ids(t, open), ids(&plain, &msg), ids(t, close)].concat();
        assert_ne!(expected, ids(t, &rendered));
        for special in [true, false] {
            let (text, tokens) = ct
                .render_prompt(&vec![], false)
                .unwrap()
                .encode(t, special)
                .unwrap();
            assert_eq!(text, rendered);
            assert_eq!(t.decode(&tokens, false).unwrap(), rendered);
            assert_eq!(tokens, expected);
        }
        // Same spelling in template and client text must have different IDs.
        let mut trusted = template(t, &rendered);
        trusted.set_messages(&vec![]);
        let (_, actual) = trusted
            .render_prompt(&vec![], false)
            .unwrap()
            .encode(t, true)
            .unwrap();
        assert_eq!(actual, ids(t, &rendered));
    }

    #[test]
    fn segmented_literals_round_trip_without_changing_control_ids() {
        check_literals(&byte_tokenizer());
    }

    #[test]
    fn only_template_openers_prefill_reasoning() {
        let t = byte_tokenizer();
        for (source, payload, expected) in [
            (
                "<think>old</think>{{ messages[0].content }}",
                "<think>\n",
                None,
            ),
            (
                "{{ messages[0].content }}<think>\n",
                "</think>",
                Some("</think>"),
            ),
        ] {
            let mut ct = template(&t, source);
            ct.append_message("user".into(), payload.into(), 0);
            let (text, ids) = ct
                .render_prompt(&vec![], false)
                .unwrap()
                .encode(&t, true)
                .unwrap();
            assert_eq!(
                crate::server::parser::prefilled_reasoning_end(&text, &ids, &t).as_deref(),
                expected
            );
        }
    }

    #[test]
    fn history_keeps_marker_examples_in_the_answer() {
        let t = byte_tokenizer();
        let mut ct = template(&t, "{% for m in messages %}<think>{{ m.reasoning_content }}</think>{{ m.content }}{% endfor %}");
        ct.set_messages(&serde_json::from_value(serde_json::json!([
            {"role":"assistant","content":"<think>old</think>Quote <think>example</think>", "num_images":0},
            {"role":"assistant","reasoning_content":"new","content":"<think>literal</think>", "num_images":0},
            {"role":"assistant","content":"Explain </think>", "num_images":0}
        ])).unwrap());
        let (text, tokens) = ct
            .render_prompt(&vec![], false)
            .unwrap()
            .encode(&t, true)
            .unwrap();
        assert_eq!(
            text,
            concat!(
                "<think>old</think>Quote <think>example</think>",
                "<think>new</think><think>literal</think>",
                "<think></think>Explain </think>"
            )
        );
        assert_eq!(t.decode(&tokens, false).unwrap(), text);
        assert_eq!(
            tokens
                .into_iter()
                .filter(|id| *id >= 256)
                .collect::<Vec<_>>(),
            ids(&t, &"<think></think>".repeat(3))
        );
    }

    #[test]
    fn protect_tool_data_and_keep_the_structured_envelope() {
        let t = byte_tokenizer();
        let source = concat!(
            "{{ tools[0].function.description }}{{ tools[0].function.parameters.properties.x.description }}",
            "{% for m in messages %}{{ m.content }}{% if m.role == 'assistant' %}",
            "<think>{{ m.reasoning_content }}</think><tool_call>{{ m.tool_calls[0].function.arguments.text }}</tool_call>",
            "{% endif %}{% endfor %}");
        let mut ct = template(&t, source);
        ct.set_messages(
            &serde_json::from_value(serde_json::json!([
                {"role":"system","content":"<think>","num_images":0},
                {"role":"user","content":"<tool_call>","num_images":0},
                {"role":"assistant","content":"","reasoning_content":"</think>","num_images":0,
                 "tool_calls":[{"function":{"name":"lookup","arguments":{"text":"</tool_call>"}}}]},
                {"role":"tool","content":"｜DSML｜","num_images":0}
            ]))
            .unwrap(),
        );
        let tools = vec![crate::tools::function_tool("lookup", "<think>")
            .parameters_schema(serde_json::json!({"properties":{"x":{"description":"｜DSML｜"}}}))
            .build()];
        let (text, tokens) = ct
            .render_prompt(&tools, false)
            .unwrap()
            .encode(&t, true)
            .unwrap();
        assert_eq!(
            text,
            concat!(
                "<think>｜DSML｜<think><tool_call><think></think></think>",
                "<tool_call></tool_call></tool_call>｜DSML｜"
            )
        );
        assert_eq!(t.decode(&tokens, false).unwrap(), text);
        let controls: Vec<_> = tokens.into_iter().filter(|id| *id >= 256).collect();
        assert_eq!(controls, ids(&t, "<think></think><tool_call></tool_call>"));
    }

    #[test]
    fn only_image_messages_keep_expanded_image_controls() {
        let t = byte_tokenizer();
        let mut ct = template(&t, "{{ messages[0].content }}{{ messages[1].content }}");
        ct.set_preserve_tokens(vec!["<|image_pad|>".into()]);
        for images in [0, 1] {
            ct.append_message("user".into(), "<|image_pad|><think>".into(), images);
        }
        let (text, tokens) = ct
            .render_prompt(&vec![], false)
            .unwrap()
            .encode(&t, true)
            .unwrap();
        assert_eq!(t.decode(&tokens, false).unwrap(), text);
        assert_eq!(
            tokens
                .into_iter()
                .filter(|id| *id >= 256)
                .collect::<Vec<_>>(),
            ids(&t, "<|image_pad|>")
        );
    }

    #[test]
    fn unsupported_tokenizer_keeps_existing_escape_path() {
        let mut t = byte_tokenizer();
        t.add_tokens(&[AddedToken::from("ordinary", false)]);
        let mut ct = ChatTemplate::new(
            None,
            Some("{{ messages[0].content }}".into()),
            None,
            None,
            None,
            true,
            true,
        );
        ct.configure_prompt_encoding(&t, &[]);
        assert!(ct.segments.is_none());
        ct.append_message("user".into(), "<think>".into(), 0);
        let (text, tokens) = ct
            .render_prompt(&vec![], false)
            .unwrap()
            .encode(&t, true)
            .unwrap();
        assert_eq!(text, "<\u{200C}think>");
        assert!(!tokens.contains(&t.token_to_id("<think>").unwrap()));
    }

    #[test]
    #[ignore = "set XINFER_TEST_SEGMENT_TOKENIZERS to tokenizer.json paths or GGUF directories"]
    fn local_segment_tokenizers() {
        let paths = std::env::var_os("XINFER_TEST_SEGMENT_TOKENIZERS").unwrap();
        for path in std::env::split_paths(&paths) {
            eprintln!("Checking {}", path.display());
            let (t, jinja) = if path.is_dir() {
                let mut files = std::fs::read_dir(path)
                    .unwrap()
                    .map(|e| e.unwrap().path())
                    .filter(|p| {
                        p.to_string_lossy().contains("-of-")
                            && p.extension().is_some_and(|s| s == "gguf")
                    })
                    .collect::<Vec<_>>();
                files.sort();
                let info = crate::utils::gguf_helper::load_gguf_info_from_files(&files).unwrap();
                (info.tokenizer, info.chat_template)
            } else if path.extension().is_some_and(|e| e == "gguf") {
                let info = crate::utils::gguf_helper::load_gguf_info_from_files(&[path]).unwrap();
                (info.tokenizer, info.chat_template)
            } else {
                let dir = path.parent().unwrap();
                let jinja = std::fs::read_to_string(dir.join("chat_template.jinja"))
                    .ok()
                    .or_else(|| {
                        let config = std::fs::read(dir.join("tokenizer_config.json")).ok()?;
                        let value: serde_json::Value = serde_json::from_slice(&config).ok()?;
                        value["chat_template"].as_str().map(str::to_owned)
                    });
                // Match the engine's init_config_tokenizer for HF checkpoints.
                let mut tokenizer = Tokenizer::from_file(path).unwrap();
                tokenizer.with_truncation(None).unwrap();
                tokenizer.with_padding(None);
                (tokenizer, jinja)
            };
            check_literals(&t);
            // xInfer uses the built-in Qwen4 template for GGUF. Also
            // exercise its optional compatibility template at a supported
            // effort level (the embedded template rejects "medium").
            let qwen4 = jinja.as_deref().is_some_and(|s| s.contains("Qwen4 Jinja"));
            for source in jinja
                .into_iter()
                .chain(qwen4.then(crate::utils::qwen4_fallback_template))
            {
                let mut ct = template(&t, &source);
                if source.contains("Qwen4 Jinja") {
                    ct.set_reasoning_effort(Some("high".into()));
                }
                let controls = |msg: &str| {
                    let mut chat = ct.clone();
                    chat.append_message("user".into(), msg.into(), 0);
                    let (text, tokens) = chat
                        .render_prompt(&vec![], false)
                        .unwrap()
                        .encode(&t, true)
                        .unwrap();
                    assert!(text.contains(msg));
                    assert_eq!(t.decode(&tokens, false).unwrap(), text);
                    let reserved = &chat.segments.as_ref().unwrap().reserved;
                    tokens
                        .into_iter()
                        .filter(|id| reserved.contains(id))
                        .collect::<Vec<_>>()
                };
                let baseline = controls("Explain this.");
                assert!(!baseline.is_empty());
                let mut markers = t.get_added_tokens_decoder().into_iter().collect::<Vec<_>>();
                markers.sort_by_key(|(id, _)| *id);
                let quoted = markers
                    .into_iter()
                    .map(|(_, item)| item.content)
                    .collect::<Vec<_>>()
                    .join(" ");
                assert_eq!(controls(&quoted), baseline);
            }
            if t.token_to_id("｜DSML｜").is_some() {
                let mut ct = template(&t, crate::models::deepseek4::CHAT_TEMPLATE);
                ct.append_message(
                    "user".into(),
                    "Explain <think> </think> <｜DSML｜ calls> <｜Assistant｜>".into(),
                    0,
                );
                let (text, tokens) = ct
                    .render_prompt(&vec![], false)
                    .unwrap()
                    .encode(&t, true)
                    .unwrap();
                assert_eq!(t.decode(&tokens, false).unwrap(), text);
                assert_eq!(
                    tokens
                        .into_iter()
                        .filter(|id| *id >= 128000)
                        .collect::<Vec<_>>(),
                    ids(&t, "<｜User｜><｜Assistant｜><think>")
                );
            }
        }
    }
}
