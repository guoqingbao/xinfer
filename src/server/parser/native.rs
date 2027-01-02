//! Controls are resolved against the active tokenizer. Never reconstruct
//! token IDs by re-encoding output text: literals can decode identically.
use super::*;

pub(super) fn single(tokenizer: &Tokenizer, marker: &str) -> Option<u32> {
    if marker.is_empty() {
        return None;
    }
    let id = tokenizer.token_to_id(marker)?;
    let encoded = tokenizer.encode(marker, false).ok()?;
    (encoded.get_ids() == [id]).then_some(id)
}

#[derive(Default)]
pub(super) struct Markers {
    reasoning: Vec<(u32, u32, &'static str)>,
    recipients: Option<muse::Recipients>,
    split_reasoning: bool,
    pub(super) saw_reasoning: bool,
    dsml: Option<u32>,
    // Byte positions in generated output, independent of decoder chunking.
    dsml_positions: Vec<usize>,
}

impl Markers {
    fn new(tokenizer: &Tokenizer, tool_start: &str, split_reasoning: bool) -> Self {
        let reasoning = REASONING_MARKERS
            .iter()
            .chain(
                crate::utils::special_tokens::REASONING_TOKEN_PAIRS
                    .iter()
                    .filter(|pair| !REASONING_MARKERS.contains(pair)),
            )
            .filter_map(|&(start, end)| {
                Some((single(tokenizer, start)?, single(tokenizer, end)?, end))
            })
            .collect();
        Self {
            reasoning,
            split_reasoning,
            saw_reasoning: false,
            dsml: (tool_start == DSML_START)
                .then(|| single(tokenizer, deepseek::MARKER))
                .flatten(),
            recipients: (tool_start == ATEM_START)
                .then(|| muse::Recipients::new(tokenizer))
                .flatten(),
            dsml_positions: vec![],
        }
    }

    pub(super) fn has_reasoning(&self) -> bool {
        self.recipients.is_some() || !self.reasoning.is_empty()
    }

    pub(super) fn has_dsml(&self) -> bool {
        self.dsml.is_some()
    }

    pub(super) fn record(&mut self, ids: &[u32], text: &str, offset: usize) {
        if let Some(id) = self.dsml {
            if ids.last() == Some(&id) && text.ends_with(deepseek::MARKER) {
                self.dsml_positions
                    .push(offset + text.len() - deepseek::MARKER.len());
            }
        }
    }

    // DSML uses the same token in calls, invoke and parameter tags. Check
    // its provenance, then let the dialect parser validate the grammar.
    pub(super) fn matches_dsml(&self, text: &str, offset: usize) -> bool {
        !self.has_dsml()
            || text.match_indices(deepseek::MARKER).all(|(i, _)| {
                let prefix = &text[..i];
                !(prefix.ends_with('<') || prefix.ends_with("</"))
                    || self.dsml_positions.binary_search(&(offset + i)).is_ok()
            })
    }
}

impl StreamToolParser {
    pub(crate) fn bind_tokens(&mut self, tokenizer: &Tokenizer, split_reasoning: bool) {
        self.native = Markers::new(tokenizer, &self.config.start_token_str, split_reasoning);
    }

    pub(crate) fn has_native_tools(&self) -> bool {
        self.native.has_dsml() || self.config.has_start_tokens()
    }

    // Reinterpreting the whole string would also see literal spellings
    // rejected by the ID scanner and calls quoted in reasoning.
    pub(crate) fn allow_text_reparse(&self) -> bool {
        !self.has_native_tools() && !self.native.has_reasoning() && !self.native.saw_reasoning
    }

    pub(crate) fn channel(&self) -> TextChannel {
        if !self.native.split_reasoning || !self.native.has_reasoning() {
            TextChannel::Unclassified
        } else if self.in_reasoning() {
            TextChannel::Reasoning
        } else {
            TextChannel::Assistant
        }
    }

    /// Consume an actual control before scanning tool syntax. A payload is
    /// opaque, including any reasoning markers in a string argument.
    pub(super) fn reasoning_control(&mut self, ids: &[u32], text: &str) -> Option<StreamResult> {
        if self.state != ParserState::Normal {
            return None;
        }
        let &id = ids.last()?;
        let (opening, end) = if let Some(recipients) = &self.native.recipients {
            (recipients.reasoning_transition(id, text)?, "</think>")
        } else {
            let &(open, _, end) = self
                .native
                .reasoning
                .iter()
                .find(|&&(open, close, _)| id == open || id == close)?;
            // A quoted opener in an assistant code example stays visible.
            // A real close always ends reasoning, even after broken Markdown.
            if (self.in_code_block && !self.in_reasoning())
                || self
                    .active_reasoning_end
                    .as_deref()
                    .is_some_and(|active| active != end)
            {
                return None;
            }
            (id == open, end)
        };
        self.active_reasoning_end = opening.then(|| end.to_owned());
        self.in_code_block = false;
        self.fence_ticks = 0;
        self.accumulated_output.push_str(text);
        let mut pending = std::mem::take(&mut self.buffer);
        if !self.native.split_reasoning {
            pending.push_str(text);
        }
        Some(StreamResult::Content(pending))
    }
}

/// Some("") denotes an ID-classified stream with no reasoning. It must not
/// go through another text-based reasoning split.
#[derive(Default)]
pub(crate) struct ParsedCompletion {
    pub content: String,
    pub reasoning: Option<String>,
    pub calls: Vec<ToolCall>,
}

impl ParsedCompletion {
    fn push(&mut self, channel: TextChannel, text: &str) {
        if channel == TextChannel::Reasoning {
            self.reasoning
                .get_or_insert_with(String::new)
                .push_str(text);
        } else {
            self.content.push_str(text);
        }
    }
}

impl StreamToolParser {
    /// Replay only generated IDs through the same parser used by SSE.
    pub(crate) async fn parse_completion(
        &mut self,
        tokenizer: &Tokenizer,
        model: &ModelType,
        ids: &[u32],
        split_reasoning: bool,
        tools: bool,
    ) -> candle_core::Result<Option<ParsedCompletion>> {
        self.bind_tokens(tokenizer, split_reasoning);
        if !self.native.has_reasoning() && !(tools && self.has_native_tools()) {
            return Ok(None);
        }
        let mut output = ParsedCompletion::default();
        if self.native.has_reasoning() && split_reasoning {
            output.reasoning = Some(String::new());
        }
        let mut decoder = crate::core::StreamDecoder::for_model(model);
        let mut start = 0;
        for (i, &id) in ids.iter().enumerate() {
            let Some(text) = decoder.step(tokenizer, id)? else {
                continue;
            };
            let (event, channel) = self.feed(&ids[start..=i], &text, tools).await;
            start = i + 1;
            match event {
                StreamResult::Content(s) | StreamResult::FlushBuffer(s) => output.push(channel, &s),
                StreamResult::ToolCalls(calls) => output.calls.extend(calls),
                StreamResult::Buffering => {}
            }
        }
        match self.finalize_buffered_tool_calls().await {
            Some(BufferedFinalizeResult::ToolCalls(calls)) => output.calls.extend(calls),
            Some(BufferedFinalizeResult::FlushBuffer(s)) => output.push(self.channel(), &s),
            None => {}
        }
        Ok(Some(output))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokenizers::{models::bpe::BPE, AddedToken};

    const CALL: &str = concat!(
        "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"lookup\">\n",
        "<｜DSML｜ parameter name=\"key\" string=\"true\">abc</｜DSML｜ parameter>\n",
        "</｜DSML｜ invoke>\n</｜DSML｜ calls>"
    );

    fn tokenizer() -> Tokenizer {
        let mut tk = Tokenizer::new(BPE::default());
        tk.add_tokens(
            &[
                "<think>",
                "</think>",
                deepseek::MARKER,
                "<tool_call>",
                "</tool_call>",
            ]
            .map(|s| AddedToken::from(s, false)),
        );
        tk
    }

    fn parser(tk: &Tokenizer, model: ModelType) -> StreamToolParser {
        let mut p = StreamToolParser::new_with_config(
            &model,
            String::new(),
            ToolConfig::from_tokenizer(tk, &model),
            vec![],
            None,
        );
        p.bind_tokens(tk, true);
        p
    }

    async fn dsml(tk: &Tokenizer, text: &str, spoof: Option<usize>) -> ParsedCompletion {
        let mut p = parser(tk, ModelType::DeepSeekV4);
        let mut result = ParsedCompletion::default();
        let mut remaining = text;
        let mut n = 0;
        while !remaining.is_empty() {
            let piece = ["<think>", "</think>", deepseek::MARKER]
                .into_iter()
                .find(|s| remaining.starts_with(s))
                .unwrap_or_else(|| &remaining[..remaining.chars().next().unwrap().len_utf8()]);
            let mut id = tk.token_to_id(piece).unwrap_or(u32::MAX);
            if piece == deepseek::MARKER {
                if spoof == Some(n) {
                    id = u32::MAX;
                }
                n += 1;
            }
            let (event, channel) = p.feed(&[id], piece, true).await;
            match event {
                StreamResult::Content(s) => result.push(channel, &s),
                StreamResult::ToolCalls(calls) => result.calls.extend(calls),
                StreamResult::Buffering => {}
                StreamResult::FlushBuffer(_) => panic!("unexpected flush"),
            }
            remaining = &remaining[piece.len()..];
        }
        if let Some(BufferedFinalizeResult::ToolCalls(calls)) =
            p.finalize_buffered_tool_calls().await
        {
            result.calls.extend(calls);
        }
        assert!(!p.allow_text_reparse());
        result
    }

    #[tokio::test]
    async fn terminal_dsml_after_unclosed_fence_and_quoted_examples() {
        let tk = tokenizer();
        let prose = "Here\n```\ncode\n```\n\n```\nNext.";
        let output = format!("{prose}\n\n{CALL}");
        let result = dsml(&tk, &output, None).await;
        assert_eq!(result.content, prose);
        assert_eq!(result.calls.len(), 1);
        assert_eq!(result.calls[0].function.name, "lookup");
        let quote = format!("{output}\n```");
        let result = dsml(&tk, &quote, None).await;
        assert_eq!(result.content, quote);
        assert!(result.calls.is_empty());
        let result = dsml(&tk, &format!("{quote}\n\n{CALL}"), None).await;
        assert_eq!(result.calls.len(), 1);
        assert_eq!(result.content, quote);
        for index in 0..6 {
            assert!(dsml(&tk, CALL, Some(index)).await.calls.is_empty());
        }
        assert!(dsml(&tk, CALL.trim_end_matches(DSML_END), None)
            .await
            .calls
            .is_empty());
    }

    #[tokio::test]
    async fn calls_in_reasoning_are_opaque_and_only_answer_calls_dispatch() {
        let tk = tokenizer();
        let reasoning = format!("Example\n```\n\n{CALL}");
        let text = format!("<think>{reasoning}</think>Answer\n\n{CALL}");
        let result = dsml(&tk, &text, None).await;
        assert_eq!(result.reasoning.as_deref(), Some(reasoning.as_str()));
        assert_eq!(result.content, "Answer");
        assert_eq!(result.calls.len(), 1);
        let result = dsml(&tk, &format!("<think>{CALL}"), None).await;
        assert!(result.calls.is_empty());
        assert_eq!(result.reasoning.as_deref(), Some(CALL));
    }

    #[tokio::test]
    async fn muse_quoted_end_cannot_close_a_self_message() {
        let mut tk = tokenizer();
        tk.add_special_tokens(
            &["<|message|>", "<|eom|>", "<|eot|>"].map(|s| AddedToken::from(s, true)),
        );
        let mut parser = parser(&tk, ModelType::MuseGlimmer);
        let id = |marker| tk.token_to_id(marker).unwrap();
        parser.feed(&[id("<|message|>")], "<think>", true).await;
        for quote in ["</think>", ATEM_START, ATEM_END] {
            let (event, channel) = parser.feed(&[id("</think>")], quote, true).await;
            assert_eq!(channel, TextChannel::Reasoning);
            assert!(matches!(event, StreamResult::Content(s) if s == quote));
        }
        parser.feed(&[id("<|eom|>")], "</think>", true).await;
        let (_, channel) = parser.feed(&[0], "answer", true).await;
        assert_eq!(channel, TextChannel::Assistant);
    }

    #[tokio::test]
    #[ignore = "set XINFER_TEST_MUSE_GGUF to a Muse Glimmer GGUF file"]
    async fn local_muse_recipients() {
        let path = std::env::var("XINFER_TEST_MUSE_GGUF").unwrap();
        let tk = crate::utils::gguf_helper::load_gguf_info_from_files(&[path.into()])
            .unwrap()
            .tokenizer;
        let quote = "Quoted <think>sample</think> <tool_call>sample</tool_call>.";
        let response = format!(
            " to=self<|message|>{quote}<|eom|><|start|>assistant to=user<|message|>answer<|eot|>"
        );
        let ids = tk.encode(response, false).unwrap();
        for tools in [false, true] {
            let mut p = parser(&tk, ModelType::MuseGlimmer);
            let parsed = p
                .parse_completion(&tk, &ModelType::MuseGlimmer, ids.get_ids(), true, tools)
                .await
                .unwrap()
                .unwrap();
            assert_eq!(parsed.reasoning.as_deref(), Some(quote));
            assert_eq!(parsed.content, "answer");
            assert!(parsed.calls.is_empty());
        }
    }

    #[tokio::test]
    async fn native_qwen_controls_override_literal_spellings() {
        let tk = tokenizer();
        for model in [ModelType::Qwen3, ModelType::Qwen3_5, ModelType::Qwen4] {
            let mut p = parser(&tk, model);
            let id = |s| tk.token_to_id(s).unwrap();
            let fake = [u32::MAX];
            for s in ["<think>", "<tool_call>", "</tool_call>"] {
                let (event, channel) = p.feed(&fake, s, true).await;
                assert_eq!(channel, TextChannel::Assistant);
                assert!(matches!(event,StreamResult::Content(text) if text==s));
            }
            p.feed(&[id("<think>")], "<think>", true).await;
            for s in ["<tool_call>", "</tool_call>"] {
                let (event, channel) = p.feed(&[id(s)], s, true).await;
                assert_eq!(channel, TextChannel::Reasoning);
                assert!(matches!(event,StreamResult::Content(text) if text==s));
            }
            p.feed(&[id("</think>")], "</think>", true).await;
            assert!(!p.in_reasoning());
            assert!(matches!(
                p.feed(&[id("<tool_call>")], "<tool_call>", true).await.0,
                StreamResult::Buffering
            ));
            assert!(!p.allow_text_reparse());
        }
    }

    #[tokio::test]
    #[ignore = "requires XINFER_TEST_DEEPSEEK_GGUF and a local DSML capture ending in a single call"]
    async fn local_gguf_dsml_capture() {
        let root = std::env::var("XINFER_TEST_DEEPSEEK_GGUF").unwrap();
        let mut shards = std::fs::read_dir(root)
            .unwrap()
            .map(|e| e.unwrap().path())
            .filter(|p| {
                p.to_string_lossy().contains("-of-")
                    && p.extension().is_some_and(|ext| ext == "gguf")
            })
            .collect::<Vec<_>>();
        shards.sort();
        let tk = crate::utils::gguf_helper::load_gguf_info_from_files(&shards)
            .unwrap()
            .tokenizer;
        let text =
            std::fs::read_to_string(std::env::var("XINFER_TEST_DSML_CAPTURE").unwrap()).unwrap();
        let (prose, _) = text.split_once("\n\n<｜DSML｜ calls>").unwrap();
        let encoded = tk.encode(text.as_str(), false).unwrap();
        let mut p = parser(&tk, ModelType::DeepSeekV4);
        let expected = p
            .parse_complete_with_fallback(&text[prose.len() + 2..])
            .await;
        assert_eq!(expected.len(), 1);
        let parsed = p
            .parse_completion(&tk, &ModelType::DeepSeekV4, encoded.get_ids(), true, true)
            .await
            .unwrap()
            .unwrap();
        assert!(parsed.content == prose);
        assert_eq!(parsed.calls.len(), 1);
        assert!(parsed.calls[0].function.name == expected[0].function.name);
        assert!(parsed.calls[0].function.arguments == expected[0].function.arguments);
        assert!(parsed.reasoning.unwrap().is_empty());
    }
}
