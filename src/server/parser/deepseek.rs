//! V4.1 DSML. A single DSML token is shared by several different tags.
use super::*;

// U+FF5C is intentional. The ASCII pipe spelling is ordinary model text.
pub(super) const DSML_START: &str = "<｜DSML｜ calls>";
pub(super) const DSML_END: &str = "</｜DSML｜ calls>";

/// Return the safe prose length and the offset of a confirmed calls tag.
/// The model's encoding.py consumes two newlines as part of the delimiter.
/// Preserve other whitespace and release partial openers verbatim at EOS.
pub(super) fn opener(text: &str) -> (usize, Option<usize>) {
    if let Some(start) = text.find(DSML_START) {
        let prose = &text[..start];
        return (
            prose.strip_suffix("\n\n").unwrap_or(prose).len(),
            Some(start),
        );
    }
    let end = text
        .rfind('<')
        .filter(|&i| DSML_START.starts_with(&text[i..]))
        .unwrap_or(text.len());
    let held = text[..end]
        .bytes()
        .rev()
        .take(2)
        .take_while(|&b| b == b'\n')
        .count();
    (end - held, None)
}

impl StreamToolParser {
    pub(super) fn complete_dsml(inner: &str) -> bool {
        inner.ends_with("</｜DSML｜ invoke>")
            && Self::has_balanced_xml_tags(inner, "<｜DSML｜ invoke ", "</｜DSML｜ invoke>")
            && inner.matches("<｜DSML｜ parameter ").count()
                == inner.matches("</｜DSML｜ parameter>").count()
    }

    pub(super) async fn parse_dsml(&self, text: &str) -> Vec<ToolCall> {
        // The external parser also accepts bare invocations and partial
        // batches. Never dispatch a truncated tool batch at EOS.
        let Some((prefix, body)) = text.split_once(DSML_START) else {
            return vec![];
        };
        let Some((inner, _)) = body.split_once(DSML_END) else {
            return vec![];
        };
        if !Self::complete_dsml(inner.trim())
            || prefix
                .lines()
                .filter(|l| l.trim_start().starts_with("```"))
                .count()
                % 2
                != 0
            || (!self.detect_tools_in_reasoning
                && prefix
                    .rsplit_once("<think>")
                    .is_some_and(|(_, rest)| !rest.contains("</think>")))
        {
            return vec![];
        }
        let end = prefix.len() + DSML_START.len() + inner.len() + DSML_END.len();
        return self
            .parser
            .parse_complete(&text[prefix.len()..end])
            .await
            .map(|(_, calls)| {
                calls
                    .into_iter()
                    .map(crate::tools::tool_call_from_parser)
                    .collect()
            })
            .unwrap_or_default();
    }
}

/// Use ID terminals only if this tokenizer actually encodes the complete
/// markers as single tokens. A byte-by-byte spelling is ordinary prose.
#[derive(Clone, Copy)]
pub(super) struct ThinkTokens {
    open: u32,
    close: u32,
}

impl ThinkTokens {
    pub(super) fn new(tokenizer: &Tokenizer) -> Option<Self> {
        let single = |marker: &str| {
            let id = tokenizer.token_to_id(marker)?;
            let encoded = tokenizer.encode(marker, false).ok()?;
            (encoded.get_ids() == [id]).then_some(id)
        };
        Some(Self {
            open: single("<think>")?,
            close: single("</think>")?,
        })
    }

    pub(super) fn boundary(self, ids: &[u32], text: &str) -> Option<bool> {
        match text {
            "<think>" if ids.last() == Some(&self.open) => Some(true),
            "</think>" if ids.last() == Some(&self.close) => Some(false),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn native_markers_are_not_text_matches() {
        let model = tokenizers::models::wordlevel::WordLevel::builder()
            .vocab(
                ["<think>", "</think>"]
                    .into_iter()
                    .enumerate()
                    .map(|(i, s)| (s.to_string(), i as u32))
                    .collect(),
            )
            .build()
            .unwrap();
        let tokenizer = Tokenizer::new(model);
        for tools in [true, false] {
            let mut parser = StreamToolParser::new(ModelType::DeepSeekV4, String::new());
            parser.bind_reasoning_tokens(&tokenizer);
            parser.set_detect_tools_in_reasoning(true);
            parser.set_initial_reasoning_end_marker(Some("</think>".to_owned()));
            let mut reasoning = String::new();
            let mut content = String::new();
            for (id, text) in [
                (0, "<think>"),
                (9, "inside"),
                (9, "</thi"),
                (9, "nk>"),
                (1, "</think>"),
                (9, "shown"),
                (9, "<think>"),
                (9, "[THINK]"),
                (9, "\n```"),
                (0, "<think>"),
                (9, "```"),
            ] {
                let (event, channel) = parser.feed(&[id], text, tools).await;
                let StreamResult::Content(delta) = event else {
                    panic!("unexpected call")
                };
                match channel {
                    TextChannel::Assistant => content.push_str(&delta),
                    TextChannel::Reasoning => reasoning.push_str(&delta),
                    _ => panic!("missing native controls"),
                }
            }
            assert_eq!(reasoning, "inside</think>");
            assert_eq!(content, "shown<think>[THINK]\n```<think>```");
            assert!(!parser.in_reasoning());
        }
    }
}
