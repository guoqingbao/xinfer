//! Muse Glimmer's ATEM envelopes can directly follow prose.
use super::*;

pub(super) const ATEM_START: &str = "<atem:function_calls>";
pub(super) const ATEM_END: &str = "</atem:function_calls>";

/// RecipientDecoder emits synthetic thinking tags on these native boundaries.
/// The model can quote the same tags in a message body as ordinary BPE text.
pub(super) struct Recipients {
    message: u32,
    ends: Vec<u32>,
}

impl Recipients {
    pub(super) fn new(tokenizer: &Tokenizer) -> Option<Self> {
        let message = native::single(tokenizer, "<|message|>")?;
        let mut ends = vec![native::single(tokenizer, "<|eom|>")?];
        for end in ["<|eot|>", "<|end_of_text|>"] {
            ends.extend(native::single(tokenizer, end));
        }
        Some(Self { message, ends })
    }

    pub(super) fn reasoning_transition(&self, id: u32, text: &str) -> Option<bool> {
        match text {
            "<think>" if id == self.message => Some(true),
            "</think>" if self.ends.contains(&id) => Some(false),
            _ => None,
        }
    }
}

pub(super) fn opener(text: &str) -> (usize, Option<usize>) {
    let start = text.find(ATEM_START);
    let end = start
        .or_else(|| {
            text.rfind('<')
                .filter(|&i| ATEM_START.starts_with(&text[i..]))
        })
        .unwrap_or(text.len());
    (end, start)
}

impl StreamToolParser {
    pub(super) fn parse_atem(&self, text: &str) -> Vec<ToolCall> {
        // ATEM uses the same invoke/parameter attributes with an XML namespace.
        let xml = text.replace("<atem:", "<").replace("</atem:", "</");
        return parse_minimax_xml_tool_calls(&xml, &self.tools);
    }
}
