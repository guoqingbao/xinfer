//! Muse Glimmer's ATEM envelopes can directly follow prose.
use super::*;

pub(super) const ATEM_START: &str = "<atem:function_calls>";
pub(super) const ATEM_END: &str = "</atem:function_calls>";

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
