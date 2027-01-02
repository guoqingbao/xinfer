use super::ChatCompletionChunk;
use axum::response::sse::Event;
use futures::Stream;
use std::{
    pin::Pin,
    task::{Context, Poll},
};
use tokio::sync::{mpsc, watch};

use crate::core::{engine::StreamItem, StreamDecoder};
use std::sync::Arc;
use tokenizers::Tokenizer;

pub(crate) enum ApiEvent<'a> {
    Token(String, &'a [u32]),
    Done((usize, usize, usize, usize, Option<String>)),
    Error(String),
}

/// Detokenize on the API task, outside the engine lock. A fragment may
/// include several byte tokens, or tokens held by a model's message decoder.
pub(crate) struct ApiStream {
    rx: mpsc::Receiver<StreamItem>,
    tokenizer: Arc<Tokenizer>,
    decoder: StreamDecoder,
    ids: Vec<u32>,
    emitted: bool,
}

impl ApiStream {
    pub(crate) fn new(
        rx: mpsc::Receiver<StreamItem>,
        tokenizer: Arc<Tokenizer>,
        decoder: StreamDecoder,
    ) -> Self {
        Self {
            rx,
            tokenizer,
            decoder,
            ids: Vec::new(),
            emitted: false,
        }
    }

    pub(crate) fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    pub(crate) async fn recv(&mut self) -> Option<ApiEvent<'_>> {
        // select! may cancel this future between two bytes of a character.
        // Clear IDs only after the consumer received the preceding fragment.
        if std::mem::take(&mut self.emitted) {
            self.ids.clear();
        }
        loop {
            match self.rx.recv().await? {
                StreamItem::TokenID(id) => {
                    self.ids.push(id);
                    match self.decoder.step(&self.tokenizer, id) {
                        Ok(Some(text)) => {
                            self.emitted = true;
                            return Some(ApiEvent::Token(text, &self.ids));
                        }
                        Ok(None) => continue,
                        Err(e) => return Some(ApiEvent::Error(e.to_string())),
                    }
                }
                StreamItem::Done(done) => return Some(ApiEvent::Done(done)),
                StreamItem::Error(e) => return Some(ApiEvent::Error(e)),
                _ => {
                    return Some(ApiEvent::Error(
                        "Unexpected event in token ID stream".into(),
                    ))
                }
            }
        }
    }
}

#[derive(PartialEq)]
pub enum StreamingStatus {
    Uninitialized,
    Started,
    Interrupted,
    Stopped,
}
pub enum ChatResponse {
    InternalError(String),
    ValidationError(String),
    ModelError(String),
    Chunk(ChatCompletionChunk),
    Done, //finish flag
}

pub struct Streamer {
    pub rx: mpsc::Receiver<ChatResponse>,
    pub status: StreamingStatus,
    pub disconnect_tx: Option<watch::Sender<bool>>,
}

impl Streamer {
    pub fn new(
        rx: mpsc::Receiver<ChatResponse>,
        disconnect_tx: Option<watch::Sender<bool>>,
    ) -> Self {
        Self {
            rx,
            status: StreamingStatus::Uninitialized,
            disconnect_tx,
        }
    }
}

impl Drop for Streamer {
    fn drop(&mut self) {
        if self.status != StreamingStatus::Stopped {
            if let Some(tx) = self.disconnect_tx.as_ref() {
                let _ = tx.send(true);
            }
        }
    }
}

impl Stream for Streamer {
    type Item = Result<Event, axum::Error>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        if self.status == StreamingStatus::Stopped {
            return Poll::Ready(None);
        }

        match self.rx.poll_recv(cx) {
            Poll::Ready(Some(resp)) => Poll::Ready(Some(self.get_mut().handle_response(resp))),
            Poll::Ready(None) => {
                if self.status == StreamingStatus::Started {
                    self.status = StreamingStatus::Interrupted;
                }
                Poll::Ready(None)
            }
            Poll::Pending => Poll::Pending,
        }
    }
}

impl Streamer {
    fn handle_response(&mut self, resp: ChatResponse) -> Result<Event, axum::Error> {
        match resp {
            ChatResponse::InternalError(e) => Ok(Event::default().data(e)),
            ChatResponse::ValidationError(e) => Ok(Event::default().data(e)),
            ChatResponse::ModelError(e) => Ok(Event::default().data(e)),
            ChatResponse::Chunk(response) => {
                if self.status != StreamingStatus::Started {
                    self.status = StreamingStatus::Started;
                }
                Event::default().json_data(response)
            }
            ChatResponse::Done => {
                self.status = StreamingStatus::Stopped;
                Ok(Event::default().data("[DONE]"))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures::FutureExt;

    #[tokio::test]
    async fn api_stream_keeps_all_ids_across_partial_utf8_and_cancelled_recv() {
        let model = tokenizers::models::wordlevel::WordLevel::builder()
            .vocab(
                ["<0xE2>", "<0x82>", "<0xAC>", "ok"]
                    .into_iter()
                    .enumerate()
                    .map(|(i, s)| (s.to_string(), i as u32))
                    .collect(),
            )
            .build()
            .unwrap();
        let mut tokenizer = Tokenizer::new(model);
        tokenizer.with_decoder(Some(
            tokenizers::decoders::byte_fallback::ByteFallback::default(),
        ));
        let (tx, rx) = mpsc::channel(8);
        let mut stream = ApiStream::new(rx, Arc::new(tokenizer), StreamDecoder::default());
        for id in [0, 1] {
            tx.try_send(StreamItem::TokenID(id)).unwrap();
            assert!(stream.recv().now_or_never().is_none());
        }
        for id in [2, 3] {
            tx.try_send(StreamItem::TokenID(id)).unwrap();
        }
        tx.try_send(StreamItem::Done((0, 0, 0, 4, None))).unwrap();
        assert!(matches!(stream.recv().await,Some(ApiEvent::Token(text,[0,1,2])) if text=="€"));
        assert!(matches!(stream.recv().await,Some(ApiEvent::Token(text,[3])) if text=="ok"));
        assert!(matches!(
            stream.recv().await,
            Some(ApiEvent::Done((_, _, _, 4, _)))
        ));
    }
}
