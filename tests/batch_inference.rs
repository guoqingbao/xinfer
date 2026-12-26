//! Scheduler checks use a local dummy runner. The model test is opt-in.
#![cfg(not(feature = "python"))]
mod common;

use candle_core::Result;
use parking_lot::RwLock;
use std::sync::Arc;
use xinfer::core::{runner::RunnerType, scheduler::Scheduler, sequence::Sequence};
use xinfer::utils::config::{Config, SamplingParams};

fn scheduler(blocks: usize, chunk: usize) -> Scheduler {
    let mut cfg = common::build_econfig();
    cfg.prefill_chunk_size = chunk;
    cfg.num_blocks = blocks;
    cfg.block_size = 4;
    cfg.max_model_len = Some(8192);
    cfg.max_num_batched_tokens = 4096;
    cfg.max_num_parallel_reqs = 4;
    cfg.prefix_cache = Some(false);
    let config: Config = serde_json::from_value(serde_json::json!({
        "num_attention_heads": 4, "num_key_value_heads": 2, "max_position_embeddings": 8192,
        "hidden_size": 128, "num_hidden_layers": 2, "rms_norm_eps": 1e-6,
        "hidden_act": "silu", "eos_token_id": 42
    }))
    .unwrap();
    Scheduler::new(
        Arc::new(RwLock::new(RunnerType::Process(Vec::new()))),
        &cfg,
        &config,
    )
}

fn request(length: usize, max_tokens: usize) -> Sequence {
    Sequence::new(
        vec![1; length],
        4,
        SamplingParams::new_with_max_tokens(max_tokens),
        &None,
        -1,
    )
}

#[test]
fn limit_stops_on_last_token_and_releases_full_cache() -> Result<()> {
    let mut s = scheduler(2, 1024);
    s.add(request(3, 1));
    s.add(request(3, 2));
    let (ids, prefill) = s.schedule()?;
    assert!(prefill);
    s.postprocess(&ids, &[vec![3], vec![4]]);
    assert!(s.get_running(0).unwrap().is_finished());
    assert_eq!(s.get_running(0).unwrap().output_ids, [3]);
    s.clear_finished();
    assert_eq!(s.schedule()?, (vec![0], false));
    s.postprocess(&[0], &[vec![5, 6, 7]]);
    assert_eq!(s.get_running(0).unwrap().output_ids, [4, 5]);
    s.clear_finished();
    assert!(s.is_finished());
    assert_eq!(s.block_manager.get_num_free_blocks(), 2);
    Ok(())
}

#[test]
#[cfg(not(feature = "cuda"))]
fn kv_exhaustion_releases_only_newest_blocked_row() -> Result<()> {
    let mut s = scheduler(2, 1024);
    let first = s.add(request(4, 4));
    let second = s.add(request(4, 4));
    let (ids, prefill) = s.schedule()?;
    assert!(prefill);
    assert_eq!(ids.len(), 2);
    s.postprocess(&ids, &[vec![3], vec![4]]);
    assert!(s.schedule()?.0.is_empty());
    assert_eq!(s.take_pending_runner_releases(), [second]);
    s.cancel(second);
    assert_eq!(s.schedule()?, (vec![0], false));
    assert_eq!(s.get_running(0).unwrap().id, first);
    s.cancel(first);
    assert_eq!(s.block_manager.get_num_free_blocks(), 2);
    Ok(())
}

#[test]
fn eos_and_stop_are_excluded_and_speculative_tail_is_discarded() -> Result<()> {
    let mut s = scheduler(4, 1024);
    let mut row = request(2, 8);
    row.sampling_params.stop_token_ids = Some(vec![vec![6, 7]]);
    row.sampling_params.stop_sequences = Some(vec!["stop".into()]);
    s.add(row);
    s.add(request(2, 4));
    let (ids, _) = s.schedule()?;
    s.postprocess(&ids, &[vec![6, 7, 8], vec![42, 2]]);
    assert_eq!(s.get_running(0).unwrap().output_ids, [6]);
    assert_eq!(
        s.get_running(0).unwrap().stop_sequence.as_deref(),
        Some("stop")
    );
    assert!(s.get_running(1).unwrap().output_ids.is_empty());
    assert_eq!(s.block_manager.get_num_free_blocks(), 4);
    Ok(())
}

#[test]
fn chunked_prefill_compacts_rows_and_leaves_decodes_in_order() -> Result<()> {
    let mut s = scheduler(520, 1024);
    let first = s.add(request(3, 6));
    let (ids, _) = s.schedule()?;
    s.postprocess(&ids, &[vec![2]]);
    let long = s.add(request(1025, 3));
    let short = s.add(request(2, 4));
    assert_eq!(s.schedule()?, (vec![0], false));
    s.postprocess(&[0], &[vec![3]]);
    let (ids, prefill) = s.schedule()?;
    assert!(prefill);
    assert_eq!(ids, [1, 2]);
    let (positions, running) = s.filter_prefill_finished(&ids);
    assert_eq!((positions, running), (vec![1], vec![1]));
    assert_eq!(s.get_running(0).unwrap().id, first);
    assert_eq!(s.get_running(1).unwrap().id, short);
    assert_eq!(s.get_waiting(0).unwrap().id, long);
    assert_eq!(s.get_waiting(0).unwrap().num_cached_tokens, 1024);
    for id in [short, long, first] {
        s.cancel(id);
    }
    assert_eq!(s.block_manager.get_num_free_blocks(), 520);
    Ok(())
}

#[cfg(not(feature = "nccl"))]
#[test]
#[ignore = "requires a local base model and two distinct compatible PEFT adapters"]
fn mixed_lora_batch_matches_same_shape_controls() -> Result<()> {
    use std::time::Duration;
    use xinfer::core::engine::{LLMEngine, GLOBAL_RT};
    use xinfer::utils::chat_template::Message;

    if !common::integration_enabled() {
        return Ok(());
    }
    let mut cfg = common::build_econfig();
    assert!(cfg.weight_path.is_some(), "set XINFER_TEST_MODEL_DIR");
    cfg.max_num_seqs = 4;
    cfg.max_num_parallel_reqs = 4;
    cfg.max_tokens = Some(64);
    cfg.cpu_mem_fold = Some(0.);
    cfg.prefix_cache = Some(false);
    cfg.disable_cuda_graph = true;
    for name in ["A", "B"] {
        let source = std::env::var(format!("XINFER_LORA_{name}"))
            .expect("set XINFER_LORA_A and XINFER_LORA_B");
        cfg.lora.adapters.push((name.to_owned(), source));
    }
    let engine = LLMEngine::new(&cfg, candle_core::DType::BF16)?;
    assert!(engine.read().econfig.max_num_parallel_reqs >= 4);
    let tokenizer = Arc::new(engine.read().tokenizer.clone());
    let messages = [
        "Write a Python function for binary search, with no explanation.",
        "Implement an LRU cache in Python.",
        "A function in Rust implementing a ring buffer.",
        "Explain how to find the median of two sorted arrays, and give sample code.",
    ]
    .map(|prompt| vec![Message::new("user".into(), prompt.into(), 0)]);

    // Enqueue all rows under one engine lock. Use identical batch shapes for
    // controls and mixed requests because FP8 kernels can vary by batch size.
    let run = |selection: [&str; 4]| -> Result<Vec<String>> {
        let params = selection.map(|name| {
            let mut p = SamplingParams::new_with_max_tokens(64);
            p.temperature = Some(0.);
            p.top_k = Some(1);
            p.thinking = Some(false);
            p.ignore_eos = true;
            if !name.is_empty() {
                p.lora_adapters.push(name.to_owned());
            }
            p
        });
        let rows = engine.read().preprocess(&params, &messages, &[], false)?;
        let receivers = engine.write().generate_sync(rows, None, &None)?;
        let results = GLOBAL_RT.block_on(async {
            tokio::time::timeout(
                Duration::from_secs(90),
                LLMEngine::collect_sync_results(receivers, tokenizer.clone(), None),
            )
            .await
            .expect("LoRA batch stalled")
        })?;
        assert_eq!(results.len(), 4);
        Ok(results.into_iter().map(|r| r.decode_output).collect())
    };
    let names = ["", "A", "B"];
    let controls = [run([""; 4])?, run(["A"; 4])?, run(["B"; 4])?];
    assert_ne!(controls[0], controls[1]);
    assert_ne!(controls[0], controls[2]);
    assert_ne!(controls[1], controls[2]);
    for indices in [[1, 2, 0, 1], [2, 0, 1, 2], [0, 1, 2, 0]] {
        let results = run(indices.map(|i| names[i]))?;
        for (row, i) in indices.into_iter().enumerate() {
            assert_eq!(
                results[row], controls[i][row],
                "row {row}, adapter {}",
                names[i]
            );
        }
    }
    Ok(())
}

#[cfg(feature = "metal")]
#[tokio::test]
async fn mixed_requests_complete_once_across_chunks_and_idle_wakeups() -> Result<()> {
    use tokio::time::{timeout, Duration};
    use xinfer::core::engine::{LLMEngine, PreprocessedRequest, StreamItem};
    if !common::integration_enabled() {
        return Ok(());
    }
    let mut config = common::build_econfig();
    config.max_num_seqs = 4;
    config.max_num_parallel_reqs = 4;
    config.prefill_chunk_size = 2048;
    config.prefix_cache = Some(false);
    let engine = LLMEngine::new(&config, candle_core::DType::F16)?;
    let available = engine.read().get_available_kv_tokens();
    let make_row = |length: usize, max_tokens: usize, temp: f32| {
        let mut params = SamplingParams::new_with_max_tokens(max_tokens);
        params.temperature = Some(temp);
        params.top_k = Some(20);
        params.ignore_eos = true;
        PreprocessedRequest {
            params,
            prompt: String::new(),
            token_ids: vec![1234; length],
            image_idx: -1,
        }
    };
    {
        let mut e = engine.write();
        let failed = e.generate_sync(vec![make_row(2, 1, 0.), make_row(0, 3, 0.)], None, &None);
        assert!(failed.is_err());
        assert!(e.is_idle());
    }
    for _ in 0..2 {
        let rows = vec![
            make_row(1027, 5, 0.),
            make_row(12, 1, 0.7),
            make_row(32, 9, 0.),
            make_row(18, 3, 0.5),
        ];
        let receivers = engine.write().generate_sync(rows, None, &None)?;
        for ((_, _, mut rx), expected) in receivers.into_iter().zip([5, 1, 9, 3]) {
            let mut seen = Vec::new();
            let mut completed = false;
            while let Some(msg) = timeout(Duration::from_secs(30), rx.recv())
                .await
                .expect("stalled request")
            {
                match msg {
                    StreamItem::TokenID(id) => seen.push(id),
                    StreamItem::Completion((_, _, _, ids, _)) => {
                        assert!(!completed);
                        assert_eq!(seen, ids);
                        assert_eq!(ids.len(), expected);
                        completed = true;
                    }
                    other => panic!("unexpected response {other:?}"),
                }
            }
            assert!(completed);
        }
        assert!(engine.read().is_idle());
        assert_eq!(engine.read().get_available_kv_tokens(), available);
    }
    // Cancel one row after the batch starts, then check that the
    // remaining row still reaches its own token limit.
    let mut receivers = engine.write().generate_sync(
        vec![make_row(20, 64, 0.), make_row(20, 8, 0.7)],
        None,
        &None,
    )?;
    let (_, _, mut survivor) = receivers.pop().unwrap();
    let (id, _, mut cancelled) = receivers.pop().unwrap();
    let wait = Duration::from_secs(10);
    assert!(matches!(
        timeout(wait, cancelled.recv()).await.unwrap(),
        Some(StreamItem::TokenID(_))
    ));
    engine.write().cancel(id);
    while let Some(msg) = timeout(wait, cancelled.recv()).await.unwrap() {
        assert!(!matches!(msg, StreamItem::Completion(_)));
    }
    let mut complete = false;
    while let Some(msg) = timeout(wait, survivor.recv()).await.unwrap() {
        if let StreamItem::Completion((_, _, _, ids, _)) = msg {
            assert_eq!(ids.len(), 8);
            complete = true;
        }
    }
    assert!(complete);
    assert_eq!(engine.read().get_available_kv_tokens(), available);
    let (_, _, _, mut stream) = engine
        .write()
        .generate_stream(make_row(12, 1, 0.), None, &None)?;
    let mut done = false;
    while let Some(msg) = timeout(wait, stream.recv()).await.unwrap() {
        if let StreamItem::Done((_, _, _, count, _)) = msg {
            assert_eq!(count, 1);
            done = true;
        }
    }
    assert!(done);
    let weak = Arc::downgrade(&engine);
    drop(engine);
    timeout(Duration::from_secs(5), async {
        while weak.upgrade().is_some() {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("idle engine kept alive by background task");
    Ok(())
}

#[test]
fn qwen4_sparse_layers_budget_index_and_q8_pages() -> Result<()> {
    use candle_core::DType;
    use xinfer::utils::{config::KvCacheDtype, kvcache_allocator::KVCacheAllocator};
    let mut cfg = common::build_econfig();
    cfg.block_size = 32;
    let mut model: Config = serde_json::from_value(serde_json::json!({
        "architectures":["Qwen4ExpForCausalLM"],"num_attention_heads":4,
        "num_key_value_heads":2,"max_position_embeddings":1024,"head_dim":128,
        "hidden_size":512,"num_hidden_layers":2,"rms_norm_eps":1e-6,
        "hidden_act":"silu","eos_token_id":42
    }))
    .unwrap();
    model.extra_config_json = Some(
        serde_json::json!({
            "layer_types":["linear_attention","qwen_sparse_attention"],
            "indexer_compress_ratio":4,"indexer_head_dim":64
        })
        .to_string(),
    );
    let index = 64 * (8 * 2 + 4);
    let kv = 32 * 2 * 128 * 2;
    let allocator = KVCacheAllocator::new(&cfg, &model, DType::BF16);
    assert_eq!(allocator.per_block_bytes(), kv * 2 + index);
    cfg.kvcache_dtype = KvCacheDtype::from_str_opt("q8_0").unwrap();
    let allocator = KVCacheAllocator::new(&cfg, &model, DType::BF16);
    assert_eq!(allocator.per_block_bytes(), kv / 32 * 34 + index);
    Ok(())
}
