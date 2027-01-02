use super::*;
use crate::utils::{config::EngineConfig, init_config_tokenizer, progress::ProgressReporter};

#[test]
#[ignore = "generate checkpoints with bench/glm5_fixtures.py and set GLM5_FIXTURES"]
fn checkpoints() -> Result<()> {
    #[cfg(feature = "nccl")]
    {
        let id = crate::models::layers::distributed::Id::new().unwrap();
        let world = if std::env::var("GLM5_TP").as_deref() == Ok("2") {
            2
        } else {
            1
        };
        let workers = (0..world)
            .map(|rank| {
                std::thread::spawn(move || {
                    let dev = Device::new_cuda(rank)?;
                    let comm =
                        Comm::from_rank(dev.as_cuda_device()?.cuda_device(), rank, world, id)
                            .unwrap();
                    matrix(dev, Rc::new(comm))
                })
            })
            .collect::<Vec<_>>();
        for worker in workers {
            worker.join().unwrap()?
        }
        Ok(())
    }
    #[cfg(not(feature = "nccl"))]
    matrix(Device::new_cuda(0)?, Rc::new(Comm::default()))
}
fn matrix(dev: Device, comm: Rc<Comm>) -> Result<()> {
    let dir = std::env::var("GLM5_FIXTURES").unwrap();
    let mut files = std::fs::read_dir(dir)?.collect::<std::io::Result<Vec<_>>>()?;
    files.sort_by_key(|a| a.file_name());
    let mut errors = vec![];
    let mut tested = 0;
    for f in files {
        let path = f.path();
        if !path.is_dir()
            || !f
                .file_name()
                .to_string_lossy()
                .contains(&std::env::var("GLM5_FILTER").unwrap_or_default())
        {
            continue;
        }
        tested += 1;
        println!("checking {}", path.display());
        if let Err(e) = exercise(&path, &dev, comm.clone()) {
            println!("ERROR {e}");
            errors.push(path)
        }
    }
    assert!(tested > 0);
    assert!(errors.is_empty(), "{errors:?}");
    Ok(())
}

fn exercise(dir: &std::path::Path, dev: &Device, comm: Rc<Comm>) -> Result<()> {
    let gg = dir.join("model.gguf");
    let path = if gg.exists() { gg.as_path() } else { dir };
    let e = EngineConfig {
        model_id: Some(path.display().to_string()),
        ..Default::default()
    };
    let (paths, gg, c, ..) = init_config_tokenizer(&e)?;
    let dt = DType::BF16;
    let vb = VarBuilderX::new(&paths, gg, dt, dev)?;
    let model = Glm5::new(
        &vb,
        comm,
        &c,
        dt,
        true,
        dev,
        Arc::new(RwLock::new(Box::new(ProgressReporter::new(0)))),
    )?;
    model.set_mamba_prefix_cache_capacity(2);
    let cache = config::cache_layout(&c)?
        .unwrap()
        .into_iter()
        .map(|(_, d)| {
            let z = || Tensor::zeros((12, 64, 1, d), dt, dev);
            Ok((z()?, z()?))
        })
        .collect::<Result<Vec<_>>>()?;
    let infer =
        |seqs: &[(usize, usize, usize, usize)], prefill: bool, all: bool| -> Result<Tensor> {
            let mut ids = vec![];
            let mut pos = vec![];
            let mut ends = vec![];
            let mut tables = vec![];
            let mut sequences = vec![];
            for &(id, start, n, page) in seqs {
                sequences.push(id);
                for i in start..start + n {
                    ids.push(((i * 71 + page * 17 + 13) % 500 + 11) as u32);
                    pos.push(i as i64);
                }
                ends.push(ids.len() as u32);
                tables.push(vec![page as u32, 4 + page as u32, 8 + page as u32]);
            }
            let len = ids.len();
            let meta = InputMetadata {
                is_prefill: prefill,
                is_mla: false,
                sequence_ids: Some(sequences),
                mamba_slot_mapping: None,
                slot_mapping: Tensor::zeros(len, DType::I64, dev)?,
                block_tables: None,
                block_tables_host: Some(tables),
                context_lens_host: None,
                context_lens: None,
                cu_seqlens_q: None,
                cu_seqlens_k: None,
                max_seqlen_q: len,
                max_seqlen_k: len,
                max_context_len: len,
                seqlens: prefill.then_some(ends),
                flashinfer_metadata: None,
                is_mtp_verify: false,
            };
            if all {
                let hidden = model.forward_embedding(
                    &Tensor::from_vec(ids, len, dev)?,
                    &Tensor::from_vec(pos, len, dev)?,
                    None,
                    &meta,
                    None,
                )?;
                return model.output.forward(&hidden)?.to_dtype(DType::F32);
            }
            model.forward(
                &Tensor::from_vec(ids, len, dev)?,
                &Tensor::from_vec(pos, len, dev)?,
                Some(&cache),
                &meta,
                None,
            )
        };
    let run = |seqs: &[(usize, usize, usize, usize)], prefill| infer(seqs, prefill, false);
    let check = |a: &Tensor, b: &Tensor| -> Result<()> {
        let cosine = (a * b)?.sum_all()?.to_scalar::<f32>()?
            / (a.sqr()?.sum_all()?.to_scalar::<f32>()? * b.sqr()?.sum_all()?.to_scalar::<f32>()?)
                .sqrt();
        println!("cos {cosine}");
        if !(cosine > 0.985) {
            candle_core::bail!("divergent logits {cosine}")
        }
        Ok(())
    };
    let n = if model.p.loop_layers > 0 { 131 } else { 67 };
    let full = run(&[(0, 0, n, 0)], true)?;
    let golden: Vec<f32> = serde_json::from_slice(&std::fs::read(dir.join("reference.json"))?)
        .map_err(candle_core::Error::wrap)?;
    let golden = Tensor::from_vec(golden, (n, model.get_vocab_size()), dev)?;
    let all = infer(&[(0, 0, n, 0)], true, true)?;
    println!("torch vs full");
    check(&golden, &all)?;
    check(&all.get(n - 1)?, &full.get(0)?)?;
    let other = run(&[(1, 0, 17, 1)], true)?;
    let start = std::time::Instant::now();
    run(&[(0, 0, 64, 0), (1, 0, 13, 1)], true)?;
    dev.synchronize()?;
    println!("77 packed prefill tokens {:?}", start.elapsed());
    if model.stateful() {
        assert!(model.capture_mamba_prefix_state(0, 7, true)?);
        assert!(model.has_mamba_prefix_state(7));
    }
    run(&[(1, 13, 3, 1), (0, 64, n - 65, 0)], true)?;
    dev.synchronize()?;
    let start = std::time::Instant::now();
    let decoded = run(&[(0, n - 1, 1, 0), (1, 16, 1, 1)], false)?;
    dev.synchronize()?;
    println!("decode batch=2 {:?}", start.elapsed());
    check(&decoded.get(0)?, &full.get(0)?)?;
    check(&decoded.get(1)?, &other.get(0)?)?;
    model.release_sequence_state(0);
    if model.stateful() {
        assert!(model.restore_mamba_prefix_state(2, 7)?)
    }
    let resumed = run(&[(2, 64, n - 64, 0)], true)?;
    check(&resumed, &full)?;
    if model.stateful() {
        assert!(model.remove_mamba_prefix_state(7));
        assert!(!model.restore_mamba_prefix_state(4, 7)?);
    }
    for id in [1, 2] {
        model.release_sequence_state(id)
    }
    assert!(model.states.lock().active.is_empty());
    Ok(())
}

#[test]
#[ignore = "local HF config and GGUF directory metadata"]
fn production_profiles() -> Result<()> {
    let root = std::path::PathBuf::from(std::env::var("GLM5_METADATA").unwrap());
    for (name, count, full, visits) in [
        ("5.3", 78, 21, 78),
        ("5.3-Flash", 45, 11, 45),
        ("5.4", 78, 21, 106),
    ] {
        let e = EngineConfig {
            model_id: Some(root.join(name).display().to_string()),
            ..Default::default()
        };
        let (_, _, c, ..) = init_config_tokenizer(&e)?;
        let mut f = std::fs::File::open(root.join(format!("{name}.gguf")))?;
        let ct = candle_core::quantized::gguf_file::Content::read(&mut f)?;
        let g = crate::utils::config_from_gguf(&ct, &mut f)?;
        assert_eq!(config::cache_layout(&c)?, config::cache_layout(&g)?);
        for cfg in [&c, &g] {
            let p = Plan::parse(cfg)?;
            assert_eq!(cfg.num_hidden_layers, count);
            assert_eq!(
                (0..count).filter(|&i| p.full(i) && !p.linear(i)).count(),
                full
            );
            assert_eq!(count + p.loop_layers, visits);
        }
    }
    Ok(())
}
