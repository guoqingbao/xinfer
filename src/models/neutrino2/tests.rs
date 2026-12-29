//! Synthetic target, full channel dimensions and visit schedule. Share dummy
//! weights to keep the GPU test small even with 128 logical experts.
use super::*;

#[test]
fn rejects_lora_before_loading_native_weights() {
    let mut cfg = crate::utils::config::EngineConfig::default();
    let path = std::path::Path::new("unused");
    cfg.lora.adapters.push(("code".into(), "/adapter".into()));
    assert!(config(path, &cfg).unwrap_err().to_string().contains("LoRA"));
    cfg.lora.adapters.clear();
    cfg.lora.admin_dir = Some("/adapters".into());
    assert!(config(path, &cfg).unwrap_err().to_string().contains("LoRA"));
}

#[test]
fn schedule_has_distinct_histories() {
    let steps = schedule().collect::<Vec<_>>();
    assert_eq!(steps.len(), 48);
    assert_eq!(steps.iter().filter(|s| s.full()).count(), 8);
    for p in 0..24 {
        let visits = steps.iter().filter(|s| s.layer == p).collect::<Vec<_>>();
        assert_eq!(visits.len(), if (6..18).contains(&p) { 3 } else { 1 });
        for (pass, v) in visits.into_iter().enumerate() {
            assert_eq!(v.pass, pass);
        }
    }
    assert_eq!(
        steps
            .iter()
            .map(|s| s.slot)
            .collect::<std::collections::HashSet<_>>()
            .len(),
        48
    );
}

#[cfg(any(feature = "cuda", feature = "metal"))]
mod gpu {
    use super::*;
    use attention_rs::neutrino2::{Rotation, Trellis};
    fn fake(dev: &Device) -> Result<Neutrino2> {
        let mut seed = 42u32;
        let mut noise = |n: usize| -> Result<Tensor> {
            let values = (0..n)
                .map(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    (seed as i32 as f32) / 2147483648.
                })
                .collect::<Vec<_>>();
            Tensor::from_vec(values, n, dev)
        };
        let mut map = std::collections::HashMap::new();
        for (name, r, c) in [
            ("q", 3072, 2304),
            ("k", 1024, 2304),
            ("v", 1024, 2304),
            ("o", 2304, 3072),
            ("gate", 3072, 2304),
            ("rel", 384, 2304),
            ("router", 128, 2304),
            ("tap", 32, 2304),
            ("sink", 24, 2304),
            ("down", 64, 4608),
            ("gain", 2304, 64),
            ("forget", 2304, 64),
            ("msg", 4, 2304),
            ("qa", 3, 2304),
            ("ff", 1, 2304),
            ("conv", 2304, 4),
            ("kv", 1024, 4),
            ("bias", 16, 1024),
            ("embed", 64, 2304),
            ("head", 64, 2304),
        ] {
            let scale = match name {
                "embed" | "msg" | "qa" | "ff" => 1.,
                "conv" | "kv" | "bias" | "gain" | "forget" => 0.1,
                _ => 0.02,
            };
            let t = (noise(r * c)?.reshape((r, c))? * scale)?;
            map.insert(
                name,
                if matches!(name, "q" | "k" | "v" | "o" | "gate" | "rel") {
                    t.to_dtype(DType::BF16)?
                } else {
                    t
                },
            );
        }
        let norm = Tensor::ones(2304, DType::F32, dev)?;
        let codebook = noise(65536 * 4)?.reshape((65536, 4))?;
        let mut experts = |width| -> Result<Trellis> {
            let rot = Rotation::new(
                Tensor::ones(width, DType::F32, dev)?,
                Tensor::eye(9, DType::F32, dev)?,
            )?;
            let len = 2304 * (width / 576) * 72;
            let data = (0..len)
                .map(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    (seed >> 24) as u8
                })
                .collect();
            Trellis::new(
                Tensor::from_vec(data, len, dev)?,
                &[(0, 4); 128],
                (Tensor::ones((128, 2304), DType::F32, dev)? * 0.02)?,
                codebook.clone(),
                rot,
            )
        };
        let gu = experts(2304)?;
        let dn = experts(1152)?;
        let layers = (0..24)
            .map(|i| {
                let weight = |n: &str| map[n].to_dtype(DType::BF16);
                let full = i % 6 == 5;
                let controller = Controller {
                    down: map["down"].clone(),
                    gates: Tensor::cat(&[&map["gain"], &map["forget"]], 0)?,
                };
                Ok(Layer {
                    attn_query: if i == 0 {
                        None
                    } else {
                        Some(map["qa"].narrow(0, 0, if full { 3 } else { 1 })?)
                    },
                    ffn_query: map["ff"].clone(),
                    norms: vec![norm.clone(); 3],
                    ffn_norm: norm.clone(),
                    controllers: vec![controller; 4],
                    msg_query: Some(map["msg"].clone()),
                    qrg: Tensor::cat(&[weight("q")?, weight("rel")?, weight("gate")?], 0)?,
                    k: weight("k")?,
                    v: weight("v")?,
                    o: weight("o")?,
                    sink: map["sink"].clone(),
                    rel_bias: map["bias"].clone(),
                    q_scale: Tensor::ones(3072, DType::F32, dev)?,
                    rel_scale: Tensor::ones(384, DType::F32, dev)?,
                    conv: vec![
                        map["kv"].clone(),
                        map["kv"].clone(),
                        map["conv"].clone(),
                        map["conv"].clone(),
                    ],
                    dynamic: if full {
                        vec![map["tap"].clone(); 2]
                    } else {
                        vec![]
                    },
                    router: map["router"].clone(),
                    bias: Tensor::zeros(128, DType::F32, dev)?,
                    gu: gu.clone(),
                    dn: dn.clone(),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Neutrino2 {
            layers,
            embed: map["embed"].to_dtype(DType::BF16)?,
            head: map["head"].to_dtype(DType::BF16)?,
            embed_norm: norm.clone(),
            out_norm: norm,
            final_query: map["ff"].clone(),
            #[cfg(feature = "cuda")]
            graph_history: Tensor::zeros((VISITS, 3 * CONV), DType::F32, dev)?,
            state: Default::default(),
        })
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires CUDA SM80+"]
    fn captured_decode_switches_sequence_and_page() -> Result<()> {
        use crate::utils::graph::{CudaGraphWrapper, GraphCapturer, ModelFn};
        let d = crate::utils::new_device(0)?;
        let model = Arc::new(fake(&d)?);
        let cache = (0..VISITS)
            .map(|_| {
                Ok((
                    Tensor::zeros((8, 4, 8, 128), DType::BF16, &d)?,
                    Tensor::zeros((8, 4, 8, 128), DType::BF16, &d)?,
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        let m = model.clone();
        let forward: Box<ModelFn> =
            Box::new(move |ids, pos, kv, meta, embed| m.forward(ids, pos, kv, meta, embed));
        let wrapper = CudaGraphWrapper::new(forward, d.as_cuda_device()?.clone().into());
        let mut graph = GraphCapturer::new(
            wrapper,
            1,
            1024,
            4,
            WIDTH,
            #[cfg(feature = "flashinfer")]
            &None,
            false,
        );
        graph.capture(&d, Some(&cache))?;
        assert!(graph.is_exact_captured(1));
        // Two independent histories, each with a matching eager copy.
        for (id, page, prompt) in [(1, 0, vec![3u32, 4, 5]), (2, 2, vec![7, 6, 2, 8])] {
            let ids = Tensor::from_slice(&prompt, prompt.len(), &d)?;
            model.sequence(&ids, &cache, id, 0, &[page], false)?;
            model.sequence(&ids, &cache, id + 10, 0, &[page + 4], false)?;
        }
        for (id, page, pos, token) in [(1, 0u32, 3, 6u32), (2, 2, 4, 3), (1, 0, 4, 2), (2, 2, 5, 8)]
        {
            let input = Tensor::new(&[token], &d)?;
            let positions = Tensor::new(&[pos as i64], &d)?;
            let tables = Tensor::new(&[[page, page + 1]], &d)?;
            let length = pos as u32 + 1;
            let meta = InputMetadata {
                is_prefill: false,
                is_mla: false,
                sequence_ids: Some(vec![id]),
                mamba_slot_mapping: None,
                slot_mapping: Tensor::new(&[i64::from(page) * 4 + pos as i64], &d)?,
                block_tables: Some(tables),
                block_tables_host: None,
                context_lens_host: Some(vec![length]),
                context_lens: Some(Tensor::new(&[length], &d)?),
                cu_seqlens_q: None,
                cu_seqlens_k: None,
                max_seqlen_q: 0,
                max_seqlen_k: 0,
                max_context_len: pos + 1,
                seqlens: None,
                flashinfer_metadata: None,
                is_mtp_verify: false,
            };
            let actual = model.replay_decode(&meta, || graph.replay(&input, &positions, &meta))?;
            let eager =
                model.sequence(&input, &cache, id + 10, pos, &[page + 4, page + 5], false)?;
            let diff = (&eager - &actual)?.abs()?.max_all()?.to_scalar::<f32>()?;
            assert!(diff < 1e-5, "replay {id} at {pos} delta {diff}");
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires Metal or CUDA SM80+"]
    fn synthetic_chunked_decode() -> Result<()> {
        let d = crate::utils::new_device(0)?;
        let model = fake(&d)?;
        for (dt, width) in [(DType::BF16, 128), (DType::U8, 136)] {
            let cache = (0..VISITS)
                .map(|_| {
                    Ok((
                        Tensor::zeros((4, 4, 8, width), dt, &d)?,
                        Tensor::zeros((4, 4, 8, width), dt, &d)?,
                    ))
                })
                .collect::<Result<Vec<_>>>()?;
            let run = |id, start, ids: &[u32], pages: &[u32]| {
                model.sequence(
                    &Tensor::from_slice(ids, ids.len(), &d)?,
                    &cache,
                    id,
                    start,
                    pages,
                    false,
                )
            };
            let all = run(1, 0, &[3, 4, 5, 6, 7], &[2, 0])?;
            model.release_sequence_state(1);
            run(2, 0, &[3, 4], &[2])?;
            run(3, 0, &[1, 2, 0], &[3])?;
            run(2, 2, &[5, 6], &[2])?;
            let last = run(2, 4, &[7], &[2, 0])?;
            assert!(all.abs()?.max_all()?.to_scalar::<f32>()? > 1e-4);
            let diff = (&all - &last)?.abs()?.max_all()?.to_scalar::<f32>()?;
            assert!(diff < 0.05, "chunked forward diverged by {diff}");
            assert!(run(2, 7, &[2], &[2, 0]).is_err());
            model.release_sequence_state(3);
            assert!(run(3, 3, &[4], &[3]).is_err());
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires Metal or CUDA SM80+ and XINFER_NEUTRINO2_WEIGHTS"]
    fn server_reference() -> Result<()> {
        use crate::utils::progress::ProgressReporter;
        let d = crate::utils::new_device(0)?;
        let path = std::env::var("XINFER_NEUTRINO2_WEIGHTS").expect("path to server weights");
        let model = weights::load(
            std::path::Path::new(&path),
            &d,
            Arc::new(RwLock::new(Box::new(ProgressReporter::new(0)))),
        )?;
        let cache = (0..VISITS)
            .map(|_| {
                Ok((
                    Tensor::zeros((16, 64, 8, 128), DType::BF16, &d)?,
                    Tensor::zeros((16, 64, 8, 128), DType::BF16, &d)?,
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        // Vendor compact BF16 reference, no reasoning. Last two IDs open the model text span.
        let prompt: &[u32] = &[
            200002, 200004, 1735, 149914, 220, 38320, 2877, 12, 17, 11, 149878, 150212, 149910,
            155108, 76, 286, 151590, 13, 200010, 200002, 200004, 34182, 279, 154554, 150628, 25,
            220, 15, 200010, 200000, 200004, 1775, 149884, 149876, 151451, 149879, 151194, 30,
            174127, 150130, 149876, 152652, 150231, 13, 200010, 200001, 200004,
        ];
        let run = |start, ids: &[u32]| -> Result<Vec<f32>> {
            model
                .sequence(
                    &Tensor::from_slice(ids, ids.len(), &d)?,
                    &cache,
                    0,
                    start,
                    &[7],
                    false,
                )?
                .flatten_all()?
                .to_vec1::<f32>()
        };
        let top = |logits: &[f32]| {
            assert!(logits.iter().all(|x| x.is_finite()));
            let mut ids: Vec<_> = (0..logits.len()).collect();
            ids.select_nth_unstable_by(8, |&i, &j| logits[j].total_cmp(&logits[i]));
            ids.truncate(8);
            ids.sort_by(|&i, &j| logits[j].total_cmp(&logits[i]));
            eprintln!(
                "{:?}",
                ids.iter().map(|&i| (i, logits[i])).collect::<Vec<_>>()
            );
            ids[0]
        };
        let one = run(0, &[3])?;
        let all = run(0, prompt)?;
        let next = run(prompt.len(), &[3967])?;
        let stop = run(prompt.len() + 1, &[200010])?;
        run(0, &prompt[..31])?;
        let chunked = run(31, &prompt[31..])?;
        for (n, logits) in [
            (1, &one),
            (47, &all),
            (48, &next),
            (49, &stop),
            (47, &chunked),
        ] {
            if let Some(dir) = std::env::var_os("XINFER_NEUTRINO2_REFERENCE") {
                let buf = std::fs::read(std::path::Path::new(&dir).join(format!("ref{n}.bin")))?;
                assert_eq!(buf.len(), 4 * logits.len());
                let reference: Vec<f32> = buf
                    .chunks_exact(4)
                    .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                    .collect();
                let dot = |a: &[f32], b: &[f32]| {
                    a.iter()
                        .zip(b)
                        .map(|(&a, &b)| a as f64 * b as f64)
                        .sum::<f64>()
                };
                let cosine = dot(logits, &reference)
                    / (dot(logits, logits) * dot(&reference, &reference)).sqrt();
                eprintln!("reference cosine for {n} tokens = {cosine}");
                assert!(cosine > 0.999, "divergence at {n} tokens");
            }
        }
        let results = [top(&one), top(&all), top(&next), top(&stop), top(&chunked)];
        assert_eq!(results, [59, 3967, 200010, 200006, 3967]);
        Ok(())
    }

    #[test]
    #[ignore = "requires Metal or CUDA SM80+"]
    fn fused_math() -> Result<()> {
        let dev = crate::utils::new_device(0)?;
        let ones = |shape| Tensor::ones(shape, DType::F32, &dev);
        let x = ones((3, WIDTH))?;
        let negative = (&x * -2.0)?;
        let query = (ones((4, WIDTH))? / 48.)?;
        let values = ops::mix(&[x.clone()], &negative, &query)?;
        let check = |x: &Tensor, expected: f32| -> Result<()> {
            let error = x
                .affine(1., -f64::from(expected))?
                .abs()?
                .max_all()?
                .to_scalar::<f32>()?;
            assert!(error < 2e-5, "error {error}");
            Ok(())
        };
        for v in values {
            check(&v, 1f32.tanh())?;
        }
        let w = Tensor::from_vec((1..=8).map(|i| i as f32).collect(), (1, 8), &dev)?;
        let out = ops::situ(&ones((8, WIDTH))?, &w)?;
        for i in 0..8 {
            let expected = (i + 1) as f32 * 8. / 36. * 4. * 0.25f32.tanh() / (1. + (-1f32).exp())
                * 25.
                * 0.04f32.tanh();
            check(&out.get(i)?, expected)?;
        }
        let packed = (ones((3, 6528))? * 4.)?.to_dtype(DType::BF16)?;
        let scale = |width| Tensor::ones(width, DType::F32, &dev);
        let (q, k, v, r) = ops::normalize_heads(
            &packed,
            &ones((3, 1024))?,
            &ones((3, 1024))?,
            &scale(3072)?,
            &scale(384)?,
        )?;
        check(&q, 2.)?;
        check(&k, 1.)?;
        check(&v, 1.)?;
        check(&r, 2.)?;
        Ok(())
    }
}

#[test]
fn decode_message_boundaries() {
    let mut decoder = MessageDecoder::default();
    let output = [
        "<|message_model|>",
        "<|content_thinking|>",
        "hidden",
        "<|end_message|>",
        "<|message_model|>",
        "<|content_text|>",
        "84",
        "<|end_message|>",
        "<|content_model_end_sampling|>",
    ]
    .into_iter()
    .filter_map(|s| decoder.push(s.into()))
    .collect::<String>();
    assert_eq!(output, "<think>hidden</think>84");
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA SM80+"]
fn grouped_mma_matches_fp32() -> Result<()> {
    use ops::Rotation;
    let d = Device::new_cuda(0)?;
    // One address per bit rate. Unbalanced routes exercise the partially
    // populated group at the end of each expert and an odd token count.
    let n = 129;
    let ids: Vec<u32> = (0..n * 8).map(|i| (i % 37) as u32).collect();
    let ids = Tensor::from_vec(ids, (n, 8), &d)?;
    let mut state = 31u32;
    let mut bytes = |n: usize| {
        (0..n)
            .map(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                (state >> 24) as u8
            })
            .collect::<Vec<_>>()
    };
    let raw = bytes(65536 * 4);
    let floats = raw.iter().map(|&b| b as i8 as f32 / 36.).collect();
    let words = raw
        .chunks_exact(4)
        .map(|a| u32::from_le_bytes(a.try_into().unwrap()))
        .collect();
    let lut = Tensor::from_vec(floats, (65536, 4), &d)?;
    let ilut = Tensor::from_vec(words, 65536, &d)?;
    for width in [1152, 2304] {
        let size = 2304 * width / 4;
        let matrix = Trellis::new(
            Tensor::from_vec(bytes(size), size, &d)?,
            &(0..128).map(|i| (0, 4 + i % 5)).collect::<Vec<_>>(),
            Tensor::ones((128, 2304), DType::F32, &d)?,
            lut.clone(),
            Rotation::new(
                Tensor::ones(width, DType::F32, &d)?,
                Tensor::eye(9, DType::F32, &d)?,
            )?,
        )?;
        let rows = if width == 1152 { 8 * n } else { n };
        let x = Tensor::from_vec(
            bytes(rows * width)
                .into_iter()
                .map(|b| b as i8 as f32 / 128.)
                .collect::<Vec<f32>>(),
            (rows, width),
            &d,
        )?;
        let exact = matrix.forward(&x, &ids)?;
        let fast = matrix.with_int_lut(ilut.clone())?.forward(&x, &ids)?;
        let err = (&exact - &fast)?.sqr()?.sum_all()?.to_scalar::<f32>()?;
        let ref_sq = exact.sqr()?.sum_all()?.to_scalar::<f32>()?;
        let relative = (err / ref_sq).sqrt();
        eprintln!("grouped {width} relative error {relative}");
        assert!(relative < 0.0002);
    }
    Ok(())
}

#[cfg(any(feature = "cuda", feature = "metal"))]
#[test]
#[ignore = "requires Metal or CUDA SM80+"]
fn paged_split_decode() -> Result<()> {
    let dev = crate::utils::new_device(0)?;
    // One sink with score zero and 256 stored values of one give 256/257.
    // The output gate is sigmoid(0). Nonzero relative biases would change this.
    for (dt, width) in [(DType::BF16, 128), (DType::U8, 136)] {
        let cache = (
            Tensor::zeros((4, 64, 8, width), dt, &dev)?,
            Tensor::zeros((4, 64, 8, width), dt, &dev)?,
        );
        let call = |start, n| -> Result<Tensor> {
            let zeros = |w| Tensor::zeros((n, w), DType::F32, &dev);
            let pages = Pages::new(&cache.0, &[3, 0, 2, 1], start, n)?;
            pages.attention(
                &zeros(3072)?,
                &zeros(1024)?,
                &Tensor::ones((n, 1024), DType::F32, &dev)?,
                &zeros(384)?,
                &Tensor::zeros((16, 1024), DType::F32, &dev)?,
                &zeros(24)?,
                &zeros(6528)?.to_dtype(DType::BF16)?,
                &cache,
                true,
            )
        };
        call(0, 255)?;
        let out = call(255, 1)?.to_dtype(DType::F32)?;
        let diff = out
            .affine(1., -128. / 257.)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(diff < 0.001, "{dt:?}: {diff}");
    }
    Ok(())
}

#[cfg(any(feature = "metal", feature = "cuda"))]
#[test]
#[ignore = "requires Metal or CUDA SM80+"]
fn attention_window_relative_bias_and_sink() -> Result<()> {
    let dev = crate::utils::new_device(0)?;
    let scalar = |width, x| Tensor::full(x, (1, width), &dev)?.contiguous();
    let mut bias = vec![0f32; 16 * 1024];
    bias[0] = 1024f32.ln();
    let bias = Tensor::from_vec(bias, (16, 1024), &dev)?;
    let gate = scalar(6528, 0f32)?.to_dtype(DType::BF16)?;
    let pages = (0..17).rev().collect::<Vec<u32>>();
    for (dt, width) in [(DType::BF16, 128), (DType::U8, 136)] {
        let cache = (
            Tensor::zeros((17, 64, 8, width), dt, &dev)?,
            Tensor::zeros((17, 64, 8, width), dt, &dev)?,
        );
        // Position zero gets weight 1024 from QK, position 1024 gets the
        // same weight from relative bias. Their values have opposite signs.
        // The other 1023 positions and the sink each have weight one.
        let call = |start, key, value, full| -> Result<Tensor> {
            Pages::new(&cache.0, &pages, start, 1)?
                .attention(
                    &scalar(3072, 1024f32.ln() / 128f32.sqrt())?,
                    &scalar(1024, key)?,
                    &scalar(1024, value)?,
                    &scalar(384, 1f32)?,
                    &bias,
                    &scalar(24, 0f32)?,
                    &gate,
                    &cache,
                    full,
                )?
                .to_dtype(DType::F32)
        };
        call(0, 1., 1., true)?;
        for (full, expected) in [(false, -0.25), (true, 0.)] {
            let out = call(1024, 0., -1., full)?;
            let err = out
                .affine(1., -expected)?
                .abs()?
                .max_all()?
                .to_scalar::<f32>()?;
            assert!(err < 0.002, "{dt:?} full={full}: {err}");
        }
    }
    Ok(())
}

#[cfg(any(feature = "metal", feature = "cuda"))]
#[test]
#[ignore = "requires Metal or CUDA SM80+"]
fn routing_bias_selects_without_rescaling() -> Result<()> {
    let dev = crate::utils::new_device(0)?;
    let x = Tensor::zeros((2, 128), DType::F32, &dev)?;
    let winners = [112, 31, 72, 1, 0, 64, 32, 127];
    let mut bias = [0f32; 128];
    for (i, &id) in winners.iter().enumerate() {
        bias[id as usize] = (8 - i) as f32;
    }
    let (prob, ids) = ops::fused_sigmoid_topk(&x, Some(&Tensor::new(&bias, &dev)?), 8)?;
    assert_eq!(ids.to_vec2::<u32>()?, [winners; 2]);
    assert_eq!(prob.to_vec2::<f32>()?, [[0.5; 8]; 2]);
    Ok(())
}
