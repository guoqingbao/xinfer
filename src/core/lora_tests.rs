use super::lora::{active, admin_source, Capture, Site};
use crate::models::layers::distributed::shard;
use crate::utils::config::{EngineConfig, SamplingParams};
use candle_core::{DType, Device, Result, Tensor};
use std::{collections::HashMap, path::PathBuf};

struct Fixture(PathBuf);

impl Fixture {
    fn new() -> Result<Self> {
        let dir = std::env::temp_dir().join(uuid::Uuid::new_v4().to_string());
        std::fs::create_dir(&dir)?;
        Ok(Self(dir.canonicalize()?))
    }

    fn save(
        &self,
        name: &str,
        alpha: usize,
        weights: &[(&str, &Tensor, &Tensor)],
    ) -> Result<String> {
        let dir = self.0.join(name);
        std::fs::create_dir_all(&dir)?;
        std::fs::write(
            dir.join("adapter_config.json"),
            serde_json::json!({"peft_type":"LORA","r":1,"lora_alpha":alpha}).to_string(),
        )?;
        let mut tensors = HashMap::new();
        for (target, a, b) in weights {
            let path = format!("base_model.model.model.layers.{target}");
            tensors.insert(format!("{path}.lora_A.weight"), (*a).clone());
            tensors.insert(format!("{path}.lora_B.weight"), (*b).clone());
        }
        candle_core::safetensors::save(&tensors, dir.join("adapter_model.safetensors"))?;
        Ok(dir.to_str().unwrap().to_owned())
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn select(names: &[&str]) -> SamplingParams {
    SamplingParams {
        lora_adapters: names.iter().map(|s| s.to_string()).collect(),
        ..Default::default()
    }
}

#[test]
fn gguf_blocks_match_only_corresponding_peft_projections() -> Result<()> {
    let fixture = Fixture::new()?;
    let a = Tensor::new(&[[1f32]], &Device::Cpu)?;
    let b = Tensor::new(&[[2f32]], &Device::Cpu)?;
    let targets = [
        ("0.linear_attn.out_proj", &a, &b),
        ("0.mlp.down_proj", &a, &b),
        ("3.self_attn.o_proj", &a, &b),
    ];
    let mut cfg = EngineConfig::default();
    cfg.lora
        .adapters
        .push(("test".into(), fixture.save("test", 1, &targets)?));
    let capture = Capture::start();
    let register = |path, leaf| Site::new(path, leaf, 1, 1, shard(1, 0, 1));
    let sites = [
        register("blk.0", "out_proj").unwrap(),
        register("blk.0", "down_proj").unwrap(),
        register("blk.3", "o_proj").unwrap(),
    ];
    let other = register("blk.1", "down_proj").unwrap();
    assert!(register("blk.0.expert", "down_proj").is_none());
    let catalog = capture.finish(&cfg, &Device::Cpu, DType::F32, None)?;
    let params = select(&["test"]);
    let _guard = catalog.enter([(&params, 1)].into_iter())?.unwrap();
    for site in sites {
        assert_eq!(site.apply(&a, a.clone())?.to_vec2::<f32>()?, [[3.]]);
    }
    assert_eq!(other.apply(&a, a.clone())?.id(), a.id());
    Ok(())
}

#[test]
fn gguf_interleaves_only_qk_rows_within_each_rotary_head() -> Result<()> {
    let fixture = Fixture::new()?;
    let a = Tensor::new(&[[1f32]], &Device::Cpu)?;
    let b = Tensor::arange(0f32, 8., &Device::Cpu)?.reshape((8, 1))?;
    let targets = [
        ("0.self_attn.q_proj", &a, &b),
        ("0.self_attn.k_proj", &a, &b),
        ("0.self_attn.v_proj", &a, &b),
    ];
    let mut cfg = EngineConfig::default();
    cfg.lora
        .adapters
        .push(("test".into(), fixture.save("test", 1, &targets)?));
    for dim in [None, Some(4)] {
        let capture = Capture::start();
        let [q, k, v] = ["q_proj", "k_proj", "v_proj"]
            .map(|leaf| Site::new("blk.0", leaf, 1, 8, shard(0, 0, 1)).unwrap());
        let catalog = capture.finish(&cfg, &Device::Cpu, DType::F32, dim)?;
        let params = select(&["test"]);
        let _guard = catalog.enter([(&params, 1)].into_iter())?.unwrap();
        let output = |site: Site| -> Result<Vec<f32>> {
            site.apply(&a, Tensor::zeros((1, 8), DType::F32, &Device::Cpu)?)?
                .flatten_all()?
                .to_vec1()
        };
        let original = [0., 1., 2., 3., 4., 5., 6., 7.];
        let paired = [0., 2., 1., 3., 4., 6., 5., 7.];
        let expected = if dim.is_some() { paired } else { original };
        assert_eq!(output(q)?, expected);
        assert_eq!(output(k)?, expected);
        assert_eq!(output(v)?, original);
    }
    Ok(())
}

#[test]
fn mixed_chunks_and_stacks_preserve_base_rows() -> Result<()> {
    let fixture = Fixture::new()?;
    let mut cfg = EngineConfig::default();
    let a = Tensor::new(&[[1f32, 2.]], &Device::Cpu)?;
    let b = Tensor::new(&[[1f32], [2.], [3.]], &Device::Cpu)?;
    let weights = [("3.mlp.down_proj", &a, &b)];
    cfg.lora.adapters = vec![
        ("a".into(), fixture.save("a", 1, &weights)?),
        ("b".into(), fixture.save("b", 2, &weights)?),
    ];
    let capture = Capture::start();
    let site = Site::new("model.layers.3.mlp", "down_proj", 2, 3, shard(1, 0, 1)).unwrap();
    let mut catalog = capture.finish(&cfg, &Device::Cpu, DType::F32, None)?;
    let (base, a, b, stack) = (
        select(&[]),
        select(&["a"]),
        select(&["b"]),
        select(&["b", "a"]),
    );
    let x = Tensor::ones((8, 2), DType::F32, &Device::Cpu)?;
    let y = Tensor::ones((8, 3), DType::F32, &Device::Cpu)?;
    assert!(catalog.enter([(&base, 8)].into_iter())?.is_none());
    {
        let _guard = catalog
            .enter(
                [
                    (&base, 1),
                    (&a, 2),
                    (&a, 1),
                    (&base, 1),
                    (&stack, 1),
                    (&b, 1),
                    (&base, 1),
                ]
                .into_iter(),
            )?
            .unwrap();
        assert!(site.apply(&x.narrow(0, 0, 1)?, y.clone()).is_err());
        assert_eq!(
            site.apply(&x, y.clone())?.to_vec2::<f32>()?,
            [
                [1., 1., 1.],
                [4., 7., 10.],
                [4., 7., 10.],
                [4., 7., 10.],
                [1., 1., 1.],
                [10., 19., 28.],
                [7., 13., 19.],
                [1., 1., 1.]
            ]
        );
    }
    assert!(!active());
    assert_eq!(site.apply(&x, y.clone())?.id(), y.id());
    assert!(catalog.unload("a"));
    assert!(!catalog.unload("a"));
    assert!(catalog.enter([(&b, 1), (&stack, 1)].into_iter()).is_err());
    assert!(!active());
    Ok(())
}

#[test]
fn packed_column_and_row_parallel_shards() -> Result<()> {
    let fixture = Fixture::new()?;
    let a = Tensor::new(&[[1f32, 2., 3., 4.]], &Device::Cpu)?;
    let b = Tensor::arange(0f32, 8., &Device::Cpu)?.reshape((8, 1))?;
    let path = fixture.save(
        "tp",
        2,
        &[
            ("0.linear_attn.in_proj_qkv", &a, &b),
            ("1.mlp.down_proj", &a, &b),
        ],
    )?;
    let mut cfg = EngineConfig::default();
    cfg.lora.adapters.push(("tp".into(), path));
    let capture = Capture::start();
    let col = Site::packed(
        "model.layers.0.linear_attn",
        "in_proj_qkv",
        4,
        &[2, 2, 4],
        shard(0, 1, 2),
    )
    .unwrap();
    let row = Site::new("model.layers.1.mlp", "down_proj", 4, 8, shard(1, 1, 2)).unwrap();
    let catalog = capture.finish(&cfg, &Device::Cpu, DType::F32, None)?;
    let params = select(&["tp"]);
    let _guard = catalog.enter([(&params, 1)].into_iter())?;
    let apply = |site: Site, input: Tensor, width| {
        site.apply(&input, Tensor::zeros((1, width), DType::F32, &Device::Cpu)?)?
            .to_vec2::<f32>()
    };
    assert_eq!(
        apply(col, Tensor::new(&[[1f32, 0., 0., 0.]], &Device::Cpu)?, 4)?,
        [[2., 6., 12., 14.]]
    );
    assert_eq!(
        apply(row, Tensor::new(&[[1f32, 1.]], &Device::Cpu)?, 8)?,
        [[0., 14., 28., 42., 56., 70., 84., 98.]]
    );
    Ok(())
}

#[test]
fn validate_checkpoint_before_publication() -> Result<()> {
    let fixture = Fixture::new()?;
    let capture = Capture::start();
    let site = Site::new(
        "model.language_model.layers.1.self_attn",
        "q_proj",
        2,
        3,
        shard(0, 0, 1),
    )
    .unwrap();
    let mut cfg = EngineConfig::default();
    cfg.lora.admin_dir = Some(fixture.0.clone());
    cfg.lora.max_bytes = 20;
    let mut catalog = capture.finish(&cfg, &Device::Cpu, DType::F32, None)?;
    let a = Tensor::ones((1, 2), DType::F32, &Device::Cpu)?;
    let b = Tensor::ones((3, 1), DType::F32, &Device::Cpu)?;
    let key = "1.self_attn.q_proj";
    for target in [
        "0.self_attn.q_proj",
        "1.mlp.experts.1.q_proj",
        "1.embed_tokens",
    ] {
        let path = fixture.save("adapter", 1, &[(target, &a, &b)])?;
        assert!(catalog.load("a", &path, &cfg).is_err());
    }
    let path = fixture.save("adapter", 1, &[(key, &a, &b.narrow(0, 0, 2)?)])?;
    assert!(catalog.load("a", &path, &cfg).is_err());
    let dir = fixture.0.join("adapter");
    let tensors = HashMap::from([(format!("model.layers.{key}.lora_A.weight"), a.clone())]);
    candle_core::safetensors::save(&tensors, dir.join("adapter_model.safetensors"))?;
    assert!(catalog.load("a", &path, &cfg).is_err());
    fixture.save("adapter", 3, &[(key, &a, &b)])?;
    assert_eq!(catalog.remaining_reserve(&cfg), 20);
    catalog.load("a", &path, &cfg)?;
    assert_eq!(catalog.remaining_reserve(&cfg), 0);
    assert!(catalog.load("b", &path, &cfg).is_err());
    {
        let params = select(&["a"]);
        let _guard = catalog.enter([(&params, 1)].into_iter())?;
        let y = site.apply(&a, Tensor::zeros((1, 3), DType::F32, &Device::Cpu)?)?;
        assert_eq!(y.to_vec2::<f32>()?, [[6., 6., 6.]]);
    }
    assert!(catalog.unload("a"));
    assert_eq!(catalog.remaining_reserve(&cfg), 20);
    assert_eq!(admin_source(&fixture.0, "adapter"), Some(dir));
    assert!(admin_source(&fixture.0, "../adapter").is_none());
    assert!(admin_source(&fixture.0, "/tmp").is_none());
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(std::env::temp_dir(), fixture.0.join("outside"))?;
        assert!(admin_source(&fixture.0, "outside").is_none());
    }
    Ok(())
}

/// Exercise graph eligibility with a real rank-one PEFT selection.
#[cfg(feature = "metal-graph")]
pub(crate) fn mixed_batch(dev: &Device) -> Result<super::lora::Guard> {
    let fixture = Fixture::new()?;
    let mut cfg = EngineConfig::default();
    let a = Tensor::ones((1, 768), DType::F32, &Device::Cpu)?;
    let b = Tensor::ones((512, 1), DType::F32, &Device::Cpu)?;
    let source = fixture.save("a", 1, &[("0.mlp.down_proj", &a, &b)])?;
    cfg.lora.adapters.push(("a".into(), source));
    let capture = Capture::start();
    Site::new("model.layers.0.mlp", "down_proj", 768, 512, shard(1, 0, 1)).unwrap();
    let catalog = capture.finish(&cfg, dev, DType::BF16, None)?;
    Ok(catalog
        .enter([(&select(&[]), 7), (&select(&["a"]), 1)].into_iter())?
        .unwrap())
}
