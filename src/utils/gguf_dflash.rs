//! Translate GGUF DFlash2 metadata and tensor names to the shared draft loader.
use crate::models::dflash::{DFlashConfig, DFlashModelConfig};
use candle_core::{
    quantized::gguf_file::{Content, Value},
    Result,
};
use std::path::Path;

pub(crate) fn config(path: &Path) -> Result<DFlashModelConfig> {
    let header = Content::read(&mut std::io::BufReader::new(std::fs::File::open(path)?))?;
    if !header
        .metadata
        .get("general.architecture")
        .is_some_and(|v| v.to_string().is_ok_and(|s| s == "dflash"))
    {
        candle_core::bail!("Expected a DFlash GGUF assistant")
    }
    let selector = header
        .tensor_infos
        .get("selector_predecessor.weight")
        .map(|t| t.shape.dims())
        .unwrap_or_default();
    from_metadata(&header.metadata, selector)
}

pub(crate) fn from_metadata(
    metadata: &std::collections::HashMap<String, Value>,
    selector: &[usize],
) -> Result<DFlashModelConfig> {
    let field = |key: &str| {
        metadata
            .get(key)
            .ok_or_else(|| candle_core::Error::Msg(format!("missing DFlash GGUF field {key}")))
    };
    let parse_uint = |v: &Value, key: &str| -> Result<usize> {
        match v {
            Value::U32(n) => Ok(*n as usize),
            Value::U64(n) => usize::try_from(*n)
                .map_err(|_| candle_core::Error::Msg(format!("overflow in DFlash {key}"))),
            Value::I32(n) if *n >= 0 => Ok(*n as usize),
            Value::I64(n) if *n >= 0 => usize::try_from(*n)
                .map_err(|_| candle_core::Error::Msg(format!("overflow in DFlash {key}"))),
            _ => candle_core::bail!("invalid integer type for DFlash {key}"),
        }
    };
    let dim = |key: &str| -> Result<usize> {
        let n = parse_uint(field(&format!("dflash.{key}"))?, key)?;
        if n == 0 {
            candle_core::bail!("invalid DFlash {key}")
        }
        Ok(n)
    };
    let ids = field("dflash.target_layers")?
        .to_vec()?
        .iter()
        // GGUF indexes hidden states including the embedding at position 0.
        // xInfer collects the output of zero-based decoder layer i instead.
        .map(|v| {
            parse_uint(v, "target_layers")?
                .checked_sub(1)
                .ok_or_else(|| {
                    candle_core::Error::Msg("DFlash GGUF target layer 0 is the embedding".into())
                })
        })
        .collect::<Result<Vec<_>>>()?;
    let rank = dim("selector_rank")?;
    let vocab_size = match selector {
        [.., v, r] if *r == rank => *v,
        _ => candle_core::bail!("invalid DFlash selector shape"),
    };
    let heads = dim("attention.head_count")?;
    let kv = dim("attention.head_count_kv")?;
    let head_dim = dim("attention.key_length")?;
    let top = dim("selector_top_k")?;
    if heads % kv != 0
        || head_dim % 2 != 0
        || top > vocab_size
        || head_dim != dim("attention.value_length")?
    {
        candle_core::bail!("invalid DFlash GGUF attention or selector dimensions")
    }
    let sliding_window = match metadata.get("dflash.attention.sliding_window") {
        Some(v) => Some(parse_uint(v, "attention.sliding_window")?).filter(|&n| n > 0),
        None => None,
    };
    let mask_token_id = u32::try_from(parse_uint(
        field("tokenizer.ggml.mask_token_id")?,
        "mask_token_id",
    )?)
    .map_err(|_| candle_core::Error::Msg("DFlash mask_token_id out of u32 range".into()))?;
    Ok(DFlashModelConfig {
        architectures: Some(vec!["DFlash2".into()]),
        hidden_size: dim("embedding_length")?,
        num_hidden_layers: dim("block_count")?,
        num_attention_heads: heads,
        num_key_value_heads: kv,
        head_dim: Some(head_dim),
        intermediate_size: dim("feed_forward_length")?,
        vocab_size,
        rms_norm_eps: field("dflash.attention.layer_norm_rms_epsilon")?.to_f32()? as f64,
        max_position_embeddings: dim("context_length")?,
        rope_theta: Some(field("dflash.rope.freq_base")?.to_f32()? as f64),
        block_size: Some(dim("block_size")?),
        sliding_window,
        is_causal: Some(field("dflash.attention.causal")?.to_bool()?),
        dflash_config: Some(DFlashConfig {
            mask_token_id: Some(mask_token_id),
            target_layer_ids: Some(ids),
            conv_group_size: Some(dim("conv_group_size")?),
            conv_kernel_size: Some(dim("conv_kernel_size")?),
            selector_rank: Some(rank),
            selector_top_k: Some(top),
            block_size: None,
        }),
        attention_bias: None,
        num_target_layers: None,
        hidden_act: None,
        layer_types: None,
        rope_parameters: None,
    })
}

fn mapped_name(name: &str) -> String {
    if let Some((index, part)) = name.strip_prefix("blk.").and_then(|s| s.split_once('.')) {
        let part = match part {
            "attn_q.weight" => "self_attn.q_proj.weight",
            "attn_k.weight" => "self_attn.k_proj.weight",
            "attn_v.weight" => "self_attn.v_proj.weight",
            "attn_output.weight" => "self_attn.o_proj.weight",
            "attn_q_norm.weight" => "self_attn.q_norm.weight",
            "attn_k_norm.weight" => "self_attn.k_norm.weight",
            "attn_norm.weight" => "input_layernorm.weight",
            "ffn_norm.weight" => "post_attention_layernorm.weight",
            "ffn_gate.weight" | "ffn_up.weight" | "ffn_down.weight" => {
                return format!("layers.{index}.mlp.{part}")
            }
            "attn_conv_base" => "attention_conv.base_kernel",
            "attn_conv_proj.weight" => "attention_conv.kernel_projection.weight",
            "ffn_conv_base" => "mlp_conv.base_kernel",
            "ffn_conv_proj.weight" => "mlp_conv.kernel_projection.weight",
            _ => return name.into(),
        };
        return format!("layers.{index}.{part}");
    }
    match name {
        "enc.output_norm.weight" => "hidden_norm.weight",
        "output_norm.weight" => "norm.weight",
        "selector_hidden.weight" => "candidate_selector.hidden_projection.weight",
        "selector_predecessor.weight" => "candidate_selector.predecessor_codebook",
        "selector_successor.weight" => "candidate_selector.successor_codebook",
        _ => name,
    }
    .into()
}

pub(crate) fn normalize(header: &mut Content) -> Result<()> {
    for (name, info) in std::mem::take(&mut header.tensor_infos) {
        if header
            .tensor_infos
            .insert(mapped_name(&name), info)
            .is_some()
        {
            candle_core::bail!("Duplicate DFlash tensor {name}")
        }
    }
    Ok(())
}

#[cfg(all(test, not(feature = "nccl")))]
#[test]
fn packed_assistant_uses_shared_dflash2() -> Result<()> {
    use crate::models::{
        dflash::DFlashDraftModel,
        layers::{distributed::Comm, VarBuilderX},
    };
    use candle_core::{
        quantized::{ggml_file::qtensor_from_ggml, gguf_file, GgmlDType, QTensor},
        DType, Device, Tensor,
    };
    use std::rc::Rc;
    // A single small layer exercises the same loader, convolution, RoPE,
    // FFN, selector and projection boundaries without downloading weights.
    let dir = std::env::temp_dir().join(format!("{}.gguf", uuid::Uuid::new_v4()));
    let fields = [
        ("general.architecture", Value::String("dflash".into())),
        ("dflash.embedding_length", Value::U32(256)),
        ("dflash.block_count", Value::U32(1)),
        ("dflash.attention.head_count", Value::U32(4)),
        ("dflash.attention.head_count_kv", Value::U32(2)),
        ("dflash.attention.key_length", Value::U32(64)),
        ("dflash.attention.value_length", Value::U32(64)),
        ("dflash.feed_forward_length", Value::U32(256)),
        ("dflash.selector_rank", Value::U32(32)),
        ("dflash.selector_top_k", Value::U32(4)),
        ("dflash.block_size", Value::U32(4)),
        ("dflash.conv_group_size", Value::U32(64)),
        ("dflash.conv_kernel_size", Value::U32(3)),
        ("dflash.target_layers", Value::Array(vec![Value::I32(1)])),
        ("dflash.rope.freq_base", Value::F32(10000.)),
        ("dflash.context_length", Value::U32(64)),
        ("dflash.attention.sliding_window", Value::U32(32)),
        ("dflash.attention.causal", Value::Bool(true)),
        ("dflash.attention.layer_norm_rms_epsilon", Value::F32(1e-5)),
        ("tokenizer.ggml.mask_token_id", Value::U32(31)),
    ];
    let q = |rows: usize| {
        let mut data = vec![0xe4; rows * 4 * 18];
        for block in data.chunks_exact_mut(18) {
            block[..2].copy_from_slice(&[0, 0x1c]);
        }
        qtensor_from_ggml(GgmlDType::Q2_0, &data, vec![rows, 256], &Device::Cpu)
    };
    let ones = |shape: &[usize]| {
        QTensor::quantize(
            &Tensor::ones(shape, DType::F32, &Device::Cpu)?,
            GgmlDType::F32,
        )
    };
    let w = q(256)?;
    let kv = q(128)?;
    let proj = q(24)?;
    let sel = q(32)?;
    let norm = ones(&[1, 1, 1, 256])?;
    let qn = ones(&[64])?;
    let base = ones(&[2, 3, 256])?;
    let code = ones(&[1, 1, 32, 32])?;
    gguf_file::write(
        &mut std::fs::File::create(&dir)?,
        &fields.iter().map(|(k, v)| (*k, v)).collect::<Vec<_>>(),
        &[
            ("fc.weight", &w),
            ("enc.output_norm.weight", &norm),
            ("output_norm.weight", &norm),
            ("selector_predecessor.weight", &code),
            ("selector_successor.weight", &code),
            ("selector_hidden.weight", &sel),
            ("blk.0.attn_q.weight", &w),
            ("blk.0.attn_k.weight", &kv),
            ("blk.0.attn_v.weight", &kv),
            ("blk.0.attn_output.weight", &w),
            ("blk.0.attn_q_norm.weight", &qn),
            ("blk.0.attn_k_norm.weight", &qn),
            ("blk.0.attn_norm.weight", &norm),
            ("blk.0.ffn_norm.weight", &norm),
            ("blk.0.ffn_down.weight", &w),
            ("blk.0.ffn_gate.weight", &w),
            ("blk.0.ffn_up.weight", &w),
            ("blk.0.attn_conv_base", &base),
            ("blk.0.ffn_conv_base", &base),
            ("blk.0.attn_conv_proj.weight", &proj),
            ("blk.0.ffn_conv_proj.weight", &proj),
        ],
    )?;
    #[cfg(feature = "metal")]
    let dev = Device::new_metal(0)?;
    #[cfg(feature = "cuda")]
    let dev = Device::new_cuda(0)?;
    let cfg = config(&dir)?;
    assert_eq!(cfg.validate_target(1, 256, Some(32), None)?, 3);
    let vb = VarBuilderX::from_gguf_file(&dir, &dev)?;
    std::fs::remove_file(&dir)?;
    let model = DFlashDraftModel::new(&vb, Rc::new(Comm::default()), &cfg, DType::F16, &dev)?;
    let input = Tensor::ones((4, 256), DType::F16, &dev)?;
    let ctx = model
        .project_layer_hiddens(std::slice::from_ref(&input))?
        .to_dtype(DType::F16)?;
    let y = model.forward(&ctx, &input, &Tensor::arange(0i64, 8, &dev)?)?;
    assert_eq!(y.dtype(), DType::F16);
    let v = y.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
    assert!(v.iter().all(|x| x.is_finite()) && v.iter().any(|x| *x != 0.));
    let logits = Tensor::arange(0u32, 128, &dev)?
        .reshape((4, 32))?
        .to_dtype(DType::F32)?;
    assert_eq!(model.select_candidates(&y, &logits, 0)?, [31; 4]);
    Ok(())
}

#[cfg(all(test, not(feature = "nccl")))]
#[test]
fn dflash_config_accepts_u64_and_optional_sliding_window() -> Result<()> {
    use candle_core::{
        quantized::{gguf_file, GgmlDType, QTensor},
        DType, Device, Tensor,
    };
    let path = std::env::temp_dir().join(format!("{}.gguf", uuid::Uuid::new_v4()));
    let fields = [
        ("general.architecture", Value::String("dflash".into())),
        ("dflash.embedding_length", Value::U64(256)),
        ("dflash.block_count", Value::U64(1)),
        ("dflash.attention.head_count", Value::U64(4)),
        ("dflash.attention.head_count_kv", Value::U64(2)),
        ("dflash.attention.key_length", Value::U64(64)),
        ("dflash.attention.value_length", Value::U64(64)),
        ("dflash.feed_forward_length", Value::U64(256)),
        ("dflash.selector_rank", Value::U64(32)),
        ("dflash.selector_top_k", Value::U64(4)),
        ("dflash.block_size", Value::U64(4)),
        ("dflash.conv_group_size", Value::U64(64)),
        ("dflash.conv_kernel_size", Value::U64(3)),
        (
            "dflash.target_layers",
            Value::Array(vec![
                Value::U64(2),
                Value::U64(14),
                Value::U64(26),
                Value::U64(38),
                Value::U64(50),
            ]),
        ),
        ("dflash.rope.freq_base", Value::F32(10000.)),
        ("dflash.context_length", Value::U64(64)),
        ("dflash.attention.causal", Value::Bool(true)),
        ("dflash.attention.layer_norm_rms_epsilon", Value::F32(1e-5)),
        ("tokenizer.ggml.mask_token_id", Value::U64(31)),
    ];
    let code = QTensor::quantize(
        &Tensor::ones(&[32, 32], DType::F32, &Device::Cpu)?,
        GgmlDType::F32,
    )?;
    gguf_file::write(
        &mut std::fs::File::create(&path)?,
        &fields.iter().map(|(k, v)| (*k, v)).collect::<Vec<_>>(),
        &[("selector_predecessor.weight", &code)],
    )?;
    let cfg = config(&path)?;
    std::fs::remove_file(&path)?;
    assert_eq!(cfg.target_layer_ids(), [1, 13, 25, 37, 49]);
    assert_eq!(cfg.sliding_window, None);
    assert_eq!(cfg.hidden_size, 256);
    assert_eq!(cfg.dflash_config.unwrap().mask_token_id, Some(31));
    Ok(())
}
