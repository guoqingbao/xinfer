//! Normalize HF and GGUF schedules before sizing the page cache.
use crate::utils::config::{Config, EosTokenId, ModelType};
use candle_core::{quantized::gguf_file::Content, Result};
use serde::Deserialize;
use serde_json::{json, Value};

#[derive(Deserialize, Clone)]
pub(crate) struct LinearConfig {
    pub num_heads: usize,
    pub head_dim: usize,
    pub short_conv_kernel_size: usize,
    pub gate_lower_bound: f64,
}
#[derive(Deserialize, Clone)]
pub(crate) struct Plan {
    pub q_lora_rank: usize,
    pub kv_lora_rank: usize,
    pub qk_nope_head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub v_head_dim: usize,
    pub index_head_dim: usize,
    pub index_n_heads: usize,
    pub index_topk: usize,
    pub indexer_types: Vec<String>,
    #[serde(default)]
    pub layer_types: Vec<String>,
    pub linear_attn_config: Option<LinearConfig>,
    #[serde(default)]
    pub hc_mult: usize,
    #[serde(default)]
    pub hc_eps: f64,
    #[serde(default)]
    pub hc_sinkhorn_iters: usize,
    pub swiglu_limit: Option<f64>,
    pub index_kpool: Option<usize>,
    pub index_kpool_always_select_tail: Option<bool>,
    #[serde(default)]
    pub loop_prelude_layers: usize,
    #[serde(default)]
    pub loop_layers: usize,
    #[serde(default)]
    pub loop_cycles: usize,
    #[serde(default)]
    pub loop_swa_window: usize,
    #[serde(default)]
    pub loop_coda_layers: usize,
}

impl Plan {
    pub fn parse(c: &Config) -> Result<Self> {
        let root: Value = serde_json::from_str(c.extra_config_json.as_deref().unwrap_or(""))
            .map_err(candle_core::Error::wrap)?;
        let t = &root["text_config"];
        let p: Self = serde_json::from_value(t.clone()).map_err(candle_core::Error::wrap)?;
        let n = c.num_hidden_layers;
        let arch = c
            .architectures
            .as_ref()
            .and_then(|a| a.first())
            .map(String::as_str);
        let flash = arch == Some("Glm5NextForConditionalGeneration");
        let looping = arch == Some("GlmLoopForConditionalGeneration");
        let moe = c
            .moe_cfg
            .as_ref()
            .ok_or_else(|| candle_core::Error::Msg("GLM requires MoE configuration".into()))?;
        if n == 0
            || p.indexer_types.len() != n
            || p.indexer_types[0] != "full"
            || p.indexer_types
                .iter()
                .any(|x| !matches!(x.as_str(), "full" | "shared"))
            || [
                c.hidden_size,
                c.num_attention_heads,
                p.q_lora_rank,
                p.kv_lora_rank,
                p.qk_nope_head_dim,
                p.v_head_dim,
                p.index_head_dim,
                p.index_n_heads,
                p.index_topk,
                moe.moe_intermediate_size,
                moe.num_experts_per_tok,
            ]
            .contains(&0)
            || p.qk_rope_head_dim % 2 != 0
            || p.qk_rope_head_dim > p.index_head_dim
            || moe.num_experts.unwrap_or_default() < moe.num_experts_per_tok
            || moe.first_k_dense_replace.unwrap_or(0) > n
            || flash != p.linear_attn_config.is_some()
            || looping != (p.loop_layers > 0)
        {
            candle_core::bail!("Invalid GLM-5 dimensions or indexer schedule")
        }
        if !flash
            && (p.index_kpool.is_some()
                || p.layer_types.iter().any(|kind| kind != "indexed_attention"))
            || !looping
                && (p.loop_prelude_layers != 0 || p.loop_cycles != 0 || p.loop_coda_layers != 0)
        {
            candle_core::bail!("Unexpected GLM hybrid or loop metadata")
        }
        if let Some(q) = &c.quantization_config {
            let expected = match q.quant_method.as_str() {
                "fp8" => [128, 128],
                "mxfp8" if looping && q.scale_fmt.as_deref() == Some("ue8m0") => [1, 32],
                _ => candle_core::bail!("Unsupported GLM expert quantization {}", q.quant_method),
            };
            if q.weight_block_size.as_deref() != Some(&expected)
                || q.fmt.as_ref().is_some_and(|s| s != "e4m3")
            {
                candle_core::bail!("Unsupported GLM FP8 block layout")
            }
        }
        if let Some(l) = &p.linear_attn_config {
            if p.layer_types.len() != n
                || p.layer_types.iter().any(|k| {
                    !matches!(k.as_str(), "linear_attention" | "deepseek_sparse_attention")
                })
                || p.indexer_types.iter().any(|x| x != "full")
                || p.hc_mult != 4
                || p.hc_sinkhorn_iters == 0
                || p.hc_eps <= 0.
                || p.qk_rope_head_dim != 0
                || l.num_heads == 0
                || l.head_dim == 0
                || l.gate_lower_bound >= 0.
                || l.short_conv_kernel_size != 4
                || p.index_kpool != Some(4)
                || p.index_topk % 4 != 0
                || p.index_kpool_always_select_tail != Some(true)
                || p.swiglu_limit.is_none_or(|v| v <= 0.)
            {
                candle_core::bail!("Unsupported GLM Flash hybrid configuration")
            }
        }
        if looping
            && (p.loop_cycles != 2
                || p.loop_swa_window == 0
                || p.loop_prelude_layers
                    .checked_add(p.loop_layers)
                    .and_then(|x| x.checked_add(p.loop_coda_layers))
                    != Some(n)
                || p.indexer_types[p.loop_prelude_layers] != "full")
        {
            candle_core::bail!("Invalid GLM loop boundaries or indexer schedule")
        }
        Ok(p)
    }
    pub fn linear(&self, i: usize) -> bool {
        self.layer_types
            .get(i)
            .is_some_and(|s| s == "linear_attention")
    }
    pub fn full(&self, i: usize) -> bool {
        self.indexer_types[i] == "full"
    }
    pub fn width(&self, i: usize) -> usize {
        if self.linear(i) {
            return 0;
        }
        self.kv_lora_rank
            + self.qk_rope_head_dim
            + if self.full(i) {
                self.index_head_dim * if self.index_kpool.is_some() { 2 } else { 1 }
            } else {
                0
            }
    }
}

pub(crate) fn cache_layout(c: &Config) -> Result<Option<Vec<(usize, usize)>>> {
    if !matches!(
        c.architectures
            .as_deref()
            .and_then(ModelType::from_architectures),
        Some(ModelType::Glm5Family)
    ) {
        return Ok(None);
    }
    let t = Plan::parse(c)?;
    Ok(Some(
        (0..c.num_hidden_layers)
            .map(|i| (1, t.width(i).max(1).div_ceil(32) * 16))
            .collect(),
    ))
}

// Keep older GLM-5 checkpoints on their existing route.
pub(crate) fn normalize_dsa(c: &mut Config) -> Result<()> {
    if !c
        .architectures
        .as_ref()
        .and_then(|a| a.first())
        .is_some_and(|s| s == "GlmMoeDsaForCausalLM")
    {
        return Ok(());
    }
    let text: Value = serde_json::from_str(c.extra_config_json.as_deref().unwrap_or("{}"))
        .map_err(candle_core::Error::wrap)?;
    if text["indexer_types"]
        .as_array()
        .is_some_and(|v| v.iter().any(|t| t == "shared"))
    {
        c.architectures = Some(vec!["Glm5DsaForCausalLM".into()]);
        c.extra_config_json = Some(json!({"text_config":text}).to_string());
    }
    Ok(())
}

pub(crate) fn apply_gguf(c: &mut Config, ct: &Content, arch: &str) -> Result<()> {
    if !matches!(arch, "glm-dsa" | "glm-loop" | "glm5-next") {
        return Ok(());
    }
    let n = c.num_hidden_layers;
    let get = |key: &str| {
        ct.metadata
            .get(&format!("{arch}.{key}"))
            .ok_or_else(|| candle_core::Error::Msg(format!("missing {arch}.{key}")))
    };
    let int = |key: &str| get(key)?.to_u32().map(|x| x as usize);
    let real = |key: &str| get(key)?.to_f32();
    let flash = arch == "glm5-next";
    let kinds = if let Ok(v) = get("attention.indexer.types") {
        v.to_vec()?
            .iter()
            .take(n)
            .map(|v| Ok(if v.to_bool()? { "full" } else { "shared" }))
            .collect::<Result<Vec<_>>>()?
    } else if flash {
        vec!["full"; n]
    } else if arch == "glm-dsa"
        && n == 78
        && c.max_position_embeddings == 1048576
        && c.hidden_size == 6144
    {
        // Unsloth 5.3 has placeholder indexer projections on shared layers.
        (0..n)
            .map(|i| {
                if i < 2 || i % 4 == 2 {
                    "full"
                } else {
                    "shared"
                }
            })
            .collect()
    } else if arch == "glm-dsa" {
        return Ok(());
    } else {
        candle_core::bail!("Missing GLM loop indexer types")
    };
    if arch == "glm-dsa" && !kinds.contains(&"shared") {
        return Ok(());
    }
    let rope = int("rope.dimension_count")?;
    let nope = int("attention.key_length_mla")?
        .checked_sub(rope)
        .ok_or_else(|| candle_core::Error::Msg("Invalid GLM rotary dimension".into()))?;
    let mut t = json!({
        "q_lora_rank":int("attention.q_lora_rank")?,"kv_lora_rank":int("attention.kv_lora_rank")?,
        "qk_nope_head_dim":nope,"qk_rope_head_dim":rope,"v_head_dim":int("attention.value_length_mla")?,
        "index_n_heads":int("attention.indexer.head_count")?,"index_head_dim":int("attention.indexer.key_length")?,
        "index_topk":int("attention.indexer.top_k")?,"indexer_types":kinds
    });
    if flash {
        let layers = get("attention.head_count_kv")?
            .to_vec()?
            .iter()
            .take(n)
            .map(|v| match crate::utils::gguf_value_u32(v) {
                Some(0) => Ok("linear_attention"),
                Some(1) => Ok("deepseek_sparse_attention"),
                _ => candle_core::bail!("Invalid GLM Flash head count"),
            })
            .collect::<Result<Vec<_>>>()?;
        t["layer_types"] = json!(layers);
        t["linear_attn_config"] = json!({"num_heads":c.num_attention_heads,"head_dim":int("kda.head_dim")?,
            "short_conv_kernel_size":int("ssm.conv_kernel")?,"gate_lower_bound":real("kda.gate_lower_bound")?});
        t["hc_mult"] = json!(int("hyper_connection.count")?);
        t["hc_eps"] = json!(real("hyper_connection.epsilon")?);
        t["hc_sinkhorn_iters"] = json!(int("hyper_connection.sinkhorn_iterations")?);
        t["index_kpool"] = json!(int("attention.indexer.kpool")?);
        t["index_kpool_always_select_tail"] = json!(get("attention.indexer.kpool_select_tail")
            .map(|v| v.to_bool())
            .unwrap_or(Ok(true))?);
        let limits = get("swiglu_clamp_exp")?.to_vec()?;
        let shared = get("swiglu_clamp_shexp")?.to_vec()?;
        let limit = limits
            .first()
            .ok_or_else(|| candle_core::Error::Msg("Empty SwiGLU limits".into()))?
            .to_f32()?;
        if [limits, shared].iter().any(|values| {
            values.len() < n
                || values
                    .iter()
                    .take(n)
                    .any(|v| v.to_f32().ok() != Some(limit))
        }) {
            candle_core::bail!("Expected uniform Flash SwiGLU limits")
        }
        t["swiglu_limit"] = json!(limit);
    } else if arch == "glm-loop" {
        let (start, end) = (int("loop.start")?, int("loop.end")?);
        if start >= end || end > n {
            candle_core::bail!("Invalid GLM loop interval")
        }
        t["loop_prelude_layers"] = json!(start);
        t["loop_layers"] = json!(end - start);
        t["loop_coda_layers"] = json!(n - end);
        t["loop_cycles"] = json!(int("loop.count")?);
        t["loop_swa_window"] = json!(int("attention.sliding_window")?);
    } else {
        c.architectures = Some(vec!["Glm5DsaForCausalLM".into()]);
    }
    c.tie_word_embeddings = Some(false);
    c.extra_config_json = Some(json!({"text_config":t}).to_string());
    if let Some(m) = c.moe_cfg.as_mut() {
        m.scoring_func = Some("sigmoid".into())
    }
    let stops = ["eos", "eot", "eom"]
        .iter()
        .filter_map(|k| {
            ct.metadata
                .get(&format!("tokenizer.ggml.{k}_token_id"))?
                .to_u32()
                .ok()
        })
        .collect();
    c.eos_token_id = Some(EosTokenId::Multiple(stops));
    Plan::parse(c)?;
    Ok(())
}

pub(crate) fn stateful(arch: &str) -> bool {
    matches!(
        arch,
        "Glm5NextForConditionalGeneration" | "GlmLoopForConditionalGeneration"
    )
}

pub(crate) fn slot_size(config: &Config) -> Option<(usize, usize)> {
    if !stateful(config.architectures.as_ref()?.first()?) {
        return None;
    }
    let p = Plan::parse(config).ok()?;
    if let Some(l) = p.linear_attn_config {
        let count = p
            .layer_types
            .iter()
            .filter(|x| x.as_str() == "linear_attention")
            .count();
        Some((
            count * l.num_heads * l.head_dim * (4 * l.head_dim + 9 * 2),
            count,
        ))
    } else {
        Some((
            p.loop_layers * p.loop_swa_window * (p.kv_lora_rank + p.qk_rope_head_dim) * 2,
            p.loop_layers,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn profile(arch: &str) -> Config {
        let fields = json!({
            "architectures":[arch], "num_attention_heads":64, "num_key_value_heads":64,
            "max_position_embeddings":1048576, "hidden_size":6144, "num_hidden_layers":78,
            "rms_norm_eps":1e-6, "hidden_act":"silu", "n_routed_experts":256,
            "moe_intermediate_size":2048, "num_experts_per_tok":8
        });
        let mut c: Config = serde_json::from_value(fields.clone()).unwrap();
        c.moe_cfg = Some(serde_json::from_value(fields).unwrap());
        c
    }

    #[test]
    fn only_shared_dsa_switches_from_legacy_glm5() -> Result<()> {
        let mut c = profile("GlmMoeDsaForCausalLM");
        for types in [json!(null), json!(["full", "full"])] {
            c.extra_config_json = Some(json!({"indexer_types":types}).to_string());
            normalize_dsa(&mut c)?;
            assert_eq!(c.architectures.as_ref().unwrap()[0], "GlmMoeDsaForCausalLM");
            assert!(cache_layout(&c)?.is_none());
        }
        c.extra_config_json = Some(json!({"indexer_types":["full","shared"]}).to_string());
        normalize_dsa(&mut c)?;
        assert_eq!(c.architectures.as_ref().unwrap()[0], "Glm5DsaForCausalLM");
        assert!(cache_layout(&c).is_err(), "reject truncated schedule");
        Ok(())
    }

    #[test]
    fn loop_reuses_physical_layers_and_needs_a_full_first_indexer() -> Result<()> {
        let mut c = profile("GlmLoopForConditionalGeneration");
        let types: Vec<_> = (0..78)
            .map(|i| {
                if i < 2 || i % 4 == 2 {
                    "full"
                } else {
                    "shared"
                }
            })
            .collect();
        let mut text = json!({
            "q_lora_rank":2048, "kv_lora_rank":512, "qk_nope_head_dim":192, "qk_rope_head_dim":64,
            "v_head_dim":256, "index_head_dim":128, "index_n_heads":32, "index_topk":2048,
            "indexer_types":types, "loop_prelude_layers":26, "loop_layers":28, "loop_cycles":2,
            "loop_swa_window":128, "loop_coda_layers":24
        });
        let set = |c: &mut Config, t: &Value| {
            c.extra_config_json = Some(json!({"text_config":t}).to_string());
        };
        set(&mut c, &text);
        let pages = cache_layout(&c)?.unwrap();
        assert_eq!(pages.len(), 78);
        assert_eq!(pages.iter().filter(|&&(_, d)| d == 352).count(), 21);
        assert_eq!(slot_size(&c), Some((28 * 128 * 576 * 2, 28)));
        for (key, invalid) in [
            ("loop_cycles", 3),
            ("loop_prelude_layers", 27),
            ("loop_swa_window", 0),
        ] {
            let mut bad = text.clone();
            bad[key] = json!(invalid);
            set(&mut c, &bad);
            assert!(Plan::parse(&c).is_err(), "{key}");
        }
        text["indexer_types"][26] = json!("shared");
        set(&mut c, &text);
        assert!(Plan::parse(&c).is_err());
        Ok(())
    }

    #[test]
    fn mxfp8_scale_bytes_are_biased_exponents() -> Result<()> {
        use crate::models::layers::moe::ue8m0_scales;
        use candle_core::{Device, Tensor};
        let x = Tensor::new(&[[0u8, 126, 127], [128, 129, 255]], &Device::Cpu)?;
        let out = ue8m0_scales(&x)?.to_vec2::<f32>()?;
        assert_eq!(out[0], [f32::from_bits(1 << 22), 0.5, 1.0]);
        assert_eq!(&out[1][..2], &[2.0, 4.0]);
        assert!(out[1][2].is_nan());
        Ok(())
    }
}
