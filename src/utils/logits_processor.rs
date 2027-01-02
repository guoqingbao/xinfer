use super::config::SamplingParams;
#[cfg(feature = "cuda")]
use attention_rs::sort::ArgSortOp; //Use our custom sort kernel, fix kernel crash on A100
use candle_core::D;
use candle_core::{DType, Error, Result, Tensor};
use parking_lot::Mutex;
use rand::{distr::Distribution, RngCore, SeedableRng};
use rayon::iter::IntoParallelIterator;
use rayon::iter::ParallelIterator;
#[cfg(feature = "metal")]
use rayon::prelude::{IndexedParallelIterator, IntoParallelRefMutIterator};
use std::sync::Arc;
#[derive(Clone, PartialEq, Debug)]
pub enum Sampling {
    ArgMax,
    All { temperature: f32 },
    TopK { k: usize, temperature: f32 },
    TopP { p: f32, temperature: f32 },
    TopKThenTopP { k: usize, p: f32, temperature: f32 },
}

pub struct LogitsProcessor {
    rng: Arc<Mutex<rand::rngs::StdRng>>,
    pub sampling: Sampling,
    #[cfg(feature = "cuda")]
    fast_sampler: attention_rs::sampler::Sampler,
}

impl LogitsProcessor {
    pub fn from_sampling(seed: u64, sampling: Sampling) -> Self {
        let rng = rand::rngs::StdRng::seed_from_u64(seed);
        Self {
            rng: Arc::new(Mutex::new(rng)),
            sampling,
            #[cfg(feature = "cuda")]
            fast_sampler: attention_rs::sampler::Sampler::new(),
        }
    }

    pub fn new(
        seed: u64,
        temperature: Option<f32>,
        top_k: Option<isize>,
        top_p: Option<f32>,
    ) -> Self {
        let strategy = LogitsProcessor::get_strategy(temperature, top_k, top_p);
        Self::from_sampling(seed, strategy)
    }

    pub fn get_strategy(
        temperature: Option<f32>,
        top_k: Option<isize>,
        top_p: Option<f32>,
    ) -> Sampling {
        let temperature = temperature.and_then(|v| if v < 1e-7 { None } else { Some(v) });
        let top_k: Option<usize> = top_k.filter(|&k| k > 0).map(|k| k as usize);

        let temperature: Option<f32> = temperature.filter(|&t| t > 0.0);

        // With top-p disabled, avoid the CUDA nucleus sampler's 256-token cap.
        let top_p = top_p.filter(|&p| p != 1.);
        match (temperature, top_k, top_p) {
            (None, _, _) => Sampling::ArgMax,
            (Some(temperature), None, None) => Sampling::All { temperature },
            (Some(temperature), Some(k), None) => Sampling::TopK { k, temperature },
            (Some(temperature), None, Some(p)) => Sampling::TopP { p, temperature },
            (Some(temperature), Some(k), Some(p)) => Sampling::TopKThenTopP { k, p, temperature },
        }
    }

    fn sample_argmax(&self, logits: &Tensor) -> Result<Vec<u32>> {
        #[cfg(feature = "cuda")]
        if logits.device().is_cuda() {
            return attention_rs::sampler::greedy_argmax(logits);
        }
        let next_tokens = logits.argmax(D::Minus1)?.to_vec1::<u32>()?;
        Ok(next_tokens)
    }

    fn sample_multinomial(&self, prs: &Vec<f32>) -> Result<u32> {
        let distr = rand::distr::weighted::WeightedIndex::new(prs).map_err(Error::wrap)?;
        let mut rng = self.rng.lock();
        let next_token = distr.sample(&mut *rng) as u32;
        Ok(next_token)
    }

    // Preserve token order for the final RNG draw. Most rows reach the
    // nucleus threshold in a small prefix. Sort the rest only if needed.
    #[cfg(feature = "metal")]
    fn retain_nucleus(prs: &mut [f32], p: f32) {
        if !(p > 0. && p < 1.) {
            return;
        }
        let mut order: Vec<_> = (0..prs.len()).collect();
        let compare = |&a: &usize, &b: &usize| prs[b].total_cmp(&prs[a]).then(a.cmp(&b));
        let prefix = 256.min(order.len());
        if prefix < order.len() {
            order.select_nth_unstable_by(prefix, compare);
        }
        order[..prefix].sort_unstable_by(compare);
        let mut sum = 0.;
        let mut keep = 0;
        while keep < order.len() && sum < p {
            if keep == prefix {
                order[prefix..].sort_unstable_by(compare);
            }
            sum += prs[order[keep]];
            keep += 1;
        }
        for &i in &order[keep..] {
            prs[i] = 0.;
        }
    }

    /// top-p sampling (or "nucleus sampling") samples from the smallest set of tokens that exceed
    /// probability top_p. This way we never sample tokens that have very low probabilities and are
    /// less likely to go "off the rails".
    fn sample_topp(&self, logits: &Tensor, top_p: f32) -> Result<Vec<u32>> {
        #[cfg(feature = "metal")]
        if logits.device().is_metal() {
            let mut rows = logits.to_vec2::<f32>()?;
            rows.par_iter_mut()
                .for_each(|row| Self::retain_nucleus(row, top_p));
            return rows
                .iter()
                .map(|row| self.sample_multinomial(row))
                .collect();
        }
        #[cfg(feature = "cuda")]
        let asort = logits.arg_sort(false)?;
        #[cfg(not(feature = "cuda"))]
        let asort = logits
            .to_device(&candle_core::Device::Cpu)?
            .arg_sort_last_dim(false)?;
        let asort: Vec<Vec<u32>> = asort.to_vec2()?;
        let sorted: Vec<Vec<f32>> = logits.to_vec2()?;
        let batch = logits.layout().dims()[0];
        let vec_ret: Result<Vec<u32>> = (0..batch)
            .into_par_iter()
            .map(|b| {
                let indices: Vec<u32> = asort[b].to_vec();
                let mut prs: Vec<f32> = sorted[b].to_vec();
                // Clamp smaller probabilities to zero.
                let mut cumsum = 0.;
                for index in &indices {
                    if cumsum >= top_p {
                        prs[*index as usize] = 0.0;
                    } else {
                        cumsum += prs[*index as usize];
                    }
                }
                // Sample with clamped probabilities.
                self.sample_multinomial(&prs)
            })
            .collect();
        vec_ret
    }

    // top-k sampling samples from the k tokens with the largest probabilities.
    fn sample_topk(&self, logits: &Tensor, top_k: usize) -> Result<Vec<u32>> {
        #[cfg(feature = "cuda")]
        let (sorted, asort) = logits.sort(false)?;
        #[cfg(not(feature = "cuda"))]
        let (sorted, asort) = logits
            .to_device(&candle_core::Device::Cpu)?
            .sort_last_dim(false)?;
        let sorted = sorted
            .narrow(candle_core::D::Minus1, 0, top_k)?
            .contiguous()?;
        let asort = asort
            .narrow(candle_core::D::Minus1, 0, top_k)?
            .contiguous()?;

        let asort: Vec<Vec<u32>> = asort.to_vec2()?;
        let sorted: Vec<Vec<f32>> = sorted.to_vec2()?;
        let batch = logits.layout().dims()[0];
        let vec_ret: Result<Vec<u32>> = (0..batch)
            .into_par_iter()
            .map(|b| {
                let indices: Vec<u32> = asort[b].clone();
                let prs: Vec<f32> = sorted[b].clone();
                let index = self.sample_multinomial(&prs)?;
                Ok(indices[index as usize] as u32)
            })
            .collect();
        vec_ret
    }

    // top-k sampling samples from the k tokens with the largest probabilities.
    // then top-p sampling.
    fn sample_topk_topp(&self, logits: &Tensor, top_k: usize, top_p: f32) -> Result<Vec<u32>> {
        #[cfg(feature = "cuda")]
        let (sorted, asort) = logits.sort(false)?;
        #[cfg(not(feature = "cuda"))]
        let (sorted, asort) = logits
            .to_device(&candle_core::Device::Cpu)?
            .sort_last_dim(false)?;

        let sorted = sorted
            .narrow(candle_core::D::Minus1, 0, top_k)?
            .contiguous()?;
        let asort = asort
            .narrow(candle_core::D::Minus1, 0, top_k)?
            .contiguous()?;

        let asort: Vec<Vec<u32>> = asort.to_vec2()?;
        let sorted: Vec<Vec<f32>> = sorted.to_vec2()?;

        let batch = logits.layout().dims()[0];

        let vec_ret: Result<Vec<u32>> = (0..batch)
            .into_par_iter()
            .map(|b| {
                let indices = asort[b].clone();
                let mut prs = sorted[b].clone();

                // Top-p follows top-k, so calculate its cutoff against the
                // renormalized top-k candidate distribution.
                let top_k_mass = prs.iter().sum::<f32>();
                if top_k_mass > 0.0 {
                    for probability in &mut prs {
                        *probability /= top_k_mass;
                    }
                }
                let index = if top_p <= 0.0 || top_p >= 1.0 {
                    self.sample_multinomial(&prs)
                        .map_err(candle_core::Error::wrap)?
                } else {
                    let mut cumsum = 0.;
                    for i in 0..prs.len() {
                        if cumsum >= top_p {
                            prs[i] = 0.0;
                        } else {
                            cumsum += prs[i];
                        }
                    }

                    // Sample with clamped probabilities.
                    self.sample_multinomial(&prs)
                        .map_err(candle_core::Error::wrap)?
                };

                Ok(indices[index as usize] as u32)
            })
            .collect();

        vec_ret
    }

    #[cfg(feature = "metal")]
    fn metal_topk(scaled: &Tensor, k: usize) -> Result<(Tensor, Tensor)> {
        if k <= 64 && scaled.dim(1)? > 4096 {
            return attention_rs::topk::vocab_topk(scaled, k);
        }
        let ids = scaled
            .arg_sort_last_dim(false)?
            .narrow(1, 0, k)?
            .contiguous()?;
        Ok((scaled.gather(&ids, 1)?, ids))
    }

    #[cfg(feature = "metal")]
    fn sample_metal_topk(
        &self,
        logits: &Tensor,
        top_k: usize,
        temperature: f32,
        top_p: Option<f32>,
    ) -> Result<Vec<u32>> {
        let logits = logits.to_dtype(DType::F32)?.contiguous()?;
        let vocab_size = *logits
            .dims()
            .last()
            .ok_or_else(|| Error::Msg("sampling received empty logits".into()))?;
        let top_k = top_k.min(vocab_size);
        if top_k == 0 {
            return Err(Error::Msg("sampling top-k must be positive".into()));
        }

        // Transfer only the selected candidates to the host.
        let scaled = (&logits / temperature as f64)?;
        let (top_logits, top_indices) = Self::metal_topk(&scaled, top_k)?;
        // Normalize after top-k filtering, matching the sampler chain used by
        // llama.cpp. This softmax is only over the selected candidates.
        let probabilities = candle_nn::ops::softmax_last_dim(&top_logits)?.contiguous()?;
        let indices = top_indices.to_vec2::<u32>()?;
        let probabilities = probabilities.to_vec2::<f32>()?;

        let mut tokens = Vec::with_capacity(indices.len());
        for (indices, mut probabilities) in indices.into_iter().zip(probabilities) {
            Self::filter_top_p(&mut probabilities, top_p);
            let candidate = self.sample_multinomial(&probabilities)? as usize;
            tokens.push(indices[candidate]);
        }
        Ok(tokens)
    }

    #[cfg(feature = "metal")]
    fn sample_metal_full(
        &self,
        logits: &Tensor,
        temperatures: impl Iterator<Item = f32>,
    ) -> Result<Vec<u32>> {
        let draws: Vec<_> = {
            let mut rng = self.rng.lock();
            temperatures
                .enumerate()
                .map(|(row, t)| (row, t, rng.next_u64()))
                .collect()
        };
        attention_rs::sampler::sample_full_metal(logits, &draws)
    }

    /// Group rows by selection method even when k, p and temperature vary.
    /// RNG draws stay in request order and skip greedy rows.
    #[cfg(feature = "metal")]
    pub(crate) fn sample_metal_batch(
        &self,
        logits: &Tensor,
        strategies: &[Sampling],
    ) -> Result<Vec<u32>> {
        let (batch, vocab) = logits.dims2()?;
        if batch == 0 || batch != strategies.len() || vocab == 0 {
            candle_core::bail!("expected a nonempty sampling strategy per logits row");
        }
        if strategies.iter().all(|s| s == &strategies[0]) {
            return self.sample_with_strategy(logits, &strategies[0]);
        }
        if strategies.iter().all(|s| matches!(s, Sampling::All { .. })) {
            return self.sample_metal_full(
                logits,
                strategies.iter().filter_map(|s| match s {
                    Sampling::All { temperature } => Some(*temperature),
                    _ => None,
                }),
            );
        }
        let dev = logits.device();
        let mut inv_temp = Vec::with_capacity(batch);
        let mut widths = Vec::with_capacity(batch);
        let mut top_p = Vec::with_capacity(batch);
        let mut limited = Vec::new();
        let mut nucleus = Vec::new();
        for (row, strategy) in strategies.iter().enumerate() {
            let (temperature, k, p) = match *strategy {
                Sampling::ArgMax => (1., Some(1), None),
                Sampling::TopK { k, temperature } => (temperature, Some(k), None),
                Sampling::TopKThenTopP { k, temperature, p } => (temperature, Some(k), Some(p)),
                Sampling::All { temperature } => (temperature, None, None),
                Sampling::TopP { temperature, p } => (temperature, None, Some(p)),
            };
            if k == Some(0) {
                candle_core::bail!("sampling top-k must be positive");
            }
            inv_temp.push((1.0 / f64::from(temperature)) as f32);
            widths.push(k.unwrap_or(vocab).min(vocab));
            top_p.push(p);
            if k.is_some() {
                limited.push(row as u32);
            } else if p.is_some() {
                nucleus.push(row as u32);
            }
        }
        let scaled = logits
            .to_dtype(DType::F32)?
            .broadcast_mul(&Tensor::from_vec(inv_temp, (batch, 1), dev)?)?;
        let select_rows = |rows: &[u32]| {
            if rows.len() == batch {
                Ok(scaled.clone())
            } else {
                scaled.index_select(&Tensor::from_slice(rows, rows.len(), dev)?, 0)
            }
        };
        let candidates = if let Some(k) = limited.iter().map(|&i| widths[i as usize]).max() {
            let (mut scores, indices) = Self::metal_topk(&select_rows(&limited)?, k)?;
            if limited.iter().any(|&i| widths[i as usize] != k) {
                // Mask before softmax, so top-p sees the normalized top-k distribution.
                let mask: Vec<_> = limited
                    .iter()
                    .flat_map(|&row| {
                        let width = widths[row as usize];
                        (0..k).map(move |col| u8::from(col < width))
                    })
                    .collect();
                scores = Tensor::from_vec(mask, (limited.len(), k), dev)?.where_cond(
                    &scores,
                    &Tensor::full(f32::NEG_INFINITY, scores.shape(), dev)?,
                )?;
            }
            Some((indices, candle_nn::ops::softmax_last_dim(&scores)?))
        } else {
            None
        };
        let mut tokens = vec![0; batch];
        let mut probabilities = vec![Vec::new(); batch];
        let mut token_ids = vec![Vec::new(); batch];
        if !nucleus.is_empty() {
            let mut prs =
                candle_nn::ops::softmax_last_dim(&select_rows(&nucleus)?)?.to_vec2::<f32>()?;
            prs.par_iter_mut().enumerate().for_each(|(i, row)| {
                if let Some(p) = top_p[nucleus[i] as usize] {
                    Self::retain_nucleus(row, p);
                }
            });
            for (&row, row_probs) in nucleus.iter().zip(prs) {
                probabilities[row as usize] = row_probs;
            }
        }
        if let Some((ids, probs)) = candidates {
            for ((&row, ids), mut probs) in limited
                .iter()
                .zip(ids.to_vec2::<u32>()?)
                .zip(probs.to_vec2::<f32>()?)
            {
                let i = row as usize;
                probs.truncate(widths[i]);
                Self::filter_top_p(&mut probs, top_p[i]);
                probabilities[i] = probs;
                token_ids[i] = ids;
            }
        }
        // Assign each unrestricted row its key in request order, interleaved
        // with filtered draws. Gather only the winning IDs from the GPU.
        let mut draws = Vec::new();
        for i in 0..batch {
            if let Sampling::All { temperature } = strategies[i] {
                draws.push((i, temperature, self.rng.lock().next_u64()));
                continue;
            }
            tokens[i] = if strategies[i] == Sampling::ArgMax {
                token_ids[i][0]
            } else {
                let index = self.sample_multinomial(&probabilities[i])?;
                if token_ids[i].is_empty() {
                    index
                } else {
                    token_ids[i][index as usize]
                }
            };
        }
        if !draws.is_empty() {
            let ids = attention_rs::sampler::sample_full_metal(logits, &draws)?;
            for ((row, _, _), id) in draws.into_iter().zip(ids) {
                tokens[row] = id;
            }
        }
        Ok(tokens)
    }

    #[cfg(feature = "metal")]
    fn filter_top_p(probabilities: &mut [f32], top_p: Option<f32>) {
        if let Some(p) = top_p.filter(|&p| p > 0. && p < 1.) {
            let mut cumulative = 0.;
            for probability in probabilities {
                if cumulative >= p {
                    *probability = 0.;
                } else {
                    cumulative += *probability;
                }
            }
        }
    }

    /// Sample tokens using a pre-computed sampling strategy.
    /// This is more efficient than `sample()` when the strategy is already computed and cached.
    pub fn sample_with_strategy(&self, logits: &Tensor, sampling: &Sampling) -> Result<Vec<u32>> {
        #[cfg(feature = "metal")]
        if logits.device().is_metal() {
            match sampling {
                Sampling::All { temperature } => {
                    return self.sample_metal_full(
                        logits,
                        std::iter::repeat_n(*temperature, logits.dim(0)?),
                    );
                }
                Sampling::TopK { k, temperature } => {
                    return self.sample_metal_topk(logits, *k, *temperature, None);
                }
                Sampling::TopKThenTopP { k, p, temperature } => {
                    return self.sample_metal_topk(logits, *k, *temperature, Some(*p));
                }
                _ => {}
            }
        }

        #[cfg(feature = "cuda")]
        if logits.device().is_cuda() {
            let seed = || self.rng.lock().next_u64();
            let (k, p, temperature) = match *sampling {
                Sampling::ArgMax => return self.sample_argmax(&logits.to_dtype(DType::F32)?),
                Sampling::All { temperature } => {
                    return self
                        .fast_sampler
                        .sample_full_cuda(logits, temperature, seed());
                }
                Sampling::TopKThenTopP { k, p, temperature } => (k, p, temperature),
                Sampling::TopK { k, temperature } => (k, 1., temperature),
                // The existing CUDA nucleus kernel considers up to 256 candidates.
                Sampling::TopP { p, temperature } => (256, p, temperature),
            };
            return self
                .fast_sampler
                .sample_cuda(logits, k, p, temperature, seed());
        }

        let logits = logits.to_dtype(DType::F32)?;
        let batch = logits.layout().dims()[0];
        let prs = |temperature: f64| -> Result<Tensor> {
            let logits = (&logits / temperature)?;
            let prs = candle_nn::ops::softmax_last_dim(&logits)?;
            Ok(prs)
        };

        let next_tokens = match sampling {
            Sampling::ArgMax => self.sample_argmax(&logits)?,
            Sampling::All { temperature } => {
                let prs = prs(*temperature as f64)?.to_vec2()?;
                (0..batch)
                    .map(|b| self.sample_multinomial(&prs[b]))
                    .collect::<Result<_>>()?
            }
            Sampling::TopP { p, temperature } => {
                let prs = prs(*temperature as f64)?;
                if *p <= 0.0 || *p >= 1.0 {
                    // simply sample from the predicted probability distribution
                    let prs = prs.to_vec2()?;
                    (0..batch)
                        .map(|b| self.sample_multinomial(&prs[b]))
                        .collect::<Result<_>>()?
                } else {
                    // top-p (nucleus) sampling, clamping the least likely tokens to zero
                    self.sample_topp(&prs, *p as f32)?
                }
            }
            Sampling::TopK { k, temperature } => {
                let prs = prs(*temperature as f64)?;
                self.sample_topk(&prs, *k)?
            }
            Sampling::TopKThenTopP { k, p, temperature } => {
                let prs = prs(*temperature as f64)?;
                self.sample_topk_topp(&prs, *k, *p as f32)?
            }
        };
        Ok(next_tokens)
    }

    pub fn sample(
        &self,
        logits: &Tensor,
        sampling_params: &Option<SamplingParams>,
    ) -> Result<Vec<u32>> {
        let sampling = sampling_params.as_ref().map_or_else(
            || self.sampling.to_owned(),
            |param| LogitsProcessor::get_strategy(param.temperature, param.top_k, param.top_p),
        );
        self.sample_with_strategy(logits, &sampling)
    }

    pub fn apply_batch_repeat_penalty(
        &self,
        logits: &Tensor,
        frequency_penalties: Vec<f32>,
        presence_penalties: Vec<f32>,
        context: Vec<Vec<u32>>,
    ) -> Result<Tensor> {
        let (batch, vocab) = logits.dims2()?;
        if context.len() != batch
            || frequency_penalties.len() != batch
            || presence_penalties.len() != batch
        {
            candle_core::bail!("penalty parameters and history must match the logits batch");
        }
        let logits = logits.to_dtype(DType::F32)?;
        // Count only generated tokens. Send sparse updates to the device
        // instead of copying every vocabulary row to the host and back.
        let mut indices = Vec::new();
        let mut frequency = Vec::new();
        let mut presence = Vec::new();
        for (row, mut history) in context.into_iter().enumerate() {
            let freq = frequency_penalties[row];
            let pres = presence_penalties[row];
            if freq == 0.0 && pres == 0.0 {
                continue;
            }
            history.sort_unstable();
            for group in history.chunk_by(|a, b| a == b) {
                let token = group[0] as usize;
                if token < vocab {
                    indices.push(u32::try_from(row * vocab + token).map_err(Error::wrap)?);
                    frequency.push(-(group.len() as f32 * freq));
                    presence.push(-pres);
                }
            }
        }
        if indices.is_empty() {
            return Ok(logits);
        }
        let n = indices.len();
        let dev = logits.device();
        let ids = Tensor::from_vec(indices, n, dev)?;
        let mut adjusted = logits.flatten_all()?;
        // Keep the original two F32 subtraction steps, including rounding.
        for delta in [frequency, presence] {
            if delta.iter().any(|&x| x != 0.0) {
                adjusted = adjusted.scatter_add(&ids, &Tensor::from_vec(delta, n, dev)?, 0)?;
            }
        }
        adjusted.reshape((batch, vocab))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    #[test]
    fn top_p_one_does_not_truncate_the_vocabulary() {
        assert_eq!(
            LogitsProcessor::get_strategy(Some(1.), None, Some(1.)),
            Sampling::All { temperature: 1. }
        );
        assert_eq!(
            LogitsProcessor::get_strategy(Some(1.), Some(32), Some(1.)),
            Sampling::TopK {
                k: 32,
                temperature: 1.
            }
        );
        assert_eq!(
            LogitsProcessor::get_strategy(Some(0.), None, Some(1.)),
            Sampling::ArgMax
        );
    }

    #[test]
    fn full_gpu_sampling_uses_the_entire_vocabulary_and_respects_filters() -> Result<()> {
        #[cfg(feature = "cuda")]
        let dev = Device::new_cuda(0)?;
        #[cfg(feature = "metal")]
        let dev = Device::new_metal(0)?;
        let logits = Tensor::zeros((128, 1024), DType::F32, &dev)?;
        let strategy = LogitsProcessor::get_strategy(Some(1.), None, Some(1.));
        let sampler = LogitsProcessor::from_sampling(42, strategy.clone());
        let ids = sampler.sample_with_strategy(&logits, &strategy)?;
        assert!(ids.iter().any(|&id| id >= 512));
        assert_eq!(
            ids,
            LogitsProcessor::new(42, Some(1.), None, None).sample(&logits, &None)?
        );
        let scores = Tensor::from_slice(&[0f32, 1., 3., 2.], (1, 4), &dev)?;
        for filter in [
            Sampling::ArgMax,
            Sampling::TopK {
                k: 1,
                temperature: 1.,
            },
        ] {
            assert_eq!(sampler.sample_with_strategy(&scores, &filter)?, [2]);
        }
        Ok(())
    }

    fn check_penalties(dev: &Device) -> Result<()> {
        let sampler = LogitsProcessor::from_sampling(42, Sampling::ArgMax);
        let logits = Tensor::ones((3, 5), DType::F32, dev)?;
        let result = sampler.apply_batch_repeat_penalty(
            &logits,
            vec![1., -0.5, 0.],
            vec![0., 1., 0.],
            vec![vec![3], vec![0, 2, 0, 8], vec![1]],
        )?;
        assert_eq!(
            result.to_vec2::<f32>()?,
            [[1., 1., 1., 0., 1.], [1., 1., 0.5, 1., 1.], [1.; 5]]
        );
        assert_eq!(logits.to_vec2::<f32>()?, [[1.; 5]; 3]);
        Ok(())
    }

    #[test]
    fn sparse_penalties_handle_singletons_duplicates_and_mixed_rows() -> Result<()> {
        check_penalties(&Device::Cpu)
    }

    #[cfg(feature = "metal")]
    #[test]
    fn metal_penalties() -> Result<()> {
        check_penalties(&Device::new_metal(0)?)
    }

    #[cfg(feature = "metal")]
    #[test]
    fn metal_topk_matches_full_sort_including_ties_and_tail() -> Result<()> {
        let dev = Device::new_metal(0)?;
        for (vocab, k) in [
            (4096, 1),
            (4097, 32),
            (16384, 128),
            (151936, 20),
            (32001, 64),
        ] {
            let values = (0..3 * vocab)
                .map(|i| match i / vocab {
                    0 => (i * 12347 % 100003) as f32,
                    1 => (i % 17) as f32,
                    _ if i % vocab == vocab - 1 => 1.,
                    _ => f32::NEG_INFINITY,
                })
                .collect();
            let logits = Tensor::from_vec(values, (3, vocab), &dev)?;
            let expected = logits
                .arg_sort_last_dim(false)?
                .narrow(1, 0, k)?
                .contiguous()?;
            let (scores, indices) = LogitsProcessor::metal_topk(&logits, k)?;
            assert_eq!(
                indices.to_vec2::<u32>()?,
                expected.to_vec2::<u32>()?,
                "vocab={vocab}"
            );
            assert_eq!(
                scores.to_vec2::<f32>()?,
                logits.gather(&expected, 1)?.to_vec2::<f32>()?
            );
        }
        Ok(())
    }
    #[cfg(feature = "metal")]
    #[test]
    fn partial_nucleus_matches_full_stable_sort() {
        for len in [10, 256, 257, 32_001] {
            let mut prs: Vec<_> = (0..len).map(|i| (i % 17) as f32).collect();
            let total: f32 = prs.iter().sum();
            prs.iter_mut().for_each(|p| *p /= total);
            for p in [0.001, 0.25, 0.95, 0.9999] {
                let mut order: Vec<_> = (0..len).collect();
                order.sort_by(|&a, &b| prs[b].total_cmp(&prs[a]));
                let mut expected = prs.clone();
                let mut sum = 0.;
                for i in order {
                    if sum >= p {
                        expected[i] = 0.;
                    } else {
                        sum += prs[i];
                    }
                }
                let mut actual = prs.clone();
                LogitsProcessor::retain_nucleus(&mut actual, p);
                assert_eq!(actual, expected);
            }
        }
    }

    #[cfg(feature = "metal")]
    fn strategies() -> Vec<Sampling> {
        vec![
            Sampling::TopKThenTopP {
                k: 20,
                p: 0.95,
                temperature: 0.7,
            },
            Sampling::ArgMax,
            Sampling::TopK {
                k: 32,
                temperature: 0.3,
            },
            Sampling::TopKThenTopP {
                k: 12,
                p: 0.6,
                temperature: 1.2,
            },
        ]
    }

    #[cfg(feature = "metal")]
    #[test]
    fn mixed_sampling_matches_individual_rows_with_seeded_draws() -> Result<()> {
        let dev = Device::new_metal(0)?;
        let mut strategies = strategies();
        strategies.insert(1, Sampling::All { temperature: 0.7 });
        strategies.push(Sampling::TopP {
            p: 0.75,
            temperature: 0.8,
        });
        strategies.push(Sampling::All { temperature: 1.1 });
        let batch = strategies.len();
        let mut state = 42u32;
        let serial = LogitsProcessor::from_sampling(13, Sampling::ArgMax);
        let mixed = LogitsProcessor::from_sampling(13, Sampling::ArgMax);
        for _ in 0..10 {
            let data = (0..batch * 8193)
                .map(|_| {
                    state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                    (state as i32) as f32 / 1.0e8
                })
                .collect();
            let logits = Tensor::from_vec(data, (batch, 8193), &dev)?;
            let mut expected = Vec::new();
            for (row, s) in strategies.iter().enumerate() {
                expected.extend(serial.sample_with_strategy(&logits.narrow(0, row, 1)?, s)?);
            }
            assert_eq!(mixed.sample_metal_batch(&logits, &strategies)?, expected);
        }
        Ok(())
    }

    #[cfg(feature = "metal")]
    #[test]
    fn metal_full_sampling_batches_different_temperatures_in_order() -> Result<()> {
        let dev = Device::new_metal(0)?;
        let logits = Tensor::randn(0f32, 2., (5, 8193), &dev)?;
        let batched = LogitsProcessor::from_sampling(42, Sampling::ArgMax);
        let serial = LogitsProcessor::from_sampling(42, Sampling::ArgMax);
        let strategies = [0.1, 1., 0.7, 2., 0.5].map(|temperature| Sampling::All { temperature });
        let ids = batched.sample_metal_batch(&logits, &strategies)?;
        for (row, strategy) in strategies.iter().enumerate() {
            let expected = serial.sample_with_strategy(&logits.narrow(0, row, 1)?, strategy)?;
            assert_eq!(expected, [ids[row]]);
        }
        Ok(())
    }

    #[cfg(feature = "metal")]
    #[test]
    #[ignore = "compare full-vocabulary Metal sampling with the previous host draw"]
    fn benchmark_full_metal_sampling() -> Result<()> {
        let dev = Device::new_metal(0)?;
        let temperature = 0.8f32;
        let sampler = LogitsProcessor::new(42, Some(temperature), None, Some(1.));
        for (batch, vocab) in [
            (1, 129280),
            (6, 129280),
            (1, 131072),
            (1, 151936),
            (8, 151936),
            (32, 151936),
            (1, 248320),
        ] {
            let logits = Tensor::randn(0f32, 3., (batch, vocab), &dev)?;
            let mut host = Vec::new();
            let mut metal = Vec::new();
            for i in 0..110 {
                // Alternate order and discard the first ten pairs.
                for gpu in [i % 2 == 0, i % 2 != 0] {
                    let start = std::time::Instant::now();
                    let ids = if gpu {
                        sampler.sample(&logits, &None)?
                    } else {
                        let scaled = (&logits / temperature as f64)?;
                        candle_nn::ops::softmax_last_dim(&scaled)?
                            .to_vec2::<f32>()?
                            .iter()
                            .map(|p| sampler.sample_multinomial(p))
                            .collect::<Result<Vec<_>>>()?
                    };
                    let elapsed = start.elapsed();
                    assert_eq!(ids.len(), batch);
                    if i >= 10 {
                        if gpu {
                            metal.push(elapsed);
                        } else {
                            host.push(elapsed);
                        }
                    }
                }
            }
            host.sort();
            metal.sort();
            eprintln!(
                "batch={batch} vocab={vocab} host={:?} metal={:?} speedup={:.2}x",
                host[50],
                metal[50],
                host[50].as_secs_f64() / metal[50].as_secs_f64()
            );
        }
        Ok(())
    }

    #[cfg(feature = "metal")]
    #[test]
    #[ignore = "Metal sampling timing probe"]
    fn benchmark_sampling() -> Result<()> {
        let dev = Device::new_metal(0)?;
        let vocab = 151936;
        let sampler = LogitsProcessor::from_sampling(42, Sampling::ArgMax);
        for batch in [1, 4, 16] {
            let logits = Tensor::randn(0f32, 3., (batch, vocab), &dev)?;
            let mixed: Vec<_> = strategies().into_iter().cycle().take(batch).collect();
            let shared = vec![mixed[0].clone(); batch];
            for name in ["full-sort", "shared", "mixed", "per-row"] {
                let mut times = Vec::new();
                for _ in 0..15 {
                    let start = std::time::Instant::now();
                    match name {
                        "full-sort" => {
                            let scaled = (&logits / 0.7f32 as f64)?;
                            let ids = scaled
                                .arg_sort_last_dim(false)?
                                .narrow(1, 0, 20)?
                                .contiguous()?;
                            let probs = candle_nn::ops::softmax_last_dim(&scaled.gather(&ids, 1)?)?;
                            let _ = ids.to_vec2::<u32>()?;
                            for mut row in probs.to_vec2::<f32>()? {
                                LogitsProcessor::filter_top_p(&mut row, Some(0.95));
                                sampler.sample_multinomial(&row)?;
                            }
                        }
                        "per-row" => {
                            for (row, strategy) in mixed.iter().enumerate() {
                                sampler
                                    .sample_with_strategy(&logits.narrow(0, row, 1)?, strategy)?;
                            }
                        }
                        _ => {
                            sampler.sample_metal_batch(
                                &logits,
                                if name == "mixed" { &mixed } else { &shared },
                            )?;
                        }
                    }
                    times.push(start.elapsed());
                }
                times.sort();
                eprintln!("batch {batch} {name} {:?}", times[7]);
            }
        }
        Ok(())
    }
}
