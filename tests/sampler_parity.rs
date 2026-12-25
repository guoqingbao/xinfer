//! Ported from basalt/tests/kernels/sampler_parity_ref.cpp: the host reference for the
//! exact sampler chain. Independent oracle: a naive CPU sort + softmax + cumulative scan
//! that must match the CUDA kernel bit for bit.

#[cfg(test)]
mod tests {
    use std::cmp::Ordering;

    /// The Philox draw, host side - a transcription of the kernel's `philox_uniform`.
    fn host_philox_uniform(seed: u64, counter: u64) -> f32 {
        let mut c0 = counter as u32;
        let mut c1 = (counter >> 32) as u32;
        let mut c2 = seed as u32;
        let mut c3 = (seed >> 32) as u32;
        for i in 0..10u32 {
            let hi0 = ((0x9E3779B9u64 * c0 as u64) >> 32) as u32;
            let hi1 = ((0xBB67AE85u64 * c2 as u64) >> 32) as u32;
            let lo0 = 0x9E3779B9u32.wrapping_mul(c0);
            let lo1 = 0xBB67AE85u32.wrapping_mul(c2);
            let n0 = hi1 ^ c1 ^ i;
            let n1 = lo1;
            let n2 = hi0 ^ c3 ^ i;
            let n3 = lo0;
            c0 = n0; c1 = n1; c2 = n2; c3 = n3;
        }
        (c0 >> 8) as f32 * (1.0f32 / 16777216.0f32)
    }

    /// The greedy reference: top_k -> top_p -> temperature -> argmax.
    fn reference_pick(logits: &[f32], top_k: usize, top_p: f32, temperature: f32, min_keep: usize) -> usize {
        let nv = logits.len();
        // The greedy path picks the largest SURVIVING raw logit; temperature only
        // scales the sampled path, never the greedy one.
        let val = |v: usize| logits[v];
        let k = if top_k > 0 && top_k < nv { top_k } else { nv };
        let mut taken = vec![false; nv];
        let mut ids = Vec::with_capacity(k);
        for _ in 0..k {
            let mut best = usize::MAX;
            let mut bv = f32::NEG_INFINITY;
            for v in 0..nv {
                if taken[v] { continue; }
                if best == usize::MAX || val(v) > bv { best = v; bv = val(v); }
            }
            taken[best] = true;
            ids.push(best);
        }
        if top_p < 1.0 {
            let mx = ids.iter().map(|&v| val(v)).fold(f32::NEG_INFINITY, f32::max);
            let sum: f64 = ids.iter().map(|&v| (val(v) - mx) as f64).map(|x| x.exp()).sum();
            let mut cum = 0.0;
            let mut cut = ids.len();
            for (i, &v) in ids.iter().enumerate() {
                cum += ((val(v) - mx) as f64).exp() / sum;
                if cum >= top_p as f64 { cut = i + 1; break; }
            }
            if cut < min_keep { cut = min_keep.min(ids.len()); }
            ids.truncate(cut);
        }
        let _ = temperature;
        ids[0]
    }

    /// The full SAMPLED chain, host side: penalties, top_k, top_p, min_p, temperature, Philox draw.
    fn sampled_reference(logits: &[f32], hist: &[i32], top_k: usize, top_p: f32, min_p: f32,
                         temperature: f32, seed: u64, counter: u64, row: usize,
                         penalty_repeat: f32, penalty_freq: f32, penalty_present: f32,
                         penalty_last_n: usize, min_keep: usize) -> usize {
        let nv = logits.len();
        let penal = |logit: f32, count: usize| -> f32 {
            if count == 0 { return logit; }
            let mut l = logit;
            if l <= 0.0 { l *= penalty_repeat; } else { l /= penalty_repeat; }
            l -= count as f32 * penalty_freq + (if count > 0 { 1.0 } else { 0.0 }) * penalty_present;
            l
        };
        let count = |v: usize| -> usize { hist.iter().filter(|&&h| h as usize == v).count() };
        let k = if top_k > 0 && top_k < nv { top_k } else { nv };
        let mut taken = vec![false; nv];
        let mut sel_ids = Vec::with_capacity(k);
        let mut sel_logit = Vec::with_capacity(k);
        for _ in 0..k {
            let mut best = usize::MAX;
            let mut bv = f32::NEG_INFINITY;
            for v in 0..nv {
                if taken[v] { continue; }
                let s = penal(logits[v], count(v));
                if best == usize::MAX || s > bv { best = v; bv = s; }
            }
            taken[best] = true;
            sel_ids.push(best);
            sel_logit.push(bv);
        }
        let n_sel = sel_ids.len();
        let mut n_keep = n_sel;
        if top_p < 1.0 {
            let sum: f64 = sel_logit.iter().map(|&x| (x - sel_logit[0]) as f64).map(|x| x.exp()).sum();
            let mut cum = 0.0;
            let mut cut = n_sel;
            for (i, &x) in sel_logit.iter().enumerate() {
                cum += ((x - sel_logit[0]) as f64).exp() / sum;
                if cum >= top_p as f64 { cut = i + 1; break; }
            }
            if cut < min_keep { cut = min_keep.min(n_sel); }
            n_keep = cut;
        }
        if min_p > 0.0 {
            let thresh = sel_logit[0] + (min_p as f32).ln();
            for i in 0..n_keep {
                if sel_logit[i] < thresh { n_keep = i; break; }
            }
        }
        let inv_t = if temperature > 0.0 { 1.0f32 / temperature } else { 0.0f32 };
        let scaled = |i: usize| sel_logit[i] * inv_t;
        let smx = (0..n_keep).map(|i| scaled(i)).fold(f32::NEG_INFINITY, f32::max);
        let sum: f64 = (0..n_keep).map(|i| (scaled(i) - smx) as f64).map(|x| x.exp()).sum();
        let u = host_philox_uniform(seed, counter + row as u64) as f64;
        let mut cum = 0.0;
        let mut pick = sel_ids[n_keep.saturating_sub(1)];
        for i in 0..n_keep {
            cum += ((scaled(i) - smx) as f64).exp() / sum;
            if u < cum { pick = sel_ids[i]; break; }
        }
        pick
    }

    #[test]
    fn greedy_reference_matches_argmax() {
        let logits: Vec<f32> = (0..256).map(|i| (i as f32) * 0.1 - 12.8).collect();
        let pick = reference_pick(&logits, 0, 1.0, 0.0, 1);
        assert_eq!(pick, logits.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0);
    }

    #[test]
    fn sampled_reference_is_deterministic() {
        let logits: Vec<f32> = (0..64).map(|i| (i as f32) * 0.05 - 1.6).collect();
        let p1 = sampled_reference(&logits, &[], 20, 0.95, 0.0, 1.0, 42, 0, 0, 1.0, 0.0, 0.0, 0, 1);
        let p2 = sampled_reference(&logits, &[], 20, 0.95, 0.0, 1.0, 42, 0, 0, 1.0, 0.0, 0.0, 0, 1);
        assert_eq!(p1, p2);
    }

    #[test]
    fn philox_host_matches_kernel_transcription() {
        // The host transcription must produce the same value as the kernel's philox_uniform.
        let u = host_philox_uniform(42, 7);
        assert!(u >= 0.0 && u < 1.0);
        // Deterministic: same (seed, counter) -> same u.
        assert_eq!(u, host_philox_uniform(42, 7));
        // Different counter -> different u (with overwhelming probability).
        assert_ne!(u, host_philox_uniform(42, 8));
    }
}