//! LOCAL VALIDATION PIN (remove before committing): asserts the GDN boundary-
//! exactness property the ff fix relies on -- advancing the GQA GDN recurrent
//! state over a segment via the varlen (prefill) kernel must leave it
//! BIT-IDENTICAL to advancing the same state N times via the decode kernel.
//!
//! Before the gdn.cu fix, the varlen kernel computed `kv_mem` with a warp
//! tree-reduction (a different FP association than the decode kernel's serial
//! FMA chain), so the segment-end state diverged from the N-decode state in the
//! low bits. That divergence corrupted the tool-name sample after an ff span.
//! This pin runs both paths over the same tokens + initial state and asserts the
//! final states match exactly.
//!
//! Run on a CUDA box: `cargo run --example gdn_boundary_pin --features cuda`.
//! Exits 0 on match, non-zero on divergence.

use anyhow::Context;
use attention_rs::gdn;
use candle_core::{DType, Device, Tensor};
use candle_nn::ops::sigmoid;

fn main() -> anyhow::Result<()> {
    let device = Device::new_cuda(0).context("CUDA device 0 is required")?;

    // The Qwen3.8 GDN geometry: GQA (num_k_heads < num_v_heads), k_dim == v_dim == 128.
    let nk = 4usize;
    let nv = 8usize;
    let k_dim = 128usize;
    let v_dim = 128usize;
    let n = 12usize; // a realistic ff-span length (the tool literal)
    let total = n;

    // Fixed inputs (deterministic, so both paths see identical data).
    let q = Tensor::randn(0.0f32, 1.0f32, (total, nk, k_dim), &device)?.to_dtype(DType::BF16)?;
    let k = Tensor::randn(0.0f32, 1.0f32, (total, nk, k_dim), &device)?.to_dtype(DType::BF16)?;
    let v = Tensor::randn(0.0f32, 1.0f32, (total, nv, v_dim), &device)?.to_dtype(DType::BF16)?;
    let g = Tensor::randn(-1.0f32, 0.25f32, (total, nv), &device)?;
    let beta = sigmoid(&Tensor::randn(0.0f32, 0.2f32, (total, nv), &device)?)?;

    // Two identical initial states (one per path).
    let state_a = Tensor::randn(0.0f32, 0.1f32, (2, nv, k_dim, v_dim), &device)?;
    let state_b = state_a.clone();

    let q_scale = 0.7f32;

    // Path A: the varlen (prefill) recurrence over the whole segment.
    let slots_a = Tensor::from_vec(vec![0i64], (1,), &device)?;
    let cu_a = Tensor::from_vec(vec![0u32, n as u32], (2,), &device)?;
    let mut state_a_mut = state_a;
    gdn::gated_delta_rule_recurrence_varlen_gqa(
        &q, &k, &v, &g, &beta, &mut state_a_mut, &slots_a, &cu_a, q_scale, None,
    )
    .context("varlen GQA recurrence")?;

    // Path B: N sequential decode steps, one token each, over the same data.
    let mut state_b_mut = state_b;
    let slots_b = Tensor::from_vec(vec![0i64], (1,), &device)?;
    for t in 0..n {
        let qt = q.narrow(0, t, 1)?;
        let kt = k.narrow(0, t, 1)?;
        let vt = v.narrow(0, t, 1)?;
        let gt = g.narrow(0, t, 1)?;
        let bt = beta.narrow(0, t, 1)?;
        gdn::gated_delta_rule_decode_slots_gqa(
            &qt, &kt, &vt, &gt, &bt, &mut state_b_mut, &slots_b, q_scale,
        )
        .context("decode GQA step")?;
    }

    // Compare the final states (bit-exact after the fix).
    let a = state_a_mut.flatten_all()?.to_vec1::<f32>()?;
    let b = state_b_mut.flatten_all()?.to_vec1::<f32>()?;
    assert_eq!(a.len(), b.len(), "state shapes must match");
    let mut max_abs_diff = 0.0f32;
    let mut max_rel_diff = 0.0f32;
    let mut mismatched = 0usize;
    for (x, y) in a.iter().zip(b.iter()) {
        let d = (x - y).abs();
        max_abs_diff = max_abs_diff.max(d);
        let denom = x.abs().max(y.abs()).max(1e-6);
        max_rel_diff = max_rel_diff.max(d / denom);
        if d > 0.0 {
            mismatched += 1;
        }
    }
    println!(
        "GDN boundary pin: n={n} max_abs_diff={max_abs_diff:.3e} max_rel_diff={max_rel_diff:.3e} mismatched={mismatched}/{}",
        a.len()
    );
    if mismatched != 0 {
        anyhow::bail!(
            "GDN boundary NOT exact: {mismatched} state elements differ (max_abs {max_abs_diff:.3e}); the varlen kv_mem reduction still diverges from the decode serial order"
        );
    }
    println!("GDN boundary pin: PASS (varlen == N x decode, bit-exact)");
    Ok(())
}