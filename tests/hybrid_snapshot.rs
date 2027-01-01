//! Run with cargo test --release --features metal --test hybrid_snapshot -- --ignored
//! or replace metal with cuda to exercise CPU spill and promotion as well.
use attention_rs::mamba_cache::MambaCache;
use candle_core::{DType, Device, Result, Tensor};

fn values(key: u64, layer: usize, count: usize) -> Vec<f32> {
    (0..count)
        .map(|i| ((key as usize * 512 + layer * 160 + i) as f32 - 7000.0) / 317.0)
        .collect()
}

fn bits(t: &Tensor) -> Result<Vec<u32>> {
    Ok(t.flatten_all()?
        .to_vec1::<f32>()?
        .into_iter()
        .map(f32::to_bits)
        .collect())
}

fn check(cache: &MambaCache, slot: &Tensor, key: u64) -> Result<()> {
    for layer in 0..2 {
        let conv = cache.get_batch_conv_state(layer, slot)?;
        let rec = cache.get_batch_recurrent_state(layer, slot)?;
        for (tensor, count) in [(conv, 24), (rec, 128)] {
            let expected: Vec<_> = values(key, layer, count)
                .into_iter()
                .map(f32::to_bits)
                .collect();
            assert_eq!(bits(&tensor)?, expected, "key {key} layer {layer}");
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires a GPU"]
fn one_slot_snapshot_is_bit_exact_under_eviction() -> Result<()> {
    #[cfg(feature = "metal")]
    let device = Device::new_metal(0)?;
    #[cfg(feature = "cuda")]
    let device = Device::new_cuda(0)?;
    let mut cache = MambaCache::new(2, 2, 8, 4, 2, 8, 8, DType::F32, DType::F32, &device)?;
    let src = Tensor::from_vec(vec![cache.allocate_slot(11)? as i64], 1, &device)?;
    let dst = Tensor::from_vec(vec![cache.allocate_slot(22)? as i64], 1, &device)?;
    cache.set_prefix_cache_capacity(1);
    let write = |cache: &mut MambaCache, key| -> Result<()> {
        for layer in 0..2 {
            let conv = Tensor::from_vec(values(key, layer, 24), (1, 8, 3), &device)?;
            let rec = Tensor::from_vec(values(key, layer, 128), (1, 2, 8, 8), &device)?;
            cache.set_batch_conv_state(layer, &src, &conv)?;
            cache.set_batch_recurrent_state(layer, &src, &rec)?;
        }
        Ok(())
    };
    for key in 1..=32 {
        write(&mut cache, key)?;
        assert!(cache.capture_prefix_state(11, key, true)?);
        write(&mut cache, 0)?; // A snapshot must outlive changes to the source.

        assert!(cache.restore_prefix_state(22, key)?);
        check(&cache, &dst, key)?;
        check(&cache, &src, 0)?;
        #[cfg(feature = "metal")]
        assert!(!cache.has_prefix_state(key - 1));
    }
    assert!(!cache.restore_prefix_state(22, 1)?);
    check(&cache, &dst, 32)?;
    #[cfg(feature = "cuda")]
    {
        // The previous device snapshot was spilled to host memory.
        assert!(cache.restore_prefix_state(22, 31)?);
        check(&cache, &dst, 31)?;
        check(&cache, &src, 0)?;
    }
    cache.set_prefix_cache_capacity(0);
    assert!(!cache.capture_prefix_state(11, 33, true)?);
    assert!(!cache.restore_prefix_state(22, 32)?);
    Ok(())
}
