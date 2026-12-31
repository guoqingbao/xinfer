//! Optional CUDA check for the retained storage of one token table.
//! Run in isolation with --ignored --nocapture --test-threads=1.
#![cfg(feature = "cuda")]

use candle_core::{cuda_backend::cudarc::driver::sys, DType, Device, Module, Result, Tensor};
use candle_nn::var_builder::{Shard, ShardedSafeTensors};
use xinfer::models::layers::{
    embedding::TokenEmbedding,
    others::{embedding, token_embedding},
    VarBuilderX,
};

// Measure live allocations in this process, excluding cached free blocks and
// other users' allocations on the same GPU. Both tests use logical device 0.
fn live_bytes(dev: &Device) -> Result<u64> {
    dev.synchronize()?;
    let mut pool = std::ptr::null_mut();
    let mut bytes = 0u64;
    // SAFETY: the device is initialized, and the driver writes a pool handle
    // followed by a 64-bit counter into the corresponding local variables.
    unsafe {
        sys::lib()
            .cuDeviceGetDefaultMemPool(&mut pool, 0)
            .result()
            .map_err(candle_core::Error::wrap)?;
        sys::lib()
            .cuMemPoolGetAttribute(
                pool,
                sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_USED_MEM_CURRENT,
                (&mut bytes as *mut u64).cast(),
            )
            .result()
            .map_err(candle_core::Error::wrap)?;
    }
    Ok(bytes)
}

fn compare(
    dev: &Device,
    baseline: u64,
    emb: TokenEmbedding,
    vocab: usize,
    load_dense: impl FnOnce() -> Result<Tensor>,
) -> Result<()> {
    let packed_bytes = live_bytes(dev)? - baseline;
    let ids = Tensor::new(&[0u32, (vocab / 2) as u32, (vocab - 1) as u32, 0], dev)?;
    let rows = emb.forward(&ids)?;
    match &emb {
        TokenEmbedding::Packed { dense, .. } | TokenEmbedding::Scaled { dense, .. } => {
            assert!(dense.get().is_none());
        }
        _ => panic!("expected a quantized embedding"),
    }
    // Release the packed lookup before measuring the original loader.
    drop(emb);
    let before_dense = live_bytes(dev)?;
    let dense = load_dense()?;
    let dense_bytes = live_bytes(dev)? - before_dense;
    println!(
        "{:?} embedding, packed {packed_bytes} bytes, dense {dense_bytes} bytes",
        dense.dims()
    );
    assert!(packed_bytes > 0, "requires the CUDA async allocator");
    assert!(packed_bytes < dense_bytes);
    let reference = dense.index_select(&ids, 0)?;
    assert_eq!(rows.dtype(), reference.dtype());
    assert_eq!(rows.dims(), reference.dims());
    let expected = reference
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let actual = rows.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
    for (i, (x, y)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(*x, y, "mismatch at element {i}");
    }
    Ok(())
}

#[test]
#[ignore = "set XINFER_TEST_GGUF to a single-file model with a packed token_embd.weight"]
fn gguf_embedding_memory() -> Result<()> {
    let path = std::env::var("XINFER_TEST_GGUF").unwrap();
    let dev = Device::new_cuda(0)?;
    let root = VarBuilderX::from_gguf_file(path, &dev)?;
    let vb = root.pp("token_embd");
    let q = vb.0.as_ref().right().unwrap();
    let dims = q.tensor_shape("weight").expect("missing token_embd.weight");
    let baseline = live_bytes(&dev)?;
    let (emb, vocab) = embedding(None, dims[1], vb.clone(), DType::F32)?;
    q.clear_cache();
    compare(&dev, baseline, emb, vocab, || {
        q.get_no_shape("weight")?.dequantize(&dev)
    })
}

#[test]
#[ignore = "set XINFER_TEST_MLX_NVFP4 to the safetensors file containing embed_tokens"]
fn mlx_nvfp4_embedding_memory() -> Result<()> {
    let path = std::env::var("XINFER_TEST_MLX_NVFP4").unwrap();
    // SAFETY: use a read-only checkpoint throughout the test.
    let file = unsafe { candle_core::safetensors::MmapedSafetensors::new(&path)? };
    let (key, weight) = file
        .tensors()
        .into_iter()
        .find(|(k, _)| k.ends_with("embed_tokens.weight"))
        .expect("missing embed_tokens.weight");
    let (vocab, width) = (weight.shape()[0], weight.shape()[1] * 8);
    let dev = Device::new_cuda(0)?;
    let vb = unsafe { ShardedSafeTensors::var_builder(&[&path], DType::BF16, &dev)? }
        .pp(key.strip_suffix(".weight").unwrap());
    let x = VarBuilderX(
        either::Either::Left(vb.clone()),
        String::new(),
        None,
        None,
        None,
    );
    let baseline = live_bytes(&dev)?;
    let (emb, _) = token_embedding(Some(vocab), width, x, DType::BF16, &None)?;
    compare(&dev, baseline, emb, vocab, || {
        let w =
            vb.get_with_hints_dtype((vocab, width / 8), "weight", Shard::default(), DType::U32)?;
        let s =
            vb.get_with_hints_dtype((vocab, width / 16), "scales", Shard::default(), DType::U8)?;
        attention_rs::nvfp4_linear::mlx_dequant_embedding(&w, &s, vocab, width, DType::BF16)
    })
}
