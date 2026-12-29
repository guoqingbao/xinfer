use super::*;
use std::io::Write;

fn wire(payload: &[u8], header: usize) -> Vec<u8> {
    let manifest = serde_json::json!({
        "format":"fermion_v51_wire_v1","header_bytes":header,
        "total_bytes":header+payload.len(),
        "entries":[[["test","x","raw"],payload.len(),format!("{:x}",Sha256::digest(payload))]]
    });
    let mut z = flate2::write::ZlibEncoder::new(vec![], flate2::Compression::fast());
    z.write_all(manifest.to_string().as_bytes()).unwrap();
    let compressed = z.finish().unwrap();
    let mut buf = b"FERMV510".to_vec();
    buf.extend((compressed.len() as u32).to_le_bytes());
    buf.extend(Sha256::digest(&compressed));
    buf.extend(compressed);
    buf.resize(header, 0);
    buf.extend(payload);
    buf
}
#[test]
fn manifest_controls_sizes_and_digests() {
    for (size, header) in [(3, 512), (1001, 1024)] {
        let payload = vec![17; size];
        let mut blob = wire(&payload, header);
        let loaded = Weights::parse(&blob, &Device::Cpu).unwrap();
        assert_eq!(loaded.bytes("test/x", size).unwrap(), payload);
        assert!(Weights::parse(&blob[..blob.len() - 1], &Device::Cpu).is_err());
        blob[header] ^= 1;
        assert!(Weights::parse(&blob, &Device::Cpu).is_err());
        blob[header] ^= 1;
        blob[44] ^= 1;
        assert!(Weights::parse(&blob, &Device::Cpu).is_err());
    }
}

// Compare the GPU product with the independent scalar stream decoder and
// inverse rotation used to unpack vocabulary rows. Include wraparound,
// nonzero stream offsets, scales, signs and a non-symmetric 9x9 rotation.
#[cfg(any(feature = "metal", feature = "cuda"))]
#[test]
#[ignore = "requires Metal or CUDA SM80+"]
fn packed_experts_match_scalar_decode() -> Result<()> {
    let dev = crate::utils::new_device(0)?;
    let mut state = 7u32;
    let mut bytes = |n: usize| {
        (0..n)
            .map(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                (state >> 24) as u8
            })
            .collect::<Vec<_>>()
    };
    let lut = codebook(&bytes(4096));
    let scales = (0..128 * WIDTH)
        .map(|i| (1 + i % 7) as f32 / 256.)
        .collect::<Vec<_>>();
    let n = 67;
    let routes = (0..8 * n).map(|i| (i % 37) as u32).collect::<Vec<_>>();
    let ids = Tensor::from_slice(&routes, (n, 8), &dev)?;
    for d in [1152, 2304] {
        let signs = (0..d)
            .map(|i| if i % 3 == 0 { -1. } else { 1. })
            .collect::<Vec<_>>();
        let mut q = [0.; 81];
        for i in 0..9 {
            q[i * 9 + (i + 1) % 9] = 1.;
        }
        let rot = Rot {
            sign: &signs,
            q: &q,
            h: d / 9,
        };
        let index = (0..128).map(|e| (e * 4, 4 + e % 5)).collect::<Vec<_>>();
        let data = bytes(512 + WIDTH * d / 4);
        let matrix = Trellis::new(
            Tensor::from_slice(&data, data.len(), &dev)?,
            &index,
            Tensor::from_slice(&scales, (128, WIDTH), &dev)?,
            Tensor::from_slice(&lut, (65536, 4), &dev)?,
            rot.expert(&dev)?,
        )?;
        let rows = if d == WIDTH { n } else { 8 * n };
        let x = bytes(rows * d)
            .into_iter()
            .map(|b| b as i8 as f32 / 128.)
            .collect::<Vec<_>>();
        let input = Tensor::from_slice(&x, (rows, d), &dev)?;
        let actual = matrix.forward(&input, &ids)?.to_vec2::<f32>()?;
        // A single token takes the ungrouped decode path.
        let direct = matrix
            .forward(&input.narrow(0, 0, rows / n)?, &ids.narrow(0, 0, 1)?)?
            .to_vec2::<f32>()?;
        for (a, b) in actual.iter().flatten().zip(direct.iter().flatten()) {
            assert!((a - b).abs() < 0.0001);
        }
        for (i, &e) in routes.iter().enumerate() {
            let e = e as usize;
            let (offset, rate) = index[e];
            let row = (i * 7919) % WIDTH;
            let begin = offset as usize + row * d / 576 * 18 * rate as usize;
            let mut w = vec![0.; d];
            tail(
                &mut w,
                rate as usize,
                &data[begin..],
                scales[e * WIDTH + row],
                &lut,
            );
            rot.undo(&mut w);
            let start = if d == WIDTH { i / 8 } else { i } * d;
            let expected = w.iter().zip(&x[start..]).map(|(w, x)| w * x).sum::<f32>();
            let err = (actual[i][row] - expected).abs();
            assert!(err < 0.0001, "route {i} rate {rate} width {d}: {err}");
        }
    }
    Ok(())
}
