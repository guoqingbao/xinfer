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
