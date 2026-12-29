//! Direct server-weight reader for FERMV510. Decode NF
//! and vocabulary rows once, keep all routed matrices in their original bits.
use super::*;
use half::{bf16, f16};
use rayon::prelude::*;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{io::Read, path::Path, process::Command};

#[derive(serde::Deserialize)]
struct Manifest {
    format: String,
    header_bytes: usize,
    total_bytes: usize,
    entries: Vec<(Value, usize, Option<String>)>,
}
fn invalid(msg: impl Into<String>) -> candle_core::Error {
    candle_core::Error::Msg(msg.into())
}
fn number(v: &Value) -> Result<usize> {
    v.as_u64()
        .and_then(|n| usize::try_from(n).ok())
        .ok_or_else(|| invalid("Expected a non-negative Neutrino2 dimension"))
}
struct Entry<'a> {
    meta: Value,
    raw: &'a [u8],
}
struct Weights<'a> {
    data: HashMap<String, Entry<'a>>,
    dev: &'a Device,
}
fn f32s(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect()
}
fn half_at(raw: &[u8], i: usize) -> f32 {
    f16::from_le_bytes([raw[2 * i], raw[2 * i + 1]]).to_f32()
}
fn bf_at(raw: &[u8], i: usize) -> bf16 {
    bf16::from_le_bytes([raw[2 * i], raw[2 * i + 1]])
}

struct Rot<'a> {
    sign: &'a [f32],
    q: &'a [f32],
    h: usize,
}
impl<'a> Rot<'a> {
    fn take(src: &mut &'a [f32], width: usize) -> Self {
        let k = if width == 3072 { 3 } else { 9 };
        let (sign, rest) = src.split_at(width);
        let (q, rest) = rest.split_at(k * k);
        *src = rest;
        Self {
            sign,
            q,
            h: width / k,
        }
    }
    fn expert(&self, dev: &Device) -> Result<ops::Rotation> {
        ops::Rotation::new(
            Tensor::from_slice(self.sign, self.sign.len(), dev)?,
            Tensor::from_slice(self.q, (9, 9), dev)?,
        )
    }
    // Row-vector inverse of the signed Kronecker transform. Orthogonal
    // mixing and Walsh-Hadamard act on different axes.
    fn undo(&self, row: &mut [f32]) {
        let h = self.h;
        let mut tmp = [0f32; 3072];
        let k = row.len() / h;
        for (i, x) in row.chunks_exact(h).enumerate() {
            for (j, y) in tmp[..row.len()].chunks_exact_mut(h).enumerate() {
                let w = self.q[i * k + j];
                for (a, &b) in y.iter_mut().zip(x) {
                    *a += w * b;
                }
            }
        }
        let mut step = 1;
        while step < h {
            for group in tmp[..row.len()].chunks_exact_mut(step * 2) {
                let (a, b) = group.split_at_mut(step);
                for (x, y) in a.iter_mut().zip(b) {
                    (*x, *y) = (*x + *y, *x - *y);
                }
            }
            step *= 2;
        }
        let scale = (h as f32).sqrt().recip();
        for ((v, &s), &t) in row.iter_mut().zip(self.sign).zip(&tmp) {
            *v = s * t * scale;
        }
    }
}
fn tables(path: &Path) -> Result<Vec<f32>> {
    // This sidecar contains only codec constants. It may be shared across
    // checkpoints using the same wire format.
    let local = path.with_file_name("neutrino2-ferm-v51.tables");
    let bytes = if let Some(path) = std::env::var_os("XINFER_NEUTRINO2_TABLES") {
        std::fs::read(path)?
    } else if local.is_file() {
        std::fs::read(local)?
    } else {
        let python =
            std::env::var_os("XINFER_NEUTRINO2_PYTHON").unwrap_or_else(|| "python3".into());
        let result = Command::new(python)
            .args(["-c", include_str!("../../../scripts/neutrino2_tables.py")])
            .env("CUDA_VISIBLE_DEVICES", "")
            .output()?;
        if !result.status.success() {
            candle_core::bail!("Neutrino2 needs the Fermion format tables. Install fermion-research==0.3.26 with torch, or set XINFER_NEUTRINO2_TABLES. {}",String::from_utf8_lossy(&result.stderr))
        }
        result.stdout
    };
    let rotation = |width: usize, k: usize| width + k * k;
    let inputs = rotation(WIDTH, 9);
    let per_layer = inputs * 2 + rotation(3072, 3) + rotation(1152, 9);
    let count = 8 + 16 + 32 + 2 * inputs + 24 * per_layer;
    if bytes.len() != count * size_of::<f32>() {
        candle_core::bail!("Wrong Neutrino2 table size {}", bytes.len())
    }
    let values = f32s(&bytes);
    if values.iter().any(|v| !v.is_finite()) {
        candle_core::bail!("Invalid Neutrino2 rotation or centroid")
    }
    Ok(values)
}
fn codebook(data: &[u8]) -> Vec<f32> {
    let mut lut = Vec::with_capacity(65536 * 4);
    for state in 0..=u16::MAX {
        let mut m = state;
        m = (m ^ (m >> 8)).wrapping_mul(0x88b5);
        m = (m ^ (m >> 7)).wrapping_mul(0xdb2d);
        m ^= m >> 9;
        let base = 4 * (m as usize & 1023);
        for j in 0..4 {
            let i = (j + (m as usize >> 14)) & 3;
            let x = data[base + i] as i8 as f32 / 36.;
            lut.push(if m & (1 << (10 + j)) != 0 { -x } else { x });
        }
    }
    lut
}
fn nf(row: &mut [f32], bits: usize, group: usize, raw: &[u8], sc: &[u8], centroids: &[f32]) {
    let table = &centroids[(1 << bits) - 8..];
    for (i, out) in row.iter_mut().enumerate() {
        let byte = i * bits / 8;
        let shift = i * bits % 8;
        let pair = raw[byte] as usize | ((raw.get(byte + 1).copied().unwrap_or(0) as usize) << 8);
        *out = table[(pair >> shift) & ((1 << bits) - 1)] * half_at(sc, i / group);
    }
}
fn tail(row: &mut [f32], rate: usize, raw: &[u8], scale: f32, lut: &[f32]) {
    for (tile, bytes) in row.chunks_exact_mut(576).zip(raw.chunks_exact(18 * rate)) {
        let mut state = u16::from_be_bytes(bytes[bytes.len() - 2..].try_into().unwrap());
        let mut available = 0;
        let mut stream = 0u32;
        let mut cursor = 0;
        for v in tile.chunks_exact_mut(4) {
            if available < rate {
                stream = (stream << 8) | bytes[cursor] as u32;
                cursor += 1;
                available += 8;
            }
            available -= rate;
            state = (state << rate) | ((stream >> available) as u16 & ((1 << rate) - 1));
            let off = state as usize * 4;
            for i in 0..4 {
                v[i] = lut[off + i] * scale;
            }
        }
    }
}

impl<'a> Weights<'a> {
    fn parse(buf: &'a [u8], dev: &'a Device) -> Result<Self> {
        if buf.len() < 44 || !buf.starts_with(b"FERMV510") {
            candle_core::bail!("Expected Neutrino2 server weights (FERMV510)")
        }
        let n = u32::from_le_bytes(buf[8..12].try_into().unwrap()) as usize;
        let compressed = buf[44..]
            .get(..n)
            .ok_or_else(|| invalid("Truncated Neutrino2 manifest"))?;
        if Sha256::digest(compressed)[..] != buf[12..44] {
            candle_core::bail!("Neutrino2 manifest checksum mismatch")
        }
        let decoder = flate2::read::ZlibDecoder::new(compressed);
        let mut json = Vec::new();
        decoder.take(16 << 20).read_to_end(&mut json)?;
        let manifest: Manifest = serde_json::from_slice(&json).map_err(candle_core::Error::wrap)?;
        if manifest.format != "fermion_v51_wire_v1"
            || manifest.header_bytes < 44 + n
            || manifest.header_bytes > buf.len()
        {
            candle_core::bail!("Invalid Neutrino2 server header")
        }
        if manifest.total_bytes != buf.len() {
            candle_core::bail!(
                "Neutrino2 expected {} bytes, received {}",
                manifest.total_bytes,
                buf.len()
            )
        }
        let mut offset = manifest.header_bytes;
        let mut data = HashMap::new();
        let mut checks = Vec::new();
        for (meta, size, digest) in manifest.entries {
            let field = |i: usize| {
                meta[i]
                    .as_str()
                    .ok_or_else(|| invalid("Invalid Neutrino2 entry"))
            };
            let key = format!("{}/{}", field(0)?, field(1)?);
            let raw = buf[offset..]
                .get(..size)
                .ok_or_else(|| invalid(format!("Truncated Neutrino2 tensor {key}")))?;
            offset += size;
            if field(2)? == "const" {
                if size != 0 {
                    candle_core::bail!("Unexpected data for {key}")
                }
            } else {
                let hash = digest.ok_or_else(|| invalid(format!("Missing checksum for {key}")))?;
                checks.push((key.clone(), raw, hash));
            }
            if data.insert(key.clone(), Entry { meta, raw }).is_some() {
                candle_core::bail!("Duplicate Neutrino2 tensor {key}")
            }
        }
        if offset != buf.len() {
            candle_core::bail!("Inconsistent Neutrino2 manifest")
        }
        checks
            .par_iter()
            .try_for_each(|(key, raw, hash)| -> Result<()> {
                if format!("{:x}", Sha256::digest(raw)) != *hash {
                    candle_core::bail!("Neutrino2 checksum mismatch for {key}")
                }
                Ok(())
            })?;
        Ok(Self { data, dev })
    }
    fn bytes(&self, key: &str, len: usize) -> Result<&[u8]> {
        let raw = self.entry(key)?.raw;
        if raw.len() != len {
            candle_core::bail!(
                "Invalid Neutrino2 {key} byte count {} (expected {len})",
                raw.len()
            )
        }
        Ok(raw)
    }
    fn entry(&self, key: &str) -> Result<&Entry<'a>> {
        self.data
            .get(key)
            .ok_or_else(|| candle_core::Error::Msg(format!("Missing Neutrino2 tensor {key}")))
    }
    fn side(&self, name: &str) -> Result<Tensor> {
        let e = self.entry(&format!("side/{name}"))?;
        let m = &e.meta[3];
        let shape: Vec<usize> =
            serde_json::from_value(m["shape"].clone()).map_err(candle_core::Error::wrap)?;
        let n = shape
            .iter()
            .try_fold(1usize, |n, &d| n.checked_mul(d))
            .filter(|&n| n > 0 && n <= e.raw.len())
            .ok_or_else(|| invalid(format!("Invalid dimensions for {name}")))?;
        let expected = match (m["mode"].as_str(), m["dtype"].as_str()) {
            (Some("q8_g64"), _) if n % 64 == 0 => n + n / 32,
            (Some("native"), Some("torch.bfloat16")) => n * 2,
            (Some("native"), Some("torch.float32")) => n * 4,
            _ => candle_core::bail!("Unsupported side encoding for {name}"),
        };
        if expected != e.raw.len() {
            candle_core::bail!("Invalid size for {name}")
        }
        let x = if m["mode"] == "q8_g64" {
            let (q, s) = e.raw.split_at(n);
            (0..n)
                .map(|i| (q[i] as f32 - 127.) * half_at(s, i / 64))
                .collect()
        } else if m["dtype"] == "torch.bfloat16" {
            (0..n).map(|i| bf_at(e.raw, i).to_f32()).collect()
        } else {
            f32s(e.raw)
        };
        Tensor::from_vec(x, shape, self.dev)
    }
    fn attention(&self, layer: usize, name: &str, rot: &Rot, centroids: &[f32]) -> Result<Tensor> {
        let scope = format!("L{layer}.self_attn.{name}");
        let get = |field: &str| self.entry(&format!("{scope}/{field}"));
        let num = |field: &str| number(&get(field)?.meta[4]);
        let bits = num("bits")?;
        let group = num("gsize")?;
        let cols = rot.sign.len();
        let raw = get("q")?.raw;
        let scales = get("sc")?.raw;
        let rows = match name {
            "q_proj.linear" | "o_proj.gate_proj" => 3072,
            "k_proj.linear" | "v_proj.linear" => 1024,
            "relative_position_bias.linear" => 384,
            "o_proj.linear" => 2304,
            _ => candle_core::bail!("Unknown projection {name}"),
        };
        if !matches!(bits, 3..=5)
            || !matches!(group, 64 | 128)
            || raw.len() != rows * cols * bits / 8
            || scales.len() != rows * cols / group * 2
            || get("shape")?.meta[4] != serde_json::json!([rows, cols])
        {
            candle_core::bail!("Invalid NF layout for {scope}")
        }
        let mut x = vec![0.; rows * cols];
        x.par_chunks_exact_mut(cols)
            .enumerate()
            .for_each(|(i, row)| {
                nf(
                    row,
                    bits,
                    group,
                    &raw[i * cols * bits / 8..],
                    &scales[i * cols / group * 2..],
                    centroids,
                );
                rot.undo(row);
            });
        let mut x = Tensor::from_vec(x, (rows, cols), self.dev)?;
        if get("eora_A").is_ok() || get("eora_B").is_ok() {
            let a = get("eora_A")?;
            let b = get("eora_B")?;
            if a.raw.len() != rows * 32 * 2 || b.raw.len() != cols * 32 * 2 {
                candle_core::bail!("Invalid correction size for {scope}")
            }
            let matrix = |v: &Entry, r: usize, c: usize| {
                Tensor::from_vec(
                    (0..r * c).map(|i| half_at(v.raw, i)).collect::<Vec<f32>>(),
                    (r, c),
                    self.dev,
                )
            };
            let correction = matrix(a, rows, 32)?.matmul(&matrix(b, 32, cols)?)?;
            x = (x + correction)?;
        }
        x.to_dtype(DType::BF16)
    }
    fn vocab(&self, name: &str, rot: &Rot, centroids: &[f32], lut: &[f32]) -> Result<Tensor> {
        let e = self.entry(&format!("{name}/vocab_v51"))?;
        let m = &e.meta[3];
        let rate = number(&m["tail_r"])?;
        let n4 = number(&m["n_q4"])?;
        let n3 = number(&m["n_q3"])?;
        let nt = number(&m["n_tail"])?;
        if m["C"] != WIDTH
            || m["NV"] != 200058
            || m["vb_start"] != 200000
            || m["q4_g"] != 128
            || m["q3_g"] != 128
            || !(4..=8).contains(&rate)
            || n4.saturating_add(n3).saturating_add(nt) != 200000
            || e.raw.len()
                != 50000
                    + n4 * (WIDTH / 2 + 36)
                    + n3 * (WIDTH * 3 / 8 + 36)
                    + nt * (72 * rate + 2)
                    + 58 * WIDTH * 2
        {
            candle_core::bail!("Unsupported Neutrino2 {name} layout")
        }
        let (tier, b) = e.raw.split_at(50000);
        let (q4, b) = b.split_at(n4 * WIDTH / 2);
        let (s4, b) = b.split_at(n4 * 36);
        let (q3, b) = b.split_at(n3 * WIDTH * 3 / 8);
        let (s3, b) = b.split_at(n3 * 36);
        let (qt, b) = b.split_at(nt * 72 * rate);
        let (st, rest) = b.split_at(nt * 2);
        let mut counts = [0usize; 3];
        let mut rows = Vec::with_capacity(200000);
        for i in 0..200000 {
            let code = (tier[i / 4] >> (2 * (i % 4)) & 3) as usize;
            if code >= 3 {
                candle_core::bail!("Invalid Neutrino2 vocabulary tier")
            }
            rows.push((code, counts[code]));
            counts[code] += 1;
        }
        if counts != [n4, n3, nt] {
            candle_core::bail!("Invalid vocabulary tier counts")
        }
        let mut data = vec![bf16::ZERO; 200058 * WIDTH];
        data[..200000 * WIDTH]
            .par_chunks_exact_mut(WIDTH)
            .zip(rows.par_iter())
            .for_each(|(out, &(code, i))| {
                let mut row = [0f32; WIDTH];
                match code {
                    0 => nf(
                        &mut row,
                        4,
                        128,
                        &q4[i * WIDTH / 2..],
                        &s4[i * 36..],
                        centroids,
                    ),
                    1 => nf(
                        &mut row,
                        3,
                        128,
                        &q3[i * WIDTH * 3 / 8..],
                        &s3[i * 36..],
                        centroids,
                    ),
                    _ => tail(&mut row, rate, &qt[i * 72 * rate..], half_at(st, i), lut),
                }
                rot.undo(&mut row);
                for (v, x) in out.iter_mut().zip(row) {
                    *v = bf16::from_f32(x);
                }
            });
        for (i, v) in data[200000 * WIDTH..].iter_mut().enumerate() {
            *v = bf_at(rest, i);
        }
        Tensor::from_vec(data, (200058, WIDTH), self.dev)
    }
    fn experts(
        &self,
        i: usize,
        side: &str,
        rot: &Rot,
        lut: &Tensor,
        int_lut: Option<&Tensor>,
    ) -> Result<Trellis> {
        let prefix = format!("L{i:02}/{side}::");
        let rates = self.bytes(&format!("{prefix}rates"), 128)?;
        if rates.iter().any(|r| !(4..=8).contains(r))
            || self.entry(&format!("{prefix}shape"))?.meta[4]
                != serde_json::json!([128, WIDTH, rot.sign.len()])
        {
            candle_core::bail!("Unsupported Neutrino2 expert layout {prefix}")
        }
        let mut offsets = [0usize; 9];
        let mut data = Vec::new();
        for r in 4..=8 {
            offsets[r] = data.len();
            let count = rates.iter().filter(|&&v| v as usize == r).count();
            if count > 0 {
                let bytes = count * WIDTH * (rot.sign.len() / 576) * 18 * r;
                data.extend_from_slice(self.bytes(&format!("{prefix}p_r{r}"), bytes)?);
            }
        }
        let index = rates
            .iter()
            .map(|&r| {
                let offset = &mut offsets[r as usize];
                let prev = *offset;
                *offset += WIDTH * (rot.sign.len() / 576) * 18 * r as usize;
                (prev as u32, r as u32)
            })
            .collect::<Vec<_>>();
        let alpha = self.bytes(&(prefix + "alpha"), 128 * WIDTH * 2)?;
        let alpha = Tensor::from_vec(
            (0..128 * WIDTH)
                .map(|j| half_at(alpha, j))
                .collect::<Vec<f32>>(),
            (128, WIDTH),
            self.dev,
        )?;
        let bytes = data.len();
        let matrix = Trellis::new(
            Tensor::from_vec(data, bytes, self.dev)?,
            &index,
            alpha,
            lut.clone(),
            rot.expert(self.dev)?,
        )?;
        match int_lut {
            Some(t) => matrix.with_int_lut(t.clone()),
            None => Ok(matrix),
        }
    }
}

pub(super) fn load(
    path: &Path,
    dev: &Device,
    reporter: Arc<RwLock<Box<dyn ProgressLike>>>,
) -> Result<Neutrino2> {
    let file = std::fs::File::open(path)?;
    // Same immutability contract as the safetensors loader.
    let buf = unsafe { memmap2::Mmap::map(&file)? };
    let w = Weights::parse(&buf, dev)?;
    crate::log_info!("Powered by Neutrino, Fermion Research");
    let constants = tables(path)?;
    let (centroids, mut src) = constants.split_at(56);
    let book = codebook(w.bytes("lut/vocab_lut_i8", 4096)?);
    let embed = w.vocab("embed", &Rot::take(&mut src, WIDTH), centroids, &book)?;
    let head = w.vocab("head", &Rot::take(&mut src, WIDTH), centroids, &book)?;
    let raw = w.bytes("lut/exp_lut_i8", 4096)?;
    let book = codebook(raw);
    // Negating -128 can produce +128. Retain the FP32 path if any word
    // would be lossy in the signed-byte codebook.
    let int_lut = if dev.is_cuda()
        && !raw.contains(&128)
        && std::env::var_os("XINFER_NEUTRINO2_EXACT_EXPERTS").is_none()
    {
        let packed = book
            .chunks_exact(4)
            .map(|v| u32::from_le_bytes(std::array::from_fn(|i| (v[i] * 36.).round() as i8 as u8)))
            .collect();
        Some(Tensor::from_vec(packed, 65536, dev)?)
    } else {
        None
    };
    let lut = Tensor::from_vec(book, (65536, 4), dev)?;
    let msg = w.side("message_input.query")?;
    let bias = f32s(w.bytes("bias/e_score_correction_bias", 24 * 128 * 4)?);
    let mut layers = vec![];
    for i in 0..24 {
        let full = i % 6 == 5;
        let core = (6..18).contains(&i);
        let input = Rot::take(&mut src, WIDTH);
        let output = Rot::take(&mut src, 3072);
        let att = |name: &str| w.attention(i, name, &input, centroids);
        let side = |name: &str| w.side(&format!("layers.{i}.{name}"));
        let mut controllers = Vec::new();
        if core {
            for name in ["q", "k", "v", "mlp"] {
                let ctl = |s: &str| side(&format!("{name}_message_gate.{s}.weight"));
                controllers.push(Controller {
                    down: ctl("down_proj")?,
                    gates: Tensor::cat(&[ctl("message_gate_proj")?, ctl("forget_gate_proj")?], 0)?,
                });
            }
        }
        let norms = if full {
            ["q", "k", "v"]
                .map(|s| side(&format!("{s}_input_layernorm.weight")))
                .into_iter()
                .collect::<Result<Vec<_>>>()?
        } else {
            vec![side("input_layernorm.weight")?; 3]
        };
        let mut conv = vec![];
        let mut dynamic = vec![];
        for k in ["k", "v"] {
            let tap = |s: &str| side(&format!("self_attn.{k}_proj.sconv.{s}"));
            if full {
                let order = Tensor::new(&[3u32, 2, 1, 0], dev)?;
                conv.push(
                    tap("static_weight")?
                        .index_select(&order, 0)?
                        .t()?
                        .contiguous()?,
                );
                dynamic.push(tap("weight_proj.weight")?);
            } else {
                conv.push(tap("conv1d.weight")?.squeeze(1)?);
            }
        }
        for branch in ["attention", "mlp"] {
            conv.push(side(&format!("post_{branch}_convolution.conv1d.weight"))?.squeeze(1)?);
        }
        layers.push(Layer {
            attn_query: if i == 0 {
                None
            } else {
                Some(side("attention_input.query")?.reshape(((), WIDTH))?)
            },
            ffn_query: side("mlp_input.query")?.reshape((1, WIDTH))?,
            norms,
            ffn_norm: side("post_attention_layernorm.weight")?,
            controllers,
            msg_query: if core { Some(msg.get(i - 6)?) } else { None },
            qrg: Tensor::cat(
                &[
                    att("q_proj.linear")?,
                    att("relative_position_bias.linear")?,
                    att("o_proj.gate_proj")?,
                ],
                0,
            )?,
            k: att("k_proj.linear")?,
            v: att("v_proj.linear")?,
            o: w.attention(i, "o_proj.linear", &output, centroids)?,
            sink: side("self_attn.sink_proj.weight")?,
            rel_bias: side("self_attn.relative_position_bias.proj")?,
            q_scale: side("self_attn.q_proj.norm.scale")?.flatten_all()?,
            rel_scale: side("self_attn.relative_position_bias.norm.scale")?.flatten_all()?,
            conv,
            dynamic,
            router: side("mlp.gate.weight")?,
            bias: Tensor::from_slice(&bias[i * 128..(i + 1) * 128], 128, dev)?,
            gu: w.experts(i, "gu", &Rot::take(&mut src, WIDTH), &lut, int_lut.as_ref())?,
            dn: w.experts(i, "dn", &Rot::take(&mut src, 1152), &lut, int_lut.as_ref())?,
        });
        reporter.write().set_progress(i + 1);
    }
    Ok(Neutrino2 {
        layers,
        embed,
        head,
        embed_norm: w.side("embed_tokens.embed_norm.weight")?,
        out_norm: w.side("norm.weight")?,
        final_query: w.side("final_input.query")?.reshape((1, WIDTH))?,
        #[cfg(feature = "cuda")]
        graph_history: Tensor::zeros((VISITS, 3 * CONV), DType::F32, dev)?,
        state: Default::default(),
    })
}

#[cfg(test)]
mod tests;
