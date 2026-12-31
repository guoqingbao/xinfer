//! Host-side decode metadata shared by eager execution and CUDA graph replay.
use super::sequence::ToDecodeInput;
use candle_core::{Device, Result, Tensor, WithDType};

/// Only pages through the current token belong to this step. The scheduler
/// may already have reserved more pages for speculative decoding.
pub(crate) fn active_pages<S: ToDecodeInput + ?Sized>(
    seq: &S,
    block_size: usize,
) -> Result<&[u32]> {
    let len = seq.len();
    if len == 0 || block_size == 0 || len > u32::MAX as usize {
        candle_core::bail!("Invalid decode length {len} or block size {block_size}")
    }
    let blocks = len.div_ceil(block_size);
    let table = seq.block_table();
    if blocks > table.len() {
        candle_core::bail!(
            "Decode sequence {} needs {} KV blocks for {} tokens, but only {} are allocated",
            seq.id(),
            blocks,
            len,
            table.len()
        );
    }
    Ok(&table[..blocks])
}

pub(super) struct DecodeBatch<'a> {
    pub tokens: Vec<u32>,
    pub positions: Vec<i64>,
    pub slots: Vec<i64>,
    pub lengths: Vec<u32>,
    pub tables: Vec<&'a [u32]>,
    pub ids: Vec<usize>,
}

impl<'a> DecodeBatch<'a> {
    pub fn new<S: ToDecodeInput + 'a>(
        rows: impl IntoIterator<Item = &'a S>,
        block_size: usize,
    ) -> Result<Self> {
        let rows = rows.into_iter();
        let n = rows.size_hint().0;
        let mut batch = Self {
            tokens: Vec::with_capacity(n),
            positions: Vec::with_capacity(n),
            slots: Vec::with_capacity(n),
            lengths: Vec::with_capacity(n),
            tables: Vec::with_capacity(n),
            ids: Vec::with_capacity(n),
        };
        for seq in rows {
            let len = seq.len();
            let active = active_pages(seq, block_size)?;
            let slot = i64::from(active[active.len() - 1]) * block_size as i64
                + ((len - 1) % block_size) as i64;
            batch.tokens.push(seq.last_token());
            batch.positions.push((len - 1) as i64);
            batch.slots.push(slot);
            batch.lengths.push(len as u32);
            batch.tables.push(active);
            batch.ids.push(seq.id());
        }
        if batch.ids.is_empty() {
            candle_core::bail!("Empty decode batch")
        }
        Ok(batch)
    }
}

// Pack only inputs destined for graph staging. Eager kernels can require a
// zero storage offset, so they continue to receive independent allocations.
pub(super) fn upload<T: WithDType, const N: usize>(
    fields: [Vec<T>; N],
    dev: &Device,
    pack: bool,
) -> Result<[Tensor; N]> {
    let mut tensors = Vec::with_capacity(N);
    if pack {
        let sizes = fields.each_ref().map(Vec::len);
        let total = sizes.iter().sum::<usize>();
        let mut values = Vec::with_capacity(total);
        for field in fields {
            values.extend(field);
        }
        let data = Tensor::from_vec(values, total, dev)?;
        let mut offset = 0;
        for n in sizes {
            tensors.push(data.narrow(0, offset, n)?);
            offset += n;
        }
    } else {
        for field in fields {
            let n = field.len();
            tensors.push(Tensor::from_vec(field, n, dev)?);
        }
    }
    tensors
        .try_into()
        .map_err(|_| candle_core::Error::Msg("Invalid decode field count".into()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::sequence::DecodeSequence;

    fn row(id: usize, len: usize, pages: &[u32]) -> DecodeSequence {
        DecodeSequence {
            id,
            last_token: id as u32 + 30,
            len,
            output_len: 0,
            last_block_tokens: len.saturating_sub(1) % 4 + 1,
            block_table_last: pages.last().copied().unwrap_or_default(),
            block_tables: pages.to_vec(),
            sampling_params: Default::default(),
        }
    }

    #[test]
    fn decode_uses_active_pages_in_request_order() -> Result<()> {
        let rows = [
            row(9, 4, &[8, 7]),
            row(2, 5, &[4, 0, 1]),
            row(1, 7, &[3, 2]),
        ];
        let batch = DecodeBatch::new(&rows, 4)?;
        assert_eq!(batch.ids, [9, 2, 1]);
        assert_eq!(batch.tokens, [39, 32, 31]);
        assert_eq!(batch.positions, [3, 4, 6]);
        assert_eq!(batch.lengths, [4, 5, 7]);
        assert_eq!(batch.slots, [35, 0, 10]);
        assert_eq!(batch.tables, [&[8][..], &[4, 0], &[3, 2]]);
        Ok(())
    }

    #[test]
    fn rejects_missing_pages_and_empty_decode() {
        assert!(DecodeBatch::new(&[] as &[DecodeSequence], 4).is_err());
        assert!(DecodeBatch::new(&[row(0, 0, &[1])], 4).is_err());
        assert!(DecodeBatch::new(&[row(0, 5, &[1])], 4).is_err());
        assert!(DecodeBatch::new(&[row(0, 1, &[1])], 0).is_err());
    }

    fn check_upload(dev: &Device) -> Result<()> {
        let inputs = [vec![1u32, 7], vec![5, 4], vec![3, 8, 4, 0]];
        let eager = upload(inputs.clone(), dev, false)?;
        let packed = upload(inputs.clone(), dev, true)?;
        for ((a, b), expected) in eager.iter().zip(&packed).zip(inputs) {
            assert_eq!(a.layout().start_offset(), 0);
            assert_eq!(a.to_vec1::<u32>()?, expected);
            assert_eq!(b.to_vec1::<u32>()?, expected);
        }
        let tables = Tensor::zeros((3, 4), candle_core::DType::U32, dev)?;
        tables
            .narrow(0, 0, 2)?
            .slice_set(&packed[2].reshape((2, 2))?, 1, 0)?;
        assert_eq!(
            tables.to_vec2::<u32>()?,
            [[3, 8, 0, 0], [4, 0, 0, 0], [0, 0, 0, 0]]
        );
        let [_, slots, cache] = upload([vec![4i64, 3], vec![0, 23], vec![11, 7]], dev, true)?;
        let dst = Tensor::zeros(3, candle_core::DType::I64, dev)?;
        dst.slice_set(&slots, 0, 0)?;
        assert_eq!(dst.to_vec1::<i64>()?, [0, 23, 0]);
        dst.slice_set(&cache, 0, 0)?;
        assert_eq!(dst.to_vec1::<i64>()?, [11, 7, 0]);
        Ok(())
    }

    #[test]
    fn packed_graph_views_match_eager_inputs() -> Result<()> {
        check_upload(&Device::Cpu)
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_graph_copies_respect_packed_offsets() -> Result<()> {
        check_upload(&Device::new_cuda(0)?)
    }
}
