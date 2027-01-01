use candle::quantized::{GgmlDType, QTensor};
use candle::{Device, Result, Shape};
use candle_core as candle;
use std::fs::File;
use std::sync::Arc;
use std::sync::Mutex;

pub(crate) fn padded_dims(arch: &str) -> bool {
    matches!(arch, "muse-glimmer" | "dflash")
}

struct GgufShard {
    content: candle_core::quantized::gguf_file::Content,
    file: Arc<File>,
}

impl GgufShard {
    fn tensor(&mut self, path: &str, device: &Device) -> Result<QTensor> {
        self.content.tensor(&mut self.file.as_ref(), path, device)
    }
}

#[derive(Clone)]
pub struct VarBuilder {
    shards: Arc<Mutex<Vec<GgufShard>>>,
    tensor_to_shard: Arc<std::collections::HashMap<String, usize>>,
    cache: Arc<Mutex<Option<(String, Arc<QTensor>)>>>,
    path: Vec<String>,
    device: Device,
    file_path: Arc<String>,
    #[cfg(feature = "metal")]
    pub(crate) disk: Option<Arc<crate::models::layers::moe_offload::disk::Plan>>,
    #[cfg(feature = "cuda")]
    pub(crate) ffn_remaining: Option<Arc<Mutex<usize>>>,
}

impl VarBuilder {
    pub fn from_gguf<P: AsRef<std::path::Path>>(p: P, device: &Device) -> Result<Self> {
        Self::from_gguf_files(&[p.as_ref().to_path_buf()], device)
    }

    pub fn from_gguf_files(paths: &[std::path::PathBuf], device: &Device) -> Result<Self> {
        assert!(!paths.is_empty(), "No GGUF files provided!");
        let file_path = paths[0].to_string_lossy().to_string();
        let mut shards = Vec::with_capacity(paths.len());
        let mut tensor_to_shard = std::collections::HashMap::new();
        let mut is_draft = false;

        for (shard_idx, path) in paths.iter().enumerate() {
            let mut file = File::open(path)?;
            let mut content = candle_core::quantized::gguf_file::Content::read(
                &mut std::io::BufReader::new(&mut file),
            )?;
            use candle_core::quantized::gguf_file::Value;
            let arch = match content.metadata.get("general.architecture") {
                Some(Value::String(s)) => s.as_str(),
                _ => "",
            };
            let draft = arch == "dflash";
            is_draft |= draft;
            // GGML exporters may pad these tensors to four dimensions.
            if padded_dims(arch) {
                for info in content.tensor_infos.values_mut() {
                    let mut dims = info.shape.dims();
                    while dims.len() > 1 && dims[0] == 1 {
                        dims = &dims[1..];
                    }
                    info.shape = Shape::from(dims.to_vec());
                }
            }
            if draft {
                super::gguf_dflash::normalize(&mut content)?;
            }
            for name in content.tensor_infos.keys() {
                tensor_to_shard.insert(name.clone(), shard_idx);
            }
            shards.push(GgufShard {
                content,
                file: Arc::new(file),
            });
        }

        if paths.len() > 1 {
            crate::log_info!(
                "Loaded {} GGUF shards with {} total tensors",
                paths.len(),
                tensor_to_shard.len()
            );
        }

        let builder = Self {
            shards: Arc::new(Mutex::new(shards)),
            tensor_to_shard: Arc::new(tensor_to_shard),
            cache: Arc::new(Mutex::new(None)),
            path: Vec::new(),
            device: device.clone(),
            file_path: Arc::new(file_path),
            #[cfg(feature = "metal")]
            disk: None,
            #[cfg(feature = "cuda")]
            ffn_remaining: if !is_draft && device.is_cuda() {
                crate::models::layers::moe_offload::dense::budget()?
            } else {
                None
            },
        };
        #[cfg(feature = "metal")]
        let builder = if device.is_metal() && !is_draft {
            let disk = crate::models::layers::moe_offload::disk::Plan::from_env(
                &builder,
                builder.tensor_to_shard.keys(),
            )?;
            Self { disk, ..builder }
        } else {
            builder
        };
        Ok(builder)
    }

    /// Retain an open shard, never the full tensor. Positional reads do not
    /// disturb the builder's seek cursor or reopen a replaced checkpoint.
    #[cfg(feature = "metal")]
    pub(crate) fn disk_tensor(
        &self,
        name: &str,
    ) -> Result<(Arc<File>, u64, GgmlDType, Vec<usize>)> {
        let idx = self.resolve_shard(name)?;
        let shards = self.shards.lock().unwrap();
        let shard = &shards[idx];
        let info = &shard.content.tensor_infos[name];
        let offset = shard
            .content
            .tensor_data_offset
            .checked_add(info.offset)
            .ok_or_else(|| candle::Error::Msg(format!("invalid GGUF offset for {name}")))?;
        Ok((
            shard.file.clone(),
            offset,
            info.ggml_dtype,
            info.shape.dims().to_vec(),
        ))
    }

    #[cfg(feature = "metal")]
    pub(crate) fn has_separate_head(&self) -> bool {
        self.tensor_to_shard.contains_key("output.weight")
    }

    pub fn gguf_path(&self) -> &str {
        &self.file_path
    }

    pub fn pp<S: ToString>(&self, s: S) -> Self {
        let mut path = self.path.clone();
        path.push(s.to_string());
        Self {
            shards: self.shards.clone(),
            tensor_to_shard: self.tensor_to_shard.clone(),
            cache: self.cache.clone(),
            path,
            device: self.device.clone(),
            file_path: self.file_path.clone(),
            #[cfg(feature = "metal")]
            disk: self.disk.clone(),
            #[cfg(feature = "cuda")]
            ffn_remaining: self.ffn_remaining.clone(),
        }
    }

    /// Same builder, loading tensors onto `device` (e.g. host RAM for offloaded experts).
    pub fn with_device(&self, device: &Device) -> Self {
        Self {
            device: device.clone(),
            // Own cache so a tensor loaded on one device is never served for the other.
            cache: Arc::new(Mutex::new(None)),
            ..self.clone()
        }
    }

    pub fn path(&self, tensor_name: &str) -> String {
        if self.path.is_empty() {
            tensor_name.to_string()
        } else {
            [&self.path.join("."), tensor_name].join(".")
        }
    }

    fn resolve_shard(&self, tensor_path: &str) -> Result<usize> {
        self.tensor_to_shard
            .get(tensor_path)
            .copied()
            .ok_or_else(|| {
                candle::Error::Msg(format!(
                    "cannot find tensor {tensor_path} in any GGUF shard"
                ))
            })
    }

    pub fn get<S: Into<Shape>>(&self, s: S, name: &str) -> Result<Arc<QTensor>> {
        let path = self.path(name);

        {
            let cache_guard = self.cache.lock().unwrap();
            if let Some((ref cached_name, ref cached_tensor)) = *cache_guard {
                if cached_name == &path {
                    let shape = s.into();
                    if cached_tensor.shape() != &shape {
                        candle::bail!(
                            "shape mismatch for {name}, got {:?}, expected {shape:?}",
                            cached_tensor.shape()
                        );
                    }
                    return Ok(cached_tensor.clone());
                }
            }
        }

        let shard_idx = self.resolve_shard(&path)?;
        let mut shards = self.shards.lock().unwrap();
        let shard = &mut shards[shard_idx];
        let tensor = shard.tensor(&path, &self.device)?;
        #[cfg(feature = "metal")]
        if let (Some(plan), Device::Metal(dev)) = (&self.disk, &self.device) {
            plan.track_upload(dev, tensor.storage_size_in_bytes())?;
        }
        let tensor = Arc::new(tensor);
        *self.cache.lock().unwrap() = Some((path.clone(), tensor.clone()));

        let shape = s.into();
        if tensor.shape() != &shape {
            candle::bail!(
                "shape mismatch for {name}, got {:?}, expected {shape:?}",
                tensor.shape()
            );
        }
        Ok(tensor)
    }

    pub fn get_sharded<S: Into<Shape>>(
        &self,
        s: S,
        name: &str,
        dim: usize,
        rank: usize,
        world_size: usize,
    ) -> Result<Option<Arc<QTensor>>> {
        if world_size <= 1 {
            return self.get(s, name).map(Some);
        }

        let path = self.path(name);
        let shape = s.into();
        if dim >= shape.dims().len() {
            candle::bail!(
                "cannot shard tensor {path} with shape {:?} on dim {dim}",
                shape
            );
        }
        if shape.dims()[dim] % world_size != 0 {
            candle::bail!(
                "cannot shard tensor {path} dim {dim} size {} into {world_size} parts",
                shape.dims()[dim]
            );
        }
        let mut shard_shape = shape.dims().to_vec();
        shard_shape[dim] /= world_size;

        let shard_idx = self.resolve_shard(&path)?;
        let mut shards = self.shards.lock().unwrap();
        let shard = &mut shards[shard_idx];
        let Some(tensor) = shard.content.tensor_shard(
            &mut shard.file.as_ref(),
            &path,
            dim,
            rank,
            world_size,
            &self.device,
        )?
        else {
            return Ok(None);
        };
        if tensor.shape().dims() != shard_shape.as_slice() {
            candle::bail!(
                "shape mismatch for sharded {name}, got {:?}, expected {:?}",
                tensor.shape(),
                shard_shape
            );
        }
        Ok(Some(Arc::new(tensor)))
    }

    pub fn get_no_shape(&self, name: &str) -> Result<Arc<QTensor>> {
        let path = self.path(name);
        let shard_idx = self.resolve_shard(&path)?;
        let mut shards = self.shards.lock().unwrap();
        let shard = &mut shards[shard_idx];
        let tensor = shard.tensor(&path, &self.device)?;
        #[cfg(feature = "metal")]
        if let (Some(plan), Device::Metal(dev)) = (&self.disk, &self.device) {
            plan.track_upload(dev, tensor.storage_size_in_bytes())?;
        }
        Ok(Arc::new(tensor))
    }

    pub fn clear_cache(&self) {
        *self.cache.lock().unwrap() = None;
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn contains_key(&self, key: &str) -> bool {
        let path = self.path(key);
        self.tensor_to_shard.contains_key(&path)
    }

    pub fn tensor_shape(&self, key: &str) -> Option<Vec<usize>> {
        let path = self.path(key);
        let shard_idx = self.tensor_to_shard.get(&path)?;
        let shards = self.shards.lock().unwrap();
        shards[*shard_idx]
            .content
            .tensor_infos
            .get(&path)
            .map(|info| info.shape.dims().to_vec())
    }

    /// Map only the requested tensor. Embedding tables can exceed device memory.
    pub(crate) fn mmap_root_matrix(
        &self,
        key: &str,
    ) -> Result<(memmap2::Mmap, GgmlDType, usize, usize)> {
        let name = key.to_string();
        let idx = self.resolve_shard(&name)?;
        let shards = self.shards.lock().unwrap();
        let shard = &shards[idx];
        let info = &shard.content.tensor_infos[&name];
        let (rows, cols) = info.shape.dims2()?;
        let dtype = info.ggml_dtype;
        let overflow = || candle_core::Error::Msg(format!("invalid GGUF matrix extent for {name}"));
        if rows == 0 || cols == 0 || cols % dtype.block_size() != 0 {
            return Err(overflow());
        }
        let len = rows
            .checked_mul(cols / dtype.block_size())
            .and_then(|n| n.checked_mul(dtype.type_size()))
            .ok_or_else(overflow)?;
        let offset = shard
            .content
            .tensor_data_offset
            .checked_add(info.offset)
            .ok_or_else(overflow)?;
        if offset.checked_add(len as u64).ok_or_else(overflow)? > shard.file.metadata()?.len() {
            return Err(overflow());
        }
        // The checkpoint is opened read-only and must remain unchanged while in use.
        let data = unsafe {
            memmap2::MmapOptions::new()
                .offset(offset)
                .len(len)
                .map(shard.file.as_ref())?
        };
        Ok((data, dtype, rows, cols))
    }

    pub(crate) fn metadata_value(
        &self,
        key: &str,
    ) -> Result<candle_core::quantized::gguf_file::Value> {
        self.shards.lock().unwrap()[0]
            .content
            .metadata
            .get(key)
            .cloned()
            .ok_or_else(|| candle::Error::Msg(format!("Missing GGUF metadata {key}")))
    }

    pub fn tensor_dtype(&self, key: &str) -> Option<GgmlDType> {
        let path = self.path(key);
        let shard_idx = self.tensor_to_shard.get(&path)?;
        let shards = self.shards.lock().unwrap();
        shards[*shard_idx]
            .content
            .tensor_infos
            .get(&path)
            .map(|info| info.ggml_dtype)
    }

    pub fn first_content_metadata(
        &self,
    ) -> std::collections::HashMap<String, candle_core::quantized::gguf_file::Value> {
        let shards = self.shards.lock().unwrap();
        shards[0].content.metadata.clone()
    }
}
