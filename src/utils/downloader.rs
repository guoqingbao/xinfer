use candle_core::Result;
use hf_hub::{api::sync::ApiBuilder, Repo, RepoType};
use serde::{Deserialize, Serialize};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

/// Identify the wire format independently of the repository, filename or extension.
pub(crate) fn is_ferm_v51(path: &Path) -> bool {
    use std::io::Read;
    let mut magic = [0; 8];
    path.is_file()
        && fs::File::open(path)
            .and_then(|mut f| f.read_exact(&mut magic))
            .is_ok()
        && magic == *b"FERMV510"
}

fn neutrino_config(path: &Path) -> bool {
    fs::read(path)
        .ok()
        .and_then(|bytes| serde_json::from_slice::<serde_json::Value>(&bytes).ok())
        .is_some_and(|v| v["model_type"] == "neutrino2")
}

fn server_weights(dir: &Path) -> Result<Option<PathBuf>> {
    if !neutrino_config(&dir.join("config.json")) {
        return Ok(None);
    }
    let mut weights = None;
    for entry in fs::read_dir(dir)? {
        let path = entry?.path();
        if is_ferm_v51(&path) && weights.replace(path).is_some() {
            candle_core::bail!(
                "Multiple FERMV510 checkpoints in {}. Select one with --m <file>",
                dir.display()
            )
        }
    }
    Ok(weights)
}

// The published manifest can also describe Mac and draft files in other repositories.
fn remote_server_file(
    manifest: &[u8],
    files: &std::collections::HashSet<String>,
) -> Result<String> {
    let doc: serde_json::Value =
        serde_json::from_slice(manifest).map_err(candle_core::Error::wrap)?;
    let mut matches = doc["files"]
        .as_object()
        .into_iter()
        .flatten()
        .filter(|(name, entry)| {
            files.contains(*name)
                && entry["platform"]
                    .as_str()
                    .is_some_and(|s| s.to_ascii_lowercase().contains("nvidia"))
        });
    match (matches.next(), matches.next()) {
        (Some((name, _)), None) => Ok(name.clone()),
        _ => {
            candle_core::bail!("Ambiguous or missing NVIDIA server weights. Use --m <local file>.")
        }
    }
}

pub struct Downloader {
    model_id: Option<String>,
    weight_path: Option<String>,
    weight_file: Option<String>,
}

#[derive(Serialize, Deserialize, Clone)]
pub struct ModelPaths {
    pub tokenizer_filename: PathBuf,
    pub tokenizer_config_filename: PathBuf,
    pub config_filename: PathBuf,
    pub generation_config_filename: PathBuf,
    pub filenames: Vec<PathBuf>,
    pub auxiliary_filenames: Vec<PathBuf>,
    pub chat_template_filename: Option<PathBuf>,
}

impl std::fmt::Debug for ModelPaths {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ModelPaths")
            .field("tokenizer_filename", &self.tokenizer_filename)
            .field("tokenizer_config_filename", &self.tokenizer_config_filename)
            .field("config_filename", &self.config_filename)
            .field(
                "generation_config_filename",
                &self.generation_config_filename,
            )
            .field("auxiliary_filenames", &self.auxiliary_filenames)
            .field("chat_template_filename", &self.chat_template_filename)
            .finish()
    }
}

impl ModelPaths {
    pub fn get_config_filename(&self) -> PathBuf {
        self.config_filename.clone()
    }
    pub fn get_tokenizer_filename(&self) -> PathBuf {
        self.tokenizer_filename.clone()
    }
    pub fn get_tokenizer_config_filename(&self) -> PathBuf {
        self.tokenizer_config_filename.clone()
    }
    pub fn is_neutrino2(&self) -> bool {
        matches!(self.filenames.as_slice(), [p] if is_ferm_v51(p))
    }

    pub(crate) fn uses_native_loader(&self) -> bool {
        self.is_neutrino2()
            || self
                .config_filename
                .parent()
                .is_some_and(crate::models::deepseek4::is_checkpoint)
    }

    pub fn get_weight_filenames(&self) -> Vec<PathBuf> {
        self.filenames.clone()
    }
    pub fn get_auxiliary_filenames(&self) -> Vec<PathBuf> {
        self.auxiliary_filenames.clone()
    }
    pub fn get_generation_config_filename(&self) -> PathBuf {
        self.generation_config_filename.clone()
    }
    pub fn get_chat_template_filename(&self) -> Option<PathBuf> {
        self.chat_template_filename.clone()
    }
}

impl Downloader {
    fn has_gguf_extension(path: &Path) -> bool {
        path.extension()
            .and_then(|ext| ext.to_str())
            .map(|ext| ext.eq_ignore_ascii_case("gguf"))
            .unwrap_or(false)
    }

    fn is_mmproj_filename(name: &str) -> bool {
        let lower = name.to_ascii_lowercase();
        lower.ends_with(".gguf") && lower.starts_with("mmproj")
    }

    fn mmproj_rank(name: &str, main_filename: Option<&str>) -> i32 {
        let lower = name.to_ascii_lowercase();
        let mut score = 0;
        if let Some(main) = main_filename {
            let exact = format!("mmproj-{}", main.to_ascii_lowercase());
            if lower == exact {
                score += 100;
            }
        }
        if lower.contains("bf16") {
            score += 30;
        }
        if lower.contains("f16") {
            score += 20;
        }
        if lower.contains("f32") {
            score += 5;
        }
        score
    }

    fn pick_mmproj_filename<'a, I>(candidates: I, main_filename: Option<&str>) -> Option<String>
    where
        I: IntoIterator<Item = &'a str>,
    {
        candidates
            .into_iter()
            .filter(|name| Self::is_mmproj_filename(name))
            .max_by(|left, right| {
                let lrank = Self::mmproj_rank(left, main_filename);
                let rrank = Self::mmproj_rank(right, main_filename);
                lrank.cmp(&rrank).then_with(|| left.cmp(right))
            })
            .map(ToString::to_string)
    }

    fn find_local_mmproj_file(main_file: &Path) -> Option<PathBuf> {
        let dir = main_file.parent()?;
        let main_name = main_file.file_name()?.to_str()?;
        let mut candidates = Vec::new();
        for entry in std::fs::read_dir(dir).ok()? {
            let path = entry.ok()?.path();
            if !path.is_file() {
                continue;
            }
            let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            if Self::is_mmproj_filename(name) {
                candidates.push(path);
            }
        }
        candidates.into_iter().max_by(|left, right| {
            let lname = left
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or_default();
            let rname = right
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or_default();
            let lrank = Self::mmproj_rank(lname, Some(main_name));
            let rrank = Self::mmproj_rank(rname, Some(main_name));
            lrank.cmp(&rrank).then_with(|| lname.cmp(rname))
        })
    }

    pub fn new(
        model_id: Option<String>,
        weight_path: Option<String>,
        weight_file: Option<String>,
    ) -> Self {
        Self {
            model_id,
            weight_path,
            weight_file,
        }
    }

    fn local_model(path: &str) -> Result<(ModelPaths, bool)> {
        let p = Path::new(path);
        if p.is_file() {
            if is_ferm_v51(p) {
                let dir = p
                    .parent()
                    .and_then(Path::to_str)
                    .filter(|d| !d.is_empty())
                    .unwrap_or(".");
                return Ok((Self::local_model_dir(dir, Some(p.to_path_buf()))?, false));
            }
            return Ok((Self::local_gguf_model(p)?, true));
        }
        let native = server_weights(p)?;
        if native.is_none() {
            if let Some(main) = Self::find_main_gguf_in_dir(p) {
                crate::log_info!(
                    "Auto-detected main GGUF file in directory: {}",
                    main.display()
                );
                return Ok((Self::local_gguf_model(&main)?, true));
            }
            if neutrino_config(&p.join("config.json")) {
                candle_core::bail!("No FERMV510 server checkpoint found in {}", p.display())
            }
        }
        Ok((Self::local_model_dir(path, native)?, false))
    }

    fn local_model_dir(path: &str, native: Option<PathBuf>) -> Result<ModelPaths> {
        if !Path::new(path).is_dir() {
            candle_core::bail!(
                "Safetensors model path must be a directory. Use --m <path/to/model.gguf> or --f <path/to/model.gguf> for GGUF files."
            );
        }

        let path_string = path.to_string();

        let root_tokenizer = Path::new(path).join("tokenizer.json");
        let tokenizer_filename = if root_tokenizer.is_file() {
            root_tokenizer
        } else {
            let compat_tokenizer = Path::new(path).join("tokenizer-compat/tokenizer.json");
            if compat_tokenizer.is_file() {
                compat_tokenizer
            } else {
                root_tokenizer
            }
        };

        Ok(ModelPaths {
            tokenizer_filename,
            tokenizer_config_filename: Path::new(path).join("tokenizer_config.json"),
            config_filename: Path::new(path).join("config.json"),
            filenames: if let Some(weights) = native {
                vec![weights]
            } else if Path::new(path)
                .join("model.safetensors.index.json")
                .exists()
            {
                super::hub_load_local_safetensors(&path_string, "model.safetensors.index.json")?
            } else {
                vec![Path::new(path).join("model.safetensors")]
            },
            generation_config_filename: if Path::new(path).join("generation_config.json").exists() {
                Path::new(path).join("generation_config.json")
            } else {
                "".into()
            },
            auxiliary_filenames: Vec::new(),
            chat_template_filename: if Path::new(path).join("chat_template.jinja").exists() {
                Some(Path::new(path).join("chat_template.jinja"))
            } else if Path::new(path).join("chat_template.json").exists() {
                Some(Path::new(path).join("chat_template.json"))
            } else {
                None
            },
        })
    }

    fn find_split_gguf_shards(main_file: &Path) -> Vec<PathBuf> {
        let file_name = main_file.file_name().and_then(|f| f.to_str()).unwrap_or("");
        let re = regex::Regex::new(r"^(.+)-(\d{5})-of-(\d{5})\.gguf$").unwrap();
        let Some(caps) = re.captures(file_name) else {
            return vec![main_file.to_path_buf()];
        };
        let prefix = &caps[1];
        let total: usize = caps[3].parse().unwrap_or(1);
        let dir = main_file.parent().unwrap_or(Path::new("."));

        let mut shards: Vec<PathBuf> = (1..=total)
            .map(|i| dir.join(format!("{}-{:05}-of-{:05}.gguf", prefix, i, total)))
            .filter(|p| p.exists())
            .collect();

        if shards.len() != total {
            crate::log_warn!(
                "Expected {} GGUF shards but found {}; using only the main file",
                total,
                shards.len()
            );
            return vec![main_file.to_path_buf()];
        }

        shards.sort();
        crate::log_info!("Found {} split GGUF shards for {}", shards.len(), prefix);
        shards
    }

    /// Scan a directory for the main GGUF file (excludes mmproj auxiliary files).
    /// Returns the path to the best candidate, preferring the largest non-mmproj
    /// `.gguf` file (or the first split shard alphabetically).
    fn find_main_gguf_in_dir(dir: &Path) -> Option<PathBuf> {
        let entries = std::fs::read_dir(dir).ok()?;
        let mut candidates: Vec<(PathBuf, u64)> = Vec::new();
        for entry in entries.flatten() {
            let path = entry.path();
            if !path.is_file() || !Self::has_gguf_extension(&path) {
                continue;
            }
            let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if Self::is_mmproj_filename(name) {
                continue;
            }
            let size = entry.metadata().map(|m| m.len()).unwrap_or(0);
            candidates.push((path, size));
        }
        if candidates.is_empty() {
            return None;
        }
        candidates.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        Some(candidates[0].0.clone())
    }

    fn local_gguf_model(main_file: &Path) -> Result<ModelPaths> {
        if !main_file.exists() {
            candle_core::bail!("Model file not found: {}", main_file.display());
        }
        if !main_file.is_file() || !Self::has_gguf_extension(main_file) {
            candle_core::bail!(
                "GGUF model source must be a .gguf file, got {}",
                main_file.display()
            );
        }

        let filenames = Self::find_split_gguf_shards(main_file);

        let auxiliary_filenames = Self::find_local_mmproj_file(main_file)
            .map(|path| {
                crate::log_info!(
                    "Found auxiliary GGUF file for multimodal model: {}",
                    path.display()
                );
                vec![path]
            })
            .unwrap_or_default();

        Ok(ModelPaths {
            tokenizer_filename: PathBuf::new(),
            tokenizer_config_filename: PathBuf::new(),
            config_filename: PathBuf::new(),
            filenames,
            auxiliary_filenames,
            generation_config_filename: "".into(),
            chat_template_filename: None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::Downloader;

    #[test]
    fn neutrino2_discovers_renamed_weights() {
        use std::fs;
        let dir = std::env::temp_dir().join(format!("xinfer-{}", uuid::Uuid::new_v4()));
        fs::create_dir(&dir).unwrap();
        fs::write(dir.join("config.json"), br#"{"model_type":"neutrino2"}"#).unwrap();
        fs::write(dir.join("other.weights"), b"not a server checkpoint").unwrap();
        let path = dir.join("new-name.anything");
        fs::write(&path, b"FERMV510").unwrap();
        let (paths, gguf) = Downloader::local_model(dir.to_str().unwrap()).unwrap();
        assert!(!gguf && paths.is_neutrino2());
        assert_eq!(paths.filenames, [path.clone()]);
        fs::write(dir.join("another"), b"FERMV510").unwrap();
        assert!(Downloader::local_model(dir.to_str().unwrap()).is_err());
        let (paths, _) = Downloader::local_model(path.to_str().unwrap()).unwrap();
        assert_eq!(paths.filenames, [path]);
        fs::remove_dir_all(&dir).unwrap();
        let manifest=br#"{"files":{"a":{"platform":"Apple silicon"},"b":{"platform":"NVIDIA serving runtime"},"c":{"platform":"NVIDIA serving runtime"}}}"#;
        let names = ["a".to_owned(), "b".to_owned()].into_iter().collect();
        assert_eq!(super::remote_server_file(manifest, &names).unwrap(), "b");
    }

    #[test]
    fn hub_endpoint_applies_to_metadata_and_files() {
        for (setting, base) in [
            (
                Some(" https://example.org/mirror/ "),
                "https://example.org/mirror",
            ),
            (Some(""), "https://huggingface.co"),
            (None, "https://huggingface.co"),
        ] {
            let repo = super::hub_builder(setting)
                .build()
                .unwrap()
                .model("org/test".into());
            assert_eq!(
                repo.url("config.json"),
                format!("{base}/org/test/resolve/main/config.json")
            );
            assert_eq!(
                repo.info_request().url(),
                format!("{base}/api/models/org/test/revision/main")
            );
        }
    }

    #[test]
    fn pick_mmproj_prefers_exact_match() {
        let selected = Downloader::pick_mmproj_filename(
            [
                "mmproj-BF16.gguf",
                "mmproj-Qwen3.5-27B-Q4_K_M.gguf",
                "mmproj-F16.gguf",
            ],
            Some("Qwen3.5-27B-Q4_K_M.gguf"),
        );
        assert_eq!(selected.as_deref(), Some("mmproj-Qwen3.5-27B-Q4_K_M.gguf"));
    }

    #[test]
    fn pick_mmproj_prefers_bf16_over_f16() {
        let selected = Downloader::pick_mmproj_filename(
            ["mmproj-F16.gguf", "mmproj-BF16.gguf", "mmproj-Q8_0.gguf"],
            Some("model.gguf"),
        );
        assert_eq!(selected.as_deref(), Some("mmproj-BF16.gguf"));
    }
}

fn hub_builder(endpoint: Option<&str>) -> ApiBuilder {
    let mut builder = ApiBuilder::from_cache(hf_hub::Cache::from_env());
    if let Some(path) = env::var_os("HF_HUB_CACHE") {
        builder = builder.with_cache_dir(path.into());
    }
    if let Some(url) = endpoint
        .map(|s| s.trim().trim_end_matches('/'))
        .filter(|s| !s.is_empty())
    {
        // A mirror should not receive credentials cached for huggingface.co.
        if url != "https://huggingface.co" {
            builder = builder.with_token(None);
        }
        builder = builder.with_endpoint(url.to_owned());
    }
    builder
}

pub(crate) fn hub_api(
    progress: bool,
    token_var: Option<String>,
    token_path: Option<String>,
) -> Result<hf_hub::api::sync::Api> {
    let mut builder = hub_builder(env::var("HF_ENDPOINT").ok().as_deref()).with_progress(progress);
    let token = match (token_var, token_path) {
        (_, Some(path)) => Some(fs::read_to_string(path)?),
        (Some(var), None) => Some(env::var(var).map_err(candle_core::Error::wrap)?),
        (None, None) => None,
    };
    if let Some(token) = token {
        builder = builder.with_token(Some(token.trim().to_owned()));
    }
    builder.build().map_err(candle_core::Error::wrap)
}

impl Downloader {
    pub fn prepare_model_weights(
        &self,
        hf_token: Option<String>,
        hf_token_path: Option<String>,
    ) -> Result<(ModelPaths, bool)> {
        let (paths, gguf): (ModelPaths, bool) = match (
            &self.model_id,
            &self.weight_path,
            &self.weight_file,
        ) {
            (None, Some(path), None) => Self::local_model(path)?,
            // A paired local source can provide its own tokenizer, config and
            // auxiliary weights alongside a separately selected GGUF file.
            (None, Some(dir), Some(file))
                if Path::new(file).is_absolute()
                    && crate::models::deepseek4::is_checkpoint(Path::new(dir)) =>
            {
                let aux = Path::new(dir);
                let paths = if aux.is_file() {
                    let base = aux.parent().unwrap_or(Path::new("."));
                    Self::local_model_dir(&base.to_string_lossy(), Some(aux.to_owned()))?
                } else {
                    Self::local_model_dir(dir, None)?
                };
                (paths, false)
            }
            //model in a quantized file (gguf/ggml format)
            (None, path, Some(file)) => {
                let path = path.clone().unwrap_or_default();
                let main_file = Path::new(&path).join(file);
                (Self::local_gguf_model(&main_file)?, true)
            }
            (Some(_), None, Some(_)) => (
                self.download_gguf_with_token(None, hf_token, hf_token_path)?,
                true,
            ),
            (Some(model), None, None) if Path::new(model).exists() => Self::local_model(model)?,
            (Some(_), None, None) => {
                //try download model anonymously
                let loaded = self.download_model(None, hf_token.clone(), hf_token_path.clone());
                // crate::log_warn!("Model pathes {:?}", loaded);
                if loaded.is_ok() || env::var("HF_ENDPOINT").is_ok_and(|s| !s.trim().is_empty()) {
                    (loaded?, false)
                } else {
                    //if it's failed, try using huggingface token
                    crate::log_info!("Try request model using cached huggingface token...");
                    if hf_token.is_none() && hf_token_path.is_none() {
                        //no token provided
                        let token_path = hf_hub::Cache::from_env().token_path();
                        if !Path::new(&token_path).exists() {
                            //also no token cache
                            use std::io::Write;
                            let mut input_token = String::new();
                            crate::log_warn!("Unable to request model, please provide your huggingface token to download model:\n");
                            std::io::stdin()
                                .read_line(&mut input_token)
                                .expect("Failed to read token!");
                            std::fs::create_dir_all(Path::new(&token_path).parent().unwrap())
                                .unwrap();
                            let mut output = std::fs::File::create(token_path).unwrap();
                            write!(output, "{}", input_token.trim())
                                .expect("Failed to save token!");
                        }
                    }
                    (
                        self.download_model(None, hf_token.clone(), hf_token_path.clone())?,
                        false,
                    )
                }
            }
            _ => {
                candle_core::bail!("No model source provided!\n***Tips***: \n \t Use `--m <model_id>` for remote safetensors models.\n \
                    \t Use `--m <local_dir>` for local safetensors models.\n \
                    \t Use `--m <local.gguf>` or `--f <local.gguf>` for local GGUF models.\n \
                    \t Use `--m <model_id> --f <weight_file.gguf>` for remote GGUF models.");
            }
        };

        Ok((paths, gguf))
    }

    /// Load draft model weights - only requires config.json + safetensors files.
    /// Draft models (e.g. DFlash) don't ship tokenizer.json or other tokenizer files.
    pub fn prepare_draft_model_weights(
        &self,
        hf_token: Option<String>,
        hf_token_path: Option<String>,
    ) -> Result<(ModelPaths, bool)> {
        match (&self.model_id, &self.weight_path) {
            (_, Some(path)) => {
                if !Path::new(path).is_dir() {
                    candle_core::bail!("Draft model weight path must be a directory: {}", path);
                }
                let config_path = Path::new(path).join("config.json");
                if !config_path.exists() {
                    candle_core::bail!("Draft model directory missing config.json: {}", path);
                }
                let filenames = if Path::new(path)
                    .join("model.safetensors.index.json")
                    .exists()
                {
                    super::hub_load_local_safetensors(path, "model.safetensors.index.json")?
                } else {
                    vec![Path::new(path).join("model.safetensors")]
                };
                Ok((
                    ModelPaths {
                        tokenizer_filename: PathBuf::new(),
                        tokenizer_config_filename: PathBuf::new(),
                        config_filename: config_path,
                        generation_config_filename: PathBuf::new(),
                        filenames,
                        auxiliary_filenames: Vec::new(),
                        chat_template_filename: None,
                    },
                    false,
                ))
            }
            (Some(_model_id), None) => {
                let paths = self.download_draft_model(None, hf_token, hf_token_path)?;
                Ok((paths, false))
            }
            _ => {
                candle_core::bail!(
                    "Draft model requires --draft-model (HuggingFace id or local directory)"
                );
            }
        }
    }

    /// Download a draft model from HuggingFace - only fetches config.json + safetensors.
    fn download_draft_model(
        &self,
        revision: Option<String>,
        hf_token: Option<String>,
        hf_token_path: Option<String>,
    ) -> Result<ModelPaths> {
        assert!(self.model_id.is_some(), "No draft model id provided!");
        let mut filenames = vec![];

        if let Some(cache_path) = self.check_cache() {
            let config_filename = cache_path.join("config.json");
            if config_filename.exists() {
                for entry in std::fs::read_dir(&cache_path)? {
                    let path = entry?.path();
                    if path.extension() == Some("safetensors".as_ref()) {
                        crate::log_warn!("Found draft model cache: {}", path.display());
                        filenames.push(path);
                    }
                }
                if !filenames.is_empty() {
                    return Ok(ModelPaths {
                        tokenizer_filename: PathBuf::new(),
                        tokenizer_config_filename: PathBuf::new(),
                        config_filename,
                        generation_config_filename: PathBuf::new(),
                        filenames,
                        auxiliary_filenames: Vec::new(),
                        chat_template_filename: None,
                    });
                }
            }
        }

        let api = hub_api(true, hf_token, hf_token_path)?;
        let revision = revision.unwrap_or("main".to_string());
        let api = api.repo(Repo::with_revision(
            self.model_id.clone().unwrap(),
            RepoType::Model,
            revision,
        ));

        let config_filename = api.get("config.json").map_err(candle_core::Error::wrap)?;

        for rfilename in api
            .info()
            .map_err(candle_core::Error::wrap)?
            .siblings
            .iter()
            .map(|x| x.rfilename.clone())
            .filter(|x| x.ends_with(".safetensors"))
        {
            let filename =
                self.hf_get_with_retry(&api, &rfilename, 5, std::time::Duration::from_secs(5))?;
            filenames.push(filename);
        }

        Ok(ModelPaths {
            tokenizer_filename: PathBuf::new(),
            tokenizer_config_filename: PathBuf::new(),
            config_filename,
            generation_config_filename: PathBuf::new(),
            filenames,
            auxiliary_filenames: Vec::new(),
            chat_template_filename: None,
        })
    }

    pub fn check_cache(&self) -> Option<PathBuf> {
        use crate::utils::{contains_gguf, has_complete_safetensors};
        let sanitized_id = std::path::Path::new(self.model_id.as_ref().unwrap())
            .display()
            .to_string()
            .replace("/", "--");

        let cache_dir = env::var_os("HF_HUB_CACHE")
            .map(PathBuf::from)
            .unwrap_or_else(|| hf_hub::Cache::from_env().path().clone());
        let cache_path = cache_dir.join(format!("models--{sanitized_id}/"));
        if !cache_path.join("refs/main").exists() {
            return None;
        }
        let cache_id = std::fs::read_to_string(&cache_path.join("refs/main")).ok()?;
        let cache_path = cache_path.join(format!("snapshots/{}/", cache_id));

        if !cache_path.exists() {
            return None;
        }
        if server_weights(&cache_path).ok().flatten().is_some() || contains_gguf(&cache_path) {
            crate::log_warn!("Cache found {:?}", cache_path);
            return Some(cache_path);
        }
        if let Ok(v) = has_complete_safetensors(&cache_path) {
            if v {
                crate::log_warn!("Cache found {:?}", cache_path);
                return Some(cache_path);
            } else {
                crate::log_warn!("Incomplete cache {:?}", cache_path);
            }
        }
        None
    }

    /// Retry helper for downloading a single file from a repo.
    ///
    /// - `retries`: total attempts (e.g., 5 means try up to 5 times)
    /// - `base_delay`: delay between attempts; with exponential backoff below it grows each attempt
    fn hf_get_with_retry(
        &self,
        api: &hf_hub::api::sync::ApiRepo,
        rfilename: &str,
        retries: u32,
        base_delay: std::time::Duration,
    ) -> Result<PathBuf> {
        let mut last_err: Option<candle_core::Error> = None;

        for attempt in 1..=retries {
            match api.get(rfilename).map_err(candle_core::Error::wrap) {
                Ok(path) => return Ok(path),
                Err(e) => {
                    last_err = Some(e);

                    crate::log_error!(
                        "Download error on attempt {}/{} for {}. Will retry...",
                        attempt,
                        retries,
                        rfilename
                    );

                    if attempt == retries {
                        break;
                    }

                    // Exponential backoff: base_delay, 2*base_delay, 4*base_delay, ...
                    let backoff = base_delay * (1u32 << (attempt - 1));
                    std::thread::sleep(backoff);
                }
            }
        }

        Err(last_err.unwrap_or_else(|| {
            candle_core::Error::msg(format!(
                "Failed downloading {} after {} attempts",
                rfilename, retries
            ))
        }))
    }

    pub fn download_model(
        &self,
        revision: Option<String>,
        hf_token: Option<String>,
        hf_token_path: Option<String>,
    ) -> Result<ModelPaths> {
        assert!(self.model_id.is_some(), "No model id provided!");
        let mut filenames = vec![];

        if let Some(cache_path) = self.check_cache() {
            if let Some(native) = server_weights(&cache_path)? {
                return Self::local_model_dir(&cache_path.to_string_lossy(), Some(native));
            }
            let root_tokenizer_filename = cache_path.join("tokenizer.json");
            let tokenizer_filename = if root_tokenizer_filename.is_file() {
                root_tokenizer_filename
            } else {
                cache_path.join("tokenizer-compat/tokenizer.json")
            };
            let config_filename = cache_path.join("config.json");
            let tokenizer_config_filename = cache_path.join("tokenizer_config.json");
            let generation_config_filename = cache_path.join("generation_config.json");
            let mut chat_template_filename = cache_path.join("chat_template.json");
            if !chat_template_filename.exists() {
                chat_template_filename = cache_path.join("chat_template.jinja");
            }
            let chat_template_filename = if chat_template_filename.exists() {
                Some(chat_template_filename)
            } else {
                let api = hub_api(false, hf_token.clone(), hf_token_path.clone())
                    .ok()
                    .map(|a| {
                        let rev = revision.clone().unwrap_or("main".to_string());
                        a.repo(Repo::with_revision(
                            self.model_id.clone().unwrap(),
                            RepoType::Model,
                            rev,
                        ))
                    });
                if let Some(api) = api {
                    let remote_files: std::collections::HashSet<String> = api
                        .info()
                        .ok()
                        .map(|info| info.siblings.iter().map(|s| s.rfilename.clone()).collect())
                        .unwrap_or_default();
                    if remote_files.contains("chat_template.jinja") {
                        if let Ok(f) = api.get("chat_template.jinja") {
                            crate::log_info!("Downloaded missing chat_template.jinja to cache");
                            Some(f)
                        } else {
                            None
                        }
                    } else if remote_files.contains("chat_template.json") {
                        if let Ok(f) = api.get("chat_template.json") {
                            crate::log_info!("Downloaded missing chat_template.json to cache");
                            Some(f)
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                } else {
                    None
                }
            };
            for entry in std::fs::read_dir(&cache_path)? {
                let path = entry?.path();
                if path.extension() == Some("safetensors".as_ref()) {
                    crate::log_warn!("Found cache: {}", path.display());
                    filenames.push(path);
                }
            }
            return Ok(ModelPaths {
                tokenizer_filename,
                tokenizer_config_filename,
                config_filename,
                filenames,
                auxiliary_filenames: Vec::new(),
                generation_config_filename,
                chat_template_filename,
            });
        }

        let api = hub_api(true, hf_token, hf_token_path)?;
        let revision = revision.unwrap_or("main".to_string());
        let api = api.repo(Repo::with_revision(
            self.model_id.clone().unwrap(),
            RepoType::Model,
            revision.clone(),
        ));

        let tokenizer_filename = api
            .get("tokenizer.json")
            .or_else(|_| api.get("tokenizer-compat/tokenizer.json"))
            .map_err(candle_core::Error::wrap)?;

        let config_filename = api.get("config.json").map_err(candle_core::Error::wrap)?;

        let tokenizer_config_filename = match api.get("tokenizer_config.json") {
            Ok(f) => f,
            _ => "".into(),
        };

        let generation_config_filename = match api.get("generation_config.json") {
            Ok(f) => f,
            _ => "".into(),
        };

        let repo_info = api.info().map_err(candle_core::Error::wrap)?;
        let remote_files: std::collections::HashSet<String> = repo_info
            .siblings
            .iter()
            .map(|x| x.rfilename.clone())
            .collect();

        let chat_template_filename = if remote_files.contains("chat_template.jinja") {
            match api.get("chat_template.jinja") {
                Ok(f) => Some(f),
                _ => None,
            }
        } else if remote_files.contains("chat_template.json") {
            match api.get("chat_template.json") {
                Ok(f) => Some(f),
                _ => None,
            }
        } else {
            None
        };

        if neutrino_config(&config_filename) {
            let manifest = api
                .get("WEIGHTS_MANIFEST.json")
                .map_err(candle_core::Error::wrap)?;
            let name = remote_server_file(&fs::read(manifest)?, &remote_files)?;
            let path = self.hf_get_with_retry(&api, &name, 5, std::time::Duration::from_secs(5))?;
            if !is_ferm_v51(&path) {
                candle_core::bail!("Expected FERMV510 weights in {}", path.display())
            }
            filenames.push(path);
        } else {
            for rfilename in remote_files.iter().filter(|x| x.ends_with(".safetensors")) {
                let filename =
                    self.hf_get_with_retry(&api, rfilename, 5, std::time::Duration::from_secs(5))?;
                filenames.push(filename);
            }
        }

        Ok(ModelPaths {
            tokenizer_filename,
            tokenizer_config_filename,
            config_filename,
            filenames,
            auxiliary_filenames: Vec::new(),
            generation_config_filename,
            chat_template_filename,
        })
    }

    fn discover_remote_gguf_shards(
        filename: &str,
        remote_files: &std::collections::HashSet<String>,
    ) -> Vec<String> {
        let re = regex::Regex::new(r"^(.+)-(\d{5})-of-(\d{5})\.gguf$").unwrap();
        let Some(caps) = re.captures(filename) else {
            return vec![filename.to_string()];
        };
        let prefix = &caps[1];
        let total: usize = caps[3].parse().unwrap_or(1);

        let mut shards: Vec<String> = (1..=total)
            .map(|i| format!("{}-{:05}-of-{:05}.gguf", prefix, i, total))
            .filter(|name| remote_files.contains(name))
            .collect();

        if shards.len() != total {
            crate::log_warn!(
                "Expected {} remote GGUF shards but found {} in repo; using only the main file",
                total,
                shards.len()
            );
            return vec![filename.to_string()];
        }
        shards.sort();
        crate::log_info!(
            "Discovered {} split GGUF shards in remote repo",
            shards.len()
        );
        shards
    }

    pub fn download_gguf_model(&self, revision: Option<String>) -> Result<ModelPaths> {
        self.download_gguf_with_token(revision, None, None)
    }

    fn download_gguf_with_token(
        &self,
        revision: Option<String>,
        hf_token: Option<String>,
        hf_token_path: Option<String>,
    ) -> Result<ModelPaths> {
        assert!(self.model_id.is_some(), "No model id provided!");
        crate::log_info!(
            "Downloading GGUF file {} from repo {}",
            self.weight_file.as_ref().unwrap(),
            self.model_id.as_ref().unwrap(),
        );
        let mut filename = self.weight_file.clone().unwrap();
        let mut filenames = vec![];
        let api = hub_api(true, hf_token, hf_token_path)?;
        let revision = revision.unwrap_or("main".to_string());
        let repo = api.repo(hf_hub::Repo::with_revision(
            self.model_id.clone().unwrap(),
            hf_hub::RepoType::Model,
            revision.to_string(),
        ));
        let repo_info = repo.info().map_err(candle_core::Error::wrap)?;
        let remote_files: std::collections::HashSet<String> = repo_info
            .siblings
            .iter()
            .map(|s| s.rfilename.clone())
            .collect();

        // If --f is a subfolder (no .gguf extension), discover GGUF files in it
        if !filename.ends_with(".gguf") {
            let subfolder = filename.trim_end_matches('/').to_string();
            let prefix = format!("{}/", subfolder);
            let mut gguf_files: Vec<String> = remote_files
                .iter()
                .filter(|f| f.starts_with(&prefix) && f.ends_with(".gguf"))
                .cloned()
                .collect();
            gguf_files.sort();
            if gguf_files.is_empty() {
                candle_core::bail!(
                    "No GGUF files found in subfolder '{}' of repo {}. \
                     Available files: {:?}",
                    subfolder,
                    self.model_id.as_ref().unwrap(),
                    remote_files.iter().take(20).collect::<Vec<_>>()
                );
            }
            crate::log_info!(
                "Subfolder '{}' contains {} GGUF file(s); using '{}' as primary",
                subfolder,
                gguf_files.len(),
                gguf_files[0]
            );
            filename = gguf_files[0].clone();
        }

        let mmproj_name =
            Self::pick_mmproj_filename(remote_files.iter().map(|s| s.as_str()), Some(&filename));

        let shard_names = Self::discover_remote_gguf_shards(&filename, &remote_files);

        let mut auxiliary_filenames = Vec::new();
        if let Some(cache_path) = self.check_cache() {
            let mut all_cached = true;
            for shard_name in &shard_names {
                let cached_file = cache_path.join(shard_name);
                if cached_file.exists() {
                    crate::log_warn!("Found cache: {}", cached_file.display());
                    filenames.push(cached_file);
                } else {
                    all_cached = false;
                    break;
                }
            }
            if !all_cached {
                filenames.clear();
            }

            if let Some(mmproj_name) = &mmproj_name {
                let cached_mmproj_file = cache_path.join(mmproj_name);
                if cached_mmproj_file.exists() {
                    crate::log_warn!("Found auxiliary cache: {}", cached_mmproj_file.display());
                    auxiliary_filenames.push(cached_mmproj_file);
                }
            }

            if !filenames.is_empty() && (mmproj_name.is_none() || !auxiliary_filenames.is_empty()) {
                return Ok(ModelPaths {
                    tokenizer_filename: "".into(),
                    tokenizer_config_filename: "".into(),
                    config_filename: "".into(),
                    filenames,
                    auxiliary_filenames,
                    generation_config_filename: "".into(),
                    chat_template_filename: None,
                });
            }
        }

        if filenames.is_empty() {
            for shard_name in &shard_names {
                let downloaded = self.hf_get_with_retry(
                    &repo,
                    shard_name,
                    5,
                    std::time::Duration::from_secs(5),
                )?;
                filenames.push(downloaded);
            }
        }

        if auxiliary_filenames.is_empty() {
            if let Some(mmproj_name) = mmproj_name {
                crate::log_info!(
                    "Downloading auxiliary GGUF file {} from repo {}",
                    mmproj_name,
                    self.model_id.as_ref().unwrap(),
                );
                let mmproj_path = repo
                    .get(mmproj_name.as_str())
                    .map_err(candle_core::Error::wrap)?;
                auxiliary_filenames.push(mmproj_path);
            }
        }

        Ok(ModelPaths {
            tokenizer_filename: "".into(),
            tokenizer_config_filename: "".into(),
            config_filename: "".into(),
            filenames,
            auxiliary_filenames,
            generation_config_filename: "".into(),
            chat_template_filename: None,
        })
    }
}
