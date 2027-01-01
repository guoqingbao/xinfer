pub(crate) mod selection;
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

#[derive(Serialize, Deserialize, Clone, Default)]
pub struct ModelPaths {
    pub tokenizer_filename: PathBuf,
    pub tokenizer_config_filename: PathBuf,
    pub config_filename: PathBuf,
    pub generation_config_filename: PathBuf,
    pub filenames: Vec<PathBuf>,
    /// Native V4.1 loader reads the backbone from the selected shards and
    /// opens this separate Engram GGUF or original checkpoint index.
    #[serde(default)]
    pub deepseek_engram: Option<PathBuf>,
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
        self.deepseek_engram.is_some()
            || self.is_neutrino2()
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
        let lower = name.rsplit('/').next().unwrap_or(name).to_ascii_lowercase();
        lower.ends_with(".gguf") && lower.starts_with("mmproj")
    }

    fn mmproj_rank(name: &str, main_filename: Option<&str>) -> i32 {
        let lower = name.rsplit('/').next().unwrap_or(name).to_ascii_lowercase();
        let mut score = 0;
        if let Some(main) = main_filename {
            let exact = format!(
                "mmproj-{}",
                main.rsplit('/').next().unwrap_or(main).to_ascii_lowercase()
            );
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
        if is_ferm_v51(p) {
            let dir = p
                .parent()
                .and_then(Path::to_str)
                .filter(|d| !d.is_empty())
                .unwrap_or(".");
            return Ok((Self::local_model_dir(dir, Some(p.to_path_buf()))?, false));
        }
        let native = if p.is_dir() { server_weights(p)? } else { None };
        if native.is_none() {
            if let Some(paths) = Self::local_gguf(path, None)? {
                return Ok((paths, true));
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
            deepseek_engram: None,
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

    fn local_gguf(source: &str, selector: Option<&str>) -> Result<Option<ModelPaths>> {
        if !Path::new(source).exists() {
            candle_core::bail!("Local model not found: {source}");
        }
        selection::Request {
            source,
            selector,
            ..Default::default()
        }
        .resolve()
        .map(|selected| selected.map(|s| s.paths))
        .map_err(|e| candle_core::Error::Msg(format!("{e:#}")))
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
            // An explicitly paired local GGUF must use its embedded tokenizer
            // even if the Engram source is an original checkpoint directory.
            (None, Some(dir), Some(file))
                if Path::new(file).is_absolute()
                    && (Self::has_gguf_extension(Path::new(dir))
                        || crate::models::deepseek4::is_checkpoint(Path::new(dir))) =>
            {
                let selected = selection::Request {
                    source: file,
                    engram: Some(dir),
                    native_loader: true,
                    ..Default::default()
                }
                .resolve()
                .map_err(|e| candle_core::Error::Msg(format!("{e:#}")))?
                .ok_or_else(|| candle_core::Error::msg("Missing GGUF backbone"))?;
                (selected.paths, true)
            }
            //model in a quantized file (gguf/ggml format)
            (None, path, Some(file)) => {
                let paths = match path {
                    Some(dir) if !Path::new(file).is_absolute() => {
                        Self::local_gguf(dir, Some(file))?
                    }
                    _ => Self::local_gguf(file, None)?,
                };
                (
                    paths.ok_or_else(|| candle_core::Error::msg("Missing GGUF file"))?,
                    true,
                )
            }
            (Some(_), None, Some(_)) => (
                self.download_gguf_with_token(None, hf_token, hf_token_path)?,
                true,
            ),
            (Some(model), None, None) if Path::new(model).exists() => Self::local_model(model)?,
            (Some(_), None, None) => {
                let loaded = self.download_model(None, hf_token.clone(), hf_token_path.clone());
                let auth_failure = loaded.as_ref().is_err_and(|e| {
                    let message = e.to_string();
                    message.contains("status code 401") || message.contains("status code 403")
                });
                let paths = if !auth_failure
                    || env::var("HF_ENDPOINT").is_ok_and(|s| !s.trim().is_empty())
                {
                    loaded?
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
                    self.download_model(None, hf_token, hf_token_path)?
                };
                let gguf = paths
                    .filenames
                    .first()
                    .is_some_and(|p| Self::has_gguf_extension(p));
                (paths, gguf)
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

    /// GGUF drafts carry their own config. Safetensors drafts use config.json.
    /// Draft models (e.g. DFlash) don't ship tokenizer.json or other tokenizer files.
    pub fn prepare_draft_model_weights(
        &self,
        hf_token: Option<String>,
        hf_token_path: Option<String>,
    ) -> Result<(ModelPaths, bool)> {
        match (&self.model_id, &self.weight_path) {
            (_, Some(path))
                if Path::new(path).is_file() && Self::has_gguf_extension(Path::new(path)) =>
            {
                Ok((
                    ModelPaths {
                        filenames: vec![PathBuf::from(path)],
                        ..Default::default()
                    },
                    true,
                ))
            }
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
                        deepseek_engram: None,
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
                        deepseek_engram: None,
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

        let info = api.info().map_err(candle_core::Error::wrap)?;
        if !info
            .siblings
            .iter()
            .any(|s| s.rfilename.ends_with(".safetensors"))
        {
            candle_core::bail!("This draft repository has no safetensors weights. Select a DSpark GGUF by filename or local path.");
        }
        let config_filename = api.get("config.json").map_err(candle_core::Error::wrap)?;

        for rfilename in info
            .siblings
            .iter()
            .map(|x| x.rfilename.clone())
            .filter(|x| x.ends_with(".safetensors"))
        {
            let filename =
                Self::hf_get_with_retry(&api, &rfilename, 5, std::time::Duration::from_secs(5))?;
            filenames.push(filename);
        }

        Ok(ModelPaths {
            tokenizer_filename: PathBuf::new(),
            tokenizer_config_filename: PathBuf::new(),
            config_filename,
            generation_config_filename: PathBuf::new(),
            filenames,
            deepseek_engram: None,
            auxiliary_filenames: Vec::new(),
            chat_template_filename: None,
        })
    }

    pub fn check_cache(&self) -> Option<PathBuf> {
        use crate::utils::{contains_gguf, has_complete_safetensors};
        let cache_path = selection::snapshot(self.model_id.as_deref()?, "main")?;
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
            if super::contains_gguf(&cache_path) && !super::has_complete_safetensors(&cache_path)? {
                return self.download_gguf_with_token(revision, hf_token, hf_token_path);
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
            } else if selection::offline() {
                None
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
                deepseek_engram: None,
                auxiliary_filenames: Vec::new(),
                generation_config_filename,
                chat_template_filename,
            });
        }

        let api = hub_api(true, hf_token.clone(), hf_token_path.clone())?;
        let revision = revision.unwrap_or("main".to_string());
        let api = api.repo(Repo::with_revision(
            self.model_id.clone().unwrap(),
            RepoType::Model,
            revision.clone(),
        ));

        // Direct Engine callers may supply only a repository ID. Inspect the
        // listing before making any request for safetensors metadata.
        let repo_info = api.info().map_err(candle_core::Error::wrap)?;
        let remote_files: std::collections::HashSet<String> = repo_info
            .siblings
            .iter()
            .map(|x| x.rfilename.clone())
            .collect();

        if remote_files.iter().any(|name| name.ends_with(".gguf"))
            && !remote_files
                .iter()
                .any(|name| name.ends_with(".safetensors"))
            && !remote_files.contains("WEIGHTS_MANIFEST.json")
        {
            return self.download_gguf_with_token(Some(revision), hf_token, hf_token_path);
        }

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
            let path = Self::hf_get_with_retry(&api, &name, 5, std::time::Duration::from_secs(5))?;
            if !is_ferm_v51(&path) {
                candle_core::bail!("Expected FERMV510 weights in {}", path.display())
            }
            filenames.push(path);
        } else {
            for rfilename in remote_files.iter().filter(|x| x.ends_with(".safetensors")) {
                let filename =
                    Self::hf_get_with_retry(&api, rfilename, 5, std::time::Duration::from_secs(5))?;
                filenames.push(filename);
            }
        }

        Ok(ModelPaths {
            tokenizer_filename,
            tokenizer_config_filename,
            config_filename,
            filenames,
            deepseek_engram: None,
            auxiliary_filenames: Vec::new(),
            generation_config_filename,
            chat_template_filename,
        })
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
        let selected = selection::Request {
            source: self
                .model_id
                .as_deref()
                .ok_or_else(|| candle_core::Error::msg("Missing model ID"))?,
            selector: self.weight_file.as_deref(),
            token: hf_token,
            token_path: hf_token_path,
            revision,
            ..Default::default()
        }
        .resolve()
        .map_err(|e| candle_core::Error::Msg(format!("{e:#}")))?
        .ok_or_else(|| candle_core::Error::msg("No GGUF found"))?;
        Ok(selected.paths)
    }
}
