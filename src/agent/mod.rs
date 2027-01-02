//! Private operator UI. No agent routes are installed on the public API router.
use crate::{
    core::engine::LLMEngine,
    server::{resolve_engine_model_id, ServerAddr},
};
use anyhow::{Context, Result};
use axum::{
    extract::{Path as Param, Query, State},
    http::{header, HeaderMap, StatusCode},
    response::{Html, IntoResponse, Response},
    routing::{delete, get, post},
    Json, Router,
};
use colored::Colorize;
use parking_lot::{Mutex, RwLock};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    collections::HashMap,
    net::{Ipv4Addr, SocketAddr},
    num::NonZeroU32,
    path::{Path, PathBuf},
    sync::Arc,
    time::Duration,
};
use subtle::ConstantTimeEq;
use tokio::sync::{oneshot, Mutex as AsyncMutex};
use tokio_util::sync::CancellationToken;

macro_rules! ensure {
    ($check:expr, $($arg:tt)+) => {
        if !$check {return Err(anyhow::anyhow!($($arg)+).into())}
    }
}
mod catalog;
pub use catalog::local_models;
pub mod control;
mod executor;
pub(crate) mod metrics;
mod remote;
mod store;
#[cfg(test)]
mod tests;
mod turn;
mod web;
mod workspaces;
use executor::{Call, Mode, Outcome};
use store::{Session, Store};

fn now() -> i64 {
    chrono::Utc::now().timestamp_millis()
}
fn uuid() -> String {
    uuid::Uuid::new_v4().simple().to_string()
}
fn login_token() -> String {
    use base64::{engine::general_purpose::URL_SAFE_NO_PAD, Engine as _};
    URL_SAFE_NO_PAD.encode(rand::random::<[u8; 12]>())
}
pub(crate) fn authorized(headers: &HeaderMap, token: &str) -> bool {
    headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer "))
        .is_some_and(|s| bool::from(s.as_bytes().ct_eq(token.as_bytes())))
}
struct Fault(anyhow::Error);
impl<E: Into<anyhow::Error>> From<E> for Fault {
    fn from(e: E) -> Self {
        Self(e.into())
    }
}
impl IntoResponse for Fault {
    fn into_response(self) -> Response {
        (
            StatusCode::BAD_REQUEST,
            Json(json!({"error":format!("{:#}",self.0)})),
        )
            .into_response()
    }
}
type Reply = Result<Json<Value>, Fault>;
type App = Arc<Workspace>;
struct Job {
    steer: tokio::sync::mpsc::Sender<String>,
    status: String,
    compacting_tokens: Option<usize>,
    live_context: Option<metrics::LiveContext>,
    partial: String,
    decode: Option<metrics::Decode>,
    stop: CancellationToken,
    approval: Option<(String, oneshot::Sender<Decision>)>,
}
struct Workspace {
    instance: String,
    restored: bool,
    control: control::Control,
    inventory: catalog::Inventory,
    // None when the loaded model cannot switch between native and Q8_0 KV.
    q8_0: Option<bool>,
    fp8: Option<crate::utils::kvcache_allocator::Fp8Cache>,
    db: Arc<Store>,
    engine: Arc<RwLock<LLMEngine>>,
    last_live: Mutex<Value>,
    last_adapters: Mutex<Vec<String>>,
    lora_enabled: bool,
    model: String,
    weights: u64,
    limit: usize,
    tokenizer: tokenizers::Tokenizer,
    root: PathBuf,
    data: PathBuf,
    api: String,
    chat_port: u16,
    secret: String,
    client: reqwest::Client,
    hardware: Arc<RwLock<Value>>,
    rec: metrics::Recorder,
    jobs: Mutex<HashMap<String, Job>>,
    sharing: AsyncMutex<Option<remote::Sharing>>,
    gate: Arc<workspaces::Gates>,
}
pub struct Prepared {
    before: catalog::Snapshot,
    address: SocketAddr,
    ready: oneshot::Sender<(Router, CancellationToken)>,
    api: SocketAddr,
    chat_port: u16,
    root: PathBuf,
    data: PathBuf,
    db: Arc<Store>,
}

pub async fn prepare(
    addr: &ServerAddr,
    bind: Ipv4Addr,
    root: Option<PathBuf>,
    data: Option<PathBuf>,
) -> Result<Prepared> {
    let ServerAddr::Tcp(mut api) = addr.clone() else {
        anyhow::bail!("--agent requires TCP")
    };
    ensure!(api.port() > 0, "--agent requires a nonzero API port");
    let ports = crate::server::WebPorts::for_api(api.port())?;
    let agent_port = ports
        .agent
        .context("--agent requires an API port between 1 and 65533")?;
    if api.ip().is_unspecified() {
        api.set_ip(if api.is_ipv4() {
            std::net::Ipv4Addr::LOCALHOST.into()
        } else {
            std::net::Ipv6Addr::LOCALHOST.into()
        });
    }
    let listener = tokio::net::TcpListener::bind((bind, agent_port))
        .await
        .with_context(|| format!("Cannot bind agent workspace on {bind}:{agent_port}"))?;
    let root = root.unwrap_or(std::env::current_dir()?).canonicalize()?;
    ensure!(
        root.is_dir() && root.parent().is_some(),
        "Choose a workspace directory"
    );
    let (db, data) = workspaces::open(&root, data)?;
    let address = listener.local_addr()?;
    crate::utils::progress::reset_loading(0);
    let ready = serve_workspace(listener)?;
    if address.ip().is_loopback() {
        println!("Agent startup progress at http://{address}/");
    } else if crate::server::desktop_chat_dir().is_some() {
        println!(
            "Agent startup progress at http://127.0.0.1:{}/",
            address.port()
        );
    }
    Ok(Prepared {
        before: catalog::snapshot().await,
        ready,
        address,
        api,
        chat_port: ports.chat,
        root,
        data,
        db,
    })
}

// Only a wildcard listener can advertise both the LAN and loopback URLs.
fn access_addresses(bind: SocketAddr, advertised_ip: std::net::IpAddr) -> Vec<SocketAddr> {
    if !bind.ip().is_unspecified() {
        return vec![bind];
    }
    let mut addresses = vec![SocketAddr::new(advertised_ip, bind.port())];
    if !advertised_ip.is_loopback() {
        addresses.push(SocketAddr::from((Ipv4Addr::LOCALHOST, bind.port())));
    }
    addresses
}

impl Prepared {
    pub async fn start(self, engine: Arc<RwLock<LLMEngine>>) -> Result<()> {
        let (model, weights, q8_0, fp8) = {
            use crate::{core::runner::RunnerType, utils::config::KvCacheDtype};
            let e = engine.read();
            let q8_0 = match &*e.runners.read() {
                RunnerType::Thread(r) if e.econfig.num_nodes == 1 && r.supports_gguf_q8_0 => {
                    match e.econfig.kvcache_dtype {
                        KvCacheDtype::Auto => Some(false),
                        KvCacheDtype::Q8_0 => Some(true),
                        _ => None,
                    }
                }
                _ => None,
            };
            (
                catalog::display_name(&e.econfig)
                    .or_else(|| resolve_engine_model_id(&e.econfig))
                    .unwrap_or_else(|| e.get_model_info().1),
                e.weight_bytes,
                q8_0,
                e.fp8_cache.clone(),
            )
        };
        let rec = metrics::Recorder::start(self.db.clone(), model.clone());
        if let crate::core::runner::RunnerType::Thread(r) = &*engine.read().runners.read() {
            let sink = rec.clone();
            r.observe_cache(move |event| sink.cache_event(event));
        }
        engine.write().telemetry = Some(rec.clone());
        let hardware = Arc::new(RwLock::new(json!({})));
        let after = catalog::snapshot().await;
        tokio::spawn(metrics::monitor(hardware.clone()));
        let (secret, restored) = control::credentials();
        let app = Arc::new(Workspace {
            instance: uuid(),
            restored,
            control: Default::default(),
            inventory: catalog::Inventory::new(self.before, after, &engine.read()),
            q8_0,
            fp8,
            limit: engine.read().econfig.max_model_len.unwrap_or(32768),
            tokenizer: engine.read().tokenizer.clone(),
            root: self.root,
            data: self.data,
            db: self.db,
            last_live: Mutex::new(engine.read().agent_snapshot()),
            last_adapters: Mutex::new(adapter_names(&engine.read())),
            lora_enabled: engine.read().econfig.lora.enabled(),
            engine: engine.clone(),
            model,
            weights,
            rec,
            hardware,
            secret,
            api: format!("http://{}/v1/chat/completions", self.api),
            chat_port: self.chat_port,
            client: reqwest::Client::builder()
                .no_proxy()
                .redirect(reqwest::redirect::Policy::none())
                // A streamed generation can outlive any single read.
                .connect_timeout(Duration::from_secs(10))
                .read_timeout(turn::INFERENCE_IDLE)
                .build()?,
            jobs: Mutex::new(HashMap::new()),
            sharing: AsyncMutex::new(None),
            gate: Default::default(),
        });
        let address = self.address;
        let workspace = app.clone();
        tokio::spawn(async move {
            // rustchatui prints its link just before binding. Wait for that
            // listener, including any interactive URL selection, before ours.
            let chat = (Ipv4Addr::LOCALHOST, workspace.chat_port);
            while tokio::net::TcpStream::connect(chat).await.is_err() {
                tokio::time::sleep(Duration::from_millis(100)).await;
            }
            workspace.control.mark_ready();
            let ip = if address.ip().is_unspecified() {
                local_ip_address::local_ip().unwrap_or(Ipv4Addr::LOCALHOST.into())
            } else {
                address.ip()
            };
            for host in access_addresses(address, ip) {
                let link = format!("http://{host}/#token={}", workspace.secret);
                let access = if host.ip().is_loopback() {
                    "Local Access"
                } else {
                    "Remote Access"
                };
                println!(
                    "🤖 Agent UI server running at ({}): {} ({access}, {})",
                    "click to open".bold(),
                    link.bright_cyan().bold().underline(),
                    "keep this link secret".yellow().bold()
                );
            }
        });
        app.rec
            .log("system", format!("Workspace started · {}", app.model));
        self.ready
            .send((routes(app.clone()), app.control.closing.clone()))
            .map_err(|_| anyhow::anyhow!("Agent listener closed during startup"))?;
        Ok(())
    }
}

fn loading_stage(layers: (usize, usize), engram: Option<(usize, usize)>) -> (String, String) {
    let (done, total) = engram.unwrap_or(layers);
    let stage = if total == 0 {
        "Connecting to the model runner".to_owned()
    } else if done >= total {
        "Starting the inference API".to_owned()
    } else if engram.is_some() {
        let gib = (1u64 << 30) as f64;
        format!(
            "Loading Engram into RAM · {:.1} / {:.1} GiB ({:.1}%)",
            done as f64 / gib,
            total as f64 / gib,
            100. * done as f64 / total as f64
        )
    } else {
        format!("Loaded {done} of {total} layers")
    };
    let bar = if done < total {
        format!(r#"<progress aria-label="{stage}" value="{done}" max="{total}"></progress>"#)
    } else {
        format!(r#"<progress aria-label="{stage}"></progress>"#)
    };
    (stage, bar)
}

// Keep the reserved port responsive during multi-minute weight loading.
// Drop the temporary accept loop before serving the authenticated workspace.
fn serve_workspace(
    listener: tokio::net::TcpListener,
) -> Result<oneshot::Sender<(Router, CancellationToken)>> {
    let socket = listener.into_std()?;
    let loading = tokio::net::TcpListener::from_std(socket.try_clone()?)?;
    let listener = tokio::net::TcpListener::from_std(socket)?;
    let (tx, rx) = oneshot::channel::<(Router, CancellationToken)>();
    tokio::spawn(async move {
        let started = std::time::Instant::now();
        // Same public counts as the loading page. The model name and live
        // request statistics are only served by the authenticated router.
        let progress = get(|| async {
            let (loaded, total) = *crate::utils::progress::LOAD_PROGRESS.lock();
            let mut status = json!({"loaded": loaded, "total": total});
            if let Some((copied, bytes)) = crate::utils::progress::engram_bytes() {
                status["loaded"] = json!(total);
                status["engram"] = json!({"loaded": copied, "total": bytes});
            }
            (
                StatusCode::SERVICE_UNAVAILABLE,
                [
                    (header::CACHE_CONTROL, "no-store"),
                    (header::CONNECTION, "close"),
                ],
                Json(status),
            )
        });
        let splash = Router::new().route("/api/runtime", progress).fallback(move || async move {
            let elapsed = started.elapsed().as_secs();
            let layers = *crate::utils::progress::LOAD_PROGRESS.lock();
            let (stage, progress) = loading_stage(layers, crate::utils::progress::engram_bytes());
            let page = format!(r#"<!doctype html><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="refresh" content="3"><title>xInfer · Starting</title>
<style>body{{color-scheme:light dark;background:Canvas;color:CanvasText;font:16px/1.6 system-ui;max-width:32rem;margin:15vh auto;padding:1rem}}progress{{width:100%;accent-color:#129777}}small{{opacity:.78}}</style>
<h2>xInfer is loading the model</h2>{progress}
<p>{stage} · {minutes}:{seconds:02} elapsed</p>
<p>The agent will open when loading finishes. Use the private link from the server terminal to sign in.</p>
<small>Checking again in 3 seconds</small>"#,minutes=elapsed/60,seconds=elapsed%60);
            (StatusCode::SERVICE_UNAVAILABLE,
             [(header::RETRY_AFTER, "3"), (header::CACHE_CONTROL, "no-store"), (header::CONNECTION, "close")],
             Html(page))
        });
        let (app, closing) = tokio::select! {
            result = axum::serve(loading, splash) => {
                tracing::error!("Agent startup listener stopped: {result:?}");
                return;
            }
            result = rx => match result { Ok(app) => app, Err(_) => return },
        };
        // Flush the confirmation and close the listener before GPU teardown,
        // so reconnecting browsers don't hang on a half-closed worker.
        if let Err(e) = axum::serve(listener, app)
            .with_graceful_shutdown(closing.cancelled_owned())
            .await
        {
            tracing::error!("Agent server: {e}");
        }
    });
    Ok(tx)
}

fn routes(app: App) -> Router {
    let private = Router::new()
        .route("/state", get(state))
        .route("/models", get(catalog::list).post(catalog::folder))
        .route("/server", post(control::change))
        .route("/workspaces", post(workspaces::add))
        .route("/workspaces/browse", post(workspaces::browse))
        .route("/sessions", post(create))
        .route("/sessions/{id}", get(events).delete(remove).patch(update))
        .route("/sessions/{id}/run", post(turn::run))
        .route("/sessions/{id}/steer", post(turn::steer))
        .route("/sessions/{id}/stop", post(stop))
        .route("/sessions/{id}/approve", post(approve))
        .route("/sessions/{id}/git", post(git))
        .route("/executors", post(remote::pair))
        .route("/executors/{id}", delete(remote::remove))
        .route("/share", post(remote::expose))
        .route("/stats", get(metrics::stats))
        .route("/runtime", get(metrics::runtime))
        .route("/logs", get(metrics::logs))
        .layer(axum::middleware::from_fn_with_state(app.clone(), auth));
    Router::new().nest("/api",private)
        .route("/",get(||async{Html(include_str!("../../web/agent/index.html"))}))
        .route("/app.js",get(||async{([(header::CONTENT_TYPE,"text/javascript")],include_str!("../../web/agent/dist/app.js"))}))
        .route("/app.css",get(||async{([(header::CONTENT_TYPE,"text/css")],include_str!("../../web/agent/dist/app.css"))}))
        .layer(axum::extract::DefaultBodyLimit::max(128*1024))
        .layer(axum::middleware::map_response(|mut res:Response|async move{
            let h=res.headers_mut();
            h.insert(header::CACHE_CONTROL,"no-store".parse().unwrap());
            h.insert(header::CONTENT_SECURITY_POLICY,"default-src 'self'; frame-ancestors 'none'; object-src 'none'; base-uri 'none'; style-src 'self' 'unsafe-inline'; form-action 'self'".parse().unwrap());
            h.insert(header::REFERRER_POLICY,"no-referrer".parse().unwrap());
            h.insert(header::X_CONTENT_TYPE_OPTIONS,"nosniff".parse().unwrap());
            res
        })).with_state(app)
}
async fn auth(
    State(app): State<App>,
    req: axum::extract::Request,
    next: axum::middleware::Next,
) -> Response {
    if !authorized(req.headers(), &app.secret) {
        return StatusCode::UNAUTHORIZED.into_response();
    }
    next.run(req).await
}

// UI polling must not wait for the scheduler. Use cached data for display
// only. Admission and server controls always consult the live engine.
fn poll_snapshot<E, T: Clone>(
    engine: &RwLock<E>,
    last: &Mutex<T>,
    read: impl FnOnce(&E) -> T,
) -> T {
    if let Some(guard) = engine.try_read() {
        let current = read(&guard);
        *last.lock() = current.clone();
        current
    } else {
        last.lock().clone()
    }
}

fn adapter_names(engine: &LLMEngine) -> Vec<String> {
    engine
        .econfig
        .lora
        .adapters
        .iter()
        .map(|(name, _)| name.clone())
        .collect()
}

async fn state(State(app): State<App>) -> Reply {
    let executors: Vec<_> = app.db.executors()?.iter().map(|e| e.public()).collect();
    let sessions = app.db.list()?;
    let workspaces = app.db.roots()?;
    let share = app
        .sharing
        .lock()
        .await
        .as_ref()
        .map(|s| json!({"addr":s.addr,"write":s.write}));
    let jobs: HashMap<_, _> = app
        .jobs
        .lock()
        .iter()
        .map(|(k, j)| (k.clone(), j.status.clone()))
        .collect();
    // Management can load or unload adapters while the workspace is open.
    let lora = poll_snapshot(&app.engine, &app.last_adapters, adapter_names);
    Ok(Json(
        json!({"sessions":sessions,"workspaces":workspaces,"executors":executors,"sharing":share,"jobs":jobs,
        "home":dirs::home_dir().unwrap_or_else(|| app.root.clone()).join(""),
        "lora":lora,"desktop":crate::server::desktop_chat_dir().is_some(),
        "q8_0":app.q8_0.filter(|_| app.control.cache_actions()),
        "fp8":app.fp8.as_ref().filter(|_| app.control.fp8_actions()),
        "instance":app.instance,"restored":app.restored,"managed":app.control.available(),"presets":turn::presets(),"limit":app.limit,"chat_port":app.chat_port,"model":app.model,"root":app.root}),
    ))
}
fn default_max_continuous_tool_calls() -> NonZeroU32 {
    NonZeroU32::new(100).unwrap()
}

fn default_compact_percent() -> u8 {
    80
}
fn compact_percent(percent: u8) -> Result<u8> {
    ensure!(
        (50..=95).contains(&percent),
        "Auto-compaction must be between 50% and 95%"
    );
    Ok(percent)
}

#[derive(Deserialize)]
struct Create {
    lora: Option<String>,
    #[serde(default = "default_max_continuous_tool_calls")]
    max_continuous_tool_calls: NonZeroU32,
    #[serde(default = "default_compact_percent")]
    compact_percent: u8,
    #[serde(default)]
    web: bool,
    workspace: Option<PathBuf>,
    system: Option<String>,
    cwd: String,
    executor: String,
    mode: Mode,
    #[serde(default)]
    thinking: bool,
}
// An empty name explicitly restores the base model. Omitting the field in a
// PATCH leaves the session selection untouched.
fn session_adapter(app: &App, name: String) -> Result<Option<String>> {
    if name.is_empty() {
        return Ok(None);
    }
    app.engine
        .try_read()
        .context("Engine busy, retry adapter selection")?
        .econfig
        .lora
        .validate_selection(std::slice::from_ref(&name))?;
    Ok(Some(name))
}

async fn create(State(app): State<App>, Json(c): Json<Create>) -> Reply {
    let compact_percent = compact_percent(c.compact_percent)?;
    let workspace = c.workspace.unwrap_or_else(|| app.root.clone());
    app.db.check_root(&workspace, &app.data)?;
    let cwd = if c.executor == "local" {
        executor::directory(&workspace, &c.cwd)?
            .to_string_lossy()
            .into_owned()
    } else {
        let remote = app.remote(&c.executor)?;
        ensure!(
            remote.write || c.mode == Mode::Read,
            "Choose read-only mode"
        );
        remote
            .execute(
                c.cwd.clone(),
                Call {
                    name: "list_files".into(),
                    args: json!({}),
                },
            )
            .await?;
        c.cwd
    };
    let s = Session {
        workspace,
        system: c.system.unwrap_or_else(|| turn::CODER.into()),
        id: uuid(),
        title: "".into(),
        cwd,
        executor: c.executor,
        mode: c.mode,
        thinking: c.thinking,
        lora: session_adapter(&app, c.lora.unwrap_or_default())?,
        web: c.web,
        compact_percent,
        max_continuous_tool_calls: c.max_continuous_tool_calls,
        updated: now(),
    };
    app.db.save(&s)?;
    Ok(Json(json!(s)))
}
#[derive(Deserialize)]
struct EventQuery {
    #[serde(default)]
    after: i64,
    before: Option<i64>,
}
async fn events(
    State(app): State<App>,
    Param(id): Param<String>,
    Query(q): Query<EventQuery>,
) -> Reply {
    let (events, older, context) = if let Some(before) = q.before {
        ensure!(before >= 0 && q.after == 0, "Invalid history cursor");
        app.db.events_before(&id, before)?
    } else {
        (app.db.events(&id, q.after)?, false, None)
    };
    let more = q.before.is_none() && events.len() == store::EVENT_PAGE;
    let earlier_usage = if q.before == Some(0) && older {
        let first = events[0]["id"].as_i64().context("Missing history cursor")?;
        Some(app.db.prompt_usage_before(&id, first)?)
    } else {
        None
    };
    // Never hold the jobs lock while waiting on inference. Steering can
    // replace the request in between, so match the sequence again below.
    let seq = app
        .jobs
        .lock()
        .get(&id)
        .and_then(|j| j.decode.as_ref())
        .map(|d| d.id);
    let progress = seq.and_then(|id| {
        app.engine
            .try_read()?
            .agent_decode_progress(id, now() as usize)
    });
    let mut jobs = app.jobs.lock();
    let (generated, decode_tps) = jobs
        .get_mut(&id)
        .and_then(|j| j.decode.as_mut())
        .filter(|d| Some(d.id) == seq)
        .zip(progress)
        .map(|(d, (tokens, ms))| (Some(tokens), d.sample(tokens, ms)))
        .unwrap_or_default();
    let live_context = jobs
        .get_mut(&id)
        .and_then(|j| j.live_context.as_mut())
        .map(|ctx| ctx.snapshot(generated));
    let job = jobs.get(&id);
    let ngram = job
        .and_then(|j| j.decode.as_ref())
        .filter(|d| Some(d.id) == seq)
        .and_then(|d| app.rec.cache_status(d.id, false));
    Ok(Json(json!({
        "events":events, "older":older, "context":context, "more":more, "decode_tps":decode_tps, "ngram":ngram,
        "earlier_usage":earlier_usage, "live_context":live_context,
        "compacting_tokens":job.and_then(|j|j.compacting_tokens),
        "partial":job.map(|j|&j.partial), "status":job.map(|j|&j.status),
        "approval":job.and_then(|j|j.approval.as_ref().map(|p|&p.0))
    })))
}
#[derive(Deserialize)]
struct Update {
    lora: Option<String>,
    max_continuous_tool_calls: Option<NonZeroU32>,
    compact_percent: Option<u8>,
    web: Option<bool>,
    system: Option<String>,
    mode: Option<Mode>,
    title: Option<String>,
    thinking: Option<bool>,
}
async fn update(
    State(app): State<App>,
    Param(id): Param<String>,
    Json(opts): Json<Update>,
) -> Reply {
    let jobs = app.jobs.lock();
    ensure!(!jobs.contains_key(&id), "Session running");
    let _lease = workspaces::reserve(&app.data, &id)?;
    let mut s = app.db.get(&id)?;
    if let Some(name) = opts.lora {
        s.lora = session_adapter(&app, name)?;
    }
    if let Some(web) = opts.web {
        s.web = web;
    }
    if let Some(limit) = opts.max_continuous_tool_calls {
        s.max_continuous_tool_calls = limit;
    }
    if let Some(p) = opts.compact_percent {
        s.compact_percent = compact_percent(p)?;
    }
    if let Some(t) = opts.system {
        s.system = t;
    }
    if let Some(m) = opts.mode {
        if s.executor != "local" && m != Mode::Read {
            ensure!(app.remote(&s.executor)?.write, "Executor is read-only");
        }
        s.mode = m;
    }
    if let Some(t) = opts.thinking {
        s.thinking = t;
    }
    if let Some(title) = opts.title {
        s.title = title.chars().take(120).collect();
    }
    app.db.save(&s)?;
    Ok(Json(json!(s)))
}
async fn remove(State(app): State<App>, Param(id): Param<String>) -> Reply {
    let jobs = app.jobs.lock();
    ensure!(!jobs.contains_key(&id), "Stop the session first");
    let _lease = workspaces::reserve(&app.data, &id)?;
    app.db
        .0
        .lock()
        .execute("DELETE FROM sessions WHERE id=?", [id])?;
    Ok(Json(json!({})))
}
async fn stop(State(app): State<App>, Param(id): Param<String>) -> Reply {
    if let Some(job) = app.jobs.lock().get(&id) {
        job.stop.cancel();
    }
    Ok(Json(json!({})))
}
#[derive(Default, Debug, Clone, Copy, PartialEq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
enum ApprovalScope {
    #[default]
    Once,
    Session,
}
#[derive(Deserialize)]
struct Decision {
    approval: String,
    allow: bool,
    #[serde(default)]
    scope: ApprovalScope,
}
async fn approve(
    State(app): State<App>,
    Param(id): Param<String>,
    Json(d): Json<Decision>,
) -> Reply {
    let mut jobs = app.jobs.lock();
    let job = jobs.get_mut(&id).context("No active session")?;
    ensure!(
        job.approval.as_ref().is_some_and(|p| p.0 == d.approval),
        "Stale approval"
    );
    ensure!(
        d.allow || d.scope == ApprovalScope::Once,
        "Cannot grant a denied action"
    );
    ensure!(!job.stop.is_cancelled(), "Session stopped");
    let (_, tx) = job.approval.take().unwrap();
    tx.send(d)
        .map_err(|_| anyhow::anyhow!("Approval expired"))?;
    Ok(Json(json!({})))
}
impl Workspace {
    fn remote(&self, id: &str) -> Result<remote::Remote> {
        self.db
            .executors()?
            .into_iter()
            .find(|e| e.id == id)
            .context("Executor unavailable. Pair the executor again.")
    }
    async fn invoke(&self, s: &Session, call: Call) -> Result<Outcome> {
        ensure!(!call.writes() || s.mode != Mode::Read, "Read-only session");
        if matches!(call.name.as_str(), "web_search" | "web_fetch") {
            // Always execute on the operator host, even for a paired workspace.
            ensure!(s.web, "Web access is disabled");
            return web::execute(&self.client, &call).await;
        }
        if s.executor == "local" {
            executor::execute_local(&self.gate, &s.workspace, &s.cwd, call, s.mode != Mode::Read)
                .await
        } else {
            self.remote(&s.executor)?.execute(s.cwd.clone(), call).await
        }
    }
}
// Reserve a session during an explicit operator mutation. Release on client
// disconnect as well as success so a queued turn cannot race a branch switch.
struct GitReservation(App, String);
impl Drop for GitReservation {
    fn drop(&mut self) {
        self.0.jobs.lock().remove(&self.1);
    }
}
async fn git(State(app): State<App>, Param(id): Param<String>, Json(args): Json<Value>) -> Reply {
    let call = Call {
        name: "git".into(),
        args,
    };
    let _reservation = if call.writes() {
        ensure!(call.args["confirmed"] == true, "Confirm this Git operation");
        let mut jobs = app.jobs.lock();
        ensure!(!app.control.closing.is_cancelled(), "Server shutting down");
        ensure!(
            !jobs.contains_key(&id),
            "Wait for the current turn to finish"
        );
        jobs.insert(
            id.clone(),
            Job {
                steer: tokio::sync::mpsc::channel(1).0,
                status: "git".into(),
                compacting_tokens: None,
                live_context: None,
                partial: String::new(),
                decode: None,
                stop: CancellationToken::new(),
                approval: None,
            },
        );
        Some(GitReservation(app.clone(), id.clone()))
    } else {
        None
    };
    let _lease = _reservation
        .as_ref()
        .map(|_| workspaces::reserve(&app.data, &id))
        .transpose()?;
    let s = app.db.get(&id)?;
    if s.executor == "local" {
        app.db.check_root(&s.workspace, &app.data)?;
    }
    let result = app.invoke(&s, call.clone()).await?;
    if call.writes() {
        app.db.event(
            &id,
            "git",
            json!({"action":call.args,"output":result.output}),
        )?;
        app.rec.log("git", format!("{} · {}", s.id, call.action()?));
    }
    Ok(Json(json!(result)))
}
