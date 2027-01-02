//! Opt-in executor endpoint. A pairing credential contains a bearer secret and
//! the service's ephemeral TLS certificate. Never send it to the model.
use super::*;
use axum_server::tls_rustls::RustlsConfig;
use base64::{engine::general_purpose::URL_SAFE_NO_PAD as B64, Engine};
use tokio_util::sync::CancellationToken;

#[derive(Serialize, Deserialize, Clone)]
pub(super) struct Remote {
    pub id: String,
    pub name: String,
    addr: SocketAddr,
    credential: String,
    pub write: bool,
}
#[derive(Deserialize)]
pub(super) struct Pair {
    name: String,
    addr: SocketAddr,
    token: String,
}
#[derive(Deserialize)]
pub(super) struct Expose {
    enabled: bool,
    addr: Option<SocketAddr>,
    #[serde(default)]
    write: bool,
}

pub(super) struct Sharing {
    pub addr: SocketAddr,
    pub write: bool,
    stop: CancellationToken,
    handle: axum_server::Handle<SocketAddr>,
}
impl Drop for Sharing {
    fn drop(&mut self) {
        self.stop.cancel();
        self.handle.shutdown();
    }
}
#[derive(Clone)]
struct Service {
    root: PathBuf,
    secret: String,
    write: bool,
    stop: CancellationToken,
    gate: Arc<workspaces::Gates>,
}
#[derive(Serialize, Deserialize)]
struct Request {
    cwd: String,
    call: Call,
}
async fn serve(
    State(s): State<Service>,
    req: axum::extract::Request,
    next: axum::middleware::Next,
) -> Response {
    if s.stop.is_cancelled() || !authorized(req.headers(), &s.secret) {
        return StatusCode::UNAUTHORIZED.into_response();
    }
    next.run(req).await
}
async fn dispatch(State(s): State<Service>, Json(req): Json<Request>) -> Reply {
    let _guard = tokio::time::timeout(
        Duration::from_secs(8),
        req.call.workspace_guard(&s.gate, &s.root),
    )
    .await
    .context("Executor busy")?;
    ensure!(!s.stop.is_cancelled(), "Sharing disabled");
    let result = tokio::select! {
        _=s.stop.cancelled()=>return Err(anyhow::anyhow!("Sharing disabled").into()),
        result=executor::execute(&s.root,&req.cwd,req.call,s.write,false)=>result?,
    };
    Ok(Json(json!(result)))
}
async fn capabilities(State(s): State<Service>) -> Json<Value> {
    Json(json!({"version":1,"write":s.write}))
}

pub(super) async fn expose(State(app): State<App>, Json(opts): Json<Expose>) -> Reply {
    let mut state = app.sharing.lock().await;
    if !opts.enabled {
        *state = None;
        app.rec.log("executor", "Sharing disabled".into());
        return Ok(Json(json!({})));
    }
    ensure!(state.is_none(), "Disable the existing listener first");
    let addr = opts.addr.context("Address required")?;
    ensure!(
        !addr.ip().is_unspecified() && !addr.ip().is_multicast() && addr.port() > 0,
        "Choose a specific interface address and port"
    );
    let listener = std::net::TcpListener::bind(addr)?;
    listener.set_nonblocking(true)?;
    let cert = rcgen::generate_simple_self_signed(vec![addr.ip().to_string()])?;
    let der = cert.cert.der().to_vec();
    let config =
        RustlsConfig::from_der(vec![der.clone()], cert.signing_key.serialize_der()).await?;
    // Pairing credentials use the existing 64-character hex format.
    let secret = format!("{}{}", uuid(), uuid());
    let credential = format!("{secret}.{}", B64.encode(der));
    let stop = CancellationToken::new();
    let service = Service {
        root: app.root.clone(),
        write: opts.write,
        stop: stop.clone(),
        secret,
        gate: app.gate.clone(),
    };
    let routes = Router::new()
        .route("/v1/execute", post(dispatch))
        .route("/v1/info", get(capabilities))
        .layer(axum::extract::DefaultBodyLimit::max(512 * 1024))
        .layer(axum::middleware::from_fn_with_state(service.clone(), serve))
        .with_state(service);
    let handle = axum_server::Handle::new();
    let server = axum_server::from_tcp_rustls(listener, config)?.handle(handle.clone());
    *state = Some(Sharing {
        addr,
        write: opts.write,
        stop,
        handle,
    });
    let rec = app.rec.clone();
    tokio::spawn(async move {
        if let Err(e) = server.serve(routes.into_make_service()).await {
            rec.log("error", format!("Executor listener failed: {e}"));
        }
    });
    app.rec.log(
        "executor",
        format!("Sharing enabled on {addr}, write={}", opts.write),
    );
    Ok(Json(json!({"token":credential})))
}

impl Remote {
    pub fn public(&self) -> Value {
        json!({"name":self.name,"id":self.id,"addr":self.addr,"write":self.write})
    }
    fn request(&self, path: &str) -> Result<reqwest::RequestBuilder> {
        let (key, cert) = self
            .credential
            .split_once('.')
            .context("Invalid pairing token")?;
        ensure!(
            key.len() == 64 && key.bytes().all(|v| v.is_ascii_hexdigit()),
            "Invalid credential"
        );
        let client = reqwest::Client::builder()
            .use_rustls_tls()
            .no_proxy()
            .https_only(true)
            .redirect(reqwest::redirect::Policy::none())
            .tls_built_in_root_certs(false)
            .add_root_certificate(reqwest::Certificate::from_der(&B64.decode(cert)?)?)
            .connect_timeout(Duration::from_secs(5))
            .timeout(Duration::from_secs(70))
            .build()?;
        let url = format!("https://{}/v1/{path}", self.addr);
        Ok(if path == "info" {
            client.get(url)
        } else {
            client.post(url)
        }
        .bearer_auth(key))
    }
    pub async fn execute(&self, cwd: String, call: Call) -> Result<Outcome> {
        ensure!(self.write || !call.writes(), "Read-only remote");
        let resp = self
            .request("execute")?
            .json(&Request { cwd, call })
            .send()
            .await?;
        let status = resp.status();
        let mut body = vec![];
        let mut resp = resp;
        while let Some(chunk) = resp.chunk().await? {
            ensure!(
                body.len() + chunk.len() < 2 * 1024 * 1024,
                "Remote result too large"
            );
            body.extend_from_slice(&chunk);
        }
        if !status.is_success() {
            let msg = serde_json::from_slice::<Value>(&body).unwrap_or_default();
            anyhow::bail!(
                "Remote {status}: {}",
                msg["error"].as_str().unwrap_or("Request failed")
            )
        }
        Ok(serde_json::from_slice(&body)?)
    }
}
pub(super) async fn pair(State(app): State<App>, Json(p): Json<Pair>) -> Reply {
    ensure!(
        !p.name.trim().is_empty() && p.name.len() < 80 && p.token.len() < 8192,
        "Invalid executor name or credential"
    );
    let mut remote = Remote {
        id: uuid(),
        name: p.name.trim().into(),
        addr: p.addr,
        credential: p.token,
        write: false,
    };
    let info = remote.request("info")?.send().await?.error_for_status()?;
    ensure!(
        info.content_length().is_some_and(|n| n <= 1024),
        "Invalid executor handshake"
    );
    let info: Value = info.json().await?;
    ensure!(info["version"] == 1, "Unsupported executor");
    remote.write = info["write"] == true;
    app.db.0.lock().execute(
        "INSERT INTO executors VALUES(?,?)",
        rusqlite::params![remote.id, serde_json::to_string(&remote)?],
    )?;
    app.rec.log("executor", format!("Paired {}", remote.addr));
    Ok(Json(remote.public()))
}
pub(super) async fn remove(State(app): State<App>, Param(id): Param<String>) -> Reply {
    app.db
        .0
        .lock()
        .execute("DELETE FROM executors WHERE id=?", [id])?;
    Ok(Json(json!({})))
}
