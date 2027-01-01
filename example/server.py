import argparse
import multiprocessing as mp
import os
import signal
import socket
import sys
import time
from ipaddress import IPv4Address
from xinfer import Engine, EngineConfig, GenerationConfig, PdConfig, PdMethod, PdRole

def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Run Chat Server")
    parser.add_argument("--host", help="API bind address (default 0.0.0.0 in all server modes)")
    parser.add_argument(
        "--port",
        "--p",
        dest="port",
        type=int,
        default=None,
        help="server port (alias: --p)",
    )
    parser.add_argument("--m", help="Hugging Face model ID, local directory or GGUF file", type=str, default=None)
    parser.add_argument("--w", help="safetensor weight path", type=str, default=None)
    parser.add_argument("--f", help="GGUF filename, subfolder or quantization under --m, or a local GGUF path")
    parser.add_argument("--ngram", help="DeepSeek Engram GGUF filename, local path or checkpoint directory")
    parser.add_argument("--ngram-cache-mib", type=int, help="Engram host MiB (default 20%% of available RAM, -1 preloads all, 0 disables caching)")
    parser.add_argument("--mmproj", help="Vision projector GGUF filename or path, or none to skip")
    parser.add_argument("--refresh-gguf", action="store_true", help="Refresh the cached GGUF file listing")
    parser.add_argument("--dtype", choices=["f16", "bf16", "f32"], default="bf16")
    parser.add_argument("--max-num-seqs", type=int, default=2)
    parser.add_argument("--max-model-len", type=int, default=None)
    parser.add_argument("--max-tokens", type=int, default=32768)
    parser.add_argument("--d", type=str, default="0")
    parser.add_argument("--isq", type=str, default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--frequency-penalty", type=float, default=None)
    parser.add_argument("--presence-penalty", type=float, default=None)
    parser.add_argument("--disable-prefix-cache", action="store_true")
    parser.add_argument("--prefix-cache-max-tokens", type=int, default=None)
    parser.add_argument("--kvcache-dtype", type=str, default=None, help="KV cache quantization: fp8, turbo8, turbo4, turbo3")
    parser.add_argument("--cpu-mem-fold", type=float, default=None)
    parser.add_argument("--kv-fraction", type=float, default=None)
    parser.add_argument("--pd-server", action="store_true")
    parser.add_argument("--pd-client", action="store_true")
    parser.add_argument("--pd-url", help="Url like `192.168.1.100:8888` \
        used for TCP/IP communication between PD server and client", type=str, default=None)
    parser.add_argument("--ui-server", action="store_true", help="Start Chat UI on API port + 1")
    parser.add_argument("--agent", action="store_true", help="Start Chat UI and the agent workspace on API port + 2")
    parser.add_argument("--agent-bind", type=IPv4Address, help="Workspace IPv4 address (default 0.0.0.0)")
    parser.add_argument("--agent-root", help="Initial project directory (default current directory)")
    parser.add_argument("--agent-data", help="Workspace data directory outside the project")
    parser.add_argument("--mcp_config", type=str, default=None)
    parser.add_argument("--mcp_command", type=str, default=None)
    parser.add_argument("--mcp_args", type=str, default=None)
    parser.add_argument("--enforce-parser", type=str, default=None)
    parser.add_argument("--pd-server-prefix-cache-ratio", type=float, default=None)
    parser.add_argument("--pd-client-prefix-cache-ratio", type=float, default=None)
    parser.add_argument("--disable-reasoning", action="store_true")
    parser.add_argument("--disable-cuda-graph", action="store_true")
    parser.add_argument("--prefill-chunk-size", type=int, default=8192)
    parser.add_argument(
        "--num-speculative-tokens",
        type=int,
        default=None,
        help="speculative draft tokens per decode step (built-in MTP when draft model is unset)",
    )
    parser.add_argument(
        "--draft-model",
        type=str,
        default=None,
        help="DFlash/DFlash2 model ID or path, or a DSpark GGUF filename or path",
    )

    parser.add_argument(
        "--lora", action="append", metavar="NAME=SOURCE",
        help="Register a PEFT adapter directory or Hugging Face ID. Repeat for multiple adapters.",
    )
    parser.add_argument("--lora-max-tenants", type=int, help="Maximum resident adapters (default 16)")
    parser.add_argument("--lora-max-bytes", type=int, help="Adapter weight budget per rank (default 256 MiB)")
    parser.add_argument("--lora-admin-dir", help="Enable idle-time management with XINFER_LORA_ADMIN_TOKEN and an in-process runner")
    parser.add_argument("--lora-allow-base-fallback", action="store_true",
                        help="Use the base model if any selected adapter is unknown")

    args = parser.parse_args(argv)
    if args.ngram_cache_mib is not None and args.ngram_cache_mib < -1:
        parser.error("--ngram-cache-mib must be -1 or nonnegative")
    adapters = {}
    for spec in args.lora or ():
        name, _, source = spec.partition("=")
        if not name or name.strip() != name or ":" in name or "+" in name or not source.strip():
            parser.error("--lora expects NAME=SOURCE with a nonempty name without ':' or '+'")
        if name in adapters:
            parser.error(f"duplicate LoRA adapter name: {name}")
        adapters[name] = source
    args.lora = adapters
    if any(limit is not None and limit < 0 for limit in (args.lora_max_tenants, args.lora_max_bytes)):
        parser.error("LoRA limits must be nonnegative")
    if args.pd_server and (args.ui_server or args.agent):
        parser.error("--pd-server cannot be combined with --ui-server or --agent")
    if not args.agent and any(v is not None for v in (args.agent_bind, args.agent_root, args.agent_data)):
        parser.error("--agent-bind, --agent-root and --agent-data require --agent")
    if args.agent and args.port is not None and not 1 <= args.port <= 65533:
        parser.error("--agent requires an API port between 1 and 65533")
    if args.enforce_parser is not None:
        enforce_parser = args.enforce_parser.strip()
        if enforce_parser == "":
            args.enforce_parser = None
        else:
            valid_parsers = {
                "passthrough",
                "json",
                "mistral",
                "qwen",
                "qwen_coder",
                "pythonic",
                "llama",
                "deepseek",
                "glm45_moe",
                "glm47_moe",
                "step3",
                "kimik2",
                "minimax_m2",
            }
            if enforce_parser not in valid_parsers:
                valid_list = ", ".join(sorted(valid_parsers))
                raise ValueError(
                    f"Invalid --enforce-parser '{enforce_parser}'. Valid parsers: {valid_list}"
                )
            args.enforce_parser = enforce_parser
    return args

def run_server(args, control=None, offload=None):
    for key, value in offload or ():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value
    if control is not None:
        from xinfer.xinfer import _AgentSupervisor
        with control:
            _AgentSupervisor.connect(control.fileno())

    # Build and run the engine in a child process so the parent can handle Ctrl+C.
    max_num_seqs = 1 if sys.platform == "darwin" else args.max_num_seqs

    generation_cfg = None
    if (args.temperature != None and (args.top_p != None or args.top_k != None)) or args.frequency_penalty != None or args.presence_penalty != None:
         generation_cfg = GenerationConfig(args.temperature, args.top_p, args.top_k, args.frequency_penalty, args.presence_penalty)

    assert args.m or args.w or args.f, "Must provide model_id or weight_path or weight_file!"
    if args.max_model_len != None:
        args.max_tokens = args.max_model_len if args.max_tokens > args.max_model_len else args.max_tokens
        
    assert args.max_model_len == None or args.kv_fraction == None, "You provided both max_model_len and kv_fraction!"

    pd_config = None
    if args.pd_server or args.pd_client:
        pd_role = PdRole.Server if args.pd_server else PdRole.Client
        # RemoteTcp for http:// or tcp:// URLs, LocalIpc for file:// or None
        if args.pd_url and (args.pd_url.startswith("tcp:") or args.pd_url.startswith("http:")):
            pd_method = PdMethod.RemoteTcp
        else:
            pd_method = PdMethod.LocalIpc
        pd_config = PdConfig(role=pd_role, method=pd_method, url=args.pd_url)

    cfg = EngineConfig(
        model_id=args.m,
        weight_path=args.w,
        weight_file=args.f,
        enforce_parser=args.enforce_parser,
        max_num_seqs=max_num_seqs,
        max_model_len=args.max_model_len,
        max_tokens=args.max_tokens,
        isq=args.isq,
        device_ids=[int(d) for d in args.d.split(",")],
        generation_cfg=generation_cfg,
        disable_prefix_cache=args.disable_prefix_cache,
        prefix_cache_max_tokens=args.prefix_cache_max_tokens,
        kvcache_dtype=args.kvcache_dtype,
        server_mode=True,
        cpu_mem_fold=args.cpu_mem_fold,
        kv_fraction=args.kv_fraction,
        pd_config=pd_config,
        mcp_config=args.mcp_config,
        mcp_command=args.mcp_command,
        mcp_args=args.mcp_args,
        pd_server_prefix_cache_ratio=args.pd_server_prefix_cache_ratio,
        pd_client_prefix_cache_ratio=args.pd_client_prefix_cache_ratio,
        disable_reasoning=args.disable_reasoning,
        disable_cuda_graph=args.disable_cuda_graph,
        prefill_chunk_size=args.prefill_chunk_size,
        num_speculative_tokens=args.num_speculative_tokens,
        draft_model=args.draft_model,
        lora=args.lora,
        lora_max_tenants=args.lora_max_tenants,
        lora_max_bytes=args.lora_max_bytes,
        lora_admin_dir=args.lora_admin_dir,
        lora_allow_base_fallback=args.lora_allow_base_fallback,
    )

    if args.ngram_cache_mib is not None:
        os.environ["XINFER_V4_NGRAM_CACHE_MIB"] = str(args.ngram_cache_mib)

    # The Rust selector reads the terminal directly, even when multiprocessing
    # replaces sys.stdin. Resolve after connecting the supervisor for restart replay.
    try:
        cfg._prepare_server_model(
            ngram=args.ngram, mmproj=args.mmproj, refresh_gguf=args.refresh_gguf, agent=args.agent,
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from None

    engine = Engine(cfg, args.dtype)

    port = args.port if args.port is not None else (7000 if args.pd_server else 8000)
    engine.start_server(
        port, args.ui_server, host=args.host, agent=args.agent,
        agent_bind=str(args.agent_bind) if args.agent_bind is not None else None,
        agent_root=args.agent_root, agent_data=args.agent_data,
    )


def _run_worker(args, control=None, offload=None):
    ctx = mp.get_context("spawn")
    server_proc = ctx.Process(target=run_server, args=(args, control, offload))
    server_proc.start()
    if control is not None:
        control.close()

    def _shutdown(signum, frame):
        if server_proc.is_alive():
            try:
                os.kill(server_proc.pid, signal.SIGINT)
            except OSError:
                pass
            server_proc.join(timeout=2.0)
            if server_proc.is_alive():
                server_proc.terminate()
        sys.exit(0)

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    try:
        while server_proc.is_alive():
            server_proc.join(timeout=0.5)
    except KeyboardInterrupt:
        _shutdown(signal.SIGINT, None)

    return server_proc.exitcode or 0


def main():
    args = parse_args()
    if not args.agent or os.name != "posix":
        sys.exit(_run_worker(args))

    # Keep multiprocessing's spawn and signal handling. The native supervisor
    # owns the private login, model arguments and one-shot rollback policy.
    from xinfer.xinfer import _AgentSupervisor
    supervisor = _AgentSupervisor(sys.argv[1:])
    while True:
        parent, child = socket.socketpair()
        with parent, child:
            supervisor.login(parent.fileno())
            status = _run_worker(args, child, supervisor.offload_env())
            argv = supervisor.next_args(parent.fileno())
        if argv is None:
            sys.exit(status)
        args = parse_args(argv)
        time.sleep(2)  # Allow GPU runners to release resources before reloading.


if __name__ == "__main__":
    main()
