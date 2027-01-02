use xinfer::utils::config::EngineConfig;

pub fn integration_enabled() -> bool {
    std::env::var("XINFER_INTEGRATION_TEST")
        .map(|v| v == "1")
        .unwrap_or(false)
}

pub fn build_econfig() -> EngineConfig {
    let device_id: usize = std::env::var("XINFER_TEST_DEVICE")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let local = std::env::var("XINFER_TEST_MODEL_DIR").ok();
    EngineConfig::new(
        local.is_none().then(|| "Qwen/Qwen3-0.6B".to_string()),
        local,
        None,                  // weight_file
        None,                  // hf_token
        None,                  // hf_token_path
        None,                  // enforce_parser
        Some(1),               // max_num_seqs — minimal
        None,                  // config_model_len
        Some(2048),            // max_model_len — small
        Some(8),               // max_tokens
        None,                  // isq
        Some(1),               // num_shards
        Some(vec![device_id]), // device_ids
        None,                  // generation_cfg
        Some(0),               // seed
        false,                 // disable_prefix_cache
        None,                  // prefix_cache_max_tokens
        None,                  // kvcache_dtype
        Some(false),           // server_mode — drive engine directly
        None,                  // cpu_mem_fold
        None,                  // kv_fraction
        None,                  // mamba_fraction
        None,                  // pd_config
        None,                  // mcp_command
        None,                  // mcp_config
        None,                  // mcp_args
        None,                  // tool_prompt_template
        None,                  // pd_server_prefix_cache_ratio
        None,                  // pd_client_prefix_cache_ratio
        None,                  // yarn_scaling_factor
        true,                  // disable_reasoning — deterministic prompt
        false,                 // disable_cuda_graph
        None,                  // prefill_chunk_size — default
        1,                     // num_nodes
        0,                     // node_rank
        None,                  // master_addr
        29500,                 // master_port
        false,                 // enable_tool_grammar
        None,                  // num_speculative_tokens
        None,                  // draft_model
        xinfer::utils::config::LoraConfig::default(), // lora
        None,                  // qos_profile_persist
    )
}
