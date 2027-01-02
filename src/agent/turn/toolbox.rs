//! Model interface adapted from OpenCode v1.3.15. The transcript retains the
//! advertised names and arguments. The executor and permission UI receive the
//! equivalent native Call so there is only one authorization path.
use super::*;

pub(super) fn definitions(write: bool, local: bool, web: bool) -> Vec<Value> {
    let mut tools = executor::tools(write, local, web);
    if !local {
        return tools;
    }
    let path = json!({"type":"string","description": if write {
        "Absolute or relative file path, including ../ for a sibling project"
    } else {
        "File path relative to the working directory, or an absolute path inside it"
    }});
    for tool in &mut tools {
        let f = &mut tool["function"];
        let (name, description, fields, required) = match f["name"].as_str() {
            Some("read_file") => ("read", "Read numbered lines of a text file, or list a directory. Get a complete section in one call. For large files locate the section with grep first. Line numbers are display labels.",
                json!({"filePath":path,
                    "offset":{"type":"integer","minimum":1,"description":"First line, starting at 1"},
                    "limit":{"type":"integer","minimum":1,"maximum":2000,"description":"Lines to return, default 2000. Output is limited to 50 KiB."}}),
                json!(["filePath"])),
            Some("search") => ("grep", "Search file contents recursively using a regular expression. Returns file paths, line numbers and matching lines. Use glob for file names.",
                json!({"pattern":{"type":"string","description":"Rust regular expression"},
                    "path":{"type":"string","description":"File or directory to search. Defaults to the working directory"},
                    "include":{"type":"string","description":"Optional filename filter, e.g. *.rs or **/*.ts"},
                    "context":{"type":"integer","minimum":0,"maximum":12,"description":"Lines around each match (0-12, default 0)"}}),
                json!(["pattern"])),
            Some("write_file") => ("write", "Create a file with the complete content. Replaces an existing file, so read existing content first and prefer edit for modifications.",
                json!({"filePath":path,"content":{"type":"string","description":"Complete new file text"}}),json!(["filePath","content"])),
            Some("edit_file") => ("edit", "Replace exact text in one file. Preserve indentation, omit display line numbers. Provide enough context for a unique match or set replaceAll for an intentional global replacement. Returns a diff.",
                json!({"filePath":path,"oldString":{"type":"string","description":"Nonempty original substring"},"newString":{"type":"string","description":"Replacement substring"},"replaceAll":{"type":"boolean","description":"Replace every occurrence, default false"}}),
                json!(["filePath","oldString","newString"])),
            Some("run") => ("bash", "Execute a foreground Bash command for builds, tests, Git and shell operations. Each invocation starts in the working directory. Prefer dedicated file tools. Combine dependent commands with &&. Use start_process for a persistent server.",
                json!({"command":{"type":"string","description":"Shell command"},
                    "description":{"type":"string","description":"Explain the purpose of this command in a short phrase"},
                    "workdir":{"type":"string","description":"Optional absolute or relative working directory"},
                    "timeout":{"type":"integer","minimum":1,"maximum":600000,"description":"Timeout in milliseconds, default 120000"}}),
                json!(["command","description"])),
            _ => continue,
        };
        *f = json!({"name":name,"description":description,"parameters":{
            "type":"object","additionalProperties":false,"required":required,"properties":fields}});
    }
    tools.retain(|t| t["function"]["name"] != "list_files");
    tools.push(json!({"type":"function","function":{
        "name":"todowrite",
        "description":"Maintain a short checklist for a multi-step task. Send the full list on each change. Mark one item in_progress, then complete it as soon as verified. This tool only records state.",
        "parameters":{"type":"object","additionalProperties":false,"required":["todos"],"properties":{
            "todos":{"type":"array","maxItems":32,"items":{"type":"object","additionalProperties":false,
                "required":["content","status"],"properties":{
                    "content":{"type":"string","description":"Specific action or verification"},
                    "status":{"type":"string","enum":["pending","in_progress","completed","cancelled"]},
                    "priority":{"type":"string","enum":["high","medium","low"]}
                }}}
        }}
    }}));
    tools
}

// A numeric XML argument can arrive as 30, "30.0" or 30.0. Accept whole
// numbers without rounding fractional waits, line offsets or timeouts.
fn natural(value: &Value) -> Option<u64> {
    if let Some(raw) = value.as_str() {
        let raw = raw.trim();
        let whole = if let Some((whole, fraction)) = raw.split_once('.') {
            if fraction.is_empty() || !fraction.bytes().all(|b| b == b'0') {
                return None;
            }
            whole
        } else {
            raw
        };
        return whole.parse().ok();
    }
    value.as_u64().or_else(|| {
        let n = value.as_f64()?;
        (n.fract() == 0.0 && (0.0..9_007_199_254_740_992.0).contains(&n)).then_some(n as u64)
    })
}

// ATEM and several other XML encodings send nested arguments as JSON text.
pub(super) fn normalize(field: &mut Value, spec: &Value, key: &str) -> Result<()> {
    if spec["type"] == "string" && matches!(key, "wait_seconds" | "timeout_seconds") {
        let n = natural(field).with_context(|| format!("Expected whole seconds for {key}"))?;
        *field = json!(n.to_string());
        return Ok(());
    }
    if let Some(text) = field.as_str() {
        if spec["type"] != "string" && spec["type"] != "integer" {
            *field = serde_json::from_str(text.trim()).with_context(|| format!("Invalid {key}"))?;
        }
    }
    match spec["type"].as_str() {
        Some("array") => {
            let items = field.as_array_mut().context("Expected a todo list")?;
            ensure!(items.len() <= 32, "At most 32 tasks");
            for item in items {
                normalize(item, &spec["items"], "todo")?;
            }
        }
        Some("object") => {
            let fields = field.as_object_mut().context("Expected a todo object")?;
            for name in spec["required"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(Value::as_str)
            {
                ensure!(fields.contains_key(name), "Missing {name} in todo");
            }
            for (name, value) in fields {
                normalize(value, &spec["properties"][name], name)?;
            }
        }
        Some("integer") => {
            let n = natural(field).with_context(|| format!("Expected an integer for {key}"))?;
            ensure!(
                n >= spec["minimum"].as_u64().unwrap_or(0)
                    && n <= spec["maximum"].as_u64().unwrap_or(u64::MAX),
                "Out of range {key}"
            );
            *field = json!(n);
        }
        Some("boolean") => ensure!(field.is_boolean(), "Expected boolean {key}"),
        Some("string") => {
            ensure!(field.is_string(), "Expected a string for {key}");
            if let Some(opts) = spec["enum"].as_array() {
                ensure!(
                    opts.contains(field),
                    "Invalid {key}, expected one of {opts:?}"
                );
            }
        }
        _ => anyhow::bail!("Unknown field {key}"),
    }
    Ok(())
}

pub(super) fn native(mut call: Call, cwd: &str) -> Call {
    let args = call.args.as_object_mut().expect("validated arguments");
    let (name, renames): (&str, &[(&str, &str)]) = match call.name.as_str() {
        "read" => {
            args.entry("limit").or_insert(json!(2000));
            (
                "read_file",
                &[("filePath", "path"), ("offset", "start_line")],
            )
        }
        "grep" => {
            args.insert("mode".into(), json!("regex"));
            ("search", &[("pattern", "query")])
        }
        "edit" => (
            "edit_file",
            &[
                ("filePath", "path"),
                ("oldString", "old"),
                ("newString", "new"),
            ],
        ),
        "write" => ("write_file", &[("filePath", "path")]),
        "bash" => {
            let ms = args
                .remove("timeout")
                .and_then(|n| n.as_u64())
                .unwrap_or(120000);
            args.insert(
                "timeout_seconds".into(),
                json!(ms.div_ceil(1000).to_string()),
            );
            ("run", &[])
        }
        _ => (call.name.as_str(), &[]),
    };
    for &(from, to) in renames {
        if let Some(value) = args.remove(from) {
            args.insert(to.into(), value);
        }
    }
    for key in ["path", "workdir"] {
        if let Some(path) = args.get_mut(key) {
            if let Some(relative) = path
                .as_str()
                .and_then(|s| Path::new(s).strip_prefix(cwd).ok())
            {
                *path = json!(if relative.as_os_str().is_empty() {
                    "."
                } else {
                    relative.to_str().unwrap()
                });
            }
        }
    }
    call.name = name.to_owned();
    call
}
