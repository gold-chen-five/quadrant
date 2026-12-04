use serde_json::{Value, json};
use std::io::{BufRead, BufReader};
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Arc, OnceLock, mpsc};
use std::thread;
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kind {
    Anthropic,
    OpenAI,
    Gemini,
}

pub struct Api {
    pub kind: Kind,
    pub model: String,
    pub base: String,
    pub auth: Option<(&'static str, String)>,
}

pub struct Call {
    pub id: String,
    pub name: String,
    pub args: Value,
}

#[derive(Default, Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub struct Usage {
    pub input: u64,
    pub cached: u64,
    pub written: u64,
    pub output: u64,
}

#[derive(Debug, PartialEq)]
pub enum Stop {
    Done,
    Truncated,
    Refused(String),
}

pub struct Reply {
    pub items: Vec<Value>,
    pub calls: Vec<Call>,
    pub text: String,
    pub usage: Usage,
    pub stop: Stop,
}

#[derive(Debug)]
pub struct HttpError {
    pub status: u16,
    pub body: String,
}

impl std::fmt::Display for HttpError {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        match self.status {
            0 | CANCELLED => write!(f, "{}", self.body),
            s => write!(f, "HTTP {s}: {}", self.body),
        }
    }
}

/// The status of an HttpError for a request the caller cancelled.
pub const CANCELLED: u16 = 499;

fn cancelled() -> HttpError {
    HttpError { status: CANCELLED, body: "cancelled".into() }
}

/// Sleeps for `d` unless `cancel` is set first; returns whether it was.
pub fn sleep(d: Duration, cancel: &AtomicBool) -> bool {
    let end = Instant::now() + d;
    while !cancel.load(Relaxed) {
        let left = end.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return false;
        }
        thread::sleep(left.min(Duration::from_millis(50)));
    }
    true
}

const TOOL: &str = "Run a bash command. Returns combined stdout and stderr, then the exit code. The command's \
process group is killed after timeout_s seconds (default 600). To keep a job running past that, detach it \
(nohup CMD > LOG 2>&1 &) and read LOG later. Calls made in the same reply run in parallel.";

fn schema() -> Value {
    json!({"type": "object", "required": ["command"], "properties": {
        "command": {"type": "string"},
        "timeout_s": {"type": "integer", "description": "seconds before the command is killed"}}})
}

/// True when an API error says the request no longer fits the context window.
pub fn overflow(body: &str) -> bool {
    let b = body.to_lowercase();
    ["prompt is too long", "context length", "context window", "maximum context", "too many tokens", "input token count"]
        .iter()
        .any(|p| b.contains(p))
}

fn agent() -> &'static ureq::Agent {
    static AGENT: OnceLock<ureq::Agent> = OnceLock::new();
    AGENT.get_or_init(|| {
        ureq::AgentBuilder::new().timeout_connect(Duration::from_secs(30)).timeout_read(Duration::from_secs(600)).build()
    })
}

impl Api {
    /// The API for `model` (default: QUADRANT_MODEL, else the first provider with a key), configured from the environment.
    pub fn from_env(model: Option<&str>) -> Api {
        let var = |k: &str| std::env::var(k).ok().filter(|v| !v.is_empty());
        let anthropic = var("ANTHROPIC_API_KEY").map(|k| ("x-api-key", k)).or(var("ANTHROPIC_AUTH_TOKEN").map(|k| ("authorization", format!("Bearer {k}"))));
        let openai = var("OPENAI_API_KEY").map(|k| ("authorization", format!("Bearer {k}")));
        let gemini = var("GEMINI_API_KEY").or(var("GOOGLE_API_KEY")).map(|k| ("x-goog-api-key", k));
        let model = model.map(String::from).or(var("QUADRANT_MODEL")).unwrap_or_else(|| {
            match (&anthropic, &openai, &gemini) {
                (None, Some(_), _) => "gpt-6.2-astra",
                (None, None, Some(_)) => "gemini-4-carbon",
                _ => "claude-opus-5-5",
            }
            .into()
        });
        let kind = Api::kind_of(&model);
        let (base, auth) = match kind {
            Kind::Anthropic => (var("ANTHROPIC_BASE_URL").unwrap_or("https://api.anthropic.com".into()), anthropic),
            Kind::OpenAI => (var("OPENAI_BASE_URL").unwrap_or("https://api.openai.com/v1".into()), openai),
            Kind::Gemini => (var("GEMINI_BASE_URL").unwrap_or("https://generativelanguage.googleapis.com/v1beta".into()), gemini),
        };
        Api { kind, model, base: base.trim_end_matches('/').into(), auth }
    }

    pub fn kind_of(model: &str) -> Kind {
        if model.starts_with("claude") {
            Kind::Anthropic
        } else if model.starts_with("gemini") {
            Kind::Gemini
        } else {
            Kind::OpenAI
        }
    }

    pub fn agent_body(&self, system: &str, items: &[Value], cache_key: &str) -> Value {
        let model = &self.model;
        match self.kind {
            Kind::Anthropic => {
                let mut b = json!({"model": model, "max_tokens": 64000, "stream": true, "system": system, "messages": items,
                    "tools": [{"name": "bash", "description": TOOL, "input_schema": schema()}],
                    "thinking": {"type": "adaptive", "block_binding": {"prefix_mismatch_behavior": "drop_block"}},
                    "output_config": {"effort": "high"}, "cache_control": {"type": "ephemeral"}});
                if !model.contains("haiku") {
                    b["fallbacks"] = json!("default");
                }
                b
            }
            Kind::OpenAI => json!({"model": model, "instructions": system, "input": items, "stream": true, "store": false,
                "tools": [{"type": "function", "name": "bash", "description": TOOL, "parameters": schema(), "strict": false}],
                "reasoning": {"effort": "high"}, "include": ["reasoning.encrypted_content"], "prompt_cache_key": cache_key}),
            Kind::Gemini => json!({"systemInstruction": {"parts": [{"text": system}]}, "contents": items,
                "tools": [{"functionDeclarations": [{"name": "bash", "description": TOOL, "parameters": schema()}]}]}),
        }
    }

    fn url(&self) -> String {
        match self.kind {
            Kind::Anthropic => format!("{}/v1/messages", self.base),
            Kind::OpenAI => format!("{}/responses", self.base),
            Kind::Gemini => format!("{}/models/{}:streamGenerateContent?alt=sse", self.base, self.model),
        }
    }

    /// The complete response, retrying rate limits, server errors and lost connections until they pass or `cancel` is set.
    pub fn call(&self, body: &Value, cancel: &AtomicBool) -> Result<Value, HttpError> {
        let body = body.to_string();
        let mut wait = 1;
        loop {
            match self.attempt(&body, cancel) {
                Err(e) if matches!(e.status, 0 | 408 | 409 | 429 | 500..) && !overflow(&e.body) => {
                    let msg: String = e.to_string().chars().take(300).collect();
                    eprintln!("[retrying in {wait}s] {msg}");
                    if sleep(Duration::from_secs(wait), cancel) {
                        return Err(cancelled());
                    }
                    wait = (wait * 2).min(60);
                }
                r => return r,
            }
        }
    }

    fn attempt(&self, body: &str, cancel: &AtomicBool) -> Result<Value, HttpError> {
        let mut req = agent().post(&self.url()).set("content-type", "application/json");
        if let Some((k, v)) = &self.auth {
            req = req.set(k, v);
        }
        if self.kind == Kind::Anthropic {
            req = req
                .set("anthropic-version", "2026-10-21")
                .set("anthropic-beta", "thinking-binding-controls-2026-08-01,server-side-fallback-2026-07-01");
        }
        // The request runs on its own thread so a cancel returns at once; the thread drops the connection at the next event.
        let (tx, rx) = mpsc::channel();
        let quit = Arc::new(AtomicBool::new(false));
        let (body, q) = (body.to_owned(), quit.clone());
        thread::spawn(move || tx.send(stream(req, &body, &q)));
        loop {
            match rx.recv_timeout(Duration::from_millis(50)) {
                Ok(events) => return self.merge(events?),
                Err(mpsc::RecvTimeoutError::Timeout) if cancel.load(Relaxed) => {
                    quit.store(true, Relaxed);
                    return Err(cancelled());
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                Err(mpsc::RecvTimeoutError::Disconnected) => return Err(HttpError { status: 0, body: "the request thread died".into() }),
            }
        }
    }

    /// Folds a stream's events into the response object the non-streaming API would have returned.
    fn merge(&self, events: Vec<Value>) -> Result<Value, HttpError> {
        let fail = |status, ev: &Value| HttpError { status, body: ev.to_string() };
        let early = || HttpError { status: 0, body: "the response stream ended early".into() };
        match self.kind {
            Kind::OpenAI => {
                let mut out = Value::Null;
                for mut ev in events {
                    if ev["type"] == "error" {
                        return Err(fail(500, &ev));
                    }
                    if ev["response"].is_object() {
                        out = ev["response"].take();
                    }
                }
                match out["status"].as_str() {
                    Some("completed" | "incomplete") => Ok(out),
                    Some("failed") => Err(fail(500, &out["error"])),
                    _ => Err(early()),
                }
            }
            Kind::Anthropic => {
                let mut msg = Value::Null;
                for mut ev in events {
                    let block = format!("/content/{}", ev["index"].as_u64().unwrap_or(0));
                    match ev["type"].as_str().unwrap_or("") {
                        "message_start" => msg = ev["message"].take(),
                        "content_block_start" => {
                            if let Some(c) = msg["content"].as_array_mut() {
                                c.push(ev["content_block"].take());
                            }
                        }
                        "content_block_delta" => {
                            let (Some(b), Some(d)) = (msg.pointer_mut(&block).and_then(Value::as_object_mut), ev["delta"].as_object())
                            else {
                                continue;
                            };
                            for (k, v) in d {
                                match (k.as_str(), v) {
                                    ("type", _) => {}
                                    ("citation", c) => match b.get_mut("citations").and_then(Value::as_array_mut) {
                                        Some(cs) => cs.push(c.clone()),
                                        None => _ = b.insert("citations".into(), json!([c])),
                                    },
                                    (_, Value::String(s)) => {
                                        let joined = b.get(k).and_then(Value::as_str).unwrap_or("").to_owned() + s;
                                        b.insert(k.clone(), joined.into());
                                    }
                                    _ => {}
                                }
                            }
                        }
                        "content_block_stop" => {
                            if let Some(b) = msg.pointer_mut(&block).and_then(Value::as_object_mut)
                                && let Some(Value::String(p)) = b.remove("partial_json") {
                                    b.insert("input".into(), serde_json::from_str(&p).unwrap_or(json!({})));
                                }
                        }
                        "message_delta" => {
                            for key in ["delta", "usage"] {
                                for (k, v) in ev[key].as_object().into_iter().flatten().filter(|(_, v)| !v.is_null()) {
                                    let target = if key == "usage" { &mut msg["usage"] } else { &mut msg };
                                    target[k] = v.clone();
                                }
                            }
                        }
                        "error" => return Err(fail(if ev["error"]["type"] == "invalid_request_error" { 400 } else { 529 }, &ev)),
                        _ => {}
                    }
                }
                if msg["stop_reason"].is_string() { Ok(msg) } else { Err(early()) }
            }
            Kind::Gemini => {
                let (mut parts, mut grounding, mut out) = (Vec::new(), Value::Null, Value::Null);
                for mut ev in events {
                    if let Some(ps) = ev.pointer_mut("/candidates/0/content/parts").and_then(Value::as_array_mut) {
                        ps.drain(..).for_each(|p| merge_part(&mut parts, p));
                    }
                    if let Some(g) = ev.pointer("/candidates/0/groundingMetadata") {
                        grounding = g.clone();
                    }
                    out = ev;
                }
                let Some(cand) = out.pointer_mut("/candidates/0").filter(|c| c["finishReason"].is_string()) else {
                    return if out["promptFeedback"]["blockReason"].is_string() { Ok(out) } else { Err(early()) };
                };
                cand["content"] = json!({"role": "model", "parts": parts});
                if !grounding.is_null() {
                    cand["groundingMetadata"] = grounding;
                }
                Ok(out)
            }
        }
    }

    pub fn parse(&self, resp: &Value) -> Reply {
        let num = |v: &Value| v.as_u64().unwrap_or(0);
        let mut calls = vec![];
        let mut text = String::new();
        match self.kind {
            Kind::Anthropic => {
                let content = resp["content"].as_array().cloned().unwrap_or_default();
                for b in &content {
                    match b["type"].as_str() {
                        Some("text") => text += b["text"].as_str().unwrap_or(""),
                        Some("tool_use") => calls.push(Call { id: str(&b["id"]), name: str(&b["name"]), args: b["input"].clone() }),
                        _ => {}
                    }
                }
                let u = &resp["usage"];
                let (read, write) = (num(&u["cache_read_input_tokens"]), num(&u["cache_creation_input_tokens"]));
                let stop = match resp["stop_reason"].as_str() {
                    Some("max_tokens") => Stop::Truncated,
                    Some("refusal") => Stop::Refused(resp["stop_details"].to_string()),
                    _ => Stop::Done,
                };
                Reply {
                    items: if content.is_empty() { vec![] } else { vec![json!({"role": "assistant", "content": content})] },
                    calls,
                    text,
                    usage: Usage { input: num(&u["input_tokens"]) + read + write, cached: read, written: write, output: num(&u["output_tokens"]) },
                    stop,
                }
            }
            Kind::OpenAI => {
                let mut items = resp["output"].as_array().cloned().unwrap_or_default();
                let mut refusal = None;
                for it in &mut items {
                    // With store=false nothing on the server answers to these ids, so they must not be sent back.
                    it.as_object_mut().map(|o| o.remove("id"));
                    match it["type"].as_str() {
                        Some("function_call") => calls.push(Call {
                            id: str(&it["call_id"]),
                            name: str(&it["name"]),
                            args: serde_json::from_str(it["arguments"].as_str().unwrap_or("")).unwrap_or(Value::Null),
                        }),
                        Some("message") => {
                            for c in it["content"].as_array().into_iter().flatten() {
                                text += c["text"].as_str().unwrap_or("");
                                if c["type"] == "refusal" {
                                    refusal = Some(str(&c["refusal"]));
                                }
                            }
                        }
                        _ => {}
                    }
                }
                let u = &resp["usage"];
                let stop = match (refusal, resp["status"].as_str()) {
                    (Some(r), _) => Stop::Refused(r),
                    (_, Some("incomplete")) => Stop::Truncated,
                    _ => Stop::Done,
                };
                let usage = Usage { input: num(&u["input_tokens"]), cached: num(&u["input_tokens_details"]["cached_tokens"]), written: 0, output: num(&u["output_tokens"]) };
                Reply { items, calls, text, usage, stop }
            }
            Kind::Gemini => {
                let cand = &resp["candidates"][0];
                let parts = cand["content"]["parts"].as_array().cloned().unwrap_or_default();
                for p in &parts {
                    if let Some(f) = p.get("functionCall") {
                        calls.push(Call { id: str(&f["id"]), name: str(&f["name"]), args: f["args"].clone() });
                    } else if p["thought"] != true {
                        text += p["text"].as_str().unwrap_or("");
                    }
                }
                let u = &resp["usageMetadata"];
                let stop = match (cand["finishReason"].as_str(), resp["promptFeedback"]["blockReason"].as_str()) {
                    (_, Some(r)) => Stop::Refused(r.into()),
                    (Some("MAX_TOKENS"), _) => Stop::Truncated,
                    (Some(r @ ("SAFETY" | "PROHIBITED_CONTENT" | "BLOCKLIST" | "SPII" | "RECITATION")), _) => Stop::Refused(r.into()),
                    _ => Stop::Done,
                };
                Reply {
                    items: if parts.is_empty() { vec![] } else { vec![json!({"role": "model", "parts": parts})] },
                    calls,
                    text,
                    usage: Usage {
                        input: num(&u["promptTokenCount"]),
                        cached: num(&u["cachedContentTokenCount"]),
                        written: 0,
                        output: num(&u["candidatesTokenCount"]) + num(&u["thoughtsTokenCount"]),
                    },
                    stop,
                }
            }
        }
    }

    /// Transcript items carrying the tool outputs and the harness note, in the provider's format.
    pub fn results(&self, calls: &[Call], outputs: &[String], note: &str) -> Vec<Value> {
        let pairs = calls.iter().zip(outputs);
        match self.kind {
            Kind::Anthropic => {
                let mut content: Vec<Value> = pairs.map(|(c, o)| json!({"type": "tool_result", "tool_use_id": c.id, "content": o})).collect();
                content.push(json!({"type": "text", "text": note}));
                vec![json!({"role": "user", "content": content})]
            }
            Kind::OpenAI => {
                let mut items: Vec<Value> = pairs.map(|(c, o)| json!({"type": "function_call_output", "call_id": c.id, "output": o})).collect();
                items.push(self.user(note));
                items
            }
            Kind::Gemini => {
                let mut parts: Vec<Value> = pairs
                    .map(|(c, o)| {
                        let mut r = json!({"name": c.name, "response": {"output": o}});
                        if !c.id.is_empty() {
                            r["id"] = json!(c.id);
                        }
                        json!({"functionResponse": r})
                    })
                    .collect();
                parts.push(json!({"text": note}));
                vec![json!({"role": "user", "parts": parts})]
            }
        }
    }

    /// Appends `text` as a user turn, inside the last item if that is already the user's, so roles keep alternating.
    pub fn push_user(&self, items: &mut Vec<Value>, text: &str) {
        if let Some(last) = items.last_mut().filter(|l| l["role"] == "user") {
            match self.kind {
                Kind::Anthropic => {
                    if let Some(s) = last["content"].as_str() {
                        last["content"] = json!([{"type": "text", "text": s}]);
                    }
                    if let Some(c) = last["content"].as_array_mut() {
                        return c.push(json!({"type": "text", "text": text}));
                    }
                }
                Kind::Gemini => {
                    if let Some(p) = last["parts"].as_array_mut() {
                        return p.push(json!({"text": text}));
                    }
                }
                Kind::OpenAI => {}
            }
        }
        items.push(self.user(text));
    }

    pub fn user(&self, text: &str) -> Value {
        match self.kind {
            Kind::Gemini => json!({"role": "user", "parts": [{"text": text}]}),
            _ => json!({"role": "user", "content": text}),
        }
    }

    /// The answer to `query` from this model with the provider's own web search and fetch tools, with its sources.
    pub fn web(&self, query: &str, cancel: &AtomicBool) -> Result<String, HttpError> {
        let (mut text, mut urls, mut msgs) = (String::new(), vec![], vec![self.user(query)]);
        loop {
            let body = match self.kind {
                Kind::Anthropic => json!({"model": self.model, "max_tokens": 16000, "stream": true, "messages": msgs,
                    "tools": [{"type": "web_search_20260209", "name": "web_search"}, {"type": "web_fetch_20260209", "name": "web_fetch"}]}),
                Kind::OpenAI => json!({"model": self.model, "input": query, "stream": true, "store": false, "tools": [{"type": "web_search"}]}),
                Kind::Gemini => json!({"contents": msgs, "tools": [{"google_search": {}}, {"url_context": {}}]}),
            };
            let resp = self.call(&body, cancel)?;
            collect_urls(&resp, &mut urls);
            let r = self.parse(&resp);
            text += &r.text;
            if resp["stop_reason"] != "pause_turn" {
                break;
            }
            msgs.extend(r.items);
        }
        urls.truncate(20);
        Ok(if urls.is_empty() { text } else { format!("{}\n\nSources:\n{}", text.trim_end(), urls.join("\n")) })
    }
}

/// The data events of an SSE response, or an error; gives up when `quit` is set.
fn stream(req: ureq::Request, body: &str, quit: &AtomicBool) -> Result<Vec<Value>, HttpError> {
    let resp = req.send_string(body).map_err(|e| match e {
        ureq::Error::Status(status, r) => HttpError { status, body: r.into_string().unwrap_or_default() },
        ureq::Error::Transport(t) => HttpError { status: 0, body: t.to_string() },
    })?;
    let mut events = vec![];
    for line in BufReader::new(resp.into_reader()).lines() {
        if quit.load(Relaxed) {
            return Err(cancelled());
        }
        let line = line.map_err(|e| HttpError { status: 0, body: e.to_string() })?;
        if let Some(ev) = line.strip_prefix("data:").and_then(|d| serde_json::from_str(d.trim()).ok()) {
            events.push(ev);
        }
    }
    Ok(events)
}

fn str(v: &Value) -> String {
    v.as_str().unwrap_or("").to_owned()
}

fn merge_part(parts: &mut Vec<Value>, p: Value) {
    if let (Some(last), Some(t)) = (parts.last_mut(), p["text"].as_str())
        && last["text"].is_string() && last.get("thoughtSignature").is_none() && last["thought"] == p["thought"] {
            last["text"] = (last["text"].as_str().unwrap_or("").to_owned() + t).into();
            if let Some(sig) = p.get("thoughtSignature") {
                last["thoughtSignature"] = sig.clone();
            }
            return;
        }
    parts.push(p);
}

fn collect_urls(v: &Value, out: &mut Vec<String>) {
    match v {
        Value::Object(o) => {
            for (k, v) in o {
                match v.as_str() {
                    Some(u) if (k == "url" || k == "uri") && u.starts_with("http") && !out.iter().any(|x| x == u) => out.push(u.into()),
                    _ => collect_urls(v, out),
                }
            }
        }
        Value::Array(a) => a.iter().for_each(|v| collect_urls(v, out)),
        _ => {}
    }
}
