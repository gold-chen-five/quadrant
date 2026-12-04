use super::*;
use provider::Kind;
use serde_json::json;
use std::io::{BufRead, BufReader, Write};
use std::net::TcpListener;
use std::sync::{Arc, Mutex};

static NO: AtomicBool = AtomicBool::new(false);

fn tmp(name: &str) -> PathBuf {
    let d = env::temp_dir().join(format!("quadrant-test-{}-{name}", std::process::id()));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

/// Serves `replies` (status, SSE body) one per connection, then a non-retryable 418 to any extra request so a test
/// fails instead of retrying forever; returns the base URL and the request bodies received.
fn mock(replies: Vec<(u16, String)>) -> (String, Arc<Mutex<Vec<Value>>>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let seen = Arc::new(Mutex::new(vec![]));
    let log = seen.clone();
    thread::spawn(move || {
        for (status, body) in replies.into_iter().chain(std::iter::repeat((418, "mock: unexpected extra request".into()))) {
            let Ok((mut conn, _)) = listener.accept() else { continue };
            let mut r = BufReader::new(conn.try_clone().unwrap());
            let mut len = 0;
            loop {
                let mut line = String::new();
                if r.read_line(&mut line).unwrap_or(0) == 0 || line.trim().is_empty() {
                    break;
                }
                if let Some(v) = line.to_lowercase().strip_prefix("content-length:") {
                    len = v.trim().parse().unwrap_or(0);
                }
            }
            let mut req = vec![0; len];
            let got = r.read_exact(&mut req).map_err(|e| e.to_string()).and_then(|_| serde_json::from_slice(&req).map_err(|e| e.to_string()));
            log.lock().unwrap().push(got.unwrap_or_else(|e| json!({"mock_error": e})));
            let _ = write!(conn, "HTTP/1.1 {status} X\r\ncontent-type: text/event-stream\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}", body.len());
        }
    });
    (url, seen)
}

fn sse(events: &[Value]) -> String {
    events.iter().map(|e| format!("event: {}\ndata: {e}\n\n", e["type"].as_str().unwrap_or("x"))).collect()
}

fn session(name: &str, kind: Kind, model: &str, base: String) -> Session {
    let d = tmp(name);
    Session::create(&d.join("home"), Api { kind, model: model.into(), base, auth: None }, d).unwrap()
}

fn anthropic_tool_use(cmd: &str) -> String {
    let input = json!({"command": cmd}).to_string();
    let (a, b) = input.split_at(input.len() / 2);
    sse(&[
        json!({"type": "message_start", "message": {"role": "assistant", "content": [], "usage": {"input_tokens": 10, "cache_read_input_tokens": 90, "cache_creation_input_tokens": 5, "output_tokens": 1}}}),
        json!({"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": "", "signature": ""}}),
        json!({"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "sig"}}),
        json!({"type": "content_block_stop", "index": 0}),
        json!({"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}}),
        json!({"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "Let me "}}),
        json!({"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "look."}}),
        json!({"type": "content_block_stop", "index": 1}),
        json!({"type": "content_block_start", "index": 2, "content_block": {"type": "tool_use", "id": "tu_1", "name": "bash", "input": {}}}),
        json!({"type": "content_block_delta", "index": 2, "delta": {"type": "input_json_delta", "partial_json": a}}),
        json!({"type": "content_block_delta", "index": 2, "delta": {"type": "input_json_delta", "partial_json": b}}),
        json!({"type": "content_block_stop", "index": 2}),
        json!({"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 50}}),
        json!({"type": "message_stop"}),
    ])
}

fn anthropic_text(text: &str) -> String {
    sse(&[
        json!({"type": "message_start", "message": {"role": "assistant", "content": [], "usage": {"input_tokens": 3, "output_tokens": 1}}}),
        json!({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
        json!({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text}}),
        json!({"type": "content_block_stop", "index": 0}),
        json!({"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 7}}),
    ])
}

#[test]
fn prompt_is_under_100_words() {
    let words = PROMPT.split_whitespace().count();
    assert!(words < 100, "{words} words");
}

#[test]
fn bash_reports_output_and_exit_code() {
    let d = tmp("bash");
    let out = bash("echo hi; echo err >&2; exit 3", 10, &d.join("o.txt"), &[], &d, &NO);
    assert_eq!(out.lines().take(2).collect::<Vec<_>>(), ["hi", "err"]);
    assert!(out.ends_with("s]") && out.contains("[exit 3, "), "{out}");
    assert!(bash("true", 10, &d.join("o2.txt"), &[], &d, &NO).starts_with("[exit 0"));
}

#[test]
fn falls_back_to_sh_without_bash() {
    let d = tmp("nobash");
    std::os::unix::fs::symlink("/bin/sh", d.join("sh")).unwrap();
    let path = vec![("PATH".to_string(), d.display().to_string())];
    assert!(bash("echo $0", 10, &d.join("o.txt"), &path, &d, &NO).starts_with("sh\n[exit 0"));
}

#[test]
fn bash_kills_the_process_group_on_timeout() {
    let d = tmp("timeout");
    let t = Instant::now();
    let out = bash("sleep 30 & sleep 30", 1, &d.join("o.txt"), &[], &d, &NO);
    assert!(t.elapsed() < Duration::from_secs(5));
    assert_eq!(out, "[killed after 1s timeout]");
}

#[test]
fn bash_does_not_wait_for_detached_jobs() {
    let d = tmp("detach");
    let t = Instant::now();
    let out = bash("sleep 5 & echo started", 10, &d.join("o.txt"), &[], &d, &NO);
    assert!(t.elapsed() < Duration::from_secs(3), "{out}");
    assert!(out.starts_with("started\n[exit 0"));
}

#[test]
fn long_output_keeps_head_and_tail() {
    let d = tmp("clip");
    let out = bash("seq 1 100000", 10, &d.join("o.txt"), &[], &d, &NO);
    assert!(out.starts_with("1\n2\n3\n") && out.contains("100000\n[exit 0"));
    assert!(out.contains("bytes omitted; full output: ") && out.len() < OUTPUT_LIMIT as usize + 300);
    assert_eq!(fs::read_to_string(d.join("o.txt")).unwrap().lines().count(), 100000);
}

#[test]
fn clipped_survives_multibyte_boundaries_and_empty_files() {
    let d = tmp("utf8");
    fs::write(d.join("e"), "").unwrap();
    assert_eq!(clipped(&d.join("e"), 10), "");
    fs::write(d.join("u"), "é".repeat(100)).unwrap();
    assert!(clipped(&d.join("u"), 11).contains("bytes omitted"));
    assert_eq!(clipped(&d.join("missing"), 10), "");
}

#[test]
fn commas_groups_thousands() {
    assert_eq!([0, 999, 1000, 1234567].map(commas), ["0", "999", "1,000", "1,234,567"]);
}

#[test]
fn edits_keep_items_appended_after_the_save() {
    let mut s = session("edits", Kind::Anthropic, "claude-opus-5-5", "http://unused".into());
    s.items = vec![json!({"role": "user", "content": "a"}), json!({"role": "assistant", "content": "b"})];
    s.save();
    s.items.push(json!({"role": "user", "content": "c"}));
    fs::write(s.dir.join("transcript.json"), r#"[{"role":"user","content":"short"}]"#).unwrap();
    s.adopt_edits();
    assert_eq!(s.items, vec![json!({"role": "user", "content": "short"}), json!({"role": "user", "content": "c"})]);
    assert!(s.edited && s.notes[0].contains("2 -> 1 items"));

    s.save();
    fs::write(s.dir.join("transcript.json"), "not json").unwrap();
    s.adopt_edits();
    assert_eq!(s.items.len(), 2);
    assert!(s.notes[1].contains("previous transcript was kept"));
}

#[test]
fn anthropic_loop_runs_tools_and_adopts_edits() {
    let edit = r#"echo '[{"role":"user","content":"replaced"}]' > "$QUADRANT_SESSION/transcript.json"; echo edited"#;
    let (url, seen) = mock(vec![(200, anthropic_tool_use(edit)), (529, "overloaded".into()), (200, anthropic_text("all done"))]);
    let mut s = session("anthropic", Kind::Anthropic, "claude-opus-5-5", url);
    assert_eq!(s.ask("do it").unwrap(), "all done");

    let reqs = seen.lock().unwrap();
    assert_eq!(reqs.len(), 3);
    assert!(reqs[0]["system"].as_str().unwrap().contains(&s.dir.join("transcript.json").display().to_string()));
    assert_eq!(reqs[0]["tools"].as_array().unwrap().len(), 1);
    let msgs = reqs[2]["messages"].as_array().unwrap();
    assert_eq!(msgs.len(), 3, "{msgs:#?}");
    assert_eq!(msgs[0]["content"], "replaced");
    assert_eq!(msgs[1]["content"][0], json!({"type": "thinking", "thinking": "", "signature": "sig"}));
    assert_eq!(msgs[1]["content"][1]["text"], "Let me look.");
    assert_eq!(msgs[1]["content"][2]["input"]["command"], edit);
    let results = msgs[2]["content"].as_array().unwrap();
    assert_eq!(results[0]["tool_use_id"], "tu_1");
    assert!(results[0]["content"].as_str().unwrap().starts_with("edited\n[exit 0"));
    let note = results[1]["text"].as_str().unwrap();
    assert!(note.contains("loaded your edited transcript") && note.contains("[turn 1 | context 155 tokens | total in 105 (cached 90) out 50 | $0.00"), "{note}");
    assert_eq!(reqs[2], reqs[1]);

    let saved: Vec<Value> = serde_json::from_str(&fs::read_to_string(s.dir.join("transcript.json")).unwrap()).unwrap();
    assert_eq!(saved.len(), 4);
    assert_eq!(s.meta.turn, 2);
    assert_eq!(s.meta.usage.output, 57);
}

#[test]
fn context_overflow_archives_the_transcript_and_starts_fresh() {
    let too_long = r#"{"type":"error","error":{"type":"invalid_request_error","message":"prompt is too long: 1000001 tokens > 1000000 maximum"}}"#;
    let (url, seen) = mock(vec![(200, anthropic_tool_use("echo x")), (400, too_long.into()), (200, anthropic_text("ok"))]);
    let mut s = session("overflow", Kind::Anthropic, "claude-opus-5-5", url);
    assert_eq!(s.ask("big task").unwrap(), "ok");
    let reqs = seen.lock().unwrap();
    let msgs = reqs[2]["messages"].as_array().unwrap();
    assert_eq!(msgs.len(), 1);
    let text = msgs[0]["content"].as_str().unwrap();
    let archive = s.dir.join("transcript.0.json");
    assert!(text.contains(&archive.display().to_string()) && text.ends_with("big task"));
    assert_eq!(serde_json::from_str::<Vec<Value>>(&fs::read_to_string(archive).unwrap()).unwrap().len(), 3);
}

#[test]
fn rejected_edit_restores_the_last_accepted_transcript() {
    let edit = r#"echo '[{"role":"assistant","content":"bad"}]' > "$QUADRANT_SESSION/transcript.json""#;
    let bad = r#"{"type":"error","error":{"type":"invalid_request_error","message":"first message must be user"}}"#;
    let (url, seen) = mock(vec![(200, anthropic_tool_use(edit)), (400, bad.into()), (200, anthropic_text("fine"))]);
    let mut s = session("reject", Kind::Anthropic, "claude-opus-5-5", url);
    assert_eq!(s.ask("go").unwrap(), "fine");
    let reqs = seen.lock().unwrap();
    assert_eq!(reqs[1]["messages"][0]["content"], "bad");
    let msgs = reqs[2]["messages"].as_array().unwrap();
    assert_eq!(msgs.len(), 1, "the note joins the user's turn: {msgs:#?}");
    assert_eq!(msgs[0]["content"][0]["text"], "go");
    assert!(msgs[0]["content"][1]["text"].as_str().unwrap().contains("rejected your edited transcript"));
}

#[test]
fn openai_loop_strips_ids_and_returns_call_outputs() {
    let done = |output: Value| sse(&[json!({"type": "response.created", "response": {"status": "in_progress"}}),
        json!({"type": "response.completed", "response": {"status": "completed", "output": output,
            "usage": {"input_tokens": 100, "input_tokens_details": {"cached_tokens": 60}, "output_tokens": 20}}})]);
    let first = done(json!([
        {"type": "reasoning", "id": "rs_1", "encrypted_content": "enc", "summary": []},
        {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "bash", "arguments": "{\"command\":\"echo hello\"}"}]));
    let second = done(json!([{"type": "message", "id": "msg_1", "role": "assistant", "content": [{"type": "output_text", "text": "finished"}]}]));
    let (url, seen) = mock(vec![(200, first), (200, second)]);
    let mut s = session("openai", Kind::OpenAI, "gpt-6.2-astra", url);
    assert_eq!(s.ask("hi").unwrap(), "finished");
    let reqs = seen.lock().unwrap();
    assert_eq!(reqs[0]["instructions"], s.system);
    assert_eq!(reqs[0]["prompt_cache_key"], s.id());
    let input = reqs[1]["input"].as_array().unwrap();
    assert_eq!(input[1], json!({"type": "reasoning", "encrypted_content": "enc", "summary": []}));
    assert_eq!(input[2]["call_id"], "call_1");
    assert!(input[2].get("id").is_none());
    assert_eq!(input[3]["type"], "function_call_output");
    assert!(input[3]["output"].as_str().unwrap().starts_with("hello\n[exit 0"));
    assert!(input[4]["content"].as_str().unwrap().contains("total in 100 (cached 60) out 20 | $0.00"));
}

#[test]
fn gemini_loop_merges_streamed_parts() {
    let chunk = |parts: Value, extra: Value| {
        let mut c = json!({"candidates": [{"content": {"role": "model", "parts": parts}}]});
        if let (Some(c0), Some(e)) = (c["candidates"][0].as_object_mut(), extra.as_object()) {
            c0.extend(e.clone());
        }
        c
    };
    let first = [
        chunk(json!([{"text": "Plan", "thought": true}]), json!({})),
        chunk(json!([{"text": "ning", "thought": true, "thoughtSignature": "s1"}]), json!({})),
        chunk(json!([{"functionCall": {"id": "f1", "name": "bash", "args": {"command": "echo gem"}}}]), json!({"finishReason": "STOP"})),
    ]
    .iter()
    .map(|c| format!("data: {c}\n\n"))
    .collect::<String>();
    let mut last = chunk(json!([{"text": "bye"}]), json!({"finishReason": "STOP"}));
    last["usageMetadata"] = json!({"promptTokenCount": 40, "candidatesTokenCount": 2, "thoughtsTokenCount": 3});
    let (url, seen) = mock(vec![(200, first), (200, format!("data: {last}\n\n"))]);
    let mut s = session("gemini", Kind::Gemini, "gemini-4-carbon", url);
    assert_eq!(s.ask("hi").unwrap(), "bye");
    let reqs = seen.lock().unwrap();
    let contents = reqs[1]["contents"].as_array().unwrap();
    assert_eq!(contents[1]["parts"][0], json!({"text": "Planning", "thought": true, "thoughtSignature": "s1"}));
    assert_eq!(contents[1]["parts"][1]["functionCall"]["id"], "f1");
    let resp = &contents[2]["parts"][0]["functionResponse"];
    assert_eq!((resp["id"].as_str(), resp["name"].as_str()), (Some("f1"), Some("bash")));
    assert!(resp["response"]["output"].as_str().unwrap().starts_with("gem\n[exit 0"));
    assert!(contents[2]["parts"][1]["text"].as_str().unwrap().starts_with("[turn 1 "));
    assert_eq!(s.meta.usage.output, 5);
}

#[test]
fn bad_tool_calls_get_an_error_result() {
    let s = session("badcall", Kind::Anthropic, "claude-opus-5-5", "http://unused".into());
    let out = s.exec(0, &Call { id: "x".into(), name: "python".into(), args: json!({"command": "1"}) });
    assert!(out.starts_with("error: the only tool is bash"));
    let out = s.exec(0, &Call { id: "x".into(), name: "bash".into(), args: Value::Null });
    assert!(out.starts_with("error: the only tool is bash"));
}

#[test]
fn web_lists_sources_once() {
    let body = sse(&[
        json!({"type": "message_start", "message": {"role": "assistant", "content": [], "usage": {}}}),
        json!({"type": "content_block_start", "index": 0, "content_block": {"type": "web_search_tool_result", "tool_use_id": "s", "content": [{"type": "web_search_result", "url": "https://a.example", "title": "A"}]}}),
        json!({"type": "content_block_stop", "index": 0}),
        json!({"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}}),
        json!({"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "Answer."}}),
        json!({"type": "content_block_delta", "index": 1, "delta": {"type": "citations_delta", "citation": {"type": "web_search_result_location", "url": "https://a.example"}}}),
        json!({"type": "content_block_stop", "index": 1}),
        json!({"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {}}),
    ]);
    let (url, _) = mock(vec![(200, body)]);
    let api = Api { kind: Kind::Anthropic, model: "claude-opus-5-5".into(), base: url, auth: None };
    assert_eq!(api.web("q", &NO).unwrap(), "Answer.\n\nSources:\nhttps://a.example");
}

#[test]
fn model_names_pick_the_provider() {
    assert_eq!(Api::kind_of("claude-opus-5-5"), Kind::Anthropic);
    assert_eq!(Api::kind_of("gemini-4-carbon"), Kind::Gemini);
    assert_eq!(Api::kind_of("gpt-6.2-astra"), Kind::OpenAI);
    assert!(provider::overflow("Prompt is too long: 1200000 tokens"));
    assert!(!provider::overflow("rate limited"));
}

fn anthropic_tools(cmds: &[&str]) -> String {
    let mut ev = vec![json!({"type": "message_start", "message": {"role": "assistant", "content": [], "usage": {"input_tokens": 5, "output_tokens": 1}}})];
    for (i, cmd) in cmds.iter().enumerate() {
        ev.push(json!({"type": "content_block_start", "index": i, "content_block": {"type": "tool_use", "id": format!("tu_{i}"), "name": "bash", "input": {}}}));
        ev.push(json!({"type": "content_block_delta", "index": i, "delta": {"type": "input_json_delta", "partial_json": json!({"command": cmd}).to_string()}}));
        ev.push(json!({"type": "content_block_stop", "index": i}));
    }
    ev.push(json!({"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 9}}));
    sse(&ev)
}

fn cancel_after(flag: &'static AtomicBool, ms: u64) {
    thread::spawn(move || {
        thread::sleep(Duration::from_millis(ms));
        flag.store(true, Relaxed);
    });
}

#[test]
fn bash_stops_when_cancelled() {
    let d = tmp("cancelbash");
    static FLAG: AtomicBool = AtomicBool::new(false);
    cancel_after(&FLAG, 200);
    let t = Instant::now();
    let out = bash("echo begun; sleep 30", 600, &d.join("o.txt"), &[], &d, &FLAG);
    assert!(t.elapsed() < Duration::from_secs(2), "{out}");
    assert!(out.starts_with("begun\n[cancelled after "), "{out}");
}

#[test]
fn bash_runs_in_the_given_directory() {
    let d = tmp("cwd");
    fs::create_dir(d.join("inner")).unwrap();
    assert!(bash("pwd", 10, &d.join("o.txt"), &[], &d.join("inner"), &NO).starts_with(&format!("{}\n", d.join("inner").display())));
    assert!(bash("pwd", 10, &d.join("o.txt"), &[], &d.join("missing"), &NO).starts_with("error: could not start bash in "));
}

#[test]
fn tool_calls_in_one_reply_run_in_parallel() {
    let (url, seen) = mock(vec![(200, anthropic_tools(&["sleep 1; echo a", "sleep 1; echo b", "echo c"])), (200, anthropic_text("ok"))]);
    let mut s = session("parallel", Kind::Anthropic, "claude-opus-5-5", url);
    let t = Instant::now();
    assert_eq!(s.ask("go").unwrap(), "ok");
    assert!(t.elapsed() < Duration::from_millis(1800), "{:?}", t.elapsed());
    let reqs = seen.lock().unwrap();
    let results = reqs[1]["messages"][2]["content"].as_array().unwrap();
    let outs: Vec<(&str, &str)> = results[..3].iter().map(|r| (r["tool_use_id"].as_str().unwrap(), &r["content"].as_str().unwrap()[..1])).collect();
    assert_eq!(outs, [("tu_0", "a"), ("tu_1", "b"), ("tu_2", "c")]);
}

#[test]
fn cancel_abandons_a_request_that_is_still_waiting() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    thread::spawn(move || {
        let conns: Vec<_> = listener.incoming().take(1).collect();
        thread::sleep(Duration::from_secs(30));
        drop(conns);
    });
    static FLAG: AtomicBool = AtomicBool::new(false);
    cancel_after(&FLAG, 200);
    let api = Api { kind: Kind::Anthropic, model: "claude-opus-5-5".into(), base, auth: None };
    let t = Instant::now();
    let e = api.call(&json!({}), &FLAG).unwrap_err();
    assert_eq!((e.status, e.to_string()), (provider::CANCELLED, "cancelled".into()));
    assert!(t.elapsed() < Duration::from_secs(2));
}

#[test]
fn a_cancelled_turn_can_be_continued() {
    let (url, seen) = mock(vec![(200, anthropic_tools(&["sleep 30"])), (200, anthropic_text("resumed"))]);
    let mut s = session("cancelturn", Kind::Anthropic, "claude-opus-5-5", url);
    cancel_after(s.cancel, 300);
    let t = Instant::now();
    assert_eq!(s.ask("long job").unwrap_err(), "cancelled");
    assert!(t.elapsed() < Duration::from_secs(3));
    s.cancel.store(false, Relaxed);
    assert_eq!(s.ask("never mind, stop").unwrap(), "resumed");
    let reqs = seen.lock().unwrap();
    let msgs = reqs[1]["messages"].as_array().unwrap();
    let roles: Vec<&str> = msgs.iter().map(|m| m["role"].as_str().unwrap()).collect();
    assert_eq!(roles, ["user", "assistant", "user"]);
    let last = msgs[2]["content"].as_array().unwrap();
    assert!(last[0]["content"].as_str().unwrap().starts_with("[cancelled after "));
    assert!(last[1]["text"].as_str().unwrap().contains("The user interrupted this turn."));
    assert_eq!(last[2], json!({"type": "text", "text": "never mind, stop"}));
}

#[test]
fn user_turns_merge_into_a_trailing_user_item() {
    let gem = Api { kind: Kind::Gemini, model: "gemini-4-carbon".into(), base: String::new(), auth: None };
    let mut items = vec![json!({"role": "model", "parts": [{"text": "a"}]})];
    gem.push_user(&mut items, "b");
    gem.push_user(&mut items, "c");
    assert_eq!(items[1], json!({"role": "user", "parts": [{"text": "b"}, {"text": "c"}]}));
    let oai = Api { kind: Kind::OpenAI, ..gem };
    let mut items = vec![];
    oai.push_user(&mut items, "x");
    oai.push_user(&mut items, "y");
    assert_eq!(items.len(), 2);
}

#[test]
fn sessions_created_at_once_get_distinct_ids() {
    let d = tmp("ids");
    let api = || Api { kind: Kind::Anthropic, model: "claude-opus-5-5".into(), base: String::new(), auth: None };
    let ids: std::collections::HashSet<String> = (0..20).map(|_| Session::create(&d, api(), d.clone()).unwrap().id()).collect();
    assert_eq!(ids.len(), 20);
}

#[test]
#[ignore]
fn harness_overhead_per_turn() {
    for (label, filler) in [("empty transcript", 0usize), ("~2 MB transcript", 1000)] {
        let turns = 50;
        let mut replies: Vec<(u16, String)> = (0..turns).map(|_| (200, anthropic_tools(&["true"]))).collect();
        replies.push((200, anthropic_text("done")));
        let (url, _) = mock(replies);
        let mut s = session(&format!("overhead{filler}"), Kind::Anthropic, "claude-opus-5-5", url);
        for i in 0..filler {
            s.items.push(json!({"role": "user", "content": format!("{i} {}", "x".repeat(2000))}));
            s.items.push(json!({"role": "assistant", "content": "ok"}));
        }
        let t = Instant::now();
        s.ask("go").unwrap();
        eprintln!("{label}: {:.2} ms per turn (API call over local TCP + bash `true` + save)", t.elapsed().as_secs_f64() * 1000.0 / (turns + 1) as f64);
    }
}
