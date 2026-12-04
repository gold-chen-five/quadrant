mod provider;

use provider::{Api, Call, HttpError, Stop, Usage};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::fs::{self, File};
use std::io::{self, IsTerminal, Read, Seek, SeekFrom};
use std::os::unix::process::{CommandExt, ExitStatusExt};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio, exit};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::{env, sync::mpsc, thread};

const PROMPT: &str = "You run in a minimal loop that sends you this conversation, runs the tools you call and appends \
their results. Everything else is yours to decide. Your one tool is bash; for the web use curl, or `quadrant web \
\"QUESTION or URL\"` to ask a web-searching model. Your context is the JSON file {transcript}, rewritten every turn: \
edit it to drop, shorten or reorganize anything, and your version is sent next. After each turn a meter shows context \
size, tokens, cost and time. Replying without a tool call ends the task: say what you did and where.";

const USAGE: &str = "usage: quadrant [-m MODEL] [-c | -s SESSION] [PROMPT...]
       quadrant web QUESTION_OR_URL...

With a prompt (or piped stdin) quadrant runs until the model is done and prints its final reply on stdout;
without one it reads prompts line by line. Activity goes to stderr. Ctrl-C cancels the running turn and keeps
the session; a second Ctrl-C quits.
  -m MODEL     claude-*, gemini-* or any OpenAI model (default: QUADRANT_MODEL, else the first provider with a key)
  -c           continue the latest session started in this directory
  -s SESSION   continue the session with this id
Keys: ANTHROPIC_API_KEY, OPENAI_API_KEY, GEMINI_API_KEY. Sessions live in QUADRANT_HOME (default ~/.quadrant).
";

const OUTPUT_LIMIT: u64 = 40_000;

const PRICES: [(&str, [f64; 4]); 11] = [
    ("claude-fable-5-2", [8.0, 0.2, 10.0, 40.0]),
    ("claude-opus-5-5", [4.0, 0.2, 5.0, 20.0]),
    ("claude-sonnet-5-5", [2.0, 0.1, 2.5, 10.0]),
    ("claude-haiku-5-5", [0.1, 0.01, 0.125, 0.5]),
    ("gpt-6.2-astra", [8.0, 0.4, 0.0, 40.0]),
    ("gpt-6.2-sol", [2.0, 0.1, 0.0, 10.0]),
    ("gpt-6-astra", [10.0, 1.0, 0.0, 50.0]),
    ("gemini-4-carbon", [2.0, 0.1, 0.0, 10.0]),
    ("gemini-4-argon", [2.0, 0.1, 0.0, 10.0]),
    ("gemini-4-neon", [3.0, 0.15, 0.0, 15.0]),
    ("gemini-4-hydrogen", [1.5, 0.075, 0.0, 7.5]),
];

#[derive(Serialize, Deserialize, Default)]
struct Meta {
    model: String,
    cwd: PathBuf,
    prompts: Vec<String>,
    turn: u64,
    usage: Usage,
    context: u64,
    cost: Option<f64>,
    elapsed: f64,
}

struct Session {
    dir: PathBuf,
    api: Api,
    system: String,
    env: Vec<(String, String)>,
    meta: Meta,
    items: Vec<Value>,
    saved: String,
    saved_len: usize,
    good: String,
    edited: bool,
    notes: Vec<String>,
    clock: Instant,
    base: f64,
    cancel: &'static AtomicBool,
}

impl Session {
    fn new(dir: PathBuf, api: Api, meta: Meta, items: Vec<Value>, saved: String) -> Session {
        let transcript = dir.join("transcript.json");
        let exe_dir = env::current_exe().ok().and_then(|p| p.parent().map(Path::to_path_buf)).unwrap_or_default();
        let path = format!("{}:{}", exe_dir.display(), env::var("PATH").unwrap_or_default());
        Session {
            system: PROMPT.replace("{transcript}", &transcript.display().to_string()),
            env: vec![("PATH".into(), path), ("QUADRANT_MODEL".into(), api.model.clone()), ("QUADRANT_SESSION".into(), dir.display().to_string())],
            saved_len: items.len(),
            good: saved.clone(),
            base: meta.elapsed,
            dir,
            api,
            meta,
            items,
            saved,
            edited: false,
            notes: vec![],
            clock: Instant::now(),
            cancel: Box::leak(Box::new(AtomicBool::new(false))),
        }
    }

    /// A new session whose commands run in `cwd`, in a fresh directory under `home`.
    fn create(home: &Path, api: Api, cwd: PathBuf) -> io::Result<Session> {
        fs::create_dir_all(home)?;
        let mut t = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_millis();
        let dir = loop {
            let dir = home.join(format!("{t:x}"));
            match fs::create_dir(&dir) {
                Ok(()) => break dir,
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => t += 1,
                Err(e) => return Err(e),
            }
        };
        fs::create_dir(dir.join("out"))?;
        let meta = Meta { model: api.model.clone(), cwd, ..Meta::default() };
        Ok(Session::new(dir, api, meta, vec![], String::new()))
    }

    fn open(dir: PathBuf, model: Option<String>) -> Result<Session, String> {
        let read = |name: &str| fs::read_to_string(dir.join(name)).map_err(|e| format!("{}: {e}", dir.join(name).display()));
        let meta: Meta = serde_json::from_str(&read("meta.json")?).map_err(|e| e.to_string())?;
        let saved = read("transcript.json")?;
        let items = serde_json::from_str(&saved).map_err(|e| format!("transcript.json: {e}"))?;
        let api = Api::from_env(Some(model.as_deref().unwrap_or(&meta.model)));
        if api.kind != Api::kind_of(&meta.model) {
            return Err(format!("this session's transcript is in {}'s format; pick a model of that provider", meta.model));
        }
        Ok(Session::new(dir, api, meta, items, saved))
    }

    fn latest(home: &Path) -> Option<PathBuf> {
        let cwd = env::current_dir().ok()?;
        let mut dirs: Vec<PathBuf> = fs::read_dir(home).ok()?.flatten().map(|e| e.path()).collect();
        dirs.sort();
        dirs.into_iter().rev().find(|d| {
            let meta = fs::read_to_string(d.join("meta.json")).ok().and_then(|m| serde_json::from_str::<Meta>(&m).ok());
            meta.is_some_and(|m| m.cwd == cwd)
        })
    }

    fn id(&self) -> String {
        self.dir.file_name().unwrap_or_default().to_string_lossy().into()
    }

    fn save(&mut self) {
        self.meta.elapsed = self.base + self.clock.elapsed().as_secs_f64();
        self.saved = serde_json::to_string_pretty(&self.items).unwrap_or_default();
        self.saved_len = self.items.len();
        let meta = serde_json::to_string_pretty(&self.meta).unwrap_or_default();
        for (name, text) in [("transcript.json", &self.saved), ("meta.json", &meta)] {
            let tmp = self.dir.join(format!(".{name}"));
            if let Err(e) = fs::write(&tmp, text).and_then(|_| fs::rename(&tmp, self.dir.join(name))) {
                eprintln!("[could not save {name}: {e}]");
            }
        }
    }

    /// Takes up the model's (or a person's) edit of transcript.json, keeping what was appended since it was written.
    fn adopt_edits(&mut self) {
        let Ok(disk) = fs::read_to_string(self.dir.join("transcript.json")) else { return };
        if disk == self.saved {
            return;
        }
        match serde_json::from_str::<Vec<Value>>(&disk) {
            Ok(mut edited) => {
                self.notes.push(format!("[harness] loaded your edited transcript ({} -> {} items).", self.saved_len, edited.len()));
                edited.extend(self.items.drain(self.saved_len.min(self.items.len())..));
                self.items = edited;
                self.edited = true;
            }
            Err(e) => self.notes.push(format!("[harness] your edit of the transcript is not a JSON array of items ({e}); the previous transcript was kept.")),
        }
    }

    fn ask(&mut self, prompt: &str) -> Result<String, String> {
        self.adopt_edits();
        self.meta.prompts.push(prompt.into());
        self.api.push_user(&mut self.items, prompt);
        self.clock = Instant::now();
        self.base = self.meta.elapsed;
        self.run()
    }

    fn run(&mut self) -> Result<String, String> {
        let mut empty = 0;
        loop {
            self.save();
            let resp = match self.api.call(&self.api.agent_body(&self.system, &self.items, &self.id()), self.cancel) {
                Ok(r) => r,
                Err(e) => {
                    self.recover(e)?;
                    continue;
                }
            };
            self.good = self.saved.clone();
            self.edited = false;
            self.meta.turn += 1;
            let r = self.api.parse(&resp);
            self.meta.usage.input += r.usage.input;
            self.meta.usage.cached += r.usage.cached;
            self.meta.usage.written += r.usage.written;
            self.meta.usage.output += r.usage.output;
            self.meta.context = r.usage.input + r.usage.output;
            self.meta.cost = cost(&self.meta.model, self.meta.usage);
            if !r.text.trim().is_empty() {
                eprintln!("{}", r.text.trim());
            }
            match r.stop {
                Stop::Refused(why) => {
                    self.save();
                    return Err(format!("the model declined: {why}"));
                }
                Stop::Done if r.calls.is_empty() && r.text.trim().is_empty() => {
                    empty += 1;
                    if empty == 3 {
                        return Err("the model sent three empty replies in a row".into());
                    }
                    if provider::sleep(Duration::from_secs(2), self.cancel) {
                        return Err("cancelled".into());
                    }
                    continue;
                }
                Stop::Done if r.calls.is_empty() => {
                    self.items.extend(r.items);
                    self.save();
                    return Ok(r.text);
                }
                Stop::Truncated => self.notes.push("[harness] your reply hit the output token limit and was cut off.".into()),
                Stop::Done => {}
            }
            empty = 0;
            self.items.extend(r.items);
            let outputs = self.exec_all(&r.calls);
            self.adopt_edits();
            let cancelled = self.cancel.load(Relaxed);
            if cancelled {
                self.notes.push("[harness] The user interrupted this turn.".into());
            }
            let note = self.meter();
            eprintln!("{}", note.lines().last().unwrap_or(""));
            self.items.extend(self.api.results(&r.calls, &outputs, &note));
            if cancelled {
                self.save();
                return Err("cancelled".into());
            }
        }
    }

    fn recover(&mut self, e: HttpError) -> Result<(), String> {
        let err: String = e.to_string().chars().take(2000).collect();
        if e.status == provider::CANCELLED {
            return Err(err);
        }
        if provider::overflow(&e.body) && self.items.len() > 1 {
            let archive = (0..).map(|i| self.dir.join(format!("transcript.{i}.json"))).find(|p| !p.exists()).unwrap_or_default();
            fs::write(&archive, &self.saved).map_err(|io| format!("{err} (and archiving the transcript failed: {io})"))?;
            eprintln!("[context overflow: transcript archived to {}, starting a fresh context]", archive.display());
            let msg = format!(
                "[harness] The context outgrew the model's window, so the full transcript was moved to {} and this fresh \
                 context began. Read that file for anything you need. The user's requests so far:\n\n{}",
                archive.display(),
                self.meta.prompts.join("\n\n---\n\n")
            );
            self.items = vec![self.api.user(&msg)];
            return Ok(());
        }
        if self.edited && e.status == 400 && !self.good.is_empty() {
            eprintln!("[the API rejected the edited transcript; restoring the last accepted one]");
            self.items = serde_json::from_str(&self.good).unwrap_or_default();
            let note = format!("[harness] The API rejected your edited transcript, so the last accepted one was restored. {err}");
            self.api.push_user(&mut self.items, &note);
            self.edited = false;
            return Ok(());
        }
        Err(err)
    }

    /// Runs the calls at the same time; returns their outputs in order.
    fn exec_all(&self, calls: &[Call]) -> Vec<String> {
        let label = |k: usize| if calls.len() > 1 { format!("[{}] ", k + 1) } else { String::new() };
        for (k, c) in calls.iter().enumerate() {
            let cmd = c.args["command"].as_str().unwrap_or_default();
            let shown: String = cmd.lines().take(3).collect::<Vec<_>>().join("\n").chars().take(400).collect();
            eprintln!("{}$ {shown}", label(k));
        }
        let outputs: Vec<String> = thread::scope(|sc| {
            let jobs: Vec<_> = calls.iter().enumerate().map(|(k, c)| sc.spawn(move || self.exec(k, c))).collect();
            jobs.into_iter().map(|j| j.join().unwrap()).collect()
        });
        for (k, out) in outputs.iter().enumerate() {
            eprintln!("{}{}", label(k), out.lines().last().unwrap_or(""));
        }
        outputs
    }

    fn exec(&self, k: usize, c: &Call) -> String {
        let Some(cmd) = c.args["command"].as_str().filter(|_| c.name == "bash") else {
            return format!("error: the only tool is bash, which takes {{\"command\": string, \"timeout_s\": integer}}; got {} {}", c.name, c.args);
        };
        let timeout = c.args["timeout_s"].as_f64().map_or(600, |t| t.clamp(1.0, 31_536_000.0) as u64);
        let out = self.dir.join("out").join(format!("{}-{k}.txt", self.meta.turn));
        bash(cmd, timeout, &out, &self.env, &self.meta.cwd, self.cancel)
    }

    fn meter(&mut self) -> String {
        let (m, u) = (&self.meta, self.meta.usage);
        let cost = m.cost.map_or(String::new(), |c| format!(" | ${c:.2}"));
        let minutes = (self.base + self.clock.elapsed().as_secs_f64()) / 60.0;
        self.notes.push(format!(
            "[turn {} | context {} tokens | total in {} (cached {}) out {}{cost} | {minutes:.1} min]",
            m.turn,
            commas(m.context),
            commas(u.input),
            commas(u.cached),
            commas(u.output)
        ));
        let note = self.notes.join("\n");
        self.notes.clear();
        note
    }
}

/// Dollars spent so far, if the model's prices are known.
fn cost(model: &str, u: Usage) -> Option<f64> {
    let (_, p) = PRICES.iter().find(|(name, _)| *name == model)?;
    let fresh = u.input.saturating_sub(u.cached + u.written) as f64;
    Some((fresh * p[0] + u.cached as f64 * p[1] + u.written as f64 * p[2] + u.output as f64 * p[3]) / 1e6)
}

/// Runs `cmd` in `cwd`, writing its output to `out`, until it exits, times out or `cancel` is set;
/// returns the output (middle elided past OUTPUT_LIMIT) and how it ended.
fn bash(cmd: &str, timeout: u64, out: &Path, env: &[(String, String)], cwd: &Path, cancel: &AtomicBool) -> String {
    let start = Instant::now();
    let spawn = |shell: &str| {
        File::create(out).and_then(|f| {
            let mut c = Command::new(shell);
            c.arg("-c").arg(cmd).envs(env.iter().cloned()).current_dir(cwd).stdin(Stdio::null());
            c.stdout(f.try_clone()?).stderr(f).process_group(0).spawn()
        })
    };
    let spawned = spawn("bash").or_else(|e| if e.kind() == io::ErrorKind::NotFound { spawn("sh") } else { Err(e) });
    let mut child = match spawned {
        Ok(c) => c,
        Err(e) => return format!("error: could not start bash in {}: {e}", cwd.display()),
    };
    let pid = child.id() as i32;
    let (tx, rx) = mpsc::channel();
    thread::spawn(move || tx.send(child.wait()));
    let deadline = start + Duration::from_secs(timeout);
    let status = loop {
        match rx.recv_timeout(Duration::from_millis(50)) {
            Ok(s) => break Some(s),
            Err(_) if cancel.load(Relaxed) || Instant::now() >= deadline => break None,
            Err(_) => {}
        }
    };
    if status.is_none() {
        unsafe { libc::kill(-pid, libc::SIGKILL) };
        let _ = rx.recv();
    }
    let secs = start.elapsed().as_secs_f64();
    let tail = match status {
        Some(Ok(s)) => match s.code() {
            Some(code) => format!("[exit {code}, {secs:.1}s]"),
            None => format!("[killed by signal {}, {secs:.1}s]", s.signal().unwrap_or(0)),
        },
        Some(Err(e)) => format!("[could not wait for bash: {e}]"),
        None if cancel.load(Relaxed) => format!("[cancelled after {secs:.1}s]"),
        None => format!("[killed after {timeout}s timeout]"),
    };
    let text = clipped(out, OUTPUT_LIMIT);
    let text = text.trim_end_matches('\n');
    if text.is_empty() { tail } else { format!("{text}\n{tail}") }
}

fn clipped(path: &Path, limit: u64) -> String {
    fn take(f: &mut File, n: u64) -> String {
        let mut buf = vec![];
        let _ = f.take(n).read_to_end(&mut buf);
        String::from_utf8_lossy(&buf).into_owned()
    }
    let Ok(mut f) = File::open(path) else { return String::new() };
    let size = f.metadata().map_or(0, |m| m.len());
    if size <= limit {
        return take(&mut f, size);
    }
    let head = take(&mut f, limit / 2);
    let _ = f.seek(SeekFrom::Start(size - limit / 2));
    let tail = take(&mut f, limit / 2);
    format!("{head}\n…[{} bytes omitted; full output: {}]…\n{tail}", size - limit / 2 * 2, path.display())
}

fn commas(x: u64) -> String {
    let s = x.to_string();
    s.chars().enumerate().fold(String::new(), |mut out, (i, ch)| {
        if i > 0 && (s.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(ch);
        out
    })
}

fn die(msg: &str) -> ! {
    eprintln!("quadrant: {msg}");
    exit(2)
}

static INTERRUPT: AtomicBool = AtomicBool::new(false);

extern "C" fn interrupt(_: libc::c_int) {
    if INTERRUPT.swap(true, Relaxed) {
        unsafe { libc::_exit(130) };
    }
}

/// Runs one prompt; the first Ctrl-C cancels it and a second one exits.
fn ask(s: &mut Session, prompt: &str) -> Result<String, String> {
    INTERRUPT.store(false, Relaxed);
    unsafe { libc::signal(libc::SIGINT, interrupt as *const () as libc::sighandler_t) };
    let r = s.ask(prompt);
    unsafe { libc::signal(libc::SIGINT, libc::SIG_DFL) };
    r
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let home = env::var_os("QUADRANT_HOME").map(PathBuf::from).unwrap_or_else(|| Path::new(&env::var_os("HOME").unwrap_or_default()).join(".quadrant"));
    let home = std::path::absolute(&home).unwrap_or(home);
    if args.first().is_some_and(|a| a == "web") {
        let query = args[1..].join(" ");
        if query.trim().is_empty() {
            die("web needs a question or URL");
        }
        match Api::from_env(None).web(&query, &AtomicBool::new(false)) {
            Ok(answer) => println!("{answer}"),
            Err(e) => die(&e.to_string()),
        }
        return;
    }
    let (mut model, mut cont, mut sid, mut words) = (None, false, None, vec![]);
    let mut it = args.into_iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "-m" | "--model" => model = Some(it.next().unwrap_or_else(|| die("-m needs a model"))),
            "-s" | "--session" => sid = Some(it.next().unwrap_or_else(|| die("-s needs a session id"))),
            "-c" | "--continue" => cont = true,
            "-h" | "--help" => return print!("{USAGE}"),
            "--" => words.extend(it.by_ref()),
            s if s.starts_with('-') => die(&format!("unknown option {s}\n{USAGE}")),
            _ => words.push(a),
        }
    }
    let session = match (sid, cont) {
        (Some(id), _) => Session::open(home.join(id), model),
        (None, true) => Session::latest(&home).ok_or("no session to continue in this directory".into()).and_then(|d| Session::open(d, model)),
        (None, false) => env::current_dir().and_then(|cwd| Session::create(&home, Api::from_env(model.as_deref()), cwd)).map_err(|e| e.to_string()),
    };
    let mut s = session.unwrap_or_else(|e| die(&e));
    s.cancel = &INTERRUPT;
    eprintln!("[session {} | {}]", s.id(), s.api.model);
    let mut prompt = words.join(" ");
    if prompt.is_empty() && !io::stdin().is_terminal() {
        let _ = io::stdin().read_to_string(&mut prompt);
    }
    if !prompt.trim().is_empty() {
        match ask(&mut s, prompt.trim()) {
            Ok(reply) => println!("{reply}"),
            Err(e) => {
                eprintln!("quadrant: {e}\n[resume with: quadrant -s {}]", s.id());
                exit(if INTERRUPT.load(Relaxed) { 130 } else { 1 })
            }
        }
        return;
    }
    loop {
        eprint!("> ");
        let mut line = String::new();
        if io::stdin().read_line(&mut line).unwrap_or(0) == 0 {
            break;
        }
        if line.trim().is_empty() {
            continue;
        }
        match ask(&mut s, line.trim()) {
            Ok(reply) => println!("{reply}"),
            Err(e) => eprintln!("quadrant: {e}"),
        }
    }
}

#[cfg(test)]
mod tests;
