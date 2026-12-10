//! Thin terminal client for the canonical live wire protocol.
#![forbid(unsafe_code)]
use crate::sexp_scan;
use gneiss::{
    core::ir::Literal,
    live::LiveServer,
    syntax::lexer::{self, Sexp, SexpKind},
};
use rustyline::{error::ReadlineError, validate::ValidationResult};
use std::{
    fs,
    io::{self, BufRead, BufReader, IsTerminal, Write},
    net::{SocketAddr, TcpStream},
    path::PathBuf,
};

pub(crate) trait Transport {
    fn request(&mut self, line: &str) -> Result<String, String>;
}
pub(crate) struct LocalTransport(pub LiveServer);
impl Transport for LocalTransport {
    fn request(&mut self, line: &str) -> Result<String, String> {
        Ok(self.0.handle_line(line).0)
    }
}
pub(crate) struct TcpTransport {
    reader: BufReader<TcpStream>,
    writer: TcpStream,
}
impl TcpTransport {
    pub fn connect(address: &str) -> Result<Self, String> {
        let address: SocketAddr = address
            .parse()
            .map_err(|e| format!("invalid loopback address: {e}"))?;
        if !address.ip().is_loopback() {
            return Err("repl requires a loopback connect address".into());
        }
        let writer = TcpStream::connect(address).map_err(|e| e.to_string())?;
        let reader = BufReader::new(writer.try_clone().map_err(|e| e.to_string())?);
        Ok(Self { reader, writer })
    }
}
impl Transport for TcpTransport {
    fn request(&mut self, line: &str) -> Result<String, String> {
        self.writer
            .write_all(line.as_bytes())
            .and_then(|()| self.writer.flush())
            .map_err(|e| e.to_string())?;
        let mut response = String::new();
        if self
            .reader
            .read_line(&mut response)
            .map_err(|e| e.to_string())?
            == 0
        {
            return Err("server disconnected".into());
        }
        Ok(response)
    }
}
fn quote(text: &str) -> String {
    let mut out = String::from("\"");
    for ch in text.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\0' => out.push_str("\\0"),
            ch => out.push(ch),
        }
    }
    out.push('"');
    out
}
fn list(form: &Sexp) -> &[Sexp] {
    if let SexpKind::List(_, items) = &form.kind {
        items
    } else {
        &[]
    }
}
fn field<'a>(items: &'a [Sexp], name: &str) -> Option<&'a Sexp> {
    if items.len() == 1 && list(&items[0]).first().is_some_and(|s| !list(s).is_empty()) {
        return field(list(&items[0]), name);
    }
    items.iter().find_map(|item| {
        let pair = list(item);
        (pair.first()?.atom() == Some(name))
            .then(|| pair.get(1))
            .flatten()
    })
}
fn text(form: &Sexp) -> String {
    match &form.kind {
        SexpKind::Atom(s) | SexpKind::Lit(Literal::String(s)) => s.clone(),
        SexpKind::Lit(Literal::Int(n)) => n.to_string(),
        _ => render(form),
    }
}
fn render(form: &Sexp) -> String {
    match &form.kind {
        SexpKind::List(_, items) => format!(
            "({})",
            items.iter().map(render).collect::<Vec<_>>().join(" ")
        ),
        SexpKind::Lit(Literal::String(s)) => quote(s),
        SexpKind::Atom(s) => s.clone(),
        SexpKind::Lit(Literal::Int(n)) => n.to_string(),
        SexpKind::Lit(Literal::Bool(b)) => b.to_string(),
        SexpKind::Lit(Literal::Unit) => "()".into(),
        SexpKind::Lit(Literal::Char(c)) => format!("#\\{c}"),
    }
}
fn word(input: &str) -> (&str, &str) {
    let input = input.trim_start();
    let end = input.find(char::is_whitespace).unwrap_or(input.len());
    (&input[..end], input[end..].trim_start())
}
fn required<'a>(input: &'a str, usage: &str) -> Result<&'a str, String> {
    if input.trim().is_empty() {
        Err(format!("usage: {usage}"))
    } else {
        Ok(input)
    }
}
const HELP: &str = ",help | ,status | ,module <name> | ,modules | ,load <path>\n,bind <name> <expr> | ,release <name> | ,roots | ,inspect <root> | ,doc <symbol> | ,gc\n,repair [commit | release <root> | replace <root> <expr> | migrate <root> <extract> => <construct> | shelve | discard | rebase [<id>]]\n,quit | ,shutdown";
struct Client {
    transport: Box<dyn Transport>,
    id: i64,
    module: String,
    generation: String,
    candidate: Option<String>,
    shelved: Option<String>,
}
impl Client {
    fn prompt(&self, continuation: bool) -> String {
        if continuation {
            return "... ".into();
        }
        format!(
            "{}[g{}{}]> ",
            self.module,
            self.generation,
            self.candidate
                .as_ref()
                .map(|id| format!(" c#{id}"))
                .unwrap_or_default()
        )
    }
    fn request(&mut self, op: &str, fields: &str) -> Result<Vec<Sexp>, String> {
        self.id += 1;
        let response = self
            .transport
            .request(&format!("(req {} {op} {fields})\n", self.id))?;
        let forms = lexer::read(0, &response)
            .map_err(|e| format!("invalid server response: {}", e.message))?;
        let envelope = forms.first().map(list).ok_or("empty server response")?;
        if forms.len() != 1
            || envelope.len() != 3
            || envelope[0].atom() != Some("res")
            || text(&envelope[1]) != self.id.to_string()
        {
            return Err("invalid server response envelope".into());
        }
        let payload = list(&envelope[2]);
        match payload.first().and_then(Sexp::atom) {
            Some("ok") => Ok(payload[1..].to_vec()),
            Some("err") => Err(payload[1..].iter().map(text).collect::<Vec<_>>().join(" ")),
            _ => Err("invalid server response result".into()),
        }
    }
    fn refresh(&mut self) -> Result<Vec<Sexp>, String> {
        let status = self.request("status", "")?;
        self.generation = field(&status, "gen")
            .map(text)
            .ok_or("missing generation")?;
        self.candidate = field(&status, "open-candidates")
            .and_then(|s| list(s).last())
            .map(text);
        Ok(status)
    }
    fn repair(
        &mut self,
        op: &str,
        fields: &str,
        candidate: Option<String>,
    ) -> Result<Vec<Sexp>, String> {
        let candidate = candidate
            .or_else(|| self.candidate.clone())
            .ok_or("no open repair candidate")?;
        self.request(
            op,
            &format!(
                "(candidate {candidate}) (expected-gen {}) {fields}",
                self.generation
            ),
        )
    }
    fn evaluate(&mut self, expr: &str, root: Option<&str>) -> Result<String, String> {
        let result = self.request(
            "eval",
            &format!(
                "(module {}) (expr {}) {}",
                quote(&self.module),
                quote(expr),
                root.map(|r| format!("(bind-root {})", quote(r)))
                    .unwrap_or_default()
            ),
        )?;
        if let Some(stderr) = field(&result, "stderr") {
            eprint!("{}", text(stderr));
        }
        Ok(format!(
            "{}=> {} : {}",
            field(&result, "stdout").map(text).unwrap_or_default(),
            field(&result, "value").map(text).unwrap_or_default(),
            field(&result, "ty").map(text).unwrap_or_default()
        ))
    }
    fn command(&mut self, input: &str, owned: bool) -> Result<(String, bool), String> {
        let (command, arg) = word(input);
        if matches!(
            command,
            "help" | "status" | "modules" | "roots" | "gc" | "quit" | "shutdown"
        ) && !arg.trim().is_empty()
        {
            return Err(format!(",{command} takes no arguments"));
        }
        if matches!(command, "module" | "release" | "inspect" | "doc")
            && arg.split_whitespace().count() > 1
        {
            return Err(format!(",{command} takes one argument"));
        }
        let result = match command {
            "help" => return Ok((HELP.into(), false)),
            "quit" | "shutdown" => {
                if owned || command == "shutdown" {
                    self.request("shutdown", "")?;
                }
                return Ok((String::new(), true));
            }
            "status" => {
                let status = self.refresh()?;
                return Ok((
                    format!(
                        "module {} {}",
                        self.module,
                        status.iter().map(render).collect::<Vec<_>>().join(" ")
                    ),
                    false,
                ));
            }
            "modules" => self.request("list-modules", "")?,
            "module" => {
                let name = required(arg.trim(), ",module <name>")?;
                let modules = self.request("list-modules", "")?;
                if !modules
                    .iter()
                    .flat_map(|s| list(s).iter())
                    .any(|m| field(list(m), "name").map(text).as_deref() == Some(name))
                {
                    return Err(format!("unknown module {name}"));
                }
                self.module = name.into();
                return Ok((format!("module {name}"), false));
            }
            "bind" => {
                let (name, expr) = word(arg);
                required(name, ",bind <name> <expr>")?;
                required(expr, ",bind <name> <expr>")?;
                return Ok((self.evaluate(expr, Some(name))?, false));
            }
            "release" | "inspect" => self.request(
                if command == "release" {
                    "release-root"
                } else {
                    "inspect-root"
                },
                &format!(
                    "(root {})",
                    quote(required(arg.trim(), ",release/inspect <root>")?)
                ),
            )?,
            "doc" => self.request(
                "describe-symbol",
                &format!(
                    "(module {}) (name {})",
                    quote(&self.module),
                    quote(required(arg.trim(), ",doc <symbol>")?)
                ),
            )?,
            "roots" => self.request("list-roots", "")?,
            "gc" => self.request("gc-revisions", "")?,
            "load" => {
                let path = required(arg.trim(), ",load <path>")?;
                let source = fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
                if self.candidate.is_some() {
                    // Loaded modules resolve to their existing source identity. A
                    // malformed startup source has no loaded module; retain its
                    // path so the repair replaces that file rather than adding one.
                    let module = crate::source_headers(&source).ok().map(|(name, _)| name);
                    let modules = self.request("list-modules", "")?;
                    let loaded = modules
                        .iter()
                        .flat_map(|s| list(s).iter())
                        .any(|m| field(list(m), "name").map(text) == module);
                    let key = if loaded {
                        module.as_deref().unwrap_or(path)
                    } else {
                        path
                    };
                    self.repair(
                        "repair-edit",
                        &format!("(edits (({} {})))", quote(key), quote(&source)),
                        None,
                    )?
                } else {
                    self.request(
                        "load-module",
                        &format!("(path {}) (source {})", quote(path), quote(&source)),
                    )?
                }
            }
            "repair" => {
                let (action, args) = word(arg);
                if matches!(action, "commit" | "shelve" | "discard") && !args.trim().is_empty() {
                    return Err(format!(",repair {action} takes no arguments"));
                }
                if matches!(action, "release" | "rebase") && args.split_whitespace().count() > 1 {
                    return Err(format!(",repair {action} takes one argument"));
                }
                match action {
                    "" => {
                        let id = self.candidate.clone().ok_or("no open repair candidate")?;
                        self.request("candidate-status", &format!("(candidate {id})"))?
                    }
                    "commit" => self.repair("repair-retry", "", None)?,
                    "release" => self.repair(
                        "repair-release-root",
                        &format!(
                            "(root {})",
                            quote(required(args, ",repair release <root>")?)
                        ),
                        None,
                    )?,
                    "replace" | "migrate" => {
                        let (root, expr) = word(args);
                        required(root, ",repair replace/migrate <root> <expr>")?;
                        required(expr, ",repair replace/migrate <root> <expr>")?;
                        let fields = if action == "migrate" {
                            // Find a top-level separator using source spans, never split strings or nested expressions.
                            let forms = sexp_scan::read(0, expr).map_err(|e| e.message)?;
                            let separator = forms
                                .iter()
                                .find(|f| f.atom() == Some("=>"))
                                .ok_or("usage: ,repair migrate <root> <extract> => <construct>")?;
                            let extract = required(
                                expr[..separator.span.start as usize].trim(),
                                "migration extract => construct",
                            )?;
                            let construct = required(
                                expr[separator.span.end as usize..].trim(),
                                "migration extract => construct",
                            )?;
                            format!(
                                "(extract {}) (expr {}) (bind \"old\")",
                                quote(extract),
                                quote(construct)
                            )
                        } else {
                            format!("(expr {})", quote(expr))
                        };
                        self.repair(
                            "repair-replace-root",
                            &format!(
                                "(root {}) (module {}) {fields}",
                                quote(root),
                                quote(&self.module)
                            ),
                            None,
                        )?
                    }
                    "shelve" => {
                        self.shelved = self.candidate.clone();
                        self.repair("repair-shelve", "", None)?
                    }
                    "discard" => self.repair("repair-discard", "", None)?,
                    "rebase" => {
                        let id = if args.is_empty() {
                            self.candidate.clone().or_else(|| self.shelved.clone())
                        } else {
                            Some(
                                args.parse::<u64>()
                                    .map_err(|_| "candidate id must be an unsigned integer")?
                                    .to_string(),
                            )
                        };
                        self.repair("repair-rebase", "", id)?
                    }
                    _ => return Err(format!("unknown repair command: {action}")),
                }
            }
            _ => return Err(format!("unknown comma-command: {command}; try ,help")),
        };
        Ok((
            result.iter().map(render).collect::<Vec<_>>().join(" "),
            false,
        ))
    }
}
fn incomplete(message: &str) -> bool {
    matches!(
        message,
        "unclosed delimiter" | "unterminated string" | "unterminated multiline string"
    )
}
const COMMANDS: &[&str] = &[
    ",help",
    ",status",
    ",module",
    ",modules",
    ",load",
    ",bind",
    ",release",
    ",roots",
    ",inspect",
    ",doc",
    ",gc",
    ",repair",
    ",quit",
    ",shutdown",
];
const REPAIRS: &[&str] = &[
    "commit", "release", "replace", "migrate", "shelve", "discard", "rebase",
];
const SPECIAL_FORMS: &[&str] = &[
    "define",
    "define-fn",
    "decl",
    "define-type",
    "define-record",
    "define-syntax",
    "syntax-rules",
    "let",
    "fn",
    "if",
    "match",
    "and",
    "or",
    "~>",
];

#[derive(Default)]
struct ReplHelper {
    modules: Vec<String>,
    roots: Vec<String>,
    symbols: Vec<String>,
}
impl rustyline::Helper for ReplHelper {}
impl rustyline::highlight::Highlighter for ReplHelper {}
impl rustyline::hint::Hinter for ReplHelper {
    type Hint = String;
}
impl rustyline::validate::Validator for ReplHelper {
    fn validate(
        &self,
        ctx: &mut rustyline::validate::ValidationContext<'_>,
    ) -> rustyline::Result<ValidationResult> {
        Ok(validate_input(ctx.input()))
    }
}

// Share expression selection with the piped reader without rewriting source.
fn expression_input(source: &str) -> &str {
    let source = source.trim_start();
    let Some(command) = source.strip_prefix(',') else {
        return source;
    };
    let (name, args) = word(command);
    match name {
        "bind" => word(args).1,
        "repair" => {
            let (action, args) = word(args);
            if matches!(action, "replace" | "migrate") {
                word(args).1
            } else {
                ""
            }
        }
        _ => "",
    }
}
fn validate_input(source: &str) -> ValidationResult {
    let expression = expression_input(source);
    match sexp_scan::read(0, expression) {
        Err(e) if incomplete(&e.message) => ValidationResult::Incomplete,
        Err(e) => ValidationResult::Invalid(Some(format!(
            "{} at {}..{}",
            e.message, e.span.start, e.span.end
        ))),
        Ok(_) => ValidationResult::Valid(None),
    }
}
impl rustyline::completion::Completer for ReplHelper {
    type Candidate = String;
    fn complete(
        &self,
        line: &str,
        pos: usize,
        _: &rustyline::Context<'_>,
    ) -> rustyline::Result<(usize, Vec<String>)> {
        let before = &line[..pos];
        let start = before
            .char_indices()
            .rev()
            .find(|(_, c)| c.is_whitespace() || "()[];\"".contains(*c))
            .map_or(0, |(i, c)| i + c.len_utf8());
        let prefix = &before[start..];
        let words: Vec<_> = before[..start].split_whitespace().collect();
        let mut choices: Vec<&str> = match words.as_slice() {
            [] if prefix.starts_with(',') => COMMANDS.to_vec(),
            [",repair"] => REPAIRS.to_vec(),
            [",module"] => self.modules.iter().map(String::as_str).collect(),
            [",inspect" | ",release"] | [",repair", "release" | "replace" | "migrate"] => {
                self.roots.iter().map(String::as_str).collect()
            }
            _ => {
                let code = !before.trim_start().starts_with(',')
                    || matches!(
                        words.as_slice(),
                        [",doc"] | [",bind", _, ..] | [",repair", "replace" | "migrate", _, ..]
                    );
                if code {
                    self.symbols
                        .iter()
                        .chain(&self.roots)
                        .map(String::as_str)
                        .chain(SPECIAL_FORMS.iter().copied())
                        .collect()
                } else {
                    Vec::new()
                }
            }
        };
        // Literal prefix matching keeps qualified namespaces exact.
        choices.retain(|name| name.starts_with(prefix));
        choices.sort_unstable();
        choices.dedup();
        Ok((start, choices.into_iter().map(str::to_owned).collect()))
    }
}
impl ReplHelper {
    fn refresh(&mut self, client: &mut Client) {
        fn names(response: Result<Vec<Sexp>, String>, key: &str) -> Vec<String> {
            response
                .unwrap_or_default()
                .iter()
                .flat_map(|s| list(s).iter())
                .filter_map(|item| field(list(item), key))
                .map(text)
                .collect()
        }
        self.modules = names(client.request("list-modules", ""), "name");
        self.roots = names(client.request("list-roots", ""), "name");
        self.symbols = names(
            client.request(
                "completions",
                &format!("(module {}) (prefix \"\")", quote(&client.module)),
            ),
            "label",
        );
    }
}

// Injection keeps environment-dependent precedence tests isolated from other tests.
fn history_path(mut env: impl FnMut(&str) -> Option<std::ffi::OsString>) -> Option<PathBuf> {
    let mut nonempty = |name| env(name).filter(|s| !s.is_empty());
    if nonempty("GNEISS_NO_HISTORY").is_some_and(|s| s != "0") {
        return None;
    }
    if let Some(path) = nonempty("GNEISS_HISTORY_FILE") {
        return Some(path.into());
    }
    let base = nonempty("XDG_STATE_HOME").map(PathBuf::from).or_else(|| {
        nonempty("HOME").map(|home| {
            PathBuf::from(home).join(if cfg!(target_os = "macos") {
                "Library/Application Support"
            } else {
                ".local/state"
            })
        })
    })?;
    Some(base.join("gneiss/repl_history"))
}
struct TerminalInput {
    editor: rustyline::Editor<ReplHelper, rustyline::history::DefaultHistory>,
    history: Option<PathBuf>,
}
impl TerminalInput {
    fn new(client: &mut Client, history: Option<PathBuf>) -> Result<Self, String> {
        let config = rustyline::Config::builder()
            .edit_mode(rustyline::EditMode::Emacs)
            .build();
        let mut editor = rustyline::Editor::with_config(config).map_err(|e| e.to_string())?;
        let mut helper = ReplHelper::default();
        helper.refresh(client);
        editor.set_helper(Some(helper));
        if let Some(path) = &history {
            let _ = editor.load_history(path);
        }
        Ok(Self { editor, history })
    }
    fn save(&mut self) {
        if let Some(path) = &self.history {
            if let Some(parent) = path.parent() {
                let _ = fs::create_dir_all(parent);
            }
            let _ = self.editor.save_history(path);
        }
    }
}
impl Drop for TerminalInput {
    fn drop(&mut self) {
        self.save();
    }
}

pub(crate) fn run(
    transport: Box<dyn Transport>,
    owned: bool,
    initial_module: Option<String>,
) -> Result<i64, String> {
    let mut client = Client {
        transport,
        id: 0,
        module: "user".into(),
        generation: "1".into(),
        candidate: None,
        shelved: None,
    };
    client.refresh()?;
    let modules = client.request("list-modules", "")?;
    let names: Vec<_> = modules
        .iter()
        .flat_map(|s| list(s).iter())
        .filter_map(|m| field(list(m), "name"))
        .map(text)
        .collect();
    if let Some(module) = initial_module.filter(|module| names.contains(module)) {
        client.module = module;
    }
    if !names.contains(&client.module) {
        client.module = names.first().cloned().unwrap_or_else(|| "user".into());
    }
    if client.candidate.is_some() {
        println!("{}", client.command("repair", owned)?.0);
    }
    let stdin = io::stdin();
    let mut terminal = if stdin.is_terminal() {
        Some(TerminalInput::new(
            &mut client,
            history_path(|name| std::env::var_os(name)),
        )?)
    } else {
        None
    };
    let mut reader = stdin.lock();
    let mut buffer = String::new();
    loop {
        let mut line = String::new();
        let eof = if let Some(terminal) = &mut terminal {
            match terminal.editor.readline(&client.prompt(false)) {
                Ok(entry) => {
                    let _ = terminal.editor.add_history_entry(entry.as_str());
                    line = entry;
                    false
                }
                Err(ReadlineError::Interrupted) => {
                    buffer.clear();
                    continue;
                }
                Err(ReadlineError::Eof) => true,
                Err(error) => return Err(error.to_string()),
            }
        } else {
            reader.read_line(&mut line).map_err(|e| e.to_string())? == 0
        };
        if eof {
            if !buffer.is_empty() {
                println!("error: incomplete input at EOF");
            }
            if owned {
                client.request("shutdown", "")?;
            }
            break;
        }
        buffer.push_str(&line);
        let source = buffer.trim_start();
        let expression = expression_input(source);
        match sexp_scan::read(0, expression) {
            Err(e) if incomplete(&e.message) => continue,
            Err(e) => {
                println!("error: {} at {}..{}", e.message, e.span.start, e.span.end);
                buffer.clear();
                continue;
            }
            Ok(_) => (),
        }
        let outcome = if let Some(command) = source.strip_prefix(',') {
            client.command(command.trim_end_matches(['\n', '\r']), owned)
        } else {
            let forms = sexp_scan::read(0, source).map_err(|e| e.message)?;
            if forms.is_empty() {
                buffer.clear();
                continue;
            }
            let named = forms.iter().all(|f| matches!(&f.kind, sexp_scan::SexpKind::List(_, xs) if matches!(xs.first().and_then(|x| x.atom()), Some("define" | "define-fn" | "decl" | "define-type" | "define-record"))));
            if named {
                let fields = format!(
                    "(module {}) (source {})",
                    quote(&client.module),
                    quote(source)
                );
                let result = if client.candidate.is_some() {
                    client.repair("repair-define-form", &fields, None)
                } else {
                    client.request("define-form", &fields)
                };
                result.map(|r| (r.iter().map(render).collect::<Vec<_>>().join(" "), false))
            } else {
                client.evaluate(source, None).map(|s| (s, false))
            }
        };
        match outcome {
            Ok((output, stop)) => {
                if !output.is_empty() {
                    println!("{output}");
                }
                if stop {
                    break;
                }
            }
            Err(error) => println!("error: {error}"),
        }
        client.refresh()?;
        if let Some(terminal) = &mut terminal {
            terminal
                .editor
                .helper_mut()
                .expect("REPL helper")
                .refresh(&mut client);
        }
        buffer.clear();
    }
    Ok(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn validation_preserves_incomplete_and_invalid_drafts() {
        for source in [
            "(",
            "\"unfinished",
            "\"\"\"multiline",
            ",bind x (+ 1\n",
            ",repair replace x (",
            ",repair migrate x (f x) => (Box\n",
        ] {
            assert!(
                matches!(validate_input(source), ValidationResult::Incomplete),
                "{source:?}"
            );
        }
        for (source, expected) in [
            (")", "mismatched closing delimiter at 0..1"),
            ("([)]", "mismatched closing delimiter at 2..3"),
        ] {
            assert!(
                matches!(validate_input(source), ValidationResult::Invalid(Some(message)) if message == expected)
            );
        }
        for source in [
            "(+ 1 2)",
            ",help",
            ",module user",
            ",bind x (+ 1\n2)",
            ",repair migrate x (f x) => (Box old)",
            "(#\\) \"[\") ; )",
        ] {
            assert!(
                matches!(validate_input(source), ValidationResult::Valid(None)),
                "{source:?}"
            );
        }
    }

    #[test]
    fn completion_contexts_and_exact_namespaces() {
        use rustyline::completion::Completer;
        let helper = ReplHelper {
            modules: vec!["user".into(), "app".into()],
            roots: vec!["saved".into()],
            symbols: vec![
                "str.len".into(),
                "str=".into(),
                "other.str.len".into(),
                "answer".into(),
            ],
        };
        let history = rustyline::history::DefaultHistory::new();
        let context = rustyline::Context::new(&history);
        for (source, expected) in [
            (",he", vec![",help"]),
            (",repair ", REPAIRS.to_vec()),
            (",module a", vec!["app"]),
            (",inspect ", vec!["saved"]),
            (",release s", vec!["saved"]),
            (",repair migrate ", vec!["saved"]),
            (",repair replace s", vec!["saved"]),
            (",repair release ", vec!["saved"]),
            ("(ans", vec!["answer"]),
            ("(str.", vec!["str.len"]),
            (",bind value (str.", vec!["str.len"]),
            (",repair replace saved (str.", vec!["str.len"]),
            (",repair migrate saved (f saved) => (str.", vec!["str.len"]),
            (
                "(defi",
                vec![
                    "define",
                    "define-fn",
                    "define-record",
                    "define-syntax",
                    "define-type",
                ],
            ),
        ] {
            let (start, actual) = helper.complete(source, source.len(), &context).unwrap();
            let mut expected = expected;
            expected.sort_unstable();
            assert_eq!(actual, expected, "{source}");
            assert!(actual.iter().all(|name| name.starts_with(&source[start..])));
        }
        let (start, actual) = helper.complete("(str.le trailing)", 7, &context).unwrap();
        assert_eq!(start, 1);
        assert_eq!(actual, ["str.len"]);
    }

    #[test]
    fn history_environment_precedence() {
        fn path(vars: &[(&str, &str)]) -> Option<PathBuf> {
            history_path(|name| {
                vars.iter()
                    .find(|(key, _)| *key == name)
                    .map(|(_, value)| value.into())
            })
        }
        assert_eq!(
            path(&[
                ("GNEISS_NO_HISTORY", "yes"),
                ("GNEISS_HISTORY_FILE", "/custom")
            ]),
            None
        );
        assert_eq!(
            path(&[
                ("GNEISS_NO_HISTORY", "0"),
                ("GNEISS_HISTORY_FILE", "/custom")
            ]),
            Some("/custom".into())
        );
        assert_eq!(
            path(&[("GNEISS_HISTORY_FILE", ""), ("XDG_STATE_HOME", "/state")]),
            Some("/state/gneiss/repl_history".into())
        );
        let fallback = if cfg!(target_os = "macos") {
            "/home/Library/Application Support/gneiss/repl_history"
        } else {
            "/home/.local/state/gneiss/repl_history"
        };
        assert_eq!(path(&[("HOME", "/home")]), Some(fallback.into()));
        assert_eq!(path(&[]), None);
    }

    #[test]
    fn persistent_history_round_trip_keeps_multiline_entries() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        struct Temp(PathBuf);
        impl Drop for Temp {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }
        let dir = Temp(std::env::temp_dir().join(format!(
            "gneiss-history-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        )));
        let path = dir.0.join("nested/history");
        let mut terminal = TerminalInput {
            editor: rustyline::Editor::new().unwrap(),
            history: Some(path.clone()),
        };
        terminal.editor.add_history_entry("(+ 1\n 2)").unwrap();
        terminal.editor.add_history_entry(",bind value 3").unwrap();
        terminal.save();
        let mut loaded =
            rustyline::Editor::<ReplHelper, rustyline::history::DefaultHistory>::new().unwrap();
        loaded.load_history(&path).unwrap();
        assert_eq!(
            loaded.history().iter().collect::<Vec<_>>(),
            ["(+ 1\n 2)", ",bind value 3"]
        );
        drop(terminal);
    }

    struct UnusedTransport;
    impl Transport for UnusedTransport {
        fn request(&mut self, _: &str) -> Result<String, String> {
            panic!("prompt must not issue requests")
        }
    }
    #[test]
    fn interactive_prompts_include_module_generation_candidate_and_continuation() {
        let mut client = Client {
            transport: Box::new(UnusedTransport),
            id: 0,
            module: "user".into(),
            generation: "1".into(),
            candidate: None,
            shelved: None,
        };
        assert_eq!(client.prompt(false), "user[g1]> ");
        client.module = "app".into();
        client.generation = "3".into();
        client.candidate = Some("2".into());
        assert_eq!(client.prompt(false), "app[g3 c#2]> ");
        assert_eq!(client.prompt(true), "... ");
    }
}
