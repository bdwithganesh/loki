//! `run_code`: JavaScript without network, clock tricks or access to the computer. A
//! program sees the files of its folder and nothing else.
//!
//! The interpreter runs in a process of its own ([`Sandbox::Process`]), so that a program
//! that never ends or fills the memory only ends itself.

use std::cell::RefCell;
use std::io::{Read, Write};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::rc::Rc;
use std::time::{Duration, Instant};

use boa_engine::context::HostHooks;
use boa_engine::object::ObjectInitializer;
use boa_engine::property::Attribute;
use boa_engine::Source;
use boa_engine::{js_string, Context, JsArgs, JsNativeError, JsResult, JsValue, NativeFunction};
use serde::{Deserialize, Serialize};

use super::files::Folder;

/// Longest run of a program.
const TIME: Duration = Duration::from_secs(20);
/// The same for reading a program without running it. Brackets that are never closed take
/// the parser very long, and very many of them more stack than there is.
const READING_TIME: Duration = Duration::from_secs(3);
/// Memory at which a program is ended.
const MEMORY: u64 = 1 << 30;
/// Characters a program may print.
const OUTPUT: usize = 200_000;

/// Where programs run.
#[derive(Debug, Clone)]
pub enum Sandbox {
    /// In this process: for tests, and programs that embed the crate.
    Here,
    /// In a new process of the program at this path, which calls [`serve_sandbox`] when
    /// its first argument is [`SANDBOX_ARGUMENT`].
    Process(PathBuf),
}

pub const SANDBOX_ARGUMENT: &str = "__run-code";

#[derive(Debug, Serialize, Deserialize)]
struct Program {
    task: Task,
    code: String,
    folder: Option<PathBuf>,
    /// The program may change files of the folder.
    writes: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
enum Task {
    Run,
    /// Tell the first syntax error, or nothing.
    Check,
    /// See [`mend`].
    Mend,
}

/// What a program printed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Printed {
    pub ok: bool,
    pub text: String,
}

impl Sandbox {
    /// Run `code` with the files of `folder`, which it may change if `writes`.
    pub fn run(&self, code: &str, folder: Option<&Folder>, writes: bool) -> Printed {
        self.start(Program {
            task: Task::Run,
            code: code.to_owned(),
            folder: folder.map(|folder| folder.root().to_owned()),
            writes,
        })
    }

    /// The first syntax error of a script or module, if it has one.
    pub fn syntax_error(&self, code: &str) -> Option<String> {
        let checked = self.start(Program::reading(Task::Check, code));
        (!checked.ok || !checked.text.is_empty()).then_some(checked.text)
    }

    /// The code without mistakes that come from writing it into JSON.
    pub fn mend(&self, code: &str) -> String {
        let mended = self.start(Program::reading(Task::Mend, code));
        if mended.ok {
            mended.text
        } else {
            code.to_owned()
        }
    }

    fn start(&self, program: Program) -> Printed {
        match self {
            // Deeply nested values need a large stack.
            Self::Here => std::thread::Builder::new()
                .stack_size(64 << 20)
                .spawn(move || program.work())
                .map(|thread| thread.join())
                .unwrap_or_else(|_| Ok(failed("The program could not be started.")))
                .unwrap_or_else(|_| failed("The interpreter failed on this program.")),
            Self::Process(exe) => {
                run_process(exe, &program).unwrap_or_else(|error| failed(&error.to_string()))
            }
        }
    }
}

impl Program {
    fn reading(task: Task, code: &str) -> Self {
        Self {
            task,
            code: code.to_owned(),
            folder: None,
            writes: false,
        }
    }

    fn work(&self) -> Printed {
        let good = |text| Printed { ok: true, text };
        match self.task {
            Task::Run => interpret(self),
            Task::Check => good(syntax_error(&self.code).unwrap_or_default()),
            Task::Mend => good(mend(&self.code)),
        }
    }
}

fn failed(text: &str) -> Printed {
    Printed {
        ok: false,
        text: text.to_owned(),
    }
}

fn run_process(exe: &PathBuf, program: &Program) -> std::io::Result<Printed> {
    let mut command = Command::new(exe);
    command
        .arg(SANDBOX_ARGUMENT)
        .env_clear()
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    // Windows cannot load its libraries without this one.
    if let Some(root) = std::env::var_os("SystemRoot") {
        command.env("SystemRoot", root);
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        command.creation_flags(CREATE_NO_WINDOW);
    }
    let time = match program.task {
        Task::Run => TIME,
        Task::Check | Task::Mend => READING_TIME,
    };
    let mut child = command.spawn()?;
    let mut input = child.stdin.take().expect("piped");
    let mut output = child.stdout.take().expect("piped");
    let program = serde_json::to_vec(program)?;
    let writer = std::thread::spawn(move || input.write_all(&program));
    let reader = std::thread::spawn(move || {
        let mut all = Vec::new();
        output.read_to_end(&mut all).map(|_| all)
    });
    let started = Instant::now();
    let status = loop {
        if let Some(status) = child.try_wait()? {
            break Some(status);
        }
        if started.elapsed() > time {
            child.kill()?;
            child.wait()?;
            break None;
        }
        std::thread::sleep(Duration::from_millis(4));
    };
    let _ = writer.join();
    let printed = reader.join().ok().and_then(Result::ok).unwrap_or_default();
    Ok(match status {
        None if time < TIME => failed("The program cannot be read. Are all brackets closed?"),
        None => failed(&format!(
            "Stopped: the program ran longer than {} seconds.",
            TIME.as_secs()
        )),
        Some(status) if status.code() == Some(MEMORY_EXIT) => {
            failed("Stopped: the program needed more than 1 GB of memory.")
        }
        Some(_) => serde_json::from_slice(&printed)
            .unwrap_or_else(|_| failed("The interpreter failed on this program.")),
    })
}

const MEMORY_EXIT: i32 = 77;

/// The other end of [`Sandbox::Process`]: read a program, run it, write what it printed.
pub fn serve_sandbox() {
    std::thread::spawn(|| loop {
        if memory_in_use().is_some_and(|bytes| bytes > MEMORY) {
            std::process::exit(MEMORY_EXIT);
        }
        std::thread::sleep(Duration::from_millis(20));
    });
    let mut input = Vec::new();
    let read = std::io::stdin().read_to_end(&mut input);
    let printed = match read.ok().and_then(|_| serde_json::from_slice(&input).ok()) {
        Some(program) => Sandbox::Here.start(program),
        None => failed("The program could not be read."),
    };
    let _ = serde_json::to_writer(std::io::stdout().lock(), &printed);
}

/// Memory that this process holds.
#[cfg(windows)]
fn memory_in_use() -> Option<u64> {
    #[repr(C)]
    #[derive(Default)]
    struct Counters {
        size: u32,
        page_faults: u32,
        sizes: [usize; 8],
    }
    extern "system" {
        fn GetCurrentProcess() -> isize;
        fn K32GetProcessMemoryInfo(process: isize, counters: *mut Counters, size: u32) -> i32;
    }
    let size = std::mem::size_of::<Counters>() as u32;
    let mut counters = Counters {
        size,
        ..Counters::default()
    };
    // SAFETY: the structure has the layout of PROCESS_MEMORY_COUNTERS and tells its size.
    let done = unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, size) };
    // The last two are the committed memory and its peak.
    (done != 0).then_some(counters.sizes[6] as u64)
}

#[cfg(target_os = "linux")]
fn memory_in_use() -> Option<u64> {
    let pages = std::fs::read_to_string("/proc/self/statm").ok()?;
    let resident: u64 = pages.split(' ').nth(1)?.parse().ok()?;
    Some(resident * 4096)
}

#[cfg(not(any(windows, target_os = "linux")))]
fn memory_in_use() -> Option<u64> {
    None
}

/// What the functions of a program share.
#[derive(Clone, Default)]
struct Host {
    printed: Rc<RefCell<String>>,
    folder: Option<Rc<Folder>>,
    writes: bool,
}

thread_local! {
    /// Every program has a thread of its own.
    static HOST: RefCell<Host> = RefCell::default();
}

fn host() -> Host {
    HOST.with_borrow(Host::clone)
}

/// Dates without a time zone: programs that mix `getDay` and `getUTCDay` are right as well.
struct Hooks;

impl HostHooks for Hooks {
    fn local_timezone_offset_seconds(&self, _: i64) -> i32 {
        0
    }
}

/// Functions that are easier to write in JavaScript.
const PRELUDE: &str = r#"
globalThis.lines = path => read(path).split(/\r?\n/);
globalThis.csv = path => {
  const text = read(path).replace(/^\ufeff/, '');
  const first = text.split('\n', 1)[0];
  const mark = [',', ';', '\t', '|'].reduce((a, b) => first.split(b).length > first.split(a).length ? b : a);
  const rows = [[]];
  let field = '', quoted = false;
  const next = () => { rows[rows.length - 1].push(field); field = ''; };
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (quoted) {
      if (c !== '"') field += c;
      else if (text[i + 1] === '"') { field += '"'; i++; }
      else quoted = false;
    } else if (c === '"' && field === '') quoted = true;
    else if (c === mark) next();
    else if (c === '\n') { next(); rows.push([]); }
    else if (c !== '\r') field += c;
  }
  next();
  const [names, ...data] = rows.filter(row => row.length > 1 || row[0] !== '');
  const value = text => /^-?(0|[1-9]\d*)(\.\d+)?$/.test(text.trim()) ? Number(text) : text;
  return data.map(row => Object.fromEntries((names || []).map((name, i) => [name.trim(), value(row[i] ?? '')])));
};
// What programs expect to be there, and dates without the usual traps.
const each = (list, by) => [...list].map(typeof by === 'string' ? item => item[by] : by || (item => item));
const extreme = (all, by, sign) => {
  const list = Array.isArray(all) ? all : Object.entries(all);
  const values = each(list, by || (item => Array.isArray(item) ? item[1] : item));
  let best = 0;
  values.forEach((value, i) => { if (sign * value > sign * values[best]) best = i; });
  return list[best];
};
const day = date => {
  const time = date instanceof Date ? date.getTime() : Date.parse(date);
  if (Number.isNaN(time)) throw new TypeError(`'${date}' is not a date. Write it like 2024-01-31.`);
  return Math.floor(time / 864e5);
};
Object.assign(globalThis, {
  sum: (list, by) => each(list, by).reduce((a, b) => a + b, 0),
  // The entry with the highest or lowest value, of a list or of what `totals` gives.
  top: (all, by) => extreme(all, by, 1),
  bottom: (all, by) => extreme(all, by, -1),
  totals: (list, key, by) => {
    const all = new Map(), of = typeof key === 'string' ? row => row[key] : key;
    const value = typeof by === 'string' ? row => row[by] : by || (() => 1);
    for (const row of list) all.set(of(row), (all.get(of(row)) || 0) + value(row));
    return Object.fromEntries([...all].sort((a, b) => b[1] - a[1]));
  },
  mean: (list, by) => sum(list, by) / [...list].length,
  median: (list, by) => {
    const sorted = each(list, by).sort((a, b) => a - b), half = sorted.length >> 1;
    return sorted.length % 2 ? sorted[half] : (sorted[half - 1] + sorted[half]) / 2;
  },
  isPrime: n => {
    n = Number(n);
    if (n < 2 || n % 1) return false;
    for (let d = 2; d * d <= n; d++) if (n % d === 0) return false;
    return true;
  },
  gcd: (a, b) => { while (b) [a, b] = [b, a % b]; return a < 0 ? -a : a; },
  lcm: (a, b) => a / gcd(a, b) * b,
  factorial: n => { let all = 1n; for (let i = 2n; i <= BigInt(n); i++) all *= i; return all; },
  powmod: (base, power, by) => {
    let all = 1n, step = BigInt(base) % BigInt(by);
    for (let left = BigInt(power); left > 0n; left >>= 1n) {
      if (left & 1n) all = all * step % BigInt(by);
      step = step * step % BigInt(by);
    }
    return all;
  },
  daysBetween: (from, to) => day(to) - day(from),
  addDays: (date, days) => new Date((day(date) + days) * 864e5).toISOString().slice(0, 10),
  weekday: date => ['Thursday', 'Friday', 'Saturday', 'Sunday', 'Monday', 'Tuesday', 'Wednesday'][((day(date) % 7) + 7) % 7],
});
// The interpreter has no languages; programs mostly want the American form.
{
  const MONTHS = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September',
    'October', 'November', 'December'];
  const two = n => String(n).padStart(2, '0');
  const part = (value, name, kind) => kind === 'short' ? name.slice(0, 3) : kind === 'long' ? name
    : kind === '2-digit' ? two(value) : String(value);
  const time = date => `${(date.getHours() % 12) || 12}:${two(date.getMinutes())}:${two(date.getSeconds())} ${date.getHours() < 12 ? 'AM' : 'PM'}`;
  const form = (date, options = {}) => {
    if (Number.isNaN(date.getTime())) return 'Invalid Date';
    const { weekday: day, year, month, day: of } = options;
    const name = day && part(0, weekday(date), day);
    if (!year && !month && !of) return name || `${date.getMonth() + 1}/${date.getDate()}/${date.getFullYear()}`;
    const numbers = !month || month === 'numeric' || month === '2-digit';
    const parts = [month && part(date.getMonth() + 1, MONTHS[date.getMonth()], month),
      of && part(date.getDate(), '', of), year && (year === '2-digit' ? two(date.getFullYear() % 100) : String(date.getFullYear()))];
    const text = numbers ? parts.filter(Boolean).join('/')
      : [parts.slice(0, 2).filter(Boolean).join(' '), parts[2]].filter(Boolean).join(of ? ', ' : ' ');
    return name ? `${name}, ${text}` : text;
  };
  const group = (number, options = {}) => {
    const least = options.minimumFractionDigits ?? (options.style === 'currency' ? 2 : 0);
    const most = options.maximumFractionDigits ?? Math.max(least, options.style === 'currency' ? 2 : 3);
    if (typeof number === 'bigint') return String(number).replace(/\B(?=(\d{3})+$)/g, ',');
    if (!Number.isFinite(number)) return String(number);
    if (options.style === 'percent') return `${group(number * 100, { maximumFractionDigits: options.maximumFractionDigits ?? 0 })}%`;
    let [whole, after = ''] = Math.abs(number).toFixed(Math.min(most, 20)).split('.');
    while (after.length > least && after.endsWith('0')) after = after.slice(0, -1);
    if (options.useGrouping !== false) whole = whole.replace(/\B(?=(\d{3})+$)/g, ',');
    const sign = number < 0 ? '-' : '';
    const money = options.style === 'currency' ? { USD: '$', EUR: '€', GBP: '£', INR: '₹', JPY: '¥' }[options.currency] ?? `${options.currency} ` : '';
    return `${sign}${money}${whole}${after && `.${after}`}`;
  };
  const define = (type, name, value) => Object.defineProperty(type.prototype, name, { value, configurable: true, writable: true });
  define(Date, 'toLocaleDateString', function (_, options) { return form(this, options); });
  define(Date, 'toLocaleTimeString', function () { return time(this); });
  define(Date, 'toLocaleString', function (_, options) { return options ? form(this, options) : `${form(this)}, ${time(this)}`; });
  define(Number, 'toLocaleString', function (_, options) { return group(Number(this), options); });
  define(BigInt, 'toLocaleString', function () { return group(BigInt(this)); });
  globalThis.Intl ??= {
    NumberFormat: class { constructor(_, options) { this.options = options; } format(number) { return group(number, this.options); } },
    DateTimeFormat: class {
      constructor(_, options) { this.options = options; }
      format(date) { return form(date ?? new Date(), this.options); }
      resolvedOptions() { return { timeZone: 'UTC', locale: 'en-US' }; }
    },
  };
}
// Models write the regular expression for line ends as a text.
const split = String.prototype.split;
String.prototype.split = function (by, limit) {
  return split.call(this, by === '\r?\n' || by === '\\r?\\n' ? /\r?\n/ : by, limit);
};
"#;

fn interpret(program: &Program) -> Printed {
    let printed = Rc::new(RefCell::new(String::new()));
    let folder = program.folder.as_ref();
    let host = Host {
        printed: Rc::clone(&printed),
        folder: folder.and_then(|root| Folder::open(root).ok()).map(Rc::new),
        writes: program.writes,
    };
    let mut context = Context::builder()
        .host_hooks(Rc::new(Hooks))
        .build()
        .unwrap_or_default();
    context
        .runtime_limits_mut()
        .set_loop_iteration_limit(60_000_000);
    context.runtime_limits_mut().set_recursion_limit(4000);
    HOST.set(host);
    let result = prepare(&mut context).and_then(|()| {
        // Only functions may wait for a promise.
        let waits = program.code.contains("await ");
        let code = if waits {
            format!("(async () => {{\n{}\n}})()", program.code)
        } else {
            program.code.clone()
        };
        let value = context.eval(Source::from_bytes(&code))?;
        context.run_jobs()?;
        match value.as_promise().map(|promise| promise.state()) {
            Some(boa_engine::builtins::promise::PromiseState::Rejected(error)) => {
                Err(boa_engine::JsError::from_opaque(error))
            }
            Some(boa_engine::builtins::promise::PromiseState::Fulfilled(value)) => Ok(value),
            _ => Ok(value),
        }
    });
    let mut text = printed.take();
    let ok = match result {
        Ok(value) => {
            // Like a console, but only for programs that print nothing themselves.
            if text.is_empty() && !value.is_undefined() {
                text = show(&value, &mut context);
            }
            true
        }
        Err(error) => {
            if !text.is_empty() && !text.ends_with('\n') {
                text.push('\n');
            }
            text.push_str(&explain(&error.to_string(), &program.code));
            false
        }
    };
    Printed { ok, text }
}

/// The message of an error, with help for the usual mistakes.
fn explain(error: &str, code: &str) -> String {
    let python = [
        "def ",
        "import ",
        "print(f",
        "elif ",
        "for i in ",
        "None",
        "len(",
    ];
    // No line of JavaScript that begins like this ends with a colon.
    let heads = [
        "for ", "if ", "while ", "with ", "def ", "elif ", "else:", "try:",
    ];
    let is_head = |line: &str| {
        let line = line.trim();
        line.ends_with(':') && heads.iter().any(|head| line.starts_with(head))
    };
    let looks_like_python = code.lines().any(is_head)
        || !code.contains(';')
            && !code.contains("=>")
            && !code.contains("function")
            && python.iter().any(|sign| code.contains(sign));
    if looks_like_python {
        return format!(
            "{error}\nThis tool runs JavaScript, not Python. Write the same in JavaScript, with \
             loops like: for (const [name, price] of rows) {{ print(name, price * 2); }}"
        );
    }
    if error.contains("require") || error.contains("fetch") || error.contains("document") {
        return format!(
            "{error}\nThere are no modules, no network and no page here: only plain JavaScript, print(...), read(path), write(path, text) and files()."
        );
    }
    if error.contains("is not defined") {
        return format!(
            "{error}\nEach program starts from nothing: what an earlier one has defined is gone. Define it here again."
        );
    }
    error.to_owned()
}

/// A value as a console shows it.
fn show(value: &JsValue, context: &mut Context) -> String {
    if let Some(text) = value.as_string() {
        return text.to_std_string_escaped();
    }
    if value.is_object() && !value.as_object().is_some_and(|object| object.is_callable()) {
        // Shorter than the inspection of the interpreter, and data in most cases.
        let error = value
            .as_object()
            .is_some_and(|object| object.is::<boa_engine::builtins::error::Error>());
        if !error {
            if let Ok(Some(text)) = stringify(value, context) {
                return text;
            }
        }
    }
    match value.to_string(context) {
        Ok(text) if !value.is_object() => text.to_std_string_escaped(),
        _ => value.display().to_string(),
    }
}

/// `JSON.stringify`, which has nothing to say about some values.
fn stringify(value: &JsValue, context: &mut Context) -> JsResult<Option<String>> {
    let json = context.global_object().get(js_string!("JSON"), context)?;
    let function = json
        .to_object(context)?
        .get(js_string!("stringify"), context)?;
    let Some(function) = function.as_callable() else {
        return Ok(None);
    };
    let text = function.call(&json, &[value.clone()], context)?;
    Ok(text.as_string().map(|text| text.to_std_string_escaped()))
}

fn print(_: &JsValue, args: &[JsValue], context: &mut Context) -> JsResult<JsValue> {
    let parts: Vec<String> = args.iter().map(|arg| show(arg, context)).collect();
    let host = host();
    let mut printed = host.printed.borrow_mut();
    if printed.len() > OUTPUT {
        let limit = JsNativeError::range().with_message("The program prints too much.");
        return Err(limit.into());
    }
    printed.push_str(&parts.join(" "));
    printed.push('\n');
    Ok(JsValue::undefined())
}

fn file_error(message: impl std::fmt::Display) -> boa_engine::JsError {
    JsNativeError::error()
        .with_message(message.to_string())
        .into()
}

fn folder_of(host: &Host) -> JsResult<Rc<Folder>> {
    let missing = || file_error("There are no files in this conversation.");
    host.folder.clone().ok_or_else(missing)
}

fn read(_: &JsValue, args: &[JsValue], context: &mut Context) -> JsResult<JsValue> {
    let path = args.get_or_undefined(0).to_string(context)?;
    let text = folder_of(&host())?.read(&path.to_std_string_escaped());
    Ok(js_string!(text.map_err(file_error)?).into())
}

fn write(_: &JsValue, args: &[JsValue], context: &mut Context) -> JsResult<JsValue> {
    let host = host();
    let path = args.get_or_undefined(0).to_string(context)?;
    let text = show(args.get_or_undefined(1), context);
    if !host.writes {
        return Err(file_error(
            "Programs cannot change the files of the user. Use write_file.",
        ));
    }
    let folder = folder_of(&host)?;
    let done = folder.write(&path.to_std_string_escaped(), &text);
    done.map(|_| JsValue::undefined()).map_err(file_error)
}

fn files(_: &JsValue, _: &[JsValue], context: &mut Context) -> JsResult<JsValue> {
    let names = folder_of(&host())?.list().into_iter();
    let names = names.map(|file| js_string!(file.path).into());
    let names: Vec<JsValue> = names.collect();
    Ok(boa_engine::object::builtins::JsArray::from_iter(names, context).into())
}

fn prepare(context: &mut Context) -> JsResult<()> {
    type Function = fn(&JsValue, &[JsValue], &mut Context) -> JsResult<JsValue>;
    // The names that models use, although only the first of each is explained to them.
    let functions: [(&str, usize, Function); 10] = [
        ("print", 1, print),
        ("read", 1, read),
        ("readFile", 1, read),
        ("readFileSync", 1, read),
        ("read_file", 1, read),
        ("write", 2, write),
        ("writeFileSync", 2, write),
        ("write_file", 2, write),
        ("files", 0, files),
        ("list_files", 0, files),
    ];
    for (name, args, function) in functions {
        let function = NativeFunction::from_fn_ptr(function);
        context.register_global_callable(js_string!(name), args, function)?;
    }
    let mut console = ObjectInitializer::new(context);
    for name in ["log", "error", "warn", "info", "debug", "table"] {
        console.function(NativeFunction::from_fn_ptr(print), js_string!(name), 1);
    }
    let console = console.build();
    context.register_global_property(js_string!("console"), console, Attribute::all())?;
    let mut fs = ObjectInitializer::new(context);
    fs.function(
        NativeFunction::from_fn_ptr(read),
        js_string!("readFileSync"),
        1,
    );
    fs.function(
        NativeFunction::from_fn_ptr(write),
        js_string!("writeFileSync"),
        2,
    );
    fs.function(
        NativeFunction::from_fn_ptr(files),
        js_string!("readdirSync"),
        1,
    );
    let fs = fs.build();
    context.register_global_property(js_string!("fs"), fs, Attribute::all())?;
    let require = NativeFunction::from_fn_ptr(require);
    context.register_global_callable(js_string!("require"), 1, require)?;
    // In a block, so that its names are not taken.
    let prelude = format!("{{{PRELUDE}}}");
    context.eval(Source::from_bytes(&prelude)).map(|_| ())
}

/// `require('fs')`, the one module that there is.
fn require(_: &JsValue, args: &[JsValue], context: &mut Context) -> JsResult<JsValue> {
    let name = args.get_or_undefined(0).to_string(context)?;
    let name = name.to_std_string_escaped();
    if name.trim_start_matches("node:") == "fs" {
        return context.global_object().get(js_string!("fs"), context);
    }
    Err(file_error(format!("There is no module '{name}'.")))
}

/// Code that was written into JSON often comes out with its texts broken into lines, since
/// `\n` was meant for the program and not for the JSON, or with brackets too many at its end.
/// Code that can be read is not touched.
fn mend(code: &str) -> String {
    // Small models put the line of their answer into the program.
    let lines = code.split_inclusive('\n');
    let lines = lines.filter(|line| !line.trim_start().starts_with("Answer:"));
    let code = &free_names(&lines.collect::<String>());
    if syntax_error(code).is_none() {
        return code.to_owned();
    }
    let joined = join_texts(code);
    let mut shorter = joined.as_str();
    for _ in 0..4 {
        if syntax_error(shorter).is_none() {
            return shorter.to_owned();
        }
        let end = shorter.trim_end();
        let Some(rest) = end.strip_suffix(['}', ')', ']', '"', ';', '`']) else {
            break;
        };
        shorter = rest;
    }
    let with_brackets = bracket_heads(code);
    if with_brackets != *code && syntax_error(&with_brackets).is_none() {
        return with_brackets;
    }
    code.to_owned()
}

/// Models that write a lot of Python forget the brackets: `for r of rows {`.
fn bracket_heads(code: &str) -> String {
    let line = |line: &str| {
        let (indent, rest) = line.split_at(line.len() - line.trim_start().len());
        let word = ["for ", "if ", "while "]
            .into_iter()
            .find(|word| rest.starts_with(word));
        let head = word.and_then(|word| rest[word.len()..].trim_end().strip_suffix('{'));
        match (word, head.map(str::trim)) {
            (Some(word), Some(head)) if !head.starts_with('(') => {
                format!("{indent}{word}({head}) {{\n")
            }
            _ => line.to_owned(),
        }
    };
    code.split_inclusive('\n').map(line).collect()
}

/// Write line breaks inside of texts in quotes as `\n`, and mark apostrophes inside of words.
fn join_texts(code: &str) -> String {
    let mut joined = String::with_capacity(code.len() + 16);
    let mut quote: Option<char> = None;
    let mut characters = code.chars().peekable();
    while let Some(c) = characters.next() {
        match (quote, c) {
            (Some(_), '\\') => {
                joined.push(c);
                joined.extend(characters.next());
                continue;
            }
            (Some('`'), '\n') => {}
            (Some(_), '\n') => {
                joined.push_str("\\n");
                continue;
            }
            (Some('\''), '\'')
                if joined.ends_with(char::is_alphabetic)
                    && characters.peek().is_some_and(|c| c.is_alphabetic()) =>
            {
                joined.push('\\');
            }
            (Some(open), c) if c == open => quote = None,
            (None, '"' | '\'' | '`') => quote = Some(c),
            (None, '/') if matches!(characters.peek(), Some('/')) => {
                // A comment may contain an apostrophe.
                joined.push(c);
                while let Some(c) = characters.next_if(|&c| c != '\n') {
                    joined.push(c);
                }
                continue;
            }
            _ => {}
        }
        joined.push(c);
    }
    joined
}

/// `const lines = lines('a.txt')` hides the function that it calls: name it by its place.
fn free_names(code: &str) -> String {
    const NAMES: [&str; 16] = [
        "lines",
        "csv",
        "files",
        "read",
        "sum",
        "totals",
        "mean",
        "median",
        "gcd",
        "lcm",
        "factorial",
        "weekday",
        "addDays",
        "daysBetween",
        "top",
        "bottom",
    ];
    let mut code = code.to_owned();
    for name in NAMES {
        for keyword in ["const", "let", "var"] {
            for wait in ["", "await "] {
                let from = format!("{keyword} {name} = {wait}{name}(");
                let to = format!("{keyword} {name} = globalThis.{name}(");
                code = code.replace(&from, &to);
            }
        }
    }
    code
}

/// Small whole numbers in the exact form are divided: the fraction would be lost.
pub fn loses_fractions(code: &str) -> bool {
    let bytes = code.as_bytes();
    let exact = bytes.windows(3).any(|three| {
        three[0].is_ascii_digit() && three[1] == b'n' && !three[2].is_ascii_alphanumeric()
    });
    exact && code.contains(" / ") && !code.contains("**") && !code.contains('%')
}

/// The program computes nothing: it prints what the model believes.
pub fn only_prints(code: &str) -> bool {
    let code = code.trim().trim_end_matches(';');
    let inside = ["print(", "console.log("]
        .iter()
        .find_map(|start| code.strip_prefix(start));
    let Some(inside) = inside.and_then(|rest| rest.strip_suffix(')')) else {
        return false;
    };
    let quoted = inside.starts_with(['"', '\'', '`']);
    let literal = !inside.contains(['(', '+', '\n', '[', '{']);
    literal && (quoted || inside.trim().parse::<f64>().is_ok())
}

/// A power with a remainder is wrong without a sign when its numbers are not exact.
pub fn inexact(code: &str) -> bool {
    let power = code.contains("**") || code.contains("Math.pow(");
    let exact = code.contains("BigInt") || {
        let bytes = code.as_bytes();
        bytes
            .windows(2)
            .any(|two| two[0].is_ascii_digit() && two[1] == b'n')
    };
    power && code.contains('%') && !exact
}

fn syntax_error(code: &str) -> Option<String> {
    let mut context = Context::default();
    let script = boa_engine::Script::parse(Source::from_bytes(code), None, &mut context);
    let Err(script) = script else { return None };
    let module = boa_engine::Module::parse(Source::from_bytes(code), None, &mut context);
    module.is_err().then(|| script.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(code: &str) -> Printed {
        Sandbox::Here.run(code, None, false)
    }

    #[test]
    fn programs_print_or_end_with_a_value() {
        assert_eq!(
            run("print('a', 1+1, [1,2], {b: 2n**70n + ''})").text,
            "a 2 [1,2] {\"b\":\"1180591620717411303424\"}\n"
        );
        assert_eq!(run("2n ** 70n").text, "1180591620717411303424");
        assert_eq!(run("console.log(new Map([[1,2]]).size); 7").text, "1\n");
        assert_eq!(
            run("const x = await Promise.resolve(5); print(x)").text,
            "5\n"
        );
        assert_eq!(run("'one'").text, "one");
    }

    #[test]
    fn tables_are_easy_to_read() {
        let folder = super::super::files::tests::Temporary::new("csv");
        let text = "id;name;price\r\n007;\"Ann; \"\"A\"\"\";2.50\r\n8;Bo;-3\r\n";
        folder.0.write("t.csv", text).unwrap();
        let run = |code: &str| Sandbox::Here.run(code, Some(&folder.0), false).text;
        assert_eq!(
            run("csv('t.csv')"),
            r#"[{"id":"007","name":"Ann; \"A\"","price":2.5},{"id":8,"name":"Bo","price":-3}]"#
        );
        assert_eq!(run("const csv = 1; lines('t.csv').length + csv"), "5");
        assert_eq!(run("read('t.csv').split('\\r?\\n').length"), "4");
        assert_eq!(
            run(&mend(
                "print(daysBetween('2024-02-28', '2024-03-01'));\nAnswer: "
            )),
            "2\n"
        );
        assert_eq!(
            run(&mend("const lines = lines('t.csv');\nlines.length > 1")),
            "true"
        );
        assert_eq!(
            run("JSON.stringify(totals([{a: 'x', b: 1}, {a: 'y', b: 5}, {a: 'x', b: 2}], 'a', 'b'))"),
            r#"{"y":5,"x":3}"#
        );
        assert_eq!(
            run("new Date('2010-03-19').toLocaleDateString('en-US', {weekday: 'long'}) + ', ' + \
                 new Date('2010-03-19').toLocaleDateString('en-US', {weekday: 'short', month: 'long', day: 'numeric', year: 'numeric'})"),
            "Friday, Fri, March 19, 2010"
        );
        assert_eq!(
            run("[(1234567.891).toLocaleString(), (0.5).toLocaleString('en-US', {style: 'currency', currency: 'USD'}), (-1200).toLocaleString()].join(' ')"),
            "1,234,567.891 $0.50 -1,200"
        );
        assert_eq!(
            run("JSON.stringify([top([{a: 1}, {a: 5}, {a: 2}], 'a'), bottom({x: 3, y: 2}), top([4, 9, 1])])"),
            r#"[{"a":5},["y",2],9]"#
        );
        assert_eq!(run("sum(csv('t.csv'), 'price')"), "-0.5");
        assert_eq!(
            run("addDays('2023-08-02', 806) + weekday('2010-03-19')"),
            "2025-10-16Friday"
        );
        assert_eq!(
            run("[powmod(10, 30, 151), median([3, 1, 2]), isPrime(91)].join()"),
            "8,2,false"
        );
        assert!(only_prints("print(`Answer: 288.0`);") && only_prints("console.log(10)"));
        assert!(!only_prints("print(6 * 7)") && !only_prints("print('ab'.length + 1)"));
        assert!(loses_fractions("const a = 4n;\nprint(a / 17n);"));
        assert!(!loses_fractions("print(10n ** 30n / 7n)") && !loses_fractions("print(4 / 17)"));
        assert!(inexact("print(10 ** 30 % 151)") && !inexact("10n ** 30n % 151n"));
        assert_eq!(
            run("new Date(2024, 0, 1).toISOString()"),
            "2024-01-01T00:00:00.000Z"
        );
    }

    #[test]
    fn code_that_was_broken_by_json_is_mended() {
        for (broken, right) in [
            ("print('a\nb'.split('\n').length)", "2\n"),
            ("// it's\nprint(\"x\n\")}}", "x\n\n"),
            ("print(`a\nb`.length)", "3\n"),
            (
                "print('Nature's lullaby', 'it's')",
                "Nature's lullaby it's\n",
            ),
            (
                "n = 0\nfor r of [1, 2] {\n  if r > 1 {\n    n += r\n  }\n}\nn",
                "2",
            ),
        ] {
            assert_eq!(run(&mend(broken)).text, right, "{broken}");
        }
        assert_eq!(mend("let = ;"), "let = ;");
        assert_eq!(mend("print('a'in {a: 1})"), "print('a'in {a: 1})");
        assert!(run("const fs = require('fs'); fs").ok);
    }

    #[test]
    fn errors_say_what_to_do() {
        let error = run("print(1); foo.bar()");
        assert!(!error.ok);
        assert!(
            error.text.starts_with("1\nReferenceError") && error.text.contains("gone"),
            "{}",
            error.text
        );
        assert!(run("import math\nprint(math.sqrt(2))")
            .text
            .contains("not Python"));
        for python in [
            "rows = [(3, 5.45), (2, 7.90)]\nfor q,p in rows:\n    print(q, round(q*p, 2))",
            "x = 3;\nif x > 2:\n    print(x)",
        ] {
            let error = run(python).text;
            assert!(error.contains("not Python"), "{error}");
        }
        assert!(!run("switch (1) {\n  case 1:\n  default:\n    print(1")
            .text
            .contains("not Python"));
        assert!(run("await Promise.reject(new Error('no'))")
            .text
            .contains("no"));
        assert!(run("fetch('x')").text.contains("no network"));
    }

    #[test]
    fn programs_that_never_end_are_stopped() {
        assert!(!run("function f(n) { return f(n + 1) + 1 } f(0)").ok);
        assert!(!run("while (true) print('xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx')").ok);
    }

    #[test]
    fn scripts_and_modules_are_checked() {
        assert_eq!(syntax_error("let a = 1; function f() {}"), None);
        assert_eq!(
            syntax_error("import x from './x.js'; export const y = await x;"),
            None
        );
        assert!(syntax_error("function f( { ").is_some());
    }
}
