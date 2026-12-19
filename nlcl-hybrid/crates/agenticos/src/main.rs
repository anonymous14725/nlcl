//! AgenticOS — the native launcher of the NLCL hybrid AgentOS.
//!
//! The user runs one program (`AgenticOS` / `agenticos.exe`) instead of
//! `python -m nlcl`. The launcher is std-only, so it builds in seconds
//! on Linux, macOS and Windows:
//!
//! ```text
//!     cargo build -p agenticos --release
//!     ./target/release/agenticos boot      # (Windows: agenticos.exe)
//! ```
//!
//! Resolution order for the interpreter (v9.0 §2 "Self-Managing Body"):
//!   1. `$NLCL_PY`       — an explicit interpreter path
//!   2. `python3`        — the usual Unix interpreter
//!   3. `python`         — Windows puts its launcher on PATH
//!   4. `py -3`          — the Windows py launcher fallback
//!
//! The `nlcl` package is found through (a) a normal `pip install .`,
//! (b) the directory this executable lives in (dev checkout), or
//! (c) `$NLCL_HOME`. If Python or the package is missing, the launcher
//! fails loudly with instructions — it never silently does nothing.
use std::env;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};

const BANNER: &str = "AgenticOS — NLCL hybrid AgentOS v3.0 (architecture v9.0)";

fn exe_dir() -> PathBuf {
    env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf))
        .unwrap_or_else(|| PathBuf::from("."))
}

/// Candidate interpreters in resolution order (name, is_py_launcher).
fn interpreter_candidates() -> Vec<(String, bool)> {
    let mut v: Vec<(String, bool)> = Vec::new();
    if let Ok(py) = env::var("NLCL_PY") {
        if !py.trim().is_empty() {
            v.push((py, false));
        }
    }
    v.push(("python3".into(), false));
    v.push(("python".into(), false));
    if cfg!(windows) {
        v.push(("py".into(), true)); // "py -3" needs the extra -3 argument
    }
    v
}

/// Does this interpreter import the nlcl package? (PYTHONPATH includes
/// the exe directory, so a source checkout works without pip install.)
fn interpreter_imports(py: &str, extra_args: &[&str], pythonpath: &Path) -> bool {
    let script = "import nlcl; print(nlcl.__version__)";
    Command::new(py)
        .args(extra_args)
        .arg("-c")
        .arg(script)
        .env("PYTHONPATH", pythonpath)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

fn launch() -> Result<ExitCode, String> {
    let args: Vec<String> = env::args().skip(1).collect();
    let dir = exe_dir();
    let mut pythonpath = env::var("PYTHONPATH").unwrap_or_default();
    if !pythonpath.is_empty() {
        pythonpath.push(if cfg!(windows) { ';' } else { ':' });
    }
    pythonpath.push_str(&dir.to_string_lossy());

    for (py, is_py_launcher) in interpreter_candidates() {
        let extra: Vec<&str> = if is_py_launcher { vec!["-3"] } else { vec![] };
        if !interpreter_imports(&py, &extra, Path::new(&pythonpath)) {
            continue;
        }
        let mut cmd = Command::new(&py);
        cmd.args(extra)
            .arg("-m")
            .arg("nlcl")
            .args(&args)
            .env("PYTHONPATH", &pythonpath)
            .env("AGENTICOS_NATIVE", "1");
        let status = cmd.status().map_err(|e| format!("cannot spawn {py}: {e}"))?;
        let code = status.code().unwrap_or(1);
        return Ok(if code == 0 { ExitCode::SUCCESS } else { ExitCode::from(code as u8) });
    }

    eprintln!("{BANNER}");
    eprintln!();
    eprintln!("no Python interpreter with the `nlcl` package was found.");
    eprintln!("tried: NLCL_PY, python3, python{}", if cfg!(windows) { ", py -3" } else { "" });
    eprintln!();
    eprintln!("fix one of these and run AgenticOS again:");
    eprintln!("  1. pip install numpy pynacl            (dependencies)");
    eprintln!("  2. pip install .                       (the package itself)");
    eprintln!("  3. or set NLCL_PY=/path/to/python       (explicit interpreter)");
    Ok(ExitCode::from(2))
}

fn main() -> ExitCode {
    if env::args().any(|a| a == "--launcher-version") {
        println!("{BANNER}");
        return ExitCode::SUCCESS;
    }
    match launch() {
        Ok(code) => code,
        Err(msg) => {
            eprintln!("agenticos: {msg}");
            ExitCode::from(2)
        }
    }
}
