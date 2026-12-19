"""Builtin tools: the body's actual muscles (Glass Box §4.2 core set).

Every builtin declares its capability, side effects, sandbox policy, and an
``available(env)`` predicate — the registry only registers what can really
run on this machine.  Filesystem tools are scoped to the node home by default.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

from .._path import safe_path
from ..manifest import PURE, FS, NET, PROC, Tool
from ..sandbox import Sandbox, ToolResult

# --------------------------------------------------------------------- fs
def _fs_read(principal, sandbox, path="", **_):
    p = safe_path(path)
    if not p.is_file():
        return ToolResult("fs.read", False, error=f"not a file: {path}")
    text = p.read_text(encoding="utf-8", errors="replace")
    if len(text) > 200_000:
        text = text[:200_000] + "\n… (truncated)"
    return ToolResult("fs.read", True, output=text)

def _fs_list(principal, sandbox, path="", **_):
    p = safe_path(path)
    if not p.is_dir():
        return ToolResult("fs.list", False, error=f"not a directory: {path}")
    items = sorted((str(x.relative_to(p)) + ("/" if x.is_dir() else "")
                    for x in p.iterdir()))
    return ToolResult("fs.list", True, output="\n".join(items) or "(empty)")

def _fs_write(principal, sandbox, path="", content="", **_):
    p = safe_path(path, create=True)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(content, encoding="utf-8")
    tmp.replace(p)
    return ToolResult("fs.write", True, output=f"wrote {len(content)} chars to {p}",
                      artifacts=[str(p)])

def _fs_mkdir(principal, sandbox, path="", **_):
    p = safe_path(path, create=True)
    p.mkdir(parents=True, exist_ok=True)
    return ToolResult("fs.mkdir", True, output=f"mkdir {p}", artifacts=[str(p)])

def _fs_delete(principal, sandbox, path="", **_):
    p = safe_path(path, create=True)
    if p.is_dir():
        shutil.rmtree(p)
    else:
        p.unlink(missing_ok=True)
    return ToolResult("fs.delete", True, output=f"deleted {p}")

# --------------------------------------------------------------------- proc
def _proc_spawn(principal, sandbox, cmd=None, cwd=None, timeout_s=120, **_):
    if not isinstance(cmd, list) or not cmd:
        return ToolResult("proc.spawn", False, error="cmd must be a list")
    try:
        r = subprocess.run(cmd, cwd=cwd or None, capture_output=True,
                           text=True, timeout=timeout_s, shell=False)
        return ToolResult("proc.spawn", r.returncode == 0, r.returncode,
                          r.stdout, error=r.stderr)
    except subprocess.TimeoutExpired:
        return ToolResult("proc.spawn", False, error=f"timeout after {timeout_s}s")
    except OSError as e:
        return ToolResult("proc.spawn", False, error=str(e))

# --------------------------------------------------------------------- shell
def _shell_exec(principal, sandbox, cmd="", cwd=None, **_):
    if not cmd:
        return ToolResult("shell.exec", False, error="empty command")
    use_shell = sys.platform == "win32"
    try:
        r = subprocess.run(cmd, cwd=cwd or None, capture_output=True,
                           text=True, timeout=300, shell=use_shell)
        return ToolResult("shell.exec", r.returncode == 0, r.returncode,
                          r.stdout, error=r.stderr)
    except subprocess.TimeoutExpired:
        return ToolResult("shell.exec", False, error="timeout 300s")

# --------------------------------------------------------------------- net
_NET_ALLOWLIST = {"http://", "https://"}

def _net_fetch(principal, sandbox, url="", timeout_s=20, max_bytes=1_000_000, **_):
    if not any(url.startswith(p) for p in _NET_ALLOWLIST):
        return ToolResult("net.fetch", False,
                          error=f"url refused: allowlist={sorted(_NET_ALLOWLIST)}")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "nlcl/2.0"})
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            data = resp.read(max_bytes)
        return ToolResult("net.fetch", True,
                          output=data.decode("utf-8", errors="replace"))
    except Exception as e:                                      # noqa: BLE001
        return ToolResult("net.fetch", False, error=str(e)[:300])

# --------------------------------------------------------------------- git
def _git_clone(principal, sandbox, url="", dest="", **_):
    if not url:
        return ToolResult("git.clone", False, error="url required")
    if shutil.which("git") is None:
        return ToolResult("git.clone", False, error="git binary not present")
    dst = safe_path(dest or ("repos/" + url.rstrip("/").split("/")[-1]), create=True)
    r = subprocess.run(["git", "clone", "--depth", "1", url, str(dst)],
                       capture_output=True, text=True, timeout=300)
    return ToolResult("git.clone", r.returncode == 0, r.returncode,
                      r.stdout or f"cloned to {dst}", error=r.stderr,
                      artifacts=[str(dst)] if r.returncode == 0 else [])

def _git_commit(principal, sandbox, message="", **_):
    if shutil.which("git") is None:
        return ToolResult("git.commit", False, error="git binary not present")
    if not message:
        return ToolResult("git.commit", False, error="message required")
    for args in (["git", "add", "-A"], ["git", "commit", "-m", message]):
        r = subprocess.run(args, capture_output=True, text=True, timeout=120)
        if r.returncode != 0:
            return ToolResult("git.commit", False, r.returncode, error=r.stderr)
    return ToolResult("git.commit", True, output=r.stdout)

# --------------------------------------------------------------------- builds
def _have(binary): return shutil.which(binary) is not None

def _cargo_build(principal, sandbox, release=False, **_):
    if not _have("cargo"):
        return ToolResult("cargo.build", False, error="cargo not on PATH")
    if not Path("Cargo.toml").exists():
        return ToolResult("cargo.build", False, error="no Cargo.toml in cwd")
    cmd = ["cargo", "build"] + (["--release"] if release else [])
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    return ToolResult("cargo.build", r.returncode == 0, r.returncode,
                      r.stdout[-8000:], error=r.stderr[-4000:])

def _cargo_test(principal, sandbox, **_):
    if not _have("cargo"):
        return ToolResult("cargo.test", False, error="cargo not on PATH")
    r = subprocess.run(["cargo", "test", "--workspace"], capture_output=True,
                       text=True, timeout=900)
    return ToolResult("cargo.test", r.returncode == 0, r.returncode,
                      r.stdout[-8000:], error=r.stderr[-4000:])

def _npm_build(principal, sandbox, **_):
    if not _have("npm") or not Path("package.json").exists():
        return ToolResult("npm.build", False, error="npm or package.json missing")
    r = subprocess.run(["npm", "run", "build"], capture_output=True,
                       text=True, timeout=600, shell=False)
    return ToolResult("npm.build", r.returncode == 0, r.returncode,
                      r.stdout[-8000:], error=r.stderr[-4000:])

def _pytest_run(principal, sandbox, path="tests/python", **_):
    r = subprocess.run([sys.executable, "-m", "pytest", path, "-q"],
                       capture_output=True, text=True, timeout=900)
    return ToolResult("pytest.run", r.returncode == 0, r.returncode,
                      r.stdout[-8000:], error=r.stderr[-4000:])

def _python_run(principal, sandbox, file="", args=None, **_):
    if not file:
        return ToolResult("python.run", False, error="file required")
    p = safe_path(file)
    if not p.is_file():
        return ToolResult("python.run", False, error=f"not a file: {file}")
    r = subprocess.run([sys.executable, str(p), *(args or [])],
                       capture_output=True, text=True, timeout=600)
    return ToolResult("python.run", r.returncode == 0, r.returncode,
                      r.stdout[-8000:], error=r.stderr[-4000:])

# --------------------------------------------------------------------- env
def _env_read(principal, sandbox, **_):
    from nlcl.hardware import probe_hardware
    hw = probe_hardware()
    return ToolResult("env.read", True, output=json.dumps(hw.to_dict(),
                       ensure_ascii=False, indent=1))

# ----------------------------------------------------------------- domain.run
def make_domain_run(modules: dict, state, home: Path):
    """Generate + simulate the focused entity's domain (real artefacts on disk)."""
    def _handler(principal, sandbox, cwd=None, **_):
        from nlcl.language_path.core.modules.base import BuildContext
        target = state.resolve(None)
        domain = target.domain if target else None
        mod = modules.get(domain) if domain else None
        if mod is None:
            return ToolResult("domain.run", False,
                              error=f"no domain module for '{domain}'")
        entities = state.in_domain(domain)
        if not entities:
            return ToolResult("domain.run", False,
                              error=f"nothing to run in domain '{domain}'")
        outdir = (Path(home) / "build" / domain)
        outdir.mkdir(parents=True, exist_ok=True)
        try:
            files = mod.generate(BuildContext(system=state, domain=domain,
                                              entities=entities, channels=[],
                                              outdir=outdir,
                                              project=state.name or "project"))
            for rel, text in (files or {}).items():
                f = outdir / rel
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_text(text, encoding="utf-8")
            arts = [str((outdir / rel)) for rel in (files or {})]
        except Exception as e:                                  # noqa: BLE001
            return ToolResult("domain.run", False,
                              error=f"generate failed: {e}")
        rr = mod.run(BuildContext(system=state, domain=domain,
                                  entities=entities, channels=[],
                                  outdir=outdir, project=state.name or "project"))
        out = f"generated {len(arts)} artefacts in {outdir}"
        if rr is not None:
            out += f"\nrun: {'OK' if rr.ok else 'FAILED'}\n{rr.output}"
        return ToolResult("domain.run", bool(rr.ok if rr else True),
                          output=out, artifacts=arts)
    return _handler


# ------------------------------------------------------------------ the set
def builtin_tools(modules: dict | None = None, state=None,
                  home: Path | None = None):
    """The core tool set; each entry registers only if it can really run."""
    T = []
    def add(name, capability, effects, handler, available=None, **kw):
        T.append(Tool(name=name, capability=capability, side_effects=effects,
                      handler=handler, available=available,
                      sandbox=kw.pop("sandbox", {"level": "in-process"
                                     if effects == [PURE] else "subprocess",
                                     "timeout_s": kw.pop("timeout_s", 300)}),
                      **kw))

    add("fs.read", "fs.read", [PURE], _fs_read)
    add("fs.list", "fs.read", [PURE], _fs_list)
    add("fs.write", "fs.write", [FS], _fs_write)
    add("fs.mkdir", "fs.write", [FS], _fs_mkdir)
    add("fs.delete", "fs.write", [FS], _fs_delete)
    add("proc.spawn", "proc.spawn", [PROC], _proc_spawn)
    add("shell.exec", "shell.exec", [PROC], _shell_exec)
    add("net.fetch", "net.fetch", [NET], _net_fetch)
    add("git.clone", "net.fetch", [NET, FS], _git_clone,
        available=lambda env: env.get("toolchains", {}).get("git", False))
    add("git.commit", "git.write", [FS], _git_commit,
        available=lambda env: env.get("toolchains", {}).get("git", False))
    add("cargo.build", "build.cargo", [FS, PROC], _cargo_build,
        available=lambda env: env.get("toolchains", {}).get("cargo", False),
        sandbox={"level": "subprocess", "timeout_s": 900})
    add("cargo.test", "test.cargo", [FS, PROC], _cargo_test,
        available=lambda env: env.get("toolchains", {}).get("cargo", False),
        sandbox={"level": "subprocess", "timeout_s": 900})
    add("npm.build", "build.npm", [FS, PROC], _npm_build,
        available=lambda env: env.get("toolchains", {}).get("node", False),
        sandbox={"level": "subprocess", "timeout_s": 600})
    add("pytest.run", "test.python", [FS, PROC], _pytest_run,
        sandbox={"level": "subprocess", "timeout_s": 900})
    add("python.run", "proc.spawn", [PROC], _python_run,
        sandbox={"level": "subprocess", "timeout_s": 600})
    add("env.read", "env.read", [PURE], _env_read)
    if modules is not None and state is not None and home is not None:
        add("domain.run", "domain.run", [FS, PROC],
            make_domain_run(modules, state, Path(home)))
    return T
