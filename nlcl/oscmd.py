"""Operating-system commands in plain English -> PowerShell, cmd, bash (Linux), zsh (macOS), POSIX sh.

One sentence ("kill process named notepad", "ping example.com", "how much free disk space is there")
becomes one SHELL op (same op the file-system frames in shell.py produce) and is rendered for five targets:

    powershell   Windows PowerShell / PowerShell 7           cmd   Windows Command Prompt
    bash         Linux (GNU userland)                         zsh   macOS (BSD userland)
    sh           POSIX sh (also: dash, ash, BusyBox, other unix-likes)

Safety (built in, not optional):
  * every argument is validated for the target (host names, pids, service names, variable names, urls) or
    quoted; cmd arguments containing  " % ^ & | < >  are refused instead of escaped
  * NLCL itself NEVER kills a process, starts / stops a service, downloads or installs anything: those intents
    are *preview only* here (execute() returns the commands); the generated scripts ask for confirmation
  * read-only intents (whoami, hostname, date, env, free disk, ...) are executed by a Python reference
    implementation so the shell renderings can be cross-checked against it
  * where a target has no equivalent (e.g. chmod +x on Windows) the rendering is an explicit comment, never a guess
"""
from __future__ import annotations

import base64
import os
import platform
import re
import shutil
import socket
import sys
import tarfile
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path

TARGETS = ("powershell", "cmd", "bash", "zsh", "sh")
LABEL = {"powershell": "PowerShell", "cmd": "cmd", "bash": "bash (Linux)", "zsh": "zsh (macOS)", "sh": "POSIX sh"}
EXT = {"powershell": ".ps1", "cmd": ".cmd", "bash": ".sh", "zsh": ".zsh", "sh": ".posix.sh"}


class OsError(ValueError):
    pass


# ================================================================================ quoting + validation
def q_sh(s: str) -> str:
    return "'" + str(s).replace("'", "'\\''") + "'"


def q_ps(s: str) -> str:
    return "'" + str(s).replace("'", "''") + "'"


def q_cmd(s: str) -> str:
    s = str(s)
    if re.search(r'["%^&|<>\r\n]', s):
        raise OsError(f"cmd cannot take {s!r} safely (contains one of  \" % ^ & | < >)")
    return f'"{s}"'


QUOTE = {"powershell": q_ps, "cmd": q_cmd, "bash": q_sh, "zsh": q_sh, "sh": q_sh}
VALID = {
    "host": re.compile(r"^(?=.{1,253}$)[A-Za-z0-9]([A-Za-z0-9\-.]*[A-Za-z0-9])?$|^[0-9a-fA-F:]+$"),
    "name": re.compile(r"^[\w.\-]{1,64}$"),
    "pid": re.compile(r"^\d{1,9}$"),
    "service": re.compile(r"^[\w.@\-]{1,64}$"),
    "var": re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$"),
    "url": re.compile(r"^https?://[^\s\"'`<>^|&%]{1,500}$"),
}


def check(slots: dict) -> dict:
    for k, v in slots.items():
        if k in VALID and not VALID[k].match(str(v)):
            raise OsError(f"invalid {k}: {v!r}")
        if k in ("path", "src", "dst", "dir", "value", "text") and ("\x00" in str(v) or "\n" in str(v)):
            raise OsError(f"invalid {k}: contains a control character")
    return slots


# ================================================================================ catalog
@dataclass(frozen=True)
class Intent:
    name: str
    desc: str
    risk: str                # read | create | modify | destroy
    run: str                 # reference: "py" executed here | "preview" never executed by NLCL
    tpl: dict                # target -> template using {slot} (already quoted for the target)


def _all(t: str) -> dict:
    return {k: t for k in TARGETS}


CATALOG: dict[str, Intent] = {i.name: i for i in [
    Intent("whoami", "show the current user", "read", "py",
           {"powershell": "[Environment]::UserName", "cmd": "whoami", **{k: "whoami" for k in ("bash", "zsh", "sh")}}),
    Intent("hostname", "show the computer name", "read", "py",
           {"powershell": "[Environment]::MachineName", **{k: "hostname" for k in ("cmd", "bash", "zsh", "sh")}}),
    Intent("os_version", "show the operating system version", "read", "py",
           {"powershell": "[System.Runtime.InteropServices.RuntimeInformation]::OSDescription", "cmd": "ver",
            "bash": "uname -srm", "zsh": "sw_vers", "sh": "uname -srm"}),
    Intent("uptime", "show how long the machine has been running", "read", "py",
           {"powershell": "(Get-Date) - (Get-CimInstance Win32_OperatingSystem).LastBootUpTime",
            "cmd": 'net statistics workstation | find "since"', **{k: "uptime" for k in ("bash", "zsh", "sh")}}),
    Intent("date_time", "show the current date and time", "read", "py",
           {"powershell": "Get-Date -Format 'yyyy-MM-dd HH:mm:ss'", "cmd": "echo %date% %time%",
            **{k: "date '+%Y-%m-%d %H:%M:%S'" for k in ("bash", "zsh", "sh")}}),
    Intent("env_get", "print an environment variable", "read", "py",
           {"powershell": "[Environment]::GetEnvironmentVariable({var_raw_ps})", "cmd": "echo %{var_raw}%",
            **{k: "printf '%s\\n' \"${{{var_raw}-}}\"" for k in ("bash", "zsh", "sh")}}),
    Intent("env_set", "set an environment variable (for the script / session only)", "modify", "preview",
           {"powershell": "$env:{var_raw} = {value}", "cmd": "set {value_cmd_assign}",
            **{k: "export {var_raw}={value}" for k in ("bash", "zsh", "sh")}}),
    Intent("path_show", "show the program search path, one entry per line", "read", "py",
           {"powershell": "$env:PATH -split [IO.Path]::PathSeparator", "cmd": "echo %PATH%",
            **{k: "printf '%s\\n' \"$PATH\" | tr ':' '\\n'" for k in ("bash", "zsh", "sh")}}),
    Intent("disk_free", "show free disk space", "read", "py",
           {"powershell": "Get-PSDrive -PSProvider FileSystem | Select-Object Name,Used,Free",
            "cmd": 'dir /-c | find "bytes free"', "bash": "df -h {dir}", "zsh": "df -h {dir}", "sh": "df -P -k {dir}"}),
    Intent("memory_usage", "show memory usage", "read", "py",
           {"powershell": "Get-CimInstance Win32_OperatingSystem | Select-Object FreePhysicalMemory,TotalVisibleMemorySize",
            "cmd": 'systeminfo | find "Memory"', "bash": "free -h", "zsh": "vm_stat",
            "sh": "head -n 3 /proc/meminfo"}),
    Intent("cpu_info", "show the processor and core count", "read", "py",
           {"powershell": "Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors",
            "cmd": "echo %PROCESSOR_IDENTIFIER% (%NUMBER_OF_PROCESSORS% logical processors)",
            "bash": "grep -m1 'model name' /proc/cpuinfo; nproc",
            "zsh": "sysctl -n machdep.cpu.brand_string; sysctl -n hw.ncpu",
            "sh": "grep -m1 'model name' /proc/cpuinfo; getconf _NPROCESSORS_ONLN"}),
    Intent("list_processes", "list the busiest processes", "read", "preview",
           {"powershell": "Get-Process | Sort-Object CPU -Descending | Select-Object -First 20 Name,Id,CPU",
            "cmd": "tasklist", "bash": "ps aux --sort=-%cpu | head -n 20", "zsh": "ps aux | sort -nrk 3 | head -n 20",
            "sh": "ps -ef"}),
    Intent("find_process", "find a running process by name", "read", "preview",
           {"powershell": "Get-Process -Name {name} -ErrorAction SilentlyContinue", "cmd": "tasklist /fi \"imagename eq {name_exe_raw}\"",
            **{k: "pgrep -l -i -- {name}" for k in ("bash", "zsh", "sh")}}),
    Intent("kill_process", "stop a process by name or id", "destroy", "preview",
           {"powershell": "Stop-Process {kill_ps} -Force", "cmd": "taskkill /f {kill_cmd}",
            **{k: "{kill_sh}" for k in ("bash", "zsh", "sh")}}),
    Intent("ping", "check that a host answers", "read", "preview",
           {"powershell": "Test-Connection -ComputerName {host} -Count 4", "cmd": "ping -n 4 {host}",
            **{k: "ping -c 4 {host}" for k in ("bash", "zsh", "sh")}}),
    Intent("dns_lookup", "look up the address of a host name", "read", "preview",
           {"powershell": "Resolve-DnsName {host}", "cmd": "nslookup {host}", "bash": "getent hosts {host} || nslookup {host}",
            "zsh": "dscacheutil -q host -a name {host}", "sh": "nslookup {host}"}),
    Intent("show_ip", "show this machine's IP addresses", "read", "preview",
           {"powershell": "Get-NetIPAddress -AddressFamily IPv4 | Select-Object InterfaceAlias,IPAddress", "cmd": "ipconfig",
            "bash": "hostname -I 2>/dev/null || ip -4 addr", "zsh": "ifconfig | grep 'inet '",
            "sh": "ip -4 addr 2>/dev/null || ifconfig"}),
    Intent("listening_ports", "show the ports that are listening", "read", "preview",
           {"powershell": "Get-NetTCPConnection -State Listen | Select-Object LocalAddress,LocalPort,OwningProcess",
            "cmd": 'netstat -ano | find "LISTENING"', "bash": "ss -ltnp 2>/dev/null || netstat -ltn",
            "zsh": "lsof -nP -iTCP -sTCP:LISTEN", "sh": "netstat -ltn"}),
    Intent("download", "download a file from the web", "modify", "preview",
           {"powershell": "Invoke-WebRequest -Uri {url} -OutFile {dst}", "cmd": "curl -L -o {dst} {url}",
            **{k: "curl -fL -o {dst} {url}" for k in ("bash", "zsh", "sh")}}),
    Intent("service_status", "show the status of a service", "read", "preview",
           {"powershell": "Get-Service -Name {service}", "cmd": "sc query {service_raw}",
            "bash": "systemctl status {service} --no-pager", "zsh": "launchctl list | grep -i {service}",
            "sh": "service {service} status"}),
    Intent("service_start", "start a service", "destroy", "preview",
           {"powershell": "Start-Service -Name {service}", "cmd": "net start {service_raw}",
            "bash": "sudo systemctl start {service}", "zsh": "sudo launchctl kickstart system/{service_raw}",
            "sh": "sudo service {service} start"}),
    Intent("service_stop", "stop a service", "destroy", "preview",
           {"powershell": "Stop-Service -Name {service}", "cmd": "net stop {service_raw}",
            "bash": "sudo systemctl stop {service}", "zsh": "sudo launchctl kill SIGTERM system/{service_raw}",
            "sh": "sudo service {service} stop"}),
    Intent("service_restart", "restart a service", "destroy", "preview",
           {"powershell": "Restart-Service -Name {service}", "cmd": "net stop {service_raw} && net start {service_raw}",
            "bash": "sudo systemctl restart {service}", "zsh": "sudo launchctl kickstart -k system/{service_raw}",
            "sh": "sudo service {service} restart"}),
    Intent("make_executable", "make a file executable", "modify", "preview",
           {"powershell": "# not applicable on Windows (no execute bit); Unblock-File removes the downloaded-file block",
            "cmd": "REM not applicable on Windows (no execute bit)", **{k: "chmod +x {path}" for k in ("bash", "zsh", "sh")}}),
    Intent("extract", "unpack a zip or tar archive", "create", "py",
           {"powershell": "Expand-Archive -Path {src} -DestinationPath {dst} -Force",
            "cmd": "if not exist {dst} mkdir {dst} & tar -xf {src} -C {dst}", "bash": "{extract_sh}", "zsh": "{extract_sh}",
            "sh": "{extract_sh}"}),
    Intent("unique_lines", "print the distinct lines of a file", "read", "py",
           {"powershell": "Get-Content {path} | Sort-Object -Unique", "cmd": "sort {path_raw_cmd}",
            **{k: "LC_ALL=C sort -u {path}" for k in ("bash", "zsh", "sh")}}),
    Intent("word_count", "count the words of a file", "read", "py",
           {"powershell": "(Get-Content {path} -Raw | Measure-Object -Word).Words",
            "cmd": "@@PS@@(Get-Content {path_ps} -Raw | Measure-Object -Word).Words",
            **{k: "wc -w < {path} | tr -d ' '" for k in ("bash", "zsh", "sh")}}),
]}


# ================================================================================ rendering
def _enc_ps(cmd: str) -> str:
    """cmd -> PowerShell without any quoting trouble: -EncodedCommand (UTF-16LE base64)."""
    return "powershell -NoProfile -EncodedCommand " + base64.b64encode(cmd.encode("utf-16-le")).decode("ascii")


def _extract_sh(src: str, dst: str, raw_src: str) -> str:
    low = raw_src.lower()
    if low.endswith(".zip"):
        return f"mkdir -p {dst} && unzip -o {src} -d {dst}"
    if low.endswith((".tar.gz", ".tgz")):
        return f"mkdir -p {dst} && tar -xzf {src} -C {dst}"
    if low.endswith((".tar.bz2", ".tbz2")):
        return f"mkdir -p {dst} && tar -xjf {src} -C {dst}"
    return f"mkdir -p {dst} && tar -xf {src} -C {dst}"


def render(op, target: str) -> str:
    """The command a person would type for `target` (one of TARGETS)."""
    from . import shell
    s = op.props
    intent = s["intent"]
    if target not in TARGETS:
        raise OsError(f"unknown target {target!r}")
    if intent not in CATALOG:                                       # file-system intents (shell.py)
        return _render_fs(op, target)
    it = CATALOG[intent]
    slots = check({k: v for k, v in s.items() if k != "intent"})
    q = QUOTE[target]
    f: dict[str, str] = {}
    for k, v in slots.items():
        f[k] = q(v)
        f[k + "_raw"] = str(v)
    for k in ("dir", "path", "src", "dst"):
        if k in slots:
            f[k + "_raw_cmd"] = str(slots[k]).replace("/", "\\")
    f.setdefault("dir", q(slots.get("dir", ".")))
    if "var" in slots:
        f["var_raw_ps"] = q_ps(slots["var"])
    if "value" in slots:
        f["value_cmd_assign"] = q_cmd(f"{slots['var']}={slots['value']}")
    if "service" in slots:
        f["service_raw"] = slots["service"]
    if "name" in slots:
        nm = slots["name"]
        f["name_exe_raw"] = nm if nm.lower().endswith(".exe") else nm + ".exe"
    if "path" in slots:
        f["path_ps"] = q_ps(slots["path"])
    if intent == "kill_process":
        if "pid" in slots:
            f["kill_ps"] = f"-Id {slots['pid']}"
            f["kill_cmd"] = f"/pid {slots['pid']}"
            f["kill_sh"] = f"kill {slots['pid']}"
        else:
            nm = slots["name"]
            f["kill_ps"] = f"-Name {q_ps(nm)}"
            f["kill_cmd"] = f"/im {q_cmd(nm if nm.lower().endswith('.exe') else nm + '.exe')}"
            f["kill_sh"] = f"pkill -- {q_sh(nm)}"
    if intent == "extract":
        f["extract_sh"] = _extract_sh(q_sh(slots["src"]), q_sh(slots["dst"]), slots["src"])
        if target == "cmd":
            f["src"], f["dst"] = q_cmd(slots["src"].replace("/", "\\")), q_cmd(slots["dst"].replace("/", "\\"))
    if intent == "download" and "dst" not in slots:
        f["dst"] = q(slots["url"].rstrip("/").rsplit("/", 1)[-1] or "download.out")
    out = it.tpl[target].format(**f)
    if out.startswith("@@PS@@"):                                    # cmd has no word counter: use PowerShell
        out = _enc_ps(out[len("@@PS@@"):])
    if target == "sh" and intent == "env_set":
        out = out
    return out


def _render_fs(op, target: str) -> str:
    from . import shell
    s = op.props
    intent = s["intent"]
    if target in ("bash", "sh"):
        return shell._render_fs(op, "bash")
    if target == "powershell":
        return shell._render_fs(op, "powershell")
    if target == "zsh":                                             # macOS: BSD sed / du / wc differ from GNU
        cmd = shell._render_fs(op, "bash")
        cmd = re.sub(r"^sed -i '", "sed -i '' '", cmd)
        if intent == "disk_usage":
            d = shell.q_sh(s["dir"])
            return f"find {d} -type f -exec stat -f %z {{}} + | awk '{{t+=$1}} END {{print t+0}}'"
        if intent in ("count_files", "count_lines"):
            cmd += " | tr -d ' '"
        return cmd
    # cmd: native for the simple ones, PowerShell (-EncodedCommand) for the rest
    def win(p: str) -> str:
        return str(p).replace("/", "\\")
    if intent == "current_dir":
        return "cd"
    if intent == "make_dir":
        p = q_cmd(win(s["path"]))
        return f"if not exist {p} mkdir {p}"
    if intent == "show_file" and not s.get("mode"):
        return f"type {q_cmd(win(s['path']))}"
    return _enc_ps(shell._render_fs(op, "powershell"))


def render_all(op) -> dict[str, str]:
    out = {}
    for t in TARGETS:
        try:
            out[t] = render(op, t)
        except OsError as e:
            out[t] = f"# cannot render for {LABEL[t]}: {e}"
    return out


# ================================================================================ reference implementation
def run_intent(op, root: Path) -> str:
    """What a shell would print.  Intents with run == 'preview' are never executed: the commands are returned."""
    s = op.props
    intent = s["intent"]
    it = CATALOG[intent]
    if it.run == "preview":
        cmds = render_all(op)
        return (f"preview only (NLCL does not run '{intent}' itself):\n" +
                "\n".join(f"  {LABEL[t]:<13}{cmds[t]}" for t in TARGETS))
    if intent == "whoami":
        import getpass
        return getpass.getuser()
    if intent == "hostname":
        return socket.gethostname()
    if intent == "os_version":
        return f"{platform.system()} {platform.release()} {platform.machine()}"
    if intent == "uptime":
        p = Path("/proc/uptime")
        if p.exists():
            sec = int(float(p.read_text().split()[0]))
            return f"up {sec // 86400} days, {sec % 86400 // 3600} hours, {sec % 3600 // 60} minutes"
        return "uptime is not available through the reference implementation on this system"
    if intent == "date_time":
        return time.strftime("%Y-%m-%d %H:%M:%S")
    if intent == "env_get":
        return os.environ.get(s["var"], "")
    if intent == "path_show":
        return "\n".join(os.environ.get("PATH", "").split(os.pathsep))
    if intent == "disk_free":
        u = shutil.disk_usage(Path(root) / s.get("dir", "."))
        return f"total {u.total} used {u.used} free {u.free}"
    if intent == "memory_usage":
        p = Path("/proc/meminfo")
        return "\n".join(p.read_text().splitlines()[:3]) if p.exists() else "memory usage is not available here"
    if intent == "cpu_info":
        return f"{platform.processor() or platform.machine()} ({os.cpu_count()} logical processors)"
    if intent == "extract":
        src, dst = Path(root) / s["src"], Path(root) / s.get("dst", ".")
        dst.mkdir(parents=True, exist_ok=True)
        if zipfile.is_zipfile(src):
            with zipfile.ZipFile(src) as z:
                for n in z.namelist():
                    if not str((dst / n).resolve()).startswith(str(dst.resolve())):
                        raise OsError(f"refused: archive entry {n!r} escapes the destination")
                z.extractall(dst)
        elif tarfile.is_tarfile(src):
            with tarfile.open(src) as t:
                for m in t.getmembers():
                    if not str((dst / m.name).resolve()).startswith(str(dst.resolve())):
                        raise OsError(f"refused: archive entry {m.name!r} escapes the destination")
                t.extractall(dst, filter="data") if sys.version_info >= (3, 12) else t.extractall(dst)
        else:
            raise OsError(f"{s['src']} is not a zip or tar archive")
        return ""
    if intent == "unique_lines":
        p = Path(root) / s["path"]
        return "\n".join(sorted(set(p.read_text(encoding="utf-8", errors="replace").splitlines())))
    if intent == "word_count":
        p = Path(root) / s["path"]
        return str(len(p.read_text(encoding="utf-8", errors="replace").split()))
    raise OsError(f"no reference implementation for {intent}")


# ================================================================================ sentences
HOST = r"([A-Za-z0-9][A-Za-z0-9\-.]*[A-Za-z0-9]|[0-9a-fA-F:]+)"
NAME = r"([\w.\-]+)"


def _f(pattern: str, t: str):
    return re.fullmatch(pattern, t, re.I)


def parse_os(t: str):
    """Sentence -> (intent, slots) or None.  Arguments that fail validation make the frame not apply."""
    t = t.strip().rstrip("?.!")
    t = re.sub(r"^(?:please|can you|could you)\s+", "", t, flags=re.I)

    def done(intent, **slots):
        try:
            check({k: v for k, v in slots.items() if v is not None})
        except OsError:
            return None
        return intent, slots
    if _f(r"(?:who\s+am\s+i|whoami|(?:show|print|what\s+is)\s+(?:me\s+)?(?:my|the\s+current)\s+user\s*name|what\s+(?:is|'s)\s+my\s+user\s*name)", t):
        return done("whoami")
    if _f(r"(?:hostname|(?:show|print|what\s+is|what's)\s+(?:the\s+|this\s+)?(?:computer|machine|host)\s*name)", t):
        return done("hostname")
    if _f(r"(?:(?:what|which)\s+(?:os|operating\s+system)(?:\s+version)?\s+(?:is\s+this|am\s+i\s+(?:on|using)|do\s+i\s+have)|show\s+(?:the\s+)?(?:os|operating\s+system)\s+version)", t):
        return done("os_version")
    if _f(r"(?:how\s+long\s+has\s+(?:this|the)\s+(?:machine|computer|system)\s+been\s+(?:up|running|on)|show\s+(?:the\s+)?uptime)", t):
        return done("uptime")
    if _f(r"(?:what\s+(?:is|'s)\s+the\s+(?:current\s+)?(?:date|time)(?:\s+and\s+time)?|show\s+(?:the\s+)?(?:current\s+)?(?:date|time))", t):
        return done("date_time")
    m = _f(rf"(?:show|print|get|what\s+is)\s+(?:the\s+)?(?:value\s+of\s+)?(?:the\s+)?(?:environment\s+variable|env\s+var(?:iable)?)\s+(\w+)", t) or _f(r"echo\s+\$(\w+)", t)
    if m:
        return done("env_get", var=m.group(1))
    m = _f(r"set\s+(?:the\s+)?(?:environment\s+variable|env\s+var(?:iable)?)\s+(\w+)\s+(?:to|=)\s+(.+)", t)
    if m:
        v = m.group(2).strip().strip("\"'")
        return done("env_set", var=m.group(1), value=v)
    if _f(r"(?:show|print|list)\s+(?:the\s+|my\s+)?path(?:\s+variable)?|what\s+is\s+in\s+my\s+path", t):
        return done("path_show")
    m = _f(r"(?:how\s+much\s+(?:free\s+)?(?:disk\s+)?space\s+(?:is\s+)?(?:there|free|left|available)(?:\s+(?:on|in)\s+(\S+))?|show\s+(?:the\s+)?(?:free\s+)?disk\s+space(?:\s+(?:on|of)\s+(\S+))?)", t)
    if m:
        return done("disk_free", dir=(m.group(1) or m.group(2) or "."))
    if _f(r"(?:show|print)\s+(?:the\s+)?(?:memory|ram)(?:\s+usage)?|how\s+much\s+(?:memory|ram)\s+is\s+(?:used|free)", t):
        return done("memory_usage")
    if _f(r"(?:show|print|what\s+is)\s+(?:the\s+|my\s+)?cpu(?:\s+(?:info|model|cores))?|how\s+many\s+(?:cpu\s+)?cores(?:\s+do\s+i\s+have)?", t):
        return done("cpu_info")
    if _f(r"(?:list|show)\s+(?:all\s+|the\s+)?(?:running\s+)?processes", t):
        return done("list_processes")
    m = _f(rf"(?:kill|stop|terminate|end)\s+(?:the\s+)?process\s+(?:named\s+|called\s+|with\s+(?:id|pid)\s+)?{NAME}", t)
    if m:
        v = m.group(1)
        return done("kill_process", pid=v) if v.isdigit() else done("kill_process", name=v)
    m = _f(rf"(?:find|show|look\s+for)\s+(?:the\s+)?process\s+(?:named\s+|called\s+)?{NAME}", t) or _f(rf"is\s+{NAME}\s+running", t)
    if m:
        return done("find_process", name=m.group(1))
    m = _f(rf"ping\s+{HOST}", t) or _f(rf"check\s+(?:if\s+)?{HOST}\s+is\s+(?:reachable|up|online)", t)
    if m:
        return done("ping", host=m.group(1))
    m = _f(rf"(?:resolve|look\s*up|dns\s+lookup(?:\s+for)?)\s+{HOST}", t)
    if m:
        return done("dns_lookup", host=m.group(1))
    if _f(r"(?:show|print|what\s+is)\s+(?:my\s+)?(?:local\s+)?ip(?:\s+address(?:es)?)?", t):
        return done("show_ip")
    if _f(r"(?:show|list)\s+(?:the\s+)?(?:listening|open)\s+ports", t):
        return done("listening_ports")
    m = _f(r"download\s+(https?://\S+)(?:\s+(?:to|as|into)\s+(\S+))?", t)
    if m:
        url = m.group(1)
        return done("download", url=url, dst=m.group(2) or (url.rstrip("/").rsplit("/", 1)[-1] or "download.out"))
    m = _f(r"(status|start|stop|restart)\s+(?:the\s+)?service\s+([\w.@\-]+)", t) or \
        _f(r"show\s+(?:the\s+)?(status)\s+of\s+(?:the\s+)?service\s+([\w.@\-]+)", t)
    if m:
        return done("service_" + m.group(1).lower(), service=m.group(2))
    m = _f(r"make\s+(\S+)\s+executable", t)
    if m:
        return done("make_executable", path=m.group(1).strip("\"'"))
    m = _f(r"(?:extract|unzip|unpack)\s+(\S+)(?:\s+(?:to|into)\s+(\S+))?", t)
    if m:
        return done("extract", src=m.group(1).strip("\"'"), dst=(m.group(2) or ".").strip("\"'"))
    m = _f(r"(?:show|list|print)\s+(?:the\s+)?(?:unique|distinct)\s+lines\s+(?:of|in)\s+(\S+)", t)
    if m:
        return done("unique_lines", path=m.group(1).strip("\"'"))
    m = _f(r"how\s+many\s+words\s+(?:are\s+)?(?:in|does)\s+(\S+?)(?:\s+have)?", t) or _f(r"count\s+(?:the\s+)?words\s+in\s+(\S+)", t)
    if m:
        return done("word_count", path=m.group(1).strip("\"'"))
    return None


def split_steps(text: str) -> list[str]:
    """'a; b then c' -> ['a','b','c'] (separators inside quotes are kept)."""
    steps, cur, quote = [], [], ""
    i = 0
    while i < len(text):
        ch = text[i]
        if quote:
            cur.append(ch)
            if ch == quote:
                quote = ""
        elif ch in "\"'":
            quote = ch
            cur.append(ch)
        elif ch == ";":
            steps.append("".join(cur))
            cur = []
        elif re.match(r"\s+then\s+", text[i:], re.I) and text[i].isspace():
            steps.append("".join(cur))
            cur = []
            i += re.match(r"\s+then\s+", text[i:], re.I).end() - 1
        else:
            cur.append(ch)
        i += 1
    steps.append("".join(cur))
    return [x.strip() for x in steps if x.strip()]
