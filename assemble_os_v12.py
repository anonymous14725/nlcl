#!/usr/bin/env python3
"""Assemble the NLCL AgentOS v12 rootfs (non-root).

Extends the v11 assembly with the v12 autonomy planes:
  * settle     the auto-installer (boot service + login kick) — the OS
               installs itself onto the first BLANK disk it finds
  * guardian   the supervisor of every service + generated program,
               with the precise-blocker reporting
  * pretrain   the in-OS brain pre-training refresh service
  * the pre-trained brain v12 weights (telemetry_moe_pre.npz) + the
    curriculum trainer + the shipped pre-train corpus asset
  * graphs     the four editable autonomy graphs live in
               /var/lib/nlcl/graphs (code defaults; user overrides are
               created by the Workbench Graphs tab / nlcl graphs edit)
  * nlcl-shell now KICKS settle on login (the user requirement: "as
    soon as the user logs in as nlcl, it installs itself")

Identity continuity: the account store + audit chain from the previous
rootfs husk are carried over, and the SAME credential-card passwords
are set, so the v10/v11 card keeps working on v12.
"""
from __future__ import annotations

import crypt
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

R = Path(sys.argv[1]).resolve()
SRC = Path(sys.argv[2]).resolve()
RUST_SO = Path(sys.argv[3]).resolve() if len(sys.argv) > 3 else None
HUSK = Path(sys.argv[4]).resolve() if len(sys.argv) > 4 else None

NLCL_PW = os.environ.get("NLCL_PW", "")
ROOT_PW = os.environ.get("ROOT_PW", "")

if not NLCL_PW or not ROOT_PW:
    print("ERROR: set NLCL_PW and ROOT_PW env vars")
    sys.exit(1)


def sh(path: str, data: str, mode: int = 0o644):
    p = R / path
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(data)
    os.chmod(p, mode)


def sha512_crypt(pw: str) -> str:
    return crypt.crypt(pw, crypt.mksalt(crypt.METHOD_SHA512))


def main() -> None:
    # ------------------------------------------------------------ 1. sources
    site = next((R / "usr/lib").glob("python3*/site-packages"))
    print("site-packages:", site)
    if (site / "nlcl").exists():
        shutil.rmtree(site / "nlcl")
    shutil.copytree(SRC / "nlcl", site / "nlcl",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc",
                                                  "brain-store"))
    for f in ("telemetry_moe_v1.npz", "training_report.json",
              "telemetry_moe_v2.npz", "training_report_v2.json",
              "telemetry_moe_pre.npz", "pretrain_report.json"):
        src = SRC / "nlcl" / "brain" / "weights" / f
        if src.exists():
            (site / "nlcl" / "brain" / "weights").mkdir(parents=True,
                                                        exist_ok=True)
            shutil.copy2(src, site / "nlcl" / "brain" / "weights" / f)
        else:
            print(f"NOTE: {f} not shipped (kept the fallback)")
    # the Rust core: the compiled PyO3 extension (nlcl.kernel._rust)
    if RUST_SO is not None and RUST_SO.exists():
        shutil.copy2(RUST_SO, site / "nlcl_rust.abi3.so")
        print("rust core installed:", site / "nlcl_rust.abi3.so",
              f"({RUST_SO.stat().st_size // 1024} KiB)")
    else:
        print("WARNING: no compiled nlcl_rust — fallback plane only")
    # scripts: the in-OS self-build, the brain trainers (v1/v2/pretrain),
    # the telemetry sampler, the guards
    shutil.rmtree(R / "usr/share/nlcl", ignore_errors=True)
    (R / "usr/share/nlcl/scripts").mkdir(parents=True, exist_ok=True)
    for f in ("build_iso.py", "train_brain.py", "train_brain_v2.py",
              "pretrain_brain.py", "telemetry_sampler.py", "guards.py",
              "build_verification_calib.py"):
        p = SRC / "scripts" / f
        if p.exists():
            shutil.copy2(p, R / "usr/share/nlcl/scripts" / f)
    # v12: the shipped pre-train corpus (real telemetry the factory
    # trained on — the in-OS service subsamples it for the refresh pass)
    (R / "usr/share/nlcl/assets").mkdir(parents=True, exist_ok=True)
    corpus_src = Path(os.environ.get("NLCL_CORPUS", ""))
    if corpus_src.exists():
        shutil.copy2(corpus_src, R / "usr/share/nlcl/assets" /
                     "pretrain-corpus.jsonl")
        print("pretrain corpus asset:",
              f"{corpus_src.stat().st_size // (1 << 20)} MiB")
    else:
        print("WARNING: pretrain corpus asset not provided "
              "(NLCL_CORPUS unset) — the in-OS service trains on live "
              "telemetry only")
    shutil.rmtree(R / "usr/share/nlcl/src", ignore_errors=True)
    shutil.copytree(SRC, R / "usr/share/nlcl/src",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc",
                                                  "target", "_demo_out",
                                                  "brain-store", ".git",
                                                  ".pytest_cache", ".nlcl"))
    # the Rust launcher (static musl binary, built by the factory)
    ag = SRC / "target/release/agenticos"
    if not ag.exists():
        ag = SRC / "target/x86_64-unknown-linux-musl/release/agenticos"
    if ag.exists():
        shutil.copy2(ag, R / "usr/bin/agenticos")
        os.chmod(R / "usr/bin/agenticos", 0o755)
    else:
        print("WARNING: agenticos launcher not built (copying shipped one)")
        shipped = HUSK / "usr/bin/agenticos" if HUSK else None
        if shipped and shipped.exists():
            shutil.copy2(shipped, R / "usr/bin/agenticos")

    # -------------------------------------------------- 1b. v10/v11 identity
    if HUSK is not None:
        for sub in ("var/lib/nlcl",):
            src = HUSK / sub
            dst = R / sub
            if src.exists():
                # the graphs dir is code-owned: never carry stale graphs
                shutil.rmtree(src / "graphs", ignore_errors=True)
                shutil.rmtree(dst, ignore_errors=True)
                shutil.copytree(src, dst)
                print("carried over identity:", sub)

    # ------------------------------------------------------- 2. boot configs
    sh("etc/hostname", "nlcl-agentos\n")
    sh("etc/network/interfaces",
       "auto lo\niface lo inet loopback\n\nauto eth0\niface eth0 inet dhcp\n"
       "    hostname nlcl-agentos\n")
    sh("etc/inittab", """# NLCL AgentOS v12 — inittab
::sysinit:/sbin/openrc sysinit
::wait:/sbin/openrc boot
::wait:/sbin/openrc default
tty1::respawn:/usr/bin/nlcl-desktop-console
tty2::respawn:/sbin/getty 38400 tty2
tty3::respawn:/sbin/getty 38400 tty3
ttyS0::respawn:/sbin/getty -L 115200 ttyS0 vt100
::shutdown:/sbin/openrc shutdown
""")
    sh("etc/issue", """\\S \\n \\l

NLCL AgentOS 12.0 - the self-building autonomous OS
(v12: it installs ITSELF onto a blank disk at boot/login, supervises
 everything it generates, pre-trains its brain, and its autonomy is
 user-editable through the graphs — now with the v16 neural
 verification layer in the core: OOD + QFI + learned critic +
 the Ising certificate on every decision)

""")
    sh("etc/motd", """
+------------------------------------------------------------------+
|  NLCL AgentOS 12.0  -  the OS that installs and supervises itself |
|                                                                  |
|  login .... 'nlcl' (password on the credential card)             |
|  the OS  . installs itself onto the first BLANK disk it finds    |
|            (watch the settle banner; nlcl settle status)         |
|  monitor .. Workbench -> Monitor tab (http://<vm-ip>:8000)       |
|            processes, services, repairs, precise blockers        |
|  graphs ... Workbench -> Graphs tab, or: nlcl graphs edit <name> |
|            the autonomy is EDITABLE DATA; hot-reloaded           |
|  verify ... nlcl verify status|assess|certify|trust             |
|            (the v16 core: OOD 5-method ensemble + QFI Fisher      |
|             sensitivity + learned safety critic + the Ising        |
|             certificate — three questions on every decision)      |
|  brain .... pre-trained (curriculum) + live refresh on this boot |
|  console .. nlcl status | nlcl top | nlcl env | nlcl --help      |
|  install .. nlcl-install /dev/sda    (ERASES that disk)         |
|  selfbuild   nlcl rebuild            (self-healing build loop)   |
|                                                                  |
|  every action is signed, logged and auditable.                   |
+------------------------------------------------------------------+
""")

    # --------------------------------------------------------- 3. accounts
    def ensure_user(name: str, pw: str, uid: int, home: str, shell: str):
        p = R / "etc/passwd"
        lines = [ln for ln in p.read_text().splitlines()
                 if not ln.startswith(name + ":")]
        lines.append(f"{name}:x:{uid}:{uid}:NLCL AgentOS {name}:{home}:{shell}")
        p.write_text("\n".join(lines) + "\n")
        sh_line = f"{name}:{sha512_crypt(pw)}:20000:0:99999:7:::"
        s = R / "etc/shadow"
        slines = [ln for ln in s.read_text().splitlines()
                  if not ln.startswith(name + ":")]
        slines.append(sh_line)
        s.write_text("\n".join(slines) + "\n")

    ensure_user("root", ROOT_PW, 0, "/root", "/bin/sh")
    ensure_user("nlcl", NLCL_PW, 1000, "/home/nlcl", "/usr/bin/nlcl-shell")
    g = R / "etc/group"
    glines = [ln for ln in g.read_text().splitlines()
              if not ln.startswith("nlcl:")]
    glines.append("nlcl:x:1000:nlcl")
    g.write_text("\n".join(glines) + "\n")
    for name, uid in (("chrony", 100), ("messagebus", 101)):
        try:
            pl = [ln for ln in (R / "etc/passwd").read_text().splitlines()
                  if not ln.startswith(name + ":")]
            pl.append(f"{name}:x:{uid}:{uid}:system user:/dev/null:/sbin/nologin")
            (R / "etc/passwd").write_text("\n".join(pl) + "\n")
            gl2 = [ln for ln in (R / "etc/group").read_text().splitlines()
                   if not ln.startswith(name + ":")]
            gl2.append(f"{name}:x:{uid}:")
            (R / "etc/group").write_text("\n".join(gl2) + "\n")
        except OSError:
            pass
    (R / "root").mkdir(exist_ok=True)
    (R / "home/nlcl").mkdir(parents=True, exist_ok=True)
    sh("home/nlcl/.profile",
       "export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:"
       "/sbin:/bin\n"
       "export NLCL_HOME=/var/lib/nlcl\n"
       "echo; nlcl status 2>/dev/null || true\n")
    sh("root/.profile",
       "export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:"
       "/sbin:/bin:/usr/local/bin\n")
    sh("etc/profile.d/00-nlcl.sh",
       "export NLCL_HOME=/var/lib/nlcl\nexport PATH=/usr/local/sbin:"
       "/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin\n")

    # v12: the login shell KICKS THE AUTO-INSTALLER (the requirement:
    # "as soon as the user enters nlcl + password, it installs itself").
    # kick() is idempotent (lock + done-marker safe) so a second login
    # never restarts anything.
    sh("usr/bin/nlcl-shell", """#!/bin/sh
# NLCL AgentOS v12 user shell: settle-kick, Glass Box, POSIX shell.
export NLCL_HOME=/var/lib/nlcl
export NLCL_LOG_DIR=/var/log/nlcl
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
clear 2>/dev/null
echo "NLCL AgentOS 12.0 - the Glass Box"
echo "auto-install: making sure the OS is settled onto a disk..."
/usr/local/bin/nlcl settle kick 2>/dev/null
echo "(settle status: 'nlcl settle status' | the live dashboard: 'nlcl top')"
nlcl status 2>/dev/null
echo
nlcl repl
exec /bin/sh
""", 0o755)

    # ------------------------- 4. state: carried by husk; dirs guaranteed
    var = R / "var/lib/nlcl"
    for d in ("evolved/parsers", "evolved/tools", "evolved/domains",
              "evolved/rules", "evolved/patches", "state", "audit",
              "logs", "workspace", "secrets", "hardware", "builds",
              "builds/ksynth", "builds/desktop", "research", "telemetry",
              "brain", "graphs", "settle", "guardian"):
        (var / d).mkdir(parents=True, exist_ok=True)
    (R / "var/log/nlcl").mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------- 5. services
    # v12 note: oneshot services use the Alpine start() pattern — services
    # defined via `command=` show up as [crashed] in rc-status once the
    # one-shot process exits (OpenRC checks the command is still alive).
    sh("etc/init.d/nlcl-state-restore", """#!/sbin/openrc-run

description="NLCL: restore persistent state (boot) + mount NLCL_STATE"
type=oneshot

depend() {
    need localmount
    before nlcl-home-fixup nlcl-agentd nlcl-settle
    after bootmisc modules
}

start() {
    ebegin "Restoring NLCL persistent state (mount + restore)"
    NLCL_HOME=/var/lib/nlcl NLCL_LOG_DIR=/var/log/nlcl \\
        /usr/bin/python3 -m nlcl state restore --wait 12
    eend $?
}
""", 0o755)
    sh("etc/init.d/nlcl-agentd", """#!/sbin/openrc-run

description="NLCL AgentOS autonomous daemon (agentd, v12: graph-driven cadence + settle kick)"
command="/usr/bin/python3"
command_args="-m nlcl daemon"
command_background=true
output_log=/var/log/nlcl/service-agentd.log
error_log=/var/log/nlcl/service-agentd.log
pidfile="/run/nlcl-agentd.pid"
directory=/

export NLCL_HOME=/var/lib/nlcl
export NLCL_LOG_DIR=/var/log/nlcl
export HOME=/root

depend() {
    need localmount
    after bootmisc modules net nlcl-state-restore
}
""", 0o755)
    sh("etc/init.d/nlcl-workbench", """#!/sbin/openrc-run

description="NLCL Glass Box Workbench (HTTP+SSE on :8000, v12 tabs: Monitor + Graphs)"
command="/usr/bin/python3"
command_args="-m nlcl web --port 8000 --host 0.0.0.0"
command_background=true
output_log=/var/log/nlcl/service-workbench.log
error_log=/var/log/nlcl/service-workbench.log
pidfile="/run/nlcl-workbench.pid"
directory=/var/lib/nlcl

export NLCL_HOME=/var/lib/nlcl
export NLCL_LOG_DIR=/var/log/nlcl
export HOME=/root

depend() {
    need localmount
    after bootmisc nlcl-agentd
}
""", 0o755)
    # v12: THE AUTO-INSTALLER SERVICE — the boot half of the settle
    sh("etc/init.d/nlcl-settle", """#!/sbin/openrc-run

description="NLCL settle: the auto-installer (installs the OS onto the first BLANK disk)"
command="/usr/bin/python3"
command_args="-m nlcl settle run"
command_background=true
output_log=/var/log/nlcl/service-settle.log
error_log=/var/log/nlcl/service-settle.log
pidfile="/run/nlcl-settle.pid"
directory=/

export NLCL_HOME=/var/lib/nlcl
export NLCL_LOG_DIR=/var/log/nlcl
export HOME=/root

depend() {
    need localmount
    after bootmisc modules nlcl-state-restore
    # v12: settle runs BEFORE agentd/workbench on purpose: the install
    # is the user's critical path; the heavy python imports of the other
    # services overlap the disk copy instead of delaying it
    before nlcl-agentd nlcl-workbench
}
""", 0o755)
    # v12: THE GUARDIAN — supervision of every generated program + service
    sh("etc/init.d/nlcl-guardian", """#!/sbin/openrc-run

description="NLCL guardian: supervises services + generated artifacts, repairs, explains precisely"
command="/usr/bin/python3"
command_args="-m nlcl guardian service"
command_background=true
output_log=/var/log/nlcl/service-guardian.log
error_log=/var/log/nlcl/service-guardian.log
pidfile="/run/nlcl-guardian.pid"
directory=/

export NLCL_HOME=/var/lib/nlcl
export NLCL_LOG_DIR=/var/log/nlcl
export HOME=/root

depend() {
    need localmount
    after bootmisc nlcl-agentd nlcl-workbench
}
""", 0o755)
    # v12: THE PRE-TRAIN REFRESH — one gentle curriculum pass. A oneshot
    # that DETACHES the job with nohup: the pass takes minutes on slow
    # (emulated) CPUs, but the service itself completes instantly, so
    # rc-status shows "started" (a command_background one-shot that exits
    # shows [crashed] and confuses the guardian's probes — found in the
    # live boot test).
    sh("etc/init.d/nlcl-pretrain", """#!/sbin/openrc-run

description="NLCL pretrain: the in-OS brain pre-training refresh (once per machine)"
type=oneshot

depend() {
    need localmount
    after bootmisc nlcl-agentd
}

start() {
    ebegin "Launching the brain pre-training refresh (detached)"
    NLCL_HOME=/var/lib/nlcl NLCL_LOG_DIR=/var/log/nlcl HOME=/root \
        nohup /usr/bin/python3 -m nlcl pretrain service \
        >>/var/log/nlcl/service-pretrain.log 2>&1 &
    eend $?
}
""", 0o755)
    sh("etc/init.d/nlcl-home-fixup", """#!/sbin/openrc-run

description="NLCL: fix live-overlay ownership for the user home"
type=oneshot

depend() {
    need localmount
    before nlcl-agentd nlcl-workbench
}

start() {
    ebegin "Fixing live-overlay ownership"
    chown -R 1000:1000 /home/nlcl /var/lib/nlcl /var/log/nlcl 2>/dev/null
    chmod 755 /home/nlcl
    eend 0
}
""", 0o755)

    def enable(svc: str, runlevel: str = "default"):
        d = R / f"etc/runlevels/{runlevel}"
        d.mkdir(parents=True, exist_ok=True)
        if not (R / f"etc/init.d/{svc}").exists():
            print(f"  (skipping {svc}: no such init script)")
            return
        link = d / svc
        if link.exists() or link.is_symlink():
            link.unlink()
        link.symlink_to(f"/etc/init.d/{svc}")

    for s in ("devfs", "dmesg"):
        enable(s, "sysinit")
    for s in ("modules", "sysctl", "hostname", "bootmisc", "syslog",
              "mdev"):
        enable(s, "boot")
    # the shutdown hook: one last full state flush so a power-off loses
    # nothing the agent learned in this session (nlcl state sync)
    sh("etc/init.d/nlcl-state-sync", """#!/sbin/openrc-run

description="NLCL: final state flush to the NLCL_STATE volume (shutdown)"
type=oneshot

depend() {
    need localmount
}

start() {
    ebegin "Flushing NLCL state to the persistent volume"
    NLCL_HOME=/var/lib/nlcl NLCL_LOG_DIR=/var/log/nlcl \\
        /usr/bin/python3 -m nlcl state sync
    eend $?
}
""", 0o755)

    for s in ("networking", "nlcl-state-restore", "nlcl-home-fixup",
              "nlcl-agentd", "nlcl-workbench", "nlcl-settle",
              "nlcl-guardian", "nlcl-pretrain", "dropbear", "chronyd"):
        enable(s, "default")
    enable("nlcl-state-sync", "shutdown")

    # ------------------------------------------------- 6. desktop console
    # tty1 runs the GENERATED desktop when a framebuffer exists, and a
    # normal getty otherwise — the console is never lost either way.
    sh("usr/bin/nlcl-desktop-console", """#!/bin/sh
# tty1 supervisor: generated desktop when fb0 exists, else getty.
export NLCL_HOME=/var/lib/nlcl
export NLCL_LOG_DIR=/var/log/nlcl
export PYTHONUNBUFFERED=1
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
if [ -e /dev/fb0 ] && [ -e /sys/class/graphics/fb0/virtual_size ]; then
    while :; do
        /usr/bin/python3 -m nlcl desktop-service >>/var/log/nlcl/service-desktop.log 2>&1
        sleep 2
    done
else
    exec /sbin/getty 38400 tty1
fi
""", 0o755)

    # -------------------------------------------------- 7. command wrappers
    sh("usr/local/bin/nlcl", """#!/bin/sh
export NLCL_HOME="${NLCL_HOME:-/var/lib/nlcl}"
export NLCL_LOG_DIR="${NLCL_LOG_DIR:-/var/log/nlcl}"
exec /usr/bin/python3 -m nlcl "$@"
""", 0o755)
    sh("usr/local/bin/AgenticOS", """#!/bin/sh
exec /usr/local/bin/nlcl "$@"
""", 0o755)
    sh("usr/local/bin/nlcl-install", """#!/bin/sh
# The disk installer: nlcl-install /dev/sda [--yes]
exec /usr/local/bin/nlcl install-disk "$@"
""", 0o755)
    sh("usr/local/bin/nlcl-rebuild", """#!/bin/sh
exec /usr/local/bin/nlcl rebuild "$@"
""", 0o755)

    # the UEFI fallback loader (installer asset), rebuilt factory-side
    (R / "usr/share/nlcl/efi").mkdir(parents=True, exist_ok=True)
    loader = R / "lib/ld-musl-x86_64.so.1"
    if loader.exists():
        moddir = R / "usr/lib/grub/x86_64-efi"
        if (moddir / "linux.mod").exists():
            argv = [str(loader), "--library-path",
                    f"{R}/lib:{R}/usr/lib",
                    str(R / "usr/bin/grub-mkimage"),
                    "-O", "x86_64-efi",
                    "-o", str(R / "usr/share/nlcl/efi/grubx64.efi"),
                    "-p", "/EFI/BOOT",
                    "-d", str(moddir),
                    "configfile", "linux", "normal", "echo", "search",
                    "search_label", "search_fs_uuid", "iso9660", "fat",
                    "ext2", "part_gpt", "part_msdos", "all_video", "boot",
                    "test", "sleep", "minicmd", "loadenv"]
            rr = subprocess.run(argv, capture_output=True, timeout=120)
            if rr.returncode != 0 or \
                    not (R / "usr/share/nlcl/efi/grubx64.efi").exists():
                print("WARNING: grub-mkimage failed:",
                      rr.stderr.decode()[-200:])
            else:
                print("grubx64.efi (installer asset) built OK")

    # ------------------------------------------------------------- 8. misc
    # v12.1 fix (found live on every boot: "ERROR: dropbear failed to
    # start" — the hostkey generator dies with 'Couldn't create new file
    # /etc/dropbear/...tmp: No such file or directory' because the
    # directory was never shipped. dropbear does NOT mkdir it itself.)
    (R / "etc/dropbear").mkdir(parents=True, exist_ok=True)
    sh("etc/modules",
       "e1000\ne1000e\nvirtio_net\nvfat\nexfat\nntfs3\nbochs\nvirtio-gpu\n"
       # USB storage chain at boot — flash drives are first-class
       "xhci_hcd\nxhci_pci\nehci_hcd\nehci_pci\nuhci_hcd\nusb_storage\n"
       "uas\n"
       # v12: the VMware/VirtualBox GPU adapters so the generated
       # desktop gets its framebuffer in the common VMs (envdetect
       # names the expected module; here we just load the common set)
       "vmwgfx\nvboxvideo\nmgag200\n")
    sh("etc/nlcl/nlcl.conf",
       json.dumps({
           "version": "12.0.0",
           "label": "NLCL_AGENTOS",
           "home": "/var/lib/nlcl",
           "log_dir": "/var/log/nlcl",
           "workbench_port": 8000,
           "autonomy": {"min_interval_s": 2.0,
                        "max_idle_interval_s": 30.0,
                        "evolve_every_cycles": 30, "hds_every_cycles": 60,
                        "grow_every_cycles": 900,
                        "research_every_cycles": 120,
                        "synth_every_cycles": 300},
           "v11_planes": {
               "kernel_synthesis": {"max_admitted": 8,
                                    "repair_budget": 5},
               "storage": {"read_only": True},
               "persistence": {"label": "NLCL_STATE",
                               "min_mb": 64},
               "research": {"sources": 11, "keyless": True},
               "desktop": {"generated": True},
               "rust_core": "nlcl_rust.abi3.so"},
           "v12_planes": {
               "settle": {"graph": "settle", "blank_only": True,
                          "trigger": "boot-service + login-kick"},
               "guardian": {"graph": "guardian",
                            "blockers": "/var/lib/nlcl/guardian/blockers.json"},
               "pretrain": {"graph": "pretrain",
                            "shipped_brain": "telemetry_moe_pre"},
               "graphs": {"dir": "/var/lib/nlcl/graphs",
                          "hot_reload": True},
           },
       }, indent=2) + "\n")
    sh("etc/sysctl.d/00-nlcl.conf",
       "kernel.dmesg_restrict=0\nvm.swappiness=40\n")
    print("ASSEMBLY DONE:", R)


if __name__ == "__main__":
    main()
