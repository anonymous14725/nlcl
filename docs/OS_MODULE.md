# OS module: English -> PowerShell, cmd, bash, zsh (macOS), POSIX sh

One sentence, five terminals (`nlcl/oscmd.py`, `nlcl/modules/os_mod.py`):

    > kill process named notepad
      PowerShell   Stop-Process -Name 'notepad' -Force
      cmd          taskkill /f /im "notepad.exe"
      bash (Linux) pkill -- 'notepad'
      zsh (macOS)  pkill -- 'notepad'
      POSIX sh     pkill -- 'notepad'

Intents (27 OS + the file-system ones of `shell.py`): whoami, hostname, os_version, uptime, date_time, env_get, env_set,
path_show, disk_free, memory_usage, cpu_info, list_processes, find_process, kill_process, ping, dns_lookup, show_ip,
listening_ports, download, service_status/start/stop/restart, make_executable, extract, unique_lines, word_count.
File-system intents render for all five targets too (macOS uses BSD `sed -i ''`, `stat`; cmd falls back to PowerShell
through `-EncodedCommand`, which is lossless and needs no quoting).

## Scripts

    create an os script called nightly with steps "make a folder called backup then copy a.txt to backup then delete the file old.txt"

builds `scripts/nightly.ps1 .cmd .sh .zsh .posix.sh` and `scripts/README.md` (each step, its risk, whether it was understood).
Steps that delete / kill / stop / start ask first (`ASSUME_YES=1` skips). A step that is not understood stops the script with
exit code 2. `with targets "windows"` / `"macos"` / `"linux"` / `"unix"` limits the output.

## Safety

* Arguments are validated (host names, pids, service names, variable names, URLs) or quoted for the target; cmd refuses
  arguments containing `" % ^ & | < >` instead of escaping them.
* NLCL itself never kills a process, starts or stops a service, downloads or installs anything: those intents are *preview
  only* (it prints the commands). Read-only intents are run by a Python reference implementation.
* Archive extraction refuses entries that escape the destination.

## What was verified where

bash and POSIX sh (dash): every file-system and read-only OS intent is cross-checked against the Python reference by running it,
and generated scripts are executed (including the confirmation and "not understood" paths) in the test suite.
PowerShell is syntax-checked by the PowerShell AST parser whenever `powershell` / `pwsh` is installed (on Windows it is;
the development sandbox had none). cmd and zsh output is rendered and shaped but not executed here.
Run `tests/test_os.py` on Windows / macOS: the cross-check uses whatever shell is installed.
