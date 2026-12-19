"""Web boot: start the Glass Box Workbench (LSME Part I) from one command.

``python -m nlcl web`` -> POST + tool plane + live environment + the
four-pane Persian workbench on http://127.0.0.1:8765 with the same
username/password login as the REPL boot.  The vault pane carries the
forge panel: one English sentence -> the same 8 gates + canary, then
call the promoted tool from the page.
"""
from __future__ import annotations

import tempfile
from pathlib import Path


def web_boot(port: int = 8765, host: str = "127.0.0.1",
             profile: str = "mid", require_auth: bool = True) -> int:
    import os
    # the OS service sets NLCL_HOME=/var/lib/nlcl; a dev checkout keeps
    # the relative .nlcl default
    NLCL_HOME = Path(os.environ.get("NLCL_HOME", ".nlcl"))
    from ..boot.config_loader import write_default_configs
    from ..boot.bootloader import boot
    from ..hardware import probe_hardware
    from ..kernel.tools import build_tool_plane
    from ..language_path import SentencePipeline
    from ..live.environment import LiveEnvironment
    from ..live.trace import TraceHub
    from ..live.workbench.server import WorkbenchState, serve
    from ..live.workbench.server import WorkbenchState as _WS
    from ..security.accounts import UserStore
    from ..security.session import SessionManager

    home = Path(tempfile.gettempdir()) / "nlcl-session"
    home.mkdir(parents=True, exist_ok=True)
    paths = {p.stem: p for p in write_default_configs(home / "profiles")}
    cfg_path = paths.get(profile, paths["mid"])

    # standalone web boot (no kernel plane) — full language path + body + self
    pipeline = SentencePipeline(NLCL_HOME, tier=profile)
    hub = TraceHub()
    hw = probe_hardware()
    users = UserStore(NLCL_HOME)
    if require_auth and not users.installed:
        print("no account installed — run: python -m nlcl install")
        return 1
    sessions = SessionManager()
    tool_plane = build_tool_plane(hardware_profile=hw,
                                  modules=pipeline.modules,
                                  state=pipeline.state,
                                  home=NLCL_HOME,
                                  audit_sink=lambda e: hub.emit(
                                      "tools", e.get("type", "event"), e),
                                  trace_sink=hub.sink("tools"),
                                  principal="kernel")
    pipeline.attach_tools(tool_plane, hub)
    live = LiveEnvironment(NLCL_HOME, pipeline.state,
                           capability_checker=tool_plane["capabilities"].vault_checker(),
                           audit_sink=lambda e: hub.emit(
                               "vault", e.get("type", "event"), e),
                           hub=hub)
    # the owner = the installed admin account (login names must match it)
    owner = next((u.username for u in users.users.values()
                  if u.role == "admin"),
                 next(iter(users.users), "admin"))
    from ..v9 import build_v9
    state = WorkbenchState(pipeline, live, tool_plane, hub, users, sessions,
                           hw, profile, owner, v9=build_v9(NLCL_HOME / "v9"))
    srv = serve(state, host=host, port=port)
    print(f"AgenticOS Workbench on http://{host}:{port} "
          f"(backend={hw.python_version}, tools="
          f"{len(tool_plane['registry'].tools)}, vault at "
          f"{NLCL_HOME.resolve() / 'evolved'}, v10 facade attached)")
    print("Ctrl+C to stop.")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nshutting down…")
    finally:
        live.shutdown()
        srv.server_close()
    return 0
