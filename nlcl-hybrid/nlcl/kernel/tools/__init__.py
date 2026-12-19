"""Kernel tool plane: the Body (Glass Box Part II) — registry, dispatcher,
capability table, sandbox, and the builtin tool set."""
from .capability import CapabilityTable, Grant, GrantRequest      # noqa: F401
from .dispatcher import Dispatcher, UnresolvedOperation            # noqa: F401
from .manifest import Tool, sign_manifest                         # noqa: F401
from .registry import ToolRegistry, RegistryError                  # noqa: F401
from .sandbox import Sandbox, SandboxTimeout, ToolResult           # noqa: F401
from ._path import safe_path, workspace_root                      # noqa: F401


def build_tool_plane(node_key_hex: str = "", hardware_profile=None,
                     modules: dict | None = None, state=None,
                     home=None, username: str | None = None,
                     audit_sink=None, trace_sink=None,
                     principal: str = "user:admin"):
    """Wire the whole body: probe -> registry -> capabilities -> dispatcher."""
    from pathlib import Path
    from .builtin import builtin_tools
    hw = hardware_profile
    if hw is None:
        from ...hardware import probe_hardware
        hw = probe_hardware()
    registry = ToolRegistry(node_key_hex=node_key_hex, audit_sink=audit_sink)
    env = registry.probe_environment(hw)
    caps = CapabilityTable.with_defaults(username)
    sandbox = Sandbox(container_runtime=hw.has_container_runtime or None)
    outcome = registry.register_builtins(
        builtin_tools(modules, state, home))
    disp = Dispatcher(registry, caps, sandbox,
                      audit_sink=audit_sink, trace_sink=trace_sink,
                      principal=principal)
    return {"registry": registry, "capabilities": caps, "sandbox": sandbox,
            "dispatcher": disp, "hardware": hw, "outcome": outcome}


__all__ = ["build_tool_plane", "ToolRegistry", "Dispatcher", "CapabilityTable",
           "Sandbox", "Tool", "ToolResult", "safe_path", "workspace_root"]
