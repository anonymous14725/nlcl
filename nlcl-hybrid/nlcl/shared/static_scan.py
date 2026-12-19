"""Static source scan — ONE rulebook for every piece of code this OS
runs: vault modules, generated drivers, evolved skills.

The scan is the FIRST gate before any generated/imported module is
allowed to execute (A.3.6 / LSME §6): AST parse + forbidden imports and
calls.  It is deliberately conservative — anything that can reach the
outside world (subprocess, sockets, ctypes, native code) is forbidden
in modules the system wrote itself.
"""
from __future__ import annotations

import ast

FORBIDDEN_CALLS = {"eval", "exec", "__import__", "compile"}
FORBIDDEN_IMPORTS = {"subprocess", "socket", "ctypes", "multiprocessing"}
FORBIDDEN_ATTR_CALLS = {"system", "popen", "run"}     # os.* / subprocess.*
# generated device drivers additionally only need the crypto stdlib:
ALLOWED_FOR_DRIVERS = {"hashlib", "hmac", "os", "__future__"}


def scan_source(code: str, *, driver_mode: bool = False) -> list[str]:
    """Return the list of violations ([] == clean).

    driver_mode=True is stricter: a generated USB driver may import
    NOTHING outside the crypto stdlib allow-list (hashlib, hmac, os).
    """
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return [f"syntax: {e}"]
    bad: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                root = a.name.split(".")[0]
                if root in FORBIDDEN_IMPORTS:
                    bad.append(f"import {a.name}")
                elif driver_mode and root not in ALLOWED_FOR_DRIVERS:
                    bad.append(f"import {a.name} (drivers may only use "
                               f"{sorted(ALLOWED_FOR_DRIVERS)})")
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root in FORBIDDEN_IMPORTS:
                bad.append(f"from {node.module} import")
            elif driver_mode and root not in ALLOWED_FOR_DRIVERS \
                    and (node.module or ""):
                bad.append(f"from {node.module} import (drivers may only "
                           f"use {sorted(ALLOWED_FOR_DRIVERS)})")
        elif isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Name) and fn.id in FORBIDDEN_CALLS:
                bad.append(f"call {fn.id}()")
            if isinstance(fn, ast.Attribute) and fn.attr in FORBIDDEN_ATTR_CALLS:
                bad.append(f"call .{fn.attr}()")
    return sorted(set(bad))
