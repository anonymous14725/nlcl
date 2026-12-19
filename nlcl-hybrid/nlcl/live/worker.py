"""The live worker: an agent's code runs HERE, in its own OS process.

Protocol (JSON lines over stdio):
  parent -> {"id":..., "op":"call", "method":..., "args":[...]}
  worker -> {"id":..., "ok":true, "result":...} | {"id":..., "ok":false, "error":...}
  {"op":"selftest"} | {"op":"drain"}

Shadow mode validates a vault module against a clone of the live state
without ever importing it into the kernel process:

  python -m nlcl.live.worker --shadow <module.py> <state.json>
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path


def load_module(path: Path):
    spec = importlib.util.spec_from_file_location("nlcl_evolved_module", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)

    if "--shadow" in argv:
        i = argv.index("--shadow")
        module_path, state_file = Path(argv[i + 1]), Path(argv[i + 2])
        state = json.loads(state_file.read_text(encoding="utf-8")) \
            if state_file.exists() and state_file.stat().st_size else {}
        try:
            mod = load_module(module_path)
            if hasattr(mod, "run"):
                out = mod.run(state)
                ok = True if out is None else bool(out)
                payload = {"ok": ok,
                           "result": out if not isinstance(out, (dict, list)) else out}
            else:
                payload = {"ok": True, "result": "imported; no run() to call"}
        except Exception as e:                                  # noqa: BLE001
            payload = {"ok": False, "error": f"{type(e).__name__}: {e}"}
        print(json.dumps(payload, ensure_ascii=False, default=str))
        return 0 if payload["ok"] else 1

    if "--agent" in argv:
        module_path = Path(argv[argv.index("--agent") + 1])
        try:
            mod = load_module(module_path)
        except Exception as e:                                  # noqa: BLE001
            print(json.dumps({"ok": False, "fatal": f"{type(e).__name__}: {e}"}))
            return 1
        # readiness handshake: the parent waits for this exact line
        print(json.dumps({"op": "ready",
                          "module": module_path.name}), flush=True)
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except ValueError:
                print(json.dumps({"ok": False, "error": "bad json"}), flush=True)
                continue
            if msg.get("op") == "drain":
                hook = getattr(mod, "drain", None)
                if callable(hook):
                    hook()
                return 0
            if msg.get("op") == "selftest":
                hook = getattr(mod, "selftest", None)
                try:
                    out = hook() if callable(hook) else "imported ok"
                    print(json.dumps({"id": msg.get("id"), "ok": True,
                                      "result": str(out)[:2000]}, ensure_ascii=False),
                          flush=True)
                except Exception as e:                          # noqa: BLE001
                    print(json.dumps({"id": msg.get("id"), "ok": False,
                                      "error": str(e)[:2000]}), flush=True)
                continue
            method = msg.get("method")
            fn = getattr(mod, method, None)
            if not callable(fn):
                print(json.dumps({"id": msg.get("id"), "ok": False,
                                  "error": f"no method {method}"}), flush=True)
                continue
            try:
                out = fn(*(msg.get("args") or []))
                print(json.dumps({"id": msg.get("id"), "ok": True,
                                  "result": out}, ensure_ascii=False,
                                 default=str), flush=True)
            except Exception as e:                              # noqa: BLE001
                print(json.dumps({"id": msg.get("id"), "ok": False,
                                  "error": f"{type(e).__name__}: {e}"[:2000]},
                                 ensure_ascii=False), flush=True)
        return 0
    print("usage: worker --agent <module.py> | --shadow <module.py> <state.json>")
    return 2


if __name__ == "__main__":
    sys.exit(main())
