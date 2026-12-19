"""Shim: the vendored hybrid layer imports ``from ..interpreter import Interpreter``;
this package's applier provides the same interface (apply_all -> Outcome)."""
from ..applier import Interpreter, Outcome  # noqa: F401
