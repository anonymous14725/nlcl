# NLCL hybrid — build & test.
#
# This file deliberately uses '>' as the recipe prefix (.RECIPEPREFIX, GNU
# make >= 3.82) instead of a leading TAB: recipes can then never break when an
# editor, a terminal or a copy-paste turns TABs into spaces — the classic
# "missing separator (did you mean TAB instead of 8 spaces?)" error on Windows.
# Every command line below therefore starts with '>'.
#
# Windows note: every python-side tool runs as `python -m ...`, and the recipe
# installs what it needs into the ACTIVE interpreter first (the .venv python).
# That kills "make (e=2): maturin not found" for good: while the venv is
# active, `python` IS the venv's interpreter, so pip, maturin and pytest
# always resolve inside the venv — no PATH games, and nothing to re-install
# by hand after recreating the venv.  `pip install` of an already-satisfied
# package is a fast, offline no-op.

.RECIPEPREFIX := >

.PHONY: all build-rust build-py preflight test test-rust test-py integration web fmt lint clean

# ---- audit fix: the user's release build died with `os error 112` (disk
# full) after ~1 GB of artifacts. Every build target now PREFLIGHTS free
# space and fails with a human-readable message instead of a linker
# PDB error. Needs: 6 GB for a release build of this workspace.
MIN_FREE_MB ?= 6000

preflight:
>python -c "import shutil,sys; free=shutil.disk_usage('.').free; need=int('$(MIN_FREE_MB)')*1024*1024; sys.exit(0 if free>=need else 1)" \
|| (echo ""; echo "NOT ENOUGH DISK SPACE for a release build."; \
        echo "Need at least $(MIN_FREE_MB) MB free (found $$((`python -c "import shutil;print(shutil.disk_usage('.').free//1048576)"`)) MB)."; \
        echo "Free it (cargo clean, pip cache purge, empty %%TEMP%%) or set CARGO_TARGET_DIR"; \
        echo "to a drive with more space, e.g.:"; \
        echo "  setx CARGO_TARGET_DIR \"D:\\rust-target\""; \
        echo "(then open a NEW terminal and run make again)"; exit 2)

all: preflight build-rust build-py

build-rust: preflight
>cargo build --release --workspace

build-py: build-rust
>python -m pip install -q maturin
>python -m maturin develop --release

test-rust:
>cargo test --workspace

test-py:
>python -m pip install -q pytest pytest-asyncio pynacl
>python -m pytest tests/python -v

test: test-rust test-py guard

# the CI guards, runnable locally: no shipped signing keys, no committed
# secrets, forbid(unsafe_code) really present in the Rust core
guard:
>python scripts/guards.py

integration:
>python -m pip install -q pytest pytest-asyncio pynacl
>cargo test --workspace && python -m pytest tests/python -v

web:
>python -m nlcl web

# v3.0 — the AgenticOS native launcher (std-only Rust; compiles in seconds)
launcher:
>cargo build -p agenticos --release

# v3.0 — the seven layers of architecture v9.0, one command
v9:
>python -m nlcl v9

fmt:
>cargo fmt --all

lint:
>cargo clippy --workspace -- -D warnings

clean:
>cargo clean
>-python -c "import shutil, glob; [shutil.rmtree(p, ignore_errors=True) for p in ['dist'] + glob.glob('*.egg-info')]"

# ---- v10: the OS-level image pipeline (non-root, Alpine/musl) ---------
ISO_STAGING ?= /var/lib/nlcl/builds/staging
OS_ROOTFS ?= /home/z/my-project/build/os-rootfs
TOOLS_ROOTFS ?= /home/z/my-project/build/tools-rootfs

iso:
>python scripts/build_iso.py --staging $(ISO_STAGING) --rootfs $(OS_ROOTFS) --tools-rootfs $(TOOLS_ROOTFS) --label NLCL_AGENTOS

iso-selftest:
>python -c "import sys; sys.path.insert(0,'scripts'); import build_iso; print('build_iso import OK')"
>python -m nlcl self-test
