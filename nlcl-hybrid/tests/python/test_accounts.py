"""test_accounts — the login gate: PBKDF2 verifiers, lockout, fail-closed."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from nlcl.security.accounts import (AccountError, UserStore,
                                    LOCKOUT_AFTER)
from nlcl.security.session import SessionManager


def test_create_and_verify(tmp_path):
    st = UserStore(tmp_path)
    assert not st.installed
    st.create_user("mahdi", "correct-horse-battery", role="admin")
    assert st.installed
    u = st.verify("mahdi", "correct-horse-battery")
    assert u.is_admin and u.username == "mahdi"


def test_wrong_password_refused(tmp_path):
    st = UserStore(tmp_path)
    st.create_user("mahdi", "correct-horse-battery")
    with pytest.raises(AccountError):
        st.verify("mahdi", "wrong password")


def test_lockout_after_burst(tmp_path):
    st = UserStore(tmp_path)
    st.create_user("mahdi", "correct-horse-battery")
    for _ in range(LOCKOUT_AFTER):
        with pytest.raises(AccountError):
            st.verify("mahdi", "nope-nope-nope")
    # the account is now locked: even the RIGHT password is refused
    with pytest.raises(AccountError, match="locked"):
        st.verify("mahdi", "correct-horse-battery")


def test_password_never_stored(tmp_path):
    st = UserStore(tmp_path)
    st.create_user("mahdi", "correct-horse-battery")
    raw = (tmp_path / "users.json").read_text(encoding="utf-8")
    assert "correct-horse-battery" not in raw
    assert "verifier" in json.loads(raw)["users"][0]


def test_username_rules(tmp_path):
    st = UserStore(tmp_path)
    with pytest.raises(AccountError):
        st.create_user("x", "long-enough-password")      # too short
    with pytest.raises(AccountError):
        st.create_user("Invalid Name", "long-enough-password")
    with pytest.raises(AccountError):
        st.create_user("mahdi", "short")                  # weak password
    with pytest.raises(AccountError):
        st.create_user("mahdi", "long-enough-password")  # ok
        st.create_user("mahdi", "another-long-password")  # duplicate


def test_corrupt_store_is_fail_closed(tmp_path):
    st = UserStore(tmp_path)
    st.create_user("mahdi", "correct-horse-battery")
    (tmp_path / "users.json").write_text("{ corrupt", encoding="utf-8")
    st2 = UserStore(tmp_path)
    assert not st2.installed            # nobody logs in from a corrupt store


def test_sessions(tmp_path):
    st = UserStore(tmp_path)
    st.create_user("mahdi", "correct-horse-battery", role="admin")
    sm = SessionManager(ttl=0.05)
    s = sm.login(st, "mahdi", "correct-horse-battery")
    assert sm.lookup(s.token).username == "mahdi"
    import time
    time.sleep(0.06)
    assert sm.lookup(s.token) is None      # expired
    with pytest.raises(AccountError):
        sm.login(st, "mahdi", "nope-nope-nope")
