"""Relocate the control socket off a socket-hostile shared folder (fork patch 16, v1.0.6-pN).

``bind(2)`` on an AF_UNIX node inside a VirtualBox shared folder answers ``EPERM``. On the
documented Docker layout ``HERMES_HOME=/opt/data`` is a vboxsf mount, and because that path still
fits ``sun_path`` upstream's over-long-home fallback never fired: the mandatory listener failed,
``start()`` returned False and bootstrap aborted with
``gateway session bootstrap control listener unavailable``.

LOCAL PATCH (fork): EPERM/EACCES join the "this filesystem cannot host a socket" errnos, the
fallback listener lives in the private runtime dir (or temp root), and its discovery pointer is
published *beside the socket* — a vboxsf home keeps a 0755 mode on a file created 0600 and
discovery refuses such a pointer as ``unsafe_control_pointer``. Discovery walks the candidate
pointers (runtime dir -> temp roots -> legacy home) so a stale in-home 0755 pointer cannot mask
the good one beside the socket.

Every path here is built under ``mkdtemp`` in ``/tmp``: a deep ``tmp_path`` would blow the
``sun_path`` budget and silently exercise the wrong branch.
"""

from __future__ import annotations

import asyncio
import errno
import shutil
import stat
import tempfile
from pathlib import Path

import pytest

from gateway.control_socket import (
    GatewayControlServer,
    _home_hash,
    identify_gateway,
    resolve_client_socket_path,
)
from hermes_cli.gateway_runtime_discovery import (
    resolve_private_socket_path,
    query_identify,
)

pytestmark = pytest.mark.platforms("posix")


def _run(coro):
    return asyncio.run(coro)


@pytest.fixture()
def roots():
    """A short, disposable root plus ``home`` and a private ``xdg`` directory inside it."""
    try:
        root = Path(tempfile.mkdtemp(prefix="hgw-", dir="/tmp"))
    except OSError:
        pytest.skip("/tmp not writable on this host")
    home = root / "home" / ".hermes"
    home.mkdir(parents=True)
    xdg = root / "xdg"
    xdg.mkdir()
    xdg.chmod(0o700)  # what $XDG_RUNTIME_DIR promises: ours, no group/other access
    try:
        yield root, home, xdg
    finally:
        shutil.rmtree(root, ignore_errors=True)


def _server(home: Path) -> GatewayControlServer:
    return GatewayControlServer(home, verb_handlers={"identify": lambda: {"pid": 4242}})


def _refuse(monkeypatch, *, predicate, err: int) -> list[str]:
    """``start_unix_server`` that refuses matching paths with ``err`` and otherwise delegates.

    This is what a vboxsf mount looks like from inside the process: the syscall — not a permission
    check — answers "I cannot host an AF_UNIX node here". Returns the paths attempted, in order.
    """
    real = asyncio.start_unix_server
    seen: list[str] = []

    async def fake(client_connected_cb, path=None, **kwargs):
        seen.append(str(path))
        if predicate(Path(path)):
            raise OSError(err, "Operation not permitted" if err == errno.EPERM else "unsupported")
        return await real(client_connected_cb, path=path, **kwargs)

    monkeypatch.setattr(asyncio, "start_unix_server", fake)
    return seen


def test_eperm_in_home_relocates_to_the_private_runtime_dir(roots, monkeypatch):
    """1. vboxsf answers EPERM for the in-home candidate -> the listener moves into
    ``$XDG_RUNTIME_DIR/hermes-gw-<hash>/`` (0700 dir, 0600 socket), the pointer is published beside
    it (0600), the home pointer stays untouched, and both clients reach the listener."""
    _root, home, xdg = roots
    home = home.resolve()
    home.chmod(0o700)
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(xdg))
    seen = _refuse(monkeypatch, predicate=lambda p: p.parent == home, err=errno.EPERM)

    async def scenario():
        server = _server(home)
        assert await server.start()
        try:
            bind = server._bind_path
            pointer = bind.parent / "gateway.sock.path"
            target = Path(pointer.read_text(encoding="utf-8-sig").strip())
            result = (
                bind,
                target,
                stat.S_IMODE(bind.lstat().st_mode),
                stat.S_IMODE(bind.parent.lstat().st_mode),
                stat.S_IMODE(pointer.lstat().st_mode),
                await asyncio.to_thread(lambda: query_identify(home, timeout=3)),
                await asyncio.to_thread(lambda: identify_gateway(home)),
                resolve_client_socket_path(home),
            )
            return result
        finally:
            await server.stop()

    bind, target, socket_mode, dir_mode, pointer_mode, queried, identified, resolved = _run(scenario())
    expected_dir = xdg / f"hermes-gw-{_home_hash(home)}"
    assert bind == expected_dir / "control.sock"
    assert target == bind
    assert socket_mode == 0o600
    assert dir_mode == 0o700
    assert pointer_mode == 0o600
    assert queried == {"pid": 4242}
    assert identified == {"pid": 4242}
    assert resolved == bind
    assert seen[0] == str(home / "gateway.sock")  # the in-home attempt was made first and refused
    assert not (home / "gateway.sock").exists()
    assert not (home / "gateway.sock.path").exists()  # the pointer is NOT in the shared folder


def test_without_xdg_runtime_dir_falls_back_to_tempdir(roots, monkeypatch):
    """2. No usable ``XDG_RUNTIME_DIR`` -> the temp-dir candidate, still shaped ``hermes-gw-<hash>``."""
    root, home, _xdg = roots
    home = home.resolve()
    home.chmod(0o700)
    monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)
    fake_tmp = root / "tmp"
    fake_tmp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(fake_tmp))
    _refuse(monkeypatch, predicate=lambda p: p.parent == home, err=errno.EPERM)

    async def scenario():
        server = _server(home)
        assert await server.start()
        try:
            return server._bind_path
        finally:
            await server.stop()

    bind_path = _run(scenario())
    assert bind_path == fake_tmp / f"hermes-gw-{_home_hash(home)}" / "control.sock"
    assert not (home / "gateway.sock").exists()
    assert not (home / "gateway.sock.path").exists()


def test_eperm_on_every_candidate_keeps_bootstrap_fatal(roots, monkeypatch):
    """3. The invariant is NOT weakened: when no filesystem accepts a socket ``start()`` returns
    False — the exact input ``run_bootstrap`` turns into the fatal RuntimeError."""
    _root, home, xdg = roots
    home = home.resolve()
    home.chmod(0o700)
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(xdg))
    seen = _refuse(monkeypatch, predicate=lambda _p: True, err=errno.EPERM)

    server = _server(home)
    started = _run(server.start())
    assert started is False
    assert any(p == str(home / "gateway.sock") for p in seen)  # in-home tried
    assert any(p.startswith(str(xdg)) for p in seen)  # runtime fallback tried
    assert not (home / "gateway.sock.path").exists()


def test_eacces_is_also_treated_as_socket_hostile(roots, monkeypatch):
    """4. EACCES on ``bind(2)`` means the same thing as EPERM on a mapped-permission mount."""
    _root, home, xdg = roots
    home = home.resolve()
    home.chmod(0o700)
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(xdg))
    _refuse(monkeypatch, predicate=lambda p: p.parent == home, err=errno.EACCES)

    async def scenario():
        server = _server(home)
        assert await server.start()
        try:
            return server._bind_path
        finally:
            await server.stop()

    bind_path = _run(scenario())
    assert bind_path == xdg / f"hermes-gw-{_home_hash(home)}" / "control.sock"


def test_stale_unsafe_in_home_pointer_does_not_mask_the_relocated_one(roots, monkeypatch):
    """5. A legacy 0755 pointer in a shared-folder home is refused by discovery, but the pointer
    beside the relocated socket still resolves it (candidates are tried most specific first)."""
    _root, home, xdg = roots
    home = home.resolve()
    home.chmod(0o700)
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(xdg))
    _refuse(monkeypatch, predicate=lambda p: p.parent == home, err=errno.EPERM)
    stale_pointer = home / "gateway.sock.path"
    stale_pointer.write_text(str(home / "gateway.sock"), encoding="utf-8")
    stale_pointer.chmod(0o755)  # what vboxsf keeps for a file created 0600

    async def scenario():
        server = _server(home)
        assert await server.start()
        try:
            return await asyncio.to_thread(resolve_private_socket_path, home), server._bind_path
        finally:
            await server.stop()

    resolved, bind_path = _run(scenario())
    assert resolved == bind_path
    assert resolved.parent.parent == xdg


def test_no_pointer_anywhere_raises_file_not_found(roots):
    """6. Nothing published yet is still the "missing/starting" signal, not an unsafe boundary."""
    _root, home, _xdg = roots
    home = home.resolve()
    home.chmod(0o700)
    with pytest.raises(FileNotFoundError):
        resolve_private_socket_path(home)
