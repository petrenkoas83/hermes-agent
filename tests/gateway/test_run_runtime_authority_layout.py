"""The reserved-profile authority accepts ``state.db`` in the home OR in ``home/db``.

LOCAL PATCH (fork, v1.0.6-pN) coverage.  The vboxsf layout keeps the store on guest-local
ext4, bind-mounted at ``HERMES_HOME/db`` and reached through the symlink
``HERMES_HOME/state.db -> db/state.db`` (docs/21-state-db-local-disk.md).  The resolved store
therefore lives in ``HERMES_HOME/db``, not in ``HERMES_HOME``.  The fork relaxes exactly that
one comparison; a store outside the profile's own subtree must still be refused, and the
upstream ``home`` case must keep working byte-identically.

Hermetic: ``open_profile_store``, ``store_location``, ``open_persistence`` and
``initialize_session_authority`` are fakes, so no SQLite file is ever created (nothing lands
on vboxsf).
"""
from __future__ import annotations

import contextlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from gateway import run_runtime


class _Registry:
    def __init__(self):
        self.added, self.replaced, self.removed = [], [], []

    def add(self, home, value, name=None):
        self.added.append((Path(home), name))

    def replace(self, home, authority):
        self.replaced.append(Path(home))

    def remove(self, home):
        self.removed.append(Path(home))


@pytest.fixture
def build_authority(monkeypatch):
    """Run ``_build_profile_authority`` against fakes, with ``store_location`` under test control."""
    import gateway.run as gateway_run
    from gateway import session_authority
    import persistence_assembly

    located: dict[str, object] = {'path': None}

    def fake_open_store(_runner, home):
        return SimpleNamespace(scope=SimpleNamespace(profile_dir=Path(home), hermes_home_key=str(home)))

    def fake_open_persistence(scope):
        return SimpleNamespace(scope=scope, close=lambda: None)

    async def fake_initialize(_runner, *, profile_id, instance_id, persistence, register):
        return SimpleNamespace(profile_id=profile_id, instance_id=instance_id, persistence=persistence)

    monkeypatch.setattr(run_runtime, 'open_profile_store', fake_open_store)
    monkeypatch.setattr(persistence_assembly, 'store_location', lambda scope: located['path'])
    monkeypatch.setattr(persistence_assembly, 'open_persistence', fake_open_persistence)
    monkeypatch.setattr(session_authority, 'initialize_session_authority', fake_initialize)
    monkeypatch.setattr(gateway_run, '_profile_runtime_scope',
                        lambda home, hydrate_secrets=False: contextlib.nullcontext())

    async def run(home, location, *, profile_dir=None):
        located['path'] = None if location is None else str(location)
        registry = _Registry()
        runner = SimpleNamespace(session_authorities=registry,
                                 session_runtime_descriptor={'instance_id': 'authority-layout-test'})
        authority = await run_runtime._build_profile_authority(runner, 'default', home, register=True)
        return authority, registry

    return run


@pytest.mark.asyncio
async def test_upstream_in_home_store_is_accepted(build_authority, tmp_path):
    home = tmp_path.resolve()
    authority, registry = await build_authority(home, home / 'state.db')
    assert authority.profile_id == str(home)
    assert registry.added == [(home, 'default')]
    assert registry.replaced == [home]
    assert registry.removed == []


@pytest.mark.asyncio
async def test_relocated_home_db_store_is_accepted(build_authority, tmp_path):
    home = tmp_path.resolve()
    (home / 'db').mkdir()
    authority, registry = await build_authority(home, home / 'db' / 'state.db')
    assert authority.profile_id == str(home)
    assert registry.replaced == [home]


@pytest.mark.asyncio
async def test_symlinked_state_db_into_home_db_is_accepted(build_authority, tmp_path):
    """Our layout: HERMES_HOME/state.db -> db/state.db resolves into HERMES_HOME/db."""
    home = tmp_path.resolve()
    (home / 'db').mkdir()
    (home / 'state.db').symlink_to('db/state.db')
    authority, registry = await build_authority(home, home / 'state.db')
    assert authority.profile_id == str(home)
    assert registry.replaced == [home]


@pytest.mark.asyncio
async def test_provider_without_a_store_file_falls_back_to_profile_dir(build_authority, tmp_path):
    home = tmp_path.resolve()
    authority, registry = await build_authority(home, None)
    assert authority.profile_id == str(home)
    assert registry.replaced == [home]


@pytest.mark.asyncio
async def test_unrelated_path_is_refused(build_authority, tmp_path):
    home = tmp_path.resolve() / 'home'
    home.mkdir()
    elsewhere = tmp_path.resolve() / 'elsewhere'
    elsewhere.mkdir()
    with pytest.raises(RuntimeError, match='does not belong to the reserved profile'):
        await build_authority(home, elsewhere / 'state.db')


@pytest.mark.asyncio
async def test_sibling_home_is_refused(build_authority, tmp_path):
    home = tmp_path.resolve() / 'home'
    sibling = tmp_path.resolve() / 'home2'
    home.mkdir()
    sibling.mkdir()
    with pytest.raises(RuntimeError, match='does not belong to the reserved profile'):
        await build_authority(home, sibling / 'state.db')


@pytest.mark.asyncio
async def test_parent_escape_is_refused(build_authority, tmp_path):
    home = tmp_path.resolve() / 'home'
    home.mkdir()
    with pytest.raises(RuntimeError, match='does not belong to the reserved profile'):
        await build_authority(home, home / '..' / 'state.db')


@pytest.mark.asyncio
async def test_other_subdirectory_under_home_is_refused(build_authority, tmp_path):
    """Only the reserved profile home and its ``db`` child are accepted, nothing broader."""
    home = tmp_path.resolve()
    (home / 'db2').mkdir()
    with pytest.raises(RuntimeError, match='does not belong to the reserved profile'):
        await build_authority(home, home / 'db2' / 'state.db')


@pytest.mark.asyncio
async def test_symlink_escaping_the_profile_is_refused(build_authority, tmp_path):
    home = tmp_path.resolve() / 'home'
    home.mkdir()
    outside = tmp_path.resolve() / 'outside'
    outside.mkdir()
    (home / 'state.db').symlink_to(outside / 'state.db')
    with pytest.raises(RuntimeError, match='does not belong to the reserved profile'):
        await build_authority(home, home / 'state.db')
