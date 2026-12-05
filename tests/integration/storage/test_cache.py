"""T09 (store side): cache invalidation, opt-in content, refusal rules, TTL, LRU and purge."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from multi_agent_delegate.contracts import CacheKey, Status
from multi_agent_delegate.contracts.fakes import FakeClock

from .conftest import StoreFactory
from .helpers import make_key, make_result

KEY_FIELD_CHANGES = [
    ("model_digest", "sha256:ffff0000"),
    ("model_id", "qwen2.5-coder:7b"),
    ("provider_id", "lmstudio"),
    ("template_version", "summarize-v2"),
    ("params_hash", "d" * 64),
    ("context_hash", "e" * 64),
    ("schema_hash", "f" * 64),
    ("validation_version", "2"),
]


@pytest.mark.parametrize(("field", "value"), KEY_FIELD_CHANGES, ids=[f for f, _ in KEY_FIELD_CHANGES])
async def test_T09_any_key_change_misses(make_store: StoreFactory, field: str, value: str) -> None:
    store = await make_store(store_content=True)
    await store.put_cache(make_key(), make_result())
    assert await store.get_cache(make_key(**{field: value})) is None
    assert await store.get_cache(make_key()) is not None


async def test_T09_identical_key_hits_with_store_content(make_store: StoreFactory) -> None:
    store = await make_store(store_content=True)
    original = make_result(text="cached answer")
    await store.put_cache(make_key(), original)
    hit = await store.get_cache(make_key())
    assert hit == original  # returned exactly as stored; caller sets cache_hit
    assert hit is not None
    assert hit.cache_hit is False


async def test_T09_metadata_only_by_default(make_store: StoreFactory, db_path: Path) -> None:
    store = await make_store()  # store_content defaults to False
    await store.put_cache(make_key(), make_result(text="SHOULD-NOT-BE-STORED"))
    assert await store.get_cache(make_key()) is None
    stats = await store.cache_stats()
    assert stats["entries"] == 1
    assert stats["with_content"] == 0
    assert stats["bytes"] > 0
    with closing(sqlite3.connect(str(db_path))) as c:
        row = c.execute("SELECT key_digest, model_id, content FROM cache_entries").fetchone()
    assert row == (make_key().digest(), "qwen3:4b", None)


async def test_T09_content_written_without_opt_in_never_served(make_store: StoreFactory, db_path: Path) -> None:
    s1 = await make_store()
    await s1.put_cache(make_key(), make_result())
    await s1.close()
    s2 = await make_store(store_content=True)
    assert await s2.get_cache(make_key()) is None


@pytest.mark.parametrize("status", [Status.FAILED, Status.CANCELLED, Status.EXPIRED, Status.BLOCKED])
async def test_T09_non_succeeded_never_cached(make_store: StoreFactory, status: Status) -> None:
    store = await make_store(store_content=True)
    await store.put_cache(make_key(), make_result(status))
    assert await store.get_cache(make_key()) is None
    assert (await store.cache_stats())["entries"] == 0


@pytest.mark.parametrize("digest", ["", "unknown", "  ", "NONE"])
async def test_T09_unresolved_digest_refused_by_default(make_store: StoreFactory, digest: str) -> None:
    store = await make_store(store_content=True)
    await store.put_cache(make_key(model_digest=digest), make_result())
    assert await store.get_cache(make_key(model_digest=digest)) is None
    assert (await store.cache_stats())["entries"] == 0


async def test_T09_unresolved_digest_allowed_when_opted_in(make_store: StoreFactory) -> None:
    store = await make_store(store_content=True, allow_unresolved_model_cache=True)
    await store.put_cache(make_key(model_digest="unknown"), make_result())
    assert await store.get_cache(make_key(model_digest="unknown")) is not None


async def test_T09_ttl_expiry(make_store: StoreFactory, clock: FakeClock) -> None:
    store = await make_store(store_content=True, cache_ttl_s=60)
    await store.put_cache(make_key(), make_result())
    clock.advance(59)
    assert await store.get_cache(make_key()) is not None
    clock.advance(2)
    assert await store.get_cache(make_key()) is None
    assert (await store.cache_stats())["entries"] == 0  # expired row deleted on read


async def test_T09_lru_eviction(make_store: StoreFactory, clock: FakeClock) -> None:
    store = await make_store(store_content=True, cache_max_entries=2)
    a, b, c = (make_key(context_hash=ch * 64) for ch in "123")
    await store.put_cache(a, make_result(text="a"))
    clock.advance(1)
    await store.put_cache(b, make_result(text="b"))
    clock.advance(1)
    assert await store.get_cache(a) is not None  # refresh a: b is now least recently used
    clock.advance(1)
    await store.put_cache(c, make_result(text="c"))
    assert await store.get_cache(b) is None
    assert await store.get_cache(a) is not None
    assert await store.get_cache(c) is not None
    assert (await store.cache_stats())["entries"] == 2


async def test_cache_max_entries_zero_keeps_nothing(make_store: StoreFactory) -> None:
    store = await make_store(store_content=True, cache_max_entries=0)
    await store.put_cache(make_key(), make_result())
    assert (await store.cache_stats())["entries"] == 0


async def test_put_overwrites_same_key(make_store: StoreFactory) -> None:
    store = await make_store(store_content=True)
    await store.put_cache(make_key(), make_result(text="first"))
    await store.put_cache(make_key(), make_result(text="second"))
    hit = await store.get_cache(make_key())
    assert hit is not None
    assert hit.output is not None
    assert hit.output.model_dump()["text"] == "second"


async def test_purge_cache(make_store: StoreFactory, clock: FakeClock) -> None:
    store = await make_store(store_content=True)
    old = make_key(context_hash="1" * 64)
    new = make_key(context_hash="2" * 64)
    await store.put_cache(old, make_result())
    clock.advance(100)
    await store.put_cache(new, make_result())
    assert await store.purge_cache(older_than=50) == 1
    assert await store.get_cache(old) is None
    assert await store.get_cache(new) is not None
    assert await store.purge_cache() == 1
    assert (await store.cache_stats())["entries"] == 0


async def test_incompatible_stored_content_is_a_miss(make_store: StoreFactory, db_path: Path) -> None:
    store = await make_store(store_content=True)
    await store.put_cache(make_key(), make_result())
    with closing(sqlite3.connect(str(db_path), timeout=5)) as c:
        c.execute('UPDATE cache_entries SET content = \'{"not": "a result"}\'')
        c.commit()
    assert await store.get_cache(make_key()) is None
    assert (await store.cache_stats())["entries"] == 0


async def test_digest_is_key_digest(make_store: StoreFactory, db_path: Path) -> None:
    store = await make_store()
    key: CacheKey = make_key()
    await store.put_cache(key, make_result())
    await store.close()
    with closing(sqlite3.connect(str(db_path))) as c:
        assert c.execute("SELECT key_digest FROM cache_entries").fetchone()[0] == key.digest()
