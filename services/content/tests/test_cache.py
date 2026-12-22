from content_service.cache import (
    CachedResponse,
    DbCache,
    FormatRow,
    MemoryCache,
    format_key,
    sha256_hex,
)


def _row(key="k1", title="A"):
    return FormatRow(key, "h", "linguistic", "data", "v1", {"title": title}, "m")


def test_keys_are_unambiguous():
    assert sha256_hex("ab", "c") != sha256_hex("a", "bc")
    assert format_key("h", "linguistic", "data", "v1") != format_key(
        "h", "linguistic", "data", "v2"
    )


async def test_memory_cache_round_trip(tmp_path):
    cache = MemoryCache()
    await cache.put_formats([_row()])
    await cache.put_response("r", CachedResponse("primary", "m", {"concepts": []}))
    path = tmp_path / "cache.json"
    cache.save(path)
    loaded = MemoryCache.load(path)
    assert await loaded.get_formats(["k1", "nope"]) == {"k1": {"title": "A"}}
    assert (await loaded.get_response("r")).endpoint == "primary"
    assert MemoryCache.load(tmp_path / "missing.json").formats == {}


async def test_db_cache_first_writer_wins(sessionmaker):
    cache = DbCache(sessionmaker)
    await cache.put_formats([_row(title="first")])
    await cache.put_formats([_row(title="second")])  # concurrent job, same text: no error
    assert await cache.get_formats(["k1"]) == {"k1": {"title": "first"}}
    assert await cache.get_formats([]) == {}
    await cache.put_response("r", CachedResponse("secondary", "m2", [1, 2]))
    await cache.put_response("r", CachedResponse("primary", "m1", [3]))
    hit = await cache.get_response("r")
    assert (hit.endpoint, hit.response) == ("secondary", [1, 2])
    assert await cache.get_response("other") is None
