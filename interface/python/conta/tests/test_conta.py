"""Protocol tests for conta, mirroring tests/src/utils/conta.cpp: the Python
client must implement the exact cache layout and download protocol of include/conta/conta.h
so both languages interoperate on one cache. All network cases run offline via file:// URLs.
"""
import gzip
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
import http.server
import os
import subprocess
import threading
import time
from pathlib import Path

import pytest

import conta

REPOSITORY = Path(__file__).resolve().parents[4]

ABC_SHA1 = "a9993e364706816aba3e25717850c26c9cd0d89d"
EMPTY_SHA1 = "da39a3ee5e6b4b0d3255bfef95601890afd80709"
ABC_SHA256 = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
EMPTY_SHA256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
HELLO_SHA1 = "aaf4c61ddcc5e8a2dabede0f3b482cd9aea9434d"
HELLO_SHA256 = "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824"


def config(tmp_path, store=None, search_paths=()):
    entry_points = []
    if store is not None:
        entries = ",\n".join(entry(sha1, sha256) for sha1, sha256 in ((ABC_SHA1, ABC_SHA256), (EMPTY_SHA1, EMPTY_SHA256)))
        entry_points = [publish(tmp_path / "store-site", index_text(local_shard(store), entries))]
    return conta.Config(cache=str(tmp_path / "cache"), entry_points=entry_points, search_paths=[str(path) for path in search_paths])


def write_store_blob(store, sha1, content):
    store.mkdir(parents=True, exist_ok=True)
    (store / sha1).write_bytes(content)


def test_sha1_known_vectors(tmp_path):
    (tmp_path / "empty").write_bytes(b"")
    (tmp_path / "abc").write_bytes(b"abc")
    assert conta.sha1_file(tmp_path / "empty") == EMPTY_SHA1
    assert conta.sha1_file(tmp_path / "abc") == ABC_SHA1


def test_hash_validation(tmp_path):
    assert conta._reference_hash(ABC_SHA1) == ABC_SHA1
    assert conta._reference_hash(ABC_SHA1.upper()) == ABC_SHA1
    assert conta._reference_hash("conta:" + ABC_SHA1) == ABC_SHA1
    assert conta._reference_hash({"description": "docs/abc.txt", "hash": ABC_SHA1}) == ABC_SHA1
    for invalid in (ABC_SHA1[:39], ABC_SHA1 + "0", "g" + ABC_SHA1[1:], "../../../../../../../../etc/passwd00000000"):
        with pytest.raises(conta.ContaError, match="invalid hash"):
            conta._reference_hash(invalid)
    with pytest.raises(conta.ContaError, match="invalid hash"):
        conta.resolve("conta:not-a-hash", config(tmp_path))


def test_manifest_entry_reference(tmp_path):
    store = tmp_path / "store"
    write_store_blob(store, ABC_SHA1, b"abc")
    entry = {"description": "docs/abc.txt", "hash": ABC_SHA1}
    path = conta.resolve(entry, config(tmp_path, store=store))
    assert path.read_bytes() == b"abc"
    with pytest.raises(conta.ContaError, match="no \"hash\" key"):
        conta.resolve({"description": "no hash"}, config(tmp_path))


def test_cache_hit_no_network(tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / ABC_SHA1).write_bytes(b"abc")
    path = conta.resolve(ABC_SHA1, config(tmp_path))
    assert path == cache / ABC_SHA1


@pytest.fixture
def search_reads(monkeypatch):
    used = []

    def observe(original):
        def call(path, *args, **kwargs):
            used.append(Path(path))
            return original(path, *args, **kwargs)
        return call

    for name in ("_plain_result", "_decode_gzip"):
        monkeypatch.setattr(conta, name, observe(getattr(conta, name)))
    monkeypatch.setattr(conta, "_stream", lambda *args, **kwargs: pytest.fail("search hit used network"))
    return used


def test_search_paths_environment_and_explicit_config(tmp_path, monkeypatch):
    first, second = tmp_path / "first with spaces", tmp_path / "second"
    write_store_blob(first, ABC_SHA1, b"abc")
    monkeypatch.setenv("CONTA_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("CONTA_SEARCH_PATH", os.pathsep.join(["", str(first), "", str(second), ""]))
    assert conta.Config().search_paths == []
    assert conta.config_from_environment().search_paths == [str(first), str(second)]
    assert conta.resolve(ABC_SHA1) == first / ABC_SHA1
    with pytest.raises(conta.ContaError):
        conta.resolve(ABC_SHA1, config(tmp_path))
    write_store_blob(second, ABC_SHA1, b"abc")
    assert conta.resolve(ABC_SHA1, config(tmp_path, search_paths=[second])) == second / ABC_SHA1


@pytest.mark.parametrize("api", [conta.resolve, conta.load])
@pytest.mark.parametrize("compressed", [False, True])
def test_search_paths_follow_primary_cache(tmp_path, search_reads, api, compressed):
    extra, cache = tmp_path / "extra", tmp_path / "cache"
    write_store_blob(extra, ABC_SHA1, b"abc")
    write_store_blob(cache, ABC_SHA1 + ".gz", gzip.compress(b"abc", mtime=0))
    if not compressed:
        write_store_blob(cache, ABC_SHA1, b"abc")
    result = api(ABC_SHA1, config(tmp_path, search_paths=[extra]))
    assert search_reads[0] == cache / (ABC_SHA1 + (".gz" if compressed else ""))
    assert result == (cache / ABC_SHA1 if api is conta.resolve else b"abc")


@pytest.mark.parametrize("api", [conta.resolve, conta.load])
@pytest.mark.parametrize("compressed", [False, True])
def test_search_paths_are_ordered_and_read_only(tmp_path, search_reads, api, compressed):
    first, second = tmp_path / "first", tmp_path / "second"
    write_store_blob(first, ABC_SHA1 + ".gz", gzip.compress(b"abc", mtime=0))
    if not compressed:
        write_store_blob(first, ABC_SHA1, b"abc")
    write_store_blob(second, ABC_SHA1, b"abc")
    before = {path: path.read_bytes() for directory in (first, second) for path in directory.iterdir()}
    result = api(ABC_SHA1, config(tmp_path, search_paths=[tmp_path / "absent", first, second]))
    assert search_reads[0] == first / (ABC_SHA1 + (".gz" if compressed else ""))
    expected = (tmp_path / "cache" if compressed else first) / ABC_SHA1
    assert result == (expected if api is conta.resolve else b"abc")
    assert {path: path.read_bytes() for directory in (first, second) for path in directory.iterdir()} == before
    assert (tmp_path / "cache" / ABC_SHA1).exists() is (api is conta.resolve and compressed)
    assert not list(tmp_path.rglob("*.partial.*"))


def test_search_paths_data_subdirectories(tmp_path, search_reads):
    root, later = tmp_path / "shards", tmp_path / "later"
    write_store_blob(later, ABC_SHA1, b"abc")
    write_store_blob(root / "c", ABC_SHA1, b"abc")
    (root / "a.txt").write_bytes(b"not a directory")
    write_store_blob(root / "b" / "data", ABC_SHA1, b"abc")
    settings = config(tmp_path, search_paths=[root, later])
    assert conta.resolve(ABC_SHA1, settings) == root / "b" / "data" / ABC_SHA1
    for directory in (root / "a" / "data", root / "data", root):
        write_store_blob(directory, ABC_SHA1, b"abc")
        assert conta.resolve(ABC_SHA1, settings) == directory / ABC_SHA1
    assert not (tmp_path / "cache" / ABC_SHA1).exists()


@pytest.mark.parametrize("api", [conta.resolve, conta.load])
def test_search_paths_skip_invalid_gzip(tmp_path, search_reads, api):
    first, second = tmp_path / "first", tmp_path / "second"
    damaged = gzip.compress(b"wrong hash", mtime=0)
    write_store_blob(first, ABC_SHA1 + ".gz", damaged)
    write_store_blob(second, ABC_SHA1, b"abc")
    result = api(ABC_SHA1, config(tmp_path, search_paths=[first, second]))
    assert result == (second / ABC_SHA1 if api is conta.resolve else b"abc")
    assert (first / (ABC_SHA1 + ".gz")).read_bytes() == damaged
    assert not (tmp_path / "cache" / ABC_SHA1).exists() and not list(tmp_path.rglob("*.partial.*"))


@pytest.mark.parametrize("api", [conta.resolve, conta.load])
@pytest.mark.parametrize("compressed", [False, True])
def test_search_paths_skip_lfs_pointer_for_gzip_or_later_raw(tmp_path, search_reads, api, compressed):
    first, second = tmp_path / "first", tmp_path / "second"
    pointer = b"version https://git-lfs.github.com/spec/v1\noid sha256:" + b"0" * 64 + b"\nsize 123\n"
    write_store_blob(first, ABC_SHA1, pointer)
    if compressed:
        write_store_blob(first, ABC_SHA1 + ".gz", gzip.compress(b"abc", mtime=0))
    write_store_blob(second, ABC_SHA1, b"abc")
    result = api(ABC_SHA1, config(tmp_path, search_paths=[first, second]))
    expected = (tmp_path / "cache" if compressed else second) / ABC_SHA1
    assert result == (expected if api is conta.resolve else b"abc")
    assert (first / ABC_SHA1).read_bytes() == pointer


def test_search_paths_miss_falls_back_to_index(tmp_path):
    store, search = tmp_path / "store", tmp_path / "search"
    write_store_blob(store, ABC_SHA1, b"abc")
    write_store_blob(search, ABC_SHA1 + ".gz", b"not gzip")
    settings = config(tmp_path, store=store)
    settings.search_paths = [str(search)]
    path = conta.resolve(ABC_SHA1, settings)
    assert path == tmp_path / "cache" / ABC_SHA1 and path.read_bytes() == b"abc"
    assert list(search.iterdir()) == [search / (ABC_SHA1 + ".gz")]
    assert not list(tmp_path.rglob("*.partial.*"))


def test_download_hash_mismatch(tmp_path):
    store = tmp_path / "store"
    write_store_blob(store, ABC_SHA1, b"not abc")
    with pytest.raises(conta.ContaError, match="hash mismatch"):
        conta.resolve(ABC_SHA1, config(tmp_path, store=store))
    assert not (tmp_path / "cache" / ABC_SHA1).exists()
    assert not list((tmp_path / "cache").glob("*.partial.*"))
    assert not list((tmp_path / "cache").glob("*.lock"))


def test_batch_all_or_nothing(tmp_path):
    store = tmp_path / "store"
    write_store_blob(store, ABC_SHA1, b"abc")
    with pytest.raises(conta.ContaError):
        conta.resolve_all([ABC_SHA1, EMPTY_SHA1], config(tmp_path, store=store))
    paths = conta.resolve_all([ABC_SHA1], config(tmp_path, store=store))
    assert len(paths) == 1


def test_default_cache_path_parity(monkeypatch, tmp_path):
    # the fallback chain is pinned by include/conta/conta.h::config_from_environment
    for variable in ("CONTA_CACHE", "CONTA_SEARCH_PATH", "XDG_CACHE_HOME"):
        monkeypatch.delenv(variable, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    monkeypatch.setattr(conta, "_WINDOWS", False)
    assert conta.config_from_environment().cache == str(tmp_path / ".cache" / "conta")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    assert conta.config_from_environment().cache == str(tmp_path / "xdg" / "conta")
    monkeypatch.setattr(conta, "_WINDOWS", True)
    assert conta.config_from_environment().cache == str(tmp_path / "local" / "conta")
    monkeypatch.delenv("LOCALAPPDATA")
    with pytest.raises(conta.ContaError, match="set CONTA_CACHE or LOCALAPPDATA"):
        conta.resolve(ABC_SHA1, conta.config_from_environment())
    monkeypatch.setenv("CONTA_CACHE", str(tmp_path / "explicit"))
    assert conta.config_from_environment().cache == str(tmp_path / "explicit")


def conta_cli():
    if os.environ.get("CONTA_TEST_CLI"):
        return Path(os.environ["CONTA_TEST_CLI"])
    candidates = sorted(REPOSITORY.glob("build*/src/conta/conta"))
    if not candidates:
        pytest.skip("conta CLI not built (cmake --build build --target conta)")
    return candidates[0]


def cli_environment(cache):
    environment = os.environ.copy()
    environment.pop("CONTA_SEARCH_PATH", None)
    environment["CONTA_CACHE"] = str(cache)
    return environment


@pytest.mark.parametrize("compressed", [False, True])
def test_search_paths_cpp_environment_and_shared_cache(tmp_path, compressed):
    cli = conta_cli()
    extra, cache = tmp_path / "extra with spaces", tmp_path / "cache"
    write_store_blob(extra, ABC_SHA1 + (".gz" if compressed else ""), gzip.compress(b"abc", mtime=0) if compressed else b"abc")
    environment = cli_environment(cache)
    environment["CONTA_SEARCH_PATH"] = os.pathsep.join(["", str(tmp_path / "missing"), "", str(extra), ""])
    result = subprocess.run([str(cli), "download", ABC_SHA1], capture_output=True, text=True, env=environment)
    if compressed and result.returncode != 0 and "CONTA_ENABLE_ZLIB" in result.stderr:
        pytest.skip("conta CLI was built without zlib")
    assert result.returncode == 0, result.stderr
    assert Path(result.stdout.strip()) == (cache if compressed else extra) / ABC_SHA1
    assert conta.load(ABC_SHA1, config(tmp_path, search_paths=[extra])) == b"abc"
    assert len(list(extra.iterdir())) == 1


def test_cache_interop_python_to_cpp(tmp_path):
    cli = conta_cli()
    store = tmp_path / "store"
    write_store_blob(store, ABC_SHA1, b"abc")
    python_path = conta.resolve(ABC_SHA1, config(tmp_path, store=store))
    result = subprocess.run(
        [str(cli), "download", ABC_SHA1], capture_output=True, text=True,
        env=cli_environment(tmp_path / "cache"),
    )
    assert result.returncode == 0, result.stderr
    assert Path(result.stdout.strip()) == python_path


def test_cpp_waits_for_python_lock(tmp_path):
    cli = conta_cli()
    cache = tmp_path / "cache"
    cache.mkdir()
    with conta._DownloadLock(cache / f"{ABC_SHA1}.lock"):
        process = subprocess.Popen([str(cli), "download", ABC_SHA1], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=cli_environment(cache))
        assert "conta: waiting for" in process.stderr.readline()
        write_store_blob(cache, ABC_SHA1, b"abc")
    stdout, stderr = process.communicate(timeout=10)
    assert process.returncode == 0, stderr
    assert Path(stdout.strip()) == cache / ABC_SHA1
    assert not list(cache.glob("*.lock"))


def test_default_cache_path_cpp(tmp_path):
    cli = conta_cli()
    expected = tmp_path / "local" / "conta" if os.name == "nt" else tmp_path / ".cache" / "conta"
    write_store_blob(expected, ABC_SHA1, b"abc")
    environment = {key: value for key, value in os.environ.items() if not key.startswith("CONTA_") and key != "XDG_CACHE_HOME"}
    environment["HOME"] = str(tmp_path)
    environment["LOCALAPPDATA"] = str(tmp_path / "local")
    result = subprocess.run([str(cli), "download", ABC_SHA1], capture_output=True, text=True, env=environment)
    assert result.returncode == 0, result.stderr
    assert Path(result.stdout.strip()) == expected / ABC_SHA1


def file_url(path):
    return path.as_uri()


def entry(sha1, sha256, shards='{"id": "local"}'):
    return f'{{"sha1": "{sha1}", "sha256": "{sha256}", "shards": [{shards}], "description": "test blob"}}'


def index_text(shards, entries):
    return f'{{\n"shards": {{\n{shards}\n}},\n"entries": [\n{entries}\n]\n}}\n'


def local_shard(store):
    return f'"local": {{"type": "file", "url": "{file_url(store)}/{{sha1}}"}}'


def publish(site, index, listed_sha256=None, location="generated/index.json"):
    (site / "version" / "1" / "generated").mkdir(parents=True, exist_ok=True)
    (site / "version" / "1" / "generated" / "index.json").write_text(index)
    sha256 = listed_sha256 or hashlib.sha256(index.encode()).hexdigest()
    (site / "version" / "1" / "meta.json").write_text(f'{{"format": 1, "index": {{"location": "{location}", "sha256": "{sha256}"}}}}\n')
    return file_url(site / "version" / "1" / "meta.json")


def index_config(tmp_path, entry_points):
    return conta.Config(cache=str(tmp_path / "cache"), entry_points=entry_points)


def test_sha256_digests(tmp_path):
    (tmp_path / "hello").write_bytes(b"hello")
    assert conta._digests(tmp_path / "hello") == (HELLO_SHA1, HELLO_SHA256)


def test_references(tmp_path):
    cache = tmp_path / "cache"
    write_store_blob(cache, ABC_SHA1, b"abc")
    assert conta.resolve("conta:" + ABC_SHA1, config(tmp_path)) == cache / ABC_SHA1
    assert conta.resolve(ABC_SHA1.upper(), config(tmp_path)) == cache / ABC_SHA1
    with pytest.raises(conta.ContaError, match="is a sha256"):
        conta.resolve("conta:" + ABC_SHA256, config(tmp_path))


def test_index_json_tolerance():
    text = ('{"future": {"nested": [1, 2.5e3, -0.5, true, false, null, {"deep": []}]},\n'
            '"shards": {"a": {"type": "future-type", "url": "https://a.example/{sha1}", "license": {"spdx": "CC0-1.0"}}, "no-url": {"type": "torrent"}},\n'
            '"entries": [\n'
            f'{{"\\u0073ha1": "{ABC_SHA1}", "sha256": "{ABC_SHA256}", "shards": [{{"id": "unknown", "size": ["gz"]}}, 7, "legacy", {{"id": "a", "size": {{"raw": 3, "gz": 23, "future": 1}}}}], "description": "caf\\u00e9 \\ud83d\\ude00", "size": 3, "license": ["x"]}},\n'
            f'{{"sha1": "{ABC_SHA1}", "sha256": "{EMPTY_SHA256}", "shards": [{{"id": "a"}}], "description": "duplicate"}},\n'
            f'{{"sha1": "{EMPTY_SHA1}", "sha256": "not-hex", "shards": [{{"id": "a"}}]}},\n'
            '"not an object",\n'
            f'{{"sha1": "{EMPTY_SHA1}", "sha256": "{EMPTY_SHA256}", "shards": "wrong type", "description": 5}}\n'
            ']}')
    index = conta._parse_index(text.encode(), {ABC_SHA1, EMPTY_SHA1}, "test")
    assert index.entry_count == 3
    assert index.shard_table == {"a": conta._ShardSource("future-type", "https://a.example/{sha1}"), "no-url": conta._ShardSource("torrent", "")}
    assert index.entries[ABC_SHA1].sha256 == ABC_SHA256
    assert index.entries[ABC_SHA1].shards == [conta._Shard("unknown", []), conta._Shard("a", ["gz", "future"])]
    assert index.entries[ABC_SHA1].description == "café \U0001F600"
    assert index.entries[EMPTY_SHA1].shards == []
    assert index.entries[EMPTY_SHA1].description == ""
    assert conta._parse_index(b'{"shards": {}}', set(), "test") is None
    assert conta._parse_index(text.encode() + b" trailing", set(), "test") is None
    meta = f'{{"format": 1, "index": {{"location": "generated/index.json", "sha256": "{ABC_SHA256}", "size": 1}}, "future": {{"x": [1]}}}}'
    assert conta._parse_meta(meta.encode()) == ("generated/index.json", ABC_SHA256)
    for format in ("2", "1.0", '"1"', "true"):
        assert conta._parse_meta(meta.replace('"format": 1', f'"format": {format}').encode()) is None
    assert conta._parse_meta(b'{"format": 1, "x": "raw\ncontrol"}') is None


def test_index_resolve_and_cache(tmp_path):
    write_store_blob(tmp_path / "store", ABC_SHA1, b"abc")
    index = index_text(local_shard(tmp_path / "store"), entry(ABC_SHA1, ABC_SHA256))
    settings = index_config(tmp_path, [publish(tmp_path / "site", index)])
    assert conta.resolve(ABC_SHA1, settings) == tmp_path / "cache" / ABC_SHA1
    assert (tmp_path / "cache" / conta.CACHED_INDEX_NAME).read_text() == index
    (tmp_path / "cache" / ABC_SHA1).unlink()
    settings.entry_points = [file_url(tmp_path / "missing" / "meta.json")]
    assert conta.resolve(ABC_SHA1, settings) == tmp_path / "cache" / ABC_SHA1


def test_entry_point_fallback(tmp_path):
    write_store_blob(tmp_path / "store", ABC_SHA1, b"abc")
    (tmp_path / "future").mkdir()
    (tmp_path / "future" / "meta.json").write_text(f'{{"format": 2, "index": {{"location": "index.json", "sha256": "{EMPTY_SHA256}"}}}}')
    good = publish(tmp_path / "site", index_text(local_shard(tmp_path / "store"), entry(ABC_SHA1, ABC_SHA256)))
    settings = index_config(tmp_path, [file_url(tmp_path / "missing" / "meta.json"), file_url(tmp_path / "future" / "meta.json"), good])
    assert conta.resolve(ABC_SHA1, settings) == tmp_path / "cache" / ABC_SHA1


def test_index_sha256_mismatch_is_not_cached(tmp_path):
    write_store_blob(tmp_path / "store", ABC_SHA1, b"abc")
    index = index_text(local_shard(tmp_path / "store"), entry(ABC_SHA1, ABC_SHA256))
    conta.resolve(ABC_SHA1, index_config(tmp_path, [publish(tmp_path / "site", index, EMPTY_SHA256)]))
    assert not (tmp_path / "cache" / conta.CACHED_INDEX_NAME).exists()


def test_entry_sha256_is_verified(tmp_path):
    write_store_blob(tmp_path / "store", ABC_SHA1, b"abc")
    index = index_text(local_shard(tmp_path / "store"), entry(ABC_SHA1, EMPTY_SHA256))
    with pytest.raises(conta.ContaError, match="sha256 mismatch"):
        conta.resolve(ABC_SHA1, index_config(tmp_path, [publish(tmp_path / "site", index)]))
    assert not (tmp_path / "cache" / ABC_SHA1).exists()
    assert not list((tmp_path / "cache").glob("*.partial.*"))


def test_unindexed_report(tmp_path):
    write_store_blob(tmp_path / "store", ABC_SHA1, b"abc")
    settings = index_config(tmp_path, [publish(tmp_path / "site", index_text(local_shard(tmp_path / "store"), ""))])
    with pytest.raises(conta.ContaError, match="no reachable index lists") as error:
        conta.resolve(ABC_SHA1, settings)
    assert file_url(tmp_path / "site" / "version" / "1" / "generated" / "index.json") + ": does not list it" in str(error.value)


def test_older_index_does_not_replace_cache(tmp_path):
    write_store_blob(tmp_path / "store", ABC_SHA1, b"abc")
    unreachable_shard = '"local": {"type": "http", "url": "http://127.0.0.1:1/{sha1}"}'
    cached = index_text(unreachable_shard, entry(ABC_SHA1, ABC_SHA256) + ",\n" + entry(HELLO_SHA1, HELLO_SHA256))
    (tmp_path / "cache").mkdir()
    (tmp_path / "cache" / conta.CACHED_INDEX_NAME).write_text(cached)
    older = index_text(local_shard(tmp_path / "store"), entry(ABC_SHA1, ABC_SHA256))
    settings = index_config(tmp_path, [publish(tmp_path / "older", older)])
    conta.resolve(ABC_SHA1, settings)
    assert (tmp_path / "cache" / conta.CACHED_INDEX_NAME).read_text() == cached
    (tmp_path / "cache" / ABC_SHA1).unlink()
    newer = index_text(local_shard(tmp_path / "store"), ",\n".join([entry(ABC_SHA1, ABC_SHA256), entry(HELLO_SHA1, HELLO_SHA256), entry(EMPTY_SHA1, EMPTY_SHA256)]))
    settings.entry_points = [publish(tmp_path / "newer", newer)]
    conta.resolve(ABC_SHA1, settings)
    assert (tmp_path / "cache" / conta.CACHED_INDEX_NAME).read_text() == newer


def test_unsafe_locations_are_skipped(tmp_path):
    shards = ('"unc": {"type": "file", "url": "file:////server/share/{sha1}"},\n'
              '"percent": {"type": "http", "url": "https://example.invalid/%HOME%/{sha1}"},\n'
              '"placeholder": {"type": "http", "url": "https://example.invalid/{sha1}/{size}"},\n'
              '"quote": {"type": "http", "url": "https://example.invalid/\'{sha1}"}')
    index = index_text(shards, entry(ABC_SHA1, ABC_SHA256, '{"id": "unc"}, {"id": "percent"}, {"id": "placeholder"}, {"id": "quote"}'))
    with pytest.raises(conta.ContaError) as error:
        conta.resolve(ABC_SHA1, index_config(tmp_path, [publish(tmp_path / "site", index)]))
    for shard in ("unc", "percent", "placeholder", "quote"):
        assert f"skipped shard {shard}" in str(error.value)


def test_unsupported_index_location(tmp_path):
    write_store_blob(tmp_path / "store", ABC_SHA1, b"abc")
    index = index_text(local_shard(tmp_path / "store"), entry(ABC_SHA1, ABC_SHA256))
    with pytest.raises(conta.ContaError, match="unsupported index.location"):
        conta.resolve(ABC_SHA1, index_config(tmp_path, [publish(tmp_path / "site", index, location="../escape/index.json")]))


def test_batch_through_index(tmp_path):
    write_store_blob(tmp_path / "store", ABC_SHA1, b"abc")
    write_store_blob(tmp_path / "store", HELLO_SHA1, b"hello")
    index = index_text(local_shard(tmp_path / "store"), entry(ABC_SHA1, ABC_SHA256) + ",\n" + entry(HELLO_SHA1, HELLO_SHA256))
    paths = conta.resolve_all([ABC_SHA1, {"description": "hello.txt", "hash": "conta:" + HELLO_SHA1}], index_config(tmp_path, [publish(tmp_path / "site", index)]))
    assert paths == [tmp_path / "cache" / ABC_SHA1, tmp_path / "cache" / HELLO_SHA1]


def test_permanent_redirect(tmp_path):
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path.startswith("/old/"):
                self.send_response(308)
                self.send_header("Location", "/new/" + self.path[len("/old/"):])
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Length", "3")
            self.end_headers()
            self.wfile.write(b"abc")

        def log_message(self, *arguments):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        shard = f'"local": {{"type": "http", "url": "http://127.0.0.1:{server.server_port}/old/{{sha1}}"}}'
        path = conta.resolve(ABC_SHA1, index_config(tmp_path, [publish(tmp_path / "site", index_text(shard, entry(ABC_SHA1, ABC_SHA256)))]))
        assert path.read_bytes() == b"abc"
    finally:
        server.shutdown()


def test_cached_index_interop_python_to_cpp(tmp_path):
    cli = conta_cli()
    write_store_blob(tmp_path / "store", ABC_SHA1, b"abc")
    index = index_text(local_shard(tmp_path / "store"), entry(ABC_SHA1, ABC_SHA256))
    conta.resolve(ABC_SHA1, index_config(tmp_path, [publish(tmp_path / "site", index)]))
    (tmp_path / "cache" / ABC_SHA1).unlink()
    result = subprocess.run([str(cli), "download", ABC_SHA1], capture_output=True, text=True, env=cli_environment(tmp_path / "cache"))
    assert result.returncode == 0, result.stderr
    assert Path(result.stdout.strip()) == tmp_path / "cache" / ABC_SHA1
    assert "refreshing the index" not in result.stderr


def test_network_index(tmp_path):
    if os.environ.get("RL_TOOLS_TEST_CONTA_NETWORK") != "1":
        pytest.skip("set RL_TOOLS_TEST_CONTA_NETWORK=1 to enable")
    blob = "b6bd082c60fcb27f42a2b5f2f635587d2b60d170"
    path = conta.resolve(blob, conta.Config(cache=str(tmp_path / "cache")))
    assert conta.sha1_file(path) == blob
    assert (tmp_path / "cache" / conta.CACHED_INDEX_NAME).exists()


def gzip_store(tmp_path, content=b"abc", compressed=("gz",), sha256=ABC_SHA256):
    store = tmp_path / "store"
    store.mkdir()
    (store / f"{ABC_SHA1}.gz").write_bytes(gzip.compress(content, compresslevel=9, mtime=0))
    shards = json.dumps({"id": "local", "size": {"raw": len(content), **{extension: 1 for extension in compressed}}})
    index = index_text(local_shard(store), entry(ABC_SHA1, sha256, shards))
    return index_config(tmp_path, [publish(tmp_path / "site", index)])


@pytest.mark.parametrize("api", [conta.load, conta.resolve])
def test_plain_cache_precedes_gzip(tmp_path, monkeypatch, api):
    settings = config(tmp_path)
    write_store_blob(tmp_path / "cache", ABC_SHA1, b"abc")
    (tmp_path / "cache" / f"{ABC_SHA1}.gz").write_bytes(b"corrupt")
    monkeypatch.setattr(conta, "_stream", lambda *args, **kwargs: pytest.fail("cache hit used network"))
    result = api(ABC_SHA1, settings)
    assert result == (b"abc" if api is conta.load else tmp_path / "cache" / ABC_SHA1)


def test_gzip_cache_load_and_resolve(tmp_path, monkeypatch):
    settings = config(tmp_path)
    cache = tmp_path / "cache"
    cache.mkdir()
    compressed = cache / f"{ABC_SHA1}.gz"
    compressed.write_bytes(gzip.compress(b"abc", mtime=0))
    monkeypatch.setattr(conta, "_stream", lambda *args, **kwargs: pytest.fail("cache hit used network"))
    assert conta.load(ABC_SHA1, settings) == b"abc"
    assert not (cache / ABC_SHA1).exists()
    path = conta.resolve(ABC_SHA1, settings)
    assert path.read_bytes() == b"abc"
    assert compressed.exists()
    monkeypatch.setattr(conta, "_decode_gzip", lambda *args, **kwargs: pytest.fail("plain cache was decoded again"))
    assert conta.load(ABC_SHA1, settings) == b"abc"
    assert conta.resolve(ABC_SHA1, settings) == path
    assert not list(cache.glob("*.partial.*"))


def test_gzip_load_plain_policy_materializes_once(tmp_path, monkeypatch):
    settings = config(tmp_path)
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / f"{ABC_SHA1}.gz").write_bytes(gzip.compress(b"abc", mtime=0))
    assert conta.load(ABC_SHA1, settings, compressed_cache=False) == b"abc"
    assert (cache / ABC_SHA1).read_bytes() == b"abc"
    monkeypatch.setattr(conta, "_decode_gzip", lambda *args, **kwargs: pytest.fail("plain cache was decoded again"))
    assert conta.load(ABC_SHA1, settings, compressed_cache=False) == b"abc"


@pytest.mark.parametrize("api,keep_gzip", [(conta.load, True), (conta.resolve, False), (lambda reference, settings: conta.load(reference, settings, compressed_cache=False), False)])
def test_gzip_download_storage(tmp_path, monkeypatch, api, keep_gzip):
    settings = gzip_store(tmp_path)
    decode = conta._decode_gzip
    decodes = []

    def record_decode(*args, **kwargs):
        decodes.append(args[0])
        return decode(*args, **kwargs)

    monkeypatch.setattr(conta, "_decode_gzip", record_decode)
    result = api({"hash": ABC_SHA1, "description": "abc"}, settings)
    assert (result.read_bytes() if isinstance(result, Path) else result) == b"abc"
    assert len(decodes) == 1
    cache = tmp_path / "cache"
    assert (cache / f"{ABC_SHA1}.gz").exists() == keep_gzip
    assert (cache / ABC_SHA1).exists() != keep_gzip
    assert not list(cache.glob("*.partial.*"))


def test_load_raw_index_fallback(tmp_path):
    settings = gzip_store(tmp_path, compressed=("future", "gzip"))
    write_store_blob(tmp_path / "store", ABC_SHA1, b"abc")
    assert conta.load(ABC_SHA1, settings) == b"abc"
    cache = tmp_path / "cache"
    assert (cache / ABC_SHA1).read_bytes() == b"abc"
    assert not (cache / f"{ABC_SHA1}.gz").exists()


@pytest.mark.parametrize("payload", [b"invalid", b"", gzip.compress(b"abc", mtime=0)[:-4], gzip.compress(b"wrong", mtime=0)])
def test_bad_gzip_download_falls_back_to_raw(tmp_path, payload):
    settings = gzip_store(tmp_path)
    (tmp_path / "store" / f"{ABC_SHA1}.gz").write_bytes(payload)
    write_store_blob(tmp_path / "store", ABC_SHA1, b"abc")
    assert conta.load(ABC_SHA1, settings) == b"abc"
    cache = tmp_path / "cache"
    assert (cache / ABC_SHA1).exists()
    assert not (cache / f"{ABC_SHA1}.gz").exists()
    assert not list(cache.glob("*.partial.*"))


def test_gzip_sha256_mismatch_is_not_published(tmp_path):
    settings = gzip_store(tmp_path, sha256=EMPTY_SHA256)
    with pytest.raises(conta.ContaError, match="sha256 mismatch"):
        conta.load(ABC_SHA1, settings)
    cache = tmp_path / "cache"
    assert not (cache / ABC_SHA1).exists()
    assert not (cache / f"{ABC_SHA1}.gz").exists()
    assert not list(cache.glob("*.partial.*"))


@pytest.mark.parametrize("in_memory", [True, False])
def test_corrupt_cached_gzip_recovers_without_deleting_it(tmp_path, in_memory):
    cache = tmp_path / "cache"
    write_store_blob(cache, ABC_SHA1 + ".gz", gzip.compress(b"wrong", mtime=0))
    write_store_blob(tmp_path / "store", ABC_SHA1, b"abc")
    settings = config(tmp_path, store=tmp_path / "store")
    assert conta.load(ABC_SHA1, settings, compressed_cache=in_memory) == b"abc"
    assert (cache / ABC_SHA1).read_bytes() == b"abc"
    assert gzip.decompress((cache / f"{ABC_SHA1}.gz").read_bytes()) == b"wrong"


def test_cached_gzip_checks_cached_index_sha256(tmp_path):
    settings = gzip_store(tmp_path, sha256=EMPTY_SHA256)
    cache = tmp_path / "cache"
    write_store_blob(cache, ABC_SHA1 + ".gz", gzip.compress(b"abc", mtime=0))
    cached_index = (tmp_path / "site" / "version" / "1" / "generated" / "index.json").read_bytes()
    (cache / conta.CACHED_INDEX_NAME).write_bytes(cached_index)
    settings.entry_points = []
    with pytest.raises(conta.ContaError, match="sha256 mismatch"):
        conta.load(ABC_SHA1, settings)
    assert not (cache / ABC_SHA1).exists()


def test_compressed_policy_precedence(tmp_path, monkeypatch):
    settings = config(tmp_path)
    cache = tmp_path / "cache"
    write_store_blob(cache, ABC_SHA1 + ".gz", gzip.compress(b"abc", mtime=0))
    monkeypatch.setenv("CONTA_CACHE", str(cache))
    monkeypatch.setenv("CONTA_COMPRESSED_CACHE", "0")
    assert not conta.config_from_environment().compressed_cache
    assert conta.load(ABC_SHA1, settings) == b"abc"
    assert not (cache / ABC_SHA1).exists()
    assert conta.load(ABC_SHA1, compressed_cache=True) == b"abc"
    assert not (cache / ABC_SHA1).exists()
    assert conta.load(ABC_SHA1) == b"abc"
    assert (cache / ABC_SHA1).exists()
    (cache / ABC_SHA1).unlink()
    settings.compressed_cache = False
    assert conta.load(ABC_SHA1, settings, compressed_cache=True) == b"abc"
    assert not (cache / ABC_SHA1).exists()
    assert not settings.compressed_cache
    assert conta.load(ABC_SHA1, settings) == b"abc"
    assert (cache / ABC_SHA1).exists()
    monkeypatch.setenv("CONTA_COMPRESSED_CACHE", "1")
    assert conta.config_from_environment().compressed_cache
    monkeypatch.delenv("CONTA_COMPRESSED_CACHE")
    assert conta.config_from_environment().compressed_cache


def test_empty_gzip_blob(tmp_path):
    cache = tmp_path / "cache"
    write_store_blob(cache, EMPTY_SHA1 + ".gz", gzip.compress(b"", mtime=0))
    assert conta.load(EMPTY_SHA1, config(tmp_path)) == b""
    assert not (cache / EMPTY_SHA1).exists()
    assert conta.resolve(EMPTY_SHA1, config(tmp_path)).read_bytes() == b""


def test_interrupted_gzip_download_leaves_no_partial(tmp_path, monkeypatch):
    settings = gzip_store(tmp_path)
    stream = conta._stream

    def interrupted(url, output, digests=(), *options):
        if url.endswith(".gz"):
            output.write(b"partial")
            raise OSError("interrupted")
        return stream(url, output, digests, *options)

    monkeypatch.setattr(conta, "_stream", interrupted)
    with pytest.raises(conta.ContaError, match="interrupted"):
        conta.load(ABC_SHA1, settings)
    cache = tmp_path / "cache"
    assert not (cache / ABC_SHA1).exists()
    assert not (cache / f"{ABC_SHA1}.gz").exists()
    assert not list(cache.glob("*.partial.*"))


def test_concurrent_memory_and_path_publication(tmp_path, monkeypatch):
    monkeypatch.setattr(conta, "_LOCK_POLL_SECONDS", 0.05)
    settings = gzip_store(tmp_path)
    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(lambda api: api(ABC_SHA1, settings), [conta.load, conta.resolve, conta.load, conta.resolve]))
    assert results[0] == results[2] == b"abc"
    assert results[1].read_bytes() == results[3].read_bytes() == b"abc"
    cache = tmp_path / "cache"
    if (cache / f"{ABC_SHA1}.gz").exists():
        assert gzip.decompress((cache / f"{ABC_SHA1}.gz").read_bytes()) == b"abc"
    assert not list(cache.glob("*.partial.*"))


def test_concurrent_downloads_fetch_once(tmp_path, monkeypatch):
    store = tmp_path / "store"
    write_store_blob(store, ABC_SHA1, b"abc")
    settings = config(tmp_path, store=store)
    stream, fetched = conta._stream, []

    def slow(url, output, digests=(), *options):
        if url.endswith(ABC_SHA1):
            fetched.append(url)
            time.sleep(0.5)
        return stream(url, output, digests, *options)

    monkeypatch.setattr(conta, "_stream", slow)
    monkeypatch.setattr(conta, "_LOCK_POLL_SECONDS", 0.05)
    with ThreadPoolExecutor(max_workers=4) as executor:
        paths = list(executor.map(lambda _: conta.resolve(ABC_SHA1, settings), range(4)))
    assert len(fetched) == 1
    assert all(path.read_bytes() == b"abc" for path in paths)
    cache = tmp_path / "cache"
    assert not list(cache.glob("*.lock")) and not list(cache.glob("*.partial.*"))


def test_stale_lock_is_taken_over(tmp_path):
    store = tmp_path / "store"
    write_store_blob(store, ABC_SHA1, b"abc")
    lock = tmp_path / "cache" / f"{ABC_SHA1}.lock"
    write_store_blob(lock.parent, lock.name, b"1-crashed")
    stale = time.time() - 2 * conta._LOCK_STALE_SECONDS
    os.utime(lock, (stale, stale))
    assert conta.resolve(ABC_SHA1, config(tmp_path, store=store)).read_bytes() == b"abc"
    assert not lock.exists()


def test_lock_removal_failure_is_not_fatal(tmp_path, monkeypatch):
    store = tmp_path / "store"
    write_store_blob(store, ABC_SHA1, b"abc")
    lock = tmp_path / "cache" / f"{ABC_SHA1}.lock"
    write_store_blob(lock.parent, lock.name, b"1-crashed")
    stale = time.time() - 2 * conta._LOCK_STALE_SECONDS
    os.utime(lock, (stale, stale))
    unlink, calls = Path.unlink, []

    def sharing_violation(path, missing_ok=False):
        if path == lock:
            calls.append(path)
            if len(calls) % 2:
                raise PermissionError("[WinError 32] The process cannot access the file because it is being used by another process")
        return unlink(path, missing_ok)

    monkeypatch.setattr(Path, "unlink", sharing_violation)
    assert conta.resolve(ABC_SHA1, config(tmp_path, store=store)).read_bytes() == b"abc"
    assert len(calls) == 3 and lock.exists()


def test_heartbeat_keeps_lock_and_release_spares_replaced_lock(tmp_path, monkeypatch):
    monkeypatch.setattr(conta, "_LOCK_POLL_SECONDS", 0.02)
    monkeypatch.setattr(conta, "_LOCK_HEARTBEAT_SECONDS", 0.05)
    monkeypatch.setattr(conta, "_LOCK_STALE_SECONDS", 0.5)
    cache = tmp_path / "cache"
    lock = cache / f"{ABC_SHA1}.lock"
    cache.mkdir()
    acquired = threading.Event()

    def hold():
        with conta._DownloadLock(lock):
            acquired.set()
            time.sleep(2)
            write_store_blob(cache, ABC_SHA1, b"abc")

    holder = threading.Thread(target=hold)
    holder.start()
    acquired.wait()
    assert conta.resolve(ABC_SHA1, config(tmp_path)).read_bytes() == b"abc"  # without entry points only the holder's copy can satisfy it
    holder.join()
    assert not lock.exists()
    with conta._DownloadLock(lock):
        lock.write_text("replaced")
    assert lock.read_text() == "replaced"


@pytest.mark.parametrize("suffix", ["?token=value", "?token=value#part", "#part"])
def test_gzip_url_suffix_precedes_query_and_raw_fallback_stays_in_shard(tmp_path, monkeypatch, suffix):
    shards = '"first": {"type": "http", "url": "https://first.example/{sha1}' + suffix + '"}, "second": {"type": "http", "url": "https://second.example/{sha1}"}'
    locations = '{"id": "first", "size": {"raw": 3, "unknown": 1, "gz": 23}}, {"id": "second", "size": {"raw": 3, "gz": 23}}'
    index = index_text(shards, entry(ABC_SHA1, ABC_SHA256, locations))
    settings = index_config(tmp_path, [publish(tmp_path / "site", index)])
    stream = conta._stream
    attempts = []

    def local_stream(url, output, digests=(), *options):
        if not url.startswith("https:"):
            return stream(url, output, digests, *options)
        attempts.append(url)
        if "first.example" in url:
            raise OSError("unavailable")
        output.write(gzip.compress(b"abc", mtime=0))

    monkeypatch.setattr(conta, "_stream", local_stream)
    assert conta.load(ABC_SHA1, settings) == b"abc"
    assert attempts == [f"https://first.example/{ABC_SHA1}.gz{suffix}", f"https://first.example/{ABC_SHA1}{suffix}", f"https://second.example/{ABC_SHA1}.gz"]


@pytest.mark.parametrize("api", [conta.load, conta.resolve])
def test_failed_cache_publication_removes_own_temporary_files(tmp_path, monkeypatch, api):
    settings = gzip_store(tmp_path)
    replace = os.replace

    def fail_blob_publication(source, target):
        if Path(target).name in (ABC_SHA1, ABC_SHA1 + ".gz"):
            raise OSError("publication failed")
        return replace(source, target)

    monkeypatch.setattr(os, "replace", fail_blob_publication)
    with pytest.raises(conta.ContaError, match="publication failed"):
        api(ABC_SHA1, settings)
    cache = tmp_path / "cache"
    assert not (cache / ABC_SHA1).exists()
    assert not (cache / f"{ABC_SHA1}.gz").exists()
    assert not list(cache.glob("*.partial.*"))


@pytest.mark.parametrize("representation,api", [("raw", conta.load), ("gz", conta.load), ("gz", conta.resolve)])
def test_cache_publication_tolerates_concurrent_winner(tmp_path, monkeypatch, representation, api):
    settings = gzip_store(tmp_path, compressed=("gz",) if representation == "gz" else ())
    write_store_blob(tmp_path / "store", ABC_SHA1, b"abc")
    cache = tmp_path / "cache"
    target = cache / (ABC_SHA1 + ".gz" if representation == "gz" and api is conta.load else ABC_SHA1)
    winning_bytes = gzip.compress(b"abc", mtime=0) if target.suffix == ".gz" else b"abc"
    replace = os.replace

    def concurrent_publication(source, destination):
        if Path(destination) == target:
            target.write_bytes(winning_bytes)
            raise PermissionError("a concurrent publisher has already created the file")
        return replace(source, destination)

    monkeypatch.setattr(os, "replace", concurrent_publication)
    result = api(ABC_SHA1, settings)
    assert (result.read_bytes() if isinstance(result, Path) else result) == b"abc"
    assert target.read_bytes() == winning_bytes
    assert not list(cache.glob("*.partial.*"))


@pytest.mark.parametrize("representation,api", [("raw", conta.load), ("gz", conta.load), ("gz", conta.resolve)])
def test_cache_publication_rejects_corrupt_concurrent_target(tmp_path, monkeypatch, representation, api):
    settings = gzip_store(tmp_path, compressed=("gz",) if representation == "gz" else ())
    if representation == "raw":
        write_store_blob(tmp_path / "store", ABC_SHA1, b"abc")
    cache = tmp_path / "cache"
    target = cache / (ABC_SHA1 + ".gz" if representation == "gz" and api is conta.load else ABC_SHA1)
    replace = os.replace

    def conflicting_publication(source, destination):
        if Path(destination) == target:
            target.write_bytes(b"x" * Path(source).stat().st_size)
            raise PermissionError("publication failed")
        return replace(source, destination)

    monkeypatch.setattr(os, "replace", conflicting_publication)
    with pytest.raises(conta.ContaError, match="publication failed"):
        api(ABC_SHA1, settings)
    assert target.read_bytes() == b"x" * target.stat().st_size
    assert not list(cache.glob("*.partial.*"))


def test_empty_gzip_download(tmp_path):
    store = tmp_path / "store"
    write_store_blob(store, EMPTY_SHA1 + ".gz", gzip.compress(b"", mtime=0))
    index = index_text(local_shard(store), entry(EMPTY_SHA1, EMPTY_SHA256, '{"id": "local", "size": {"raw": 0, "gz": 20}}'))
    settings = index_config(tmp_path, [publish(tmp_path / "site", index)])
    assert conta.load(EMPTY_SHA1, settings) == b""
    assert (tmp_path / "cache" / f"{EMPTY_SHA1}.gz").exists()
    assert not (tmp_path / "cache" / EMPTY_SHA1).exists()


def test_gzip_cache_interop_python_to_cpp(tmp_path):
    cli = conta_cli()
    settings = gzip_store(tmp_path)
    assert conta.load(ABC_SHA1, settings) == b"abc"
    cache = tmp_path / "cache"
    assert not (cache / ABC_SHA1).exists()
    result = subprocess.run([str(cli), "download", ABC_SHA1], capture_output=True, text=True, env=cli_environment(cache))
    assert result.returncode == 0, result.stderr
    assert Path(result.stdout.strip()) == cache / ABC_SHA1
    assert (cache / ABC_SHA1).read_bytes() == b"abc"
    assert gzip.decompress((cache / f"{ABC_SHA1}.gz").read_bytes()) == b"abc"
    assert "downloading" not in result.stderr
    assert not list(cache.glob("*.partial.*"))


def shard_config(tmp_path, shards, **settings):
    return conta.Config(cache=str(tmp_path / "cache"), entry_points=[], shards=shards, **settings)


@pytest.mark.parametrize("form", ["path", "relative", "file", "template"])
def test_configured_shard_forms_copy_into_cache(tmp_path, monkeypatch, form):
    store = tmp_path / "store"
    write_store_blob(store, ABC_SHA1, b"abc")
    monkeypatch.chdir(tmp_path)
    shard = {"path": str(store), "relative": "store/", "file": store.as_uri(), "template": store.as_uri() + "/{sha1}"}[form]
    path = conta.resolve(ABC_SHA1, shard_config(tmp_path, [shard]))
    assert path == tmp_path / "cache" / ABC_SHA1 and path.read_bytes() == b"abc"
    assert not list((tmp_path / "cache").glob("*.partial.*")) and not list((tmp_path / "cache").glob("*.lock"))


@pytest.mark.parametrize("api", [conta.load, conta.resolve])
def test_configured_shard_prefers_gzip_and_keeps_requested_representation(tmp_path, api):
    store, cache = tmp_path / "store", tmp_path / "cache"
    write_store_blob(store, ABC_SHA1, b"abc")
    write_store_blob(store, ABC_SHA1 + ".gz", gzip.compress(b"abc", mtime=0))
    result = api(ABC_SHA1, shard_config(tmp_path, [str(store)]))
    if api is conta.load:
        assert result == b"abc" and (cache / f"{ABC_SHA1}.gz").exists() and not (cache / ABC_SHA1).exists()
    else:
        assert result.read_bytes() == b"abc" and not (cache / f"{ABC_SHA1}.gz").exists()


def test_configured_shards_fall_through_in_order_to_index(tmp_path):
    bad, good = tmp_path / "bad", tmp_path / "good"
    write_store_blob(bad, ABC_SHA1, b"not abc")
    write_store_blob(good, ABC_SHA1, b"abc")
    assert conta.resolve(ABC_SHA1, shard_config(tmp_path, [str(tmp_path / "missing"), str(bad), str(good)])).read_bytes() == b"abc"
    store = tmp_path / "store"
    write_store_blob(store, HELLO_SHA1, b"hello")
    settings = index_config(tmp_path, [publish(tmp_path / "site", index_text(local_shard(store), entry(HELLO_SHA1, HELLO_SHA256)))])
    settings.shards = [str(bad)]
    assert conta.resolve(HELLO_SHA1, settings).read_bytes() == b"hello"


def test_configured_shard_failures_are_reported(tmp_path):
    shards = [str(tmp_path / "missing"), "ftp://example.invalid/data", "https://example.invalid/{sha256}", "huggingface://datasets/owner", "https://example.invalid/{size}/{sha1}"]
    with pytest.raises(conta.ContaError) as failure:
        conta.resolve(ABC_SHA1, shard_config(tmp_path, shards))
    message = str(failure.value)
    for expected in [f"{ABC_SHA1}.gz: file not found", f"{ABC_SHA1}: file not found", "ftp://example.invalid/data: unsupported scheme ftp:", "needs the sha256", "expected huggingface://", "unsupported placeholder"]:
        assert expected in message


def test_configured_shard_sha256_template_uses_cached_index(tmp_path):
    store, cache = tmp_path / "store", tmp_path / "cache"
    write_store_blob(store, ABC_SHA256, b"abc")
    write_store_blob(cache, conta.CACHED_INDEX_NAME, index_text(local_shard(tmp_path / "elsewhere"), entry(ABC_SHA1, ABC_SHA256)).encode())
    assert conta.resolve(ABC_SHA1, shard_config(tmp_path, [store.as_uri() + "/{sha256}"])).read_bytes() == b"abc"


HUGGINGFACE_LOCATIONS = [
    ("huggingface://datasets/conta-shards/procthor/data", "datasets/conta-shards/procthor/resolve/main/data/" + ABC_SHA1),
    ("huggingface://datasets/conta-shards/procthor@v2/data/{sha1}.bin", "datasets/conta-shards/procthor/resolve/v2/data/" + ABC_SHA1 + ".bin"),
    ("huggingface://spaces/owner/space/", "spaces/owner/space/resolve/main/" + ABC_SHA1),
    ("huggingface://owner/model@/weights", "owner/model/resolve/main/weights/" + ABC_SHA1),
]


@pytest.mark.parametrize("shard,path", HUGGINGFACE_LOCATIONS)
def test_huggingface_locations(shard, path):
    assert conta._configured_shard_location(conta.Config(huggingface_endpoint="https://hub.example/"), shard, ABC_SHA1, "") == ("huggingface", "https://hub.example/" + path, None)


def test_huggingface_token_only_for_its_protocol_and_endpoint():
    settings = conta.Config(huggingface_endpoint="https://hub.example", huggingface_token="secret")
    assert conta._authorization(settings, "huggingface", "https://hub.example/datasets/owner/repository/resolve/main/data") == "Bearer secret"
    assert conta._authorization(settings, "http", "https://hub.example/datasets/owner/repository/resolve/main/data") == ""
    for url in ["https://hub.example.evil/data", "https://hub.example@evil/data", "http://hub.example/data", "https://other.example/data"]:
        assert conta._authorization(settings, "huggingface", url) == ""
    assert conta._authorization(conta.Config(), "huggingface", "https://huggingface.co/data") == ""
    assert "secret" not in repr(settings)


def test_index_shards_need_a_known_type_matching_their_url(tmp_path):
    store = tmp_path / "store"
    write_store_blob(store, ABC_SHA1, b"abc")
    url = file_url(store) + "/{sha1}"
    shards = (f'"future": {{"type": "lfs", "url": "{url}"}},\n"untyped": {{"url": "{url}"}},\n"mismatch": {{"type": "http", "url": "{url}"}},\n'
              f'"no-url": {{"type": "torrent", "magnet": "magnet:?xt=urn:btih:0"}},\n"local": {{"type": "file", "url": "{url}"}}')
    skipped = '{"id": "future"}, {"id": "untyped"}, {"id": "mismatch"}, {"id": "no-url"}'
    index = index_text(shards, entry(ABC_SHA1, ABC_SHA256, skipped + ', {"id": "local"}') + ",\n" + entry(EMPTY_SHA1, EMPTY_SHA256, skipped))
    settings = index_config(tmp_path, [publish(tmp_path / "site", index)])
    assert conta.resolve(ABC_SHA1, settings).read_bytes() == b"abc"
    with pytest.raises(conta.ContaError) as failure:
        conta.resolve(EMPTY_SHA1, settings)
    for expected in ["skipped shard future, unsupported type lfs", "skipped shard untyped, unsupported type (none)", f"skipped shard mismatch, unsupported url {url} for type http", "skipped shard no-url, unsupported type torrent"]:
        assert expected in str(failure.value)


def test_configured_shard_schemes():
    settings = conta.Config()
    assert conta._configured_shard_location(settings, "magnet:?xt=urn:btih:0", ABC_SHA1, "") == (None, None, "unsupported scheme magnet:")
    assert conta._configured_shard_location(settings, "https:example.invalid", ABC_SHA1, "") == (None, None, "unsupported scheme https:")
    assert conta._configured_shard_location(settings, "C:\\data", ABC_SHA1, "")[0] == "file"
    assert conta._configured_shard_location(settings, "https://host/data", ABC_SHA1, "") == ("http", f"https://host/data/{ABC_SHA1}", None)
    assert conta._configured_shard_location(settings, "file:///data/", ABC_SHA1, "") == ("file", f"file:///data/{ABC_SHA1}", None)


def test_shards_and_huggingface_environment(tmp_path, monkeypatch):
    for variable in ("HF_TOKEN", "HF_TOKEN_PATH", "HF_HOME", "HF_ENDPOINT", "XDG_CACHE_HOME"):
        monkeypatch.delenv(variable, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("CONTA_SHARDS", " /a\tfile:///b\n https://c/{sha1} ")
    settings = conta.config_from_environment()
    assert settings.shards == ["/a", "file:///b", "https://c/{sha1}"]
    assert (settings.huggingface_endpoint, settings.huggingface_token) == ("https://huggingface.co", "")
    write_store_blob(tmp_path / ".cache" / "huggingface", "token", b"from-home\n")
    assert conta.config_from_environment().huggingface_token == "from-home"
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    write_store_blob(tmp_path / "hf", "token", b"from-hf-home")
    assert conta.config_from_environment().huggingface_token == "from-hf-home"
    monkeypatch.setenv("HF_TOKEN_PATH", str(tmp_path / "explicit"))
    write_store_blob(tmp_path, "explicit", b" from-path ")
    assert conta.config_from_environment().huggingface_token == "from-path"
    monkeypatch.setenv("HF_TOKEN", "from-variable")
    monkeypatch.setenv("HF_ENDPOINT", "https://mirror.example/")
    settings = conta.config_from_environment()
    assert (settings.huggingface_endpoint, settings.huggingface_token) == ("https://mirror.example", "from-variable")


@pytest.fixture
def huggingface_host():
    requests = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            requests.append((self.path, self.headers.get("Authorization")))
            if self.path.endswith(".gz") or self.path.startswith("/plain/"):
                self.send_error(404)
            elif self.path.startswith("/datasets/"):
                self.send_response(307)
                self.send_header("Location", "/moved/" + self.path.rsplit("/", 1)[1])
                self.end_headers()
            elif self.path.startswith("/moved/"):
                self.send_response(302)
                self.send_header("Location", f"http://localhost:{self.server.server_port}/blob")
                self.end_headers()
            else:
                self.send_response(200)
                self.send_header("Content-Length", "3")
                self.end_headers()
                self.wfile.write(b"abc")

        def log_message(self, *arguments):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}", requests
    server.shutdown()


HUGGINGFACE_REQUESTS = [
    (f"/datasets/owner/repository/resolve/main/data/{ABC_SHA1}", "Bearer secret"),
    (f"/moved/{ABC_SHA1}", "Bearer secret"),
    ("/blob", None),
]


def test_huggingface_token_follows_same_host_redirects_only(tmp_path, huggingface_host):
    endpoint, requests = huggingface_host
    settings = shard_config(tmp_path, ["huggingface://datasets/owner/repository/data"], huggingface_endpoint=endpoint, huggingface_token="secret")
    assert conta.resolve(ABC_SHA1, settings).read_bytes() == b"abc"
    assert requests == [(f"/datasets/owner/repository/resolve/main/data/{ABC_SHA1}.gz", "Bearer secret")] + HUGGINGFACE_REQUESTS


def test_huggingface_token_only_for_huggingface_shards(tmp_path, huggingface_host):
    endpoint, requests = huggingface_host
    shards = f'"plain": {{"type": "http", "url": "{endpoint}/plain/{{sha1}}"}}, "hub": {{"type": "huggingface", "url": "{endpoint}/datasets/owner/repository/resolve/main/data/{{sha1}}"}}'
    settings = index_config(tmp_path, [publish(tmp_path / "site", index_text(shards, entry(ABC_SHA1, ABC_SHA256, '{"id": "plain"}, {"id": "hub"}')))])
    settings.shards, settings.huggingface_endpoint, settings.huggingface_token = [f"{endpoint}/plain/configured"], endpoint, "secret"
    assert conta.resolve(ABC_SHA1, settings).read_bytes() == b"abc"
    assert requests == [(f"/plain/configured/{ABC_SHA1}.gz", None), (f"/plain/configured/{ABC_SHA1}", None), (f"/plain/{ABC_SHA1}", None)] + HUGGINGFACE_REQUESTS


def test_cpp_huggingface_token_follows_same_host_redirects_only(tmp_path, huggingface_host):
    cli = conta_cli()
    endpoint, requests = huggingface_host
    cache = tmp_path / "cache"
    environment = cli_environment(cache)
    environment.update(CONTA_SHARDS=f"{endpoint}/plain huggingface://datasets/owner/repository/data", HF_ENDPOINT=endpoint, HF_TOKEN="secret")
    result = subprocess.run([str(cli), "download", ABC_SHA1], capture_output=True, text=True, env=environment)
    assert result.returncode == 0, result.stderr
    assert (cache / ABC_SHA1).read_bytes() == b"abc"
    assert [request for request in requests if not request[0].endswith(".gz")] == [(f"/plain/{ABC_SHA1}", None)] + HUGGINGFACE_REQUESTS
    assert all(authorization == ("Bearer secret" if path.startswith("/datasets/") else None) for path, authorization in requests if path.endswith(".gz"))
    assert "secret" not in result.stderr
    assert not list(cache.glob("*.partial.*"))


def search_index():
    def described(sha1, sha256, description, raw):
        return f'{{"sha1": "{sha1}", "sha256": "{sha256}", "shards": [{{"id": "local", "size": {{"raw": {raw}}}}}], "description": "{description}"}}'
    entries = [described(ABC_SHA1, ABC_SHA256, "datasets/ProcTHOR-Train-1.glb", 3), described(EMPTY_SHA1, EMPTY_SHA256, "datasets/ProcTHOR-Train-10.glb", 0), described(HELLO_SHA1, HELLO_SHA256, "scenes/HSSD/kitchen\\u0009v2.glb", 1536)]
    return index_text('"local": {"type": "http", "url": "https://example.invalid/{sha1}"}', ",\n".join(entries))


def test_search_matches_like_the_website(tmp_path):
    settings = index_config(tmp_path, [publish(tmp_path / "site", search_index())])

    def search(query, scope="all"):
        return [entry["sha1"] for entry in conta._search(settings, query, scope)]

    assert search("procthor train-1") == [ABC_SHA1, EMPTY_SHA1]
    assert search("  PROCTHOR   Train-10 ") == [EMPTY_SHA1]
    assert search("procthor kitchen") == []
    assert search(ABC_SHA1[:8]) == [ABC_SHA1]
    assert search(HELLO_SHA256[-8:]) == [HELLO_SHA1]
    assert search("hssd " + HELLO_SHA1[:6]) == [HELLO_SHA1]
    assert search(ABC_SHA1[:8], "descriptions") == []
    assert search("procthor", "hashes") == []


def test_search_refreshes_the_cached_index_and_falls_back_to_it(tmp_path, capsys):
    settings = index_config(tmp_path, [publish(tmp_path / "site", search_index())])
    assert [entry["sha1"] for entry in conta._search(settings, "hssd")] == [HELLO_SHA1]
    assert (tmp_path / "cache" / conta.CACHED_INDEX_NAME).exists()
    assert [entry["sha1"] for entry in conta._search(settings, "hssd")] == [HELLO_SHA1]
    assert "searching the cached index" not in capsys.readouterr().err
    settings.entry_points = [file_url(tmp_path / "missing" / "meta.json")]
    assert [entry["sha1"] for entry in conta._search(settings, "hssd")] == [HELLO_SHA1]
    assert "searching the cached index" in capsys.readouterr().err
    settings.cache = str(tmp_path / "empty-cache")
    with pytest.raises(conta.ContaError, match="cannot load the index"):
        conta._search(settings, "hssd")


def test_cli_verbs(tmp_path, monkeypatch, capsys):
    cache = tmp_path / "cache"
    write_store_blob(cache, ABC_SHA1, b"abc")
    settings = index_config(tmp_path, [publish(tmp_path / "site", search_index())])
    monkeypatch.setattr(conta, "config_from_environment", lambda: settings)
    assert conta.main(["download", ABC_SHA1]) == 0
    assert capsys.readouterr().out == f"{cache / ABC_SHA1}\n"
    assert conta.main(["search", "procthor", "train-1"]) == 0
    assert capsys.readouterr().out == f"{ABC_SHA1}\t3 B\tdatasets/ProcTHOR-Train-1.glb\n{EMPTY_SHA1}\t0 B\tdatasets/ProcTHOR-Train-10.glb\n"
    assert conta.main(["search", "kitchen"]) == 0
    assert capsys.readouterr().out == f"{HELLO_SHA1}\t1.50 KiB\tscenes/HSSD/kitchen?v2.glb\n"
    assert conta.main(["search", "--scope", "hashes", "procthor"]) == 1
    assert "no matches" in capsys.readouterr().err
    assert conta.main([ABC_SHA1]) == 1
    assert 'blobs are resolved with "conta download <sha1>"' in capsys.readouterr().err
    assert conta.main([]) == 1
    assert "conta search" in capsys.readouterr().err
    assert conta.main(["--help"]) == 0
    assert "conta download" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        conta.main(["download"])


def test_cpp_cli_requires_a_verb(tmp_path):
    cli = conta_cli()
    environment = cli_environment(tmp_path / "cache")
    bare = subprocess.run([str(cli), ABC_SHA1], capture_output=True, text=True, env=environment)
    assert bare.returncode == 1 and 'blobs are resolved with "conta download <sha1>"' in bare.stderr
    search = subprocess.run([str(cli), "search", "procthor"], capture_output=True, text=True, env=environment)
    assert search.returncode == 1 and "part of the Python conta package" in search.stderr
    assert subprocess.run([str(cli), "--help"], capture_output=True, text=True, env=environment).returncode == 0
