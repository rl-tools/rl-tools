"""Client for the sha1 content-addressed asset store; the index contract (format 1) is in README.md, and conta.index generates the index.

Protocol twin of the C++ client (include/conta/conta.h): plain and gzip blobs share one cache as <sha1> and <sha1>.gz; downloads are verified against their decoded hashes, published by atomic rename and deduplicated across threads, processes and hosts through <sha1>.lock. load() returns bytes and prefers compressed storage; resolve() returns a plain filesystem path. CONTA_CACHE selects the shared cache, CONTA_SEARCH_PATH adds read-only directories searched after it, and CONTA_SHARDS adds locations copied into the cache before the index is consulted. Failures raise ContaError.

A reference is a bare 40-hex sha1, a "conta:<sha1>" string, or a store manifest entry
{"description": ..., "hash": ...}; only the hash is used.
"""

import argparse
import filecmp
import gzip
import hashlib
import io
import json
import os
import secrets
import socket
import ssl
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib
from dataclasses import dataclass, field
from pathlib import Path

ENTRY_POINTS = (
    "https://conta.rl.tools/version/1/meta.json",
    "https://raw.githubusercontent.com/rl-tools/conta-index/main/version/1/meta.json",
)
CACHED_INDEX_NAME = "index-1.json"
_LFS_POINTER_PREFIX = b"version https://git-lfs"
_DOWNLOAD_ATTEMPTS = 3
_CONNECT_TIMEOUT = 15
_STALL_SECONDS = 60
_STALL_BYTES_PER_SECOND = 1024
_LOCK_POLL_SECONDS = 1
_LOCK_HEARTBEAT_SECONDS = 5
_LOCK_STALE_SECONDS = 30
_HEX = set("0123456789abcdef")
_ALPHANUMERIC = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
_URL_CHARACTERS = _ALPHANUMERIC | set("._~:/?&=+,;@-#")
_LOCATION_CHARACTERS = _ALPHANUMERIC | set("._~-/")
_SCHEME_CHARACTERS = _ALPHANUMERIC | set("+.-")
_PROTOCOL_SCHEMES = {"file": ("file",), "http": ("http", "https"), "huggingface": ("http", "https")}
_SHARD_SCHEMES = {"file": "file", "http": "http", "https": "http", "huggingface": "huggingface"}
_WINDOWS = os.name == "nt"


class ContaError(RuntimeError):
    pass


@dataclass
class Config:
    cache: str = ""
    entry_points: list = field(default_factory=lambda: list(ENTRY_POINTS))
    compressed_cache: bool = True
    search_paths: list = field(default_factory=list)
    shards: list = field(default_factory=list)
    huggingface_endpoint: str = "https://huggingface.co"
    huggingface_token: str = field(default="", repr=False)


def _huggingface_token():
    token = os.environ.get("HF_TOKEN", "").strip()
    if token:
        return token
    home = os.environ.get("HF_HOME") or os.path.join(os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache"), "huggingface")
    try:
        return Path(os.environ.get("HF_TOKEN_PATH") or os.path.join(home, "token")).read_text().strip()
    except (OSError, UnicodeDecodeError):
        return ""


def config_from_environment():
    config = Config()
    config.search_paths = [path for path in os.environ.get("CONTA_SEARCH_PATH", "").split(os.pathsep) if path]
    config.shards = os.environ.get("CONTA_SHARDS", "").split()
    config.huggingface_endpoint = (os.environ.get("HF_ENDPOINT") or config.huggingface_endpoint).rstrip("/")
    config.huggingface_token = _huggingface_token()
    config.cache = os.environ.get("CONTA_CACHE", "")
    if not config.cache:
        if _WINDOWS:
            local_app_data = os.environ.get("LOCALAPPDATA", "")
            if local_app_data:
                config.cache = str(Path(local_app_data) / "conta")
        else:
            xdg_cache_home = os.environ.get("XDG_CACHE_HOME", "")
            home = os.environ.get("HOME", "")
            if xdg_cache_home:
                config.cache = str(Path(xdg_cache_home) / "conta")
            elif home:
                config.cache = str(Path(home) / ".cache" / "conta")
    config.compressed_cache = os.environ.get("CONTA_COMPRESSED_CACHE") != "0"
    return config


def _is_hex(text, length):
    return isinstance(text, str) and len(text) == length and set(text) <= _HEX


def _reference_hash(reference):
    if isinstance(reference, dict):
        if "hash" not in reference:
            raise ContaError(f"conta: reference has no \"hash\" key: {reference!r}")
        reference = reference["hash"]
    reference = str(reference)
    normalized = (reference[len("conta:"):] if reference.startswith("conta:") else reference).lower()
    if _is_hex(normalized, 40):
        return normalized
    if _is_hex(normalized, 64):
        raise ContaError(f"conta: \"{reference}\" is a sha256, but conta references are sha1 (40 hexadecimal characters); the sha256 in the index only verifies downloads")
    raise ContaError(f"conta: invalid hash \"{reference}\": expected a sha1 (40 hexadecimal characters)")


def _read_chunks(path):
    with open(path, "rb") as file:
        while True:
            chunk = file.read(64 * 1024)
            if not chunk:
                return
            yield chunk


def sha1_file(path):
    sha1 = hashlib.sha1(usedforsecurity=False)
    for chunk in _read_chunks(path):
        sha1.update(chunk)
    return sha1.hexdigest()


def _digests(path):
    sha1, sha256 = hashlib.sha1(usedforsecurity=False), hashlib.sha256()
    for chunk in _read_chunks(path):
        sha1.update(chunk)
        sha256.update(chunk)
    return sha1.hexdigest(), sha256.hexdigest()


def _is_lfs_pointer(path):
    try:
        if os.path.getsize(path) >= 1024:
            return False
        with open(path, "rb") as file:
            return file.read(len(_LFS_POINTER_PREFIX)) == _LFS_POINTER_PREFIX
    except OSError:
        return False


def _printable(text):
    return "".join(character if " " <= character <= "~" else "?" for character in str(text)[:4096])


def _unique_suffix():
    return f"{os.getpid()}-{secrets.token_hex(4)}"


def _origin(url):
    return urllib.parse.urlsplit(url)[:2]


class _RedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, message, headers, new_url):  # urllib before Python 3.11 refuses 308
        redirected = super().redirect_request(request, fp, 307 if code == 308 else code, message, headers, new_url)
        authorization = request.unredirected_hdrs.get("Authorization")
        if redirected is not None and authorization and _origin(new_url) == _origin(request.full_url):  # like curl: the token follows redirects within its host only
            redirected.add_unredirected_header("Authorization", authorization)
        return redirected

    http_error_308 = urllib.request.HTTPRedirectHandler.http_error_302


_OPENER = urllib.request.build_opener(_RedirectHandler)


def _authorization(config, protocol, url):
    if protocol == "huggingface" and config.huggingface_token and url.startswith(config.huggingface_endpoint.rstrip("/") + "/"):
        return f"Bearer {config.huggingface_token}"
    return ""


def _file_path(url):
    path = url[len("file://"):]
    return path[1:] if _WINDOWS and path[2:3] == ":" else path


def _open(url, authorization):
    if url.startswith("file://"):
        return open(_file_path(url), "rb")
    request = urllib.request.Request(url, headers={"User-Agent": "conta"})
    if authorization:
        request.add_unredirected_header("Authorization", authorization)
    return _OPENER.open(request, timeout=_CONNECT_TIMEOUT)


def _stream(url, file, digests=(), authorization="", announcement=""):
    with _open(url, authorization) as response:
        if announcement:
            print(announcement, file=sys.stderr)
        read = getattr(response, "read1", response.read)
        window_start, window_bytes = time.monotonic(), 0
        while True:
            chunk = read(1 << 20)
            if not chunk:
                return
            for digest in digests:
                digest.update(chunk)
            file.write(chunk)
            window_bytes += len(chunk)
            now = time.monotonic()
            if now - window_start >= _STALL_SECONDS:  # the socket timeout only catches silence, not a trickle
                if window_bytes < _STALL_SECONDS * _STALL_BYTES_PER_SECOND:
                    raise TimeoutError(f"transfer below {_STALL_BYTES_PER_SECOND} bytes/s for {_STALL_SECONDS} s")
                window_start, window_bytes = now, 0


def _transient(error):
    if isinstance(error, urllib.error.HTTPError):
        return error.code in (408, 429) or error.code >= 500
    return isinstance(getattr(error, "reason", error), (TimeoutError, socket.timeout))


def _failure(error):
    reason = getattr(error, "reason", error)
    if isinstance(error, urllib.error.HTTPError):
        return f"HTTP {error.code}" + (", the host does not serve it" if error.code in (404, 410) else "")
    if isinstance(reason, ssl.SSLError):
        return f"TLS failed ({reason}); in an old environment point SSL_CERT_FILE at a current CA bundle"
    if isinstance(reason, FileNotFoundError):
        return "file not found"
    if isinstance(reason, (TimeoutError, socket.timeout)):
        return f"host unreachable or transfer stalled ({reason})"
    return str(reason)


def _attempt(action):
    for attempt in range(_DOWNLOAD_ATTEMPTS):
        try:
            action()
            return None
        except (urllib.error.URLError, OSError, ValueError) as error:
            if attempt + 1 == _DOWNLOAD_ATTEMPTS or not _transient(error):
                return _failure(error)
            retry_after = error.headers.get("Retry-After", "") if isinstance(error, urllib.error.HTTPError) else ""
            time.sleep(min(int(retry_after), 60) if retry_after.isdigit() else 1 << attempt)


def _fetch_bytes(url):
    buffer = io.BytesIO()

    def action():
        buffer.seek(0)
        buffer.truncate()
        _stream(url, buffer)

    failure = _attempt(action)
    return (None, failure) if failure else (buffer.getvalue(), None)


def _hash_failure(digests, sha1, sha256):
    actual_sha1, actual_sha256 = (digest.hexdigest() for digest in digests)
    if actual_sha1 != sha1:
        return f"hash mismatch: the content hashes to {actual_sha1}, not caching"
    if sha256 and actual_sha256 != sha256:
        return f"sha256 mismatch: the index lists {sha256} but the content hashes to {actual_sha256}, not caching"
    return None


def _plain_result(path, in_memory):
    if not in_memory:
        return path
    try:
        return path.read_bytes()
    except OSError as error:
        raise ContaError(f"conta: cannot read {path}: {error}") from error


def _publish_file(temporary, target):
    try:
        os.replace(temporary, target)
    except OSError:
        if not target.is_file() or not filecmp.cmp(temporary, target, shallow=False):
            raise


def _decode_gzip(path, sha1, sha256, target=None):
    temporary = Path(f"{target}.partial.{_unique_suffix()}") if target is not None else None
    buffer = io.BytesIO() if target is None else None
    digests = [hashlib.sha1(usedforsecurity=False), hashlib.sha256()]
    try:
        with open(path, "rb") as compressed:
            if compressed.read(2) != b"\x1f\x8b":
                return None, "invalid gzip header"
            compressed.seek(0)
            with gzip.GzipFile(fileobj=compressed, mode="rb") as decoded, (open(temporary, "wb") if temporary else buffer) as output:
                while True:
                    chunk = decoded.read(1 << 20)
                    if not chunk:
                        break
                    for digest in digests:
                        digest.update(chunk)
                    output.write(chunk)
                failure = _hash_failure(digests, sha1, sha256)
                if failure:
                    return None, failure
                result = buffer.getvalue() if buffer is not None else target
        if temporary:
            _publish_file(temporary, target)
        return result, None
    except (OSError, EOFError, zlib.error) as error:
        return None, f"gzip decode failed: {error}"
    finally:
        if temporary:
            temporary.unlink(missing_ok=True)


def _fetch_blob(url, authorization, sha1, sha256, description, target, compressed=False, in_memory=False):
    stored = Path(f"{target}.gz") if compressed else target
    temporary = Path(f"{stored}.partial.{_unique_suffix()}")
    described = f"{sha1} ({_printable(description)})" if description else sha1
    digests = []

    def action():
        digests[:] = [hashlib.sha1(usedforsecurity=False), hashlib.sha256()]
        with open(temporary, "wb") as file:
            _stream(url, file, () if compressed else digests, authorization, f"conta: downloading {described} from {url}")

    try:
        failure = _attempt(action)
        if failure:
            return None, failure
        if compressed:
            result, failure = _decode_gzip(temporary, sha1, sha256, None if in_memory else target)
            if failure:
                return None, failure
            if in_memory:
                _publish_file(temporary, stored)
            return result, None
        failure = _hash_failure(digests, sha1, sha256)
        if failure:
            return None, failure
        _publish_file(temporary, target)
        return _plain_result(target, in_memory), None
    except OSError as error:
        return None, f"failed to cache {sha1}: {error}"
    finally:
        temporary.unlink(missing_ok=True)


class _DownloadLock:
    """Exclusively created file holding the owner's token; its mtime is the heartbeat. Publication stays atomic, so a lock wrongly broken (hosts whose clocks disagree by more than _LOCK_STALE_SECONDS) costs a duplicate download, not a corrupt cache."""

    def __init__(self, path):
        self.path = path
        self.token = _unique_suffix()
        self._stopping = threading.Event()
        self._heartbeat = threading.Thread(target=self._beat, daemon=True)

    def __enter__(self):
        announced = False
        while True:
            try:
                descriptor = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                try:
                    age = time.time() - os.stat(self.path).st_mtime
                except FileNotFoundError:
                    continue
                if age > _LOCK_STALE_SECONDS:
                    print(f"conta: taking over {self.path}, its holder stopped refreshing it {age:.0f} s ago", file=sys.stderr)
                    self._remove()
                    continue
                if not announced:
                    print(f"conta: waiting for {self.path}, held by {_printable(self._holder())}", file=sys.stderr)
                    announced = True
                time.sleep(_LOCK_POLL_SECONDS)
                continue
            except OSError as error:
                raise ContaError(f"conta: cannot create {self.path}: {error}") from error
            with os.fdopen(descriptor, "w") as file:
                file.write(self.token)
            self._heartbeat.start()
            return self

    def __exit__(self, *exception):
        self._stopping.set()
        self._heartbeat.join()
        if self._holder() == self.token:
            self._remove()

    def _remove(self):
        try:
            self.path.unlink()
        except OSError:  # also PermissionError while another process reads the lock on Windows; the lock then goes stale
            pass

    def _beat(self):
        while not self._stopping.wait(_LOCK_HEARTBEAT_SECONDS):
            try:
                os.utime(self.path)
            except OSError:
                pass

    def _holder(self):
        try:
            return self.path.read_text(errors="replace")
        except OSError:
            return ""


def _parse_json(data):
    try:
        return json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError, RecursionError):
        return None


def _parse_meta(data):
    document = _parse_json(data)
    if not isinstance(document, dict) or type(document.get("format")) is not int or document["format"] != 1:
        return None
    index = document.get("index")
    if not isinstance(index, dict) or not isinstance(index.get("location"), str) or not _is_hex(index.get("sha256"), 64):
        return None
    return index["location"], index["sha256"]


@dataclass
class _Shard:
    id: str
    compressed: list


@dataclass
class _Entry:
    sha256: str
    shards: list
    description: str
    notice: str


@dataclass
class _ShardSource:
    type: str
    url: str


@dataclass
class _Index:
    source: str
    sha256: str
    entry_count: int
    shard_table: dict
    entries: dict
    data: bytes = field(repr=False)


def _text(value):
    return value if isinstance(value, str) else ""


def _parse_index(data, wanted, source):
    document = _parse_json(data)
    if not isinstance(document, dict) or not isinstance(document.get("shards"), dict) or not isinstance(document.get("entries"), list):
        return None
    shard_table = {shard: _ShardSource(_text(spec.get("type")), _text(spec.get("url"))) for shard, spec in document["shards"].items() if isinstance(spec, dict)}
    entries, entry_count = {}, 0
    for item in document["entries"]:
        if not isinstance(item, dict) or not _is_hex(item.get("sha1"), 40) or not _is_hex(item.get("sha256"), 64):
            continue
        entry_count += 1
        sha1 = item["sha1"]
        if sha1 in wanted and sha1 not in entries:
            shards = item.get("shards") if isinstance(item.get("shards"), list) else []
            locations = []
            for shard in shards:
                if isinstance(shard, dict) and isinstance(shard.get("id"), str) and shard["id"]:
                    size = shard.get("size") if isinstance(shard.get("size"), dict) else {}
                    locations.append(_Shard(shard["id"], [extension for extension in size if extension != "raw"]))
            entries[sha1] = _Entry(item["sha256"], locations, _text(item.get("description")), _text(item.get("notice")))
    return _Index(source, hashlib.sha256(data).hexdigest(), entry_count, shard_table, entries, data)


def _is_document_url(url):
    for prefix in ("https://", "http://", "file:///"):
        if url.startswith(prefix):
            rest = url[len(prefix):]
            return bool(rest) and rest[0] in _ALPHANUMERIC and set(rest) <= _URL_CHARACTERS
    return False


def _resolve_location(entry_point, location):
    if "://" in location:
        return location if _is_document_url(location) else None
    if not location or location.startswith("/") or ".." in location or not set(location) <= _LOCATION_CHARACTERS or "/" not in entry_point:
        return None
    return entry_point[:entry_point.rfind("/") + 1] + location


def _shard_location(url_template, sha1, sha256):
    url = url_template.replace("{sha1}", sha1).replace("{sha256}", sha256)
    if "{" in url or "}" in url or not _is_document_url(url):
        return None
    return url


@dataclass
class _Session:
    wanted: set
    indexes: list = field(default_factory=list)
    attempted_urls: set = field(default_factory=set)
    next_entry_point: int = 0
    cached_index_loaded: bool = False
    cached_index_sha256: str = ""
    cached_index_entry_count: int = 0


def _find_entry(session, sha1):
    return next((index.entries[sha1] for index in session.indexes if sha1 in index.entries), None)


def _try_location(config, session, protocol, url, gzip_advertised, sha1, sha256, description, target, report, in_memory):
    authorization = _authorization(config, protocol, url)
    parts = urllib.parse.urlsplit(url)
    gzip_url = urllib.parse.urlunsplit(parts._replace(path=parts.path + ".gz"))
    for location, compressed in [(gzip_url, True), (url, False)] if gzip_advertised else [(url, False)]:
        if location in session.attempted_urls:
            continue
        session.attempted_urls.add(location)
        result, failure = _fetch_blob(location, authorization, sha1, sha256, description, target, compressed, in_memory)
        if failure is None:
            return result
        report.append(f"{location}: {failure}")
    return None


def _try_index(config, session, index, sha1, target, report, in_memory):
    entry = index.entries.get(sha1)
    if entry is None:
        report.append(f"{index.source}: does not list it")
        return None
    if not entry.shards:
        report.append(f"{index.source}: lists no location")
    for shard in entry.shards:
        source = index.shard_table.get(shard.id)
        if source is None:
            report.append(f"{index.source}: shard {shard.id} is not in its shard table")
            continue
        if source.type not in _PROTOCOL_SCHEMES:
            report.append(f"{index.source}: skipped shard {shard.id}, unsupported type {source.type or '(none)'}")
            continue
        url = _shard_location(source.url, sha1, entry.sha256)
        if url is None or urllib.parse.urlsplit(url).scheme not in _PROTOCOL_SCHEMES[source.type]:
            report.append(f"{index.source}: skipped shard {shard.id}, unsupported url {source.url} for type {source.type}")
            continue
        result = _try_location(config, session, source.type, url, "gz" in shard.compressed, sha1, entry.sha256, entry.description, target, report, in_memory)
        if result is not None:
            return result
    return None


def _configured_shard_location(config, shard, sha1, sha256):
    location = shard if "{sha1}" in shard or "{sha256}" in shard else shard.rstrip("/") + "/{sha1}"
    scheme, separator, rest = location.partition(":")
    if not separator or len(scheme) < 2 or not scheme[0].isalpha() or not set(scheme) <= _SCHEME_CHARACTERS:  # one letter is a Windows drive
        path = Path(os.path.abspath(location)).as_posix()
        protocol, location = "file", "file://" + ("" if path.startswith("/") else "/") + path
    elif scheme not in _SHARD_SCHEMES or not rest.startswith("//"):
        return None, None, f"unsupported scheme {scheme}:"
    elif scheme == "huggingface":
        segments = rest[2:].split("/")
        repository_length = 3 if segments[0] in ("datasets", "spaces") else 2
        if len(segments) <= repository_length or not all(segments[:repository_length]):
            return None, None, "expected huggingface://[datasets/|spaces/]<owner>/<repository>[@<revision>]/<path>"
        name, _, revision = segments[repository_length - 1].partition("@")
        repository = "/".join(segments[:repository_length - 1] + [name])
        protocol, location = "huggingface", f"{config.huggingface_endpoint.rstrip('/')}/{repository}/resolve/{revision or 'main'}/{'/'.join(segments[repository_length:])}"
    else:
        protocol = _SHARD_SCHEMES[scheme]
    if "{sha256}" in location and not sha256:
        return None, None, "needs the sha256, which the cached index does not list"
    location = location.replace("{sha1}", sha1).replace("{sha256}", sha256)
    if "{" in location or "}" in location:
        return None, None, "unsupported placeholder"
    return protocol, location, None


def _try_configured_shard(config, session, shard, sha1, target, report, in_memory):
    entry = _find_entry(session, sha1)
    sha256, description = (entry.sha256, entry.description) if entry else ("", "")
    protocol, url, failure = _configured_shard_location(config, shard, sha1, sha256)
    if failure:
        report.append(f"{shard}: {failure}")
        return None
    return _try_location(config, session, protocol, url, True, sha1, sha256, description, target, report, in_memory)


def _load_cached_index(config, session):
    session.cached_index_loaded = True
    path = Path(config.cache) / CACHED_INDEX_NAME
    try:
        data = path.read_bytes()
    except OSError:
        return
    index = _parse_index(data, session.wanted, str(path))
    if index is None:
        return
    session.cached_index_sha256 = index.sha256
    session.cached_index_entry_count = index.entry_count
    session.indexes.append(index)


def _refresh_index(config, session, entry_point, report):
    print(f"conta: refreshing the index from {entry_point}", file=sys.stderr)
    meta_data, failure = _fetch_bytes(entry_point)
    if failure:
        report.append(f"{entry_point}: {failure}")
        return None
    meta = _parse_meta(meta_data)
    if meta is None:
        report.append(f"{entry_point}: not a format 1 meta.json")
        return None
    location, listed_sha256 = meta
    known = next((index for index in session.indexes if index.sha256 == listed_sha256), None)
    if known is not None:
        return known
    index_url = _resolve_location(entry_point, location)
    if index_url is None:
        report.append(f"{entry_point}: unsupported index.location {location}")
        return None
    data, failure = _fetch_bytes(index_url)
    if failure:
        report.append(f"{index_url}: {failure}")
        return None
    index = _parse_index(data, session.wanted, index_url)
    if index is None:
        report.append(f"{index_url}: not a format 1 index")
        return None
    if index.sha256 != listed_sha256:
        report.append(f"{index_url}: differs from the sha256 in meta.json (a publish may still be propagating), used for this call only")
    elif not session.cached_index_sha256 or index.entry_count >= session.cached_index_entry_count:  # entries are never removed, so a smaller index is older and must not replace the cached one
        temporary = Path(config.cache) / f"{CACHED_INDEX_NAME}.partial.{_unique_suffix()}"
        try:
            temporary.write_bytes(data)
            os.replace(temporary, Path(config.cache) / CACHED_INDEX_NAME)
            session.cached_index_sha256 = index.sha256
            session.cached_index_entry_count = index.entry_count
        except OSError:
            temporary.unlink(missing_ok=True)
    session.indexes.append(index)
    return index


def _visit_entry_point(config, session, sha1, target, report, in_memory):
    entry_point = config.entry_points[session.next_entry_point]
    session.next_entry_point += 1
    searched = len(session.indexes)
    index = _refresh_index(config, session, entry_point, report)
    if index is None:
        return None
    if len(session.indexes) == searched:
        report.append(f"{entry_point}: serves the index already searched")
        return None
    return _try_index(config, session, index, sha1, target, report, in_memory)


def _failure_message(session, sha1, report):
    entry = _find_entry(session, sha1)
    message = f"conta: cannot resolve {sha1}"
    if entry is None:
        message += ", which no reachable index lists"
    elif entry.description:
        message += f" ({_printable(entry.description)})"
    if entry is not None and entry.notice:
        message += f"\nnotice: {_printable(entry.notice)}"
    for line in report:
        message += f"\n  {_printable(line)}"
    message += f"\nA copy you already have works with CONTA_SEARCH_PATH=<directory> holding it as {sha1} or {sha1}.gz."
    return message


def _cache_directory(config):
    if not config.cache:
        raise ContaError("conta: cannot determine cache directory: set " + ("CONTA_CACHE or LOCALAPPDATA" if _WINDOWS else "CONTA_CACHE, XDG_CACHE_HOME, or HOME"))
    return Path(config.cache)


def _cache_path(config, sha1):
    return _cache_directory(config) / sha1


def _search_directories(config):
    yield Path(config.cache)
    for search_path in map(Path, config.search_paths):
        yield search_path
        yield search_path / "data"
        try:
            with os.scandir(search_path) as entries:
                names = sorted(entry.name for entry in entries if entry.is_dir())
        except OSError:
            names = []
        for name in names:
            yield search_path / name / "data"


def _lookup(config, session, directory, sha1, target, report, in_memory):
    path = directory / sha1
    if path.exists():
        if _is_lfs_pointer(path):
            report.append(f"{path}: git-lfs pointer, not the blob; run \"git lfs pull\" in its checkout")
        else:
            return _plain_result(path, in_memory)
    compressed = Path(f"{path}.gz")
    if compressed.exists():
        if not session.cached_index_loaded:
            _load_cached_index(config, session)
        entry = _find_entry(session, sha1)
        if not in_memory:
            target.parent.mkdir(parents=True, exist_ok=True)
        result, failure = _decode_gzip(compressed, sha1, entry.sha256 if entry else "", None if in_memory else target)
        if failure is None:
            return result
        report.append(f"{compressed}: {failure}")
    return None


def _acquire_one(config, session, reference, in_memory=False):
    sha1 = _reference_hash(reference)
    target = _cache_path(config, sha1)
    report = []
    for directory in _search_directories(config):
        result = _lookup(config, session, directory, sha1, target, report, in_memory)
        if result is not None:
            return result
    target.parent.mkdir(parents=True, exist_ok=True)
    with _DownloadLock(Path(f"{target}.lock")):
        result = _lookup(config, session, target.parent, sha1, target, [], in_memory)
        if result is not None:
            return result
        if not session.cached_index_loaded:
            _load_cached_index(config, session)
        for shard in config.shards:
            result = _try_configured_shard(config, session, shard, sha1, target, report, in_memory)
            if result is not None:
                return result
        for index in list(session.indexes):
            result = _try_index(config, session, index, sha1, target, report, in_memory)
            if result is not None:
                return result
        while session.next_entry_point < len(config.entry_points):
            result = _visit_entry_point(config, session, sha1, target, report, in_memory)
            if result is not None:
                return result
        raise ContaError(_failure_message(session, sha1, report))


def _wanted(references):
    wanted = set()
    for reference in references:
        try:
            wanted.add(_reference_hash(reference))
        except ContaError:
            pass
    return wanted


def resolve(reference, config=None):
    """Return a plain local path for seeking, mmap, or consumers that require a filename."""
    if config is None:
        config = config_from_environment()
    return _acquire_one(config, _Session(_wanted([reference])), reference)


def load(reference, config=None, *, compressed_cache=None) -> bytes:
    """Return original bytes; prefer gzip storage unless compressed_cache or CONTA_COMPRESSED_CACHE=0 disables it."""
    if config is None:
        config = config_from_environment()
    in_memory = config.compressed_cache if compressed_cache is None else compressed_cache
    result = _acquire_one(config, _Session(_wanted([reference])), reference, in_memory)
    return result if isinstance(result, bytes) else _plain_result(result, True)


def resolve_all(references, config=None):
    """Resolve references in order with one walk over the index entry points; the first failure raises."""
    if config is None:
        config = config_from_environment()
    session = _Session(_wanted(references))
    return [_acquire_one(config, session, reference) for reference in references]


_SEARCH_SCOPES = ("all", "descriptions", "hashes")


def _search(config, query, scope="all"):
    """Index entries matching query as on https://conta.rl.tools, sorted by sha1; the index is refreshed as on a cache miss, or read from the cache when no entry point answers."""
    _cache_directory(config).mkdir(parents=True, exist_ok=True)
    session, report = _Session(set()), []
    _load_cached_index(config, session)
    index = None
    for entry_point in config.entry_points:
        index = _refresh_index(config, session, entry_point, report)
        if index is not None:
            break
    if index is None:
        if not session.indexes:
            raise ContaError("conta: cannot load the index" + "".join(f"\n  {_printable(line)}" for line in report))
        index = session.indexes[0]
        print(f"conta: no entry point answered, searching the cached index {index.source}", file=sys.stderr)
    terms = query.lower().split()
    matches = []
    for entry in _parse_json(index.data)["entries"]:
        if not isinstance(entry, dict) or not _is_hex(entry.get("sha1"), 40) or not _is_hex(entry.get("sha256"), 64):
            continue
        description = _text(entry.get("description")).lower()
        if all((scope != "hashes" and term in description) or (scope != "descriptions" and (term in entry["sha1"] or term in entry["sha256"])) for term in terms):
            matches.append(entry)
    return sorted(matches, key=lambda entry: entry["sha1"])


def _format_size(size):
    if type(size) is not int:
        return "?"
    units, unit, value = ("B", "KiB", "MiB", "GiB", "TiB", "PiB"), 0, size
    while value >= 1024 and unit + 1 < len(units):
        value, unit = value / 1024, unit + 1
    return f"{value:.2f} {units[unit]}" if unit else f"{value} B"


def _raw_size(entry):
    locations = entry.get("shards") if isinstance(entry.get("shards"), list) else []
    size = locations[0].get("size") if locations and isinstance(locations[0], dict) else None
    return size.get("raw") if isinstance(size, dict) else None


_ENVIRONMENT = "environment: CONTA_CACHE (cache directory), CONTA_SEARCH_PATH (extra read-only directories, each also searched in its data/ and */data/ subdirectories, separated by the platform path separator), CONTA_SHARDS (whitespace-separated directories, file://, http(s):// or huggingface:// locations tried before the index, appending /<sha1> unless they contain {sha1}), HF_TOKEN/HF_ENDPOINT (Hugging Face access)"
_USAGE = f"""usage: conta download <sha1|conta:sha1>...
       conta search [--scope {{{",".join(_SEARCH_SCOPES)}}}] <term>...
       conta index {{ingest,scan,build,check}} <index> ...

download  resolve blobs to local paths, downloading them into the cache when needed; prints one path per line
search    search the index as on https://conta.rl.tools; prints sha1, size and description of each match
index     maintain a conta-index checkout

{_ENVIRONMENT}"""


def main(arguments=None):
    arguments = sys.argv[1:] if arguments is None else arguments
    command, options = (arguments[0], arguments[1:]) if arguments else ("", [])
    if command == "index":
        from . import index
        return index.main(options)
    if command == "download":
        parser = argparse.ArgumentParser(prog="conta download", description="Resolve blobs to local paths, downloading them into the cache when needed, and print one path per line.", epilog=_ENVIRONMENT)
        parser.add_argument("references", nargs="+", metavar="sha1|conta:sha1")
        try:
            paths = resolve_all(parser.parse_args(options).references)
        except ContaError as error:
            print(error, file=sys.stderr)
            return 1
        for path in paths:
            print(path)
        return 0
    if command == "search":
        parser = argparse.ArgumentParser(prog="conta search", description="Search the index as on https://conta.rl.tools: list the entries whose description or hash contains every term, ignoring case, sorted by SHA-1, one tab-separated sha1, size and description per line; exit 1 without matches.")
        parser.add_argument("--scope", choices=_SEARCH_SCOPES, default="all", help="what the terms are matched against (default: all)")
        parser.add_argument("terms", nargs="+", metavar="term")
        parsed = parser.parse_args(options)
        try:
            matches = _search(config_from_environment(), " ".join(parsed.terms), parsed.scope)
        except ContaError as error:
            print(error, file=sys.stderr)
            return 1
        for entry in matches:
            description = "".join(character if character.isprintable() else "?" for character in _text(entry.get("description")))
            print(f"{entry['sha1']}\t{_format_size(_raw_size(entry))}\t{description}")
        if not matches:
            print("conta: no matches", file=sys.stderr)
        return 0 if matches else 1
    if command in ("-h", "--help"):
        print(_USAGE)
        return 0
    print(_USAGE, file=sys.stderr)
    if command:
        print(f'conta: unknown command "{_printable(command)}"; blobs are resolved with "conta download <sha1>"', file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
