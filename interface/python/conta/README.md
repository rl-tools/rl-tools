## Conta: Content Addressed Blob Storage

Use `load()` when you want the blob's bytes in memory. It keeps downloaded gzip copies compressed in the cache by default, saving disk space. Use `resolve()` when a library needs a filename, or for seeking, mmap, and blobs too large to load into memory.

```python
import conta

data = conta.load(reference)                          # bytes
path = conta.resolve(reference)                       # pathlib.Path, plain file
data = conta.load(reference, compressed_cache=False)  # bytes, keep a plain cache
```

`reference` is a SHA-1 or a manifest reference accepted by the existing path API. `resolve_all(references)` returns plain filesystem paths, as does the command line:

```bash
conta download <sha1|conta:sha1>...   # one local path per line
conta search procthor train           # same matching as https://conta.rl.tools
conta index {ingest,scan,build,check} # maintain a conta-index checkout, see below
```

`conta search` lists the index entries whose description or hash contains every term, ignoring case, sorted by SHA-1, one tab-separated `sha1`, size and description per line, and exits 1 without matches; `--scope descriptions` or `--scope hashes` narrows the fields. It refreshes the index as a cache miss does and searches the cached index when no entry point answers. The C++ client's `conta` executable implements `download` only.

Both APIs share the same cache directory: `<sha1>` contains the original bytes and `<sha1>.gz` contains gzip bytes. Existing plain files take precedence. When only gzip is cached, `load()` decodes directly into memory; `resolve()` and `load(..., compressed_cache=False)` materialize a verified plain file for subsequent calls. Existing alternate copies are preserved. A cold gzip download retains only the requested cache representation; raw-only sources remain raw, with no local recompression or automatic cache migration.

Threads, processes and hosts sharing a cache download each blob once: on a cache and search-path miss the client exclusively creates `<sha1>.lock` containing its token, refreshes the lock's mtime every 5 s, rechecks the cache, downloads and removes the lock only while it still holds its token. A client finding the lock polls every second, uses the copy published by the holder after the lock disappears, otherwise retries the download under its own lock, and deletes a lock whose mtime is more than 30 s old, so a killed holder blocks others for at most 30 s. Publication stays atomic, so hosts whose clocks disagree by more than that only risk a duplicate download.

To avoid repeated decompression while keeping the memory API, set `CONTA_COMPRESSED_CACHE=0` (default: `1`), or set `Config.compressed_cache=False`. Python's `compressed_cache` keyword overrides the supplied config. Without an explicit config, both APIs use `config_from_environment()`; an explicit config takes precedence over environment settings. The setting changes `load()`'s cache policy, never its returned bytes, and does not change `resolve()`.

```python
config = conta.config_from_environment()
config.compressed_cache = False
data = conta.load(reference, config)
```

`CONTA_CACHE` selects the cache directory. `CONTA_SEARCH_PATH` adds read-only cache directories, separated by `:` on Unix or `;` on Windows; empty entries are ignored. Conta searches the normal cache first, then these directories in order, then the index. Each entry `<dir>` is searched as `<dir>`, then `<dir>/data`, then `<dir>/<name>/data` for each subdirectory `<name>` in byte order, so an entry can be a blob directory, a shard checkout or a directory of shard checkouts; each searched directory holds `<sha1>` or `<sha1>.gz` files. Within each directory, plain files take precedence over gzip. Plain files are used in place; gzip files are decoded into memory by `load()` or expanded into the normal cache by `resolve()`. Downloads still go to the normal cache. Explicit Python/C++ configs use `Config.search_paths`.

```bash
export CONTA_SEARCH_PATH="/datasets/conta-shards:/datasets/private-checkout"
```

`CONTA_SHARDS` adds shards without an index: whitespace-separated directories or `file://`, `http://`, `https://` or `huggingface://` URLs, whose scheme selects the shard type (`file`, `http` or `huggingface`); any other scheme, recognized as two or more characters before a colon (such as `magnet:`), is reported as unsupported. An entry containing `{sha1}` or `{sha256}` is a template in the `shards.json` url syntax; any other entry is a base to which `/{sha1}` is appended. `huggingface://[datasets/|spaces/]<owner>/<repository>[@<revision>]/<path>` stands for `<HF_ENDPOINT>/[datasets/|spaces/]<owner>/<repository>/resolve/<revision>/<path>` with revision `main` by default, so `huggingface://datasets/conta-shards/procthor/data` names the `procthor` shard. Unlike index shards, they list no entries: after a miss in the cache and search paths, conta tries each in order before the index, first `<url>.gz` and then the raw URL, and copies the first verified blob into the cache under the download lock, retaining representations as downloads do. Copies are verified against the SHA-1 and, when the cached index lists the blob, its SHA-256; `{sha256}` templates are skipped without such an entry. `file://` URLs are read directly and not percent-decoded. Explicit configs use `Config.shards`.

```bash
export CONTA_SHARDS="/mnt/sshfs/conta/data huggingface://datasets/conta-shards/viobench-private/data"
```

Requests of `huggingface` shards, configured or indexed, to URLs under `HF_ENDPOINT` (default `https://huggingface.co`) carry the token huggingface_hub uses: `HF_TOKEN`, else the file at `HF_TOKEN_PATH`, else `$HF_HOME/token` (default `~/.cache/huggingface/token`), so `hf auth login` suffices for private repositories. The token follows redirects within its host only, never to the storage hosts Hugging Face redirects downloads to; the C++ client hands it to curl in a private temporary file rather than on the command line. Explicit configs use `Config.huggingface_endpoint` and `Config.huggingface_token`.

Downloads and gzip decoding are verified as the index contract below requires; Python uses its standard-library gzip decoder.

### C++

```cpp
#include <conta/conta.h>
#include <stdexcept>

std::vector<std::uint8_t> data;
std::string path, error;
if(!conta::load(sha1, data, error)) {
    throw std::runtime_error(error);
}
if(!conta::resolve(sha1, path, error)) {
    throw std::runtime_error(error);
}

auto config = conta::config_from_environment();
config.compressed_cache = false;
if(!conta::load(config, sha1, data, error)) {
    throw std::runtime_error(error);
}
```

The C++ API uses SHA-1 strings and returns success as `bool`, with diagnostics in `error`. RLtools enables gzip through its existing optional zlib dependency. Standalone header consumers can define `CONTA_ENABLE_ZLIB` and link zlib; without it, online lookups use raw copies, and a gzip-only search path entry reports that decoding requires zlib.

### Index contract (format 1)

Clients hardcode the entry points of the format they implement, tried in order:

1. `https://conta.rl.tools/version/1/meta.json`
2. `https://raw.githubusercontent.com/rl-tools/conta-index/main/version/1/meta.json`

Blobs are immutable and verified by hash, so the index is trusted for availability only. A usable cached blob never touches the network; the cache rules above are part of the contract. On a blob-cache miss the client consults its cached index. A lookup matches an entry by `sha1` or `sha256`; for example, one blob might have these locations:

```json
{
  "shards": [
    {"id": "primary", "size": {"raw": 1048576, "gz": 210000}},
    {"id": "mirror", "size": {"raw": 1048576}}
  ]
}
```

For each location in order, look up its `id` in the top-level shard table and substitute the entry's digest into that shard's `url`. The keys in `size` advertise available formats; their order does not express a preference or a sequence of compression layers. Clients select supported extensions in their own preference order and ignore unknown extensions. Test key presence, not whether its size is truthy: zero bytes is valid. Every location includes `raw`; if there are no supported compressed formats, try raw directly. We own the extension namespace: `gz` means gzip, and future tokens will define their decoding algorithms without changing the index schema.

`raw` uses the URL unchanged. Each other key is the literal file extension without the dot. Append `"." + extension` to the URL's path, preserving any query string or fragment: `https://host/data/<sha1>?download=1` becomes `https://host/data/<sha1>.gz?download=1` for `gz`. The decoding algorithm is implicit in our namespace; the index needs no separate algorithm or suffix mapping, compressed URL template, or preliminary `HEAD` request to obtain sizes.

Hash the original bytes while streaming decompression or the raw response. Verify the requested digest and the entry's SHA-1 and SHA-256 before returning decoded bytes or atomically publishing a cache file. For a cold gzip download, `load()` retains the verified gzip file and returns the bytes from the same decoding pass; path access or a disabled compressed cache retains only the plain file. A failed download, decompression, or hash check discards operation-owned temporary files and returns no partial data. Try another supported advertised format after a compressed download fails, then raw at the same shard, then proceed to the next shard after a raw failure. The example above tries `primary/<sha1>.gz`, `primary/<sha1>`, then `mirror/<sha1>`.

If the hash is absent or every location fails, refresh once: fetch `meta.json`, and only when `index.sha256` differs from the cached index fetch `index.location` (relative to `meta.json`), verify its SHA-256 (a CDN can briefly serve `meta.json` and the index from different commits; on mismatch retry or try the next entry point), replace the index cache and retry the lookup. Report failure if that retry also fails.

### Maintaining the index

`conta index {ingest,scan,build,check} <index>` maintains the checkout `<index>` of [conta-index](https://github.com/rl-tools/conta-index), the repository the entry points serve:

- `version/<n>/` — one directory per contract version. Version 1 has no released consumers yet and can change in place. Once released, every version stays published and keeps being generated from the shared shard files for as long as the store exists, so a client hardcodes its version; extensions then go into a new version. `conta index` has one generator per version and refuses a version directory it has no generator for.
- `version/<n>/meta.json` — hand-written except `index.sha256`: `format` (equal to `<n>`), `index` (`location`, and `sha256` of the generated index written by `build`).
- `version/<n>/shards.json` — hand-written shard table, id → `{type, url, repo}` in order of preference. `type` selects the protocol: `file` (`file://` urls, read directly), `http` (`http://` or `https://`) or `huggingface` (`https://` resolve urls, fetched with the Hugging Face token). `url` is a template with `{sha1}` or `{sha256}` in a scheme of that type, so a changed download location is an edit here and no client update. Clients skip a shard whose type they do not implement or whose url does not match it, so a protocol that needs more than a url template (Git LFS, Xet, BitTorrent) can become a new type with its own fields without breaking released clients. Such a type keeps its location out of `url`: earlier clients, including Python conta before 0.0.10, ignore `type` and would fetch any `url`, failing only at the hash check. `conta index` accepts only the types the clients implement. `repo` is informational.
- `shards/<id>.json` — source of truth per shard, shared by all versions: entries `{sha1, sha256, description, size}`, sorted by description with numbers compared by value (`Train-2` before `Train-10`), one per line; `scan` restores the order. `size` maps available formats to byte counts, for example `{"raw": 1048576, "gz": 210000}`. Run `conta index scan <index> <id> <checkout>` to verify and measure every `data/<sha1>`, verify any `data/<sha1>.gz` decompresses to the same SHA-1 and SHA-256, record its compressed byte count as `size.gz`, take descriptions from the checkout's optional `metadata.json`, and rebuild. Scanning discovers companions; it does not create them. Currently it verifies raw and gzip copies; size metadata for other extensions already in a record is preserved, but their files require tooling that understands those formats to verify them.
- `version/<n>/generated/index.json` — written by `conta index build`, never edited: the shard table plus `entries` `{sha1, sha256, shards, description}` merged across shards. Each entry's `shards` is an ordered list of `{id, size}` locations, with each location's own format availability and byte counts. Committed so the raw GitHub URL serves it; `conta index check` fails when it or `index.sha256` does not match the sources. `build` and `check` validate stored source metadata without reading shard blob files.

Every `size` map requires `raw`; its value is the original file's size in bytes. Other keys are file extensions without a leading dot (non-empty lowercase alphanumeric tokens), and their values are the sizes of those files on the host. Use `gz` for gzip. Every value must be a non-negative integer; `0` is a valid size for an empty raw file. A missing extension means that format is unavailable. Raw sizes must agree across all shard copies of the same blob; compressed sizes can differ between shards.

A shard stores raw blobs named by their SHA-1 in `data/`, optionally accompanied by `<sha1>.gz`, so `CONTA_SEARCH_PATH=<checkout>`, or a directory of checkouts, serves shards locally. Both digests always identify the original, uncompressed bytes. Never delete or rewrite a raw blob or an advertised compressed companion; the index is append-only, so a newer index never has fewer entries or advertised copies. For raw and gzip copies, `scan` rejects corrupt files, orphan gzip companions, missing previously indexed copies, and changes to recorded byte counts.

Shard entries may also have `first_indexed_at`, the UTC time when that blob was first registered through that shard in the index repository, in `YYYY-MM-DDTHH:MM:SSZ` format (for example, `2026-10-10T18:42:00Z`). `scan` and `ingest` set it once for new shard entries. Rescanning, changing descriptions, and adding compressed copies preserve existing timestamps; older entries without a known date stay undated. This records registration there, not when the blob was produced or published.

Generated entries use the same `first_indexed_at` field for the earliest date across all copies of the blob in the shared `shards/*.json` sources, including shards outside that version's shard table. If any copy has an unknown date, `first_indexed_at` is omitted. `build` and `check` only read and aggregate stored dates; neither assigns the current time.

To ingest files into a new shard `<name>`, add `<name>` to `version/1/shards.json` with the url template under which `<checkout>/data` will be hosted, then run:

```
conta index ingest <index> <name> <checkout> <files>
```

It copies each file to `<checkout>/data/<sha1>` and creates `<checkout>/data/<sha1>.gz` by default. Compression streams at gzip level 9 with no embedded filename or timestamp. New files are verified and published atomically; existing copies are verified and never overwritten. It appends the file's path as given (just the file name for an absolute path) as its description to `<checkout>/metadata.json`, records the raw and gzip byte counts in `shards/<name>.json`, and rebuilds the index. A blob already described in `metadata.json` keeps its description. Re-ingesting it creates a missing gzip companion, so the same command can backfill previously ingested files.

To ingest raw copies only, use `conta index ingest --no-gzip <index> <name> <checkout> <files>`. This still verifies and advertises any existing gzip companions. Files that have not been backfilled remain raw-only; there is no shard-wide assumption that gzip is available.

Upload `<checkout>/data` and `<checkout>/metadata.json` to the host before pushing the index. Serve `.gz` companions as gzip files (for example, `Content-Type: application/gzip`), without `Content-Encoding: gzip`; clients explicitly decompress them.
