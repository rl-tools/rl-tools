import functools
import hashlib
import io
import shutil
import tarfile
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

import hyperlux
from hyperlux import _jit as jit
from hyperlux._jit import _build


@pytest.fixture
def archive_server(tmp_path):
    requests = []

    class Handler(SimpleHTTPRequestHandler):
        def do_GET(self):
            requests.append(self.path)
            super().do_GET()

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Handler, directory=str(tmp_path)))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", requests
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


def write_archive(path, value):
    with tarfile.open(path, "w:xz") as archive:
        for name, contents in {"CMakeLists.txt": "", "include/value.txt": value}.items():
            entry = tarfile.TarInfo("json/" + name)
            data = contents.encode()
            entry.size = len(data)
            archive.addfile(entry, io.BytesIO(data))
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize("change_version", [False, True])
def test_json_repin_downloads_instead_of_reusing_stale_sources(tmp_path, monkeypatch, archive_server, change_version):
    url, requests = archive_server
    monkeypatch.setenv("HYPERLUX_CACHE_DIR", str(tmp_path / "cache"))
    root = tmp_path / "rl-tools"
    (root / "include/rl_tools").mkdir(parents=True)
    declaration = root / "cmake/autodetect/tier2-json-hdf5-zlib.cmake"
    declaration.parent.mkdir(parents=True)
    recipe = (jit.source_root() / "cmake/autodetect/tier2-json-hdf5-zlib.cmake").read_text()
    recipe = recipe.replace("https://github.com/nlohmann/json/releases/download/v${RL_TOOLS_JSON_VERSION}/json.tar.xz",
                            url + "/json.tar.xz")
    original_hash = "d6c65aca6b1ed68e7a182f4757257b107ae403032760ed6ef121c9d55e81757d"
    archive = tmp_path / "json.tar.xz"
    first_hash = write_archive(archive, "first")
    declaration.write_text(recipe.replace(original_hash, first_hash))
    monkeypatch.setenv("HYPERLUX_RLTOOLS_ROOT", str(root))
    monkeypatch.delenv("HYPERLUX_OFFLINE", raising=False)
    component_source = tmp_path / "component"
    shutil.copytree(Path(__file__).parent / "toy", component_source)
    with (component_source / "CMakeLists.txt").open("a") as cmake:
        cmake.write('''
include(FetchContent)
macro(rl_tools_fetchcontent_makeavailable_quiet)
    FetchContent_MakeAvailable(${ARGV})
endmacro()
set(CMAKE_DISABLE_FIND_PACKAGE_nlohmann_json ON)
set(RL_TOOLS_DISABLE_HDF5 ON)
set(RL_TOOLS_DISABLE_ZLIB ON)
add_library(rl_tools_full INTERFACE)
include(${RLTOOLS_ROOT}/cmake/autodetect/tier2-json-hdf5-zlib.cmake)
get_target_property(json_include rl_tools_full INTERFACE_INCLUDE_DIRECTORIES)
file(READ ${json_include}/value.txt value)
file(WRITE ${CMAKE_BINARY_DIR}/dependency-value.txt "${value}")
''')
    component = jit.Component(name="toy", variant="cpu", source_dir=str(component_source))
    first = _build.ensure_configured(component)
    assert (first / "dependency-value.txt").read_text() == "first"
    assert len(requests) == 1

    monkeypatch.setattr(hyperlux, "__version__", "test-reuse")
    reused = _build.ensure_configured(component)
    assert reused != first
    assert (reused / "dependency-value.txt").read_text() == "first"
    assert len(requests) == 1

    monkeypatch.setattr(hyperlux, "__version__", "test-offline")
    monkeypatch.setenv("HYPERLUX_OFFLINE", "1")
    offline = _build.ensure_configured(component)
    assert (offline / "dependency-value.txt").read_text() == "first"
    assert len(requests) == 1

    second_hash = write_archive(archive, "second")
    updated = recipe.replace(original_hash, second_hash)
    if change_version:
        updated = updated.replace("3.11.3", "3.11.4")
    declaration.write_text(updated)
    with pytest.raises(jit.BuildError):
        _build.ensure_configured(component)
    assert len(requests) == 1

    monkeypatch.delenv("HYPERLUX_OFFLINE")
    second = _build.ensure_configured(component)
    assert second != offline
    assert (second / "dependency-value.txt").read_text() == "second"
    assert len(requests) == 2
    assert _build.ensure_configured(component) == second
    assert len(requests) == 2
