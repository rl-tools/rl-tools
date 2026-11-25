import pytest

from hyperlux._jit import _patches, _workspace


@pytest.mark.parametrize("cached_sources", [False, True])
def test_assimp_reuses_archive_without_source_override(tmp_path, monkeypatch, cached_sources):
    monkeypatch.setattr(_workspace, "dependencies_root", lambda: tmp_path)
    donor = tmp_path / "render-generic"
    (donor / "assimp-download").mkdir(parents=True)
    (donor / "assimp-src").mkdir()
    (donor / "assimp-src/CMakeLists.txt").write_text("unverified source")
    archive_name = "assimp-v6.0.4.tar.gz"
    (donor / "assimp-download" / archive_name).write_bytes(b"archive for CMake to verify")
    target = tmp_path / "environment-generic"
    if cached_sources:
        (target / "assimp-src").mkdir(parents=True)
    seeded = _patches.seed_dependencies(target.name, tmp_path)
    assert "ASSIMP" not in seeded
    assert (target / "assimp-download" / archive_name).read_bytes() == b"archive for CMake to verify"
    assert not (target / "assimp-src/CMakeLists.txt").exists()


def test_existing_archive_is_preserved(tmp_path, monkeypatch):
    monkeypatch.setattr(_workspace, "dependencies_root", lambda: tmp_path)
    archive_name = "assimp-v6.0.4.tar.gz"
    for component, contents in [("render-generic", b"donor"), ("environment-generic", b"cached")]:
        directory = tmp_path / component / "assimp-download"
        directory.mkdir(parents=True)
        (directory / archive_name).write_bytes(contents)
    _patches.seed_dependencies("environment-generic", tmp_path)
    assert (tmp_path / "environment-generic/assimp-download" / archive_name).read_bytes() == b"cached"


def test_owl_commit_pin(tmp_path, monkeypatch):
    declaration = tmp_path / "cmake/optional/optix.cmake"
    declaration.parent.mkdir(parents=True)
    pin = "a" * 40
    declaration.write_text(f"FetchContent_Declare(OWL\n GIT_TAG {pin}\n)")
    monkeypatch.setattr(_patches, "source_root", lambda: tmp_path)
    assert _patches.declared_pin("OWL", declaration) == pin
    monkeypatch.setattr(_patches, "checkout_head", lambda tree: pin)
    assert _patches.matches_pin(tmp_path, pin)
    assert not _patches.matches_pin(tmp_path, "b" * 40)


@pytest.mark.parametrize("fetch_name", ["OWL", "STB"])
@pytest.mark.parametrize("cached_pin", ["a" * 40, "b" * 40, None])
def test_git_sources_require_matching_pin(tmp_path, monkeypatch, fetch_name, cached_pin):
    monkeypatch.setattr(_workspace, "dependencies_root", lambda: tmp_path / "dependencies")
    monkeypatch.setattr(_patches, "source_root", lambda: tmp_path)
    component = tmp_path / "component"
    declaration = (tmp_path / "cmake/optional/optix.cmake" if fetch_name == "OWL"
                   else component / "CMakeLists.txt")
    declaration.parent.mkdir(parents=True)
    declaration.write_text(f'FetchContent_Declare({fetch_name} GIT_TAG {"a" * 40})')
    for name in ("donor", "target"):
        tree = tmp_path / "dependencies" / name / f"{fetch_name.lower()}-src"
        tree.mkdir(parents=True)
        (tree / "source").write_text("cached dependency")
    monkeypatch.setattr(_patches, "checkout_head", lambda tree: cached_pin)
    seeded = _patches.seed_dependencies("target", component)
    assert (fetch_name in seeded) == (cached_pin == "a" * 40)
    assert tree.exists() == (cached_pin == "a" * 40)


@pytest.mark.parametrize("declaration", [
    "", "FetchContent_Declare(STB GIT_TAG main)",
    "FetchContent_Declare(STB GIT_TAG aaaaaaa)",
    f"FetchContent_Declare(STB)\nFetchContent_Declare(other GIT_TAG {'a' * 40})",
    f"# FetchContent_Declare(STB GIT_TAG {'a' * 40})",
])
def test_unverifiable_pins_do_not_reuse_sources(tmp_path, declaration):
    path = tmp_path / "CMakeLists.txt"
    path.write_text(declaration)
    assert _patches.declared_pin("STB", path) is None
    assert not _patches.matches_pin(tmp_path, None)


def test_stb_pin_comes_from_the_component(tmp_path, monkeypatch):
    monkeypatch.setattr(_workspace, "dependencies_root", lambda: tmp_path / "dependencies")
    monkeypatch.setattr(_patches, "source_root", lambda: tmp_path)
    donor = tmp_path / "dependencies/donor/stb-src"
    donor.mkdir(parents=True)
    (donor / "source").write_text("cached dependency")
    monkeypatch.setattr(_patches, "checkout_head", lambda tree: "a" * 40)
    for component_name, pin in (("renderer", "a" * 40), ("environment", "b" * 40)):
        component = tmp_path / component_name
        component.mkdir()
        (component / "CMakeLists.txt").write_text(f"FetchContent_Declare(STB GIT_TAG {pin})")
        seeded = _patches.seed_dependencies(component_name, component)
        assert ("STB" in seeded) == (component_name == "renderer")
