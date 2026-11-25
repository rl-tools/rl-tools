"""Reuse dependencies from sibling JIT build caches.

Git sources use FETCHCONTENT_SOURCE_DIR overrides, with patch scripts applied explicitly.
URL dependencies reuse archives so CMake verifies URL_HASH before extracting them.
"""
import re
import shutil
import subprocess

from ._workspace import source_root

# FetchContent name -> source directory basename
SEEDED_SOURCES = {
    "OWL": "owl-src",
    "STB": "stb-src",
}


def declared_pin(fetch_name, declaration):
    if not declaration.exists():
        return None
    contents = re.sub(r"#[^\n]*", "", declaration.read_text())
    match = re.search(
        r"FetchContent_Declare\(\s*" + fetch_name + r"\b([^)]*)\)",
        contents, re.IGNORECASE,
    )
    if match is None:
        return None
    pin = re.search(r'\bGIT_TAG\s+"?([0-9a-fA-F]{40})"?(?=\s|$)', match.group(1))
    return pin.group(1).lower() if pin else None


def checkout_head(tree):
    result = subprocess.run(
        ["git", "-C", str(tree), "rev-parse", "HEAD"], capture_output=True, text=True,
    )
    return result.stdout.strip() if result.returncode == 0 else None


def matches_pin(tree, pin):
    return pin is not None and checkout_head(tree) == pin

# cmake -P scripts under <source_root>/cmake/patches, applied to the named FetchContent
# source dir; each script is idempotent and documents its upstream-removal condition.
PATCH_SCRIPTS = {"OWL": ("owl_compile_options.cmake", "OWL_SOURCE_DIR")}


def apply_patch_scripts(seeded):
    for fetch_name, (script_name, root_variable) in PATCH_SCRIPTS.items():
        tree = seeded.get(fetch_name)
        script = source_root() / "cmake" / "patches" / script_name
        if tree is not None and script.exists():
            subprocess.run(
                ["cmake", f"-D{root_variable}={tree}", "-P", str(script)],
                check=True, capture_output=True,
            )


def seed_dependencies(build_dir_name, component_source):
    """Copy FetchContent sources from a populated sibling; returns {FETCH_NAME: path} for
    every seeded (or already present) source directory."""
    from ._workspace import dependencies_root
    dependency_root = dependencies_root()
    target_base = dependency_root / build_dir_name
    donors = sorted(
        candidate for candidate in dependency_root.glob("*")
        if candidate.is_dir() and candidate.name != build_dir_name
    ) if dependency_root.is_dir() else []
    seeded = {}
    for donor in donors:
        for name, pattern in (("assimp", "*.tar.gz"), ("nlohmann_json", "*.tar.xz")):
            for archive in (donor / f"{name}-download").glob(pattern):
                target = target_base / f"{name}-download" / archive.name
                if not target.exists():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(archive, target)
    declarations = {
        "OWL": source_root() / "cmake/optional/optix.cmake",
        "STB": component_source / "CMakeLists.txt",
    }
    for fetch_name, source_name in SEEDED_SOURCES.items():
        pin = declared_pin(fetch_name, declarations[fetch_name])
        target = target_base / source_name
        # an interrupted fetch leaves an empty directory; seeding or keeping it would hand CMake
        # a source tree without sources, so only populated checkouts count
        if target.is_dir() and (not any(target.iterdir()) or not matches_pin(target, pin)):
            for suffix in ("src", "build", "subbuild"):
                shutil.rmtree(target_base / f"{fetch_name.lower()}-{suffix}", ignore_errors=True)
        if not target.exists():
            for donor in donors:
                source = donor / source_name
                if source.is_dir() and any(source.iterdir()) and matches_pin(source, pin):
                    target_base.mkdir(parents=True, exist_ok=True)
                    shutil.copytree(source, target, symlinks=True)
                    break
        if target.is_dir():
            seeded[fetch_name] = target
    apply_patch_scripts(seeded)
    return seeded
