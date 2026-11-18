# Shared by the HyperDrone browser bundles (this directory's build.sh, static/hyperdrone/tasks/target_frame/build.sh): sourced with REPO_ROOT, JOBS and the bundle's BUILD_DIR set, it prepares the dependencies and the embedded WGSL device source and defines DEPS_DIR, WEB_FLAGS (compile and link flags) and WEB_INPUTS (the inputs every bundle links).
DEPS_DIR="${RL_TOOLS_WASM_DEPS_DIR:-$REPO_ROOT/.dependencies/wasm}"

export EMCC_CORES="$JOBS" BINARYEN_CORES="$JOBS"
command -v em++ >/dev/null || { echo "em++ not found: source emsdk_env.sh from your Emscripten SDK installation" >&2; exit 1; }
mkdir -p "$DEPS_DIR" "$BUILD_DIR"

WEB_SCRIPT_DIR="$REPO_ROOT/src/rl/environments/hyperdrone/web"
ASSIMP_BUILD="$DEPS_DIR/assimp-archive-build"
ASSIMP_INSTALL="$DEPS_DIR/assimp-install"
emcmake cmake -S "$WEB_SCRIPT_DIR/assimp" -B "$ASSIMP_BUILD" -DCMAKE_BUILD_TYPE=Release \
        -DRLTOOLS_ROOT="$REPO_ROOT" \
        -DFETCHCONTENT_BASE_DIR="$ASSIMP_BUILD/_deps" \
        -DCMAKE_INSTALL_PREFIX="$ASSIMP_INSTALL" \
        -DCMAKE_CXX_FLAGS=-fexceptions -DCMAKE_C_FLAGS=-fexceptions \
        -DBUILD_SHARED_LIBS=OFF \
        -DASSIMP_BUILD_TESTS=OFF \
        -DASSIMP_BUILD_ASSIMP_TOOLS=OFF \
        -DASSIMP_BUILD_USE_CCACHE=OFF \
        -DASSIMP_NO_EXPORT=ON \
        -DASSIMP_BUILD_ALL_IMPORTERS_BY_DEFAULT=OFF \
        -DASSIMP_BUILD_GLTF_IMPORTER=ON \
        -DASSIMP_BUILD_ZLIB=ON \
        -DASSIMP_WARNINGS_AS_ERRORS=OFF
cmake --build "$ASSIMP_BUILD" --target assimp -j "$JOBS"
cmake --install "$ASSIMP_BUILD/_deps/assimp-build"
ASSIMP_ZLIB="$(ls "$ASSIMP_INSTALL"/lib/libzlibstatic*.a 2>/dev/null | head -1 || true)"

STB_DIR="$DEPS_DIR/stb"
STB_REVISION=f1c79c02822848a9bed4315b12c8c8f3761e1296 # same pin as src/hyperlux/CMakeLists.txt
if [ ! -f "$STB_DIR/stb_image.h" ]; then
    git clone https://github.com/nothings/stb.git "$STB_DIR"
    git -C "$STB_DIR" checkout "$STB_REVISION"
fi

JSON_DIR="$DEPS_DIR/json"
JSON_REVISION=a0c1318830519eac027a31edec1a99ce1ae5670e # same pin as cmake/autodetect/tier2-json-hdf5-zlib.cmake
if [ ! -f "$JSON_DIR/include/nlohmann/json.hpp" ]; then
    git clone https://github.com/nlohmann/json.git "$JSON_DIR"
    git -C "$JSON_DIR" checkout "$JSON_REVISION"
fi

cmake -DINPUT_FILE="$REPO_ROOT/src/hyperlux/backends/webgpu/device.wgsl" \
      -DOUTPUT_FILE="$DEPS_DIR/device_wgsl.cpp" \
      -DSYMBOL_NAME=rl_tools_hyperlux_webgpu_device_source \
      -P "$REPO_ROOT/cmake/scripts/embed_text.cmake"

WEB_FLAGS=(
    --std=c++17 -O3 -fexceptions
    -I "$REPO_ROOT/include"
    -I "$BUILD_DIR"
    -I "$STB_DIR"
    -I "$JSON_DIR/include"
    -I "$ASSIMP_INSTALL/include"
    -DRL_TOOLS_ENABLE_HYPERLUX
    -DRL_TOOLS_HYPERLUX_BACKEND_WEBGPU
    --use-port=emdawnwebgpu
    -sASYNCIFY=1
    -sASYNCIFY_STACK_SIZE=131072
    -sSTACK_SIZE=8MB
    -sALLOW_MEMORY_GROWTH=1
    -sINITIAL_MEMORY=512MB
    -sMAXIMUM_MEMORY=4GB
    -sMODULARIZE=1
    -sEXPORT_ES6=1
    -sENVIRONMENT=web
    -sEXPORTED_RUNTIME_METHODS=ccall,FS,HEAPU8
)
WEB_INPUTS=(
    "$DEPS_DIR/device_wgsl.cpp"
    "$ASSIMP_INSTALL/lib/libassimp.a"
    ${ASSIMP_ZLIB:+"$ASSIMP_ZLIB"}
)
