# shellcheck shell=bash
# Sourced by the browser builds' tasks (web:build, c-web:build and web:size),
# so that each module is built one way, and the module web:size measures is
# the one the release build ships.
#
# `web_build <checkout> <target dir> <profile> <build> [cargo flag]...` builds
# one of the browser builds for wasm32-unknown-unknown with cargo:
#
# - c-webgpu or c-gl: the C library's browser package for that backend;
# - c-shaper-webgpu or c-shaper-gl: the font-face shaper (ffi/web-shaper) for
#   the C library's package, built separately so its `font-face-shaper` feature
#   does not unify into the main module;
# - demo: the browser demo (examples/web) with WebGPU;
# - demo-webgl: the browser demo with WebGL2, for browsers without WebGPU;
# - demo-shaper: the demo's shared font-face shaper.
#
# All browser builds enable wasm's 128-bit SIMD (`simd128`): `OffscreenCanvas`
# already requires Safari 16.4+, Chromium, or Firefox, all of which support
# `simd128`, shrinking the modules and offsetting `HOT_CRATES`'s size cost.
# Release builds optimize std for size, strip caller location metadata
# (`-Z location-detail=none`), parallelize rustc's frontend
# (`--jobs-frontend=4`), mark large mostly-unused dependencies with
# `-Z profile-hint-mostly-unused` so rustc skips compiling uncalled functions,
# and use opt-level "s" except for the leaf crates whose hot loops decode,
# decompress and triangulate tiles (`HOT_CRATES`), which take opt-level 3, and
# each build's cold glue crates (`cold_crates`), which take opt-level "z".
# Release map builds also enable MIR move elimination
# (`-Z mir-move-elimination=yes`) to avoid redundant stack copies; shapers
# leave it off because shrinking helpers pushes `skrifa` and `read-fonts`
# routines past LLVM's inlining threshold. The
# C library's release builds (`c-webgpu`, `c-gl`) and shapers also use
# immediate-abort panics (`-C panic=immediate-abort`) and strip derived
# `Debug` formatting (`-Z fmt-debug=none`), while the browser demo keeps panic
# messages and debug formatting.
#
# `web_bind <target dir> <profile> <crate> <out dir> [flag]...` makes
# wasm-bindgen's output for a crate's module into the out directory. In a
# release build it then shrinks the module with wasm-opt -Oz, which inlines a
# function with one caller only when it is small. Its default, at any size,
# made the module bigger after brotli and slower to start. wasm-opt also sorts
# the functions by name, which puts the instances of a generic function and
# the functions of a type or module side by side, where a compressor finds
# what they share. The flags go to wasm-opt: `--strip-debug` to ship, or `-g`
# to keep the function names.

# Leaf crates whose inner loops decompress, decode, and triangulate tile
# geometry; small enough for opt-level 3 while larger engine crates stay at
# opt-level "s".
HOT_CRATES=(earcut fast-mvt zlib-rs)

web_build() {
    local checkout="$1" target="$2" profile="$3" build="$4"
    local packages cargo=(cargo) config=() crate immediate_abort=false mir_move_elimination=false
    # Crates of which browser builds call only a small fraction; scoped per
    # build to the packages present in its dependency graph.
    local hint_unused=(web-sys js-sys)
    # Non-rendering glue crates scoped to each build's dependency graph.
    local cold_crates=()
    shift 4
    case "$build" in
        c-webgpu)
            packages=(-p mln-rs-c --no-default-features --features "mln-rs-c/webgpu,mln-rs-c/mvt,mln-rs-c/pmtiles,mln-rs-c/spatial-expressions,mln-rs-c/locale,mln-rs-c/mlt,mln-rs-c/layers,mln-rs-c/video,mln-rs-c/plugins")
            hint_unused+=(hotpath)
            immediate_abort=true
            mir_move_elimination=true
            cold_crates=(mln-rs-c mln-rs-runtime mln-rs-plugin-abi)
            ;;
        c-gl)
            packages=(-p mln-rs-c --no-default-features --features "mln-rs-c/gl,mln-rs-c/mvt,mln-rs-c/pmtiles,mln-rs-c/spatial-expressions,mln-rs-c/locale,mln-rs-c/mlt,mln-rs-c/layers,mln-rs-c/video,mln-rs-c/plugins")
            hint_unused+=(hotpath)
            immediate_abort=true
            mir_move_elimination=true
            cold_crates=(mln-rs-c mln-rs-runtime mln-rs-plugin-abi)
            ;;
        c-shaper-webgpu | c-shaper-gl)
            packages=(-p mln-rs-web-shaper)
            immediate_abort=true
            ;;
        demo)
            packages=(-p mln-rs-web)
            hint_unused+=(hotpath naga object)
            mir_move_elimination=true
            cold_crates=(mln-rs-web mln-rs-example-common)
            ;;
        demo-webgl)
            packages=(-p mln-rs-web --no-default-features --features webgl)
            hint_unused+=(hotpath naga object)
            mir_move_elimination=true
            cold_crates=(mln-rs-web mln-rs-example-common)
            ;;
        demo-shaper)
            packages=(-p mln-rs-web-shaper)
            immediate_abort=true
            ;;
        *)
            echo "error: unknown browser build $build" >&2
            return 1
            ;;
    esac
    # With --target, RUSTFLAGS reach only the wasm32 code, not build scripts
    # and proc macros.
    local -x RUSTFLAGS="${RUSTFLAGS:+$RUSTFLAGS }-C target-feature=+simd128"
    if [[ "$profile" == release ]]; then
        # Fail before the build, not after it.
        command -v wasm-opt > /dev/null ||
            { echo "error: wasm-opt not found: put binaryen's wasm-opt on the PATH (examples/web/README.md)" >&2; return 1; }
        # Only nightly can rebuild std with its smaller implementations.
        cargo+=("+$MLN_NIGHTLY")
        config+=("-Zbuild-std=std,panic_abort" -Zbuild-std-features=optimize_for_size -Zprofile-hint-mostly-unused)
        local -x CARGO_PROFILE_RELEASE_OPT_LEVEL=s
        for crate in "${HOT_CRATES[@]}"; do
            config+=(--config "profile.release.package.\"$crate\".opt-level=3")
        done
        for crate in ${cold_crates[@]+"${cold_crates[@]}"}; do
            config+=(--config "profile.release.package.\"$crate\".opt-level=\"z\"")
        done
        for crate in "${hint_unused[@]}"; do
            config+=(--config "profile.release.package.\"$crate\".hint-mostly-unused=true")
        done
        RUSTFLAGS="${RUSTFLAGS} -Z location-detail=none -Z unstable-options --jobs-frontend=4"
        if [[ "$mir_move_elimination" == true ]]; then
            RUSTFLAGS="${RUSTFLAGS} -Z mir-move-elimination=yes"
        fi
        if [[ "$immediate_abort" == true ]]; then
            RUSTFLAGS="${RUSTFLAGS} -C panic=immediate-abort -Z fmt-debug=none"
        fi
    fi
    "${cargo[@]}" build --profile "$profile" --target wasm32-unknown-unknown "${packages[@]}" ${config[@]+"${config[@]}"} "$@" \
        --manifest-path "$checkout/Cargo.toml" --target-dir "$target"
}

# Release wasm-opt flags shared by every browser module (`web_bind`).
#
# `--skip-pass=merge-similar-functions` avoids a WebKit JavaScriptCore ARM64
# Wasm JIT bug: `merge-similar-functions` merges monomorphized `dyn Any`
# downcasts (such as `mln_wire::part_mut::<Table<K>>` and `Any::downcast_ref`)
# into helpers that take the 128-bit `TypeId` as a `v128` parameter live across
# `call_indirect`, and JSC zeroes the upper 64 bits of that `v128` parameter
# after tier-up, causing `TypeId` checks to fail silently.
WEB_OPT_FLAGS=(
    -Oz
    --converge
    --one-caller-inline-max-function-size=20
    --skip-pass=merge-similar-functions
    --zero-filled-memory
    --low-memory-unused
    --reorder-functions-by-name
    --strip-producers
)

web_opt() {
    local input="$1" output="$2"
    shift 2
    wasm-opt "${WEB_OPT_FLAGS[@]}" "$@" "$input" -o "$output"
}

web_bind() {
    local target="$1" profile="$2" crate="$3" out="$4"
    shift 4
    local dir
    dir=$([[ "$profile" == dev ]] && echo debug || echo "$profile")
    wasm-bindgen --target web --out-dir "$out" "$target/wasm32-unknown-unknown/$dir/$crate.wasm"
    if [[ "$profile" == release ]]; then
        if [[ -n "${MLN_WASM_KEEP_NAMES_DIR:-}" ]]; then
            local opt_flags=() stripped=false flag
            for flag in "$@"; do
                if [[ "$flag" == --strip-debug ]]; then
                    opt_flags+=(-g)
                    stripped=true
                else
                    opt_flags+=("$flag")
                fi
            done
            # Keep target_features on pass 1 so pass 2 reads only the module's
            # actual features (avoiding --all-features, which enables
            # experimental encodings such as compact-imports).
            web_opt "$out/${crate}_bg.wasm" "$out/${crate}_bg.wasm" "${opt_flags[@]}"
            mkdir -p "$MLN_WASM_KEEP_NAMES_DIR"
            local named="${crate}_bg.wasm"
            case "$out" in
                */webgl) named="${crate}_webgl_bg.wasm" ;;
                */gl) named="${crate}_gl_bg.wasm" ;;
            esac
            wasm-opt --strip-target-features -g "$out/${crate}_bg.wasm" -o "$MLN_WASM_KEEP_NAMES_DIR/$named"
            if [[ "$stripped" == true ]]; then
                wasm-opt --strip-target-features --strip-debug "$out/${crate}_bg.wasm" -o "$out/${crate}_bg.wasm"
            else
                wasm-opt --strip-target-features -g "$out/${crate}_bg.wasm" -o "$out/${crate}_bg.wasm"
            fi
        else
            web_opt "$out/${crate}_bg.wasm" "$out/${crate}_bg.wasm" --strip-target-features "$@"
        fi
    fi
}
