#!/usr/bin/env bash
# Prints the nextest filterset of the tests that depend on <backend>, as
# MLN_RENDER_BACKEND names it: the render suites, mln-rs's `backend::`
# integration tests, mln-rs-runtime's integration tests except its `actor`
# ones, which draw nothing, and the backend's own crate. CI's backend jobs
# (`mise run ci:test --backend-only`) and target backend jobs (`mise run
# ci:target --backend-only`) run these.
#
# Usage: backend-filter.sh <backend>
set -euo pipefail

case "${1:-}" in
    gl | gl-desktop) package=mln-rs-gl ;;
    vulkan) package=mln-rs-vulkan ;;
    metal) package=mln-rs-mtl ;;
    d3d12) package=mln-rs-d3d12 ;;
    webgpu) package=mln-rs-wgpu ;;
    *)
        echo "error: unknown backend for --backend-only: ${1:-}" >&2
        exit 1
        ;;
esac
echo "package(mln-rs-render-test) | (binary_id(mln-rs::integration) & test(/^backend::/)) | (binary_id(mln-rs-runtime::integration) & not test(/^actor::/)) | package($package) | test(=render_tests)"
