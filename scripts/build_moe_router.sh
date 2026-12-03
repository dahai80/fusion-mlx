#!/usr/bin/env bash
# Build the native fused MoE router extension (#1823/#1828) into
# fusion_mlx/custom_kernels/moe_router/. Requires: cmake, Apple clang with
# the Metal toolchain (xcodebuild -downloadComponent MetalToolchain), and
# nanobind + mlx in the target Python env.
#
# Usage: scripts/build_moe_router.sh [python]
set -euo pipefail

PY="${1:-python}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SRC="$ROOT/fusion_mlx/custom_kernels/moe_router/csrc"
BUILD="${MOE_ROUTER_BUILD_DIR:-$ROOT/build/moe_router}"

"$PY" -c "import nanobind" 2>/dev/null || {
    echo "error: nanobind missing in $PY — pip install nanobind" >&2
    exit 1
}
"$PY" -c "import mlx.core" 2>/dev/null || {
    echo "error: mlx missing in $PY" >&2
    exit 1
}

cmake -S "$SRC" -B "$BUILD" \
    -DCMAKE_BUILD_TYPE=Release \
    -DPython_EXECUTABLE="$(command -v "$PY")" \
    -DCMAKE_LIBRARY_OUTPUT_DIRECTORY="$BUILD/lib"
cmake --build "$BUILD" -j "$(sysctl -n hw.ncpu)"

OUT="$ROOT/fusion_mlx/custom_kernels/moe_router"
cp "$BUILD"/lib/_ext*.so "$OUT/"
cp "$BUILD"/lib/fusion_mlx_moe_router.metallib "$OUT/"
cp "$BUILD"/lib/libfusion_mlx_moe_router_ops.dylib "$OUT/"

echo "built into $OUT:"
ls -1 "$OUT" | sed 's/^/  /'

"$PY" - <<'EOF'
import sys
sys.path.insert(0, ".")
from fusion_mlx.custom_kernels import moe_router

if moe_router.is_native_available():
    print("smoke: native fused MoE router OK")
else:
    print(f"smoke FAILED: {moe_router.import_error()}")
    sys.exit(1)
EOF
