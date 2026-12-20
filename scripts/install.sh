#!/usr/bin/env bash
# Build locally without changing system packages or starting the server.
set -euo pipefail
cd "$(dirname "$0")/.."
usage() {
    echo "Usage: scripts/install.sh [--vision] [--converter]" >&2
    exit 2
}
vision=0
converter=0
for option in "$@"; do
    case "$option" in
        --vision) vision=1 ;;
        --converter) converter=1 ;;
        *) usage ;;
    esac
done
export SDK="${SDK:-/opt/rocm}"
for tool in make clang++ python3; do command -v "$tool" >/dev/null || { echo "Missing $tool" >&2; exit 1; }; done
[[ -x "$SDK/lib/llvm/bin/clang++" ]] || { echo "Set SDK to the ROCm SDK directory" >&2; exit 1; }
python3 -c 'import sys; sys.exit("Use Python 3.11 or newer") if sys.version_info < (3,11) else None'
if (( converter )); then
    for tool in clang cmake ninja git tar; do command -v "$tool" >/dev/null || { echo "Missing $tool" >&2; exit 1; }; done
fi
mkdir -p build/cache
export TMPDIR="$PWD/build" PIP_CACHE_DIR="$PWD/build/pip-cache"
venv="$PWD/build/venv"
if [[ ! -x "$venv/bin/python" ]]; then
    if python3 -c 'import ensurepip' 2>/dev/null; then
        python3 -m venv "$venv"
    else
        python3 -m venv --without-pip "$venv"
    fi
fi
deps=(-r requirements.txt Jinja2==3.1.6)
if (( vision )); then deps+=(-r requirements-vision.txt Pillow==13.0.0); fi
if (( vision || converter )); then deps+=(numpy==2.2.6); fi
if "$venv/bin/python" -I -m pip --version >/dev/null 2>&1; then
    "$venv/bin/python" -I -m pip install "${deps[@]}"
else
    # Some distributions supply system pip separately from ensurepip.
    python3 -m pip --python "$venv/bin/python" install "${deps[@]}"
fi
unset PYTHONPATH
make -j1 SDK="$SDK" all build/bin/check_models
"$venv/bin/python" tests/check_package.py
if (( converter )); then
    "$venv/bin/python" tools/conversion/build.py build/conversion --jobs "${JOBS:-4}"
fi
echo "Build complete. Activate with source build/venv/bin/activate"
