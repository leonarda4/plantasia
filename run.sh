#!/bin/sh
set -eu
cd "$(dirname "$0")"
# Prefer this project's environment; reuse the sibling project if already set up.
for candidate in "${PLANT_PYTHON:-}" .venv/bin/python ../Unfortunately/.venv-holistic/bin/python python3.11 python3; do
    [ -n "$candidate" ] || continue
    if "$candidate" -c 'import importlib.util, sys; sys.exit(not all(importlib.util.find_spec(m) for m in ("cv2", "numpy", "mediapipe", "sounddevice", "PIL")))' 2>/dev/null; then
        exec "$candidate" app.py "$@"
    fi
done
echo "Install dependencies using README.md, or set PLANT_PYTHON to a configured Python interpreter." >&2
exit 1
