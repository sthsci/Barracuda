#!/bin/bash
set -euo pipefail
imaging_root=$(cd -- "$(dirname -- "$0")" && pwd)
cd -- "$imaging_root"
if [[ -x "$imaging_root/.venv/bin/python" ]]; then
  viewer_python="$imaging_root/.venv/bin/python"
elif [[ -x "$imaging_root/.venv-sam/bin/python" ]]; then
  viewer_python="$imaging_root/.venv-sam/bin/python"
else
  echo 'Use the setup instructions in README.md to install the local viewer environment.' >&2
  exit 1
fi
if [[ $# -gt 0 ]]; then
  exec "$viewer_python" "$imaging_root/mask_review.py" --open --run "$1"
else
  exec "$viewer_python" "$imaging_root/mask_review.py" --open
fi
