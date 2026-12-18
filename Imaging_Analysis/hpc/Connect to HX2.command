#!/bin/bash
# Authenticate privately in Terminal and reuse the named HX2 SSH connection.
set -euo pipefail
umask 077
imaging_root=$(cd -- "$(dirname -- "$0")/.." && pwd)
mkdir -p "$imaging_root/.cache"
if ! ssh -O check imperial_hx2 2>/dev/null; then
  printf 'Sign in to Imperial HX2. Your password stays in this Terminal window.\n\n'
  ssh -fN imperial_hx2
fi
ssh -G imperial_hx2 2>/dev/null | awk '$1 == "controlpath" {print $2}' > "$imaging_root/.cache/hx2_control_path"
ssh -O check imperial_hx2
printf '\nConnected to HX2. Connection reuse requests 12 idle hours, subject to Imperial session limits.\n'
