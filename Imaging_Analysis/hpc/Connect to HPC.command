#!/bin/bash
# Authenticate in Terminal; the transfer reuses this local SSH connection.
set -euo pipefail
umask 077
imaging_root=$(cd -- "$(dirname -- "$0")/.." && pwd)
mkdir -p "$imaging_root/.cache"
if [[ -f "$imaging_root/.cache/hpc_control_path" ]]; then
  existing_socket=$(cat "$imaging_root/.cache/hpc_control_path")
  if [[ -S "$existing_socket" ]] && ssh -S "$existing_socket" -O check imperial 2>/dev/null; then
    printf '\nConnected. Reusing the existing authenticated connection.\n'
    exit 0
  fi
fi
socket_directory=$(mktemp -d /tmp/imaging-hpc.XXXXXXXX)
socket_path="$socket_directory/ssh"
printf 'Sign in to Imperial HPC. Your password stays in this Terminal window.\n\n'
if ssh -M -S "$socket_path" -o ControlPersist=12h -o ServerAliveInterval=30 -o ServerAliveCountMax=3 -fN imperial; then
  printf '%s\n' "$socket_path" > "$imaging_root/.cache/hpc_control_path"
  printf '\nConnected. Codex can reuse this connection for up to 12 idle hours, subject to HPC session limits.\n'
else
  rmdir "$socket_directory" 2>/dev/null || true
  printf '\nLogin did not complete. Run this file again to retry.\n' >&2
  exit 1
fi
