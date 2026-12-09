#!/usr/bin/env bash
# Compatibility launcher: all execution uses the v3.1 protocol.
exec bash "$(dirname -- "${BASH_SOURCE[0]}")/run_formal_v3.sh" "$@"
