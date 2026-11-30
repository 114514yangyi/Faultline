#!/usr/bin/env bash
# Install FaultLine and its test dependencies from the project lockfile.
set -euo pipefail

command -v uv >/dev/null || { echo "Install uv and make it available on PATH." >&2; exit 1; }
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
exec uv sync --locked --extra dev
