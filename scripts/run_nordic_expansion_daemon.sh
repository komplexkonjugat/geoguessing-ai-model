#!/usr/bin/env bash
# Entrypoint used by the systemd user service. Collection itself is resumable.
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
exec "$PROJECT_DIR/scripts/expand_nordic_training.sh"
