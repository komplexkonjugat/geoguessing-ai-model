#!/usr/bin/env bash
# Install and start the expanded Nordic pipeline as a user service.
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SERVICE_DIR="$HOME/.config/systemd/user"
CONFIG_DIR="$HOME/.config/geoguessr-ai"
ENV_FILE="$CONFIG_DIR/nordic-expansion.env"
SERVICE_NAME="geoguessr-ai-nordic-expansion.service"

if [[ -z "${MAPILLARY_ACCESS_TOKEN:-}" ]]; then
  echo "MAPILLARY_ACCESS_TOKEN is not set in this terminal." >&2
  echo "Export it first, then rerun this installer. The token is never printed." >&2
  exit 1
fi

mkdir -p "$SERVICE_DIR" "$CONFIG_DIR"
install -m 0644 "$PROJECT_DIR/systemd/$SERVICE_NAME" "$SERVICE_DIR/$SERVICE_NAME"

# Persist only the environment needed by systemd after this terminal is gone.
umask 077
printf 'MAPILLARY_ACCESS_TOKEN=%s\n' "$MAPILLARY_ACCESS_TOKEN" > "$ENV_FILE"
chmod 600 "$ENV_FILE"

systemctl --user daemon-reload
loginctl enable-linger "$USER"
systemctl --user enable --now "$SERVICE_NAME"

echo "Started $SERVICE_NAME"
echo "Follow progress with: journalctl --user -fu $SERVICE_NAME"
echo "Check status with:   systemctl --user status $SERVICE_NAME"
