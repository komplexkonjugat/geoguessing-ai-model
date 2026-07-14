#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SERVICE_DIR="$HOME/.config/systemd/user"
CONFIG_DIR="$HOME/.config/geoguessr-ai"

mkdir -p "$SERVICE_DIR" "$CONFIG_DIR"
install -m 0644 "$PROJECT_DIR/systemd/geoguessr-ai-nordic.service" "$SERVICE_DIR/geoguessr-ai-nordic.service"
if [[ ! -f "$CONFIG_DIR/nordic.env" ]]; then
  install -m 0600 "$PROJECT_DIR/systemd/nordic.env.example" "$CONFIG_DIR/nordic.env"
  echo "Created $CONFIG_DIR/nordic.env. Set MAPILLARY_ACCESS_TOKEN before starting the service." >&2
fi

systemctl --user daemon-reload
echo "To keep the user service running after logout, run once:" >&2
echo "  loginctl enable-linger $USER" >&2
echo "After setting the token, start it with:" >&2
echo "  systemctl --user enable --now geoguessr-ai-nordic.service" >&2
