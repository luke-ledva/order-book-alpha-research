#!/bin/bash
# Installs or refreshes the recorder runtime in ~/Library/Application Support/obalpha and registers the LaunchAgents.
# Run from the repository:  bash ops/install_recorder.sh
# Re-run after changing src/obalpha, scripts/collect.py or requirements-lock.txt (the running recorders must then be
# restarted: launchctl kickstart -k gui/$(id -u)/com.lukeledva.obalpha.btc_feed_1).
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
APP="$HOME/Library/Application Support/obalpha"
UV="$HOME/.local/bin/uv"
PY312="$HOME/.local/bin/python3.12"
mkdir -p "$APP/scripts" "$APP/src" "$APP/ops" "$APP/data/raw/sessions"
rsync -a --delete "$REPO/src/obalpha/" "$APP/src/obalpha/"
cp "$REPO/scripts/collect.py" "$APP/scripts/collect.py"
cp "$REPO/ops/run_recorder.sh" "$APP/ops/run_recorder.sh"
cp "$REPO/requirements-lock.txt" "$APP/requirements-lock.txt"
chmod +x "$APP/ops/run_recorder.sh"
if [ ! -x "$APP/venv/bin/python" ]; then
  "$UV" venv -q --python "$PY312" "$APP/venv"
fi
"$UV" pip install -q --python "$APP/venv/bin/python" -r "$APP/requirements-lock.txt"
for n in 1 2; do
  PLIST="$HOME/Library/LaunchAgents/com.lukeledva.obalpha.btc_feed_$n.plist"
  cat > "$PLIST" <<PL
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>com.lukeledva.obalpha.btc_feed_$n</string>
  <key>ProgramArguments</key>
  <array>
    <string>/bin/bash</string>
    <string>$APP/ops/run_recorder.sh</string>
    <string>btc_feed_$n</string>
  </array>
  <key>WorkingDirectory</key><string>$APP</string>
  <key>EnvironmentVariables</key>
  <dict>
    <key>PATH</key><string>/usr/bin:/bin:/usr/sbin:/sbin</string>
    <key>PYTHON</key><string>$APP/venv/bin/python</string>
  </dict>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><true/>
  <key>ThrottleInterval</key><integer>30</integer>
  <key>StandardOutPath</key><string>$APP/data/raw/launchd_btc_feed_$n.out.log</string>
  <key>StandardErrorPath</key><string>$APP/data/raw/launchd_btc_feed_$n.err.log</string>
</dict>
</plist>
PL
  plutil -lint "$PLIST" >/dev/null
  launchctl bootout "gui/$(id -u)/com.lukeledva.obalpha.btc_feed_$n" 2>/dev/null || true
  launchctl bootstrap "gui/$(id -u)" "$PLIST"
done
echo "Installed to $APP"
