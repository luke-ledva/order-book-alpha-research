#!/bin/bash
# Supervised Kraken BTC/USD recorder. Started by launchd (see the plist files in ops/); runs until stopped.
# Usage: run_recorder.sh <session-name>
#
# launchd agents cannot read scripts in ~/Documents (macOS privacy rules), so ops/install_recorder.sh copies this
# script, the collector and the library into ~/Library/Application Support/obalpha, where the recorder runs and
# writes its data. PYTHON must point to the pinned interpreter there.
# - The collector runs in the background so this wrapper can forward SIGTERM to it (launchd stop or kill).
# - caffeinate -i keeps the Mac from idle-sleeping while the collector runs; it exits when the collector exits.
# - If the collector exits (crash or stop), launchd restarts this wrapper (KeepAlive in the plist).
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
NAME="${1:?session name required}"
PY="${PYTHON:?PYTHON must be set}"
cd "$ROOT" || exit 1
"$PY" scripts/collect.py --symbols BTC/USD --depth 10 --name "$NAME" &
CHILD=$!
caffeinate -i -w "$CHILD" &
trap 'kill -TERM "$CHILD" 2>/dev/null' TERM INT
wait "$CHILD"
