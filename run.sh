#!/usr/bin/env bash
# macOS / Linux launcher: creates a virtual environment on first run, installs packages, starts the app.
set -e
cd "$(dirname "$0")"
if [ ! -d .venv ]; then
  python3 -m venv .venv
  . .venv/bin/activate
  python -m pip install --upgrade pip
  pip install -r requirements.txt
else
  . .venv/bin/activate
fi
python server.py "$@"
