#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
python3 -m venv .venv
. .venv/bin/activate
if [ "$(uname)" = "Darwin" ]; then
  python -m pip install torch==2.7.1
else
  python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
fi
python -m pip install -r requirements.txt
echo "Open http://127.0.0.1:5000 in your browser."
python app.py
