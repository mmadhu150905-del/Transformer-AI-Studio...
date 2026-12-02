#!/usr/bin/env bash
# TransformerStudio AI Launcher
# Module 10: Transformer Architecture Deep Dive & Model Families
# Runs on Port 8135

set -e

DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" >/dev/null 2>&1 && pwd )"
cd "$DIR"

PYTHON_BIN="/home/hemanth/jupyterenv/bin/python"
if [ ! -f "$PYTHON_BIN" ]; then
    PYTHON_BIN="python3"
fi

echo "======================================================================"
echo "    TRANSFORMERSTUDIO AI - ARCHITECTURE & MODEL FAMILIES (PORT 8135)   "
echo "======================================================================"
echo "Using Python: $PYTHON_BIN"

BUNDLE_ZIP="../Transformer_Studio_Project_Bundle.zip"
if [ ! -f "$BUNDLE_ZIP" ]; then
    echo "Creating project standalone bundle ZIP..."
    (cd .. && zip -rq "Transformer_Studio_Project_Bundle.zip" "Transformer_Studio_Live_Project" -x "*/__pycache__/*" "*/.git/*")
fi

echo "Starting TransformerStudio AI server on http://localhost:8135 ..."
$PYTHON_BIN -m uvicorn app:app --host 0.0.0.0 --port 8135 --reload
