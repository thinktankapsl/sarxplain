#!/usr/bin/env bash
# ============================================================
#  SARxplain v4 — Environment Setup
#  Run: bash setup.sh
# ============================================================
set -e
PYTHON=${PYTHON:-python3}
VENV_DIR="venv"

echo "========================================"
echo "  SARxplain v4 — Setup"
echo "========================================"

echo ""
echo "[1/5] Checking Python version..."
PY_VER=$($PYTHON -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
PY_MAJOR=$($PYTHON -c "import sys; print(sys.version_info.major)")
PY_MINOR=$($PYTHON -c "import sys; print(sys.version_info.minor)")
echo "      Found Python $PY_VER"
if [ "$PY_MAJOR" -lt 3 ] || { [ "$PY_MAJOR" -eq 3 ] && [ "$PY_MINOR" -lt 9 ]; }; then
  echo "ERROR: Python 3.9+ required"; exit 1
fi

echo ""
echo "[2/5] Creating virtual environment..."
$PYTHON -m venv "$VENV_DIR"
source "$VENV_DIR/bin/activate"
pip install --quiet --upgrade pip

echo ""
echo "[3/5] Installing dependencies..."
pip install --quiet -r requirements.txt
echo "      ✓ All packages installed"

echo ""
echo "[4/5] Verifying RDKit..."
python -c "from rdkit import Chem; from rdkit.Chem.Draw import rdMolDraw2D; print('      ✓ RDKit OK')"

echo ""
echo "[5/5] Setup complete!"
echo ""
echo "========================================"
echo "  Activate:   source venv/bin/activate"
echo "  Web UI:     python app.py  →  http://localhost:5000"
echo "  CLI:        python sarxplain.py --input data/demo_ionic_liquids.tsv --smiles SMILES --activity 'log10(EC50)'"
echo "  Tests:      python -m pytest tests/ -v"
echo "========================================"
