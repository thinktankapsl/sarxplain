@echo off
echo ========================================
echo   SARxplain v4 — Windows Setup
echo ========================================
where python >nul 2>&1
if %errorlevel% neq 0 (echo ERROR: Python not found & pause & exit /b 1)
echo [1/4] Creating virtual environment...
python -m venv venv
echo [2/4] Activating...
call venv\Scripts\activate.bat
echo [3/4] Installing dependencies...
pip install --quiet --upgrade pip
pip install --quiet -r requirements.txt
echo [4/4] Verifying RDKit...
python -c "from rdkit import Chem; print('  RDKit OK')" 2>nul || echo "  RDKit not found - fallback mode"
echo.
echo ========================================
echo   Web UI: python app.py  then open http://localhost:5000
echo   CLI:    python sarxplain.py --input data\demo_ionic_liquids.tsv --smiles SMILES --activity "log10(EC50)"
echo ========================================
pause
