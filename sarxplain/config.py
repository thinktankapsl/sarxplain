"""config.py — Global settings for SARxplain v4"""
from pathlib import Path

BASE_DIR   = Path(__file__).parent
DATA_DIR   = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

DEFAULT_MAX_ATOM_DIFF  = 3
DEFAULT_SORT_BY        = "delta"
CLIFF_DELTA_THRESHOLD  = 0.8
CLIFF_ATOM_THRESHOLD   = 2
GAIN_THRESHOLD         = 0.3
LOSS_THRESHOLD         = -0.3

MOL_SVG_WIDTH   = 300
MOL_SVG_HEIGHT  = 200
MOL_ZOOM_WIDTH  = 480
MOL_ZOOM_HEIGHT = 340

HIGHLIGHT_COLORS = {
    "gain":    (0.15, 0.43, 0.22),
    "loss":    (0.51, 0.15, 0.15),
    "neutral": (0.45, 0.31, 0.05),
}

FLASK_HOST    = "0.0.0.0"
FLASK_PORT    = 5000
FLASK_DEBUG   = False
MAX_UPLOAD_MB = 32

MAX_PAIRS_DISPLAY   = 25
MAX_PAIRS_MMP_TABLE = 60
MAX_XAI_ATOMS       = 12
MAX_CLI_PAIRS       = 20

DEMO_FILE         = DATA_DIR / "demo_ionic_liquids.tsv"
DEMO_SMILES_COL   = "SMILES"
DEMO_ACTIVITY_COL = "log10(EC50)"
