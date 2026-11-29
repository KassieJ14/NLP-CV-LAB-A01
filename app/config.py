"""Shared paths and settings."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
APP_DIR = ROOT / "app"
STATIC_DIR = APP_DIR / "static"
EXAMPLES_DIR = STATIC_DIR / "examples"
MODELS_DIR = ROOT / "models"
Q6_DIR = MODELS_DIR / "q6_emotion"

# Set NLPCV_MOCK=1 (or run `python start.py --mock`) to try the website without
# downloading any models. Every model answer is then a canned placeholder.
MOCK = os.environ.get("NLPCV_MOCK", "") == "1"

# Rough limit on how many megabytes of model weights stay in memory at once.
# Least recently used models are unloaded when a new one would go over it.
MEMORY_BUDGET_MB = int(os.environ.get("NLPCV_MEMORY_MB", "4500"))

# Biggest upload accepted, in megabytes.
MAX_UPLOAD_MB = 15
