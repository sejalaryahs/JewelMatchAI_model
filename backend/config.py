import os
from pathlib import Path

from dotenv import load_dotenv

# ============================================================
# PROJECT PATHS
# ============================================================

BACKEND_DIR = Path(__file__).resolve().parent

PROJECT_DIR = BACKEND_DIR.parent

MODELS_DIR = PROJECT_DIR / "models"

CHECKPOINT_DIR = MODELS_DIR / "checkpoints"

DATA_DIR = PROJECT_DIR / "data"


# ============================================================
# ENVIRONMENT
# ============================================================

ENV_FILE = PROJECT_DIR / ".env"

load_dotenv(ENV_FILE)


# ============================================================
# MODEL 3 - ONNX CONFIGURATION
# ============================================================

MODEL_PATH = os.getenv(
    "MODEL_PATH",
    str(MODELS_DIR / "jewellery_model3.onnx"),
)

DEVICE = os.getenv("DEVICE", "cpu")

IMAGE_SIZE = int(os.getenv("IMAGE_SIZE", "224"))

EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "512"))


