import os
from pathlib import Path

import torch

# ============================================================
# PROJECT ROOT
# ============================================================

PROJECT_ROOT = Path(r"E:\sejal\Jewellery_Image_Training")


# ============================================================
# DATASET PATHS
# ============================================================

DATASET_DIR = PROJECT_ROOT / "dataset"

GOLD_DIR = DATASET_DIR / "gold"

PROTOTYPE_DIR = DATASET_DIR / "prototypes"


# ============================================================
# SEGMENTED DATASET PATHS
# ============================================================

SEGMENTED_DIR = DATASET_DIR / "segmented"

GOLD_SEGMENTED_DIR = SEGMENTED_DIR / "gold"

PROTOTYPE_SEGMENTED_DIR = SEGMENTED_DIR / "prototypes"


# ============================================================
# MODEL PATHS
# ============================================================

MODEL_DIR = PROJECT_ROOT / "models"

CHECKPOINT_DIR = MODEL_DIR / "checkpoints"

ONNX_DIR = MODEL_DIR / "onnx"


# ============================================================
# REPORT PATHS
# ============================================================

REPORT_DIR = PROJECT_ROOT / "reports"


# ============================================================
# CACHE PATHS
# ============================================================

CACHE_DIR = Path(r"E:\sejal\huggingface_cache")

TORCH_CACHE_DIR = Path(r"E:\sejal\torch_cache")

REMBG_CACHE_DIR = Path(r"E:\sejal\rembg_cache")


# ============================================================
# PRETRAINED MODEL
# ============================================================

MODEL_NAME = "facebook/dinov2-base"


# ============================================================
# IMAGE CONFIGURATION
# ============================================================

IMAGE_SIZE = 224

IMAGE_CHANNELS = 3


# ============================================================
# EMBEDDING CONFIGURATION
# ============================================================

EMBEDDING_DIM = 768

PROJECTION_DIM = 512


# ============================================================
# TRAINING CONFIGURATION
# ============================================================

BATCH_SIZE = 4

EPOCHS = 5

LEARNING_RATE = 0.0001

WEIGHT_DECAY = 0.0001

NUM_WORKERS = 0

SEED = 42


# ============================================================
# DEVICE CONFIGURATION
# ============================================================

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# IMAGE EXTENSIONS
# ============================================================

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
    ".bmp",
}


# ============================================================
# CREATE REQUIRED DIRECTORIES
# ============================================================

REQUIRED_DIRECTORIES = [
    DATASET_DIR,
    GOLD_DIR,
    PROTOTYPE_DIR,
    SEGMENTED_DIR,
    GOLD_SEGMENTED_DIR,
    PROTOTYPE_SEGMENTED_DIR,
    MODEL_DIR,
    CHECKPOINT_DIR,
    ONNX_DIR,
    REPORT_DIR,
    CACHE_DIR,
    TORCH_CACHE_DIR,
    REMBG_CACHE_DIR,
]


for directory in REQUIRED_DIRECTORIES:

    directory.mkdir(
        parents=True,
        exist_ok=True,
    )


# ============================================================
# SET CACHE ENVIRONMENT VARIABLES
# ============================================================

os.environ["HF_HOME"] = str(CACHE_DIR)

os.environ["HF_HUB_CACHE"] = str(CACHE_DIR / "hub")

os.environ["TORCH_HOME"] = str(TORCH_CACHE_DIR)

os.environ["U2NET_HOME"] = str(REMBG_CACHE_DIR)


# ============================================================
# DISPLAY CONFIGURATION
# ============================================================

print("=" * 60)

print("JEWELLERY MODEL TRAINING CONFIGURATION")

print("=" * 60)

print()

print("Project:", PROJECT_ROOT)

print("Dataset:", DATASET_DIR)

print("Gold:", GOLD_DIR)

print("Prototype:", PROTOTYPE_DIR)

print("Segmented dataset:", SEGMENTED_DIR)

print("Model directory:", MODEL_DIR)

print("Checkpoint directory:", CHECKPOINT_DIR)

print("ONNX directory:", ONNX_DIR)

print("Reports:", REPORT_DIR)

print("Hugging Face cache:", CACHE_DIR)

print("PyTorch cache:", TORCH_CACHE_DIR)

print("Segmentation cache:", REMBG_CACHE_DIR)

print("Model:", MODEL_NAME)

print("Image size:", IMAGE_SIZE)

print("Embedding dimension:", EMBEDDING_DIM)

print("Projection dimension:", PROJECTION_DIM)

print("Batch size:", BATCH_SIZE)

print("Epochs:", EPOCHS)

print("Device:", DEVICE)

print()

print("=" * 60)
