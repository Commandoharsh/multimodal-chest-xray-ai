from pathlib import Path


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
OUTPUT_DIR = PROJECT_ROOT / "outputs"


# ============================================================
# DATA CONFIGURATION
# ============================================================

IMAGE_SIZE = 224

NUM_CLASSES = 7

DISEASE_LABELS = [
    "atelectasis",
    "cardiomegaly",
    "consolidation",
    "edema",
    "pleural_effusion",
    "pneumonia",
    "pneumothorax",
]


# ============================================================
# IMAGE MODEL
# ============================================================

IMAGE_ENCODER = "densenet121"

IMAGE_EMBEDDING_DIM = 1024


# ============================================================
# TEXT MODEL
# ============================================================

TEXT_ENCODER = "emilyalsentzer/Bio_ClinicalBERT"

TEXT_EMBEDDING_DIM = 768

MAX_TEXT_LENGTH = 256


# ============================================================
# MULTIMODAL MODEL
# ============================================================

FUSION_DIM = 512

DROPOUT = 0.2


# ============================================================
# TRAINING
# ============================================================

BATCH_SIZE = 8

NUM_EPOCHS = 10

LEARNING_RATE = 1e-4

WEIGHT_DECAY = 1e-5

RANDOM_SEED = 42


# ============================================================
# DEVICE
# ============================================================

DEVICE = "cuda"