import os
from pathlib import Path

_env_root = os.environ.get("RESEARCH_MRI_ROOT")
ROOT_DIR = Path(_env_root).expanduser().resolve() if _env_root else Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
CSV_PATH = DATA_DIR / "50-001_alisa.csv"
IMAGES_DIR = DATA_DIR / "50-001"
CHECKPOINT_DIR = ROOT_DIR / "checkpoints"
OUTPUT_DIR = ROOT_DIR / "outputs"
RADIMAGENET_WEIGHTS_PATH = CHECKPOINT_DIR / "resnet50_torch.pt"

CROP_BOX = (144, 58, 513, 427)
IMG_SIZE = 224
BATCH_SIZE = 16
NUM_CLASSES = 4      # ERICA stages: 0, 1, 2, 3
EPOCHS = 30
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-2
PATIENCE = 8
NUM_WORKERS = 0
RANDOM_SEED = 42
PAD_TO_SQUARE = True

# Auxiliary visual rating scales present in 50-001_alisa.csv
AUX_TASKS = {
    "mta": 5,   # MTA_RIGHT / MTA_LEFT (0..4)
    "gca": 4,   # GCA (0..3, 'NG' ignored as -1)
    "pa": 4,    # PA (0..3)
}