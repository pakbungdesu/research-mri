from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
CSV_PATH = DATA_DIR / "50-001_alisa.csv"
IMAGES_DIR = DATA_DIR / "50-001"
CHECKPOINT_DIR = ROOT_DIR / "checkpoints"
RADIMAGENET_WEIGHTS_PATH = CHECKPOINT_DIR / "resnet50_torch.pt"

CROP_BOX = (144, 58, 513, 427) 
IMG_SIZE = 224
BATCH_SIZE = 16
NUM_CLASSES = 4      # ERICA stages: 0, 1, 2, 3
EPOCHS = 30
LEARNING_RATE = 1e-4
RANDOM_SEED = 42