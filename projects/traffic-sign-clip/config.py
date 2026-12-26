"""
One place for every path and setting, so each script stays short.
Change things here, not inside the scripts.
"""
import csv
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data")

SIGNS_CSV = os.path.join(DATA, "signs.csv")          # the 45 classes + explanation cards
TEMPLATE_DIR = os.path.join(DATA, "templates")       # one clean picture per sign
BACKGROUND_DIR = os.path.join(DATA, "backgrounds")   # street photos without signs (optional)
RAW_DIR = os.path.join(DATA, "raw")                  # scraped images, one folder per sign
SYNTH_DIR = os.path.join(DATA, "synthetic")          # generated images, one folder per sign
CLEAN_DIR = os.path.join(DATA, "clean")              # scraped images after cleaning
TEST_DIR = os.path.join(DATA, "test_real")           # YOUR real photos (never used in training)
SPLITS_CSV = os.path.join(DATA, "splits.csv")        # path,label,split,source
OUT = os.path.join(ROOT, "outputs")                  # checkpoints, metrics, plots

# ---- model
MODEL_NAME = "ViT-B-16"                              # open_clip architecture
PRETRAINED = "laion2b_s34b_b88k"                     # open_clip weights tag
IMAGE_SIZE = 224

# ---- data generation
SYNTH_PER_CLASS = 300          # synthetic images per sign
SEED = 42

# ---- training
BATCH_SIZE = 64
EPOCHS = 8
LR = 1e-4
LORA_RANK = 8
LORA_ALPHA = 16
CONFIDENCE_THRESHOLD = 0.5     # below this, the app shows top-3 guesses instead
DETECT_CONF = 0.35             # YOLO box confidence needed to show a box at all (was 0.25)
HIDE_UNSURE_BELOW = 0.5        # in the app, hide a box if CLIP is unsure AND the detector score is below this


def load_signs():
    """Read signs.csv -> list of dicts, sorted by class_id."""
    with open(SIGNS_CSV, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["class_id"] = int(r["class_id"])
    return sorted(rows, key=lambda r: r["class_id"])
