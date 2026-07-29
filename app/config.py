"""GroceryWatch runtime configuration."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

HF_REPO = os.getenv("HF_REPO", "sakibalfahim/grocerywatch-artifacts")
ARTIFACTS_DIR = Path(os.getenv("ARTIFACTS_DIR", ROOT / "artifacts"))
OUTPUTS_DIR = Path(os.getenv("OUTPUTS_DIR", ROOT / "outputs"))
APP_DATA_DIR = Path(os.getenv("APP_DATA_DIR", ROOT / "app_data"))
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{(APP_DATA_DIR / 'audits.db').as_posix()}")

YOLO_IMGSZ = int(os.getenv("YOLO_IMGSZ", "800"))
YOLO_CONF = float(os.getenv("YOLO_CONF", "0.25"))
YOLO_IOU = float(os.getenv("YOLO_IOU", "0.5"))
DEVICE = os.getenv("DEVICE", "cuda")  # cuda | cpu
YOLO_WORKERS = int(os.getenv("YOLO_WORKERS", "2"))
VIDEO_FRAME_STRIDE = int(os.getenv("VIDEO_FRAME_STRIDE", "6"))
VIDEO_MAX_FRAMES = int(os.getenv("VIDEO_MAX_FRAMES", "40"))

DETECTOR_WEIGHTS = ARTIFACTS_DIR / "detector" / "best.pt"
CLIP_WEIGHTS = ARTIFACTS_DIR / "clip" / "openclip_vitl14_ft.pt"
GALLERY_EMB = ARTIFACTS_DIR / "clip" / "gallery_emb.npy"
GALLERY_META = ARTIFACTS_DIR / "clip" / "gallery_meta.csv"
MATCH_THRESHOLDS = ARTIFACTS_DIR / "clip" / "match_thresholds.json"
LOCKED_STACK = ARTIFACTS_DIR / "config" / "locked_stack.json"


def ensure_dirs() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    APP_DATA_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUTS_DIR / "annotated").mkdir(parents=True, exist_ok=True)
    (OUTPUTS_DIR / "uploads").mkdir(parents=True, exist_ok=True)
