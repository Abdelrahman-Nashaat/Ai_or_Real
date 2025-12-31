"""Configuration settings for the AI detection system."""

import os
from pathlib import Path

# Base paths
BASE_DIR = Path(__file__).parent.parent
UPLOAD_DIR = BASE_DIR / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)

# Model paths
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(exist_ok=True)

# Retraining sample logging
RETRAINING_SAMPLES_DIR = BASE_DIR / "retraining_samples"
RETRAINING_SAMPLES_DIR.mkdir(exist_ok=True)
RETRAINING_IMAGES_DIR = RETRAINING_SAMPLES_DIR / "images"
RETRAINING_IMAGES_DIR.mkdir(exist_ok=True)
RETRAINING_VIDEOS_DIR = RETRAINING_SAMPLES_DIR / "videos"
RETRAINING_VIDEOS_DIR.mkdir(exist_ok=True)

# Detection thresholds
IMAGE_CONFIDENCE_THRESHOLD = 0.5
VIDEO_CONFIDENCE_THRESHOLD = 0.5

# Uncertainty thresholds (below this, classification = "Uncertain")
IMAGE_UNCERTAINTY_THRESHOLD = 0.3  # If confidence < 0.3 or > 0.7, mark as uncertain
VIDEO_UNCERTAINTY_THRESHOLD = 0.3  # If confidence < 0.3 or > 0.7, mark as uncertain

# Processing settings
MAX_IMAGE_SIZE = 10 * 1024 * 1024  # 10MB
MAX_VIDEO_SIZE = 100 * 1024 * 1024  # 100MB
SUPPORTED_IMAGE_FORMATS = [".jpg", ".jpeg", ".png", ".webp"]
SUPPORTED_VIDEO_FORMATS = [".mp4", ".avi", ".mov", ".mkv"]

# Video processing
FRAMES_PER_SECOND = 1  # Extract 1 frame per second for analysis
MIN_VIDEO_DURATION = 1  # Minimum 1 second
MAX_VIDEO_DURATION = 300  # Maximum 5 minutes

# Model settings
DEVICE = "cuda" if os.getenv("CUDA_AVAILABLE") == "true" else "cpu"
BATCH_SIZE = 8

