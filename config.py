"""
TrashSortAI — Configuration Module
===================================
Centralized configuration for the entire application.
All paths, model parameters, and category definitions live here.
"""

import os

# ─── Base Paths ───────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")

# ─── Dataset Paths ────────────────────────────────────────────
TRAINING_DATA_DIR = os.path.join(DATA_DIR, "training_data")
SORTED_OUTPUT_DIR = os.path.join(DATA_DIR, "sorted_output")

# ─── Model Paths ──────────────────────────────────────────────
MODEL_PATH = os.path.join(MODEL_DIR, "waste_classifier.keras")
MODEL_TFLITE_PATH = os.path.join(MODEL_DIR, "waste_classifier.tflite")

# ─── Image Configuration ─────────────────────────────────────
IMG_SIZE = (224, 224)           # MobileNetV2 input size
IMG_CHANNELS = 3                # RGB
INPUT_SHAPE = (*IMG_SIZE, IMG_CHANNELS)

# ─── Training Hyperparameters ─────────────────────────────────
BATCH_SIZE = 32
EPOCHS_PHASE1 = 10              # Frozen base training
EPOCHS_PHASE2 = 15              # Fine-tuning with unfrozen layers
LEARNING_RATE_PHASE1 = 1e-3
LEARNING_RATE_PHASE2 = 1e-5
VALIDATION_SPLIT = 0.2
FINE_TUNE_AT = 100              # Unfreeze layers from this index
EARLY_STOPPING_PATIENCE = 5
DROPOUT_RATE = 0.5
DENSE_UNITS = 256

# ─── Classification Configuration ─────────────────────────────
CONFIDENCE_THRESHOLD = 0.60     # Minimum confidence to auto-classify

# ─── Waste Categories ─────────────────────────────────────────
CATEGORIES = ["Hazardous", "Non-Recyclable", "Organic", "Recyclable"]

SUBCATEGORIES = {
    "Hazardous":       ["Batteries", "Chemical-Waste", "Medical-Waste"],
    "Non-Recyclable":  ["Plastic-Wrappers", "Styrofoam", "Food-Cups"],
    "Organic":         ["Food-Waste", "Green-Waste"],
    "Recyclable":      ["Paper", "Glass", "Plastic-Bottles"],
}

# Category metadata for frontend display
CATEGORY_META = {
    "Hazardous": {
        "color": "#FF4757",
        "icon": "☣️",
        "description": "Dangerous materials requiring special disposal: batteries, chemicals, medical waste.",
    },
    "Non-Recyclable": {
        "color": "#FFA502",
        "icon": "🚫",
        "description": "Items that cannot be recycled: plastic wrappers, styrofoam, food cups.",
    },
    "Organic": {
        "color": "#2ED573",
        "icon": "🌿",
        "description": "Biodegradable waste: food scraps, garden clippings, green waste.",
    },
    "Recyclable": {
        "color": "#1E90FF",
        "icon": "♻️",
        "description": "Recyclable materials: paper, glass, plastic bottles.",
    },
}

# ─── Flask Configuration ──────────────────────────────────────
FLASK_HOST = "0.0.0.0"
FLASK_PORT = 5000
FLASK_DEBUG = True
MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16 MB max upload

# ─── History Configuration ─────────────────────────────────────
MAX_HISTORY_ITEMS = 100          # Max items to keep in memory

# ─── Data Augmentation ────────────────────────────────────────
AUGMENTATION_CONFIG = {
    "rotation_range": 30,
    "width_shift_range": 0.2,
    "height_shift_range": 0.2,
    "shear_range": 0.15,
    "zoom_range": 0.2,
    "horizontal_flip": True,
    "brightness_range": [0.8, 1.2],
    "fill_mode": "nearest",
}


def ensure_dirs():
    """Create all necessary directories if they don't exist."""
    dirs = [
        DATA_DIR,
        TRAINING_DATA_DIR,
        SORTED_OUTPUT_DIR,
        MODEL_DIR,
    ]
    # Create category subdirectories in sorted output
    for category in CATEGORIES:
        dirs.append(os.path.join(SORTED_OUTPUT_DIR, category))

    for d in dirs:
        os.makedirs(d, exist_ok=True)


# Auto-create directories on import
ensure_dirs()
