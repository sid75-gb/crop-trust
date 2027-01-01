"""Stage 1.8: Centralized configuration constants for LeafSure AI."""

from pathlib import Path

# Reproducibility & model input settings
SEED: int = 42
IMG_SIZE: int = 224
ALPHA: float = 0.1
AUGMENTED_SUFFIXES: list[str] = ["_flipTB", "_flipLR", "_90deg", "_180deg"]

# Project paths
PROJECT_ROOT: Path = Path(__file__).resolve().parent
DATA_DIR: Path = PROJECT_ROOT / "data"
PLANTVILLAGE_COLOR_DIR: Path = DATA_DIR / "raw" / "plantvillage" / "color"
FIELDPLANT_TRAIN_DIR: Path = DATA_DIR / "raw" / "fieldplant" / "train"
FIELDPLANT_ANNOTATIONS_CSV: Path = FIELDPLANT_TRAIN_DIR / "_annotations.csv"
PROCESSED_DIR: Path = DATA_DIR / "processed"
SPLITS_DIR: Path = DATA_DIR / "splits"
JUNK_DIR: Path = DATA_DIR / "junk"
JUNK_NONLEAF_DIR: Path = DATA_DIR / "junk_nonleaf"
MODELS_DIR: Path = PROJECT_ROOT / "models"
REPORTS_DIR: Path = PROJECT_ROOT / "eval" / "reports"
ADVICE_JSON_PATH: Path = PROJECT_ROOT / "advice_data" / "advice.json"
DEMO_DIR: Path = PROJECT_ROOT / "demo"

# Locked Stage 1.7 scope (2 crops, 7 classes)
CROPS: list[str] = ["corn", "tomato"]

CLASSES: list[str] = [
    "corn___healthy",
    "corn___leaf_blight",
    "corn___common_rust",
    "corn___gray_leaf_spot",
    "tomato___healthy",
    "tomato___yellow_leaf_curl_virus",
    "tomato___blight",
]

CROP_TO_CLASSES: dict[str, list[str]] = {
    "corn": [
        "corn___healthy",
        "corn___leaf_blight",
        "corn___common_rust",
        "corn___gray_leaf_spot",
    ],
    "tomato": [
        "tomato___healthy",
        "tomato___yellow_leaf_curl_virus",
        "tomato___blight",
    ],
}

# PlantVillage folder name -> canonical class name (8 folders -> 7 classes)
# Tomato Early_blight and Late_blight are merged into tomato___blight.
PV_TO_CLASS: dict[str, str] = {
    "Corn_(maize)___healthy": "corn___healthy",
    "Corn_(maize)___Northern_Leaf_Blight": "corn___leaf_blight",
    "Corn_(maize)___Common_rust_": "corn___common_rust",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": "corn___gray_leaf_spot",
    "Tomato___healthy": "tomato___healthy",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": "tomato___yellow_leaf_curl_virus",
    "Tomato___Early_blight": "tomato___blight",
    "Tomato___Late_blight": "tomato___blight",
}

# FieldPlant annotation class name -> canonical class name (7 classes -> 7 classes)
FP_TO_CLASS: dict[str, str] = {
    "Corn Healthy": "corn___healthy",
    "Corn leaf blight": "corn___leaf_blight",
    "Corn rust leaf": "corn___common_rust",
    "Corn Gray leaf spot": "corn___gray_leaf_spot",
    "Tomato healthy": "tomato___healthy",
    "Tomato leaf yellow virus": "tomato___yellow_leaf_curl_virus",
    "Tomato blight leaf": "tomato___blight",
}

# Split configuration
LAB_SPLIT_RATIOS: dict[str, float] = {
    "train": 0.70,
    "val": 0.15,
    "test": 0.15,
}

# FieldPlant 4-way split proportions (disjoint by original source_image)
FP_SPLIT_RATIOS: dict[str, float] = {
    "fp_calib_quality": 0.15,
    "fp_calib_temp": 0.15,
    "fp_calib_conf": 0.20,
    "fp_test": 0.50,
}

# FieldPlant evaluation unit: bounding-box leaf crops cut at load time (never saved as copies)
FP_EVAL_UNIT: str = "leaf_crop"

# Quality-gate threshold placeholders (tuned in Stage 6 on fp_calib_quality vs junk_calib blur/dark)
QUALITY_BLUR_MIN: float | None = None
QUALITY_BRIGHTNESS_MIN: float | None = None
QUALITY_BRIGHTNESS_MAX: float | None = None
QUALITY_MIN_RESOLUTION: int | None = None

# Decision threshold placeholders (set in Stage 7; never tuned on test sets)
SURE_PROB_THRESHOLD: float | None = None
POSSIBLE_MAX_SET_SIZE: int | None = None
MISMATCH_CONF_THRESHOLD: float | None = None

# Predetermined Stage 3.2 physical junk generation constants
JUNK_MAX_PER_TYPE: int = 100
JUNK_DARK_FACTOR: float = 0.25
JUNK_BLUR_SIGMA_FRAC: float = 0.015
JUNK_BLUR_MIN_SIGMA: float = 5.0
