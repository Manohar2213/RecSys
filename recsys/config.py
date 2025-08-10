from __future__ import annotations

import os


DATASET_NAME: str = "ml-100k"
RANDOM_STATE: int = 42

# Where to save trained model and artifacts
ARTIFACTS_DIR: str = os.path.join(os.path.dirname(os.path.dirname(__file__)), "artifacts")

# App defaults
TOP_N_DEFAULT: int = 10


def ensure_artifacts_dir() -> str:
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    return ARTIFACTS_DIR


