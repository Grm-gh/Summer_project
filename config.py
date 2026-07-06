"""
config.py – Central configuration for the Knee Osteoarthritis Detection project.

All hyperparameters, file paths, preprocessing settings, and augmentation
parameters are defined here so that every other module can simply
``from config import *`` (or import selectively) without hard-coding values.

Two helper functions are provided:
    * ``get_kaggle_config()`` – returns paths suited for a Kaggle Notebook
    * ``get_local_config()``  – returns paths relative to the project root
"""

import os
from pathlib import Path

# ──────────────────────────────────────────────────────────────────────
# 1. General / training hyper-parameters
# ──────────────────────────────────────────────────────────────────────
IMG_SIZE: int = 224
BATCH_SIZE: int = 32
EPOCHS: int = 50
INITIAL_LR: float = 1e-4
FINE_TUNE_LR: float = 1e-5
SEED: int = 42
NUM_CLASSES: int = 5
CLASS_NAMES: list[str] = [
    "Grade 0",
    "Grade 1",
    "Grade 2",
    "Grade 3",
    "Grade 4",
]
PATIENCE: int = 10          # EarlyStopping / ReduceLROnPlateau patience

# ──────────────────────────────────────────────────────────────────────
# 2. CLAHE (Contrast-Limited Adaptive Histogram Equalization) parameters
# ──────────────────────────────────────────────────────────────────────
CLAHE_CLIP_LIMIT: float = 2.0
CLAHE_TILE_GRID_SIZE: tuple[int, int] = (8, 8)

# ──────────────────────────────────────────────────────────────────────
# 3. Data-augmentation parameters (used by ImageDataGenerator)
# ──────────────────────────────────────────────────────────────────────
AUGMENTATION_PARAMS: dict = {
    "rotation_range": 15,
    "width_shift_range": 0.1,
    "height_shift_range": 0.1,
    "horizontal_flip": True,
    "zoom_range": 0.1,
    "fill_mode": "nearest",
}

# ──────────────────────────────────────────────────────────────────────
# 4. Validation split
# ──────────────────────────────────────────────────────────────────────
VAL_SPLIT: float = 0.15

# ──────────────────────────────────────────────────────────────────────
# 5. Default directory layout (overridden by helper functions below)
# ──────────────────────────────────────────────────────────────────────
PROJECT_ROOT: Path = Path(__file__).resolve().parent

# Kaggle-specific base directories
_KAGGLE_INPUT = Path("/kaggle/input")
_KAGGLE_WORKING = Path("/kaggle/working")

# Dataset name on Kaggle (adjust to match your actual dataset slug)
KAGGLE_DATASET_SLUG: str = "knee-osteoarthritis-dataset"

# ──────────────────────────────────────────────────────────────────────
# 6. Path helpers
# ──────────────────────────────────────────────────────────────────────

def get_kaggle_config() -> dict[str, Path]:
    """Return a dict of paths configured for a Kaggle Notebook environment.

    Expected Kaggle dataset layout::

        /kaggle/input/<dataset-slug>/
            train/
                0/ 1/ 2/ 3/ 4/
            test/
                0/ 1/ 2/ 3/ 4/

    Models and results are written under ``/kaggle/working/``.

    Returns
    -------
    dict[str, Path]
        Keys: ``data_root``, ``train_dir``, ``test_dir``,
              ``model_dir``, ``results_dir``, ``best_model_path``,
              ``history_path``.
    """
    data_root = _KAGGLE_INPUT / KAGGLE_DATASET_SLUG
    model_dir = _KAGGLE_WORKING / "models"
    results_dir = _KAGGLE_WORKING / "results"

    return {
        "data_root": data_root,
        "train_dir": data_root / "train",
        "test_dir": data_root / "test",
        "model_dir": model_dir,
        "results_dir": results_dir,
        "best_model_path": model_dir / "best_model.keras",
        "history_path": results_dir / "training_history.csv",
    }


def get_local_config(project_root: Path | str | None = None) -> dict[str, Path]:
    """Return a dict of paths for local (non-Kaggle) development.

    Parameters
    ----------
    project_root : Path | str | None
        Override the auto-detected project root.  Defaults to the
        directory that contains *this* file (``config.py``).

    Returns
    -------
    dict[str, Path]
        Same keys as :func:`get_kaggle_config`.
    """
    root = Path(project_root) if project_root else PROJECT_ROOT
    data_root = root / "data"
    model_dir = root / "models"
    results_dir = root / "results"

    return {
        "data_root": data_root,
        "train_dir": data_root / "train",
        "test_dir": data_root / "test",
        "model_dir": model_dir,
        "results_dir": results_dir,
        "best_model_path": model_dir / "best_model.keras",
        "history_path": results_dir / "training_history.csv",
    }


def get_config() -> dict[str, Path]:
    """Auto-detect environment and return the appropriate path config.

    If the directory ``/kaggle/working`` exists the function assumes we
    are running inside a Kaggle Notebook and delegates to
    :func:`get_kaggle_config`; otherwise it falls back to
    :func:`get_local_config`.

    Returns
    -------
    dict[str, Path]
        Environment-appropriate paths.
    """
    if _KAGGLE_WORKING.exists():
        return get_kaggle_config()
    return get_local_config()


def ensure_dirs(cfg: dict[str, Path] | None = None) -> None:
    """Create ``model_dir`` and ``results_dir`` if they do not exist.

    Parameters
    ----------
    cfg : dict[str, Path] | None
        A config dict as returned by :func:`get_config`.  If *None*,
        :func:`get_config` is called automatically.
    """
    if cfg is None:
        cfg = get_config()
    for key in ("model_dir", "results_dir"):
        cfg[key].mkdir(parents=True, exist_ok=True)
