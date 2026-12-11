from pathlib import Path

PROJECT_ROOT_DIR = Path(__file__).parent.parent.parent.absolute()

# Raw downloads only (audio archives, annotation files) - kept, never re-downloaded.
EXTERNAL_DATA_FOLDER = PROJECT_ROOT_DIR / "data" / "external"
# DVC stage outputs: prepared clips, features. data/processed/<dataset>/...
PROCESSED_DATA_FOLDER = PROJECT_ROOT_DIR / "data" / "processed"
MODELS_FOLDER = PROJECT_ROOT_DIR / "models"
CONF_FOLDER = PROJECT_ROOT_DIR / "conf"
REPORTS_FOLDER = PROJECT_ROOT_DIR / "reports"  # training + evaluation results, figures
PARAMS_FILE = PROJECT_ROOT_DIR / "params.yaml"
