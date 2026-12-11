from typing import Any

import yaml

from audio_ml.definitions import PARAMS_FILE


def load_params() -> dict[str, Any]:
    with PARAMS_FILE.open() as f:
        return yaml.safe_load(f)
