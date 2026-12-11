from audio_ml.definitions import PARAMS_FILE, PROJECT_ROOT_DIR
from audio_ml.stage.common import load_params


def test_project_root_contains_pyproject():
    assert (PROJECT_ROOT_DIR / "pyproject.toml").is_file()


def test_params_load():
    assert PARAMS_FILE.is_file()
    params = load_params()
    assert params["audio"]["sample_rate"] > 0
