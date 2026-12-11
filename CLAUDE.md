# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

Environment is managed by uv (`.venv`, Python 3.12, `uv.lock`); the Makefile wraps everything.

```sh
make install                     # uv sync --all-extras (deps + notebook/export extras + dev group)
make check                       # lint + format-check + typecheck + test - run before finishing
make lint / make format          # ruff check / ruff format + ruff check --fix
make typecheck                   # pyright (basic mode, src/ tests/)
make test ARGS="tests/test_definitions.py::test_params_load"   # single test
```

Lint/type/test config lives only in `pyproject.toml` (`[tool.ruff]`, `[tool.pyright]`, `[tool.pytest.ini_options]`).

DVC: `make dvc-repro`, `make dvc-dag`, `make dvc-metrics`, `make dvc-exp-run ARGS="-S train.learning_rate=3e-4"`, `make dvc-exp-show`. Extra flags go through `ARGS=`. Select stage subsets with `make dvc-repro ARGS="-s --glob 'featurize@*'"`.

## Architecture

The project is a DVC pipeline over a `src/`-layout package `audio_ml`:

- `dvc.yaml` defines `prepare_data → featurize → train → evaluate`. `prepare_data` and `featurize` use `foreach: ${datasets}` (one stage instance and `dvc.lock` entry per dataset, e.g. `featurize@example`). `train` / `evaluate` consume all of `data/processed`.
- Each stage's `cmd` is `python3 -m audio_ml.stage.<name>`; the Makefile puts `.venv/bin` first on `PATH` so that resolves to the venv. Stage modules live in `src/audio_ml/stage/` and read hyperparameters via `audio_ml.stage.common.load_params()` (which loads `params.yaml`).
- **When adding a stage or changing what a stage reads, update its `deps:` and `params:` in `dvc.yaml`** — DVC only re-runs a stage when a listed dep/param changes.
- Domain code is split by concern: `data/` (loaders, annotations), `features/` (spectrograms etc.), `model/`, `metrics/`, `visualization/`, `util/`. Stage modules should stay thin and call into these.
- All filesystem paths come from `audio_ml/definitions.py` (`PROJECT_ROOT_DIR`, `EXTERNAL_DATA_FOLDER`, `PROCESSED_DATA_FOLDER`, `MODELS_FOLDER`, `REPORTS_FOLDER`, `PARAMS_FILE`) — use those rather than hard-coding paths.

- `model/foasalsa/` (A-format -> FOA converter, SALSA features, synthetic scenes, `examples.py` CLI) is self-contained: it does not import `audio_ml.data` or `definitions`. Its write-up (design decisions, findings) is `docs/foasalsa.md`; the figures it embeds are committed in `reports/foasalsa/` (gitignore exception), regenerated with `python -m audio_ml.model.foasalsa.examples reports/foasalsa --with-dataset`. Its figure code lives in `visualization/foasalsa.py`; `examples.py` only parses args and calls it. `metrics/salsa.py` holds the feature-level SALSA metrics (EIV vs DOA labels per 100 ms frame); the figures, the EDA notebook and the `evaluate_salsa` DVC stage (-> `reports/salsa/metrics.json`) all use it. `data/tau_nigens.py` is the TAU-NIGENS 2021 facade. Eval clips load lazily over HTTP Range (`data/remote_zip.py`).

Stage modules are currently stubs that parse args and raise `NotImplementedError`.

## Data and artifact conventions

- `data/external/<dataset>/` holds raw downloads; `data/processed/<dataset>/{clips,features}` holds stage outputs. All of `data/` is gitignored — never delete it in cleanup (`make clean` deliberately leaves it).
- `models/` is a DVC output, gitignored.
- `reports/` (training under `reports/train/`, evaluation under `reports/evaluate/`): git keeps only lightweight text (metrics JSON/CSV/YAML); images and audio there are gitignored and should be DVC-cached outputs (except `reports/foasalsa/`, see above). Metrics files are declared with `cache: false` so they're committed.
- Experiment hyperparameters go in `params.yaml` (DVC-tracked); machine-local settings go in `conf/config.toml` (gitignored; template in `conf/config.example.toml`).
- Notebooks in `notebooks/` are stored in git-lfs (`.gitattributes`) and excluded from ruff and DVC scanning.
