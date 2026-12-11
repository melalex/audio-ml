# audio-ml

Audio event detection: data preparation, feature extraction, training and evaluation,
driven by a DVC pipeline.

## Setup

Requires [uv](https://docs.astral.sh/uv/) and [git-lfs](https://git-lfs.com/)
(notebooks are stored in LFS).

```sh
git lfs install
make install          # .venv with all deps, extras and dev tools
cp conf/config.example.toml conf/config.toml   # machine-local settings (optional)
```

## Project layout

```
conf/            machine-local config templates (conf/config.toml is gitignored)
data/external/   raw downloads (audio archives, annotations) - gitignored
data/processed/  DVC stage outputs: data/processed/<dataset>/{clips,features}
models/          trained models (DVC output) - gitignored
notebooks/       research notebooks, NNN-<initials>-<topic>.ipynb (git-lfs)
reports/         evaluation results (metrics JSON committed, plots DVC-cached)
runs/            training runs (metrics JSON, dvclive logs)
src/audio_ml/
  definitions.py paths used across the project
  data/          dataset loaders and annotation parsing
  features/      feature extraction (log-mel, MFCC, ...)
  model/         model architectures
  metrics/       detection metrics
  stage/         DVC stage entry points (python -m audio_ml.stage.<name>)
  util/          shared helpers
  visualization/ plotting helpers
tests/           pytest suite (fixtures in tests/data/)
tools/           one-off scripts
dvc.yaml         pipeline: prepare_data -> featurize -> train -> evaluate
params.yaml      pipeline hyperparameters
```

## FOA conversion and SALSA features

`audio_ml.model.foasalsa` converts microphone-array audio to first-order ambisonics and
computes SALSA features. `audio_ml.data.tau_nigens` is a facade over the TAU-NIGENS Spatial
Sound Events 2021 dataset. The decisions, findings and figures are in
[src/audio_ml/model/foasalsa/README.md](src/audio_ml/model/foasalsa/README.md).

```sh
python -m audio_ml.model.foasalsa.examples docs/foasalsa [--with-dataset]
```

## Static analysis and tests

Configured in `pyproject.toml` (`[tool.ruff]`, `[tool.pyright]`, `[tool.pytest.ini_options]`).

```sh
make lint          # ruff check
make format        # ruff format + autofix
make typecheck     # pyright
make test          # pytest
make check         # all of the above (CI)
```

## Pipeline (DVC)

Put raw data under `data/external/<dataset>/` and list the dataset in `params.yaml`'s
`datasets`.

```sh
make dvc-dag
make dvc-repro                                      # run what is out of date
make dvc-repro ARGS="-s --glob 'featurize@*'"       # a subset of stages
make dvc-exp-run ARGS="-S train.learning_rate=3e-4" # an experiment
make dvc-exp-show
make dvc-metrics
```
