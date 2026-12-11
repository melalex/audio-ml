"""Render the foasalsa figures (`audio_ml.visualization.foasalsa`): how A->B
conversion and SALSA behave, mostly on synthetic scenes recorded by planar arrays.

    python -m audio_ml.model.foasalsa.examples <output_dir>
        [--with-dataset [--data-dir DIR]] [--quick]

`--with-dataset` also renders the TAU-NIGENS 2021 comparison. It fetches one eval
clip (FOA + MIC, ~46 MB) into `--data-dir`, which defaults to the repo's
`data/external/tau-nigens-2021/`; pass it explicitly when running from an
installed (non-editable) copy. `--quick` shortens the signals and sweeps (used by
the tests).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

from audio_ml.visualization import foasalsa as viz


def main(argv: list[str] | None = None) -> None:
    matplotlib.use("Agg")  # files only; works even after pyplot is imported
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("output_dir", type=Path)
    parser.add_argument(
        "--with-dataset",
        action="store_true",
        help="also compare against a TAU-NIGENS 2021 eval clip (downloads)",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="TAU-NIGENS cache (default: <repo>/data/external/tau-nigens-2021)",
    )
    parser.add_argument(
        "--quick", action="store_true", help="short signals, coarse sweeps"
    )
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    ctx = viz.Context(args.output_dir, args.quick)
    for figure in viz.FIGURES:
        figure(ctx)
    if args.with_dataset:
        viz.fig_tau_nigens(ctx, args.data_dir)


if __name__ == "__main__":
    main()
