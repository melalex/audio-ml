"""DVC stage: feature-level SALSA metrics on TAU-NIGENS 2021 (`audio_ml.metrics.salsa`).

Scores three inputs against the labels of the first `salsa_eval.n_clips` clips:
the official FOA, and our free-field MIC -> FOA conversion with the EIV band up to
9 kHz (the paper's setting) and up to `FoaConverter.max_frequency`. Writes the
summaries to `reports/salsa/metrics.json` and the per-event / per-frame tables to
`reports/salsa/tables/`.
"""

import argparse
import json
from collections.abc import Callable
from typing import Any

import pandas as pd
import torch
from tqdm.auto import tqdm

from audio_ml.data.tau_nigens import CLASSES, Clip, TauNigens2021
from audio_ml.definitions import REPORTS_FOLDER
from audio_ml.metrics.salsa import LabelFrames, evaluate, summarize
from audio_ml.model.foasalsa import FoaConverter, FoaSalsa
from audio_ml.stage.common import load_params

OUT_DIR = REPORTS_FOLDER / "salsa"

Variant = tuple[FoaSalsa, Callable[[Clip, Clip], torch.Tensor]]


def variants(sample_rate: int) -> dict[str, Variant]:
    converter = FoaConverter(sample_rate=sample_rate)
    mics = TauNigens2021.mic_positions()

    def official(foa: Clip, mic: Clip) -> torch.Tensor:
        return foa.audio[None]

    def converted(foa: Clip, mic: Clip) -> torch.Tensor:
        return converter.convert(mic.audio[None], mics)

    band = converter.max_frequency(mics)
    return {
        "official_foa": (FoaSalsa(sample_rate=sample_rate), official),
        "mic_free_field_9k": (FoaSalsa(sample_rate=sample_rate), converted),
        "mic_free_field_band": (
            FoaSalsa(sample_rate=sample_rate, fmax_doa=band),
            converted,
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    params = load_params()["salsa_eval"]
    foa_ds = TauNigens2021(params["split"], "foa")
    mic_ds = TauNigens2021(params["split"], "mic")
    clips = foa_ds.clip_names[: params["n_clips"]]
    kwargs = {
        "match_threshold_deg": params["match_threshold_deg"],
        "min_bins": params["min_bins"],
        "min_support": params["min_support"],
    }

    tables: dict[str, tuple[list[pd.DataFrame], list[pd.DataFrame]]] = {}
    for name in tqdm(clips, desc="clips"):
        foa, mic = foa_ds.load(name), mic_ds.load(name)
        n_frames = round(foa.duration_s / 0.1)
        labels = LabelFrames.from_events(foa.events, n_frames)
        for variant, (salsa, make_input) in variants(foa.sample_rate).items():
            features = salsa.compute(make_input(foa, mic))[0]
            events, frames = evaluate(features, labels, salsa, **kwargs)
            events.insert(0, "clip", name)
            frames.insert(0, "clip", name)
            tables.setdefault(variant, ([], []))
            tables[variant][0].append(events)
            tables[variant][1].append(frames)

    (OUT_DIR / "tables").mkdir(parents=True, exist_ok=True)
    metrics: dict[str, Any] = {"n_clips": len(clips)}
    for variant, (events_parts, frames_parts) in tables.items():
        events, frames = pd.concat(events_parts), pd.concat(frames_parts)
        events.to_csv(OUT_DIR / "tables" / f"{variant}_events.csv", index=False)
        frames.to_csv(OUT_DIR / "tables" / f"{variant}_frames.csv", index=False)
        metrics[variant] = summarize(events, frames, CLASSES)
    (OUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
