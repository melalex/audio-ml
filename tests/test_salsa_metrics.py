import math

import numpy as np
import pytest
import torch

from audio_ml.metrics.salsa import (
    LabelFrames,
    angle_between,
    eiv_angles,
    evaluate,
    summarize,
    wrap_deg,
)
from audio_ml.model.foasalsa import FoaSalsa
from audio_ml.model.foasalsa import simulate as sim

FS = 24000
FRAME = int(0.1 * FS)


@pytest.fixture
def generator() -> torch.Generator:
    return torch.Generator().manual_seed(0)


def static_labels(az: float, el: float, n_frames: int) -> LabelFrames:
    return LabelFrames.from_trajectory([az] * n_frames, [el] * n_frames)


def test_helpers():
    a = torch.tensor([1.0, 0.0, 0.0])
    assert float(angle_between(a, torch.tensor([0.0, 2.0, 0.0]))) == pytest.approx(90)
    assert float(angle_between(a, a)) == pytest.approx(0, abs=1e-6)
    assert torch.allclose(
        wrap_deg(torch.tensor([190.0, -190.0])), torch.tensor([-170.0, 170.0])
    )


def test_eiv_angles_of_ideal_foa(generator):
    foa = sim.ideal_foa(
        sim.white_noise(FS, generator), math.radians(70), math.radians(-20)
    )
    az, el, valid = eiv_angles(FoaSalsa().compute(foa[None].float())[0])
    assert torch.allclose(az[valid], torch.full_like(az[valid], 70.0), atol=0.1)
    assert torch.allclose(el[valid], torch.full_like(el[valid], -20.0), atol=0.1)


def test_perfect_single_source(generator):
    n_frames = 10
    foa = sim.ideal_foa(
        sim.white_noise(n_frames * FRAME, generator),
        math.radians(120),
        math.radians(15),
    )
    salsa = FoaSalsa()
    events, frames = evaluate(
        salsa.compute(foa[None].float())[0], static_labels(120, 15, n_frames), salsa
    )
    assert len(events) == n_frames and len(frames) == n_frames
    assert events["detected"].to_numpy().all()
    assert np.nanmax(events["error_deg"].to_numpy()) < 0.5
    assert (frames["spurious_share"].to_numpy() < 0.01).all()
    summary = summarize(events, frames)
    assert summary["overall"]["detection_rate"] == 1.0
    assert "by_class" not in summary  # no class labels on a trajectory


def test_wrong_label_is_not_detected(generator):
    n_frames = 5
    foa = sim.ideal_foa(sim.white_noise(n_frames * FRAME, generator), 0.0, 0.0)
    salsa = FoaSalsa()
    events, frames = evaluate(
        salsa.compute(foa[None].float())[0], static_labels(45, 0, n_frames), salsa
    )
    assert not events["detected"].to_numpy().any()
    assert np.nanmedian(events["error_deg"].to_numpy()) == pytest.approx(45, abs=0.5)
    assert frames["spurious_share"].to_numpy().min() > 0.99


def test_two_sparse_sources_both_detected(generator):
    """Two harmonic sources in one frame: each label gets its own bins."""
    n = 10 * FRAME
    a = sim.ideal_foa(
        sim.harmonic(180, n, FS, 40, generator=generator), math.radians(40), 0.0
    )
    b = sim.ideal_foa(
        sim.harmonic(247, n, FS, 40, generator=generator), math.radians(-110), 0.0
    )
    salsa = FoaSalsa(track_noise_floor=False)
    labels = LabelFrames(
        frame=np.repeat(np.arange(10), 2),
        azimuth_deg=np.tile([40.0, -110.0], 10),
        elevation_deg=np.zeros(20),
        class_index=np.tile([0, 1], 10),
        track=np.tile([0, 1], 10),
        n_frames=10,
    )
    events, _ = evaluate(salsa.compute((a + b)[None].float())[0], labels, salsa)
    assert (events["polyphony"].to_numpy() == 2).all()
    assert events["detected"].to_numpy().mean() > 0.9
    assert np.nanmedian(events["error_deg"].to_numpy()) < 3
    summary = summarize(events, _, class_names=["a", "b"])
    assert set(summary["by_class"]) == {"a", "b"}


def test_empty_and_unlabelled_frames(generator):
    """Frames without labels count their valid bins as spurious and add no events."""
    foa = sim.ideal_foa(sim.white_noise(4 * FRAME, generator), 0.3, 0.0)
    salsa = FoaSalsa()
    labels = LabelFrames(
        frame=np.array([0, 1]),
        azimuth_deg=np.degrees([0.3, 0.3]),
        elevation_deg=np.zeros(2),
        class_index=np.zeros(2, int),
        track=np.zeros(2, int),
        n_frames=4,
    )
    events, frames = evaluate(salsa.compute(foa[None].float())[0], labels, salsa)
    assert len(events) == 2
    empty = frames["polyphony"].to_numpy() == 0
    assert (frames["spurious_share"].to_numpy()[empty] == 1.0).all()


def test_horizontal_only_for_planar_arrays(generator):
    """A planar array reports el = 0: 3-D error = the source elevation, horizontal
    error ~ 0."""
    mics = sim.square_array(0.04)
    from audio_ml.model.foasalsa import FoaConverter

    converter = FoaConverter()
    n_frames = 5
    audio = sim.plane_wave(
        sim.white_noise(n_frames * FRAME, generator),
        math.radians(60),
        math.radians(30),
        mics,
        FS,
    )
    salsa = FoaSalsa(fmax_doa=converter.max_frequency(mics))
    features = salsa.compute(converter.convert(audio[None].float(), mics.float()))[0]
    labels = static_labels(60, 30, n_frames)
    events_3d, _ = evaluate(features, labels, salsa)
    events_2d, _ = evaluate(features, labels, salsa, horizontal_only=True)
    assert np.nanmedian(events_3d["error_deg"].to_numpy()) == pytest.approx(30, abs=2)
    assert (
        np.nanmedian(events_2d["error_deg"].to_numpy()) < 5
    )  # bias grows near the band edge
    assert events_2d["detected"].to_numpy().all()


def test_moving_flags():
    labels = LabelFrames(
        frame=np.array([0, 1, 2, 0, 1]),
        azimuth_deg=np.array([10.0, 10.0, 12.0, 50.0, 50.0]),
        elevation_deg=np.zeros(5),
        class_index=np.array([0, 0, 0, 1, 1]),
        track=np.array([0, 0, 0, 1, 1]),
        n_frames=3,
    )
    assert labels.moving().tolist() == [False, True, True, False, False]
