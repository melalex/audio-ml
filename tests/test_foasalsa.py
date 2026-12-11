import math

import pytest
import torch

from audio_ml.model.foasalsa import FoaConverter, FoaSalsa
from audio_ml.model.foasalsa import simulate as sim
from audio_ml.model.foasalsa.sh import (
    azimuth_elevation,
    fibonacci_sphere,
    sn3d,
    unit_vector,
)

FS = 24000


@pytest.fixture
def generator() -> torch.Generator:
    return torch.Generator().manual_seed(0)


def band_gains(foa: torch.Tensor, reference: torch.Tensor, lo: float, hi: float):
    """Per-channel projection of `foa` `[4, T]` onto the reference W in a band."""
    spec = torch.fft.rfft(foa.double())
    ref = torch.fft.rfft(reference.double())
    freqs = torch.fft.rfftfreq(foa.shape[-1], 1 / FS)
    k = (freqs >= lo) & (freqs < hi)
    return (spec[:, k] * ref[k].conj()).sum(-1).real / (ref[k].abs() ** 2).sum()


def eiv_directions(features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """`[7, F, T]` -> EIV as (x, y, z) unit vectors `[F, T, 3]` + valid mask."""
    eiv = features[4:]
    xyz = torch.stack([eiv[2], eiv[0], eiv[1]], dim=-1)
    return xyz, eiv.abs().sum(0) > 0


def test_sn3d_matches_tau_nigens_convention():
    az, el = torch.tensor(math.radians(30.0)), torch.tensor(math.radians(20.0))
    gains = sn3d(unit_vector(az, el))
    expected = [
        1,
        math.sin(az) * math.cos(el),
        math.sin(el),
        math.cos(az) * math.cos(el),
    ]
    assert torch.allclose(gains, torch.tensor(expected, dtype=gains.dtype))
    back_az, back_el = azimuth_elevation(unit_vector(az, el))
    assert torch.allclose(back_az, az) and torch.allclose(back_el, el)


def test_fibonacci_sphere_is_unit_and_balanced():
    dirs = fibonacci_sphere(500)
    assert torch.allclose(dirs.norm(dim=-1), torch.ones(500, dtype=dirs.dtype))
    assert dirs.mean(0).abs().max() < 0.01
    # SN3D first-order channels are orthogonal over the sphere, dipoles have power 1/3
    gram = sn3d(dirs).T @ sn3d(dirs) / 500
    assert torch.allclose(
        gram, torch.diag(torch.tensor([1, 1 / 3, 1 / 3, 1 / 3]).double()), atol=0.01
    )


def test_converter_matches_ideal_encoding_in_band_for_3d_array(generator):
    mics = sim.tetrahedral_array()
    signal = sim.white_noise(FS, generator)
    az, el = math.radians(60), math.radians(20)
    foa = FoaConverter(sample_rate=FS).convert(
        sim.plane_wave(signal, az, el, mics, FS)[None].float(), mics.float()
    )
    gains = band_gains(foa[0], signal, 500, 1500)
    expected = sn3d(unit_vector(torch.tensor(az), torch.tensor(el))).double()
    # W is exact; the dipoles are shrunk by the regularization, uniformly
    assert gains[0] == pytest.approx(1.0, abs=0.02)
    direction = gains[1:] / gains[1:].norm()
    assert torch.allclose(direction, expected[1:] / expected[1:].norm(), atol=0.03)
    assert 0.7 < float(gains[1:].norm() / expected[1:].norm()) <= 1.0


def test_converter_planar_array_has_no_z(generator):
    mics = sim.square_array(0.05)
    signal = sim.white_noise(FS // 2, generator)
    audio = torch.stack(
        [sim.plane_wave(signal, 1.0, el, mics, FS) for el in (0.6, -0.6)]
    ).float()
    foa = FoaConverter(sample_rate=FS).convert(audio, mics.float())
    assert foa.shape == (2, 4, FS // 2)
    assert foa[:, 2].abs().max() < 1e-4 * foa[:, 0].abs().max()
    assert torch.allclose(
        foa[0], foa[1], atol=1e-5
    )  # +el and -el are indistinguishable


def test_converter_validates_inputs():
    converter = FoaConverter()
    mics = sim.square_array(0.05).float()
    with pytest.raises(ValueError):
        converter.convert(torch.zeros(4, 100), mics)
    with pytest.raises(ValueError):
        converter.convert(torch.zeros(1, 3, 100), mics)
    with pytest.raises(ValueError):
        converter.convert(torch.zeros(1, 4, 100), mics[:, :2])
    with pytest.raises(TypeError):
        converter.convert(torch.zeros(1, 4, 100, dtype=torch.int32), mics)


def test_converter_preserves_dtype_and_length():
    mics = sim.triangle_array(0.04).float()
    out = FoaConverter().convert(torch.randn(3, 3, 1234, dtype=torch.float64), mics)
    assert out.shape == (3, 4, 1234) and out.dtype == torch.float64


def test_max_frequency_is_below_aliasing_for_squares_and_rings():
    converter = FoaConverter()
    square = sim.square_array(0.05)
    ring = sim.circular_array(8, 0.025)
    assert 0.8 < converter.max_frequency(square) / sim.aliasing_frequency(square) <= 1.0
    # the ring's W has a Bessel null well below its aliasing frequency
    assert converter.max_frequency(ring) < 0.6 * sim.aliasing_frequency(ring)


def test_salsa_shape_and_layout(generator):
    salsa = FoaSalsa()
    foa = sim.ideal_foa(sim.white_noise(FS, generator), 0.5, 0.2)[None].float()
    features = salsa.compute(foa.repeat(2, 1, 1))
    assert features.shape == (2, 7, 200, 1 + FS // 300)
    assert salsa.n_features == 200
    # EIV only on rows 0..190 (STFT bins 1..191, up to 9 kHz)
    assert features[:, 4:, 191:].abs().max() == 0
    assert features[:, 4:, :191].abs().max() > 0


def test_salsa_recovers_direction_from_ideal_foa(generator):
    az, el = math.radians(-135), math.radians(30)
    foa = sim.ideal_foa(sim.white_noise(2 * FS, generator), az, el)[None].float()
    xyz, valid = eiv_directions(FoaSalsa().compute(foa)[0])
    truth = unit_vector(torch.tensor(az), torch.tensor(el)).float()
    assert valid.float().mean() > 0.5
    assert torch.allclose(xyz[valid], truth.expand_as(xyz[valid]), atol=1e-3)
    assert torch.allclose(
        xyz[valid].norm(dim=-1), torch.ones(int(valid.sum())), atol=1e-4
    )


def test_salsa_rejects_diffuse_noise(generator):
    foa = sim.ideal_diffuse_foa(2 * FS, generator=generator)[None].float()
    _, valid = eiv_directions(FoaSalsa().compute(foa)[0])
    assert valid.float().mean() < 0.05


def test_salsa_gates_are_independent(generator):
    foa = sim.ideal_diffuse_foa(FS, generator=generator)[None].float()
    _, gated = eiv_directions(FoaSalsa(track_noise_floor=False).compute(foa)[0])
    _, ungated = eiv_directions(
        FoaSalsa(track_noise_floor=False, cond_num=None).compute(foa)[0]
    )
    assert gated.float().mean() < 0.05
    assert ungated[:191].all()


def test_salsa_validates_inputs():
    with pytest.raises(ValueError):
        FoaSalsa().compute(torch.zeros(1, 3, 1000))
    with pytest.raises(ValueError):
        FoaSalsa(fmin_doa=5000, fmax_doa=4000)


def test_end_to_end_planar_azimuth(generator):
    mics = sim.square_array(0.04)
    converter = FoaConverter()
    az = math.radians(100)
    audio = sim.plane_wave(sim.white_noise(FS, generator), az, 0.0, mics, FS)
    foa = converter.convert(audio[None].float(), mics.float())
    features = FoaSalsa(fmax_doa=converter.max_frequency(mics)).compute(foa)[0]
    xyz, valid = eiv_directions(features)
    est_az, est_el = azimuth_elevation(xyz[valid])
    err = torch.rad2deg(torch.remainder(est_az - az + math.pi, 2 * math.pi) - math.pi)
    assert valid.float().mean() > 0.1
    assert err.abs().median() < 3.0
    assert est_el.abs().max() < 1e-3


def test_moving_source_with_constant_direction_matches_plane_wave(generator):
    mics = sim.circular_array(5, 0.04)
    signal = sim.white_noise(4000, generator)
    az = torch.full((4000,), 0.7, dtype=torch.float64)
    moving = sim.moving_source(signal, az, torch.zeros_like(az), mics, FS)
    static = sim.plane_wave(signal, 0.7, 0.0, mics, FS)
    # block-wise rendering differs only by the blocks' truncated delay tails
    assert (moving - static).pow(2).mean() < 1e-3 * static.pow(2).mean()


def test_examples_quick(tmp_path):
    from audio_ml.model.foasalsa.examples import main

    main([str(tmp_path), "--quick"])
    assert len(list(tmp_path.glob("*.png"))) == 6
