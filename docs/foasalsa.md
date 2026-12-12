# foasalsa: A-format → FOA conversion and SALSA features

This package implements the first-order-ambisonics (FOA) variant of **SALSA**
(Nguyen et al., *SALSA: Spatial Cue-Augmented Log-Spectrogram Features for Polyphonic
Sound Event Localization and Detection*, [arXiv 2110.00275](https://arxiv.org/abs/2110.00275)).
It also includes a converter from raw microphone-array signals to FOA, a facade for
the **TAU-NIGENS Spatial Sound Events 2021** dataset, and synthetic examples that show
how the method behaves.

> **Location.** This is part of the `audio-ml` repository rather than a standalone
> `foasalsa` distribution. The importable package is `audio_ml.model.foasalsa`, and the
> examples run as `python -m audio_ml.model.foasalsa.examples <output_dir>` instead of
> `python -m foasalsa.examples <output_dir>`. Everything else matches the task's API.

## Install and use

Python ≥ 3.12. Torch, numpy, matplotlib and soundfile come in with the project.

```sh
pip install "git+https://github.com/melalex/audio-ml"      # clean env, or: make install
python -m audio_ml.model.foasalsa.examples figures/          # 6 synthetic figures, ~15 s
python -m audio_ml.model.foasalsa.examples figures/ --with-dataset --data-dir tau/  # + TAU-NIGENS (~46 MB)
```

```python
import torch
from audio_ml.model.foasalsa import FoaConverter, FoaSalsa

mics = torch.tensor(
    [[0.025, 0.025, 0], [-0.025, 0.025, 0], [-0.025, -0.025, 0], [0.025, -0.025, 0]]
)
audio = torch.randn(8, 4, 24000)  # [N, C, T] A-format, 24 kHz

converter = FoaConverter(sample_rate=24000)
foa = converter.convert(audio, mics)  # [N, 4, T]  ACN W, Y, Z, X; SN3D
salsa = FoaSalsa(sample_rate=24000, fmax_doa=converter.max_frequency(mics))
features = salsa.compute(foa)  # [N, 7, 200, 81]
```

`features[:, :4]` holds the log-power spectrograms (dB) of W, Y, Z, X.
`features[:, 4:]` holds the eigenvector-based intensity vector (EIV) in Y, Z, X order:
a unit DOA vector in time-frequency bins where one source dominates, and 0 everywhere else.

```python
from audio_ml.data.tau_nigens import TauNigens2021

foa = TauNigens2021("eval", "foa")  # lazy: fetches single clips over HTTP Range
clip = foa.load("mix001")  # Clip(audio [4, T], sample_rate, events)
mic = TauNigens2021("eval", "mic")
mics = TauNigens2021.mic_positions()  # [4, 3] tetrahedral capsules, r = 4.2 cm
```

## Layout

Paths are relative to `src/audio_ml/`.

| Module | What it does |
|---|---|
| `model/foasalsa/converter.py` | `FoaConverter`: regularized least-squares A→B encoder, applied as FIR filters. Also `encoding_error` and `max_frequency` |
| `model/foasalsa/salsa.py` | `FoaSalsa`: a vectorized port of the authors' reference feature extractor |
| `model/foasalsa/sh.py` | First-order SN3D/ACN harmonics, direction helpers, Fibonacci grid |
| `model/foasalsa/simulate.py` | Planar arrays, exact fractional-delay plane waves, moving sources, diffuse noise, ideal FOA |
| `model/foasalsa/examples.py` | CLI that renders the figures below |
| `visualization/foasalsa.py` | The figure functions (scenes, plotting, style) |
| `data/tau_nigens.py` | `TauNigens2021` facade: Zenodo record 5476980, metadata parsing, mic geometry |
| `data/remote_zip.py` | `HttpRangeFile`: read one member of a remote zip without downloading the archive |
| `data/download.py` | Resumable, md5-checked downloads |

Feature-level metrics are in `metrics/salsa.py`, run over the dataset by the
`evaluate_salsa` DVC stage (`stage/evaluate_salsa.py`).

Tests are in `tests/test_foasalsa.py`, `tests/test_salsa_metrics.py` and `tests/test_tau_nigens.py`. The latter uses a
local HTTP server with Range support. `make check` runs ruff, pyright and pytest.

## Decisions

**Conventions.** FOA uses ACN channel order (W, Y, Z, X) with SN3D gains
(W = 1, Y = sin az cos el, Z = sin el, X = cos az cos el). Axes are x forward, y left,
z up, with azimuth counter-clockwise. These are exactly the conventions of the
TAU-NIGENS FOA set, so official FOA and our converted FOA are interchangeable inputs to `FoaSalsa`.

**The converter is a frequency-dependent least-squares encoder over a free-field model.**
The task only provides mic positions, so each microphone is treated as an omnidirectional
pressure sensor in the free field. For every frequency, the encoder `E(f)` (4 × C) maps
the steering vectors of ~1000 directions onto their SN3D gains in the least-squares sense:

    E(f) = (1/D) Y Aᴴ ((1/D) A Aᴴ + β I)⁻¹,   β = 1e-2

- **Why least squares instead of the classic pressure-gradient (differential) formula.**
  It works for any geometry and any number of mics (3, 4, 8, …). It needs no hand-derived
  equalization. Components the geometry cannot observe come out as zero instead of noise.
  The direction grid is mirrored in z, so a planar array gives **exactly** Z = 0.
- **What β does.** `(1/D) A Aᴴ` is the array's diffuse-field coherence matrix, so β bounds
  the white-noise gain. At low frequencies the dipoles are tiny pressure differences, and
  β shrinks them instead of amplifying sensor noise by up to 40 dB. The shrinkage is the
  same for all dipoles, so the *direction* that SALSA reads is unaffected (figure 01, gain panel).
- **How the filters are applied.** `E(f)` becomes linear-phase FIR filters (511 taps,
  frequency sampling plus a Hann window). They are applied by FFT convolution over the whole
  signal, with the group delay compensated, so the output has exactly T samples and nothing
  wraps around in time the way STFT-domain filtering can. Filters are cached per geometry.
- **`max_frequency(mics)`** measures where the encoding stops being usable: the normalized
  error of the encoded gains over the sphere, per channel. It replaces the c/2d rule of
  thumb, which turns out to be wrong for ring arrays (see findings).

**SALSA follows the reference implementation.** The paper leaves several details
unstated, so I followed the authors' code ([thomeou/SALSA](https://github.com/thomeou/SALSA),
`dataset/salsa_feature_extraction.py`) and vectorized it across batch, frequency and time.
The 4×4 eigendecompositions run batched, so a 2 s clip takes about 0.05 s on a laptop CPU.

- **STFT:** 24 kHz, 512-point Hann, hop 300 (12.5 ms), centred with reflect padding.
- **Frequency rows:** 200 rows. Bins 1–192 (47 Hz–9 kHz) are kept one-to-one, and bins 193–255
  are averaged into 8 rows. Spectrogram values are `10 log10(max(p, 1e-10))`.
- **EIV:** principal eigenvector of the covariance over 7 frames (±3, wrapped at the clip
  ends), `v = Re(u[1:]/u[0]) / ‖·‖`, computed in 50 Hz–9 kHz.
- **Bin selection:** the coherence test `λ₁ > 5 λ₂`, plus the reference's up/down noise-floor
  tracker on |W| (α = 0.02, SNR ratio 1.5).

There are three deliberate deviations, all documented in `salsa.py`, and none changes the
output for the default 24 kHz / 512-point setup:

1. The coherence test and the noise-floor gate are independent. In the reference,
   turning tracking off also silently disables the coherence test.
2. EIV rows always line up with spectrogram rows. The reference misaligns them when
   `fmin_doa` puts `lower_bin` above 1.
3. Per-frequency standardization of the spectrograms is left to the caller. It is fitted on
   the dev set, so it is not a property of a single batch.

`fmax_doa` defaults to the paper's 9 kHz. That is right for TAU-NIGENS' professionally
encoded FOA, but **not for FOA converted from a small free-field array**, so the examples pass
`fmax_doa=converter.max_frequency(mics)`.

**Dataset facade.** `TauNigens2021(split, fmt)` wraps Zenodo record 5476980. It is modeled on
the dataset classes of the algo-sandbox project: lazy, cached under
`data/external/tau-nigens-2021/`, `.part` files renamed on completion, md5-checked.
The eval audio archives are single 1.9 GB zips, so `load()` reads just one clip's ~23 MB
member through HTTP Range requests: `zipfile` over a seekable `HttpRangeFile`. The dev
audio is a split zip (`.z01` + `.zip`, 5.7 GB per format) that cannot be read this way, so
`download()` fetches both parts and joins them with `zip -s 0`.

**Synthetic scenes.** Plane waves are rendered with exact band-limited fractional delays
(frequency-domain phase shifts on a zero-padded signal). Moving sources are rendered as
50 %-overlapping Hann blocks. Diffuse noise is 512 independent plane waves from a Fibonacci
sphere. There is no room simulator dependency.

## Findings

All numbers are from `python -m audio_ml.model.foasalsa.examples reports/foasalsa --with-dataset`
(seeded), except 08, which comes from a separate analysis script. The figures live in
[`reports/foasalsa/`](../reports/foasalsa).

### 01: the pipeline on a 5 cm square

![pipeline](../reports/foasalsa/01_pipeline.png)

- The converted W matches the ideal encoding up to about 2 kHz. Y and X follow the ideal
  0.87 : 0.50 ratio but are shrunk at low frequency by the regularization.
- Everything collapses at about c/2d = 3.4 kHz.
- Z is identically zero.
- The EIV channels are flat (sin 60°, cos 60°) inside the usable band, zero between bursts,
  and zero above `fmax_doa`.

### 02: a moving source

![moving source](../reports/foasalsa/02_moving_source.png)

- A harmonic source circles a 6-mic ring (r = 3 cm) in 8 s. EIV y and x trace sin and cos
  of the azimuth. Scored with `audio_ml.metrics.salsa` against one label per 100 ms frame,
  the median DOA error is **0.4°** and every frame is detected.
- The EIV gets visibly sparser over time for this stationary source (the same thing shows in figure 05's harmonic scene after about 2.5 s). The noise-floor tracker
  keeps rising slowly (0.2 % per frame) while a bin stays above the floor, so **long
  stationary sounds gradually get classified as background**. Transient sources (bursts,
  speech) are unaffected.

### 03: planar arrays cannot see elevation

![elevation](../reports/foasalsa/03_elevation_ambiguity.png)

- For a planar array, the mic signals of a source at +40° and at −40° are bit-identical, so
  no converter can recover Z. Ours returns exactly zero, and the EIV reports el = 0 with the
  correct azimuth.
- Elevation folds onto the horizontal plane, and the horizontal part of the DOA is still
  correctly normalized to unit length.
- From ideal FOA, the same SALSA code recovers ±40° exactly. The limitation comes from the
  array, not from the feature.

### 04: the usable band is set by geometry, not by the paper's 9 kHz

![aperture](../reports/foasalsa/04_aperture_vs_frequency.png)

| Array | c/2d | `max_frequency()` |
|---|---|---|
| square 2 cm | 8.6 kHz | 8.3 kHz |
| square 5 cm | 3.4 kHz | 3.3 kHz |
| square 10 cm | 1.7 kHz | 1.6 kHz |
| triangle 5 cm | 3.4 kHz | 3.9 kHz |
| ring 8 × r 2.5 cm | 9.0 kHz | **4.7 kHz** |
| TAU tetrahedron (free-field model) | 2.5 kHz | 2.7 kHz |

- **Above the usable band, the EIV is confidently wrong rather than noisy.** It passes the
  coherence test, because a single plane wave is still rank 1, and points tens of degrees
  away from the truth.
- **Small apertures fail at low frequency instead.** With 20 dB sensor SNR, the 2 cm square
  has a 34° median error at 80 Hz versus 7° for the 10 cm square. Aperture trades low-frequency
  noise robustness against high-frequency aliasing.
- **Rings hit a W null before they alias.** On a ring, the mean of the mics is J₀(kr)·W, and
  W is unobservable at J₀'s first zero (kr ≈ 2.4, 5.3 kHz here). There the EIV flips by
  **180°** (the flat 180° segment in the right panel), well below the ring's 9 kHz c/2d.
  `max_frequency` catches this; c/2d does not.

### 05: what the single-source test does

![coherence](../reports/foasalsa/05_coherence_test.png)

- **Two harmonic sources** (180 Hz and 247 Hz fundamentals, at +40° and −110°) are sparse in
  time-frequency, so most bins are dominated by one source. Two sharp peaks appear, and
  raising `cond_num` from 1 to 20 removes the mixed bins between them (34 % → 15 % of the band kept).
- **Two white-noise sources** overlap everywhere. The test discards most bins
  (42 % → 6 % → 2 %), but the survivors are spread *between* the two directions rather than
  on them. Over 7 frames, two incoherent sources occasionally look rank-1, and the principal
  eigenvector of a mixture points somewhere between the sources.
- So the test assumes TF sparsity, and SALSA's spatial channels are only as good as that
  assumption. For dense overlapping sources the network has to rely on the spectrogram channels.

### 06: diffuse noise and reverberation proxy

![diffuse](../reports/foasalsa/06_diffuse_noise.png)

A bursty source sits in isotropic diffuse noise, on a 3 cm square.

| Direct-to-diffuse | 20 dB | 10 dB | 0 dB | −10 dB |
|---|---|---|---|---|
| paper gating: bins kept / median error | 60 % / 3.3° | 55 % / 4.4° | 20 % / 11° | 11 % / 75° |
| no gating: median error | 8.1° | 9.6° | 24° | 75° |

- The gates roughly halve the error down to 0 dB DDR. Most of the gain comes from the
  coherence test. The noise-floor tracker removes a further 5–10 % of bins (the gaps between
  bursts) for a small extra gain.
- Below about −5 dB, every variant is close to random.

### 07: real data (TAU-NIGENS 2021 eval/mix001)

![tau-nigens](../reports/foasalsa/07_tau_nigens.png)

The same SALSA was run on the official FOA and on our conversion of the same scene's MIC
recording. Each was scored with `audio_ml.metrics.salsa` (see [Metrics](#metrics)) against
all 831 labelled event-frames of the clip, including the ones with 2–3 simultaneous events.

| Input | detected (≤ 20°) | median 3-D DOA error | DOA-band bins kept |
|---|---|---|---|
| official FOA, EIV up to 9 kHz | 81 % | **11.3°** | 47 % |
| ours (free-field model), EIV up to 9 kHz | 60 % | 32.8° | 46 % |
| ours, EIV up to `max_frequency` = 2.7 kHz | **83 %** | 15.7° | 44 % |

- Our W is coherent with the official W (> 0.99) up to about 2 kHz. Our dipoles reach 0.8–0.95
  coherence between 0.2 and 2 kHz and run about 2 dB hot there. That fits rigid-sphere scattering:
  the Eigenmike capsules sit on a 4.2 cm sphere, which increases the effective aperture relative
  to the free-field model.
- Above about 2.5 kHz the free-field model breaks down. The official FOA was encoded with
  filters that model the sphere and stay valid to about 9 kHz.
- Band-limiting EIV to `max_frequency` recovers most of the accuracy: 32.8° → 15.7°.
  It even detects slightly more events than the official FOA, because a narrower band
  leaves fewer bins to wrongly-placed high-frequency clusters.

### 08: converted FOA vs the official FOA (20 eval clips)

TAU-NIGENS ships each scene in both formats, so the official FOA is a reference for our
MIC→FOA conversion. The error is NMSE, error power ÷ reference power, so 0 dB means the
error is as large as the signal. It is computed from STFTs with the SALSA settings,
summed over eval clips mix001–mix020.

The official FOA was encoded from all 32 Eigenmike capsules, so a 4-capsule encoder
cannot match it exactly. To separate that limit from our model's error, an **oracle**
was fitted too: the per-frequency 4×4 linear encoder that best reproduces the official
FOA, fitted on mix001–010 and scored on mix011–020.

| Band | Channel | Ours | Oracle | Coherence with official | Our level vs official |
|---|---|---|---|---|---|
| 50 Hz–2.7 kHz | W | **−9.2 dB** | −14.8 dB | 0.97 | −1.7 dB |
| | Y | −2.3 dB | −6.4 dB | 0.76 | +0.1 dB |
| | Z | −2.0 dB | −8.4 dB | 0.68 | −1.6 dB |
| | X | −2.6 dB | −7.8 dB | 0.86 | +0.7 dB |
| 2.7–9 kHz | all | −1.3 to +0.2 dB | −2.6 to 0 dB | 0.16–0.37 | −4 to −8 dB |
| 9–12 kHz | all | ≈ 0 dB | 0 to +3 dB | ≤ 0.26 | −16 to −22 dB |

Over the full band, the time-domain NMSE is −7.8 dB for W and −1.3 to −2.2 dB for the
dipoles. The two signals are aligned: W's cross-correlation peaks at a lag of 0–1 samples
on every clip. W's error below 2.7 kHz ranges from −6.9 to −12.3 dB across clips.

- **W is good below about 2.7 kHz.** Coherence is 0.97, and the level is 1.7 dB low.
- **Four capsules cannot reproduce the official dipoles.** Even the oracle reaches only
  −6 to −10 dB below 2.5 kHz. With a 4.2 cm radius, higher-order components of the
  reverberant field leak into a 4-capsule first-order estimate, and no linear filter
  removes that. Above about 3 kHz the oracle fails too: no linear 4-capsule encoder can
  reproduce the official FOA there.
- **The free-field model costs another 4–6 dB on the dipoles below 2.5 kHz.**

  | Frequency | 200–300 Hz | 1 kHz | 1.5–2 kHz |
  |---|---|---|---|
  | Our dipole error | about −6 dB | about −3 dB | about −1 dB |
  | Oracle dipole error | | −7 to −10 dB | −7 to −10 dB |

  The model ignores scattering by the rigid sphere. This is the part a rigid-sphere
  steering model should recover.
- **Above 2.7 kHz our output is 4–22 dB below the official level.** The regularization
  shrinks the encoder once the model no longer fits. That is why limiting EIV to
  `max_frequency` = 2.7 kHz matters in [07](#07-real-data-tau-nigens-2021-evalmix001).
- **Large waveform errors do not translate one-to-one into DOA errors.**
  - The EIV of a bin is the principal eigenvector of a 7-frame covariance, after the
    coherence test. Error spread over many directions, like the higher-order leakage,
    mostly fails that test instead of biasing the direction.
  - Hence converted FOA gives about the same detection rate as the official FOA
    (61 % vs 59 %, see [Metrics](#metrics)), but a larger error: 19.6° vs 11.8° median.

These numbers come from a one-off analysis script. It is not yet a pipeline stage.

## Metrics

`audio_ml.metrics.salsa` scores the EIV channels against DOA labels. It measures how
well the features line up with the labels: SALSA is only an input feature, and without a
trained model the DCASE SELD metrics don't apply. The scoring works per 100 ms label frame:

- Each valid EIV bin in the DOA band is assigned to the nearest labelled event.
- **error**: the 3-D great-circle angle between the label and the mean direction of the
  bins assigned to it. It is computed when at least 5 bins are assigned.
- **detected**: at least 5 bins, and at least 10 % of the frame's valid bins, lie within
  20° of the label. This is the feature-level analogue of DCASE's 20° recall.
- **coverage**: the share of DOA-band bins that pass SALSA's gates.
- **spurious share**: the share of valid bins farther than 20° from every label.
- **Planar arrays:** `horizontal_only=True` turns these into azimuth-only metrics.

The `evaluate_salsa` DVC stage runs this over the first 20 TAU-NIGENS eval clips
(18 788 labelled event-frames, 400 MB of lazily fetched audio per format). It is configured
by `params.yaml: salsa_eval`. Summaries, split by polyphony, motion and class, go to
`reports/salsa/metrics.json` (committed). Per-event and per-frame tables go to
`reports/salsa/tables/` (DVC-cached).

```sh
make dvc-repro ARGS="evaluate_salsa"
```

| Input (20 clips) | detected | median error (3-D / azimuth) | coverage | spurious share |
|---|---|---|---|---|
| official FOA, EIV up to 9 kHz | 59 % | **11.8° / 7.8°** | 50 % | **45 %** |
| ours (free-field), EIV up to 9 kHz | 34 % | 37.5° / 24.9° | 48 % | 85 % |
| ours, EIV up to `max_frequency` (2.7 kHz) | **61 %** | 19.6° / 11.8° | 43 % | 60 % |

Detection rate by number of simultaneous events, official FOA:

| Simultaneous events | 1 | 2 | 3 |
|---|---|---|---|
| detected | 80 % | 61 % | 44 % |
| median error | 12.0° | 11.5° | 12.1° |

- **Overlap costs detection, not accuracy.** When a source is found, its direction is about
  equally good at polyphony 1, 2 and 3, roughly 12°. But the share of labels with a
  supporting cluster falls from 80 % to 44 %. In mixtures, the dominant source takes the
  coherent bins.
- **Moving and static sources score the same** (59 % detected, 11–12°). The 7-frame
  covariance window is short enough for TAU's ≤ 53°/s trajectories.
- **Class matters a lot.** Detection is high for loud, tonal or impulsive-but-long sounds:
  crash 92 %, male scream 90 %, speech and screams 81–85 %. It is poor for sounds that are
  quiet or sparse within a 100 ms frame: footsteps 37 %, piano 39 %, barking dog 49 %,
  knocking 50 %.
- **Spurious bins are common even on the official FOA.** 45 % of the valid bins in labelled
  frames match no label. These come from unlabelled interferers (by design in TAU-NIGENS 2021)
  and from reverberation. Any model using SALSA has to learn to ignore them.
- **On our MIC → FOA conversion**, limiting the EIV band to `max_frequency` is essential:
  34 % → 61 % detected, 37.5° → 19.6° median error.
  - Detection then matches the official FOA, but the error is about 8° worse.
  - The spurious share is higher too, 60 % against 45 %.
  - Both are consistent with the free-field model ignoring the rigid sphere.

## Conclusions

- **SALSA is a sound, cheap spatial feature when its two assumptions hold.** The input must be
  valid FOA, and sources must be sparse in time-frequency. Under those conditions the EIV is a
  per-bin DOA unit vector that is exact for ideal FOA, independent of signal level, and
  aligned with the spectrogram, which is what makes it easy for a CNN to use.
- **With converted FOA, the converter's usable band matters more than any SALSA setting.**
  The paper's `fmax_doa = 9 kHz` assumes professionally encoded FOA. With a small free-field
  array the EIV above the array's limit is confidently wrong, so `fmax_doa` should follow the
  array. `FoaConverter.max_frequency` measures that limit, including the ring-array W null
  that the c/2d rule of thumb misses.
- **Planar arrays give azimuth-only SALSA.** Elevation is folded onto the horizontal plane
  and Z is zero. A SELD model trained on such features cannot learn elevation, and data
  augmentations that rotate elevation are meaningless for them.
- **Overlap is SALSA's main limit on real data.** With 2–3 simultaneous events, the
  share of labels with a supporting EIV cluster falls from 80 % to 44 %. When a cluster
  exists, though, its direction is just as accurate. The spectrogram channels and the
  model have to carry the overlapped sources.
- **The gates are a trade-off, not a fix.** They clean up diffuse noise and mildly overlapping
  sources, but they discard most bins once sources overlap densely. The reference
  noise-floor tracker also slowly suppresses stationary sources.
- **To use the TAU-NIGENS MIC set at full bandwidth**, the converter would need a
  rigid-sphere steering model (spherical-harmonic scattering terms) instead of the free-field
  one. It is the natural next step; its interface would be the same. Against the official
  FOA, it could recover the 4–6 dB dipole gap between our encoder and the 4-capsule oracle
  below 2.5 kHz ([08](#08-converted-foa-vs-the-official-foa-20-eval-clips)). Above about
  3 kHz, four capsules cannot match the 32-capsule encoding with any linear filter.

## Scope and limitations

- **Converter physics.** The converter assumes omnidirectional mics in the free field. There is
  no rigid-baffle or capsule-directivity model and no per-mic calibration.
- **Dev split.** Joining the split archives needs the `zip` command-line tool, and that path
  was not exercised end-to-end here (~11 GB). The eval split is tested live and through a
  local mock server.
- **No learning.** No SELD model was trained, so the DCASE SELD metrics (ER/F within 20°,
  LE/LR) do not apply. `audio_ml.metrics.salsa` measures how well the features line up with
  the labels.
- **Hand-tuned constants.** `FoaConverter`'s β = 1e-2 and `max_frequency`'s 0.3 error tolerance
  were set by hand from the synthetic sweeps.
- **AI tooling.** The code and this write-up were developed with an AI coding assistant
  (Claude Code). I take ownership of the design decisions, results and conclusions.
