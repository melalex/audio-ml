"""TAU-NIGENS Spatial Sound Events 2021 (DCASE 2021 task 3), as a facade over its
Zenodo record: https://zenodo.org/records/5476980 (CC BY-NC 4.0).

The record holds 60 s, 24 kHz, 4-channel scenes in two formats of the same recordings:

- `foa`: first-order ambisonics, ACN W, Y, Z, X with SN3D gains (W=1,
  Y=sin az cos el, Z=sin el, X=cos az cos el), valid up to about 9 kHz;
- `mic`: the raw tetrahedral subset of an Eigenmike (4 capsules on a rigid sphere,
  r = 4.2 cm, see `TauNigens2021.mic_positions`).

Each clip has metadata: one CSV row per 100 ms frame and active event,
`frame, class, track, azimuth, elevation` (degrees, azimuth counter-clockwise,
+90 = left). Interferers have no labels.

Everything is stored under `root` (default `data/external/tau-nigens-2021/`):

    downloads/<archive>.zip                  full archives (`download()`), kept
    metadata_<split>/<clip>.csv              extracted labels
    <fmt>_<split>/<clip>.wav                 extracted audio

The `eval` split (200 clips, single-file archives) is lazy by default.
`load(clip)` pulls just that clip's WAV out of the 1.9 GB remote archive with
HTTP Range requests (`remote_zip`). The `dev` split (600 clips) is published as a
split zip (`.z01` + `.zip`, ~5.7 GB per format) that cannot be read remotely, so
`download()` fetches both parts and joins them with `zip -s 0`. The `zip`
command-line tool must be installed for this.
"""

from __future__ import annotations

import csv
import io
import logging
import shutil
import subprocess
import zipfile
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Literal

import numpy as np
import soundfile as sf
import torch

from audio_ml.data.download import fetch
from audio_ml.data.remote_zip import extract_member, remote_zip
from audio_ml.definitions import EXTERNAL_DATA_FOLDER

log = logging.getLogger(__name__)

Split = Literal["dev", "eval"]
Format = Literal["foa", "mic"]

DATASET_FOLDER = EXTERNAL_DATA_FOLDER / "tau-nigens-2021"
RECORD_URL = "https://zenodo.org/records/5476980/files"
SAMPLE_RATE = 24000
FRAME_S = 0.1  # metadata frame hop
MIC_RADIUS_M = 0.042
# Eigenmike capsules used for the MIC format: (azimuth, elevation) in degrees.
MIC_DIRECTIONS_DEG = ((45.0, 35.0), (-45.0, -35.0), (135.0, -35.0), (-135.0, 35.0))
CLASSES = (
    "alarm",
    "crying baby",
    "crash",
    "barking dog",
    "female scream",
    "female speech",
    "footsteps",
    "knocking on door",
    "male scream",
    "male speech",
    "ringing phone",
    "piano",
)
MD5 = {
    "foa_dev.z01": "270a94dc5cd183ea6532c5a3f6e9036c",
    "foa_dev.zip": "80648b5f64b1b4a824084560f1334f54",
    "mic_dev.z01": "536a5ba37b0c39f54044932b75acb774",
    "mic_dev.zip": "a5131297547431160b732a3481626c2d",
    "metadata_dev.zip": "cd8cd8b4dc9a3e3df91ac55c1ccf73b7",
    "foa_eval.zip": "591f8d2b500a671ae34822b4ff1e0889",
    "mic_eval.zip": "3248aef229ab4e0e0603d7c2269f4f97",
    "metadata_eval.zip": "11c021253c8b55fd74083bd0a35c2ee4",
}


def file_url(name: str) -> str:
    return f"{RECORD_URL}/{name}?download=1"


@dataclass(frozen=True)
class Event:
    """One labelled event in one 100 ms metadata frame."""

    frame: int
    class_index: int
    track: int
    azimuth_deg: float
    elevation_deg: float

    @property
    def class_name(self) -> str:
        return CLASSES[self.class_index]

    @property
    def time_s(self) -> float:
        return self.frame * FRAME_S


@dataclass
class Clip:
    name: str
    audio: torch.Tensor  # [4, T] float32
    sample_rate: int
    fmt: Format
    events: list[Event] = field(default_factory=list)

    @property
    def duration_s(self) -> float:
        return self.audio.shape[-1] / self.sample_rate


def parse_metadata(text: str) -> list[Event]:
    """A metadata CSV (`frame, class, track, azimuth, elevation[, ...]`) as events."""
    events = []
    for row in csv.reader(io.StringIO(text)):
        if not row or not row[0].strip():
            continue
        frame, cls, track, az, el = (float(v) for v in row[:5])
        events.append(Event(int(frame), int(cls), int(track), az, el))
    return events


class TauNigens2021:
    """One split of TAU-NIGENS Spatial Sound Events 2021 in one format; see the module
    docstring for the storage layout and what is downloaded when."""

    def __init__(
        self,
        split: Split = "eval",
        fmt: Format = "foa",
        root: Path = DATASET_FOLDER,
        lazy: bool = True,
    ) -> None:
        if split not in ("dev", "eval"):
            raise ValueError(f"unknown split {split!r}")
        if fmt not in ("foa", "mic"):
            raise ValueError(f"unknown format {fmt!r}")
        self.split: Split = split
        self.fmt: Format = fmt
        self.root = Path(root)
        self.lazy = lazy

    def __repr__(self) -> str:
        return (
            f"TauNigens2021(split={self.split!r}, fmt={self.fmt!r}, root={self.root})"
        )

    # -- paths -----------------------------------------------------------------------

    @property
    def downloads_dir(self) -> Path:
        return self.root / "downloads"

    @property
    def audio_dir(self) -> Path:
        return self.root / f"{self.fmt}_{self.split}"

    @property
    def metadata_dir(self) -> Path:
        return self.root / f"metadata_{self.split}"

    @property
    def audio_archive_name(self) -> str:
        return f"{self.fmt}_{self.split}.zip"

    # -- downloads -------------------------------------------------------------------

    def _fetch(self, name: str) -> Path:
        dest = self.downloads_dir / name
        if not dest.exists():
            fetch(file_url(name), dest, MD5[name])
        return dest

    def _metadata_zip(self) -> zipfile.ZipFile:
        return zipfile.ZipFile(self._fetch(f"metadata_{self.split}.zip"))

    def _joined_audio_archive(self) -> Path:
        """The full audio archive of this split (downloaded, and joined for dev)."""
        if self.split == "eval":
            return self._fetch(self.audio_archive_name)
        joined = self.downloads_dir / f"{self.fmt}_{self.split}_joined.zip"
        if joined.exists():
            return joined
        zip_tool = shutil.which("zip")
        if zip_tool is None:
            raise RuntimeError(
                "the dev split is a split zip archive; joining it needs the `zip` "
                "command-line tool (e.g. `brew install zip` / `apt install zip`)"
            )
        self._fetch(f"{self.fmt}_{self.split}.z01")
        head = self._fetch(self.audio_archive_name)
        part = joined.with_name(joined.name + ".part")
        subprocess.run([zip_tool, "-s", "0", str(head), "--out", str(part)], check=True)
        part.rename(joined)
        return joined

    def download(self) -> None:
        """Download (and extract) the metadata and all audio of this split/format."""
        self._extract_all_metadata()
        with zipfile.ZipFile(self._joined_audio_archive()) as archive:
            for member in archive.namelist():
                if member.endswith(".wav"):
                    dest = self.audio_dir / Path(member).name
                    if not dest.exists():
                        extract_member(archive, member, dest)

    def _extract_all_metadata(self) -> None:
        with self._metadata_zip() as archive:
            for member in archive.namelist():
                if member.endswith(".csv"):
                    dest = self.metadata_dir / Path(member).name
                    if not dest.exists():
                        extract_member(archive, member, dest)

    # -- access ----------------------------------------------------------------------

    @cached_property
    def clip_names(self) -> list[str]:
        """All clip names of the split (from the metadata, fetched on first use)."""
        self._extract_all_metadata()
        return sorted(p.stem for p in self.metadata_dir.glob("*.csv"))

    def events(self, name: str) -> list[Event]:
        path = self.metadata_dir / f"{name}.csv"
        if not path.exists():
            self._extract_all_metadata()
        return parse_metadata(path.read_text())

    def audio_path(self, name: str) -> Path:
        """The clip's WAV, extracted from the local archive if it is there, otherwise
        (lazy eval) from the remote archive."""
        dest = self.audio_dir / f"{name}.wav"
        if dest.exists():
            return dest
        local = self.downloads_dir / self.audio_archive_name
        if self.split == "eval" and local.exists():
            archive = zipfile.ZipFile(local)
        elif self.split == "eval" and self.lazy:
            log.info("fetching %s from the remote %s", name, self.audio_archive_name)
            archive = remote_zip(file_url(self.audio_archive_name))
        else:
            archive = zipfile.ZipFile(self._joined_audio_archive())
        with archive:
            members = [m for m in archive.namelist() if Path(m).name == f"{name}.wav"]
            if not members:
                raise KeyError(f"{name}: not in {self.audio_archive_name}")
            return extract_member(archive, members[0], dest)

    def load(self, name: str) -> Clip:
        """Audio `[4, T]` (float32) and events of clip `name` (e.g. `mix001`)."""
        data, sample_rate = sf.read(
            self.audio_path(name), dtype="float32", always_2d=True
        )
        audio = torch.from_numpy(np.ascontiguousarray(data.T))
        return Clip(name, audio, sample_rate, self.fmt, self.events(name))

    @staticmethod
    def mic_positions() -> torch.Tensor:
        """Capsule positions of the MIC format, `[4, 3]` (x, y, z) in meters. They sit
        on a rigid sphere, which a free-field model does not account for."""
        az, el = np.deg2rad(np.array(MIC_DIRECTIONS_DEG)).T
        xyz = MIC_RADIUS_M * np.stack(
            [np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], axis=-1
        )
        return torch.from_numpy(xyz).float()
