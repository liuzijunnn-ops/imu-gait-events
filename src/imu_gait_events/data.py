"""Download and load the Lendt (2025) thigh-worn gait-event dataset."""

from __future__ import annotations

import hashlib
import os
import re
import time
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray

# Lendt, C. (2025). Thigh-Worn Accelerometry and Gait Event Detection
# (1.0.0) [Data set]. Zenodo. https://doi.org/10.5281/zenodo.17629131
# License: Creative Commons Attribution 4.0 International (CC BY 4.0).
ZENODO_DOI = "10.5281/zenodo.17629131"
ZENODO_RECORD = "17629131"
ZENODO_FILENAME = "zenodo.zip"
ZENODO_URL = f"https://zenodo.org/records/{ZENODO_RECORD}/files/{ZENODO_FILENAME}?download=1"
ZENODO_MD5 = "e78b5b64494031203f2b018f5aa7354c"
USER_AGENT = (
    "imu-gait-events/0.1.1 (research; +https://github.com/liuzijunnn-ops/imu-gait-events)"
)

CONDITION_LABELS = {
    "walking_2": "Treadmill 2 km/h",
    "walking_3": "Treadmill 3 km/h",
    "walking_4": "Treadmill 4 km/h",
    "walking_5": "Treadmill 5 km/h",
    "walking_fl": "Outdoor overground",
}

CONDITION_ORDER = (
    "walking_2",
    "walking_3",
    "walking_4",
    "walking_5",
    "walking_fl",
)


@dataclass(frozen=True)
class Trial:
    """One walking trial: thigh acceleration (g), insole GRF, and reference events."""

    subject: str
    condition: str
    path: Path
    fs: float
    acc_xyz: NDArray[np.floating]
    grf: NDArray[np.floating]
    ic_times: NDArray[np.floating]
    fc_times: NDArray[np.floating]
    n_samples: int

    @property
    def duration_s(self) -> float:
        return self.n_samples / self.fs

    @property
    def condition_label(self) -> str:
        return CONDITION_LABELS.get(self.condition, self.condition)


def default_data_dir() -> Path:
    env = os.environ.get("IMU_GAIT_EVENTS_DATA")
    if env:
        return Path(env).expanduser().resolve()
    return (Path.cwd() / "data" / "raw").resolve()


def md5sum(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _is_extracted(dest: Path) -> bool:
    files = list(dest.glob("**/P*_walking_*.csv"))
    return len(files) >= 100



def _download(url: str, dest: Path, *, attempts: int = 3, timeout: float = 120.0) -> None:
    """Fetch ``url`` into ``dest`` via a temporary file, with retries and a User-Agent."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response, tmp.open("wb") as handle:
                while True:
                    chunk = response.read(1 << 20)
                    if not chunk:
                        break
                    handle.write(chunk)
            if tmp.stat().st_size == 0:
                raise RuntimeError(f"Empty response from {url}")
            tmp.replace(dest)
            return
        except (urllib.error.URLError, TimeoutError, OSError, RuntimeError) as exc:
            last_error = exc
            tmp.unlink(missing_ok=True)
            if attempt < attempts:
                wait = 2 * attempt
                print(f"  download failed ({exc}); retrying in {wait}s ({attempt}/{attempts})")
                time.sleep(wait)
    raise RuntimeError(f"Failed to download {url}: {last_error}") from last_error


def download_dataset(data_dir: Path | None = None, *, force: bool = False) -> Path:
    """Download and extract the Zenodo archive. Returns the extracted root."""
    data_dir = Path(data_dir) if data_dir is not None else default_data_dir()
    data_dir.mkdir(parents=True, exist_ok=True)
    extracted = data_dir / "zenodo"
    if _is_extracted(extracted) and not force:
        return extracted

    archive = data_dir / ZENODO_FILENAME
    if force or not archive.is_file() or md5sum(archive) != ZENODO_MD5:
        print(f"Downloading {ZENODO_URL}")
        _download(ZENODO_URL, archive)
        checksum = md5sum(archive)
        if checksum != ZENODO_MD5:
            archive.unlink(missing_ok=True)
            raise RuntimeError(
                f"Checksum mismatch for {archive}: got {checksum}, expected {ZENODO_MD5}"
            )
        print(f"Verified md5 {checksum}")
    else:
        print(f"Using existing archive {archive}")

    print(f"Extracting to {data_dir}")
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(data_dir)
    if not _is_extracted(extracted):
        raise RuntimeError(f"Extraction did not produce expected CSV files under {extracted}")
    return extracted


def _subject_sort_key(subject: str) -> tuple[int, str]:
    match = re.search(r"\d+", subject)
    return (int(match.group()) if match else 0, subject)


def load_trial(path: Path) -> Trial:
    """Load one CSV trial (columns: time_utc, cond, x, y, z, ref_GRF, IC, FC)."""
    path = Path(path)
    df = pd.read_csv(path)
    required = {"time_utc", "cond", "x", "y", "z", "ref_GRF", "IC", "FC"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing columns {sorted(missing)}")

    time = pd.to_datetime(df["time_utc"], errors="coerce")
    if time.notna().sum() >= 2:
        dt = time.diff().dt.total_seconds().median()
        fs = float(1.0 / dt) if dt and dt > 0 else 100.0
    else:
        fs = 100.0

    acc = df[["x", "y", "z"]].to_numpy(dtype=float)
    grf = df["ref_GRF"].to_numpy(dtype=float)
    n = int(acc.shape[0])
    t = np.arange(n, dtype=float) / fs
    ic_times = t[df["IC"].to_numpy() == 1]
    fc_times = t[df["FC"].to_numpy() == 1]
    condition = str(df["cond"].iloc[0])
    subject = path.parent.name
    return Trial(
        subject=subject,
        condition=condition,
        path=path,
        fs=fs,
        acc_xyz=acc,
        grf=grf,
        ic_times=ic_times,
        fc_times=fc_times,
        n_samples=n,
    )


def iter_trials(data_dir: Path | None = None) -> list[Trial]:
    """Load every trial under the extracted dataset, sorted by subject and condition."""
    data_dir = Path(data_dir) if data_dir is not None else default_data_dir()
    root = data_dir / "zenodo" if (data_dir / "zenodo").is_dir() else data_dir
    files = sorted(
        root.glob("**/P*_walking_*.csv"),
        key=lambda p: (_subject_sort_key(p.parent.name), p.name),
    )
    if not files:
        raise FileNotFoundError(
            f"No trial CSVs found under {data_dir}. Run: imu-gait-events download"
        )
    return [load_trial(path) for path in files]
