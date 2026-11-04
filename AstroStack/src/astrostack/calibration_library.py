"""Automatic calibration library discovery and frame matching."""

from __future__ import annotations

from astrostack.fits_io import open_fits

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from astropy.io import fits

from astrostack.errors import StackError
from astrostack.fits_io import discover_fits_files


@dataclass(frozen=True)
class FrameMetadata:
    path: Path
    caltype: str | None
    bayerpat: str | None
    exposure: float | None
    temperature: float | None
    filter_name: str | None
    gain: float | None
    shape: tuple[int, int]
    is_master: bool


def inspect_frame_metadata(path: Path) -> FrameMetadata:
    """Extract calibration matching metadata from a single FITS file."""
    try:
        with open_fits(path, memmap=True) as hdus:
            header = hdus[0].header
            shape = hdus[0].shape
            if shape is None or len(shape) != 2:
                raise StackError(f"File {path} does not have a 2D primary HDU.")
            
            caltype = header.get("CALTYPE")
            caltype = str(caltype).strip().upper() if caltype is not None else None
            
            bayerpat = header.get("BAYERPAT")
            bayerpat = str(bayerpat).strip().upper() if bayerpat is not None else None
            
            exposure_val = next(
                (header[k] for k in ("EXPTIME", "EXPOSURE") if k in header),
                None
            )
            exposure = float(exposure_val) if exposure_val is not None else None
            
            temp_val = next(
                (header[k] for k in ("CCD-TEMP", "TEMP", "TEMPERAT") if k in header),
                None
            )
            temperature = float(temp_val) if temp_val is not None else None
            
            filter_val = header.get("FILTER")
            filter_name = str(filter_val).strip().upper() if filter_val is not None else None
            
            gain_val = header.get("GAIN")
            gain = float(gain_val) if gain_val is not None else None
            
            is_master = caltype is not None or "MASTER" in path.name.upper()

            return FrameMetadata(
                path=path,
                caltype=caltype,
                bayerpat=bayerpat,
                exposure=exposure,
                temperature=temperature,
                filter_name=filter_name,
                gain=gain,
                shape=(shape[0], shape[1]),
                is_master=is_master,
            )
    except Exception as exc:
        raise StackError(f"Could not read metadata from {path}: {exc}") from exc


class CalibrationLibrary:
    """Manages master frames and matches them against target light frames."""

    def __init__(self, master_dir: Path | None = None) -> None:
        self.masters: list[FrameMetadata] = []
        if master_dir and master_dir.is_dir():
            self.scan_directory(master_dir)

    def scan_directory(self, directory: Path) -> None:
        """Scan a directory for master bias, dark, and flat frames."""
        files = discover_fits_files(directory)
        for f in files:
            meta = inspect_frame_metadata(f)
            if meta.is_master:
                self.masters.append(meta)

    def find_best_dark(
        self,
        target: FrameMetadata,
        tolerance_sec: float = 1.0,
        temp_tolerance_c: float = 5.0,
    ) -> Path | None:
        """Find the most compatible Dark master."""
        candidates = [
            m for m in self.masters
            if m.caltype == "DARK" or "DARK" in m.path.name.upper()
        ]
        # Filter by dimensions and bayer pattern
        candidates = [
            m for m in candidates
            if m.shape == target.shape and m.bayerpat == target.bayerpat
        ]
        
        # Filter by exposure
        if target.exposure is not None:
            candidates = [
                m for m in candidates
                if m.exposure is not None and abs(m.exposure - target.exposure) <= tolerance_sec
            ]

        if not candidates:
            return None

        # Sort by temperature proximity if available, else gain
        def score(m: FrameMetadata) -> float:
            cost = 0.0
            if target.temperature is not None and m.temperature is not None:
                cost += abs(target.temperature - m.temperature) * 10.0
            if target.gain is not None and m.gain is not None:
                cost += abs(target.gain - m.gain)
            return cost

        candidates.sort(key=score)
        return candidates[0].path

    def find_best_flat(self, target: FrameMetadata) -> Path | None:
        """Find the most compatible Flat master matching filter and dimensions."""
        candidates = [
            m for m in self.masters
            if m.caltype == "FLAT" or "FLAT" in m.path.name.upper()
        ]
        candidates = [
            m for m in candidates
            if m.shape == target.shape and m.bayerpat == target.bayerpat
        ]
        if target.filter_name:
            candidates = [
                m for m in candidates
                if m.filter_name == target.filter_name
            ]
        return candidates[0].path if candidates else None

    def find_best_bias(self, target: FrameMetadata) -> Path | None:
        """Find the most compatible Bias master."""
        candidates = [
            m for m in self.masters
            if m.caltype == "BIAS" or "BIAS" in m.path.name.upper()
        ]
        candidates = [
            m for m in candidates
            if m.shape == target.shape and m.bayerpat == target.bayerpat
        ]
        return candidates[0].path if candidates else None
